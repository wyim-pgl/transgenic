#!/usr/bin/env python3
"""
Prompt Mode Prediction with TransGenic

This script uses TransGenic to add splice variants to existing annotations.
It constructs a dataset with GSF labels using a sorted reference GFF3 annotation,
then provides features of the first transcript as input to the decoder to complete
the annotation with additional isoforms.

Usage:
    python prompt_mode.py --genome GENOME.fas --gff ANNOTATION.gff3 --output OUTPUT.gff --batch-size 1

Note:
    Completion mode MUST run with --batch-size 1 because GSF first-transcript prompt
    prefixes vary in length across loci; batching > 1 right-pads decoder_input_ids
    and corrupts or silently empties generated outputs.

Example:
    python prompt_mode.py --genome ATH_Chr4.fas --gff ATH_Chr4.sorted.gff3 --output ath_chr4_completion.gff --batch-size 1
"""

import argparse
import os
import sys
import warnings
import threading

# Suppress all warnings and HuggingFace noise BEFORE imports
# warnings.filterwarnings("ignore")
# os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
# os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
# os.environ["SAFETENSORS_FAST_GPU"] = "0"
# os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
# os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
# os.environ["HF_HUB_OFFLINE"] = "1"  # Use cached models only
# os.environ["TRANSFORMERS_OFFLINE"] = "1"  # Prevent transformers from checking HF Hub

import logging
logging.getLogger("transformers").setLevel(logging.CRITICAL)
logging.getLogger("huggingface_hub").setLevel(logging.CRITICAL)
logging.getLogger("safetensors").setLevel(logging.CRITICAL)

# Suppress thread exceptions (e.g., safetensors auto-conversion)
threading.excepthook = lambda args: None

import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from transgenic.datasets.preprocess import genome2GSFDataset
from transgenic.datasets.datasets import isoformDataHyena, hyena_collate_fn
from transgenic.utils.gsf import gffString2GFF3, get_cds_fingerprint, get_utr_span, dedup_gff3_file
from transgenic.model.modeling_HyenaTransgenic import transgenicForConditionalGeneration


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prompt mode prediction using TransGenic"
    )
    parser.add_argument(
        "--genome",
        type=str,
        required=True,
        help="Path to genome FASTA file"
    )
    parser.add_argument(
        "--gff",
        type=str,
        required=True,
        help="Path to sorted GFF3 annotation file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="completion.gff",
        help="Output GFF3 file path (default: completion.gff)"
    )
    parser.add_argument(
        "--db",
        type=str,
        default=None,
        help="Path to database file (default: derived from output name)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="jlomas/HyenaTransgenic-768L12A6-400M",
        help="HuggingFace model name or path"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for inference (default: 1; completion mode requires 1)"
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=2048,
        help="Maximum output sequence length (default: 2048)"
    )
    parser.add_argument(
        "--num-beams",
        type=int,
        default=2,
        help="Number of beams for beam search (default: 2)"
    )
    parser.add_argument(
        "--num-sequences",
        type=int,
        default=None,
        help="Number of sequences to process (default: all)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (default: cuda if available, else cpu)"
    )
    parser.add_argument(
        "--skip-preprocessing",
        action="store_true",
        help="Skip database creation if it already exists"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress parsing error messages"
    )
    return parser.parse_args()


def validate_batch_size(batch_size: int) -> None:
    """Reject batch_size != 1 in completion mode so unequally padded prefixes cannot corrupt GSF."""
    if batch_size != 1:
        raise ValueError(
            f"Completion mode requires --batch-size 1 (got {batch_size}). "
            "First-transcript GSF prompt prefixes vary in length across loci, so batching > 1 "
            "right-pads decoder_input_ids and corrupts or silently empties generated output."
        )


def get_single_decoder_input_ids(labels_list: list) -> list:
    """
    Extract elements of the first transcript to use as decoder input IDs.
    Returns a list of integers (token IDs).
    """
    labs = ",".join([str(i) for i in labels_list])

    # Token 17 separates transcripts, token 21 separates features
    try:
        last_element = labs.split(",17,")[1].split(",21,")[0].split(",")[-1]
        last_element_index = [
            f",{last_element}," in i
            for i in labs.split(",17,")[0].split(",21,")
        ].index(True)
    except (ValueError, IndexError):
        last_element_index = len(labs.split(",17,")[0].split(",21,")) - 1

    # Reconstruct the first transcript's token sequence
    first_transcript = ",21,".join(
        labs.split(",17,")[0].split(",21,")[0:last_element_index + 1]
    )
    return list(map(int, first_transcript.split(",")))


def get_batch_decoder_input_ids(labels: torch.Tensor, device: torch.device, pad_token_id: int = 0, decoder_start_token_id: int = 2) -> torch.Tensor:
    """
    Extract decoder input IDs for a batch of labels.
    Pads to the max length in the batch.
    Prepends decoder_start_token_id so HuggingFace generate() doesn't
    auto-prepend it (which would add +1 token and overflow max_length).
    """
    batch_ids = []
    max_prompt_len = 2047  # Reserve 1 for decoder_start_token_id
    for i in range(labels.shape[0]):
        ids = get_single_decoder_input_ids(labels[i].tolist())
        # Trim to max_prompt_len
        ids = ids[:max_prompt_len]
        # Prepend decoder_start_token_id so HF doesn't auto-prepend it
        ids = [decoder_start_token_id] + ids
        batch_ids.append(ids)

    # Guard against unequal prefix lengths: right-padding decoder_input_ids injects pad
    # tokens between shorter prefixes and generated tokens, corrupting GSF output.
    if not batch_ids:
        raise ValueError("Cannot construct decoder_input_ids for an empty batch.")
    prefix_lengths = {len(ids) for ids in batch_ids}
    if len(prefix_lengths) > 1:
        raise ValueError(
            "Completion mode cannot batch GSF prompt prefixes of unequal length "
            f"(lengths={sorted(prefix_lengths)}); use --batch-size 1."
        )

    # Pad to max length
    max_len = max(len(ids) for ids in batch_ids)
    padded = []
    for ids in batch_ids:
        padded.append(ids + [pad_token_id] * (max_len - len(ids)))

    return torch.tensor(padded, device=device)


def _is_valid_coordinate_pair(start_val, end_val) -> bool:
    """Return True when coordinates are numeric and end is greater than start."""
    try:
        return int(end_val) > int(start_val)
    except (TypeError, ValueError):
        return False


def _normalize_gff_lines(gff_lines: list) -> tuple[list, int, int]:
    """Normalize GFF lines by fixing flipped coords and dropping malformed lines.

    Returns:
        valid_lines: normalized output lines
        dropped_malformed: malformed/non-numeric lines that were skipped
        flipped_fixed: lines where start/end were swapped
    """
    valid_lines = []
    dropped_malformed = 0
    flipped_fixed = 0
    for line in gff_lines:
        if not line:
            continue
        cols = line.split("\t")
        if len(cols) < 5:
            dropped_malformed += 1
            continue
        try:
            start = int(cols[3])
            end = int(cols[4])
        except ValueError:
            dropped_malformed += 1
            continue
        if start > end:
            cols[3], cols[4] = str(end), str(start)
            flipped_fixed += 1
        valid_lines.append("\t".join(cols))
    return valid_lines, dropped_malformed, flipped_fixed


def main():
    args = parse_args()
    validate_batch_size(args.batch_size)

    # Set device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Set database path
    db_path = args.db or args.output.replace(".gff", ".db")

    # Create database if needed
    if not args.skip_preprocessing or not os.path.exists(db_path):
        print(f"Creating database from {args.gff}...")
        genome2GSFDataset(
            args.genome,
            args.gff,
            db_path,
            anoType="gff",
            mode="train"
        )
    else:
        print(f"Using existing database: {db_path}")

    # Load model and tokenizer
    print(f"Loading model: {args.model}")
    model = transgenicForConditionalGeneration.from_pretrained(args.model)
    gffTokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    # Fail fast on a tokenizer/checkpoint vocabulary mismatch: the published
    # checkpoints have vocab_size 272 (legacy tokenizer), while the current
    # repo's default GFF tokenizer builds 288 tokens. Encoding prompt GFFs
    # with the larger vocabulary would produce out-of-range token ids.
    model_vocab_size = getattr(model.config, "vocab_size", None)
    if model_vocab_size is not None and len(gffTokenizer.get_vocab()) > model_vocab_size:
        raise ValueError(
            f"Tokenizer vocabulary ({len(gffTokenizer.get_vocab())} tokens) exceeds "
            f"the checkpoint's vocab_size ({model_vocab_size}). Load the tokenizer "
            f"from the checkpoint repository (AutoTokenizer.from_pretrained("
            f"'{args.model}', trust_remote_code=True)) or instantiate GFFTokenizer "
            f"with vocab_version='v1'."
        )

    model.to(device)
    model.eval()

    # Enable optimizations
    torch.backends.cudnn.benchmark = True

    # Initialize dataset and dataloader
    print("Initializing dataset...")
    # The dataset's prompt tokenizer must match the checkpoint vocabulary:
    # published checkpoints (vocab_size 272) require the legacy "v1" scheme,
    # newly trained isoform-aware models use the default 288-token "v2".
    gff_vocab_version = "v1" if model_vocab_size is not None and model_vocab_size <= 272 else "v2"
    ds_comp = isoformDataHyena(db_path, mode="train", gff_vocab_version=gff_vocab_version)
    dl_comp = DataLoader(
        ds_comp,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=hyena_collate_fn,
        prefetch_factor=2
    )

    # Clear output file if it exists
    if os.path.exists(args.output):
        os.remove(args.output)

    # Prediction loop
    print(f"Generating predictions...")
    total = args.num_sequences or len(dl_comp)
    error_count = 0
    skipped_input_count = 0
    dropped_malformed_feature_count = 0
    fixed_flipped_feature_count = 0
    duplicate_count = 0
    seen_fingerprints = {}  # {fingerprint: utr_span}

    # Redirect stderr if quiet mode
    if args.quiet:
        stderr_backup = sys.stderr
        sys.stderr = open(os.devnull, 'w')

    for step, batch in enumerate(tqdm(dl_comp, total=total, miniters=5, mininterval=10)):
        if args.num_sequences and step >= args.num_sequences:
            break

        # Unpack batch: input_ids, attention_mask, labels, gene_model, chrom, start, end
        ii = batch[0].to(device)
        am = batch[1].to(device)
        lab = batch[2]
        gene_models = batch[3]
        chroms = batch[4]
        starts = batch[5]
        ends = batch[6]
        batch_size = ii.shape[0]

        # Validate each sample up front so malformed inputs do not crash generate().
        valid_indices = []
        for i in range(batch_size):
            gm_id = str(gene_models[i])
            if not _is_valid_coordinate_pair(starts[i], ends[i]):
                skipped_input_count += 1
                print(
                    f"Warning: invalid/flipped/zero-length region coordinates for {gm_id} ({starts[i]}->{ends[i]}). Skipping sample.",
                    file=sys.stderr,
                )
                continue

            # Empty effective sequence (all attention mask zeros) causes Hyena conv failure.
            if int(am[i].sum().item()) <= 0:
                skipped_input_count += 1
                print(f"Warning: empty encoder input for {gm_id}. Skipping sample.", file=sys.stderr)
                continue

            # Labels are required in prompt mode to build decoder_input_ids.
            if lab is None or int((lab[i] != 0).sum().item()) <= 0:
                skipped_input_count += 1
                print(f"Warning: empty decoder prompt labels for {gm_id}. Skipping sample.", file=sys.stderr)
                continue

            valid_indices.append(i)

        if not valid_indices:
            continue

        valid_idx_cpu = torch.tensor(valid_indices, dtype=torch.long)
        valid_idx_device = valid_idx_cpu.to(device)
        ii_valid = ii.index_select(0, valid_idx_device)
        am_valid = am.index_select(0, valid_idx_device)
        lab_valid = lab.index_select(0, valid_idx_cpu)
        valid_gene_models = [gene_models[i] for i in valid_indices]
        valid_chroms = [chroms[i] for i in valid_indices]
        valid_starts = [starts[i] for i in valid_indices]

        # Get decoder input IDs for the batch (prepends decoder_start_token_id)
        dii = get_batch_decoder_input_ids(lab_valid, device, decoder_start_token_id=model.config.decoder_start_token_id)

        # Generate annotation with beam search
        # Use max_new_tokens instead of max_length to avoid overflow when
        # decoder_input_ids is already close to the model's max sequence length.
        max_new_tokens = max(1, args.max_length - dii.shape[1])
        outputs = None
        try:
            with torch.no_grad():
                outputs = model.generate(
                    inputs=ii_valid,
                    attention_mask=am_valid,
                    num_return_sequences=1,
                    max_new_tokens=max_new_tokens,
                    num_beams=args.num_beams,
                    do_sample=False,
                    decoder_input_ids=dii,
                    use_cache=True
                )
        except RuntimeError as e:
            # Fall back to per-sample generation so one bad sample does not kill the run.
            print(f"Warning: batch generate failed ({e}). Retrying per-sample.", file=sys.stderr)
            per_sample_outputs = []
            kept_indices = []
            for local_idx, gm_id in enumerate(valid_gene_models):
                one_ii = ii_valid[local_idx:local_idx + 1]
                one_am = am_valid[local_idx:local_idx + 1]
                one_lab = lab_valid[local_idx:local_idx + 1]
                try:
                    one_dii = get_batch_decoder_input_ids(
                        one_lab,
                        device,
                        decoder_start_token_id=model.config.decoder_start_token_id,
                    )
                    one_max_new_tokens = max(1, args.max_length - one_dii.shape[1])
                    with torch.no_grad():
                        one_out = model.generate(
                            inputs=one_ii,
                            attention_mask=one_am,
                            num_return_sequences=1,
                            max_new_tokens=one_max_new_tokens,
                            num_beams=args.num_beams,
                            do_sample=False,
                            decoder_input_ids=one_dii,
                            use_cache=True,
                        )
                    per_sample_outputs.append(one_out.detach().cpu())
                    kept_indices.append(local_idx)
                except Exception as sample_error:
                    skipped_input_count += 1
                    print(
                        f"Warning: generation failed for {gm_id}: {sample_error}. Skipping sample.",
                        file=sys.stderr,
                    )
            if per_sample_outputs:
                outputs = torch.cat(per_sample_outputs, dim=0)
                valid_gene_models = [valid_gene_models[i] for i in kept_indices]
                valid_chroms = [valid_chroms[i] for i in kept_indices]
                valid_starts = [valid_starts[i] for i in kept_indices]
            else:
                continue

        # Decode the outputs to GSF
        preds = gffTokenizer.batch_decode(
            outputs.detach().cpu().numpy(),
            skip_special_tokens=True
        )

        # Process each sample in the batch
        for i, pred_text in enumerate(preds):
            gm_id = str(valid_gene_models[i])
            pred = pred_text.replace("|</s>", "").replace("</s>", "").replace("<s>", "")
            try:
                gff = gffString2GFF3(pred, valid_chroms[i], valid_starts[i], f"GM={gm_id}")
            except Exception as e:
                error_count += 1
                print(f"Warning: parsing failed for {gm_id}: {e}. Skipping sample.", file=sys.stderr)
                continue

            gff, dropped_malformed, flipped_fixed = _normalize_gff_lines(gff)
            if dropped_malformed:
                error_count += dropped_malformed
                dropped_malformed_feature_count += dropped_malformed
            if flipped_fixed:
                fixed_flipped_feature_count += flipped_fixed

            # Track parsing errors
            if gff == [""] or gff == []:
                error_count += 1
                continue

            # Deduplicate by CDS coordinate fingerprint; prefer longer UTR
            fp = get_cds_fingerprint(gff)
            if fp is not None:
                utr = get_utr_span(gff)
                if fp in seen_fingerprints:
                    if utr <= seen_fingerprints[fp]:
                        duplicate_count += 1
                        continue
                    duplicate_count += 1
                seen_fingerprints[fp] = utr

            # Write the GFF3 output
            with open(args.output, "a") as f:
                for line in gff:
                    if line:
                        f.write(line + "\n")

    # Restore stderr if quiet mode
    if args.quiet:
        sys.stderr.close()
        sys.stderr = stderr_backup

    # Final cleanup: remove superseded entries (replaced by longer-UTR versions)
    if os.path.exists(args.output):
        superseded = dedup_gff3_file(args.output)
        if superseded:
            print(f"Cleanup: removed {superseded} superseded gene blocks from output")

    print(f"Output written to: {args.output}")
    if skipped_input_count > 0:
        print(f"Input records skipped: {skipped_input_count}")
    if fixed_flipped_feature_count > 0:
        print(f"Fixed flipped output features: {fixed_flipped_feature_count}")
    if dropped_malformed_feature_count > 0:
        print(f"Dropped malformed output features: {dropped_malformed_feature_count}")
    if error_count > 0:
        print(f"Parsing errors: {error_count}/{total} sequences skipped")
    if duplicate_count > 0:
        print(f"Removed {duplicate_count} duplicate predictions (identical CDS coordinates)")


if __name__ == "__main__":
    main()
