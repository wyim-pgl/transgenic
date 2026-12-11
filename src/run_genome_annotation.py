#!/usr/bin/env python3
"""
TransGenic Genome Annotation Script

Run TransGenic inference on genomic sequences defined by a GFF3 file.

Usage:
    python run_genome_annotation.py <fasta_file> <gff_file> [options]

Example:
    python run_genome_annotation.py genome.fa genes.gff3 -o output.gff3 --device cuda --compile
"""

# =============================================================================
# Standard library imports for filesystem operations, subprocess management,
# argument parsing, and serialization.
# =============================================================================
import argparse
import fcntl
import hashlib
import os
import sys
import subprocess
import shutil
import warnings
import math
import json
import tempfile
from pathlib import Path

# =============================================================================
# PyTorch imports.
# torch.multiprocessing is used instead of the standard multiprocessing module
# so that we can request a 'spawn' start method, which is critical for avoiding
# fork-related deadlocks when DuckDB file handles are shared across processes.
# =============================================================================
import torch
import torch.multiprocessing as mp
import duckdb
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

# =============================================================================
# Attempt to import the transgenic package.  This is the core TransGenic
# library that contains dataset preprocessing, custom dataset/collate
# implementations, and GSF (Gene Structure Format) utilities.  If the import
# fails, the script terminates immediately with an informative message because
# none of the downstream pipeline steps can succeed without it.
# =============================================================================
try:
    import transgenic
except ImportError:
    # If strictly needed, one could try to append local path, but relying on environment is better
    # assuming user is in the correct environment or has installed the package
    print("Error: 'transgenic' package not found. Please activate the correct environment or install the package.", file=sys.stderr)
    sys.exit(1)

# genome2GSFDataset:  converts a FASTA + GFF3 pair into a DuckDB-backed dataset
#                     suitable for TransGenic inference (mode="predict").
# isoformDataHyena:   PyTorch Dataset that reads the DuckDB and yields tokenized
#                     samples for the Hyena-based TransGenic model.
# hyena_collate_fn:   Custom collate function that pads variable-length genomic
#                     sequences and groups metadata (gene model ID, chromosome,
#                     start/end coords) into aligned batch tuples.
# gffString2GFF3:     Parses a GSF prediction string (model output) and converts
#                     it into standard GFF3 format lines with correct genomic
#                     coordinates, adding the chromosome and offset.
from transgenic.datasets.preprocess import genome2GSFDataset
from transgenic.datasets.datasets import isoformDataHyena, hyena_collate_fn
from transgenic.utils.gsf import gffString2GFF3, get_cds_fingerprint, get_utr_span, dedup_gff3_file
from transgenic.utils.gsf_grammar import summarize_gsf_violations


def ensure_parent_dir(path):
    """Create parent directory for a path if it does not exist."""
    # Guard against empty/None paths (e.g. when default checkpoint is unused).
    if not path:
        return
    dirpath = os.path.dirname(os.path.abspath(path))
    # exist_ok=True prevents race conditions when multiple processes or
    # successive calls try to create the same directory.
    if dirpath and not os.path.exists(dirpath):
        os.makedirs(dirpath, exist_ok=True)


def _normalize_identity_value(key, value):
    """Normalize run-identity values so equivalent local paths compare equal."""
    if value is None:
        return ""
    val = str(value)
    if key in ("fasta", "gff", "output"):
        return os.path.abspath(val) if val else ""
    if key == "model":
        return os.path.abspath(val) if val and os.path.exists(val) else val
    return val


def _sha256_file(path):
    with open(path, "rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_checkpoint_identity(
    fasta_file, gff_file, model, output, *, bed=False, no_sort=False,
    constrained=False, num_beams=2, max_length=2048, precision="auto",
):
    """Bind resume to the input files and preprocessing choices."""
    model_path = Path(model)
    model_digest = None
    if model_path.is_dir():
        files = sorted(p for p in model_path.rglob("*") if p.is_file())
        checksums = [(p.relative_to(model_path).as_posix(), _sha256_file(p)) for p in files]
        model_digest = hashlib.sha256(json.dumps(checksums).encode()).hexdigest()
    elif model_path.is_file():
        model_digest = _sha256_file(model_path)
    return {
        "fasta": _normalize_identity_value("fasta", fasta_file),
        "gff": _normalize_identity_value("gff", gff_file),
        "model": _normalize_identity_value("model", model),
        "output": _normalize_identity_value("output", output),
        "fasta_sha256": _sha256_file(fasta_file),
        "gff_sha256": _sha256_file(gff_file),
        "model_sha256": model_digest,
        "bed": bed,
        "no_sort": no_sort,
        "constrained": constrained,
        "num_beams": num_beams,
        "max_length": max_length,
        "precision": precision,
    }


def _database_path(output, identity):
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return f"{os.path.realpath(output)}.{digest[:16]}.transgenic.db"


def _record_database_identity(db_path, identity):
    with duckdb.connect(db_path) as connection:
        connection.execute("CREATE TABLE annotation_run_identity (identity VARCHAR NOT NULL)")
        connection.execute("INSERT INTO annotation_run_identity VALUES (?)", [json.dumps(identity, sort_keys=True)])


def _verify_database_identity(db_path, identity):
    try:
        with duckdb.connect(db_path, read_only=True) as connection:
            rows = connection.execute("SELECT identity FROM annotation_run_identity").fetchall()
        if len(rows) == 1 and json.loads(rows[0][0]) == identity:
            return
    except (duckdb.Error, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot verify provenance of intermediate database '{db_path}'") from error
    raise ValueError(f"Intermediate database '{db_path}' belongs to a different annotation run")


def _has_annotation_records(gff_path):
    """Return True if an existing GFF3 file contains non-comment annotation rows."""
    if not gff_path or not os.path.exists(gff_path) or os.path.getsize(gff_path) == 0:
        return False
    with open(gff_path) as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                return True
    return False


GFF3_HEADER = b"##gff-version 3\n"


def load_checkpoint(path, expected_identity=None, *, allow_legacy=False):
    """Read and validate a checkpoint JSON file, failing closed on corruption or mismatch."""
    if not path or not os.path.exists(path):
        return {"completed": 0}
    try:
        with open(path, "r") as cp:
            data = json.load(cp)
    except Exception as e:
        raise ValueError(f"Corrupt or unreadable checkpoint '{path}': {e}") from e

    if not isinstance(data, dict):
        raise ValueError(f"Invalid checkpoint '{path}': expected JSON object, got {type(data).__name__}")
    if "completed" not in data:
        raise ValueError(f"Invalid checkpoint '{path}': missing 'completed' count")
    completed = data["completed"]
    if isinstance(completed, bool) or not isinstance(completed, int) or completed < 0:
        raise ValueError(f"Invalid 'completed' count in checkpoint '{path}': {completed!r}")

    if "output_size" in data:
        size = data["output_size"]
        if type(size) is not int or size < len(GFF3_HEADER):
            raise ValueError(f"Invalid 'output_size' in checkpoint '{path}': {size!r}")

    if expected_identity is not None:
        for key, expected in expected_identity.items():
            if key not in data:
                if allow_legacy and "output_size" not in data:
                    continue
                raise ValueError(
                    f"Checkpoint '{path}' is missing run identity field '{key}'; refusing unsafe --resume."
                )
            found = data[key]
            if found != expected:
                raise ValueError(
                    f"Checkpoint '{path}' identity mismatch for '{key}': "
                    f"expected {expected!r}, found {found!r}; refusing unsafe --resume."
                )

    return data


def save_checkpoint(path, completed, identity=None, *, output_size=None):
    """Atomically persist progress and run identity to disk via temp file + os.replace."""
    if not path:
        return False
    ensure_parent_dir(path)
    payload = {**(identity or {}), "completed": int(completed)}
    if output_size is not None:
        payload["output_size"] = output_size
    dirpath = os.path.dirname(os.path.abspath(path)) or "."
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(prefix=f".{os.path.basename(path)}.", suffix=".tmp", dir=dirpath)
        with os.fdopen(fd, "w") as cp:
            json.dump(payload, cp, indent=2)
            cp.flush()
            os.fsync(cp.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
        return True
    except Exception as e:
        print(f"Warning: Could not write checkpoint {path}: {e}", file=sys.stderr)
        return False
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _commit_output(output, checkpoint_path, completed, identity):
    with open(output, "rb") as stream:
        os.fsync(stream.fileno())
        size = os.fstat(stream.fileno()).st_size
    if not save_checkpoint(checkpoint_path, completed, identity, output_size=size):
        raise OSError(f"Could not commit annotation checkpoint '{checkpoint_path}'")


def _finalize_annotation(output, checkpoint_path, completed, identity):
    def record_replacement(staged):
        # Either file can be present if the process stops during the rename.
        _commit_output(output, checkpoint_path, completed, {
            **identity, "final_output_sha256": _sha256_file(staged),
        })

    removed = dedup_gff3_file(output, before_replace=record_replacement)
    _commit_output(output, checkpoint_path, completed, identity)
    return removed


def check_agat_installed():
    """Checks if AGAT tool is available."""
    # AGAT (Another Gff Analysis Toolkit) provides agat_convert_sp_gxf2gxf.pl,
    # which sorts GFF3 features hierarchically (gene → mRNA → exon/CDS) and
    # validates the file structure.  TransGenic requires sorted GFF3 input so
    # that gene models are correctly grouped when building the DuckDB dataset.
    # shutil.which searches PATH for the executable; returns None if absent.
    if shutil.which("agat_convert_sp_gxf2gxf.pl"):
        return "agat_convert_sp_gxf2gxf.pl"
    return None

def sort_gff(input_gff, output_gff, agat_cmd):
    """Sorts a GFF3 file using AGAT."""
    print(f"Sorting {input_gff} to {output_gff} using {agat_cmd}...")

    # Build the command list for subprocess.  Currently only the
    # agat_convert_sp_gxf2gxf.pl path is supported; the if-guard is here
    # for future extensibility if additional sorting backends are added.
    cmd = []
    if agat_cmd == "agat_convert_sp_gxf2gxf.pl":
        cmd = [agat_cmd, "-g", input_gff, "-o", output_gff]

    try:
        # stdout is silenced (DEVNULL) because AGAT is verbose; stderr is
        # captured so it can be printed on failure for debugging.
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as e:
        print(f"Error executing AGAT command: {e}")
        # Print stderr if available
        if e.stderr:
            print(e.stderr.decode())
        sys.exit(1)

def main():
    # =========================================================================
    # STEP 0: Parse command-line arguments.
    # The two positional arguments (fasta_file, gff_file) are mandatory; all
    # others have sensible defaults.  The device defaults to CUDA when a GPU is
    # detected, falling back to CPU otherwise.
    # =========================================================================
    parser = argparse.ArgumentParser(description="Run Transgenic inference on genomic sequences defined by a GFF3 file.")

    parser.add_argument("fasta_file", help="Path to the genome FASTA file.")
    parser.add_argument("gff_file", help="Path to the input GFF3 file defining regions to annotate.")
    parser.add_argument("-o", "--output", default="transgenic_inference.gff3", help="Path to the output GFF3 file (default: transgenic_inference.gff3).")
    parser.add_argument("-m", "--model", default="jlomas/HyenaTransgenic-768L12A6-400M", help="HuggingFace model name or path (default: jlomas/HyenaTransgenic-768L12A6-400M).")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for inference (default: 1).")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Device to use (cuda/cpu).")
    parser.add_argument("--checkpoint_path", default=None, help="Path to a checkpoint JSON file (default: <output>.ckpt.json).")
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from a checkpoint. Older checkpoints without a committed output size are backed up "
             "and replayed from the start.",
    )
    parser.add_argument("--keep_db", action="store_true", help="Keep the intermediate DuckDB database file.")
    parser.add_argument("--no_sort", action="store_true", help="Skip AGAT sorting (use if input GFF3 is already sorted).")
    parser.add_argument("--max_length", type=int, default=2048, help="Max generated sequence length (default: 2048). Reduce for faster runs.")
    parser.add_argument("--num_workers", type=int, default=2, help="Number of DataLoader workers (default: 2). Set 0 if workers cause issues.")
    parser.add_argument("--precision", choices=["auto","fp32","fp16","bf16"], default="auto", help="Precision for inference: auto/fp32/fp16/bf16 (default: auto).")
    parser.add_argument("--prefetch_factor", type=int, default=2, help="DataLoader prefetch factor when num_workers>0 (default: 2).")
    parser.add_argument("--compile", action="store_true", help="Use torch.compile to optimize model inference.")
    parser.add_argument("--reject_output", default=None, help="Path to save rejected/hallucinated generations (default: <output>.rejects.txt)")
    parser.add_argument("--bed", action="store_true", help="Treat input annotation as BED format instead of GFF3.")
    parser.add_argument("--constrained", action="store_true", help="Grammar-constrained decoding (protocol A24): coordinates within the window and monotone, single strand, phase letters by feature type, transcript members defined/unique/ordered, transcript count as planned.")
    parser.add_argument("--num_beams", type=int, default=2, help="Beam width for generation (default: 2).")

    args = parser.parse_args()
    ensure_parent_dir(args.output)
    lock_path = f"{os.path.realpath(args.output)}.lock"
    with open(lock_path, "a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another annotation run is using output '{args.output}'")
        _run_annotation(args)


def _run_annotation(args):
    # =========================================================================
    # Pre-flight: ensure that directories for all output files exist before any
    # expensive processing begins.  This avoids discovering a bad path after
    # minutes of model loading or dataset creation.
    # =========================================================================
    ensure_parent_dir(args.output)
    # The reject file defaults to the output path with a ".rejects.txt" suffix
    # so that it lives alongside the main GFF3 output for easy discovery.
    reject_path = args.reject_output or f"{args.output}.rejects.txt"
    ensure_parent_dir(reject_path)

    # Verify input files exist early so the user gets an immediate error
    # message rather than waiting for downstream failures.
    if not os.path.exists(args.fasta_file):
        print(f"Error: FASTA file '{args.fasta_file}' not found.")
        sys.exit(1)
    if not os.path.exists(args.gff_file):
        print(f"Error: GFF file '{args.gff_file}' not found.")
        sys.exit(1)

    checkpoint_path = args.checkpoint_path or f"{args.output}.ckpt.json"
    ensure_parent_dir(checkpoint_path)
    run_identity = build_checkpoint_identity(
        args.fasta_file, args.gff_file, args.model, args.output, bed=args.bed, no_sort=args.no_sort,
        constrained=args.constrained, num_beams=args.num_beams, max_length=args.max_length, precision=args.precision,
    )
    db_path = _database_path(args.output, run_identity)
    reuse_db = args.resume and os.path.exists(db_path)
    start_index = 0
    output_size = None
    replay_legacy = False
    if args.resume:
        try:
            if not os.path.exists(checkpoint_path) and _has_annotation_records(args.output):
                raise ValueError(
                    f"Cannot --resume: checkpoint '{checkpoint_path}' does not exist, "
                    f"but output '{args.output}' already contains annotation records."
                )
            checkpoint = load_checkpoint(checkpoint_path, expected_identity=run_identity, allow_legacy=True)
            output_size = checkpoint.get("output_size")
            replay_legacy = output_size is None and os.path.isfile(checkpoint_path)
            if output_size is not None:
                if "model_revision" not in checkpoint:
                    raise ValueError(f"Checkpoint '{checkpoint_path}' is missing model_revision")
                start_index = checkpoint["completed"]
                if not os.path.isfile(args.output):
                    raise ValueError(f"Checkpoint has progress but output '{args.output}' is missing")
                size = os.path.getsize(args.output)
                if size < output_size:
                    final_sha = checkpoint.get("final_output_sha256")
                    if not final_sha or _sha256_file(args.output) != final_sha:
                        raise ValueError(f"Output '{args.output}' is shorter than the checkpoint's committed output")
                    output_size = size
            if reuse_db:
                _verify_database_identity(db_path, run_identity)
        except Exception as e:
            print(f"Error validating checkpoint for --resume: {e}", file=sys.stderr)
            sys.exit(1)

    # =========================================================================
    # STEP 1: Sort GFF3 using AGAT.
    # GFF3 files must be hierarchically sorted (gene → mRNA → exon/CDS) for
    # genome2GSFDataset to correctly group features into gene models.
    # Sorting is skipped when: (a) the user passes --no_sort, indicating the
    # GFF3 is already properly sorted, or (b) we are resuming and can reuse
    # the existing DuckDB (the sorted GFF was already consumed on the first run).
    # =========================================================================
    gff_to_use = args.gff_file
    temp_sorted_gff = None  # Track the temp file so we can clean it up later.

    if not args.no_sort and not reuse_db:
        agat_tool = check_agat_installed()
        if not agat_tool:
            print("Error: AGAT tool 'agat_convert_sp_gxf2gxf.pl' not found in PATH.")
            print("Please install AGAT (bioconda package 'agat') or use --no_sort if your GFF is already sorted.")
            sys.exit(1)

        # The sorted GFF is written to a temporary file (not in-place) so that
        # the original input GFF is never modified.  This temp file is cleaned
        # up in the finally block at the end of main().
        fd, temp_sorted_gff = tempfile.mkstemp(suffix=".sorted.tmp.gff3", dir=Path(db_path).parent)
        os.close(fd)
        try:
            sort_gff(args.gff_file, temp_sorted_gff, agat_tool)
        except BaseException:
            os.unlink(temp_sorted_gff)
            raise
        gff_to_use = temp_sorted_gff

    # =========================================================================
    # STEP 2: Create the DuckDB-backed dataset.
    # genome2GSFDataset reads the FASTA and (sorted) GFF3, extracts genomic
    # regions around each gene model, tokenizes the DNA sequences into the GSF
    # (Gene Structure Format) representation, and stores everything in a DuckDB
    # database for efficient random access during inference.
    # mode="predict" tells the preprocessor to prepare input-only records
    # (no target labels), suitable for inference rather than training.
    # =========================================================================
    if reuse_db:
        print(f"Resuming with existing database: {db_path}")
    else:
        print("Converting input data to Transgenic Dataset (DuckDB)...")
        try:
            with tempfile.TemporaryDirectory(prefix=".annotation-db-", dir=Path(db_path).parent) as staging:
                pending_db = str(Path(staging) / "dataset.duckdb")
                genome2GSFDataset(
                    genome=args.fasta_file,
                    gff3=gff_to_use,
                    db=pending_db,
                    anoType="bed" if args.bed else "gff",
                    mode="predict",
                )
                for key, path in (("fasta_sha256", args.fasta_file), ("gff_sha256", args.gff_file)):
                    if _sha256_file(path) != run_identity[key]:
                        raise ValueError(f"Input '{path}' changed while preparing the database")
                _record_database_identity(pending_db, run_identity)
                Path(db_path + ".wal").unlink(missing_ok=True)
                os.replace(pending_db, db_path)
        except Exception as e:
            # If dataset creation fails, clean up the temp sorted GFF before
            # exiting so we don't leave orphan files on disk.
            print(f"Error during dataset creation: {e}")
            if temp_sorted_gff and os.path.exists(temp_sorted_gff):
                os.remove(temp_sorted_gff)
            sys.exit(1)

    # =========================================================================
    # STEP 3: Initialize the DataLoader.
    # The DataLoader wraps an isoformDataHyena dataset (which reads from the
    # DuckDB) and yields batches of tokenized input sequences along with
    # metadata (gene model ID, chromosome, start/end coordinates).
    # A custom SkipSampler is used instead of the default sequential sampler so
    # that resumed runs can jump ahead to the first unprocessed sample without
    # re-iterating over already-completed items.
    # =========================================================================
    print("Initializing DataLoader...")
    try:
        # mode="inference" tells the dataset to return input tokens only
        # (no teacher-forced target sequences).
        ds = isoformDataHyena(
            db_path,
            mode="inference"
        )

        if start_index > len(ds):
            raise ValueError(f"Checkpoint completed {start_index} samples, but the dataset only has {len(ds)}")
        if args.resume and start_index and start_index == len(ds):
            # A previous run may have stopped after its last batch but before GFF3 cleanup.
            os.truncate(args.output, output_size)
            identity = {**run_identity, "model_revision": checkpoint["model_revision"]}
            _finalize_annotation(args.output, checkpoint_path, start_index, identity)
            if temp_sorted_gff:
                Path(temp_sorted_gff).unlink(missing_ok=True)
            if not args.keep_db:
                Path(db_path).unlink(missing_ok=True)
            print("Checkpoint indicates all samples processed; finalized GFF3.")
            return

        # -- SkipSampler --
        # A custom sequential sampler that begins iteration at `start_idx`
        # instead of 0.  This is the mechanism that makes resume work: the
        # DataLoader only yields samples from start_idx onwards, so the model
        # never re-processes samples that were already written to the output.
        class SkipSampler(torch.utils.data.Sampler):
            def __init__(self, data_source, start_idx=0):
                self.data_source = data_source
                self.start_idx = start_idx

            def __iter__(self):
                return iter(range(self.start_idx, len(self.data_source)))

            def __len__(self):
                return len(self.data_source) - self.start_idx

        sampler = SkipSampler(ds, start_index)

        # Assemble DataLoader keyword arguments.  pin_memory=True enables
        # faster host-to-device transfers when using CUDA.
        dl_kwargs = {
            "dataset": ds,
            "batch_size": args.batch_size,
            "sampler": sampler,
            "num_workers": args.num_workers,
            "pin_memory": True,
            "collate_fn": hyena_collate_fn,
        }
        if args.num_workers and args.num_workers > 0:
            # prefetch_factor controls how many batches each worker pre-loads.
            # A minimum of 2 ensures the GPU is never starved while waiting for
            # the next batch to be prepared.
            dl_kwargs["prefetch_factor"] = max(2, args.prefetch_factor)
            # persistent_workers keeps worker processes alive between batches,
            # avoiding the overhead of repeated process creation (especially
            # important because each worker must re-open the DuckDB connection).
            dl_kwargs["persistent_workers"] = True
            # CRITICAL: Use the 'spawn' multiprocessing context instead of the
            # default 'fork'.  Forking a process that has open DuckDB file
            # handles can cause deadlocks or corruption because DuckDB uses
            # internal locks that are not fork-safe.  'spawn' starts fresh
            # child processes that re-initialize all resources cleanly.
            try:
                dl_kwargs["multiprocessing_context"] = mp.get_context("spawn")
            except Exception:
                # Fall back silently if 'spawn' is not available on this
                # platform (unlikely on Linux, but defensive).
                pass
        dl = DataLoader(**dl_kwargs)
    except Exception as e:
        print(f"Error initializing DataLoader: {e}")
        if temp_sorted_gff and os.path.exists(temp_sorted_gff):
            os.remove(temp_sorted_gff)
        sys.exit(1)

    # Sanity check: an empty dataset usually means the GFF3 contained no 'gene'
    # features, or the chromosome names in the GFF3 don't match the FASTA
    # sequence headers (a common user error).
    if len(ds) == 0:
        print("Warning: Dataset is empty. Check if GFF3 contains 'gene' features matching the FASTA headers.")
        if temp_sorted_gff and os.path.exists(temp_sorted_gff):
            os.remove(temp_sorted_gff)
        sys.exit(0)

    # =========================================================================
    # STEP 4: Load the HuggingFace model and tokenizer.
    # The model is a Hyena-based sequence-to-sequence architecture that takes
    # tokenized genomic input and generates GSF-encoded gene structure
    # predictions.  trust_remote_code=True is required because the Hyena
    # architecture is defined in the model repository, not in the core
    # transformers library.
    # =========================================================================
    device = torch.device(args.device)
    if torch.cuda.is_available():
        # Disable TF32 (TensorFloat-32) for matrix multiplications.  TF32
        # trades off precision for speed by rounding FP32 mantissas to 10 bits.
        # For inference on genomic sequences, we prefer full FP32 precision to
        # avoid subtle numerical drift that could affect beam search ranking.
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            # "highest" precision maps to pure FP32 with no reduced-precision
            # fast paths.  Some older PyTorch builds may not support "highest",
            # in which case we fall back to "high" (which still avoids TF32).
            torch.set_float32_matmul_precision("highest")
        except Exception:
            torch.set_float32_matmul_precision("high")
        # Enable cuDNN auto-tuner.  This benchmarks multiple convolution
        # algorithms on the first call and caches the fastest one.  Because
        # genomic input lengths vary, the benefit is modest, but it helps
        # when many samples share similar lengths.
        torch.backends.cudnn.benchmark = True
    print(f"Loading model '{args.model}' on {device}...")

    try:
        model = AutoModel.from_pretrained(args.model, trust_remote_code=True)
        model_revision = getattr(model.config, "_commit_hash", None)
        checkpoint_identity = {**run_identity, "model_revision": model_revision}
        if output_size is not None or replay_legacy:
            load_checkpoint(checkpoint_path, expected_identity=checkpoint_identity, allow_legacy=True)
        model.eval()   # Set model to evaluation mode (disables dropout, etc.).
        model.to(device)
        if args.compile:
            try:
                # torch.compile with the default mode ("inductor") traces the
                # model and generates optimized kernels.  The "reduce-overhead"
                # mode is intentionally NOT used here because it aggressively
                # caches CUDA graphs, which break when input tensor shapes
                # change -- a common scenario in genomics where gene models
                # have highly variable lengths, causing frequent recompilation
                # that actually slows things down.
                model = torch.compile(model)
                print("Model compiled with torch.compile (default mode).")
            except Exception as e:
                # torch.compile may fail on older GPUs, unsupported ops, or
                # when the model uses dynamic control flow.  Falling back to
                # eager mode is always safe.
                print(f"Warning: torch.compile failed; continuing without compile: {e}")

        # Load the GSF tokenizer from the same model repository.  This
        # tokenizer is specific to the Gene Structure Format vocabulary and is
        # used to decode the model's integer output tokens back into GSF text.
        tokenizer_options = {"revision": model_revision} if model_revision else {}
        gffTokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, **tokenizer_options)

        # Fail fast on a tokenizer/checkpoint vocabulary mismatch: the
        # published checkpoints have vocab_size 272 (legacy tokenizer), while
        # the current repo's default GFF tokenizer builds 288 tokens. Encoding
        # with the larger vocabulary against the smaller embedding table
        # would produce out-of-range token ids.
        model_vocab_size = getattr(model.config, "vocab_size", None)
        if model_vocab_size is not None and len(gffTokenizer.get_vocab()) > model_vocab_size:
            raise ValueError(
                f"Tokenizer vocabulary ({len(gffTokenizer.get_vocab())} tokens) exceeds "
                f"the checkpoint's vocab_size ({model_vocab_size}). Load the tokenizer "
                f"from the checkpoint repository (AutoTokenizer.from_pretrained("
                f"'{args.model}', trust_remote_code=True)) or instantiate GFFTokenizer "
                f"with vocab_version='v1'."
            )
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)

    # =========================================================================
    # STEP 5: Inference loop.
    # For each batch, the model generates GSF-encoded predictions via beam
    # search with sampling.  Each prediction is decoded, cleaned of special
    # tokens, and converted to GFF3 format.  Valid predictions are appended to
    # the output file; unparsable ("hallucinated") predictions are logged to a
    # separate rejects file.  A checkpoint is saved after every batch so the
    # run can be resumed if interrupted.
    # =========================================================================
    print(f"Running inference on {len(ds)} samples...")

    if output_size is not None:
        # Discard a batch that was appended but never committed by the checkpoint.
        os.truncate(args.output, output_size)
    else:
        if replay_legacy:
            output_path = Path(args.output).resolve()
            backup = Path(tempfile.mkdtemp(prefix=f"{output_path.name}.legacy-", dir=output_path.parent))
            shutil.copy2(checkpoint_path, backup / "checkpoint.json")
            if output_path.is_file():
                shutil.copy2(output_path, backup / "output.gff3")
            print(f"Legacy checkpoint has no committed output size. Replaying from the start. Originals: {backup}")
        else:
            Path(checkpoint_path).unlink(missing_ok=True)
        with open(args.output, "wb") as stream:
            stream.write(GFF3_HEADER)
        _commit_output(args.output, checkpoint_path, 0, checkpoint_identity)

    processed = 0   # Total number of samples processed (including resumed).
    rejected = 0    # Count of predictions that failed GFF3 conversion.
    duplicates = 0  # Count of duplicate predictions (identical CDS coordinates).
    seen_fingerprints = {}  # {fingerprint: utr_span} for deduplication.

    # On resume, rebuild fingerprints from the existing output file so that
    # predictions already written are not duplicated in the appended output.
    if output_size is not None:
        gene_lines = []
        with open(args.output) as f:
            for line in f:
                line = line.rstrip("\n")
                if line.startswith("#"):
                    continue
                cols = line.split("\t")
                if len(cols) >= 9 and cols[2] == "gene":
                    # Flush the previous gene block
                    if gene_lines:
                        fp = get_cds_fingerprint(gene_lines)
                        if fp is not None:
                            utr = get_utr_span(gene_lines)
                            if fp not in seen_fingerprints or utr > seen_fingerprints[fp]:
                                seen_fingerprints[fp] = utr
                    gene_lines = [line]
                elif len(cols) >= 9:
                    gene_lines.append(line)
            # Flush the last gene block
            if gene_lines:
                fp = get_cds_fingerprint(gene_lines)
                if fp is not None:
                    utr = get_utr_span(gene_lines)
                    if fp not in seen_fingerprints or utr > seen_fingerprints[fp]:
                        seen_fingerprints[fp] = utr
        print(f"Resume: loaded {len(seen_fingerprints)} fingerprints from existing output")

    gsf_records = []
    inference_exc = None
    progress = None
    try:
        if args.resume:
            # When resuming, credit the already-completed samples to the
            # processed counter so that checkpoint values remain correct
            # (checkpoint stores cumulative processed count, not per-session).
            processed = start_index

        # The progress bar tracks only the remaining samples (total - already
        # processed) so the ETA is accurate for this session.  Setting
        # initial=0 ensures the bar starts from zero even though `processed`
        # may be non-zero.
        remaining = len(ds) - processed
        progress = tqdm(total=remaining, desc="Inference", initial=0)
        for batch in dl:
            # Move input tensors to the target device.  non_blocking=True
            # allows the transfer to overlap with other operations when using
            # pinned memory (pin_memory=True in the DataLoader).
            input_ids = batch[0].to(device, non_blocking=True)
            attention_mask = batch[1].to(device, non_blocking=True)
            window_lens = [int(e) - int(s) for s, e in zip(batch[5], batch[6])]

            # Metadata fields from the batch tuple (set by hyena_collate_fn):
            # batch[3]: geneModel IDs (tuple/list) -- unique identifier for each gene model
            # batch[4]: Chromosome names            -- e.g. "chr1", "scaffold_42"
            # batch[5]: Region Start coords         -- 0-based start of the genomic window
            # batch[6]: Region End coords            -- 0-based end of the genomic window

            # Run the model in inference mode.  torch.inference_mode() is
            # stricter than torch.no_grad(): it also disables version counting
            # on tensors and enables additional backend optimizations, yielding
            # a small speed improvement over no_grad alone.
            gen_kwargs = {}
            if getattr(args, "constrained", False):
                from transformers import LogitsProcessorList
                from transgenic.model.constrained_decoding import GSFGrammarLogitsProcessor
                gen_kwargs["logits_processor"] = LogitsProcessorList([GSFGrammarLogitsProcessor(
                    gffTokenizer,
                    window_lens,
                    num_beams=args.num_beams,
                    v2=(gffTokenizer.vocab_version in ("v2", "v3")),
                    v3=(gffTokenizer.vocab_version == "v3"),
                )])
            with torch.inference_mode():
                outputs = model.generate(
                    inputs=input_ids,
                    attention_mask=attention_mask,
                    num_return_sequences=1,   # One prediction per input sample.
                    max_length=args.max_length,  # Cap output length to prevent runaway generation.
                    num_beams=args.num_beams,    # Beam search width.
                    do_sample=not getattr(args, "constrained", False),  # sampling off under grammar constraints (deterministic beams)
                    **gen_kwargs,
                )
            # Decode the integer token IDs back to GSF text strings.
            # .detach().cpu().numpy() moves the tensor off the GPU and converts
            # to a numpy array, which is what the HuggingFace tokenizer expects.
            decoded = gffTokenizer.batch_decode(outputs.detach().cpu().numpy(), skip_special_tokens=True)

            # Process each prediction in the batch individually, because each
            # has its own metadata (chromosome, coordinates, gene model ID).
            for i, pred_raw in enumerate(decoded):
                # Strip residual special tokens that batch_decode may leave
                # behind (e.g. sentence boundary markers).  The "|</s>" pattern
                # is specific to the GSF tokenizer's end-of-sequence format.
                pred_clean = pred_raw.replace("|</s>", "").replace("</s>", "").replace("<s>", "")
                gsf_records.append((pred_clean, window_lens[i]))

                # Extract per-sample metadata from the batch.
                # When batch_size > 1, each metadata field is a tuple/list and
                # we index by `i` to get the value for this specific sample.
                gm_id = batch[3][i]
                chrom = batch[4][i]
                start_coord = batch[5][i]

                # Convert the cleaned GSF prediction string into GFF3 lines.
                # gffString2GFF3 parses the relative feature coordinates from
                # the GSF encoding and translates them to absolute genomic
                # coordinates using `chrom` and `start_coord`.  Internally it
                # converts from 0-based GSF offsets to 1-based GFF3 positions.
                # The GM= attribute is added to the GFF3 attributes column to
                # trace each output feature back to its source gene model.
                try:
                    gff_lines = gffString2GFF3(pred_clean, chrom, start_coord, f"GM={gm_id}")
                except Exception as err:
                    # -- Handling rejected / hallucinated predictions --
                    # The model may occasionally produce malformed GSF strings
                    # that gffString2GFF3 cannot parse (e.g. missing fields,
                    # impossible coordinates, or completely nonsensical output).
                    # Rather than crashing the entire run, we log the failure
                    # to a dedicated rejects file and continue with the next
                    # sample.  This is essential for large-scale annotation
                    # where a handful of bad predictions should not halt the
                    # processing of thousands of valid ones.
                    rejected += 1
                    # Build a metadata dictionary capturing everything needed
                    # to debug the rejection later.  The .item() call handles
                    # the case where gm_id is a 0-d tensor rather than a plain
                    # Python scalar.
                    meta = {
                        "gm_id": gm_id if not hasattr(gm_id, "item") else gm_id.item(),
                        "chrom": chrom,
                        "start": int(start_coord) if hasattr(start_coord, "__int__") else start_coord,
                        "pred_raw": pred_raw,
                        "pred_clean": pred_clean,
                        "error": f"{type(err).__name__}: {err}"
                    }
                    try:
                        # Append one JSON line per rejected sample.  Using
                        # append mode ("a") ensures concurrent or resumed runs
                        # accumulate all rejects in one file.
                        with open(reject_path, "a") as rej:
                            rej.write(json.dumps(meta) + "\n")
                    except Exception as log_err:
                        # If even the reject log fails (e.g. disk full),
                        # print a warning but do not crash.
                        print(f"Warning: failed to log rejected sample: {log_err}")
                    continue  # Skip to the next sample in this batch.

                # Valid v3 <empty> windows return [] and produce no gene rows (not a rejection).
                # Unparseable predictions return [""] (or [] when input wasn't <empty>).
                if not gff_lines:
                    if pred_clean.strip() == "<empty>":
                        continue
                    rejected += 1
                    continue
                if gff_lines == [""]:
                    rejected += 1
                    continue

                # Split into per-gene blocks so single- and multi-gene (<gene>)
                # predictions are fingerprinted and deduplicated per gene.
                gene_blocks = []
                cur_block = []
                for line in gff_lines:
                    cols = line.split("\t")
                    if len(cols) >= 9 and cols[2] == "gene":
                        if cur_block:
                            gene_blocks.append(cur_block)
                        cur_block = [line]
                    elif line:
                        cur_block.append(line)
                if cur_block:
                    gene_blocks.append(cur_block)

                # Deduplicate predictions by CDS coordinate fingerprint.
                # Two predictions with identical (chrom, strand, CDS coords)
                # represent the same gene predicted independently.  When a
                # duplicate is found, the version with longer total UTR span
                # is preferred (it captures more regulatory context).
                lines_to_write = []
                for block in gene_blocks:
                    fp = get_cds_fingerprint(block)
                    if fp is not None:
                        utr = get_utr_span(block)
                        if fp in seen_fingerprints:
                            if utr <= seen_fingerprints[fp]:
                                # New prediction has equal or shorter UTR; skip it.
                                duplicates += 1
                                continue
                            # New prediction has longer UTR; write it now and the
                            # superseded entry will be removed by dedup_gff3_file
                            # at the end of the run.
                            duplicates += 1
                        seen_fingerprints[fp] = utr
                    lines_to_write.extend(block)

                if lines_to_write:
                    # Append the successfully converted GFF3 lines to the output.
                    # Opening the file in append mode for each sample (rather than
                    # keeping a persistent file handle) ensures that data is flushed
                    # to disk promptly, which is important for resumability -- if
                    # the process is killed, all lines written so far are safe.
                    with open(args.output, "a") as f:
                        for line in lines_to_write:
                            f.write(line + "\n")

            # Update the cumulative processed count by the actual number of
            # samples in this batch (which may be less than batch_size for the
            # final batch).
            processed += len(batch[0])
            progress.update(len(batch[0]))
            # Persist the checkpoint after every batch.  This is the key to
            # resumability: if the process is interrupted, the checkpoint
            # records exactly how many samples were completed, and SkipSampler
            # will skip them on the next run.
            _commit_output(args.output, checkpoint_path, processed, checkpoint_identity)
            progress.set_postfix({"processed": processed})

    except Exception as e:
        # Track the failure so finally: cleanup executes before re-raising.
        inference_exc = e
        print(f"Error during inference loop: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()

    finally:
        # =====================================================================
        # Cleanup: always runs, whether inference completed normally, was
        # interrupted by an exception, or exited early.
        # =====================================================================
        if progress is not None:
            progress.close()

        # Remove the temporary sorted GFF3 file created in Step 1.  The
        # original input GFF is never modified, so this is safe to delete.
        if temp_sorted_gff and os.path.exists(temp_sorted_gff):
            os.remove(temp_sorted_gff)

        # Unless --keep_db was specified, remove the intermediate DuckDB
        # database.  Users may want to keep it for debugging or to avoid
        # re-running the expensive preprocessing step on subsequent runs.
        if not args.keep_db:
            if os.path.exists(db_path):
                try:
                    os.remove(db_path)
                    # Also remove the DuckDB write-ahead log if present.
                    if os.path.exists(db_path + ".wal"): os.remove(db_path + ".wal")
                except OSError as e:
                    print(f"Warning: Failed to cleanup database file: {e}")

    if inference_exc is not None:
        raise inference_exc

    # Final dedup cleanup: remove superseded gene blocks from the output
    # file.  During streaming writes, a prediction with longer UTR may have
    # replaced an earlier one in seen_fingerprints, leaving both versions in
    # the file.  This pass keeps only the last (longest-UTR) version.
    if os.path.exists(args.output):
        superseded = _finalize_annotation(args.output, checkpoint_path, processed, checkpoint_identity)
        if superseded:
            print(f"Cleanup: removed {superseded} superseded gene blocks from output")

    vocab_ver = getattr(gffTokenizer, "vocab_version", None)
    v3_mode = True if vocab_ver == "v3" else (False if vocab_ver in ("v1", "v2") else None)
    if gsf_records:
        gsf_summary = summarize_gsf_violations(gsf_records, v3=v3_mode)
        counts = gsf_summary["counts"]
        print(
            f"GSF grammar summary: {gsf_summary['grammar_valid_records']}/{gsf_summary['total_records']} grammar-valid "
            f"({gsf_summary['valid_records']}/{gsf_summary['total_records']} fully valid); "
            f"violations(malformed={counts['malformed']}, empty={counts['empty']}, "
            f"txnum={counts['txnum']}, boundary={counts['boundary']}, frame={counts['frame']}, "
            f"grammar_total={counts['grammar_violations']})"
        )

    # Print a summary of rejected predictions (if any) so the user knows to
    # review the rejects file.
    if rejected:
        print(f"Rejected {rejected} predictions; saved to {reject_path}")
    if duplicates:
        print(f"Removed {duplicates} duplicate predictions (identical CDS coordinates)")
    print(f"Done. Results saved to {args.output}")

if __name__ == "__main__":
    main()
