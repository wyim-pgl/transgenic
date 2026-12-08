# Example Files

Example prediction, script, and validation files for TransGenic.

## Generation Modes

TransGenic supports three annotation generation modes:

| Mode | Description | Example Command |
|---|---|---|
| **de novo** | Generates full GSF structures conditioned only on genomic DNA (`transgenic*M` variants). | `python src/run_genome_annotation.py examples/ATH_Chr4.fas examples/ATH_Chr4.sorted.gff3 -o chr4_denovo.gff3 --no_sort --device cuda` |
| **reference-prompted** | Seeds the decoder with the first transcript from a sorted reference GFF3 to predict alternative isoforms (`transgenic*Mprompt` variants). | `python examples/prompt_mode.py --genome examples/ATH_Chr4.fas --gff examples/ATH_Chr4.sorted.gff3 --output chr4_ref_prompted.gff --batch-size 1` |
| **self-prompted (two-stage)** | Runs de novo prediction first and feeds the predicted primary transcript back into `prompt_mode.py` for ab initio isoform completion (`transgenic*M_prompt_denovo` variants). | `bash examples/run_self_prompted.sh examples/ATH_Chr4.fas examples/ATH_Chr4.sorted.gff3 chr4_self` |

> **Warning (`--batch-size 1` required in completion mode):** `examples/prompt_mode.py` (used by both reference-prompted and self-prompted modes) must be run with `--batch-size 1`. Because each locus's first-transcript GSF prompt prefix has a different token length, `batch_size > 1` right-pads `decoder_input_ids`, corrupting the GSF prefix and silently emptying output.

## Files (not tracked in git)

| File | Size | Description |
|------|------|-------------|
| `TAIR10_validation_labels.gff3` | 7.2 MB | Reference annotations |
| `TAIR10_validation_prediction.gff3` | 4.7 MB | TransGenic predictions |
| `TAIR10_gffcmp.annotated.gtf` | 4.1 MB | GFFCompare annotated output |

## Download

These files are available from the project's data repository or can be generated using the revision pipeline:

```bash
# Run AS evaluation pipeline to generate comparison files
bash revision/scripts/05_run_full_analysis.sh <your_prediction.gtf>
```

## Contact

For access to example files, contact the repository maintainer.
