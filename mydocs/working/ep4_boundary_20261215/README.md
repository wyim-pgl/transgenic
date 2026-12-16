# Ep4 boundary and short-gene experiment

[Registered plan](https://github.com/wyim-pgl/transgenic/blob/0654d6f9a56cfb3e288d02e0fa446a936e9867bd/mydocs/plans/20261215_ep4_boundary.md). The sequence-only Ep4 encoder and K=5 coefficients stay fixed. The two new passes update only additive corrections to the coding-region and boundary logits. The deployed decoder and user-facing default model remain unchanged.

## Confirmation of the earlier intersection

[One-shot panel comparisons](consensus.tsv) · [Details](consensus.json)

On valid240, 25 additions yielded eight new exact structures. Transcript F1 rose from 0.3299 to 0.3451 and hits rose from 147 to 157. The number of empty windows with predictions rose from two to five out of 52, while base precision decreased by 3.19 percentage points. Both changes violated the declared requirements. On cohort180, 11 additions yielded five exact structures, F1 rose from 0.3741 to 0.3879, and hits rose from 122 to 129. Cohort180 contained no empty controls. The consensus did not pass both panels and will not be used in the head comparison.

## Input audit

A read-only copy of the frozen B6 database on the lab GPU host matched SHA-256 `6583b1b202c4c5b93b88f893e6c15f267a5ec54f0c2db675b29466071f15111c`. The training windows came only from the Step 3 training IDs. There were no overlaps with dev, valid240, cohort180 or the established holdout by ID or genomic coordinate. The manifest SHA-256 was `3403df301351439cc921dc7b0599f6e528d9853e59eadaf5dfc6336871be53f1`. The 995 exported parts were each read and checked for hash, ID uniqueness and sequence length. They contain 94,780 windows of length 30,720, 60,743 of length 61,440 and 35,285 of length 129,024. This is 190,808 rows with 11,196,303,360 base positions including overlaps and reverse complements.

[Target counts](target_counts.json) describe the stored labels across rows. A short transcript has fewer than 300 coding bases. An annotated position may occur in more than one row. All positive boundaries and short coding spans are retained. High scoring negative boundaries are forced in at one per 1,024 bases. For each remaining stratum per window we sample about one position per 96 bases without replacement, with inverse probability weights. The last coordinate is a boundary only. These are sampled training positions and all registered windows are included.

## Precision and safeguards

- [Feature extraction](https://github.com/wyim-pgl/transgenic/commit/fffd8881f17ac1be941328e4c067114159eff533) uses the original CUDA BF16 autocast path. The features and teacher-free original logits are stored as raw BF16 bits in 16-bit integer arrays without conversion to integer magnitudes. The frozen DNA tokenizer supplies the lookup for both canonical and ambiguous bases. The three batch sizes are 8, 4 and 2 in ascending length order.
- The PyTorch runtime reported FP32 matrix multiplication precision `highest` and allowed TF32 in cuDNN. We did not profile individual kernels. The BLAS backend and compilation mode were left unchanged. No throughput claim relies on a nominal device peak.
- [Training](https://github.com/wyim-pgl/transgenic/commit/a2830cdaad160f0d86cc6e34dac16734505600a6) uses FP32 for the small correction network, optimizer and loss. It verifies all bfloat16 exponents, terminal masking, mandatory positions, digests and ID membership before updating. The correction starts at zero, with outputs bounded by ±2. Coding boundaries have a multiplier of 1.25, increased to 3 for short sites. Short-site coding bases have a multiplier of 2. Original class weights and the 0.75 segmentation coefficient apply. A 0.02 squared change penalty anchors the logits. No TF32 override or compiler tuning was introduced.
- Runtime file hashes are in [runtime.sha256](runtime.sha256). The reference artifacts and prior results are kept separate. This is an internal diagnostic using previously examined validation panels.

## Reproduction

Use the verified lab GPU environment, original inference configuration and paths in [the earlier protocol](../ath_step3_overlap_20261215/reproduce.md). Set `A2` to the evaluation assets root, `R` to an empty output directory, `RUN` to the original K=5 training directory, `NEW` to the cost calibration directory and `BASE` to the archived Ep4 evaluation directory. Provide `$R/input/corpus.db` as a read-only copy. Execute from the directory containing the experiment scripts.

```bash
umask 077
"$P" -m unittest -q test_boundary_inputs
"$P" boundary_inputs.py --a2 "$A2" --db "$R/input/corpus.db" --indices "$RUN/input/step3_t1_clean_indices.json" --out "$R/input/train"
"$P" ep4_consensus.py --a2 "$A2" --base "$BASE" --previous "$RUN" --policy "$NEW/fit/policy.json" --out "$R/consensus.json"
umask 077
"$P" boundary_features.py --a2 "$A2" --train "$R/input/train" --out "$R/features" --digest 6119b76faa188639e433b3a8b77a58d994ebd0f5a3ab4ddc2ae49fa056493814 --probe
umask 077
"$P" boundary_features.py --a2 "$A2" --train "$R/input/train" --out "$R/features" --digest 6119b76faa188639e433b3a8b77a58d994ebd0f5a3ab4ddc2ae49fa056493814
"$P" train_boundary_heads.py --train "$R/input/train" --features "$R/features" \
    --indices "$RUN/input/step3_t1_clean_indices.json" --out "$R/trained"
```
