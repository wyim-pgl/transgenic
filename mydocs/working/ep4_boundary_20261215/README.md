# Ep4 boundary and short-gene experiment

[Registered plan](https://github.com/wyim-pgl/transgenic/blob/0654d6f9a56cfb3e288d02e0fa446a936e9867bd/mydocs/plans/20261215_ep4_boundary.md). The sequence-only Ep4 encoder and K=5 coefficients stay fixed. The two new passes update only additive corrections to the coding-region and boundary logits. The deployed decoder and user-facing default model remain unchanged.

## Decision after the two training passes

**No candidate met all criteria.** Keep the original Ep4 configuration and the existing K=5 comparison. The highest development score came from epoch 1 at full correction. No new model was selected for holdout or chromosome scoring. The test data remained reserved.

- [Dev decisions](dev_decisions.tsv) record the control and all four planned conditions. Epoch 1 at full strength increased transcript F1 from 0.33146 to 0.37696. The model matched 72 of 215 reference structures with 167 predictions. It retained all 59 previously correct structures and gained 13. The full corrections at epochs 1 and 2 both exceeded the earlier exploratory 0.3656 development score. This is a comparison on reused development data.
- Hits rose from 113 to 126 of 163 genes. Empty-window errors stayed at 2/12. Single-exon matches rose from 13 to 15 of 41 transcript entries. Short matches rose from 1 to 3 of 21 entries. These subgroup counts retain repeated annotations. Transcript F1 uses unique coding chains within each window.
- Compared with K=5, epoch 1 at full strength increased intron-chain F1 from 0.34343 to 0.38272 and base F1 from 0.79161 to 0.81315. Base recall rose from 0.73836 to 0.80753. Base precision fell from 0.85313 to 0.81885, below the specified 0.828.
- [Length-specific measurements](dev_by_length.tsv) show that the 30,720 and 61,440 bp groups each gained six exact structures. For 129,024 bp, the full correction increased matches from 12 to 13 of 73 and predictions from 43 to 54. That change lowered transcript F1 from 0.20690 to 0.20472. All four conditions missed the long-window requirement. Only epoch 1 at half strength met the base precision floor.
- In the [call audit](structure_changes.tsv), 27 structures were new and 16 were dropped in the longest group for epoch 1 at full strength. One new structure matched exactly, 14 partly overlapped coding sequence on the same strand and 12 had no such overlap. No previously correct long-window chain was lost. Count differences are relative to the original K=5 calls. Changed calls can be replacements of previous predictions. The number of bases in whole new calls differs from the gain in previously uncovered positions.
- [Exploratory paired window resampling](paired_tx.tsv) used the same window IDs for both methods, stratified by length and empty status, with 10,000 draws and NumPy seed 20261216. The 2.5th and 97.5th percentiles of the epoch 1 full-strength F1 difference were +0.00308 and +0.09105. Selection, shared loci and the four comparisons limit interpretation. This interval does not qualify the method for the holdout.

## What the long-window deficit means

With 54 predictions and 73 references, a 14th exact match would put the longest group above the K=5 control. With 13 matches, at most 52 predictions could remain above that control. At fixed matched bases, the overall precision requirement would require 2,298 fewer nonmatching predicted bases. These are arithmetic breakpoints. They have no role in setting thresholds on dev. A future experiment could test training-only discrimination of new long-window calls while preserving gains at shorter lengths.

## Run and verification

- Feature extraction on one lab RTX 4090 took 17 h 33 min 40 s. [Per-length statistics](feature_summary.tsv) exclude startup and shutdown. One allocator warning occurred on switching to longer inputs. All 995 files, 190,808 row IDs and 151,093,004 sampled positions passed the cache audit. The extraction completed with exit code zero. Both FP32 passes, including the full pre-update audit, took 2 min 35 s. No DeltaAI training job was submitted.
- The [training history](trained/training.json) pins hashes, data order and both checkpoint digests. Each epoch used all 190,808 windows exactly once in 1,988 updates. The [mean objective](epochs.tsv) decreased from 0.40687 to 0.40307. The two small checkpoints are saved under `trained/` in the experiment directory on the evaluation host. Both reloaded with all 19,350 trainable values finite and in FP32.
- The [training lock](https://github.com/wyim-pgl/transgenic/commit/43191d920c13a4f8b3897394dab708adf8ceb3c9) preceded [scoring](score/dev/report.json). Both original score arrays reproduced on all 102 windows. The evaluation processed all 408 changed score files and recomputed predicted structures for all five conditions. A separate count check verified the transcript numerator and denominators, coding-base precision and F1, hit counts and lost and gained matches.
- The final software suite passed 935 tests, with 25 skips and three existing deprecation warnings. The two additional skips require PyTorch and passed on the evaluation host, where 36 focused tests passed. The initial software baseline passed 913 tests with 23 skips. No change was made to the BLAS or compiler settings during the run.

## Confirmation of the earlier intersection

[One-shot panel comparisons](consensus.tsv) · [Details](consensus.json)

On valid240, 25 additions yielded eight new exact structures. Transcript F1 rose from 0.3299 to 0.3451 and hits rose from 147 to 157. The number of empty windows with predictions rose from two to five out of 52, while base precision decreased by 3.19 percentage points. Both changes violated the declared requirements. On cohort180, 11 additions yielded five exact structures, F1 rose from 0.3741 to 0.3879, and hits rose from 122 to 129. Cohort180 contained no empty controls. The consensus did not pass both panels and was not used in the head comparison.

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

The experiment root on pgl-gpu is `/home/pgl/scratch1/wyim/wp5_decode/a2/ep4_boundary_20261215`. The recorded code reproduces the runtime checks and expects the original digests. Use the following call with the archived checkpoints. A new embedding cache or training run requires its own hashes.

```bash
"$P" eval_boundary_heads.py --a2 "$A2" --base "$BASE" \
    --frozen "$RUN/pilot/winner.json" --trained "$R/trained" \
    --out "$R/score" --sha256 28060d19679338f1e533037ede9a8cb5498e849900730bd162ca893d03f9fa84 --panel dev
```

This is the terminal step for this run. The selected field in the dev record is null.
