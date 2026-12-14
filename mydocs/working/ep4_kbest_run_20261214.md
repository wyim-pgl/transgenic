# Ep4 sequence-only structure ranking

The ranking pilot uses a fixed nine-species training panel, a separate dev panel, and the Step 3 Epoch 4 weights. The order and gates were registered in `1ab4d54`. Training and evaluation use existing data on pgl-gpu. The hash checks apply to those exact inputs.

## Inputs and reproduction

Use a fresh output root. Set `CODE` to the experiment checkout, `IDX` to the hash-verified Step 3 training manifest, and `WORK` to a new results directory. Run the following commands in order. The paths below refer to the installed pgl-gpu environment.

```bash
set -euo pipefail
A2=/home/pgl/scratch1/wyim/wp5_decode/a2
D="$A2/dev_rc_seggate_20261205"
DATA="$A2/step25_gate_20261202/data"
CLEAN="$A2/step4_eval_bundles/clean_eval_20261205"
BASE="$D/out/ep4_3727029_20261209"
CKPT="$A2/step3_biptr_v2_ep34_20261204/best_valid.pt"
P=/home/wyim/micromamba/envs/transgenic_wp5/bin/python
export S4_DIR="$A2/step4_unified_20261202"
export V2S_DIR="$A2/boundary_refine_20261107/frozen_v2"
export TRANSGENIC_REPO_DIR="$A2/src_head"
export HF_HOME=/home/wyim/lsativa_rerun/HFmodels
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$CODE/notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205"
"$P" rank_panel.py --a2 "$A2" --indices "$IDX" --out-dir "$WORK/input"
pred="$WORK/train_predictions"
"$P" eval_step2_dag_oof.py --ckpt "$CKPT" --repo-dir "$A2/src_head" \
    --config "$A2/src_head/configs/b6_400m_win_v3.json" \
    --run-holdout --use-rc-ensemble --w-rc 0.25 --max-bnd-boost 0.15 \
    --bench-name ep4_train --bench-label 'Frozen Ep4 training panel' \
    --holdout-jsonl "$WORK/input/train.jsonl" \
    --holdout-ev-npz "$DATA/evidence_train10k_sparse.npz" --helixer-holdout-gff "" \
    --holdout-cache-dir "$pred/fwd" --holdout-rc-cache-dir "$pred/rc" \
    --holdout-ens-cache-dir "$pred/ensemble" --out-dir "$pred"
CUDA_VISIBLE_DEVICES="" "$P" run_ep4_ranking.py \
    --train-jsonl "$WORK/input/train.jsonl" --train-cache "$pred/ensemble" \
    --train-evidence "$DATA/evidence_train10k_sparse.npz" \
    --dev-jsonl "$CLEAN/dev_multitier_t1clean_ev.jsonl" --dev-cache "$BASE/dev_ens_cache" \
    --workers 4 --out-dir "$WORK/pilot"
```

The first command selects train IDs, excludes Arabidopsis Chr4 and Chr5, and checks genomic overlap. The second command uses the existing bundle encoder's `--run-holdout` interface with the **training** JSONL. The last command uses CPU only. A model is exported as `winner.json` only when a trial passes the registered development gates.

## What is fitted

For each stop the decoder retains up to K eligible paths before the global nonoverlap decision. The score includes the best prefix before that gene. Training pairs a reference-matching CDS structure with same-strand overlapping alternatives. Each window with such pairs has equal mass in the pairwise logistic loss. A class-balanced binary loss calibrates candidate scores. Each loss contributes half. The regularization coefficient is 0.001.

The supervised fit uses reference targets only. The student fit adds hard teacher targets from frozen evidence-on predictions in training windows with nonzero evidence tracks. It assigns 25% of the loss to the teacher and 75% to the reference. Both inference paths use only the sequence-mode arrays. The trained component scores candidate structures. The Ep4 backbone remains fixed.

Dev compares K of 1, 3 and 5, score multipliers of 2, 8 and 32, and two selection rules. The anchor rule preserves the selected stop positions on each strand. Global selection maximizes combined scores over nonoverlapping paths. The original opposite-strand reconciliation applies to both. The 36 trials share the same dev windows. Their scores are development estimates.

## Frozen evaluation

For an eligible winner, freeze the file SHA-256 before running the separate evaluation. Supply both `--rank-model` and `--rank-model-sha256` to `eval_step2_dag_oof.py`, together with the same Ep4 paths and FWD+RC settings. Ranked outputs live under `rank_<file-sha256>/`. Use the matching verified Ep4 holdout cache paths and compare the fixed model with the archived baseline. Never use the ranked holdout result to select another trial.

## Development result and lock

The code is [899bcf3](https://github.com/wyim-pgl/transgenic/commit/899bcf3267c0b34dab43a16b994ae1b65e4f74a2). The registered selection chose K=5, score multiplier 32 and preserved stop positions, using only the reference labels. The [frozen model](ep4_kbest_20261214/winner.json) has file SHA-256 `a00e908a3e407a6286d7ba89fa76fd2293468cd1e608991854d438782f546fbd`. [Panel metadata](ep4_kbest_20261214/panel.json) pins all six exclusion panels and the train inputs. [Ordered training IDs](ep4_kbest_20261214/training_windows.tsv) retain the source coordinates without sequences. The training JSONL SHA-256 is `27be16d617b1decace38fb5ea85dd5a0910baae27594a92736638bf81fd10ba9`.

Of [36 trials](ep4_kbest_20261214/dev_trials.tsv), 12 met all gates. The highest raw F1 of 0.33523 lost two reference hits and was ineligible. The selected F1 was 0.33146 overall and 0.20690 on long windows. The best eligible student with teacher targets reached 0.32022 and 0.20690. The chosen model gained four exact chains, lost none, and kept the prediction count at 141. It held reference hits at 113/163, empty-window errors at 2/12 and short exact entries at 1/21. Single-exon exact entries increased from 10/41 to 13/41. [Full report](ep4_kbest_20261214/dev_report.json) includes all losses of correct chains and both sets of coefficients. The development panel informed selection.

## Reproducing the comparison

[Lock commit](https://github.com/wyim-pgl/transgenic/commit/f7ac33b249539b24866d645f28c291b8411088f0) contains the model, all dev decisions and train IDs. A comparison with the exact locked result must use the file digest below. Use the paths under Inputs and reproduction and the verified holdout caches. This command writes under a fresh assessment directory. The reported comparison uses only the de novo output. The shared evaluator also emits unchanged default evidence-mode inference on the holdout. The historical Ep4 evidence configuration preceded the later calibration and differs from the current default. Its results are excluded from the paired analysis.

```bash
"$P" eval_step2_dag_oof.py --ckpt "$CKPT" --repo-dir "$A2/src_head" \
  --config "$A2/src_head/configs/b6_400m_win_v3.json" --use-rc-ensemble \
  --w-rc 0.25 --max-bnd-boost 0.15 --rank-model "$WORK/pilot/winner.json" \
  --rank-model-sha256 a00e908a3e407a6286d7ba89fa76fd2293468cd1e608991854d438782f546fbd \
  --run-holdout --bench-name holdout --bench-label 'Established holdout' \
  --holdout-jsonl "$CLEAN/holdout_multitier_t1clean_fresh_ev.jsonl" \
  --holdout-ev-npz "$CLEAN/holdout_multitier_t1clean_fresh_ev.npz" \
  --helixer-holdout-gff "$D/out/helixer_holdout.gff3" \
  --holdout-cache-dir "$BASE/holdout_dense_cache" \
  --holdout-rc-cache-dir "$BASE/holdout_rc_dense_cache" \
  --holdout-ens-cache-dir "$BASE/holdout_ens_cache" \
  --run-chr4 --chrom Chr4 --chr4-modes de_novo \
  --out-dir "$WORK/assessment"
```

## Development diagnostics

The [candidate counts](ep4_kbest_20261214/dev_candidate_flow.tsv) use one entry per unique CDS chain per window. The rows partition these same 215 structures by window length, exon count or total CDS length. Sum rows within a single partition. The 41 single-exon and 21 short entries used in gating count repeated transcript annotations. Removing repeated CDS chains gives 36 single-exon and 17 short structures.

Of 215 reference chains, 103 were present in the raw top five at a stop. For those 103, 10 failed the positive score criterion alone, one failed the segment probability check alone and 12 failed both. Of the remaining 80, 11 had no selected stop on the correct strand and 10 more were absent from the final predictions. The selected model matched 59 chains. Twelve of the original 141 predictions changed, with four new matches and no lost matches. With these stops and filters, at most 69 reference chains appear among the alternatives. They can conflict with one another.

For CDS lengths below 300 bp, nine of 17 unique references reached the raw top five. Eight of those nine had a nonpositive score, four of which also failed the probability test. The other eight of 17 were absent before filtering. The minimum CDS lengths excluded two of those eight. A reranker using this filtered pool had only one correct short structure available, which the original decoder already selected.

To reproduce these counts, call `run_ep4_ranking.read_panel` on dev. Use `solve_strand_dag` with `top_k=5` and a candidate list on each strand. Convert reverse-oriented intervals to genomic coordinates. For each reference present in the list, check the sign of `path.gain` and call `filter_path` with a positive gain to test segment thresholds independently. Confirm that their intersection equals the actual filtered pool. For every retained path, compare its strand and `Candidate.span[1]` against the set of originally selected stops, then compare its CDS chain with the two final outputs.

## Window benchmarks

The [paired window results](ep4_kbest_20261214/window_comparison.tsv) cover 102 dev and 102 established holdout windows. Both are previously examined benchmarks. The holdout comparison used a fixed model. Each tier has 34 windows.

On the holdout there were 180 unique reference structures and 137 predictions. The model matched 65 structures versus 64 in Ep4, giving a transcript F1 of 0.41009 versus 0.40379. Helixer matched 59 with 227 predictions, giving 0.28993. Exactly one net match was gained in the 30,720 bp tier. The 61,440 and 129,024 bp tiers had unchanged transcript F1. The hit count remained 108/147, with false positives on 2/12 empty windows. This is a small observed change. It does not establish improvement across genomes.

## Verification and scope

The full suite ran in a clean clone with the sibling comparison fixtures. At the starting revision, 857 tests passed and 23 were skipped. The experiment revision passed 884, with the same 23 skips and three deprecation warnings. The evaluation host passed 64 focused tests plus 17 subtests. The default calls and gene features agreed on all 102 dev windows in each mode. The K=1 and K=3 lists matched the corresponding prefixes of the K=5 lists.

Training inputs came from the existing frozen Ep4 model on the lab GPU. Forward inference completed before the SSH stream ended during reverse inference. The partial reverse output was isolated. The complete reverse pass was repeated and all 13,824 cache archives passed integrity and ID checks. CPU fitting and the comparison used separate directories. No extra epochs, cluster training jobs or production deployment were needed.

The archived holdout de novo decoding time was 14.54 seconds. The observed time with K=5 was 77.33 seconds. This includes the additional paths and feature computation. The runs occurred at different times on the evaluation host, so these wall times indicate cost only.

## Chr4 result and decision

**Two of the three advancement checks passed.** The [registered protocol](https://github.com/wyim-pgl/transgenic/blob/1ab4d5429c505ac7018e6fdd8816abfa4cedec83/mydocs/plans/20261214_ep4_kbest.md) requires a reduction in missed genes. All 719 missed genes were unchanged. The [decision](ep4_kbest_20261214/advancement.tsv) keeps the current Ep4 baseline and leaves the unused test data sealed. No retuning took place on the holdout or Chr4. This is a diagnostic comparison of existing benchmarks.

[Chromosome scores](ep4_kbest_20261214/chromosome_comparison.tsv) use the same annotated Chr4 and 4,989 distinct reference CDS chains. K=5 matched 2,329 of 3,487 predictions, up from 2,279 of 3,486. Transcript F1 rose from 0.53782 to 0.54955. Helixer matched 2,872 of 4,186 with F1 0.62605. Holding the new prediction count fixed, 2,654 matches would exceed Helixer. That takes 325 additional net matches. If every new prediction were correct and all existing predictions were retained, it would take 472 additions.

Among 4,128 reference genes, K=5 corrected 65 and lost 15 previously correct genes, moving from 2,278 to 2,328. Of the 65 corrections, 57 were previously correct only in Helixer and eight were missed by both methods under the exact-structure criterion. Helixer retained 781 exclusive exact genes and K=5 had 238. Comparing unique transcript chains gives 66 gains and 16 losses. A gene can have multiple transcripts.

In [gene strata](ep4_kbest_20261214/gene_strata.tsv), single-exon genes gained 20 exact matches and multi-exon genes gained 30 net. For the 299 genes whose longest CDS was shorter than 300 bp the count stayed at 43, with one gain and one loss. Of those 299, 244 remained undetected. A gene is single-exon here when every coding transcript has a single CDS interval. The short groups overlap with exon strata.

### Independent checks

The run completed with exit code 0. All 604 tile IDs and coordinates matched the baseline. There were 530 valid nonempty calls, 74 empty calls and no invalid calls. The decoded strings changed on 239 tiles. Both the model identity and prediction hashes were checked. GFF comparison completed. The merged output had 3,487 genes, no duplicate gene or transcript IDs, no invalid coordinates, strand or phase, and no internal stops. There were 33 predictions spanning more than one reference gene, unchanged in count. [Audit and file digests](ep4_kbest_20261214/chr4_audit.json)

For each GFF3 file, group CDS records by transcript parent and chromosome. Compare unique, strand-specific sorted chains of inclusive coordinates. Count each reference gene once if any transcript matches. Independently check whether any of its CDS bases overlaps a prediction on the same strand. Zero overlapping bases defines a missed gene. These counts and transcript F1 reproduced the evaluator output. The reference GFF3 was byte-identical across all methods.

The exploratory paired block bootstrap assigns each chain to its lowest genomic CDS coordinate. Use 100,000 bp consecutive blocks including the final partial block, and resample all 186 blocks with replacement 10,000 times. Use NumPy default_rng with seed 20261214. Compute F1 from summed counts for each method in every draw. The 2.5th and 97.5th percentiles of the K=5 minus Ep4 difference were +0.00744 and +0.01611. K=5 minus Helixer ranged from −0.09161 to −0.06111. Repeating at 500,000 bp with 38 blocks gave +0.00721 to +0.01631 and −0.08951 to −0.06286. The calculation describes variation within this chromosome. It cannot establish generalization to independent genomes.

## Why the dev detection count did not move

[Dev missed-gene audit](ep4_kbest_20261214/dev_missed_genes.tsv) counts genes, with all coding transcripts of a gene grouped. For each gene missed in the final output, check both exact CDS structure and any same-strand CDS overlap at each stage of the pool. These are diagnostic upper bounds using reference labels.

The same 50 of 163 reference genes were missed before and after ranking. In the raw K=5 pool, 48 of those 50 genes overlapped at least one candidate and 19 had an exact candidate. No candidate overlapping any of these 50 genes had positive marginal gain. The positive-gain filter therefore removed every one of these opportunities before ranking. The raw pool also contained candidates in all 12 empty windows, compared with two windows after the filter. This rules out indiscriminate release of the filter as a way to preserve specificity. A separate diagnostic can test prediction of these additional structures using only train data and dev. This result does not identify how many of the 719 missed Chr4 genes have the same cause.

## Detection diagnostic

The [follow-up protocol](https://github.com/wyim-pgl/transgenic/blob/e520d6b31747ab63c5a2f914d39b707e2fde3d1d/mydocs/plans/20261214_ep4_detection.md) confines the diagnostic to train and dev. It does not change the earlier advancement decision. Use [141a525](https://github.com/wyim-pgl/transgenic/commit/141a525df9f1809c38be48cd969c0f5a9e1fe642) in the same environment with the original frozen K=5 model. The additional code has no holdout or chromosome evaluation option.

```bash
CUDA_VISIBLE_DEVICES="" "$P" run_ep4_detection.py --train-jsonl "$WORK/input/train.jsonl" \
    --train-cache "$WORK/train_predictions/ensemble" --frozen "$WORK/pilot/winner.json" \
    --dev-jsonl "$CLEAN/dev_multitier_t1clean_ev.jsonl" --dev-cache "$BASE/dev_ens_cache" \
    --workers 4 --out-dir "$WORK/detection"
```

Each raw candidate must have nonpositive marginal gain and a genomic span disjoint from all retained predictions on both strands. The added model uses the same training objective and the same feature definitions, expressing negative marginal scores as nonnegative deficits. It fits 1,844 training rows with 737,518 alternatives of which 616 match reference structures. The 460 reserved training rows include 36 empty windows. The earlier K=5 model saw all 2,304 training rows. The reserved rows only select a cutoff for additions and determine whether to keep the original probability filters.

An exhaustive comparison against 500 synthetic cases checked the calibration decisions. A second review examined 14,782 policy and cutoff combinations in 1,200 synthetic cases. Development measurements remain exploratory.

### Outcome on dev

Calibration selected the learned score alone. The [locked training decision](ep4_kbest_20261214/training_decision.json) had SHA-256 `b81d9e067999f936424ae3c431aec39ebe923fb1bf2e269847d3d71a9d5e69bd`. On the reserved rows the threshold added 69 calls including 28 exact matches, with no additional affected empty windows. The [independent count check](ep4_kbest_20261214/detection_check.tsv) applied the saved coefficients and cutoff directly to candidate features and reproduced both panels.

On dev K=5 produced 141 calls with 59 exact matches. The detector preserved them and added 22 calls, yielding 68 exact matches out of 163 predictions against 215 reference structures. [Transcript F1](ep4_kbest_20261214/dev_detection_comparison.tsv) increased from 0.33146 to 0.35979 overall and from 0.20690 to 0.22034 in 129,024 bp windows. Intron-chain F1 increased from 0.34343 to 0.37013. Hits rose from 113 to 124 of 163 reference genes. [Single-exon exact entries](ep4_kbest_20261214/dev_detection.json) rose from 13 to 16 of 41 and short entries from one to four of 21.

Of [22 new calls](ep4_kbest_20261214/dev_added_bases.tsv), nine matched a reference structure, two overlapped reference coding bases without an exact match and 11 had no same-strand coding overlap. One additional call fell in a window that already had a false positive. The number of affected empty windows remained two of 12. The additions covered 20,559 predicted CDS bases of which 6,252 matched a reference on the same strand. The 11 nonoverlapping calls accounted for 14,232 of 14,307 unmatched new bases. The longest covered 6,711 bases. CDS precision fell from 0.85313 to 0.79754, recall rose from 0.73836 to 0.76801 and base F1 fell from 0.79161 to 0.78250.

The development signal met its registered criteria. These figures describe the exploratory detector on dev only. Neither the holdout nor Chr4 was evaluated with it. The next research question is whether accounting for the cost of extra coding bases on training windows improves precision while retaining new exact calls. A new validation protocol would be needed before any independent comparison. The full suite including this diagnostic passed 892 tests with 23 skips and three deprecation warnings.
