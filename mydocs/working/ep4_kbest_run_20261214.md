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
