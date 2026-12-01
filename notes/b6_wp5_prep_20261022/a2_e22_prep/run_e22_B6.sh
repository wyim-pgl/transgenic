#!/bin/bash
# B6 epoch 22 (A2_DECODE_MODES_PREREG_E22_20261130.md rev 1, sha256 in PREREG_SHA below): production probe/decode epochs
# 21-22 (runner_v2; checkpoints already fetched to ckpt_e22/B6), registered decode-mode audit on epoch_22 with the
# unchanged epoch-12 audit code, analysis vs the epoch-20 summary, four-arm refinement (frozen_v2; a further application of the frozen rules, not a prospective test) plus the
# frozen_r5 k 15 continuity result, then teacher-forced digit accuracy. A failed step of 3-5 stops the later ones of 3-5;
# the digit step (6) runs in any case after the checkpoint hashes are known. Inside steps() set -e is inactive (called
# in an || list), so every command there checks its own status.
set -euo pipefail
PREREG_SHA=${PREREG_SHA:?set PREREG_SHA to the fixed registration sha256}
A=/home/pgl/scratch1/wyim/wp5_decode/a2; R=$A/runner_v2; W=$A/run_e22_20261130; D=$A/run_e12_20261107/audit
F=$A/boundary_refine_20261107/frozen_r5; V=$A/boundary_refine_20261107/frozen_v2; T=$A/tf_digits_e22_20261130
PY=$HOME/micromamba/envs/transgenic_wp5/bin/python; CK=$A/ckpt_e22/B6
ROWS=/home/wyim/wp5/diag_20261024/diag_rows.jsonl; ROWS_SHA=e6841e7617cc68f90b6fce4c0d7f12891c6c83a1ca08689b033ef9239f9a6952
PREV=$A/run_e20_20261116/audit/summary.json; PREV_SHA=c2fc205ed520a85f522bdf980dad5a906c685dc4162998d80e0ffda66217323e
echo "$PREREG_SHA  $W/A2_DECODE_MODES_PREREG_E22_20261130.md" | sha256sum --quiet -c
echo "$PREV_SHA  $PREV" | sha256sum --quiet -c
(cd $R && sha256sum --quiet -c SHA256SUMS)
(cd $D && sha256sum --quiet -c SHA256SUMS)
(cd $F && sha256sum --quiet -c SHA256SUMS_r5)
(cd $V && sha256sum --quiet -c SHA256SUMS_v2)
(cd $T && sha256sum --quiet -c SHA256SUMS_tf)
for o in $W/audit $W/refine $W/refine_v2 $W/frozen_v2_tests.log $W/frozen_r5_tests.log $A/probe_B6_e22_20261130 \
         $T/e22.json $T/e22.records.jsonl $T/e22.log $T/e22.copy_split.txt $T/e22.last_digit_ci.json; do
  [ ! -e $o ] || { echo "output exists: $o; move aside first" >&2; exit 2; }
done
(cd $V && $PY -m pytest -q -p no:cacheprovider) > $W/frozen_v2_tests.log 2>&1 || { echo "frozen_v2 tests failed" >&2; exit 3; }
(cd $F && $PY -m pytest -q -p no:cacheprovider) > $W/frozen_r5_tests.log 2>&1 || { echo "frozen_r5 tests failed" >&2; exit 3; }
echo TESTS_OK $(date -Is)
H=$CK/HASHES.tsv
h() { awk -F'\t' -v p="$1" '$2==p{print $1}' "$H"; }
META=$(h epoch_22/meta.json); MODEL=$(h epoch_22/model.safetensors); COMP=$(h step_45094/meta.json)
[ ${#META} = 64 ] && [ ${#MODEL} = 64 ] && [ ${#COMP} = 64 ] || { echo "epoch_22 hashes missing" >&2; exit 6; }
echo "HASHES meta=$META model=$MODEL companion=$COMP"
export HF_HOME=/home/wyim/lsativa_rerun/HFmodels HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
main_rc=0
steps() {
  bash $R/run_a2_probe_epochs.sh B6 $CK $A/probe_B6_e22_20261130 $R/refs_B6.json 43044 45094 || return 5
  echo RUNNER_OK $(date -Is)
  mkdir -p $W/audit $W/refine $W/refine_v2 || return 5
  local rc
  (cd $D && $PY -u decision_audit_ckpt.py --out $W/audit/out \
    --ckpt-dir $CK/epoch_22 --meta-sha256 $META --model-sha256 $MODEL --companion-sha256 $COMP \
    --epoch-label epoch_22 \
    --base-run $A/probe_B6_e22_20261130/decode/epoch_22_txnum-v1/tile_results.jsonl \
    --cohort $D/COHORT_E12.json --cohort-sha256 bd2a64d6b9ab8d4e1137d31068834f42dd78d95e309f56ce053985a700773d98) \
    > $W/audit/audit.log 2>&1 && rc=0 || rc=$?
  echo AUDIT_RC=$rc | tee -a $W/audit/audit.log; [ $rc = 0 ] || return 7
  (cd $D && python3 analyze_modes.py $W/audit/out $ROWS --rows-sha256 $ROWS_SHA --prev-summary $PREV) \
    > $W/audit/summary.json 2> $W/audit/analyze.err && rc=0 || rc=$?
  echo ANALYZE_RC=$rc | tee -a $W/audit/audit.log; [ $rc = 0 ] || return 8
  (cd $V && python3 -I eval_refine_v2.py $W/audit/out $ROWS --rows-sha256 $ROWS_SHA --v2s v2s_rule.json) \
    > $W/refine_v2/result.json 2> $W/refine_v2/eval.err && rc=0 || rc=$?
  echo REFINE_V2_RC=$rc | tee $W/refine_v2/run.log; [ $rc = 0 ] || return 9
  (cd $F && python3 -I eval_refine.py $W/audit/out $ROWS --rows-sha256 $ROWS_SHA --k 15) \
    > $W/refine/result.json 2> $W/refine/eval.err && rc=0 || rc=$?
  echo REFINE_R5_RC=$rc; [ $rc = 0 ] || return 10
}
steps || main_rc=$?
echo MAIN_RC=$main_rc $(date -Is)
(cd $T && $PY -u tf_digits.py e22 $CK/epoch_22 $H epoch_22 step_45094 $T/e22.json > e22.log 2>&1 \
  && python3 copy_split_e22.py > e22.copy_split.txt && python3 -I last_digit_ci_e22.py e22.records.jsonl > e22.last_digit_ci.json) \
  && tf_rc=0 || tf_rc=$?
echo TF_DIGITS_RC=$tf_rc
echo E22_DONE $(date -Is)
[ $main_rc = 0 ] && [ $tf_rc = 0 ]
