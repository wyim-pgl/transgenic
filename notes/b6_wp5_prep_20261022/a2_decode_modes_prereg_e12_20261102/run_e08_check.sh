#!/bin/bash
# Epoch-8 reproduction check of decision_audit_ckpt.py / analyze_modes.py (expect P 21/48, R' = R 32/48, R2 33/48).
set -u
D=/home/pgl/scratch1/wyim/wp5_decode/a2/audit_modes_v2_20261102
A=/home/pgl/scratch1/wyim/wp5_decode/a2
export HF_HOME=/home/wyim/lsativa_rerun/HFmodels HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd $D && sha256sum -c SHA256SUMS || exit 9
$HOME/micromamba/envs/transgenic_wp5/bin/python -u decision_audit_ckpt.py --out $D/check_e08/out \
  --ckpt-dir $A/ckpt_e678/B6/epoch_08 \
  --meta-sha256 9c89d90bae128dcc32864381a5f5ceecfa461dfa3f97fb83c4b85a52a10a297c \
  --model-sha256 7991095f1ee3b8ecf2537c5c7ce0ebd8a8e795284dd93d3ef54cdaffbfd8fab7 \
  --companion-sha256 3b151ceae87cdfc6cc67b294a8a059bcd09b716a4bc55ba73d165a7784e002b5 \
  --epoch-label epoch_08 \
  --base-run $A/probe_B6_e678_20261102/decode/epoch_08_txnum-v1/tile_results.jsonl \
  --cohort $D/COHORT_E12.json --cohort-sha256 bd2a64d6b9ab8d4e1137d31068834f42dd78d95e309f56ce053985a700773d98 \
  > $D/check_e08/audit.log 2>&1; echo AUDIT_RC=$? >> $D/check_e08/audit.log
python3 analyze_modes.py $D/check_e08/out /home/wyim/wp5/diag_20261024/diag_rows.jsonl --rows-sha256 e6841e7617cc68f90b6fce4c0d7f12891c6c83a1ca08689b033ef9239f9a6952 \
  --prev-summary $A/decision_audit_e08_20261102/summary.json > $D/check_e08/summary.json 2> $D/check_e08/analyze.err
echo ANALYZE_RC=$? >> $D/check_e08/audit.log
