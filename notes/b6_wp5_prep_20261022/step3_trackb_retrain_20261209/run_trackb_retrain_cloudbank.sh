#!/usr/bin/env bash
# Run Step 3 Track B Dense-Head DDP Retraining on CloudBank EC2 (4x/8x A100/H100 80GB, or 48GB L40S with FREEZE_HYENA_TO_2=1).
set -euo pipefail

WORK_ROOT="${WORK_ROOT:-/opt/dlami/nvme/transgenic}"
if [ ! -d "$WORK_ROOT" ]; then WORK_ROOT="$HOME/transgenic_work"; fi
ENV_NAME="${ENV_NAME:-transgenic_wp5}"
TORCHRUN="${TORCHRUN_BIN:-$HOME/micromamba/envs/$ENV_NAME/bin/torchrun}"

NGPUS="${NGPUS:-$(nvidia-smi --list-gpus | wc -l)}"
EPOCHS="${EPOCHS:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-12}"
P_DENOVO="${P_DENOVO:-0.65}"
HYENA_UNFREEZE_FROM="${HYENA_UNFREEZE_FROM:-4}"
TIER_129K_WEIGHT="${TIER_129K_WEIGHT:-2}"
SAVE_EVERY="${SAVE_EVERY:-500}"
FREEZE_HYENA_TO_2="${FREEZE_HYENA_TO_2:-0}"
S3_CKPT_URI="${S3_CKPT_URI:-}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"

BASE_OPS="$WORK_ROOT/ops/step3_biptr_v2_20261202"
OPS_DIR="$WORK_ROOT/ops/step3_trackb_retrain_20261209"
REPO_DIR="$WORK_ROOT/repo_b6_a2_a4b37ca"
WARM_CKPT="${WARM_CKPT:-$WORK_ROOT/runs/step3_biptr_v2_ep34_20261204/best_valid.pt}"
OUT_DIR="$WORK_ROOT/runs/step3_trackb_retrain_cloudbank"
mkdir -p "$OUT_DIR"

export PATH="$HOME/.local/bin:$PATH"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME="$REPO_DIR/HFmodels"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NCCL_DEBUG=WARN
export OMP_NUM_THREADS=8
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export B6_OBS_CACHE_REQUIRE_PREBUILT=1
export STEP3_OPS_DIR="$BASE_OPS"
export STEP25_OPS_DIR="$BASE_OPS"
export STEP3_REPO_DIR="$REPO_DIR"
export PYTHONPATH="$OPS_DIR:$BASE_OPS:$REPO_DIR/src:$REPO_DIR"

SYNC_PID=""
cleanup() {
  local rc=$?
  set +e
  if [ -n "$SYNC_PID" ]; then kill "$SYNC_PID" 2>/dev/null || true; fi
  if [ -n "$S3_CKPT_URI" ] && command -v aws >/dev/null 2>&1; then
    echo "[Final S3 sync -> $S3_CKPT_URI]"
    aws s3 sync "$OUT_DIR" "$S3_CKPT_URI" --exclude "*.pt.tmp" --only-show-errors || true
  fi
  if [ "$AUTO_SHUTDOWN" = "1" ]; then
    echo "AUTO_SHUTDOWN=1 -> powering off VM in 15s (cancel with sudo shutdown -c) ..."
    sleep 15
    sudo shutdown -h now
  fi
  exit "$rc"
}
trap cleanup EXIT

if [ -n "$S3_CKPT_URI" ] && command -v aws >/dev/null 2>&1; then
  (
    while true; do
      sleep 900
      aws s3 sync "$OUT_DIR" "$S3_CKPT_URI" --exclude "*.pt.tmp" --only-show-errors || true
    done
  ) &
  SYNC_PID=$!
fi

EXTRA_FLAGS=()
if [ "$FREEZE_HYENA_TO_2" = "1" ]; then
  EXTRA_FLAGS+=(--freeze-hyena-to-2)
fi

cd "$REPO_DIR"
"$TORCHRUN" --standalone --nproc_per_node="$NGPUS" \
  "$OPS_DIR/train_step3_trackb_ddp.py" \
  --config "$REPO_DIR/configs/b6_400m_win_v3.json" \
  --bindings "$WORK_ROOT/b6_prep_20260925/bindings/train_v1.cloudbank.json" \
  --e22-safetensors "$WORK_ROOT/runs/b6_a2_bridge/B6/epoch_22/model.safetensors" \
  --v2-ckpt "$WARM_CKPT" \
  --manifest "$BASE_OPS/step3_t1_clean_indices.json" \
  --output-dir "$OUT_DIR" \
  --epochs "$EPOCHS" \
  --grad-accum "$GRAD_ACCUM" \
  --p-denovo "$P_DENOVO" \
  --hyena-unfreeze-from "$HYENA_UNFREEZE_FROM" \
  --unfreeze-evidence-proj \
  --tier-129k-weight "$TIER_129K_WEIGHT" \
  --save-every "$SAVE_EVERY" \
  --resume auto \
  "${EXTRA_FLAGS[@]}" 2>&1 | tee -a "$OUT_DIR/train.log"
