#!/usr/bin/env bash
# Run Step 3 Multi-Tier DDP on CloudBank EC2 (4x/8x A100/H100 80GB, or 48GB L40S with FREEZE_HYENA_TO_2=1).
# Automatically syncs checkpoints to S3 periodically and optionally shuts down the EC2 VM on exit.
#
# Example:
#   WORK_ROOT=/opt/dlami/nvme/transgenic S3_CKPT_URI=s3://your-bucket/transgenic-step3/runs \
#   EPOCHS=5 GRAD_ACCUM=12 AUTO_SHUTDOWN=1 bash run_step3_cloudbank.sh
set -euo pipefail

WORK_ROOT="${WORK_ROOT:-/opt/dlami/nvme/transgenic}"
if [ ! -d "$WORK_ROOT" ]; then WORK_ROOT="$HOME/transgenic_work"; fi
ENV_NAME="${ENV_NAME:-transgenic_wp5}"
PY="${PY_BIN:-$HOME/micromamba/envs/$ENV_NAME/bin/python}"
TORCHRUN="${TORCHRUN_BIN:-$HOME/micromamba/envs/$ENV_NAME/bin/torchrun}"

NGPUS="${NGPUS:-$(nvidia-smi --list-gpus | wc -l)}"
EPOCHS="${EPOCHS:-5}"
GRAD_ACCUM="${GRAD_ACCUM:-12}"   # 8 GPUs * 12 = 96 effective batch (use 24 for 4 GPUs)
P_DENOVO="${P_DENOVO:-0.65}"
SAVE_EVERY="${SAVE_EVERY:-1000}"
FREEZE_HYENA_TO_2="${FREEZE_HYENA_TO_2:-0}"  # Set 1 for 48 GB GPUs (L40S / A6000)
S3_CKPT_URI="${S3_CKPT_URI:-}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"

OPS_DIR="$WORK_ROOT/ops/step3_biptr_v2_20261202"
REPO_DIR="$WORK_ROOT/repo_b6_a2_a4b37ca"
OUT_DIR="$WORK_ROOT/runs/step3_biptr_v2_cloudbank"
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
export STEP3_OPS_DIR="$OPS_DIR"
export STEP3_REPO_DIR="$REPO_DIR"
export PYTHONPATH="$OPS_DIR:$REPO_DIR/src:$REPO_DIR"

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
  "$OPS_DIR/run_ddp_with_opts.py" \
  --config "$REPO_DIR/configs/b6_400m_win_v3.json" \
  --bindings "$WORK_ROOT/b6_prep_20260925/bindings/train_v1.cloudbank.json" \
  --e22-safetensors "$WORK_ROOT/runs/b6_a2_bridge/B6/epoch_22/model.safetensors" \
  --v2-ckpt "$OPS_DIR/step25v2_best_dev.pt" \
  --manifest "$OPS_DIR/step3_t1_clean_indices.json" \
  --output-dir "$OUT_DIR" \
  --epochs "$EPOCHS" \
  --grad-accum "$GRAD_ACCUM" \
  --p-denovo "$P_DENOVO" \
  --save-every "$SAVE_EVERY" \
  --resume auto \
  "${EXTRA_FLAGS[@]}" 2>&1 | tee -a "$OUT_DIR/train.log"
