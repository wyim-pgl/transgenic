#!/bin/bash
# Step 3 Track B Dense-Head 4-GPU DDP Retraining on DeltaAI ghx4
# Warm-started from Epoch 4 best_valid.pt (step3_biptr_v2_ep34_20261204/best_valid.pt).
#SBATCH --job-name=step3-trackb
#SBATCH --account=bilv-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --time=1-12:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --exclude=gh062,gh093
#SBATCH --no-requeue
#SBATCH --output=/work/nvme/bilv/wcyim/transgenic/runs/step3_trackb_retrain_20261209/slurm-%j.out

set -euo pipefail

_descendants() { local p; for p in $(pgrep -P "$1" 2>/dev/null); do echo "$p"; _descendants "$p"; done; }
_ranks() {
  local p c
  for p in $(_descendants "$TRAIN_PID"); do
    c=$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null) || continue
    case "$c" in *train_step3_trackb_ddp.py*) ;; *) continue;; esac
    case "$c" in *torchrun*|*"bash -c"*) continue;; esac
    echo "$p"
  done
}
launch_and_wait() {
  local TRAIN_PID TRAIN_RC=0 R
  "$@" &
  TRAIN_PID=$!
  trap 'trap "" USR1; R=$(_ranks); echo "USR1: SIGTERM to TrackB ranks: ${R:-NONE FOUND}"; for p in $R; do kill -TERM "$p" 2>/dev/null || true; done' USR1
  while :; do
    if wait "$TRAIN_PID"; then TRAIN_RC=0; break; else TRAIN_RC=$?; fi
    kill -0 "$TRAIN_PID" 2>/dev/null || break
  done
  trap - USR1
  return "$TRAIN_RC"
}

WORK=/work/nvme/bilv/wcyim/transgenic
REPO_DIR="$WORK/repo_b6_a2_a4b37ca"
BASE_OPS="$WORK/ops/step3_biptr_v2_20261202"
OPS_DIR="$WORK/ops/step3_trackb_retrain_20261209"
RUN_HOST="${OUT_DIR:-$WORK/runs/step3_trackb_retrain_20261209}"
case "$RUN_HOST" in
  "$WORK"/*) RUN_CONT="/work/${RUN_HOST#"$WORK"/}" ;;
  *) echo "OUT_DIR must be inside $WORK (mounted at /work): $RUN_HOST" >&2; exit 2 ;;
esac
WARM_CKPT="$WORK/runs/step3_biptr_v2_ep34_20261204/best_valid.pt"
SIF="/work/nvme/bilv/wcyim/containers/transgenic-ngc-26.08.sif"
IMAGE_SHA256="1a5dee27b8575efde88774a28559727156843eb057db8723c6d73f779ef7dff6"

[ "${SLURM_GPUS_ON_NODE:-0}" = 4 ]
[ "${SLURM_RESTART_COUNT:-0}" = 0 ]
[ -f "$WARM_CKPT" ]
[ -f "$BASE_OPS/step3_t1_clean_indices.json" ]
[ -f "$BASE_OPS/step25_v2_biptr_model.py" ]
[ -f "$BASE_OPS/train_step3_ddp.py" ]
[ -f "$OPS_DIR/trackb_retrain_loss.py" ]
[ -f "$OPS_DIR/train_step3_trackb_ddp.py" ]
if [ -f "$OPS_DIR/SHA256SUMS" ]; then (cd "$OPS_DIR" && sha256sum -c SHA256SUMS); fi
[ "$(sha256sum "$SIF" | cut -d' ' -f1)" = "$IMAGE_SHA256" ]

command -v apptainer >/dev/null 2>&1 || module load apptainer
mkdir -p "$RUN_HOST"
LOGDIR="$RUN_HOST/links/${SLURM_JOB_ID}"
mkdir -p "$LOGDIR"

BINDS=(
  --bind "$WORK":/work
  --bind "$REPO_DIR":/work/repo:ro
  --bind /work/hdd/bilv/wcyim/transgenic/b6_prep_20260925:/hdd_prep:ro
  --bind "$WORK/b6_prep_20260925":/work/b6_prep_20260925:ro
  --bind "$WORK/genomes":/work/genomes:ro
  --bind "$WORK/b6_prep_20260925/intervals":/data/gpfs/assoc/pgl/data/Transgenic/evidence/b6_prepare_20260925/intervals:ro
)

ENVIRONMENT=(
  --cleanenv
  --env CUBLAS_WORKSPACE_CONFIG=:4096:8
  --env TRITON_LIBCUDA_PATH=/.singularity.d/libs
  --env HF_HUB_OFFLINE=1
  --env TRANSFORMERS_OFFLINE=1
  --env NCCL_DEBUG=WARN
  --env OMP_NUM_THREADS=8
  --env PYTHONDONTWRITEBYTECODE=1
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  --env B6_OBS_CACHE_REQUIRE_PREBUILT=1
  --env STEP3_OPS_DIR=/work/ops/step3_biptr_v2_20261202
  --env STEP25_OPS_DIR=/work/ops/step3_biptr_v2_20261202
  --env STEP3_REPO_DIR=/work/repo
  --env PYTHONPATH=/work/ops/step3_trackb_retrain_20261209:/work/ops/step3_biptr_v2_20261202:/work/repo/src:/work/repo
  --env HF_HOME=/work/repo/HFmodels
  --env SLURM_JOB_ID="$SLURM_JOB_ID"
  --env TRACKB_EPOCHS="${EPOCHS:-2}"
  --env TRACKB_HYENA_FROM="${HYENA_UNFREEZE_FROM:-4}"
  --env TRACKB_OUT_DIR="$RUN_CONT"
)

TRAIN_RC=0
launch_and_wait apptainer exec --nv --writable-tmpfs "${ENVIRONMENT[@]}" "${BINDS[@]}" "$SIF" \
  bash -c 'cd /work/repo; exec torchrun --standalone --nproc_per_node=4 /work/ops/step3_trackb_retrain_20261209/train_step3_trackb_ddp.py --v2-ckpt /work/runs/step3_biptr_v2_ep34_20261204/best_valid.pt --output-dir "$TRACKB_OUT_DIR" --epochs "$TRACKB_EPOCHS" --grad-accum 24 --p-denovo 0.65 --hyena-unfreeze-from "$TRACKB_HYENA_FROM" --unfreeze-evidence-proj --tier-129k-weight 2 --save-every 500 --resume auto' \
  > "$LOGDIR/train.log" 2>&1 || TRAIN_RC=$?

echo "trainer exit $TRAIN_RC" | tee "$LOGDIR/exit_code"
[ "$TRAIN_RC" -eq 0 ] || exit "$TRAIN_RC"
[ -e "$RUN_HOST/TRAINING_DONE" ] || { echo "no TRAINING_DONE yet (latest_state written); resubmit if interrupted" >&2; exit 4; }
python3 -c "import json; d=json.load(open('$RUN_HOST/TRAINING_DONE')); print('VERIFIED TRACKB TRAINING_DONE:', d)"
