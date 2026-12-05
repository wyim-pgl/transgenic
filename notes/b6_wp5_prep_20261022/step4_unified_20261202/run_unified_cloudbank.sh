#!/usr/bin/env bash
# Single-command CloudBank EC2 runner: Step 3 DDP training -> Stage 4 Tuning (2a) -> Multi-Tier & Whole-Genome Eval vs Helixer.
# Keeps S3 synced and optionally powers off the EC2 instance on completion (AUTO_SHUTDOWN=1).
set -euo pipefail

WORK_ROOT="${WORK_ROOT:-/opt/dlami/nvme/transgenic}"
if [ ! -d "$WORK_ROOT" ]; then WORK_ROOT="$HOME/transgenic_work"; fi
ENV_NAME="${ENV_NAME:-transgenic_wp5}"
PY="${PY_BIN:-$HOME/micromamba/envs/$ENV_NAME/bin/python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_NOTES_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CLOUDBANK_DIR="${CLOUDBANK_DIR:-$REPO_NOTES_DIR/cloudbank_aws_20261202}"

SKIP_TRAIN="${SKIP_TRAIN:-0}"
S3_CKPT_URI="${S3_CKPT_URI:-}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"

# 1. Run Step 3 DDP training (with AUTO_SHUTDOWN deferred until Stage 4 eval completes!)
if [ "$SKIP_TRAIN" != "1" ]; then
  AUTO_SHUTDOWN=0 bash "$CLOUDBANK_DIR/run_step3_cloudbank.sh"
fi

# Locate best checkpoint produced by Step 3 (or supplied CKPT_PATH)
RUN_OUT="$WORK_ROOT/runs/step3_biptr_v2_cloudbank"
CKPT_PATH="${CKPT_PATH:-$RUN_OUT/best_valid.pt}"
if [ ! -f "$CKPT_PATH" ]; then CKPT_PATH="$RUN_OUT/epoch_02.pt"; fi
if [ ! -f "$CKPT_PATH" ]; then CKPT_PATH="$WORK_ROOT/ops/step3_biptr_v2_20261202/step25v2_best_dev.pt"; fi

EVAL_OUT="${EVAL_OUT:-$RUN_OUT/stage4_unified_eval}"
mkdir -p "$EVAL_OUT"

export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="${HF_HOME:-$WORK_ROOT/repo_b6_a2_a4b37ca/HFmodels}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

ARGS=(
  --ckpt "$CKPT_PATH"
  --base-v2-ckpt "$WORK_ROOT/ops/step3_biptr_v2_20261202/step25v2_best_dev.pt"
  --e22-safetensors "$WORK_ROOT/runs/b6_a2_bridge/B6/epoch_22/model.safetensors"
  --config "$WORK_ROOT/repo_b6_a2_a4b37ca/configs/b6_400m_win_v3.json"
  --repo-dir "$WORK_ROOT/repo_b6_a2_a4b37ca"
  --v2s-dir "$REPO_NOTES_DIR/a2_boundary_refine_20261107/v2s"
  --step25-scripts-dir "$WORK_ROOT/ops/step3_biptr_v2_20261202"
  --out-dir "$EVAL_OUT"
  --tile-len "${TILE_LEN:-61440}"
  --stride "${STRIDE:-30720}"
)

# Stage 1 Tuning (if dev48 + empty12 bundles exist)
DEV48_JSONL="${DEV48_JSONL:-$WORK_ROOT/eval_bundles/dev_valid_48.jsonl}"
DEV48_EV="${DEV48_EV:-$WORK_ROOT/eval_bundles/evidence_dev48_sparse.npz}"
EMPTY12_JSONL="${EMPTY12_JSONL:-$WORK_ROOT/eval_bundles/empty_12.jsonl}"
if [ -f "$DEV48_JSONL" ]; then
  ARGS+=(--tune-dev48 --dev48-jsonl "$DEV48_JSONL" --dev48-ev-npz "$DEV48_EV" --empty12-jsonl "$EMPTY12_JSONL")
fi

# Stage 2A Cohort180
C180_JSONL="${C180_JSONL:-$WORK_ROOT/eval_bundles/cohort180.jsonl}"
C180_EV="${C180_EV:-$WORK_ROOT/eval_bundles/evidence180.npz}"
C180_HX="${C180_HX:-$WORK_ROOT/eval_bundles/helixer_180.gff3}"
if [ -f "$C180_JSONL" ]; then
  ARGS+=(--eval-180 --cohort180-jsonl "$C180_JSONL" --cohort180-ev-npz "$C180_EV" --cohort180-helixer-gff3 "$C180_HX")
fi

# Stage 2B Multi-Tier Holdout (valid_clean_240 + test_t1_clean_multitier)
VALID_MT="${VALID_MT:-$WORK_ROOT/eval_bundles/valid_clean_240.jsonl}"
TEST_MT="${TEST_MT:-$WORK_ROOT/eval_bundles/test_t1_clean_multitier.jsonl}"
if [ -f "$VALID_MT" ]; then
  ARGS+=(--eval-multitier "$VALID_MT" --multitier-ev "${VALID_MT%.jsonl}_ev.npz" --multitier-helixer-gff3 "${VALID_MT%.jsonl}_helixer.gff3")
fi
if [ -f "$TEST_MT" ]; then
  ARGS+=(--eval-multitier "$TEST_MT" --multitier-ev "${TEST_MT%.jsonl}_ev.npz" --multitier-helixer-gff3 "${TEST_MT%.jsonl}_helixer.gff3")
fi

# Stage 3 Whole-Genome FASTA Evaluation
GENOME_FA="${GENOME_FA:-$WORK_ROOT/genomes/Athaliana_167_TAIR10.fa}"
GENOME_GFF="${GENOME_GFF:-$WORK_ROOT/genomes/Athaliana_167_TAIR10.gene.clean.gff3}"
if [ -f "$GENOME_FA" ]; then
  ARGS+=(--eval-genome-fasta "$GENOME_FA")
  if [ -n "${GENOME_EV:-}" ] && [ -f "${GENOME_EV}" ]; then ARGS+=(--genome-ev "$GENOME_EV"); fi
  if [ -f "$GENOME_GFF" ]; then ARGS+=(--genome-ref-gff3 "$GENOME_GFF"); fi
  if [ -n "${GENOME_CHROMS:-}" ]; then ARGS+=(--genome-chroms "$GENOME_CHROMS"); fi
  if [ -n "${GENOME_MAX_BP:-}" ]; then ARGS+=(--genome-max-bp "$GENOME_MAX_BP"); fi
  if [ -n "${GENOME_HELIXER_GFF3:-}" ] && [ -f "${GENOME_HELIXER_GFF3}" ]; then
    ARGS+=(--genome-helixer-gff3 "$GENOME_HELIXER_GFF3")
  elif [ -n "${RUN_HELIXER_SIF:-}" ] && [ -f "${RUN_HELIXER_SIF}" ]; then
    ARGS+=(--run-helixer-sif "$RUN_HELIXER_SIF")
  fi
  if [ -n "${BUSCO_LINEAGE:-}" ]; then ARGS+=(--run-busco-lineage "$BUSCO_LINEAGE"); fi
  if [ -n "${OMARK_DB:-}" ]; then ARGS+=(--run-omark-db "$OMARK_DB"); fi
  if [ -n "${OMARK_TAXID:-}" ]; then ARGS+=(--omark-taxid "$OMARK_TAXID"); fi
  if [ -n "${PROTEOME_SIF:-}" ] && [ -f "${PROTEOME_SIF}" ]; then ARGS+=(--proteome-sif "$PROTEOME_SIF"); fi
  if [ -n "${PROTEOME_CPUS:-}" ]; then ARGS+=(--proteome-cpus "$PROTEOME_CPUS"); fi
fi

"$PY" "$SCRIPT_DIR/step4_pipeline.py" "${ARGS[@]}" 2>&1 | tee "$EVAL_OUT/stage4_pipeline.log"

if [ -n "$S3_CKPT_URI" ] && command -v aws >/dev/null 2>&1; then
  aws s3 sync "$RUN_OUT" "$S3_CKPT_URI" --exclude "*.pt.tmp" --only-show-errors || true
fi

if [ "$AUTO_SHUTDOWN" = "1" ]; then
  echo "AUTO_SHUTDOWN=1 -> powering off CloudBank EC2 in 15s ..."
  sleep 15
  sudo shutdown -h now
fi
