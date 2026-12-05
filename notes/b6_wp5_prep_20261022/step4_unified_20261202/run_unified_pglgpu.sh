#!/usr/bin/env bash
# Single-command pgl-gpu Stage 4 runner:
# (1) Inference tuning sweep (2a) on dev_valid_48 + COHORT_E12
# (2) STEP1_COHORT_180 + any exported 30k/61k/129k multi-tier holdout
# (3) Whole-genome FASTA sliding-tile prediction -> merged GFF3 -> GFFCompare vs Helixer
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY_BIN:-/home/wyim/micromamba/envs/transgenic_wp5/bin/python}"
BASE_A2="/home/pgl/scratch1/wyim/wp5_decode/a2"

CKPT_PATH="${CKPT_PATH:-$BASE_A2/step25_gate_20261202/runs_v2/step25v2_best_dev.pt}"
OUT_DIR="${OUT_DIR:-$BASE_A2/step4_unified_eval}"
TILE_LEN="${TILE_LEN:-61440}"
STRIDE="${STRIDE:-30720}"
GENOME_FA="${GENOME_FA:-/home/pgl/scratch1/wyim/transgenic_data/genomes_src/genomes/Athaliana_167_TAIR10.fa}"
GENOME_GFF="${GENOME_GFF:-/home/pgl/scratch1/wyim/transgenic_data/genomes_src/genomes/Athaliana_167_TAIR10.gene.clean.gff3}"

if [ -z "${HF_HOME:-}" ]; then
  if [ -d "/home/wyim/lsativa_rerun/HFmodels" ]; then
    export HF_HOME="/home/wyim/lsativa_rerun/HFmodels"
  elif [ -d "/home/wyim/wp5/src_40c96b8/HFmodels" ]; then
    export HF_HOME="/home/wyim/wp5/src_40c96b8/HFmodels"
  else
    export HF_HOME="$HOME/.cache/huggingface"
  fi
fi
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1

ARGS=(
  --ckpt "$CKPT_PATH"
  --base-v2-ckpt "$BASE_A2/step25_gate_20261202/runs_v2/step25v2_best_dev.pt"
  --e22-safetensors "$BASE_A2/ckpt_e22/B6/epoch_22/model.safetensors"
  --config "/home/wyim/wp5/src_40c96b8/configs/b6_400m_win_v3.json"
  --repo-dir "/home/wyim/wp5/src_40c96b8"
  --v2s-dir "$BASE_A2/boundary_refine_20261107/frozen_v2"
  --step25-scripts-dir "$BASE_A2/step25_gate_20261202/scripts"
  --out-dir "$OUT_DIR"
  --tune-dev48
  --tune-beams "${TUNE_BEAMS:-2,4}"
  --tune-tau-empty "${TUNE_TAU_EMPTY:-none,0.85,0.92}"
  --tune-poe-scale "${TUNE_POE_SCALE:-1.0,1.3}"
  --eval-180
  --tile-len "$TILE_LEN"
  --stride "$STRIDE"
)

if [ -n "${MULTITIER_JSONL:-}" ] && [ -f "$MULTITIER_JSONL" ]; then
  ARGS+=(--eval-multitier "$MULTITIER_JSONL")
  if [ -n "${MULTITIER_EV:-}" ] && [ -f "$MULTITIER_EV" ]; then
    ARGS+=(--multitier-ev "$MULTITIER_EV")
  else
    ARGS+=(--multitier-ev "none")
  fi
  ARGS+=(--multitier-helixer-gff3 "${MULTITIER_HELIXER_GFF3:-none}")
fi

if [ -n "$GENOME_FA" ] && [ -f "$GENOME_FA" ]; then
  ARGS+=(--eval-genome-fasta "$GENOME_FA")
  if [ -n "${GENOME_EV:-}" ] && [ -f "${GENOME_EV}" ]; then ARGS+=(--genome-ev "$GENOME_EV"); fi
  if [ -f "$GENOME_GFF" ]; then ARGS+=(--genome-ref-gff3 "$GENOME_GFF"); fi
  if [ -n "${GENOME_CHROMS:-}" ]; then ARGS+=(--genome-chroms "$GENOME_CHROMS"); fi
  if [ -n "${GENOME_MAX_BP:-}" ]; then ARGS+=(--genome-max-bp "$GENOME_MAX_BP"); fi
  if [ -n "${GENOME_HELIXER_GFF3:-}" ] && [ -f "$GENOME_HELIXER_GFF3" ]; then
    ARGS+=(--genome-helixer-gff3 "$GENOME_HELIXER_GFF3")
  elif [ -n "${RUN_HELIXER_SIF:-}" ] && [ -f "$RUN_HELIXER_SIF" ]; then
    ARGS+=(--run-helixer-sif "$RUN_HELIXER_SIF")
  fi
  BUSCO_LINEAGE="${BUSCO_LINEAGE:-eudicots_odb10}"
  OMARK_DB="${OMARK_DB:-auto}"
  PROTEOME_SIF="${PROTEOME_SIF:-/tmp/builddir/Sylvan_20260930_helixer.sif}"
  PROTEOME_CPUS="${PROTEOME_CPUS:-4}"
  if [ -n "$BUSCO_LINEAGE" ] && [ "$BUSCO_LINEAGE" != "none" ]; then
    ARGS+=(--run-busco-lineage "$BUSCO_LINEAGE")
  fi
  if [ -n "$OMARK_DB" ] && [ "$OMARK_DB" != "none" ]; then
    ARGS+=(--run-omark-db "$OMARK_DB")
  fi
  if [ -n "${OMARK_TAXID:-}" ]; then
    ARGS+=(--omark-taxid "$OMARK_TAXID")
  fi
  if [ -f "$PROTEOME_SIF" ]; then
    ARGS+=(--proteome-sif "$PROTEOME_SIF")
  fi
  ARGS+=(--proteome-cpus "$PROTEOME_CPUS")
fi

"$PY" "$SCRIPT_DIR/step4_pipeline.py" "${ARGS[@]}"
