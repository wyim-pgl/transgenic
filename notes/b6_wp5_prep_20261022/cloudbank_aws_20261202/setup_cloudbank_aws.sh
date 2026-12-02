#!/usr/bin/env bash
# Provision a fresh AWS GPU EC2 VM (Ubuntu Deep Learning AMI) for TransGenic Step 3 DDP + eval.
# Usage:
#   S3_URI=s3://your-bucket/transgenic-step3 WORK_ROOT=/opt/dlami/nvme/transgenic bash setup_cloudbank_aws.sh
set -euo pipefail

WORK_ROOT="${WORK_ROOT:-/opt/dlami/nvme/transgenic}"
if [ ! -d "$(dirname "$WORK_ROOT")" ]; then
  WORK_ROOT="$HOME/transgenic_work"
fi
ENV_NAME="${ENV_NAME:-transgenic_wp5}"
S3_URI="${S3_URI:-}"
SKIP_SYNC="${SKIP_SYNC:-0}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "$WORK_ROOT"/{b6_prep_20260925/bindings,genomes,ops/step3_biptr_v2_20261202,runs/step3_biptr_v2_20261202}

# 1. Install AWS CLI v2 if absent
if ! command -v aws >/dev/null 2>&1; then
  bash "$SCRIPT_DIR/install_awscli_user.sh"
  export PATH="$HOME/.local/bin:$PATH"
fi

# 2. Install micromamba + Python 3.12 env matching DeltaAI/pgl-gpu package pins
if ! command -v micromamba >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/micromamba" ]; then
  case "$(uname -m)" in
    x86_64|amd64) MM_ARCH="linux-64" ;;
    aarch64|arm64) MM_ARCH="linux-aarch64" ;;
    *) echo "Unsupported architecture for micromamba: $(uname -m)" >&2; exit 1 ;;
  esac
  mkdir -p "$HOME/.local/bin"
  curl -Ls "https://micro.mamba.pm/api/micromamba/${MM_ARCH}/latest" | tar -xj -C "$HOME/.local" bin/micromamba
fi
MM="$(command -v micromamba || echo "$HOME/.local/bin/micromamba")"
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/micromamba}"

if [ ! -d "$MAMBA_ROOT_PREFIX/envs/$ENV_NAME" ]; then
  "$MM" create -y -n "$ENV_NAME" -c conda-forge -c bioconda \
    python=3.12 pip gffcompare=0.12.6 zstd unzip
fi

PY="$MAMBA_ROOT_PREFIX/envs/$ENV_NAME/bin/python"
"$PY" -m pip install --upgrade pip
# Exact versions verified on pgl-gpu (x86_64) & DeltaAI container:
"$PY" -m pip install --no-cache-dir \
  "torch>=2.6" "transformers==4.57.6" "duckdb==1.5.5" "safetensors==0.8.0" "numpy==2.1.0" \
  accelerate scipy tqdm

# 3. Sync ~38.5 GB portable data & checkpoints from S3 if provided
if [ -n "$S3_URI" ] && [ "$SKIP_SYNC" != "1" ]; then
  echo "Syncing $S3_URI -> $WORK_ROOT ..."
  aws s3 sync "$S3_URI" "$WORK_ROOT" --only-show-errors
fi

# 4. Write CloudBank bindings JSON pointing to local NVMe paths
BIND_PATH="$WORK_ROOT/b6_prep_20260925/bindings/train_v1.cloudbank.json"
"$PY" - "$WORK_ROOT" "$BIND_PATH" <<'PY'
import json, sys
from pathlib import Path

w = Path(sys.argv[1])
out = Path(sys.argv[2])
out.parent.mkdir(parents=True, exist_ok=True)
cfg = {
    "cache": str(w / "b6_prep_20260925/obs_cache/train_v1"),
    "corpus": str(w / "b6_prep_20260925/corpus/b5_full_b6_v1.db"),
    "evidence": str(w / "b6_prep_20260925/corpus/UNUSED_PREBUILT_CACHE"),
    "freeze": str(w / "b6_prep_20260925/corpus/freeze.json"),
    "references": {
        "Athaliana": str(w / "genomes/Athaliana_167_TAIR10.fa"),
        "Bdistachyon": str(w / "genomes/Bdistachyon_314_v3.0.fa"),
        "Gmax": str(w / "genomes/Gmax_880_v6.0.fa"),
        "Osativa": str(w / "genomes/Osativa_323_v7.0.fa"),
        "Ppatens": str(w / "genomes/Ppatens_318_v3.fa"),
        "Ptrichocarpa": str(w / "genomes/Ptrichocarpa_533_v4.0.fa"),
        "Sbicolor": str(w / "genomes/Sbicolor_730_v5.0.fa"),
        "Sitalica": str(w / "genomes/Sitalica_312_v2.fa"),
        "Vvinifera": str(w / "genomes/Vvinifera_T2T_ref.fa"),
    },
    "roles": str(w / "b6_prep_20260925/source_v18/data/manifests/DATASET_ROLES.b6_v1.tsv"),
}
out.write_text(json.dumps(cfg, indent=1) + "\n")
print("Wrote bindings:", out)
PY

cp -f "$SCRIPT_DIR/run_ddp_with_opts.py" "$WORK_ROOT/ops/step3_biptr_v2_20261202/"

# 5. Run dry-run preflight if corpus & weights are present
if [ -f "$WORK_ROOT/b6_prep_20260925/corpus/b5_full_b6_v1.db" ] && [ -f "$WORK_ROOT/ops/step3_biptr_v2_20261202/step25v2_best_dev.pt" ]; then
  echo "Running Step 3 CloudBank dry-run check ..."
  (
    cd "$WORK_ROOT/repo_b6_a2_a4b37ca"
    export HF_HOME="$WORK_ROOT/repo_b6_a2_a4b37ca/HFmodels"
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
    export B6_OBS_CACHE_REQUIRE_PREBUILT=1
    export STEP3_OPS_DIR="$WORK_ROOT/ops/step3_biptr_v2_20261202"
    export PYTHONPATH="$STEP3_OPS_DIR:$WORK_ROOT/repo_b6_a2_a4b37ca/src:$WORK_ROOT/repo_b6_a2_a4b37ca"
    "$PY" "$STEP3_OPS_DIR/train_step3_ddp.py" \
      --config "$WORK_ROOT/repo_b6_a2_a4b37ca/configs/b6_400m_win_v3.json" \
      --bindings "$BIND_PATH" \
      --e22-safetensors "$WORK_ROOT/runs/b6_a2_bridge/B6/epoch_22/model.safetensors" \
      --v2-ckpt "$STEP3_OPS_DIR/step25v2_best_dev.pt" \
      --manifest "$STEP3_OPS_DIR/step3_t1_clean_indices.json" \
      --dry-run
  )
else
  echo "Setup complete. Copy data/weights into $WORK_ROOT (or set S3_URI) and run --dry-run."
fi
