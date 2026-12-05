#!/usr/bin/env bash
# usage: run_arm.sh NAME CHROM REGION TILE_LEN STRIDE MODE [EOS_MIN_PROB]
set -euo pipefail
NAME=$1; CHROM=$2; REGION=$3; TL=$4; ST=$5; MODE=$6; EOSP=${7:-}
A2=/home/pgl/scratch1/wyim/wp5_decode/a2
W=$A2/wg_recall_fix_20261205
G=/home/pgl/scratch1/wyim/transgenic_data/genomes_src/genomes
export S4_DIR=$A2/step4_unified_20261202
export HF_HOME=/home/wyim/lsativa_rerun/HFmodels HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export WG_REGION=$REGION WG_MODE=$MODE
[ -z "$EOSP" ] || export WG_EOS_MIN_PROB=$EOSP
[ ! -e "$W/arms/$NAME" ] || { echo "output exists: $W/arms/$NAME" >&2; exit 2; }
(cd "$W" && sha256sum --quiet -c SHA256SUMS)
exec /home/wyim/micromamba/envs/transgenic_wp5/bin/python "$W/wg_recall_driver.py" \
  --ckpt "$A2/step3_biptr_v2_20261202/best_valid.pt" \
  --base-v2-ckpt "$A2/step25_gate_20261202/runs_v2/step25v2_best_dev.pt" \
  --e22-safetensors "$A2/ckpt_e22/B6/epoch_22/model.safetensors" \
  --config /home/wyim/wp5/src_40c96b8/configs/b6_400m_win_v3.json --repo-dir /home/wyim/wp5/src_40c96b8 \
  --v2s-dir "$A2/boundary_refine_20261107/frozen_v2" --step25-scripts-dir "$A2/step25_gate_20261202/scripts" \
  --out-dir "$W/arms/$NAME" \
  --eval-genome-fasta "$G/Athaliana_167_TAIR10.fa" --genome-ref-gff3 "$G/Athaliana_167_TAIR10.gene.clean.gff3" \
  --genome-chroms "$CHROM" --tile-len "$TL" --stride "$ST" --edge-margin 1000
