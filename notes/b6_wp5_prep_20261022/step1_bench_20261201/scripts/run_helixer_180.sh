#!/bin/bash
set -euo pipefail
BASE=/home/pgl/scratch1/wyim/wp5_decode/a2/step1_bench_20261201
TMP_SIF=/data/sda1/wyim/tmp_helixer_20261201
TAR=/data/sda1/wyim/archive/pgl_gpu_20261117/tar/home_pgl_scratch1_wyim_bin_Sylvan_singularity.tar

cleanup() {
  rm -rf "$TMP_SIF" || true
}
trap cleanup EXIT

apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
if [ -n "$apps" ]; then
  echo "GPU busy: $apps" >&2
  exit 3
fi
free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -dc 0-9)
echo "GPU free MiB: $free_mb"
[ "${free_mb:-0}" -ge 10240 ] || { echo "Less than 10 GB free VRAM" >&2; exit 3; }
[ -s "$BASE/step1_180.fa" ] || { echo "Missing $BASE/step1_180.fa" >&2; exit 4; }

mkdir -p "$TMP_SIF"
tar -C "$TMP_SIF" --occurrence=1 -xf "$TAR" singularity/Sylvan_20260630.sif

export SINGULARITYENV_TF_XLA_FLAGS='--tf_xla_auto_jit=0'
export SINGULARITYENV_XLA_FLAGS='--xla_gpu_cuda_data_dir=/home/wyim/.local/lib/python3.10/site-packages/nvidia/cuda_nvcc'
export SINGULARITYENV_PREPEND_PATH='/home/wyim/.local/lib/python3.10/site-packages/nvidia/cuda_nvcc/bin'
export SINGULARITYENV_OMP_NUM_THREADS=4
export SINGULARITYENV_TF_NUM_INTRAOP_THREADS=4
export SINGULARITYENV_TF_NUM_INTEROP_THREADS=2
export SINGULARITYENV_CUDA_VISIBLE_DEVICES=0

singularity exec --nv \
  --bind "$BASE:/work" \
  --bind /home/wyim/.local:/home/wyim/.local \
  "$TMP_SIF/singularity/Sylvan_20260630.sif" \
  /opt/envs/helixer/bin/Helixer.py \
  --fasta-path /work/step1_180.fa \
  --model-filepath /usr/local/src/Helixer/models/land_plant.h5 \
  --subsequence-length 64152 --batch-size 8 --no-multiprocess \
  --gff-output-path /work/helixer_180.gff3 > "$BASE/helixer.log" 2>&1

[ -s "$BASE/helixer_180.gff3" ] || { echo "helixer_180.gff3 empty or missing" >&2; exit 5; }
echo "HELIXER_DONE lines=$(wc -l < "$BASE/helixer_180.gff3") cds=$(grep -c $'\tCDS\t' "$BASE/helixer_180.gff3" || true)"
