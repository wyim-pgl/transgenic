#!/bin/bash
#SBATCH -J ev_hash_b6prep
#SBATCH -p cpu-s1-pgl-0
#SBATCH -A cpu-s1-pgl-0
#SBATCH -c 16
#SBATCH --mem=16G
#SBATCH -o /data/gpfs/home/wyim/scratch/evidence_inventory_20261118/hash_b6prep.%j.out
# READ-ONLY sha256 of the b6_prepare items that have copies on DeltaAI (2026-11-18).
# Writes only into $O (home scratch). Compare against recorded sidecars and DeltaAI manifests afterwards.
set -uo pipefail
O=/data/gpfs/home/wyim/scratch/evidence_inventory_20261118
P=/data/gpfs/assoc/pgl/data/Transgenic/evidence/b6_prepare_20260925
cd "$O" || exit 1
{ find $P/corpus $P/intervals $P/zero $P/bindings $P/obs_cache/train_v1 $P/obs_cache/train_v1.mmap_v1 -type f
  find $P/c0 -maxdepth 3 -type f \( -name '*.PROVENANCE.txt' -o -name '*.sha256' -o -name '*.json' \)
  find $P/hsp_v3 -maxdepth 2 -type f \( -name '*.PROVENANCE.txt' -o -name '*.sha256' \)
  echo $P/merged/b6_v1/evidence_c0.db; } | sort > hash_input_list.txt
# 15 parallel sha256sum streams, 20 files per batch
xargs -d '\n' -P 15 -n 20 sha256sum < hash_input_list.txt > b6prep_sha256.txt 2> hash_errors.txt
date -Is > DONE_HASH
