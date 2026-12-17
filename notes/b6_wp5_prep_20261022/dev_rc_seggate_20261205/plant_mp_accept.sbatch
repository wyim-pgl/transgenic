#!/bin/bash
set -euo pipefail
umask 077
cd "${J:?}"
idx=${SLURM_ARRAY_TASK_ID:?}
src="$J/script/${SOURCE_COMMIT:?}"
index="$J/receipts/${MP_REGISTER:?}.tsv"
echo "$MP_REGISTER  $index" |sha256sum -c -
read -r key sp shard jid elapsed rss extern queries mrna cds sha file < <(awk -F'\t' -v x="$idx" 'NR>1 && $1==x{print}' "$index")
test "$key" = "$idx"
out="$J/accepted/${sp}_${shard}_${SLURM_ARRAY_JOB_ID}"
lib="/data/gpfs/assoc/pgl/data/Transgenic/evidence/b6_prepare_20260925/source_v21"
echo "e79943dab8d253764737b6cfa0a333f28af7293d9c3da48ee402c74ab4373714  $lib/src/transgenic/evidence/b6_protein_placement.py"|sha256sum -c -
echo "11ac822d78a59af2f6f03109e8198ce84be96a6faca1f2640a185df01a3685e3  $lib/revision/scripts/evidence/protein_accept.py"|sha256sum -c -
echo "MP_INPUT $sp $shard $jid $mrna"
export SINGULARITYENV_PYTHONDONTWRITEBYTECODE=1
export SINGULARITYENV_PYTHONPATH="$lib/src/transgenic/evidence"
singularity exec --cleanenv -B /data/gpfs "$HOME/scratch/singularity/micromamba.sif" \
  "$HOME/micromamba/bin/python" -u "$src/plant_mp_accept.py" "$J/$file" "$out" "$sha" "$mrna" "$sp"
test -s "$out/qc.json"
gzip -t "$out/primary.tsv.gz"
cat "$out/qc.json"
echo "ACCEPT_DONE $idx $sp $shard"
date -Is
