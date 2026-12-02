#!/bin/bash
set -euo pipefail
export PREP=/data/gpfs/assoc/pgl/data/Transgenic/evidence/b6_prepare_20260925
export B6_OBS_CACHE_REQUIRE_PREBUILT=1
W=/data/gpfs/home/wyim/scratch/step25_gate_20261202
PART=cpu-s1-pgl-0
ACCT=cpu-s1-pgl-0
if ! sinfo -p cpu-s1-pgl-0 -h -o '%t' | grep -qE 'idle|mix'; then
  PART=cpu-s2-core-0
  ACCT=cpu-s2-pgl-0
fi
echo "Running build_step25_dataset_10k.py on $PART ($ACCT)"
srun -p "$PART" -A "$ACCT" --cpus-per-task=16 --mem=48G --time=00:45:00 \
  singularity exec -B /data/gpfs /data/gpfs/home/wyim/scratch/singularity/micromamba.sif \
  /data/gpfs/home/wyim/micromamba/bin/python -u "$W/scripts/build_step25_dataset_10k.py"
(cd "$W/data" && sha256sum -c SHA256SUMS)
