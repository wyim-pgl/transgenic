#!/bin/bash
set -euo pipefail
export PREP=/data/gpfs/assoc/pgl/data/Transgenic/evidence/b6_prepare_20260925
export B6_OBS_CACHE_REQUIRE_PREBUILT=1
export PYTHONPATH="$PREP/duckdb_runtime:$PREP/source_v21/src"
W=/data/gpfs/home/wyim/scratch/step1_bench_20261201
PART=cpu-s1-pgl-0
ACCT=cpu-s1-pgl-0
if ! sinfo -p cpu-s1-pgl-0 -h -o '%t' | grep -qE 'idle|mix'; then
  PART=cpu-s2-core-0
  ACCT=cpu-s2-pgl-0
fi
echo "Running build_cohort180.py on partition $PART ($ACCT)"
srun -p "$PART" -A "$ACCT" --cpus-per-task=4 --mem=20G --time=00:25:00 \
  singularity exec -B /data/gpfs /data/gpfs/home/wyim/scratch/singularity/micromamba.sif \
  /data/gpfs/home/wyim/micromamba/bin/python -u "$W/build_cohort180.py"
(cd "$W" && sha256sum -c SHA256SUMS)
