#!/bin/bash
set -euo pipefail
umask 077
date -Is
export R=/work/nvme/bilv/wcyim/transgenic
export DD="$R/independent_plants_20261216"
cd "$DD"
export SIF="$R/../containers/transgenic-ngc-26.08.sif"
test -z "$(find "$DD/a2" -type l -print -quit)"
cd "$DD/manifest"
echo '2da7c6523bdc977191c2784cf98b3c72d68d533ae048e0efa9109b4b55378f89  locked.sha256'|sha256sum -c -
sha256sum -c locked.sha256
cd "$DD/a2"
sed -E '/test_step0_modes_and_refinement.py/d;s,  /home/pgl/scratch1/wyim/wp5_decode/a2/,  ,' ../manifest/tg_code.sha256 |sha256sum -c -
cd "$DD"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "825c94eb44b9375826df46c6eebbef4cfeb2b473068aa3148c3fb81fd6088a0c  src/${SOURCE_COMMIT:?}/plant_refine.py" |sha256sum -c -
echo "1a434fa7f26ee5d0d682e3e17ead27759c4668f2e55dd6525616acf51d9ec533  src/$SOURCE_COMMIT/plant_channels.py" |sha256sum -c -
[[ "${REG:?}" =~ ^[0-9a-f]{64}$ ]] && [[ "${TOOL:?}" =~ ^(TG_LR|TG_PROT|TG_EV)$ ]] || exit 2
base="results/$TOOL/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "2d5d1093b5e1f9b40efd06755259bdfda3540b227a3fdf8b53f6446fde2465af  src/$SOURCE_COMMIT/plant_share.py" |sha256sum -c -
opts=()
if [ "$TOOL" = TG_EV ];then
 [[ "${PROTEIN:?}" =~ ^[0-9a-f]{64}$ ]] || exit 3
 opts+=("$PROTEIN")
fi
if [ "${PILOT:-0}" = 1 ];then
 base="pilot/$TOOL/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
 opts+=(--pilot)
fi
if [ "${PAIRED:-0}" = 1 ];then
 test "$TOOL" = TG_EV
 opts+=(--paired)
fi
test -n "${SOURCE_COMMIT:?}" && [[ "$SOURCE_COMMIT" =~ ^[0-9a-f]{40}$ ]]
test "$(cat "src/$SOURCE_COMMIT/SOURCE_COMMIT")" = "$SOURCE_COMMIT"
echo '7095d46653436ab426db44811199e2afd6b808528771c4700c80aefcce977d1e  '"src/$SOURCE_COMMIT/plant_ep4_dna.py" |sha256sum -c -
echo '783c88c0c671333845731898ade970924b33ce3db714c61eccacb17ae1e3f095  a2/ep4_long_20261216/src_c336a1d29dbb4522a4542609614dc671162ac7f8/cache_ep4_chrom.py' |sha256sum -c -
apptainer exec --nv --cleanenv --bind "$DD:/bench" --bind "$R/repo_b6_a2_a4b37ca/HFmodels:/hf:ro" "$SIF" bash -s -- "$SOURCE_COMMIT" "${SLURM_ARRAY_TASK_ID:?}" "$base" "$TOOL" "$REG" "${opts[@]}" <<'IN19'
set -euo pipefail
cd /bench
export A2=/bench/a2
export D="$A2/dev_rc_seggate_20261205" S4_DIR="$A2/step4_unified_20261202" STEP2_DAG_DIR="$A2/dev_rc_seggate_20261205" V2S_DIR="$A2/boundary_refine_20261107/frozen_v2" TRANSGENIC_REPO_DIR="$A2/src_head" STEP25_DIR="$A2/step25_gate_20261202/scripts"
export Z="$A2/step0_modes_refinement_20261216"
export PYTHONDONTWRITEBYTECODE=1 LC_ALL=C.UTF-8 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
umask 077
export PYTHONPATH="$D:$Z/src:$A2/ep4_long_20261216/src_c336a1d29dbb4522a4542609614dc671162ac7f8:$A2/src_head/src:$S4_DIR:$STEP25_DIR:$V2S_DIR"
export HF_HOME=/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_MODULES_CACHE=/tmp/hfc_$$
export TOKENIZERS_PARALLELISM=false
python -u "/bench/src/$1/plant_channels.py" /bench "$2" "/bench/$3" "$4" "${@:5}"
IN19
test -s "$base/done.json" && test -s "$base/tiles.jsonl.gz" || exit 4
if [ "${PAIRED:-0}" = 1 ];then
 paired="${base/\/TG_EV\//\/TG_PROT\/}"
 test -s "$paired/done.json" && test -s "$paired/tiles.jsonl.gz" || exit 5
fi
echo "CHANNEL_BATCH_DONE $SLURM_ARRAY_JOB_ID $SLURM_ARRAY_TASK_ID"
date -Is
