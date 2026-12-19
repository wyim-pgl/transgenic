#!/bin/bash
# Read-only authentication of one completed HMMER search in a timed-out projection task.
set -euo pipefail
umask 077
cd "${J:?}"
idx=${SLURM_ARRAY_TASK_ID:?}
[[ "$idx" =~ ^[0-3]$ ]]
parent="6344683_$idx"
out="$J/search_audit/${SLURM_ARRAY_JOB_ID}_$idx"
mkdir -p "$J/search_audit"
mkdir "$out"
sacct -DnP -j "$parent" --format=JobID%26,State%22,ExitCode,MaxRSS,ReqMem,Elapsed,Timelimit >"$out/steps.tsv"
cat "$out/steps.tsv"
awk -F'|' -v j="$parent" '$1==j{n++;if($2=="TIMEOUT")ok++}END{exit !(n==1&&ok==1)}' "$out/steps.tsv"
src="$J/protein_qc/$parent"
test ! -e "$src/quality.sha256"
code="$J/script/${SOURCE_COMMIT:?}/plant_hmmer_audit.py"
echo "a025567bfb88a2b9fedfbe4cb3624cc26916c8d482044092643198fe958761f0  $code" |sha256sum -c -
echo "f07c70bc1dfad695341a3f1c015871ba35c0e5c7010e8ba1b84c7dca0a1f195a  script/e4f8a5550c76862acf8245fd44f151e841c35d5e/plant_quality_ph.sbatch" |sha256sum -c -
echo "d8c99eb5acfcf810e50aba30c00682069820308cbb718db9ec721b927dc67859  qtools/tools.sha256" |sha256sum -c -
(cd qtools;sha256sum --quiet -c tools.sha256)
image=/data/gpfs/assoc/pgl/data/Deschampsia/sylvan/singularity/Sylvan_20260930_helixer.sif
singularity exec --cleanenv -B "$J:$J:ro" -B "$out:/evidence" "$image" \
 /opt/envs/filter/bin/python -B "$code" "$J" "$idx" /evidence
test "$(wc -l < "$out/search.sha256")" -eq 1615
test "$(wc -l < "$out/profiles.tsv")" -eq 1615
(cd "$src/result/run_embryophyta_odb10/hmmer_output";sha256sum --quiet -c "$out/search.sha256")
cd "$out"
sha256sum profiles.tsv search.sha256
chmod 400 profiles.tsv search.sha256 steps.tsv
echo "SEARCH_RECEIPTS_VERIFIED $parent"
