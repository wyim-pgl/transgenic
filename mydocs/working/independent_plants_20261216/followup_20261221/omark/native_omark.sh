#!/bin/bash
# Inputs come from the four completed, reconciled assays. No partial run is resumed.
set -euo pipefail
umask 077
base=${B:?}/review_20261221
manifest=$base/logs/omark_verified_20261221.sha256
echo "d49359789c1cf32ced3c46f40f218a1159e6a09877f2f284562022f953d088e6  $manifest" | sha256sum -c -
case "${1:?array index}" in
    0) sp=Cro; tax=512623; n=2605224 ;;
    1) sp=Pse; tax=190712; n=2492402 ;;
    2) sp=Vpi; tax=228411; n=2601104 ;;
    3) sp=Zjp; tax=309978; n=2703968 ;;
    *) exit 2 ;;
esac
cd "$base"
src=protein_qc/6344789_$1
pep=${W:?}/panel/$sp/MP.pep
image=$B/models/Sylvan_20260930_helixer.sif
db=$W/protein_tools
out=$base/native_$sp
grep -F "  $src/" "$manifest" | sha256sum -c -
test "$(wc -l < "$src/query.omamer")" -eq "$((n+8))"
mkdir "$out"
printf '%s\n' "OMARK_NATIVE_START $sp $tax $n"
date -Is
/usr/bin/time -v -o "$out/time.log" taskset -c "$1" singularity exec --cleanenv \
    -B "$out:/out" -B "$base/$src/query.omamer:/query.omamer:ro" \
    -B "$db:/db:ro" -B "$pep:/query.pep:ro" "$image" bash -s -- "$tax" <<'EXEC'
set -euo pipefail
cd /out
export PATH=/opt/envs/omark/bin:$PATH HOME=/out/home TMPDIR=/out/tmp
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir "$HOME" "$TMPDIR"
lib=/opt/envs/omark/lib/python3.11/site-packages/omark
echo "ba75d63c695a5c766db1da44e654f25840f5d5a211235b4e0cbce2baa4218d57  $lib/scoring.py
54c0dccf4a6d9661d30a980f85acfe3e9f8d75bb422a1a7fce85af9ecba30dee  $lib/files.py" | sha256sum -c -
omark --version
omark -v -f /query.omamer -d /db/LUCA.h5 -t "$1" -e /db/taxa.sqlite -of /query.pep -o /out/omark >omark.log 2>&1
grep -Fx 'INFO: Done' omark.log
EXEC
cd "$out"
for name in omark/query.{sum,ump,omq,tax,png,pdf} omark/query_detailed_summary.txt;do test -s "$name";done
test "$(grep -c '^p[0-9]' omark/query.ump)" -eq "$n"
sha256sum omark/query.{sum,ump,omq,tax} omark/query_detailed_summary.txt > native.sha256
echo "OMARK_NATIVE_DONE $sp $n"
date -Is
