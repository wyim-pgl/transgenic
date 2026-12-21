#!/bin/bash
set -euo pipefail
export LC_ALL=C
umask 077
cd "${J:?}/gmap21"
root=$PWD
table="$root/source/${REPLAY_PLAN:?}"
image=/data/gpfs/assoc/pgl/data/Deschampsia/sylvan/singularity/Sylvan_20260930_helixer.sif
echo "${REPLAY_SHA:?}  $table
026fa168f377bb0f1bd0877d79bdd69952cf21e4ea2b66c82ed1a752bc44e924  source/replay.py
be38cf023592bd356f3a4efb2b1780a863a832af01cc1343a5cab4a2207c9621  $image"|sha256sum -c -
out="$root/recheck/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir "$out"
donor=$(awk -F'\t' -v i="$SLURM_ARRAY_TASK_ID" 'NR>1&&$1==i{print $4}' "$table"|sort -u)
[[ "$donor" =~ ^[A-Za-z]+$ ]]
verified=0
while read -r i j sp d n index original_hash index_hash donor_hash; do
    test "$d" = "$donor"
    old="$root/maps/$j"
    db="$root/index/$index"
    ref="$root/verified/$d"
    echo "$original_hash  $old/results.sha256
$index_hash  $db/index.sha256
$donor_hash  $ref/file.sha256" |sha256sum -c -
    (cd "$old";sha256sum --quiet -c results.sha256)
    if test "$verified" = 0;then
        (cd "$db";sha256sum --quiet -c index.sha256)
        (cd "$ref";sha256sum --quiet -c file.sha256)
    fi
    mkdir "$out/$j"
    singularity exec --cleanenv -B "$root/source/replay.py:/replay.py:ro" -B "$old:/primary:ro" \
        -B "$db:/index:ro" -B "$out/$j:/out" -B "$ref:/ref:ro" "$image" bash -s -- "$n" "$SLURM_CPUS_PER_TASK" <<'RUN'
set -euo pipefail
export PATH=/opt/envs/annotation/bin:$PATH HOME=/out/home TMPDIR=/out/tmp
cd /out
mkdir home tmp
py=/opt/envs/omark/bin/python
count=$("$py" -B /replay.py select /primary/gmap.gff3 /ref/reference.cds.fasta subset.fasta)
[[ "$count" =~ ^[0-9]+$ ]]
if test "$count" -gt 0; then
    gmap -D /index -d DB -t "$2" -f 2 -n "$1" --ordered subset.fasta > repeat.gff3 2>repeat.log
    grep -E "Processed $count quer(y|ies)" repeat.log
    test -s repeat.gff3
else
    : > repeat.gff3
fi
"$py" -B /replay.py check /primary/gmap.gff3 repeat.gff3 > receipt.txt
grep -Fx "VERIFIED_REPLAY $count" receipt.txt
sha256sum subset.fasta repeat.gff3 receipt.txt > hashes.sha256
RUN
    echo "CHECKED $sp $d $n $j $(sha256sum "$out/$j/repeat.gff3" |cut -c1-64)"
    verified=$((verified+1))
done < <(awk -F'\t' -v i="$SLURM_ARRAY_TASK_ID" 'NR>1&&$1==i' "$table")
test "$verified" -eq 4
echo "REPLAY_DONE $donor $verified"
