#!/bin/bash
# One immutable index for each frozen target. No target annotations are mounted.
set -euo pipefail
umask 077
export LC_ALL=C
cd "${J:?}"
species=(Vpi Pse Zjp Cro)
sp=${species[${SLURM_ARRAY_TASK_ID:?}]}
out="$J/gmap21/index/${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID"
image=/data/gpfs/assoc/pgl/data/Deschampsia/sylvan/singularity/Sylvan_20260930_helixer.sif
ref="$J/dna/$sp/nuclear.fa"
echo '4e3d0532f76277d0bebddd31feb79c98f96761ae88832df1ad90a2133cfef5cd  manifest/assemblies.tsv' | sha256sum -c -
read -r n bp sha < <(awk -v s="$sp" '$1==s{print $3,$4,$10}' manifest/assemblies.tsv)
echo "$sha  $ref"|sha256sum -c -
echo "be38cf023592bd356f3a4efb2b1780a863a832af01cc1343a5cab4a2207c9621  $image" | sha256sum -c -
mkdir "$out"
cd "$out"
test "$(grep -c '^>' "$ref")" -eq "$n"
echo "BUILD $sp $n $bp $(date -Is)"
singularity exec --cleanenv -B "$out:/work" -B "$ref:/target.fa:ro" "$image" bash -s <<'BUILD'
set -euo pipefail
cd /work
export PATH=/opt/envs/annotation/bin:$PATH HOME=/work/home TMPDIR=/work/tmp
mkdir home tmp
echo 'c4a36d1bb2515f95eb8d4cbba9fb90b47fad9f00af7818f880bf3ff13c088caa  /opt/envs/annotation/bin/gmap_build
d359e1683a26be0a0ef9ed2b92c6d52fffb9cdf31353e82bea2da4f0a39cfca4  /opt/envs/annotation/bin/gmap.sse42' |sha256sum -c -
gmap_build -D /work -d DB /target.fa > build.out 2> build.log
test -s DB/DB.chromosome.iit
test -s DB/DB.genomecomp
BUILD
test "$(wc -l <DB/DB.chromosome)" -eq "$n"
awk '{if($1~/^>/){if(name)print name,len;name=substr($1,2);len=0}else{len+=length($1)}}END{print name,len}' "$ref" |sort > expected.txt
awk '{print $1,$3}' DB/DB.chromosome|sort > indexed.txt
cmp expected.txt indexed.txt
test "$(awk '{s+=$2}END{print s}' indexed.txt)" -eq "$bp"
find DB -type f -print0 |sort -z|xargs -0 sha256sum > index.sha256
sha256sum index.sha256
echo "GMAP_INDEX_CONFIRMED $sp $n $bp $(date -Is)"
