#!/bin/bash
# Score raw GMAP separately from the ALLHiC contig correspondence file.
set -euo pipefail
umask 077
export LC_ALL=C
cd "${J:?}/gmap21"
echo "${PLAN_SHA:?}  source/${PLAN:?}"|sha256sum -c -
echo "b5dec998682550e3cc231ace4c0893109d090a89d0ebcf540e1a9d4b33065a73  source/gmap2AlleleTable.pl"|sha256sum -c -
row=$((SLURM_ARRAY_TASK_ID+2))
IFS=$'\t' read -r sp donor n idx nquery idxhash dhash < <(sed -n "${row}p" "source/$PLAN")
ref="$PWD/verified/$donor"
db="$PWD/index/$idx"
allele="$PWD/source/gmap2AlleleTable.pl"
image=/data/gpfs/assoc/pgl/data/Deschampsia/sylvan/singularity/Sylvan_20260930_helixer.sif
echo "be38cf023592bd356f3a4efb2b1780a863a832af01cc1343a5cab4a2207c9621  $image
$idxhash  $db/index.sha256
$dhash  $ref/file.sha256" |sha256sum -c -
(cd "$db";sha256sum --quiet -c index.sha256)
(cd "$ref";sha256sum --quiet -c file.sha256)
test "$(grep -c '^>' "$ref/reference.cds.fasta")" -eq "$nquery"
test "$(grep -c -P '\tgene\t' "$ref/reference.gff3")" -eq "$nquery"
out="$PWD/maps/${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID"
mkdir "$out"
cd "$out"
echo "MAPPING $sp $donor $n $nquery $(date -Is)"
singularity exec --cleanenv -B "$db:/index:ro" -B "$ref:/ref:ro" -B "$out:/out" \
  -B "$allele:/gmap2AlleleTable.pl:ro" "$image" bash -s -- "$n" "$SLURM_CPUS_PER_TASK" <<'MAP'
set -euo pipefail
export PATH=/opt/envs/annotation/bin:$PATH HOME=/out/home TMPDIR=/out/tmp LC_ALL=C
cd /out; mkdir home tmp
echo 'd359e1683a26be0a0ef9ed2b92c6d52fffb9cdf31353e82bea2da4f0a39cfca4  /opt/envs/annotation/bin/gmap.sse42'|sha256sum -c -
gmap -D /index -d DB -t "$2" -f 2 -n "$1" --ordered /ref/reference.cds.fasta >gmap.gff3 2>gmap.log
perl /gmap2AlleleTable.pl /ref/reference.gff3 >allele.out 2>allele.err
MAP
grep -F "Processed $nquery queries" gmap.log
test -s gmap.gff3 && test -s Allele.ctg.table
test ! -s allele.err
awk -F'\t' '!/^#/ { if(NF!=9)exit 5; n[$3]++ }END{ if(!(n["gene"]>0 && n["exon"]>0 && n["mRNA"]>0 && n["CDS"]>0))exit 6;print "FEATURES",n["gene"],n["mRNA"],n["exon"],n["CDS"] }' gmap.gff3
sha256sum gmap.gff3 Allele.ctg.table gmap.log > results.sha256
cat results.sha256
echo "GMAP_PROJECTION_DONE $sp $donor $n $(date -Is)"
