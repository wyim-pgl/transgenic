#!/bin/bash
# A clean GALBA alignment from one of the 12 original protein shards.
set -euo pipefail
umask 077
export LC_ALL=C
cd "${J:?}"
case "${SP:?}" in
    Zjp) soft=651b6cc46e6e06116a1682335468c2513a7e8f83d454c92dda11da5eb69d09fa ;;
    Pse) soft=1631caf960c87a0af0c3c7e65cb9c281c76e633b3f448b11900d2b3dfa6d4b04 ;;
    *) exit 2 ;;
esac
i=${SLURM_ARRAY_TASK_ID:?}
test "$i" -ge 0 && test "$i" -lt 12 && test "${SLURM_CPUS_PER_TASK:?}" = 64 || exit 3
dir="$J/prot/batch_6343403"
file="all_$i.faa"
out="$J/galba/raw_${SP}_${SLURM_ARRAY_JOB_ID}_$i"
mkdir "$out"
echo "cc7b6378e1a7465507b805d606ca90d455bbfb78448c7d6e1a04b77ebfe58612  $dir/inputs.tsv"|sha256sum -c -
read -r n sha < <(awk -F'\t' -v f="$file" '$1==f{print $2,$3}' "$dir/inputs.tsv")
echo "$sha  $dir/$file"|sha256sum -c -
echo "$soft  $J/dna/$SP/soft/nuclear.fa"|sha256sum -c -
echo "9bb2616c484a2cd45b74fdf2692e10fde81501126c9223edeb43c80fd8f63a77  tool/GALBA.sif"|sha256sum -c -
echo "FRESH_BEGIN $SP $i $n";date -Is
singularity exec --cleanenv -B "$out:/job" -B "$dir/$file:/input.faa:ro" -B "$J/dna/$SP/soft/nuclear.fa:/genome.fa:ro" "$J/tool/GALBA.sif" bash -s <<'IN'
set -euo pipefail
cd /job
mp=/opt/miniprot/miniprot
"$mp" -K 512k -t64 -d genome.mpi /genome.fa 2> index.log
"$mp" -K 512k -I -ut64 --outn=1 --aln genome.mpi /input.faa > mapped.aln.part 2> mapping.log
IN
cd "$out"
tail -n4 mapping.log
grep -q 'Real time:' index.log
grep -q 'Version: 0.12-r237' mapping.log
tail -n1 mapping.log|grep -q 'Real time:'
awk -v n="$n" '/mapped [0-9]+ sequences/{a+=$(NF-1)}END{print "queries",a,n;exit a!=n}' mapping.log
# Each mapping has four alignment lines. Unmapped proteins have the PAF line alone.
LC_ALL=C awk -F'\t' -v n="$n" '
 BEGIN{split("##ATN ##ATA ##AAS ##AQA",tag," ")}
 state {if($1!=tag[state]){bad++;exit 1};state=(state+1)%5;next}
 {if(NF<12||$1~/^##/){bad++;exit 1};total++;if($5=="*"&&$6=="*")next;
  if(($5!="+"&&$5!="-")||$8<0||$8>=$9||$9>$7){bad++;exit 1};mapped++;state=1}
 END{print "PAF",total,mapped,total-mapped;exit (bad||state||total!=n||mapped<1)}' mapped.aln.part
mv mapped.aln.part mapped.aln
sha256sum mapped.aln mapping.log index.log | tee files.sha256
echo "FRESH_DONE $SP $i $n";date -Is
