#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C
cd "${J:?}"
mp=/data/gpfs/assoc/pgl/bin/conda/conda_envs/busco5/bin/miniprot
echo "f8822f41eceb53a6ca611bd6606faf035aeb913030d1dede7fd7889ab37d4f52  $mp" |sha256sum -c -
cd manifest
echo "2da7c6523bdc977191c2784cf98b3c72d68d533ae048e0efa9109b4b55378f89  locked.sha256"|sha256sum -c -
sha256sum --quiet -c locked.sha256
cd ..
for sp in Vpi Pse Zjp Cro;do
 awk -F'\t' -v id="$sp" '$1==id{print $10"  dna/"id"/nuclear.fa"}' manifest/assemblies.tsv|sha256sum -c -
done
src=prot/odb12_Viridiplantae.filtered.fa.gz
echo "fa0795b60ea8460f0f8956ca91ec64914d96e6689dd8441d0be98ce448e1c25f  $src"|sha256sum -c -
start="prot/batch_${SLURM_JOB_ID:?}"
mkdir "$start"
gzip -dc "$src" |awk -v p="$start" '
/^>/ {sub(/[ \t].*$/,"");t=int(n/1010000);n++;all=p"/all_"t".faa";rmv=($1~/^>(103349|29760|96939)_/);v=p"/minus_vitis_"t".faa";if(!rmv)kept++}
{print > all; if(!rmv)print > v}
END {if(n!=12115085 || kept!=12024281) exit 10}'
cd "$start"
for g in all minus_vitis;do
 if [ "$g" = all ];then h=52a392af630f131e722e5b399769e5a78567435ac6caddbcbf5c2b1d469bb95c;else h=f545362a70a09e01a67ccbab9e44fa8d3892ea16152c276073af3926ae7b7a27;fi
 test "$(cat ${g}_{0..11}.faa|sha256sum|cut -d' ' -f1)" = "$h"
 for i in {0..11};do f=${g}_$i.faa; echo -e "$f\t$(grep -c '^>' "$f")\t$(sha256sum "$f"|cut -d' ' -f1)"; done
done |tee inputs.tsv
test "$(wc -l < inputs.tsv)" -eq 24
echo MP_INPUTS_OK;date -Is
