#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C
cd "${J:?}"
idx=${SLURM_ARRAY_TASK_ID:?}
chunk=$((idx / 4))
species=(Zjp Cro Pse Vpi)
sp=${species[idx%4]}
test "$chunk" -ge 0 && test "$chunk" -lt 12
group=all
if [ "$sp" = Vpi ];then group=minus_vitis;fi
mp=/data/gpfs/assoc/pgl/bin/conda/conda_envs/busco5/bin/miniprot
echo "f8822f41eceb53a6ca611bd6606faf035aeb913030d1dede7fd7889ab37d4f52  $mp" |sha256sum -c -
dir="prot/batch_${PROT_ID:?}"
file="${group}_${chunk}.faa"
dna="dna/$sp/nuclear.fa"
echo "$INPUT_HASH  $dir/inputs.tsv"|sha256sum -c -
echo "2da7c6523bdc977191c2784cf98b3c72d68d533ae048e0efa9109b4b55378f89  manifest/locked.sha256"|sha256sum -c -
(cd manifest;sha256sum --quiet -c locked.sha256)
awk -F'\t' -v id="$sp" '$1==id{print $10"  dna/"id"/nuclear.fa"}' manifest/assemblies.tsv|sha256sum -c -
read -r n sha < <(awk -F'\t' -v name="$file" '$1==name{print $2,$3}' "$dir/inputs.tsv")
echo "$sha  $dir/$file"|sha256sum -c -
out="mp/${sp}_${chunk}_${SLURM_ARRAY_JOB_ID}"
mkdir "$out"
echo "$sp $chunk $n";date -Is
"$mp" -t "${SLURM_CPUS_PER_TASK:?}" -P "MP${chunk}_" --gff --outs=0.97 -N 20 "$dna" "$dir/$file" 2>"$out/miniprot.log" |gzip -1 >"$out/aligned.gff.gz.part"
tail -n 4 "$out/miniprot.log"
awk -v n="$n" '/mapped [0-9]+ sequences/{s+=$(NF-1)}END{print "queries",s,n;exit (s!=n)}' "$out/miniprot.log"
grep -q 'Real time:' "$out/miniprot.log"
gzip -t "$out/aligned.gff.gz.part"
gzip -dc "$out/aligned.gff.gz.part"|awk -F'\t' -v s="$sp" 'BEGIN{bad=0}
 $1=="##PAF" {if(s=="Vpi" && $2~/^(103349|96939|29760)_/) bad++;p++}
 $3=="mRNA" {m++}
 $3=="CDS"{c++}
 END{print "paf",p,"mRNA",m,"CDS",c,"excluded",bad;exit (bad!=0 || !m || !c || !p)}'|tee "$out/counts"
mv "$out/aligned.gff.gz.part" "$out/aligned.gff.gz"
sha256sum "$out/aligned.gff.gz" |tee "$out/alignment.sha256"
echo "MP_ALIGNMENT_DONE $sp $chunk $n"; date -Is
