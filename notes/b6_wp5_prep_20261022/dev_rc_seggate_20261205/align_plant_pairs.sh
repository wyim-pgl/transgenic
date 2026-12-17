#!/bin/bash
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/plant_libraries.sh"
: "${W:?}" "${B:?}"
sp=${1:?}
case $sp in Vpi|Pse|Zjp|Cro);;*)exit 2;;esac
export PATH="$HOME/micromamba/envs/tg_rna/bin:$PATH"
d="$B/prepped/$sp"
dest="$d/rna"
cd "$W/manifest"
echo "2da7c6523bdc977191c2784cf98b3c72d68d533ae048e0efa9109b4b55378f89  locked.sha256"|sha256sum -c -
sha256sum --quiet -c locked.sha256
cd "$d"
test ! -d "$dest"
mkdir "$dest"
test -s index/genome.1.ht2
r1=(); r2=(); n=0
rows=$(plant_library_rows "$sp")
while read -r s target _;do
  prefix="$d/short/$s"
  test -s "$prefix.1.fq.gz" && test -s "$prefix.2.fq.gz" && test -s "$prefix.fastp.json"
  sha256sum "$prefix.1.fq.gz" "$prefix.2.fq.gz" "$prefix.fastp.json" |cut -c1-64 |cmp - <(cut -c1-64 "$prefix.sha256")
  r1+=("$prefix.1.fq.gz");r2+=("$prefix.2.fq.gz");n=$((n+target))
done <<< "$rows"
test "$n" = 20000000; echo "READY $sp $n ${#r1[@]}"
r1s=$(IFS=,;echo "${r1[*]}")
r2s=$(IFS=,;echo "${r2[*]}")
hisat2 -p 6 --dta --new-summary --no-unal --seed 20261216 -x "$d/index/genome" -1 "$r1s" -2 "$r2s" --summary-file "$dest/alignment.summary" 2>"$dest/hisat2.err" | samtools view -u -F 2308 - | samtools sort -@ 3 -m 1200M -T "$W/temp/${sp}_aln" -o "$dest/aligned.bam" -
cd "$dest"
cat alignment.summary
grep -Eq 'Total pairs:[[:space:]]*20000000' alignment.summary
samtools quickcheck -v aligned.bam
samtools index -@ 3 aligned.bam
samtools flagstat -@ 2 aligned.bam > flagstat
samtools view aligned.bam |LC_ALL=C awk '$6~/N/ {n++;if($0~/\tXS:A:[+-]/)x++}END {print n,x;exit !(x>0&&n>0)}'>splice_counts
stringtie aligned.bam -p 4 -o assembled.gtf >stringtie.log 2>&1
test -s assembled.gtf
sha256sum aligned.bam aligned.bam.bai assembled.gtf > rna.sha256
echo "ALIGNED $sp $(date -Is)"
