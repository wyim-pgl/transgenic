#!/bin/bash
# Align the two registered FL-cDNA sets to separate folders. Input never uses the evaluation reads.
set -euo pipefail
export PATH="$HOME/micromamba/envs/tg_bench_cpu/bin:$HOME/micromamba/envs/os-bio-python/bin:$PATH"
cd "${W:?}/manifest"
echo "939b9f3d2541ff82e3d17de653272fb62953ef305cf9382fe76b758e9dbe14e0  rna_roles.tsv" |sha256sum -c -
echo "4e3d0532f76277d0bebddd31feb79c98f96761ae88832df1ad90a2133cfef5cd  assemblies.tsv" |sha256sum -c -
test "$(minimap2 --version)" = 2.31-r1302
sp=${1:?}
case "$sp" in
 Zjp) role=lr_input; count=4;;
 Vpi) role=lr_holdout; count=1;;
 *) exit 2;;
esac
fa="${B:?}/prepped/$sp/nuclear.fa"
awk -F'\t' -v s="$sp" -v f="$fa" '$1==s{print $10"  "f}' assemblies.tsv|sha256sum -c -
cd "$B/rna"
done_n=0
while read -r run reads bp;do
 f="$sp/$role/$run/$run.sra"
 sha256sum -c "$f.sha256"
 d="$B/$role/$sp/$run"
 mkdir -p "$B/$role/$sp"
 mkdir "$d"
 echo "BEGIN $sp $run $role $reads $bp $(date -Is)"
 fasterq-dump -e 3 --fasta --skip-technical --seq-defline '>$ac.$si' -t "$d" -o "$d/reads.fa" "$f" >"$d/sra.log" 2>&1
 LC_ALL=C awk -v n="$reads" -v b="$bp" -v r="$run" '
 /^>/{if($1!=">"r"."(++i)){bad++;exit 2};next} {s+=length($0)}
 END{printf "%d %.0f\n",i,s; exit !(i==n&&s==b&&!bad)}' "$d/reads.fa"|tee "$d/input_counts"
 minimap2 -t 6 -ax splice:hq -G 200000 --secondary=no --cs=long "$fa" "$d/reads.fa" 2>"$d/map.log" |
    samtools sort -@ 2 -m 1G -T "$d/tmp" -o "$d/reads.bam" -
 grep -q 'Real time:' "$d/map.log"
 samtools quickcheck -v "$d/reads.bam"
 samtools index -@ 2 "$d/reads.bam"
 samtools flagstat -@ 2 "$d/reads.bam" >"$d/flagstat"
 test "$(samtools view -c -F 2304 "$d/reads.bam")" -eq "$reads"
 (cd "$d";sha256sum reads.fa reads.bam reads.bam.bai > alignment.sha256)
 tail -n3 "$d/map.log"
 echo "LR_ALIGNED $sp $run $reads $(date -Is)"
 done_n=$((done_n+1))
done < <(awk -F'\t' -v sp="$sp" -v role="$role" '$1==sp&&$2==role&&$11=="FL-cDNA"{print $5,$14,$15}' "$W/manifest/rna_roles.tsv")
test "$done_n" -eq "$count"
echo "LONG_READ_BATCH_DONE $sp $role $count"
