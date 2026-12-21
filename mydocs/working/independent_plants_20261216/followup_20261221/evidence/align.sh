#!/bin/bash
# Run on the separate validation panel only. Outputs are per run.
set -euo pipefail
cd "${R:?}"
sp=${1:?}
id=${2:?}
echo "606b2b99710a41a32354b3e4c9cb3570ed077bcb7a23a10bd832d7fc7c57b27a  provenance/short_runs.tsv"|sha256sum -c -
read -r spots md5 < <(awk -F'\t' -v a="$sp" -v b="$id" '$1==a && $2==b {print $6,$9}' provenance/short_runs.tsv)
archive="$R/raw/$id"
(cd "$archive"; sha256sum -c "$id.sha256";grep -F "Database '$id.sra' is consistent" vdb.log;echo "$md5  $id.sra"|md5sum -c -)
sha256sum --quiet -c "index/$sp/index.sha256"
out="$R/rna/$id"
mkdir "$out"
cd "$out"
mkdir scratch
date -Is
fasterq-dump -e 2 --split-files --skip-technical -t scratch -O scratch "$archive/$id.sra" >dump.log 2>&1
fastp -w 2 -l 35 -q 20 -u 40 -n 5 --detect_adapter_for_pe --dont_eval_duplication \
    -i "scratch/${id}_1.fastq" -I "scratch/${id}_2.fastq" -o scratch/R1.fq -O scratch/R2.fq \
    -j fastp.json -h fastp.html 2>fastp.log
date -Is
hisat2 --dta --new-summary --no-unal --seed 20261216 -p 5 -x "$R/index/$sp/target" \
    -1 scratch/R1.fq -2 scratch/R2.fq --summary-file alignment.summary 2>hisat.log \
  | samtools view -u -F 2308 - | samtools sort -@ 2 -m 512M -T scratch/sort -o aligned.bam -
samtools quickcheck -v aligned.bam
samtools index -@ 2 aligned.bam
samtools idxstats aligned.bam >idxstats.tsv
cut -f1,2 "$W/data/prepped/$sp/nuclear.fa.fai" | diff -u - <(awk -F'\t' 'BEGIN{OFS=FS} $1!="*"{print $1,$2}' idxstats.tsv)
n=$(samtools view -c aligned.bam)
test "$n" -eq "$(awk '{n+=$3}END{print n}' idxstats.tsv)"
python3 "$R/bin/audit_alignment.py" "$spots" "$n" > counts.tsv
sha256sum aligned.bam aligned.bam.bai alignment.summary fastp.json counts.tsv idxstats.tsv > aligned.sha256
echo "VERIFIED_ALIGNMENT $sp $id $(cat counts.tsv)"
date -Is
