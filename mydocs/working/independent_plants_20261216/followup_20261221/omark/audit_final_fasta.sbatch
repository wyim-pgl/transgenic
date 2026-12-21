#!/bin/bash
# Audit the output from the accepted runs only. Originals stay read-only.
set -euo pipefail
umask 077
export LC_ALL=C
cd "${J:?}"
out=protein_audit/${SLURM_JOB_ID:?}
mkdir "$out"
echo 'd49359789c1cf32ced3c46f40f218a1159e6a09877f2f284562022f953d088e6  logs/omark_verified_20261221.sha256
460b2fbc8b65375b957e67e5685b0a2e77fbd27b2c2ad78aca9428952cb1d355  logs/qa_proteins32.checked.tsv' |sha256sum -c -
sha256sum -c --quiet logs/omark_verified_20261221.sha256
table=$out/accepted_fasta.tsv
printf 'species\tjob\tfile\trecords\tbytes\tsha256\n' > "$table"
for i in {0..3};do
    job=6344789_$i
    read -r sp n < <(awk -v id="$job" '$2==id && $4=="MP" && $5==$6 {print $3,$5}' logs/qa_proteins32.checked.tsv)
    files=(protein_qc/"$job"/omark/query_*.fasta)
    test "${#files[@]}" = 4
    total=0
    for f in "${files[@]}";do
        test -s "$f"
        m=$(grep -c '^>' "$f")
        name=${f##*/}
        case $name in query_mapped.fasta|query_misplaced.fasta|query_no_hits.fasta) total=$((total+m));;esac
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$sp" "$job" "$name" "$m" "$(stat -c %s "$f")" "$(sha256sum "$f" |cut -c1-64)" >> "$table"
    done
    test "$total" -eq "$n"
    echo "ACCEPTED_FASTA $sp $n"
done
test "$(wc -l < "$table")" -eq 17
sha256sum "$table"
echo SOURCE_FASTA_CHECKED
