#!/bin/bash
# New libraries only. Verify the primary fragments and their index before counting.
set -euo pipefail
export LC_ALL=C
cd "${R:?}"
sp=$1
id=$2
echo "606b2b99710a41a32354b3e4c9cb3570ed077bcb7a23a10bd832d7fc7c57b27a  provenance/short_runs.tsv"|sha256sum --quiet -c -
read -r expected < <(awk -F'\t' -v s="$sp" -v id="$id" '$1==s&&$2==id{print $6}' provenance/short_runs.tsv)
read -r sha ref < <(awk -v s="$sp.tsv" '$2==s{print $1,$2}' provenance/flagged.sha256)
cd "rna/$id"
sha256sum --quiet -c aligned.sha256
samtools quickcheck -v aligned.bam
read -r n cleaned mapped <counts.tsv
test "$n" = "$expected"
"$HOME/micromamba/envs/os-bio-python/bin/python" -B "$R/bin/short_support.py" "$R/flagged/$ref" "$sha" \
  "$W/data/prepped/$sp/nuclear.fa.fai" aligned.bam screen.tsv
sha256sum screen.tsv > screen.sha256
echo "VERIFIED_FILTER_SUPPORT $sp $id $(wc -l < screen.tsv) $(date -Is)"
