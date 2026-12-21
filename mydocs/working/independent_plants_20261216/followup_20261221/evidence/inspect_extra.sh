#!/bin/bash
set -euo pipefail
umask 077
cd "$B/review_20261221/raw_extra"
sha256sum -c raw_extra.sha256
echo "1e1d3a96a65e6a82991bc1fc2da25b0cd1f9e37838a93fdf6d942726e103ca16  matched_rna.tsv" |sha256sum -c -
for sp in Pse Vpi Zjp Cro;do
    echo "$sp $(date -Is)"
    pre="$B/prepped/$sp"
    read -r bam bai < <(awk -F'\t' -v s="$sp" '$1==s{print $10,$11}' matched_rna.tsv)
    echo "$bam  $pre/rna/aligned.bam
$bai  $pre/rna/aligned.bam.bai" |sha256sum -c -
    read -r sha path < <(awk -v s="$sp.tsv" '$2==s{print $1,$2}' flagged.sha256)
    "$HOME/micromamba/envs/tg_rna/bin/python" -B short_support.py "../flagged_new/$path" "$sha" "$pre/nuclear.fa.fai" "$pre/rna/aligned.bam" "$sp.tsv"
done
sha256sum Pse.tsv Vpi.tsv Zjp.tsv Cro.tsv > original_alignment_counts.sha256
echo ALL_INITIAL_RNA_VERIFIED
