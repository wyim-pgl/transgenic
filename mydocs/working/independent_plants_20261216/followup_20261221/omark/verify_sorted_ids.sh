#!/bin/bash
# A separate check of the ID and its assigned class, preserving multiplicity.
set -euo pipefail
cd "$B/review_20261221"
export LC_ALL=C
for i in 0 1 2 3;do
  case "$i" in 0) sp=Cro;;1) sp=Pse;;2) sp=Vpi;;3) sp=Zjp;;esac
  test "$(cat "$W/logs/native45_$i.exit")" = 0
  for ext in ump omq;do
    pre=''
    for f in "$PWD/protein_qc/6344789_$i/omark/query.$ext" "$PWD/native_$sp/omark/query.$ext";do
        test -s "$f"
        sha=$(taskset -c 5 awk '/^>/{c=$0;next} {if (!length($0)||!c) exit 3; print $0 "\t" c}' "$f" |taskset -c 6 sort -T "$B/review_20261221/checks45" -S 480M --parallel=1|sha256sum|cut -d' ' -f1)
        if test -n "$pre";then test "$pre" = "$sha";fi
        pre=$sha
    done
    echo "$sp $ext $sha"
  done
done
echo EIGHT_SORTED_PAIRS_MATCHED
