#!/bin/bash
set -euo pipefail
umask 077
cd "$B/review_20261221/gmap"
echo 'e9e20780ebecdc5521c24ce46b39e352a5b86ae59dc442ef06ab19da7364832d  sources.tsv' |sha256sum -c -
mkdir raw
while read -r target donor accession item filename expected url;do
    out=raw/$donor/$filename
    mkdir -p "raw/$donor"
    curl -fsSL --retry 3 --max-time 1200 "$url" -o "$out"
    test -s "$out"
    if [[ "$expected" != NA ]];then echo "$expected  $out" | md5sum -c -;fi
    if [[ "$out" == *.gz ]];then gzip -t "$out";fi
    sha256sum "$out" >> raw.sha256
    echo "$target $donor $item $(stat -c %s "$out") $(date -Is)"
done < <(tail -n+2 sources.tsv)
test "$(wc -l <raw.sha256)" -eq 22
sha256sum raw.sha256
echo DONORS_READY
