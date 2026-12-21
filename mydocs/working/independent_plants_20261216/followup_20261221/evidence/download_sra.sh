#!/bin/bash
set -euo pipefail
echo "606b2b99710a41a32354b3e4c9cb3570ed077bcb7a23a10bd832d7fc7c57b27a  provenance/short_runs.tsv"|sha256sum -c -
row=$(awk -F'\t' -v name="$1" '$2==name {print $2,$8,$9,$10}' provenance/short_runs.tsv)
read -r id bytes md5 url <<< "$row"
[[ "$id" == "$1" && "$url" == "https://sra-pub-run-odp.s3.amazonaws.com/sra/$id/$id" ]]
mkdir "raw/$id"
cd "raw/$id"
/usr/bin/curl --connect-timeout 25 --retry 4 --retry-delay 4 --max-time 2600 --fail --silent --show-error "$url" -o "$id.sra"
test "$(stat -c %s "$id.sra")" = "$bytes"
echo "$md5  $id.sra"|md5sum -c -
vdb-validate "$id.sra" > vdb.log 2>&1
grep -E 'is consistent|consistent$' vdb.log|tail -n1
sha256sum "$id.sra" >"$id.sha256"
chmod 400 "$id.sra"
echo "VERIFIED_SRA $id $bytes $(date -Is)"
