#!/bin/bash
set -euo pipefail
script=$(cd "$(dirname "$0")" && pwd)/prepare_plant_pairs.sh
d=$(mktemp -d)
trap 'rm -rf -- "$d"' EXIT
cd "$d"
prefix="$d/SRRtest"
write_mates() {
    printf '@r/1\nACGT\n+\nIIII\n' | gzip -nc > "$prefix.1.fq.gz"
    printf '@r/%s\nTGCA\n+\nIIII\n' "$1" |gzip -nc > "$prefix.2.fq.gz"
    echo '{}' > "$prefix.fastp.json"
    sha256sum "$prefix.1.fq.gz" "$prefix.2.fq.gz" "$prefix.fastp.json" > "$prefix.sha256"
}
write_mates 2
bash "$script" --verify-pair "$prefix" 1
head -1 "$prefix.sha256" > single
mv single "$prefix.sha256"
if bash "$script" --verify-pair "$prefix" 1;then exit 1;fi
write_mates 1
if bash "$script" --verify-pair "$prefix" 1;then exit 1;fi
write_mates 2
if bash "$script" --verify-pair "$prefix" 2;then exit 1;fi
echo PAIR_TESTS_OK
