#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/plant_libraries.sh"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
printf '@IP5.1.AC/1\nACGT\n+\nIIII\n@IP5.2.AC/1\nACTA\n+\nIIII\n' > mate
plant_check_mate mate IP5 1 AC 2
for args in "IP5 2 AC 2" "IP4 1 AC 2" "IP5 1 AG 2" "IP5 1 AC 3"; do
 if plant_check_mate mate $args;then exit 1;fi
done
sed 's/IP5.2/IP5.3/' mate > gap
if plant_check_mate gap IP5 1 AC 2;then exit 1;fi
sed 's/IIII/III/' mate > short
if plant_check_mate short IP5 1 AC 2;then exit 1;fi
# A sequencing error in an index is shared by both mates of one spot.
sed 's/2.AC/2.AT/' mate > varied
sed 's|/1$|/2|' varied > reverse
a=$(plant_check_mate varied IP5 1 AC 2)
b=$(plant_check_mate reverse IP5 2 AC 2)
c=$(plant_check_mate mate IP5 1 AC 2)
test "$a" = "$b" && test "$b" != "$c" || exit 1
echo "SPLIT_MATE_TESTS_PASSED"
