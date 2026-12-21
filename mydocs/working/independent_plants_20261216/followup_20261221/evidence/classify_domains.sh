#!/bin/bash
set -euo pipefail
umask 077
R="${B:?}/review_20261221"
cd "$R/tecode"
sha256sum -c tecode.sha256
echo '03d6bd46658381d064be3e977ab78728a7538b3acb877358143e6130f05dff10  te_inputs.tsv' | sha256sum -c -
work=$R/te_screen
mkdir "$work"
while read -r sp arm expected hash; do
    path="$W/panel/$sp/$arm.pep"
    echo "$hash  $path" |sha256sum -c -
    awk -v prefix="${sp}_${arm}_" -v n="$expected" '
        /^>/ {++i; if ($0 != ">p"i) exit 3; print ">"prefix"p"i; next}
        {print}
        END {if(i!=n) exit 4}' "$path" >> "$work/dna_methods.faa"
done < <(tail -n+2 te_inputs.tsv)
cd "$work"
test "$(grep -c '^>' dna_methods.faa)" -eq 414354
sha256sum dna_methods.faa
taskset -c 5 singularity exec --cleanenv -B "$work:/out" "$B/models/Sylvan_20260930_helixer.sif" bash -s <<'TE'
set -euo pipefail
cd /opt/envs/repeat/lib/python3.11/site-packages/TEsorter
echo '343097ee5902eec8a1e1f944aab8e29f3ad7eb8b3dfb479936ecb16c0e79dac8  app.py
361533077184f805066b89787ab56590cbcb380c00759c3f826564c00888247f  database/REXdb_protein_database_viridiplantae_v4.0.hmm
e1689ce9336ede70bb4ab1db8f3fbdc13ac4a2479aadc60ba37edb71d5a4693e  database/REXdb_protein_database_viridiplantae_v4.0.hmm.h3f
6fceb7dd26c3767cb48e0ff36b5d386a9553e3b2441e0d537e25ac336a5e5422  database/REXdb_protein_database_viridiplantae_v4.0.hmm.h3i
05f0023bd40d683e08ebe5dc71f65351f375f8f9b30f5c52602c000c0c680ba0  database/REXdb_protein_database_viridiplantae_v4.0.hmm.h3m
b2310d664617b121c1a7239b77bccb2721391c27ce6c74eb6dce2e41c64c231d  database/REXdb_protein_database_viridiplantae_v4.0.hmm.h3p' | sha256sum -c -
cd /out
export HOME=/out/home PATH=/opt/envs/repeat/bin:$PATH OMP_NUM_THREADS=1
mkdir home
TEsorter dna_methods.faa -db rexdb-plant -st prot -dp2 -nolib -pre screen -p 1 -nocln -tmp work >stdout.txt 2>stderr.txt
TE
grep 'total 414354 sequences' stderr.txt
grep 'sequences classified by HMM' stderr.txt
grep 'Pipeline done\.' stderr.txt
tail -n1 screen.domtbl |grep -Fx '# [ok]'
cmp screen.domtbl dna_methods.faa.domtbl
test "$(wc -l <screen.cls.tsv)" -eq "$((1+$(awk '/sequences classified by HMM/{print $(NF-4)}' stderr.txt)))"
sha256sum screen.cls.tsv screen.dom.tsv screen.dom.gff3 screen.domtbl stderr.txt > results.sha256
cat results.sha256
echo COMPLETE_TE_SCREEN
