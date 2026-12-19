#!/bin/bash
# One frozen peptide selection per task. Reuse the identical offline commands on both hosts.
set -euo pipefail
umask 077
cd "${J:?}"
code="$J/script/${SOURCE_COMMIT:?}/plant_quality.py"
echo "c4f10e1307dda55ccac9a2972b6fde7876bff53cb0beaf0373a61e3e67c38a3c  $code" |sha256sum -c -
checker="$J/script/$SOURCE_COMMIT/plant_omamer_coverage.py"
echo "be6c99e2d1b9a97e35f33a852694e1dc94501e182714dcbee856fe4d33966adb  $checker" |sha256sum -c -
image=/data/gpfs/assoc/pgl/data/Deschampsia/sylvan/singularity/Sylvan_20260930_helixer.sif
db="$J/qtools"
in="$db/${Q_REGISTER:?}.tsv"
echo "$Q_REGISTER  $in"|sha256sum -c -
i=${SLURM_ARRAY_TASK_ID:?}
read -r idx sp arm taxon count sha rel < <(awk -F'\t' -v i="$i" 'NR>1 && $1==i' "$in")
test "$idx" -eq "$i"
case "$sp:$taxon" in
 Ath:3702|Pse:190712|Zjp:309978|Vpi:228411|Cro:512623) ;;
 *) exit 2 ;;
esac
[[ "$arm" =~ ^[a-zA-Z0-9_]+$ ]] && [[ "$rel" =~ ^([a-zA-Z0-9_]+/)*[a-zA-Z0-9_]+[.]pep$ ]] || exit 3
pep="$db/$rel"
echo "$sha  $pep" |sha256sum -c -
test "$(grep -c '^>' "$pep")" = "$count"
test "$count" -gt 0
if [ "$sp" = Ath ];then
 echo "be38cf023592bd356f3a4efb2b1780a863a832af01cc1343a5cab4a2207c9621  $image"|sha256sum -c -
 echo "53adf8307e244c3901e8e432e015f16f895efb777ea1f693e739169e0defb242  $db/LUCA.h5"|sha256sum -c -
 echo "f29bb38d82489cda30852ce273627bc3260cb75eea7a0b182a666d05221156d5  $db/taxa.sqlite"|sha256sum -c -
 echo "a7d2ffcea91fedfe083993360178c1ec77eeedd522c0dc696940ee5df54b37f8  $db/embryophyta_odb10.sha256"|sha256sum -c -
 (cd "$db/embryophyta_odb10"; sha256sum --quiet -c ../embryophyta_odb10.sha256)
else
 echo "d8c99eb5acfcf810e50aba30c00682069820308cbb718db9ec721b927dc67859  $db/${TOOL_LOCK:?}"|sha256sum -c -
 (cd "$db";sha256sum --quiet -c "${TOOL_LOCK:?}")
fi
out="$J/protein_qc/${SLURM_ARRAY_JOB_ID}_${idx}"
mkdir "$out"
echo "START $sp $arm $count";date -Is
mounts=(-B "$out:/out" -B "$db:/db:ro" -B "$db/embryophyta_odb10:/embryophyta_odb10:ro" -B "$pep:/query.pep:ro")
if [ "$arm" = MP ]; then
 indexer="$J/script/$SOURCE_COMMIT/plant_busco_index.py"
 reader=/opt/envs/filter/lib/python3.12/site-packages/busco/busco_tools/hmmer.py
 echo "e212b8f04e8fc11e739c2394c64ceb664b0ba10c1a77aca76c06ce51867a26f0  $indexer" |sha256sum -c -
 singularity exec --cleanenv -B "$indexer:/index.py:ro" -B "$out:/out" "$image" \
  /opt/envs/filter/bin/python -B /index.py "$reader" /out/hmmer.py
 echo "e111b02552004636061745d11879e9efa9e4a79ce8d2b0cc2e1255f944dcb014  $out/hmmer.py" |sha256sum -c -
 chmod 400 "$out/hmmer.py"
 mounts+=(-B "$out/hmmer.py:$reader:ro")
 echo "e111b02552004636061745d11879e9efa9e4a79ce8d2b0cc2e1255f944dcb014  $reader" |singularity exec --cleanenv "${mounts[@]}" "$image" sha256sum -c -
 lookup="$J/script/$SOURCE_COMMIT/plant_omark_index.py"
 lib=/opt/envs/omark/lib/python3.11/site-packages/omark
 echo "daf4c75b13f5916a32e0253224e3ace1c77b0ae3381936496a6fa8314e0317e7  $lookup" |sha256sum -c -
 singularity exec --cleanenv -B "$lookup:/lookup.py:ro" -B "$out:/out" "$image" \
  /opt/envs/omark/bin/python -B /lookup.py "$lib" /out/omark_reader
 chmod 400 "$out/omark_reader/"*.py
 mounts+=(-B "$out/omark_reader/scoring.py:$lib/scoring.py:ro" -B "$out/omark_reader/files.py:$lib/files.py:ro")
 printf '%s  %s\n' "848571f2da9784e4f903b4545d524c15aa75a232f8d974b28166896b93d0267e" "$lib/scoring.py" \
  "c123c11ff14e81670be6948a769ff2688f45edb44635234b03284c8721106c69" "$lib/files.py" |singularity exec --cleanenv "${mounts[@]}" "$image" sha256sum -c -
fi
restore=
if [ -n "${HMMER_AUDIT:-}" ]; then
 test "$arm" = MP
 test "$Q_REGISTER" = "3037130383418406efed076f17271ce1d87042efbca1e4d130cce1538624ead5"
 test "$idx" -le 3
 scripts="$J/script/$SOURCE_COMMIT"
 echo "058708cd98125f0c11032d41a9dbc7c916ae4770cc36536286aa86e5719fc9f9  $scripts/plant_hmmer_audit.py" |sha256sum -c -
 echo "9e8d0d756256613a0527f45b5c3c0a818f0a06d759b98faaf1286861e2547524  $scripts/plant_hmmer_restore.py" |sha256sum -c -
 singularity exec --cleanenv -B "$J:$J:ro" -B "$out:/fresh" "$image" \
  /opt/envs/filter/bin/python -B "$scripts/plant_hmmer_restore.py" "$J" "$idx" "$HMMER_AUDIT" /fresh
 restore="--restart "
fi
sed -n '/^INNER = r"""$/,/^"""$/{ /^INNER =/d; /^"""$/d; p; }' "$code" |
 sed "s|^busco -i /query.pep -m proteins |&$restore|" |
 singularity exec --cleanenv "${mounts[@]}" "$image" bash -s -- "$taxon" "${SLURM_CPUS_PER_TASK:?}" >"$out/tool.log" 2>&1
cd "$out"
tail -n5 tool.log
grep -q '^PIPELINE_DONE$' tool.log
if [ -n "$restore" ]; then
 grep -F 'Skipping HMMER run as output already processed' busco.stdout
 IFS=: read -r -a receipts <<< "$HMMER_AUDIT"
 echo "${receipts[idx+1]}  $out/verified_search.sha256" |sha256sum -c -
 (cd result/run_embryophyta_odb10/hmmer_output;sha256sum --quiet -c "$out/verified_search.sha256")
 echo "UNCHANGED_SEARCH $sp 1614"
fi
test -s result/run_embryophyta_odb10/short_summary.txt
test -s omark/query.sum
assessed=$(singularity exec --cleanenv -B "$out:/out" -B "$pep:/query.pep:ro" \
 -B "$checker:/audit.py:ro" "$image" /opt/envs/omark/bin/python /audit.py \
 /query.pep /out/query.omamer "$count" /out/omamer_below_k.tsv)
[[ "$assessed" =~ ^[1-9][0-9]*$ ]]
test "$((assessed + $(wc -l < omamer_below_k.tsv) - 1))" -eq "$count"
echo "OMAMER_ROWS $assessed $count"
sha256sum omamer_below_k.tsv
grep -q 'n:1614' result/run_embryophyta_odb10/short_summary.txt
test "$(grep -oE 'there are [0-9]+ proteins' omark/query.sum)" = "there are $assessed proteins"
sha256sum result/run_embryophyta_odb10/short_summary.txt omark/query.sum > quality.sha256
cat quality.sha256
echo "QUALITY_TASK_DONE $sp $arm $count"
date -Is
