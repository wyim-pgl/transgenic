#!/bin/bash
# The frozen protein FASTA is reproduced from all 12 checked shards, never from annotation.
set -euo pipefail
umask 077
export LC_ALL=C
cd "${J:?}"
idx=${SLURM_ARRAY_TASK_ID:?}
names=(Zjp Cro Pse Vpi)
soft=(651b6cc46e6e06116a1682335468c2513a7e8f83d454c92dda11da5eb69d09fa
      485e83378d2bf160863cfa3617400fe0aae749ed94d141907ea51f274774fddf
      1631caf960c87a0af0c3c7e65cb9c281c76e633b3f448b11900d2b3dfa6d4b04
      c0a5a139e21a28ad03c328ceb3d41b0d1394ba567657e67ba08b08556850ad46)
sp=${names[idx]}
test "$sp" = Pse
test "$SLURM_CPUS_PER_TASK" = 64
ledger="$J/logs/fresh_Pse_6343861_29.tsv"
echo "5e05386fea3c9896c159e197dfc4fb2f4dea6e0a4d78b0de39c63a043fd95299  $ledger" |sha256sum -c -
test "$(wc -l < "$ledger")" -eq 13
folder="$J/galba/${sp}_${SLURM_ARRAY_JOB_ID}"
mkdir "$folder"
cp "dna/$sp/soft/nuclear.fa" "$folder/genome.fa"
echo "${soft[idx]}  $folder/genome.fa" | sha256sum -c -
echo "9bb2616c484a2cd45b74fdf2692e10fde81501126c9223edeb43c80fd8f63a77  tool/GALBA.sif"|sha256sum -c -
grp=all
ref=52a392af630f131e722e5b399769e5a78567435ac6caddbcbf5c2b1d469bb95c
queries=12115085
if [ "$sp" = Vpi ];then
 grp=minus_vitis
 ref=f545362a70a09e01a67ccbab9e44fa8d3892ea16152c276073af3926ae7b7a27
 queries=12024281
fi
cat "prot/batch_${PROT_ID:?}/${grp}_"{0..11}.faa > "$folder/input.faa"
echo "$ref  $folder/input.faa" |sha256sum -c -
echo "GALBA_START $sp $queries";date -Is
joins="$J/script/${SOURCE_COMMIT:?}"
echo "4257d366ee3941f4a70d67daad8a5adb3b13b4ef3bca0b71e6685c3e6d7a9e12  $joins/plant_galba_ids.py" | sha256sum -c -
echo "fa8dfd7282bc778fe060a007a9e60fb94368e049ea98a1f0aa35fec252451ed3  $joins/test_plant_galba_ids.py" | sha256sum -c -
cp "$ledger" "$folder/fresh_sources.tsv"
jobs=(6343861 6343861 6343861 6343861 6343861 6343861 6343861 6343861 6343861 6343861 6343861 6343861)
for part in {0..11};do
    raw="$J/galba/raw_Pse_${jobs[part]}_$part"
    test "$(awk -v i="$part" 'NR>1 && $2==i {print $3}' "$ledger")" = "${jobs[part]}_$part"
    h=$(awk -v i="$part" 'NR>1 && $2==i {print $11}' "$ledger")
    echo "$h  $raw/mapped.aln" | sha256sum -c -
    ln "$raw/mapped.aln" "$folder/source_$part.aln"
    cat "$raw/mapping.log" >> "$folder/fresh_mapping.log"
done
singularity exec --cleanenv -B "$joins:/join:ro" -B "$folder:/job" "$J/tool/GALBA.sif" bash -s -- "tg19${sp}" "${SLURM_CPUS_PER_TASK:?}" <<'GAL'
set -euo pipefail
cd /job
gff=/opt/conda/lib/python3.10/site-packages/pygustus
python3 /join/plant_galba_ids.py "$gff" /job/lib
export PYTHONPATH="/job/lib${PYTHONPATH:+:$PYTHONPATH}"
module=$(python3 -c 'from pygustus import gff_methods as g;print(g.__file__)')
test "$module" = /job/lib/pygustus/gff_methods.py
echo "b76c0d1ad4c1f9dcd5589d91b7f9d05b12359fabd32abd391c284ee5935d82f2  $module" | sha256sum -c -
python3 /join/test_plant_galba_ids.py "$module"
export GALBA_ID_QC=/job/join_checks.tsv
mkdir bin
cat > bin/miniprot <<'WRAPPER'
#!/bin/bash
set -euo pipefail
if [ "$1" = -I ];then
    test "$#" = 6
    test "$*" = "-I -ut64 --outn=1 --aln /job/galba/genome.mpi /job/input.faa"
    test ! -e /job/verified-stream.sha256
    test ! -s /job/galba/protein_alignment_miniprot.aln
    echo "FRESH_SHARDS Pse_6343861" >&2
    cat /job/source_0.aln
    cat /job/source_1.aln
    cat /job/source_2.aln
    cat /job/source_3.aln
    cat /job/source_4.aln
    cat /job/source_5.aln
    cat /job/source_6.aln
    cat /job/source_7.aln
    cat /job/source_8.aln
    cat /job/source_9.aln
    cat /job/source_10.aln
    cat /job/source_11.aln
    sha256sum /job/galba/protein_alignment_miniprot.aln > /job/verified-stream.sha256
    test "$(cut -d " " -f1 /job/verified-stream.sha256)" = "0f16882a8c5ac9848170b2d45aee661c98d97d3c379fcc7441d21d8283179b45"
    echo "VERIFIED_FRESH_ALIGNMENT_COMPLETE" >&2
    exit 0
fi
exec /opt/miniprot/miniprot -K 512k "$@"
WRAPPER
chmod 700 bin/miniprot
cp -R /opt/Augustus/config /job/config;chmod -R u+rwX /job/config
export AUGUSTUS_CONFIG_PATH=/job/config
export HOME=/job/home; export TMPDIR=/job/tmp;mkdir "$HOME" "$TMPDIR"
galba.pl --genome=/job/genome.fa --prot_seq=/job/input.faa --species="$1" --gff3 --threads="$2" --workingdir=/job/galba --AUGUSTUS_CONFIG_PATH=/job/config --AUGUSTUS_BIN_PATH=/opt/Augustus/bin --AUGUSTUS_SCRIPTS_PATH=/opt/Augustus/scripts --MINIPROT_PATH=/job/bin
GAL
cd "$folder/galba"
awk '$1=="/job/galba/augustus.hints.gff" && $2~/^[1-9][0-9]*$/{n++; print "JOINED_IDS",$2}END{exit n!=2 || NR!=2}' "$folder/join_checks.tsv"
awk -F'\t' '$3=="gene"{if (g[$9]++) exit 1} $3=="transcript"{if (t[$9]++) exit 1} END{print "FINAL_JOIN",length(g),length(t);if (!length(g) || !length(t)) exit 1}' archive/augustus.hints.gff
test -s GALBA.log
tail -n7 GALBA.log
grep -q 'GALBA RUN FINISHED' GALBA.log
test -s galba.gff3
test -s galba.gtf
test -s galba.aa
test -s galba.codingseq
test -s errors/miniprot.stderr
grep -q "^VERIFIED_FRESH_ALIGNMENT_COMPLETE" errors/miniprot.stderr
grep -q "^0f16882a8c5ac9848170b2d45aee661c98d97d3c379fcc7441d21d8283179b45 " "$folder/verified-stream.sha256"
awk -v n="$queries" '/mapped [0-9]+ sequences/{s+=$(NF-1)}END{print "protein counts",s,n;exit (s!=n)}' "$folder/fresh_mapping.log"
awk -F'\t' '$3=="CDS"{n++}END{print "CDS rows",n;exit n==0}' galba.gtf
sha256sum galba.gff3 galba.gtf galba.aa galba.codingseq |tee results.sha256
echo "GALBA_FINISHED $sp";date -Is
