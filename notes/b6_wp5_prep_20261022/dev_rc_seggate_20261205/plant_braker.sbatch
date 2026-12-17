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
folder="$J/braker/${sp}_${SLURM_ARRAY_JOB_ID}"
mkdir "$folder"
cp "dna/$sp/soft/nuclear.fa" "$folder/genome.fa"
echo "${soft[idx]}  $folder/genome.fa" | sha256sum -c -
image="$HOME/scratch/singularity/braker3.sif"
echo "b7c741f83915b3c21da7fa18cf437c04c9b26f7e8a6edcfffffe51686c27ee8e  $image"|sha256sum -c -
rna="$J/dna/$sp/rna"
echo "${RNA_HASH:?}  $rna/rna.sha256"|sha256sum -c -
(cd "$rna";sha256sum -c rna.sha256)
grep -Eq 'Total pairs: 20000000$' "$rna/alignment.summary"
cp "$rna"/aligned.bam{,.bai} "$folder/"
(cd "$folder";grep -E '  aligned\.bam(\.bai)?$' "$rna/rna.sha256"|sha256sum -c -)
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
echo "BRAKER_START $sp $queries";date -Is
singularity exec --cleanenv -B "$folder:/job" "$image" bash -s -- "tg19${sp}" "${SLURM_CPUS_PER_TASK:?}" <<'ETP'
set -euo pipefail
cd /job
cp -R /opt/Augustus/config /job/config
chmod -R u+rwX /job/config
export AUGUSTUS_CONFIG_PATH=/job/config HOME=/job/home TMPDIR=/job/tmp
mkdir "$HOME" "$TMPDIR"
braker.pl --version
samtools quickcheck -v aligned.bam
samtools faidx genome.fa
samtools idxstats aligned.bam | awk '$1!="*"{print $1,$2}' |sort > bam.sizes
awk '{print $1,$2}' genome.fa.fai|sort > fasta.sizes
diff -u fasta.sizes bam.sizes
braker.pl --genome=/job/genome.fa --bam=/job/aligned.bam --prot_seq=/job/input.faa --species="$1" --gff3 --threads="$2" --workingdir=/job/braker --AUGUSTUS_CONFIG_PATH=/job/config --AUGUSTUS_BIN_PATH=/opt/Augustus/bin --AUGUSTUS_SCRIPTS_PATH=/opt/Augustus/scripts
ETP
cd "$folder/braker"
test -s braker.log
tail -n8 braker.log
grep -q 'BRAKER RUN FINISHED' braker.log
grep -q 'gmetp.pl' braker.log
for ext in gff3 gtf aa codingseq;do test -s "braker.$ext";done
awk -F'\t' '$3=="CDS"{n++}END{print "CDS rows",n;exit n==0}' braker.gff3
sha256sum braker.gff3 braker.gtf braker.aa braker.codingseq |tee results.sha256
echo "BRAKER_VERIFIED $sp";date -Is
