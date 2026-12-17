#!/bin/bash
# Raw SRA, pass logs and the paired outputs are retained. Expanded intermediates are scratch files.
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/plant_libraries.sh"
check_ids() (
 local prefix=$1 expected=$2 suffix=$3 ids m
 ids=$(mktemp -d)
 trap 'rm -rf -- "$ids"' EXIT
 for m in 1 2;do
   pigz -dc -p 2 "$prefix.$m.fq.gz$suffix" | LC_ALL=C awk -v n="$expected" -v m="$m" '
   NR%4==1 {
     if(substr($1,1,1)!="@")exit 3
     if($1~/\/[12]$/ && substr($1,length($1),1)!=m)exit 5
     if($2~/^[12]:[YN]:/ && substr($2,1,1)!=m)exit 6
     sub("/[12]$","",$1)
     print $1
   }
   END{if(NR!=4*n)exit 4}' > "$ids/$m"
 done
 cmp "$ids/1" "$ids/2"
)
check_receipt() {
 local p=$1
 sha256sum "$p.1.fq.gz" "$p.2.fq.gz" "$p.fastp.json" |cmp - "$p.sha256"
 check_ids "$p" "$2" ""
}
if [[ ${1:-} == --verify-pair ]];then
 check_receipt "$2" "$3"
 exit
fi
: "${B:?}" "${W:?}"
sp=${1:?species ID}
export PATH="$HOME/micromamba/envs/tg_rna/bin:$HOME/micromamba/envs/tg_archive/bin:$PATH"
test -s "$W/manifest/rna_roles.tsv"
cd "$B/rna"
echo "939b9f3d2541ff82e3d17de653272fb62953ef305cf9382fe76b758e9dbe14e0  $W/manifest/rna_roles.tsv"|sha256sum -c -
case "$sp" in Vpi|Pse|Zjp|Cro);; *) exit 2;; esac
dir="$B/prepped/$sp/short"
mkdir -p "$dir"
verified=0
rows=$(plant_library_rows "$sp")
while read -r run amount r1 r2 barcode spots; do
 for acc in "$r1" ${r2:+"$r2"};do
   f="$sp/short_input/$acc/$acc.sra"
   test -s "$f.sha256" || { echo "WAITING_FOR_ARCHIVE $acc";exit 42; }
   sha256sum --quiet -c "$f.sha256"
 done
 prefix=$dir/$run
 if test -s "$prefix.sha256"; then
    check_receipt "$prefix" "$amount"
    verified=$((verified+amount))
    continue
 fi
 temp=$(mktemp -d "$W/temp/rna.${run}.XXXXXXXX")
 echo "BEGIN $run $amount $temp $(date -Is)"
 if [ "$sp" = Zjp ];then
   plant_split_library "$temp" "$run" "$r1" "$r2" "$barcode" "$spots" > "$prefix.fasterq.log" 2>&1
   tail -n1 "$prefix.fasterq.log"
 else
   fasterq-dump -e 3 --split-files --skip-technical -t "$temp" -O "$temp" "$f" > "$prefix.fasterq.log" 2>&1 || { tail -12 "$prefix.fasterq.log";exit 5; }
 fi
 fastp -w 2 -l 35 -q 20 -u 40 -n 5 --detect_adapter_for_pe --dont_eval_duplication \
     -i "$temp/${run}_1.fastq" -I "$temp/${run}_2.fastq" -o "$temp/clean1.fq" -O "$temp/clean2.fq" \
     -j "$prefix.fastp.json" -h "$prefix.fastp.html" 2>"$prefix.fastp.log" || { tail -13 "$prefix.fastp.log";exit 6; }
 for m in 1 2;do
   seqtk sample -s20261216 -2 "$temp/clean$m.fq" "$amount" | pigz -n -p 2 -c > "$prefix.$m.fq.gz.part"
 done
 check_ids "$prefix" "$amount" ".part"
 for m in 1 2;do
   test ! -f "$prefix.$m.fq.gz" || cmp "$prefix.$m.fq.gz.part" "$prefix.$m.fq.gz"
   mv "$prefix.$m.fq.gz.part" "$prefix.$m.fq.gz"
 done
 sha256sum "$prefix.1.fq.gz" "$prefix.2.fq.gz" "$prefix.fastp.json" >"$prefix.sha256.part"
 mv "$prefix.sha256.part" "$prefix.sha256"
 if [[ "$temp" == "$W/temp/rna.${run}."* ]];then
   rm -- "$temp"/${run}_{1,2}.fastq "$temp"/clean{1,2}.fq
   rmdir "$temp"
 fi
 verified=$((verified+amount))
 echo "PAIRS_MATCH $run $amount $(date -Is)"
done <<< "$rows"
test "$verified" -eq 20000000
echo "PREPARED $sp 20000000"
