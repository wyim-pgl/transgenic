#!/bin/bash
# ENA names IP1..IP12.R1/R2 identify the two separate runs of each Zoysia library.
plant_library_rows() {
 local file="$W/manifest/zjp_libraries.tsv"
 if [ "$1" = Zjp ];then
   echo "617d096e99717693db6e34b6b9920ce4c6f16fabe8138f5ee72fc6e4927555df  $file" |sha256sum --quiet -c - || return 1
   awk -F'\t' 'NR>1' "$file"
 else
   awk -F'\t' -v s="$1" '$1==s&&$2=="short_input"{print $5,$3,$5}' "$W/manifest/rna_roles.tsv"
 fi
}
# Index base calls can differ between spots. Their order must still match between mates.
plant_check_mate() (
 set -o pipefail
 LC_ALL=C awk -v id="$2" -v m="$3" -v group="$4" -v n="$5" '
 NR%4==1 {
   split($0,a,/[.\/]/)
   if($0!="@"id"."(++i)"."a[3]"/"m || length(a[3])!=length(group) || a[3]~/[^ACGTN]/)exit 4
   if(a[3]==group)matches++
   print a[3]
 }
 NR%4==2 {size=length($0); if(!size)exit 5}
 NR%4==3 {if($0!="+")exit 6}
 NR%4==0 {if(length($0)!=size)exit 7}
 END {if(NR!=4*n || !matches)exit 8}' "$1" |sha256sum
)
plant_split_library() {
 local work=$1 lib=$2 r1=$3 r2=$4 group=$5 n=$6 m acc f stream first
 for m in 1 2;do
   acc=$r1
   if [ "$m" = 2 ];then acc=$r2;fi
   f="Zjp/short_input/$acc/$acc.sra"
   fasterq-dump -e 3 --split-files --skip-technical -t "$work" -O "$work" \
     --seq-defline "@$lib."'$si.$sg/$ri' --qual-defline '+' "$f"
   test ! -e "$work/${acc}_$((3-m)).fastq"
   stream=$(plant_check_mate "$work/${acc}_$m.fastq" "$lib" "$m" "$group" "$n")
   if [ "$m" = 1 ];then first=$stream;else test "$first" = "$stream";fi
   mv "$work/${acc}_$m.fastq" "$work/${lib}_$m.fastq"
 done
 echo "SPLIT_OK $lib $r1 $r2 $group $n ${first%% *}"
}
