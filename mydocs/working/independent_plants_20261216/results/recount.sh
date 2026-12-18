#!/usr/bin/env bash
# Independent check for the four DNA tools, Hybrid_HEL and the direct evidence comparisons.
set -euo pipefail
export LC_ALL=C
umask 077
b=$1
inventory=$2
manifest=$3
panel=$4
audit=$5
echo "e7a8cd9a9c33738480d7067a1b2eacfd2ce71d1bf46d66483ca619dbdc928c03  $inventory" | sha256sum -c -
echo "4e3d0532f76277d0bebddd31feb79c98f96761ae88832df1ad90a2133cfef5cd  $manifest/assemblies.tsv" | sha256sum -c -
echo "fd78a19f73851afb22fb7ccf4468d72b91884013eff9ddbffa698f65b68fcc1c  $panel/structural.tsv" | sha256sum -c -
mkdir "$audit"

cds_by_parent() {
    # Keep 1-based closed intervals and compare the sorted full list on each strand.
    awk -F '\t' 'BEGIN {OFS=FS}
      $3=="CDS" {
          if (!match($9,/(^|;)Parent=[^;]+/)) exit 2
          parent=substr($9,RSTART,RLENGTH)
          sub(/^;?Parent=/,"",parent)
          n=split(parent,p,",")
          for(i=1;i<=n;i++) print $1,$7,p[i],$4,$5
      }' "$1" |
    sort -u -t $'\t' -k1,1 -k2,2 -k3,3 -k4,4n -k5,5n |
    awk -F '\t' '
      { id=$1 FS $2 FS $3
        if (id!=prev) {if(NR>1) print chain; chain=$1 FS $2; prev=id}
        chain=chain FS $4 "-" $5 }
      END{ if(NR) print chain; else exit 3 }' |
    sort -u
}

printf 'species\tarm\ttp\tpred\tref\n' > "$audit/recount.tsv"
for sp in Vpi Pse Zjp Cro; do
    gold="$b/ref/$sp.nuclear.gff3"
    ref=$(awk -F '\t' -v s="$sp" '$1==s{print $11}' "$manifest/assemblies.tsv")
    echo "$ref  $gold" | sha256sum -c -
    cds_by_parent "$gold" > "$audit/$sp.ref"
    nref=$(wc -l < "$audit/$sp.ref")
    while IFS=$'\t' read -r species arm path state sha count receipt; do
        [[ $species == "$sp" ]] || continue
        case "$arm" in TG_DN|HEL|ANN|TIB|Hybrid_HEL|TG_PROT|TG_EV|TG_LR|BR3) ;; *) continue ;; esac
        test "$state" = verified
        echo "$sha  $b/$path" | sha256sum -c -
        cds_by_parent "$b/$path" > "$audit/$sp.$arm"
        pred=$(wc -l < "$audit/$sp.$arm")
        hit=$(comm -12 "$audit/$sp.ref" "$audit/$sp.$arm" | wc -l)
        printf '%s\t%s\t%s\t%s\t%s\n' "$sp" "$arm" "$hit" "$pred" "$nref" >> "$audit/recount.tsv"
    done < "$inventory"
done
awk -F '\t' 'BEGIN{OFS=FS} $3=="tx" && $2~/^(TG_DN|HEL|ANN|TIB|Hybrid_HEL|TG_PROT|TG_EV|TG_LR|BR3)$/{print $1,$2,$4,$5,$6}' "$panel/structural.tsv" | sort > "$audit/expected"
tail -n+2 "$audit/recount.tsv" | sort > "$audit/observed"
test "$(wc -l < "$audit/observed")" = 33
diff -u "$audit/expected" "$audit/observed"
sha256sum "$audit/recount.tsv"
echo VERIFIED_BY_COMM_33
