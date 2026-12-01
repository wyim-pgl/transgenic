#!/bin/bash
#SBATCH -J ev_inv_b6prep
#SBATCH -p cpu-s1-pgl-0
#SBATCH -A cpu-s1-pgl-0
#SBATCH -c 16
#SBATCH --mem=16G
#SBATCH -o /data/gpfs/home/wyim/scratch/evidence_inventory_20261118/inv_b6prep.%j.out
# READ-ONLY inventory of b6_prepare_20260925 (2026-11-18). Writes only into $O (home scratch).
set -uo pipefail
O=/data/gpfs/home/wyim/scratch/evidence_inventory_20261118
P=/data/gpfs/assoc/pgl/data/Transgenic/evidence/b6_prepare_20260925
E=/data/gpfs/assoc/pgl/data/Transgenic/evidence
cd "$O" || exit 1

# 1. size (MB, du -sx), file count, newest mtime per sub-item
item() { s=$(du -sx --block-size=1M "$1" 2>/dev/null | cut -f1); n=$(find "$1" -type f 2>/dev/null | wc -l)
         m=$(find "$1" -printf '%TY-%Tm-%Td\n' 2>/dev/null | sort | tail -1); printf '%s\t%s\t%s\t%s\n' "$s" "$n" "$m" "$1"; }
export -f item
{ find $P -mindepth 1 -maxdepth 1 -type d
  find $P/c0 $P/merged/b6_v1 $P/hsp_v3 $P/dryrun_20260929 $P/obs_cache $P/metadata $P/wp2c_b6_v1 $P/logs -mindepth 1 -maxdepth 1 -type d; } |
  xargs -d '\n' -P 16 -I{} bash -c 'item "$@"' _ {} | sort -k4 > b6prep_items_MB.tsv
find $P -maxdepth 1 -type f -printf '%s\t%p\n' > b6prep_toplevel_files.tsv

# 2. symlinks anywhere under b6_prepare: resolved target, grouped by evidence top folder
find $P -type l -printf '%p\n' 2>/dev/null | while read -r l; do printf '%s\t%s\n' "$l" "$(readlink -m "$l")"; done > b6prep_symlinks.tsv
awk -F'\t' -v E="$E/" '{t=$2; if (index(t,E)==1){r=substr(t,length(E)+1); split(r,a,"/"); f=a[1]} else f="OUTSIDE_EVIDENCE:" t; c[f]++} END{for(k in c) print c[k]"\t"k}' b6prep_symlinks.tsv | sort -k2 > b6prep_symlink_targets_by_folder.tsv

# 3. text references to evidence/<folder>/ in small text files (all depths, excluding source*/ code snapshots and duckdb_runtime)
find $P \( -path "$P/source*" -o -path "$P/duckdb_runtime" \) -prune -o -type f -size -20M \
  \( -name '*.json' -o -name '*.tsv' -o -name '*.md' -o -name '*.txt' -o -name '*.sha256' -o -name '*.sh' -o -name '*.sbatch' -o -name '*.py' -o -name '*.out' -o -name '*.err' -o -name '*.log' -o -name '*.csv' -o -name '*.yaml' \) -print0 2>/dev/null |
  xargs -0 -P 16 -n 200 grep -oHE 'Transgenic/evidence/[A-Za-z0-9_.+-]+' 2>/dev/null |
  awk -F: '{split($2,a,"/"); f=a[3]; if (f!="b6_prepare_20260925") c[$1"\t"f]++} END{for(k in c) print k"\t"c[k]}' | sort > b6prep_textrefs_file_folder.tsv
cut -f2 b6prep_textrefs_file_folder.tsv | sort | uniq -c | sort -nr > b6prep_textrefs_by_folder.txt

# 4. references inside the hash-bound control files (freeze, bindings, verify record, C0 PROVENANCE sidecars)
for f in $P/corpus/freeze.json $P/bindings/*.json $P/c0/*/*.PROVENANCE.txt $P/c0/*/*/*.PROVENANCE.txt; do
  [ -f "$f" ] || continue
  grep -oE '(/data/gpfs/assoc/pgl/data/Transgenic/evidence/[A-Za-z0-9_.+-]+/[^" ,]*|\.\./[A-Za-z0-9_.+-]+/[^" ,]*)' "$f" 2>/dev/null | sed "s#^#$f\t#"
done | awk -F'\t' '{split($2,a,"/"); print $1"\t"$2}' | sort -u > b6prep_bound_refs.tsv
awk -F'\t' '{p=$2; sub("/data/gpfs/assoc/pgl/data/Transgenic/evidence/","",p); split(p,a,"/"); print a[1]}' b6prep_bound_refs.tsv | sort | uniq -c | sort -nr > b6prep_bound_refs_by_folder.txt
# do referenced external paths still exist right now?
awk -F'\t' '{print $2}' b6prep_bound_refs.tsv | grep '^/data' | sort -u | while read -r p; do [ -e "$p" ] && echo "EXISTS	$p" || echo "MISSING	$p"; done > b6prep_bound_refs_exist.tsv

date -Is > DONE_INV
