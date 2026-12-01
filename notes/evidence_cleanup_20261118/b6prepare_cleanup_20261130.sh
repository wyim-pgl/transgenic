#!/bin/bash
#SBATCH --job-name=b6prep_cleanup
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
# Author-approved 2026-11-30 ("진행해", after B6 training ended with TRAINING_DONE): b6_prepare_20260925 cleanup per
# notes/evidence_cleanup_20261118/INVENTORY.md sections 0 and 1.
#   DELETE: 15 C0 dirs not in merge_prod.sbatch INPUTS, failed/superseded hsp_v3 dirs, dryrun_20260929, obs_cache oom dirs.
#   MOVE:   28 production C0 database bodies (single file each) and the large files of 9 production hsp_v3 dirs, as tar
#           files on pgl-gpu /data/sda1 (tar stream sha256 == stored file sha256, then tar -d against the source; only
#           then the large source files are removed). Sidecars, links and small files stay in place.
#   NOT touched: merged/b6_v1 (undecided), corpus, obs_cache/train_v1*, wp2c_b6_v1, metadata, source*, everything else.
# DRY=1: check every path and print the plan; change nothing.
set -uo pipefail
P=${P:-/data/gpfs/assoc/pgl/data/Transgenic/evidence/b6_prepare_20260925}
DST=${DST:-/data/sda1/wyim/archive/transgenic_b6prepare_20261130}
L=${L:-/data/gpfs/assoc/pgl/data/disk_survey_20261118/b6prepare_to_gpu_20261130}
DRY=${DRY:-0}; BIG=${BIG:-+100M}
mkdir -p $L
log() { echo "$(date -Is) $*" | tee -a $L/move.log; }
DEL=(c0/Athaliana_ont_v1 c0/Athaliana_ont_v2.oom_6172713 c0/Bdistachyon_est_v1 c0/Gmax_est_v1 c0/Gmax_ont_v1 c0/Gmax_ont_v2
     c0/Osativa_ont_v1 c0/Sitalica_ont_v1 c0/Vvinifera_est_n100 c0/Vvinifera_est_v1 c0/Vvinifera_ont_n100 c0/Vvinifera_ont_v1
     c0/Vvinifera_ont_v2 c0/Vvinifera_pacbio_n100 c0/Vvinifera_pacbio_v1
     hsp_v3/Bdistachyon.cancelled_n50 hsp_v3/Gmax.cancelled_n50 hsp_v3/Gmax.oom_6173591 hsp_v3/Gmax.timeout_6172729
     hsp_v3/Osativa.timeout_6172700 hsp_v3/Vvinifera.cancelled_n50 hsp_v3/Vvinifera.superseded_n100
     dryrun_20260929
     obs_cache/b6_build_obs_cache.spill-w66q0qcy.oom_6186344 obs_cache/train_v1.oom_6185476 obs_cache/train_v1.oom_6186344)
C0=(Athaliana_est_v1/out/Athaliana.est.c0.db Athaliana_ont_v2/out/Athaliana.ont.c0.db Athaliana_protein_v1/out/Athaliana.protein.c0.db
    Bdistachyon_est_n100/out/Bdistachyon.est.c0.db Bdistachyon_protein_v1/out/Bdistachyon.protein.c0.db
    Gmax_est_n100/out/Gmax.est.c0.db Gmax_ont_n100/out/Gmax.ont.c0.db Gmax_protein_v1/out/Gmax.protein.c0.db
    Osativa_est_v1/out/Osativa.est.c0.db Osativa_ont_v2/out/Osativa.ont.c0.db Osativa_protein_v1/out/Osativa.protein.c0.db
    Ppatens_est_v1/out/Ppatens.est.c0.db Ppatens_ont_v1/out/Ppatens.ont.c0.db Ppatens_protein_v1/out/Ppatens.protein.c0.db
    Ptrichocarpa_est_v1/out/Ptrichocarpa.est.c0.db Ptrichocarpa_pacbio_v1/out/Ptrichocarpa.pacbio.c0.db Ptrichocarpa_ont_v1/out/Ptrichocarpa.ont.c0.db Ptrichocarpa_protein_v1/out/Ptrichocarpa.protein.c0.db
    Sbicolor_est_v1/out/Sbicolor.est.c0.db Sbicolor_pacbio_v1/out/Sbicolor.pacbio.c0.db Sbicolor_protein_v1/out/Sbicolor.protein.c0.db
    Sitalica_est_v1/out_arrow_retry/Sitalica.est.c0.db Sitalica_ont_v2/out/Sitalica.ont.c0.db Sitalica_protein_v1/out/Sitalica.protein.c0.db
    Vvinifera_est_n500/out/Vvinifera.est.c0.db Vvinifera_pacbio_n500/out/Vvinifera.pacbio.c0.db Vvinifera_ont_n500/out/Vvinifera.ont.c0.db Vvinifera_protein_v1/out/Vvinifera.protein.c0.db)
HSP=(Athaliana Bdistachyon Gmax Osativa Ppatens Ptrichocarpa Sbicolor Sitalica Vvinifera)
[ ${#DEL[@]} = 26 ] && [ ${#C0[@]} = 28 ] && [ ${#HSP[@]} = 9 ] || { log "FAIL list sizes"; exit 2; }
# the 28 must be exactly the merge inputs
for f in "${C0[@]}"; do grep -qF "\$C/$f\"" $P/merge_prod.sbatch || { log "FAIL $f not a merge_prod input"; exit 2; }; done
# no delete target may contain or be a production input or a kept item
for d in "${DEL[@]}"; do
  [ ! -L "$P/$d" ] || { log "FAIL delete target is a link: $d"; exit 2; }
  [ -d "$P/$d" ] || { log "NOTE delete target already absent: $d"; continue; }
  for f in "${C0[@]}"; do case "c0/$f" in "$d"/*) log "FAIL $d holds production input $f"; exit 2;; esac; done
done
for f in "${C0[@]}"; do [ -s "$P/c0/$f.PROVENANCE.txt" ] || { log "FAIL production C0 sidecar missing: $f"; exit 2; }
  [ -f "$P/c0/$f" ] || ssh gpu "[ -s '$DST/c0__${f%%/*}.tar' ]" || { log "FAIL production C0 body neither present nor archived: $f"; exit 2; }; done
for h in "${HSP[@]}"; do [ -d "$P/hsp_v3/$h" ] || { log "FAIL hsp_v3/$h absent"; exit 2; }; done
[ -f $P/corpus/freeze.json ] || { log "FAIL unexpected layout"; exit 2; }
ssh gpu "findmnt -n /data/sda1 | grep -q ntfs3 && mkdir -p $DST" || { log "FAIL gpu /data/sda1 not mounted"; exit 2; }
log "=== job ${SLURM_JOB_ID:-none} start DRY=$DRY checks ok: delete ${#DEL[@]}, move c0 ${#C0[@]}, hsp ${#HSP[@]}"
if [ "$DRY" = 1 ]; then printf 'DELETE %s\n' "${DEL[@]}"; printf 'MOVE c0/%s\n' "${C0[@]}"; printf 'MOVE(big files) hsp_v3/%s\n' "${HSP[@]}"; exit 0; fi

# ---- phase 1: delete candidates (manifest of what was there is kept) ----
for d in "${DEL[@]}"; do
  [ -d "$P/$d" ] || { log "SKIP delete $d absent"; continue; }
  k=${d//\//__}
  find "$P/$d" -printf '%s\t%y\t%p\n' > $L/deleted.$k.listing.tsv 2>$L/deleted.$k.err || { log "FAIL listing $d (kept)"; continue; }
  n=$(wc -l < $L/deleted.$k.listing.tsv); b=$(awk -F'\t' '$2=="f"{s+=$1} END{printf "%.0f", s}' $L/deleted.$k.listing.tsv)
  chmod -R u+w "$P/$d" 2>/dev/null; rm -rf "$P/$d" || { log "FAIL rm $d"; continue; }
  printf '%s\t%s\t%s\t-\tdeleted(author 2026-11-30; listing %s)\t%s\n' "$P/$d" "$n" "$b" "$L/deleted.$k.listing.tsv" "$(date -Is)" >> $L/RECEIPT.tsv
  log "DELETED $d entries=$n bytes=$b"
done

# ---- phase 2: move large files as tar; $1 = key, $2 = dir to tar from, rest = find expression selecting the files ----
move() {
  local k=$1 base=$2; shift 2; local t=$DST/$k.tar lst=$L/$k.files
  ssh gpu "[ ! -e '$t' ]" || { log "SKIP $k: $t already exists"; return; }
  (cd "$base" && find "$@" -type f -print0 | sort -z) > $lst.0 || { log "FAIL find $k"; return; }
  [ -s $lst.0 ] || { log "SKIP $k: no files selected"; return; }
  tr '\0' '\n' < $lst.0 > $lst
  log "TAR $k files=$(wc -l < $lst)"
  tar -C "$base" --null -T $lst.0 -cf - 2>$L/$k.tar.err | tee >(sha256sum | cut -c1-64 > $L/$k.stream.sha256) | ssh gpu "cat > '$t.partial'"
  local rc=("${PIPESTATUS[@]}"); sleep 2
  [ "${rc[0]}" = 0 ] && [ "${rc[2]}" = 0 ] || { log "FAIL tar/ssh rc=${rc[*]} $k (source kept)"; return; }
  local a b; a=$(cat $L/$k.stream.sha256); b=$(ssh gpu "sha256sum '$t.partial'" | cut -c1-64)
  [ -n "$a" ] && [ "$a" = "$b" ] || { log "FAIL sha256 stream=$a gpu=$b $k (source kept)"; return; }
  log "SHA256 $k $a"
  ssh gpu "cat '$t.partial'" | tar -C "$base" -df - > $L/$k.tar_d.txt 2>&1
  rc=("${PIPESTATUS[@]}")
  [ "${rc[0]}" = 0 ] && [ "${rc[1]}" = 0 ] && [ ! -s $L/$k.tar_d.txt ] || { log "FAIL tar -d rc=${rc[*]} $k (see $k.tar_d.txt; source kept)"; return; }
  ssh gpu "mv '$t.partial' '$t'" || { log "FAIL rename $t (source kept)"; return; }
  local entries bytes; entries=$(ssh gpu "tar -tf '$t' | wc -l"); bytes=$(ssh gpu "stat -c %s '$t'")
  [ "$entries" = "$(wc -l < $lst)" ] || { log "FAIL entries $entries != listed $(wc -l < $lst) $k (source kept)"; return; }
  (cd "$base" && xargs -0 rm -f --) < $lst.0 || { log "FAIL rm $k"; return; }
  printf '%s\t%s\t%s\t%s\tmoved_tar(files in %s; restore: ssh gpu cat %s | tar -C %s -xf -)\t%s\n' "$base [$k]" "$entries" "$bytes" "$a" "$lst" "$t" "$base" "$(date -Is)" >> $L/RECEIPT.tsv
  ssh gpu "cat >> $DST/RECEIPT.tsv" < <(tail -1 $L/RECEIPT.tsv)
  log "MOVED $k entries=$entries bytes=$bytes"
}
for f in "${C0[@]}"; do move "c0__${f%%/*}" "$P" "c0/$f"; done
for h in "${HSP[@]}"; do move "hsp_v3__$h" "$P" "hsp_v3/$h" -size $BIG; done
log "ALL_DONE"; ssh gpu "df -h /data/sda1 | tail -1" | tee -a $L/move.log; df -h /data/gpfs/assoc/pgl | tail -1 | tee -a $L/move.log
