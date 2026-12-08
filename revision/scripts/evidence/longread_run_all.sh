#!/usr/bin/env bash
set -Eeuo pipefail
# Run after EST lanes finish. Sequential to spare bandwidth. FASTA only on disk.
# Roles (protocol v1.5): test-species sets = validation only (any PacBio generation);
# A. thaliana FLIC and Zhong 2025 = VALIDATION-ONLY (never training); Cui 2020 = training-eligible.
cd "${LONGREAD_ROOT:-/data/gpfs/assoc/pgl/data/Transgenic/evidence}"
S=./longread_fetch.sh
$S ont    Zmays_roottip_PRJNA822071      PRJNA822071  'SRR185719(05|06|07|11|14|15)'   # B73 only, validation
SUBMITTED_RE='maize' $S pacbio Zmays_wang2018_PRJEB22122      PRJEB22122                              # HQ isoforms, validation (RS II/Sequel allowed for test species)
PLATFORM_RE='OXFORD_NANOPORE' $S ont    Athaliana_FLIC_PRJNA1087576    PRJNA1087576                  # VALIDATION-ONLY
PLATFORM_RE='OXFORD_NANOPORE' $S ont    Athaliana_cui2020_PRJNA594286  PRJNA594286                   # training-eligible
$S ont    Slycopersicum_heinz_PRJEB37834 PRJEB37834   'ERR4039883'                      # validation (conditional tomato)
$S pacbio Zmays_B73_ccs_PRJNA1470126   PRJNA1470126 'SRR388187(69|70|71)'             # B73 Sequel II CCS (validation)
$S pacbio Athaliana_zhang2023_PRJNA911826 PRJNA911826 'SRR227190(02|03|04|05|06|07)'   # Col-0 WT CCS-level, VALIDATION-ONLY
# maize Revio Kinnex FLNC (B73 x Mo17 hybrid; pooled-genotype stratum) -- not on ENA: SRA toolkit, FASTA only
SCRIPT=$(readlink -f "${BASH_SOURCE[0]}")
SCRIPT_DIR=$(dirname "$SCRIPT")
SCRIPT_SHA256=$(sha256sum "$SCRIPT" | cut -d' ' -f1)
ROLES_MANIFEST=${LONGREAD_ROLES_MANIFEST:-$SCRIPT_DIR/../../../data/manifests/DATASET_ROLES.longread_v1.tsv}
if [[ -f "$ROLES_MANIFEST" ]]; then
  MANIFEST_SHA256=$(sha256sum "$ROLES_MANIFEST" | cut -d' ' -f1)
else
  MANIFEST_SHA256="unavailable"
fi
ROOT=$(pwd)
PYTHON_BIN=${PYTHON_BIN:-$(command -v python3 || command -v python || true)}
[[ -n "$PYTHON_BIN" && -x "$PYTHON_BIN" ]] || { echo "longread_run_all: python3/python not found" >&2; exit 5; }

SEQKIT=${SEQKIT:-}
if [[ -z "$SEQKIT" ]]; then
  for tool in /data/gpfs/assoc/pgl/bin/conda/conda_envs/*/bin/seqkit; do
    if [[ -x "$tool" ]]; then SEQKIT=$tool; break; fi
  done
fi
if [[ -z "$SEQKIT" ]]; then
  SEQKIT=$(command -v seqkit || true)
fi

SRA_BIN=${SRA_BIN:-/data/gpfs/assoc/pgl/bin/conda/conda_envs/sra/bin}
if [[ -x "$SRA_BIN/prefetch" && -x "$SRA_BIN/fasterq-dump" ]]; then
  PREFETCH=${PREFETCH:-$SRA_BIN/prefetch}
  FASTERQ_DUMP=${FASTERQ_DUMP:-$SRA_BIN/fasterq-dump}
  VDB_VALIDATE=${VDB_VALIDATE:-$([[ -x "$SRA_BIN/vdb-validate" ]] && echo "$SRA_BIN/vdb-validate" || command -v vdb-validate || true)}
else
  PREFETCH=${PREFETCH:-$(command -v prefetch || true)}
  FASTERQ_DUMP=${FASTERQ_DUMP:-$(command -v fasterq-dump || true)}
  VDB_VALIDATE=${VDB_VALIDATE:-$(command -v vdb-validate || true)}
fi

SRA_DIR="$ROOT/pacbio/Zmays_kinnex_hybrid_PRJNA1290227"
mkdir -p "$SRA_DIR"
cd "$SRA_DIR"
for r in SRR34503567 SRR34503568 SRR34503569 SRR34503570; do
  [[ -f "$r.DONE" ]] && continue
  [[ -n "$PREFETCH" && -x "$PREFETCH" && -n "$FASTERQ_DUMP" && -x "$FASTERQ_DUMP" ]] || {
    printf 'SRA tools (prefetch/fasterq-dump) not found\n' > "$r.FAILED"
    exit 5
  }
  sra_ok=0
  for try in 1 2 3; do
    tmp_fqd=$(mktemp -d ".${r}.fqd.XXXXXX")
    rm -f "$r.fa.gz.part" "$r.md5.part" "$r.DONE.part"
    if "$PREFETCH" --max-size 80G -O . "$r" >> log 2>&1 \
       && { [[ -z "$VDB_VALIDATE" || ! -x "$VDB_VALIDATE" ]] || "$VDB_VALIDATE" "$r" >> log 2>&1; } \
       && "$FASTERQ_DUMP" --fasta --skip-technical -e 8 -O "$tmp_fqd" "$r" >> log 2>&1 \
       && [[ -s "$tmp_fqd/$r.fasta" ]]; then
      n=$(grep -c '^>' "$tmp_fqd/$r.fasta" || true)
      if (( n > 0 )) && gzip -1c "$tmp_fqd/$r.fasta" > "$r.fa.gz.part" && gzip -t "$r.fa.gz.part" 2>/dev/null; then
        n_gz=$(gzip -cd "$r.fa.gz.part" | grep -c '^>' || true)
        if [[ "$n_gz" == "$n" ]]; then
          fa_md5=$(md5sum "$r.fa.gz.part" | cut -d' ' -f1)
          fa_sha256=$(sha256sum "$r.fa.gz.part" | cut -d' ' -f1)
          fa_size=$(wc -c < "$r.fa.gz.part" | tr -d '[:space:]')
          printf '%s  %s\n' "$fa_md5" "$r.fa.gz" > "$r.md5.part"
          printf 'version=2\nsource=SRA\nrun=%s\nscript_sha256=%s\nmanifest_sha256=%s\nreads=%s\nsize=%s\nmd5=%s\nsha256=%s\n' \
            "$r" "$SCRIPT_SHA256" "$MANIFEST_SHA256" "$n" "$fa_size" "$fa_md5" "$fa_sha256" > "$r.DONE.part"
          mv -f "$r.fa.gz.part" "$r.fa.gz"
          mv -f "$r.md5.part" "$r.md5"
          mv -f "$r.DONE.part" "$r.DONE"
          rm -rf "$r" "$tmp_fqd" "$r.FAILED"
          sra_ok=1
          break
        fi
      fi
    fi
    rm -rf "$tmp_fqd" "$r.fa.gz.part" "$r.md5.part" "$r.DONE.part"
    [[ $try == 3 ]] || sleep "${LONGREAD_RETRY_DELAY:-15}"
  done
  if (( ! sra_ok )); then
    printf 'SRA fetch/validation failed for %s\n' "$r" > "$r.FAILED"
    exit 5
  fi
done
cd "$ROOT"

# maize Wang 2020 FLNC (Zenodo) -> validation (Sequel; allowed for test species)
ZENODO_DIR="$ROOT/pacbio/Zmays_wang2020_zenodo2611319"
mkdir -p "$ZENODO_DIR"
cd "$ZENODO_DIR"

zenodo_expected() {
  local meta_json=$1
  local key=$2
  "$PYTHON_BIN" - "$meta_json" "$key" << 'PYEOF'
import json, sys
meta_path, target_key = sys.argv[1], sys.argv[2]
data = json.load(open(meta_path))
for entry in data.get("files", []):
    if entry.get("key") == target_key:
        size = int(entry.get("size", 0))
        checksum = str(entry.get("checksum", "")).strip()
        sha256 = str(entry.get("sha256", "")).strip().lower()
        alg, digest = "", ""
        if ":" in checksum:
            alg, digest = checksum.split(":", 1)
            alg = alg.strip().lower()
            digest = digest.strip().lower()
        if alg == "sha256" and not sha256:
            sha256 = digest
        if size <= 0 or (not digest and not sha256):
            sys.exit(2)
        print(f"{size}\t{alg}\t{digest}\t{sha256}")
        sys.exit(0)
sys.exit(3)
PYEOF
}

verify_file_against_expected() {
  local path=$1 exp_size=$2 exp_alg=$3 exp_digest=$4 exp_sha256=$5
  [[ -f "$path" ]] || return 1
  local got_size
  got_size=$(wc -c < "$path" | tr -d '[:space:]')
  [[ "$got_size" == "$exp_size" ]] || return 1
  if [[ -n "$exp_alg" && -n "$exp_digest" ]]; then
    local got_digest
    case "$exp_alg" in
      md5) got_digest=$(md5sum "$path" | cut -d' ' -f1) ;;
      sha256) got_digest=$(sha256sum "$path" | cut -d' ' -f1) ;;
      *) return 1 ;;
    esac
    [[ "$got_digest" == "$exp_digest" ]] || return 1
  fi
  if [[ -n "$exp_sha256" ]]; then
    local got_sha256
    got_sha256=$(sha256sum "$path" | cut -d' ' -f1)
    [[ "$got_sha256" == "$exp_sha256" ]] || return 1
  fi
  return 0
}

zenodo_fetch_and_verify() {
  local key=$1 dest=$2 meta_json=$3
  local exp_line exp_size exp_alg exp_digest exp_sha256
  exp_line=$(zenodo_expected "$meta_json" "$key") || return 1
  IFS=$'\t' read -r exp_size exp_alg exp_digest exp_sha256 <<< "$exp_line"
  if verify_file_against_expected "$dest" "$exp_size" "$exp_alg" "$exp_digest" "$exp_sha256"; then
    return 0
  fi
  local base_url=${ZENODO_FILES_BASE_URL:-https://zenodo.org/api/records/2611319/files}
  local url="${base_url}/${key}/content"
  local part="${dest}.part"
  local try
  for try in 1 2 3; do
    curl --fail -sSL -C - --retry 5 --retry-all-errors --retry-delay "${LONGREAD_RETRY_DELAY:-5}" "$url" -o "$part" 2>> log || true
    if verify_file_against_expected "$part" "$exp_size" "$exp_alg" "$exp_digest" "$exp_sha256"; then
      mv -f "$part" "$dest"
      return 0
    fi
    if [[ -f "$part" ]]; then
      local got_size
      got_size=$(wc -c < "$part" | tr -d '[:space:]')
      if (( got_size >= exp_size )); then
        mv -f "$part" "${dest}.bad.$(date +%s%N)"
      elif [[ $try == 3 ]]; then
        mv -f "$part" "${dest}.incomplete.$(date +%s%N)"
      fi
    fi
    [[ $try == 3 ]] || sleep "${LONGREAD_RETRY_DELAY:-5}"
  done
  return 1
}

if [[ ! -f flnc.DONE || ! -f gff.DONE ]]; then
  meta_json=".zenodo_2611319.json"
  rm -f "${meta_json}.part"
  if [[ -n "${ZENODO_RECORD_JSON:-}" ]]; then
    cp "$ZENODO_RECORD_JSON" "${meta_json}.part"
  else
    record_url=${ZENODO_RECORD_URL:-https://zenodo.org/api/records/2611319}
    if ! curl --fail -sSL --retry 5 --retry-all-errors --retry-delay "${LONGREAD_RETRY_DELAY:-5}" "$record_url" -o "${meta_json}.part" 2>> log; then
      rm -f "${meta_json}.part"
      [[ -f flnc.DONE ]] || printf 'Zenodo record metadata download failed\n' > flnc.FAILED
      [[ -f gff.DONE ]] || printf 'Zenodo record metadata download failed\n' > gff.FAILED
      exit 5
    fi
  fi
  if ! "$PYTHON_BIN" -c 'import json,sys; d=json.load(open(sys.argv[1])); assert isinstance(d.get("files"), list) and len(d["files"]) > 0' "${meta_json}.part" 2>/dev/null; then
    rm -f "${meta_json}.part"
    [[ -f flnc.DONE ]] || printf 'Zenodo record metadata invalid JSON\n' > flnc.FAILED
    [[ -f gff.DONE ]] || printf 'Zenodo record metadata invalid JSON\n' > gff.FAILED
    exit 5
  fi
  mv -f "${meta_json}.part" "$meta_json"
  ZENODO_META_SHA256=$(sha256sum "$meta_json" | cut -d' ' -f1)

  if [[ ! -f flnc.DONE ]]; then
    if [[ -z "$SEQKIT" || ! -x "$SEQKIT" ]]; then
      printf 'seqkit not found\n' > flnc.FAILED
      exit 5
    fi
    raw_fq="F1maize.INTERMEDIATE.flnc.fastq.gz"
    if ! zenodo_fetch_and_verify "$raw_fq" "$raw_fq" "$meta_json"; then
      printf 'Zenodo download/verification failed for %s\n' "$raw_fq" > flnc.FAILED
      exit 5
    fi
    if ! gzip -t "$raw_fq" 2>/dev/null; then
      mv -f "$raw_fq" "${raw_fq}.bad.$(date +%s%N)"
      printf 'Corrupt gzip in %s\n' "$raw_fq" > flnc.FAILED
      exit 5
    fi
    fq_reads=$("$PYTHON_BIN" - "$raw_fq" << 'PYEOF'
import gzip, sys
n = 0
with gzip.open(sys.argv[1], "rt") as fh:
    while True:
        h = fh.readline()
        if not h:
            break
        s = fh.readline()
        p = fh.readline()
        q = fh.readline()
        if not s or not p or not q or not h.startswith("@") or not p.startswith("+"):
            sys.exit(2)
        n += 1
print(n)
PYEOF
    ) || {
      printf 'FASTQ validation failed for %s\n' "$raw_fq" > flnc.FAILED
      exit 5
    }
    rm -f F1maize.flnc.fa.gz.part F1maize.flnc.md5.part flnc.DONE.part
    if ! { gzip -cd "$raw_fq" | "$SEQKIT" fq2fa | gzip -1 > F1maize.flnc.fa.gz.part; } \
       || ! gzip -t F1maize.flnc.fa.gz.part 2>/dev/null; then
      rm -f F1maize.flnc.fa.gz.part F1maize.flnc.md5.part flnc.DONE.part
      printf 'FLNC FASTQ->FASTA conversion failed\n' > flnc.FAILED
      exit 5
    fi
    fa_reads=$(gzip -cd F1maize.flnc.fa.gz.part | grep -c '^>' || true)
    if (( fa_reads <= 0 )) || [[ "$fa_reads" != "$fq_reads" ]]; then
      rm -f F1maize.flnc.fa.gz.part F1maize.flnc.md5.part flnc.DONE.part
      printf 'FLNC read count mismatch: fasta=%s fastq=%s\n' "$fa_reads" "$fq_reads" > flnc.FAILED
      exit 5
    fi
    src_size=$(wc -c < "$raw_fq" | tr -d '[:space:]')
    src_md5=$(md5sum "$raw_fq" | cut -d' ' -f1)
    src_sha256=$(sha256sum "$raw_fq" | cut -d' ' -f1)
    out_size=$(wc -c < F1maize.flnc.fa.gz.part | tr -d '[:space:]')
    out_md5=$(md5sum F1maize.flnc.fa.gz.part | cut -d' ' -f1)
    out_sha256=$(sha256sum F1maize.flnc.fa.gz.part | cut -d' ' -f1)
    printf '%s  %s\n' "$out_md5" "F1maize.flnc.fa.gz" > F1maize.flnc.md5.part
    printf 'version=2\nsource=Zenodo\nrecord_id=2611319\nscript_sha256=%s\nmanifest_sha256=%s\nmetadata_sha256=%s\nsource_file=%s\nsource_size=%s\nsource_md5=%s\nsource_sha256=%s\noutput_file=F1maize.flnc.fa.gz\noutput_size=%s\noutput_md5=%s\noutput_sha256=%s\nreads=%s\n' \
      "$SCRIPT_SHA256" "$MANIFEST_SHA256" "$ZENODO_META_SHA256" \
      "$raw_fq" "$src_size" "$src_md5" "$src_sha256" \
      "$out_size" "$out_md5" "$out_sha256" "$fa_reads" > flnc.DONE.part
    mv -f F1maize.flnc.fa.gz.part F1maize.flnc.fa.gz
    mv -f F1maize.flnc.md5.part F1maize.flnc.md5
    mv -f flnc.DONE.part flnc.DONE
    rm -f "$raw_fq" flnc.FAILED
  fi

  if [[ ! -f gff.DONE ]]; then
    rm -f F1maize.FINAL.gff.staged F1maize.FINAL.gff.staged.part \
          F1maize.demux_FL_count.txt.staged F1maize.demux_FL_count.txt.staged.part \
          gff.DONE.part
    if ! zenodo_fetch_and_verify "F1maize.FINAL.gff" "F1maize.FINAL.gff.staged" "$meta_json"; then
      rm -f F1maize.FINAL.gff.staged F1maize.FINAL.gff.staged.part
      printf 'Zenodo download/verification failed for F1maize.FINAL.gff\n' > gff.FAILED
      exit 5
    fi
    if ! zenodo_fetch_and_verify "F1maize.FINAL.demux_FL_count.txt" "F1maize.demux_FL_count.txt.staged" "$meta_json"; then
      rm -f F1maize.FINAL.gff.staged F1maize.demux_FL_count.txt.staged F1maize.demux_FL_count.txt.staged.part
      printf 'Zenodo download/verification failed for F1maize.FINAL.demux_FL_count.txt\n' > gff.FAILED
      exit 5
    fi
    if [[ ! -s F1maize.FINAL.gff.staged || ! -s F1maize.demux_FL_count.txt.staged ]]; then
      rm -f F1maize.FINAL.gff.staged F1maize.demux_FL_count.txt.staged
      printf 'Empty GFF or demux file after download\n' > gff.FAILED
      exit 5
    fi
    gff_size=$(wc -c < F1maize.FINAL.gff.staged | tr -d '[:space:]')
    gff_md5=$(md5sum F1maize.FINAL.gff.staged | cut -d' ' -f1)
    gff_sha256=$(sha256sum F1maize.FINAL.gff.staged | cut -d' ' -f1)
    demux_size=$(wc -c < F1maize.demux_FL_count.txt.staged | tr -d '[:space:]')
    demux_md5=$(md5sum F1maize.demux_FL_count.txt.staged | cut -d' ' -f1)
    demux_sha256=$(sha256sum F1maize.demux_FL_count.txt.staged | cut -d' ' -f1)
    printf 'version=2\nsource=Zenodo\nrecord_id=2611319\nscript_sha256=%s\nmanifest_sha256=%s\nmetadata_sha256=%s\ngff_size=%s\ngff_md5=%s\ngff_sha256=%s\ndemux_size=%s\ndemux_md5=%s\ndemux_sha256=%s\n' \
      "$SCRIPT_SHA256" "$MANIFEST_SHA256" "$ZENODO_META_SHA256" \
      "$gff_size" "$gff_md5" "$gff_sha256" \
      "$demux_size" "$demux_md5" "$demux_sha256" > gff.DONE.part
    mv -f F1maize.FINAL.gff.staged F1maize.FINAL.gff
    mv -f F1maize.demux_FL_count.txt.staged F1maize.demux_FL_count.txt
    mv -f gff.DONE.part gff.DONE
    rm -f gff.FAILED
  fi
  rm -f "$meta_json"
fi
cd "$ROOT"
echo "$(date -Is) LONGREAD ALL FINISHED" >> "$ROOT/longread.log"
