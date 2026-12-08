#!/usr/bin/env bash
set -euo pipefail

A2=/home/pgl/scratch1/wyim/wp5_decode/a2
D="$A2/dev_rc_seggate_20261205"
OUT="$D/out/chr5_unseen_20261208"
PY=/home/wyim/micromamba/envs/transgenic_wp5/bin/python
FA=/home/pgl/scratch1/wyim/transgenic_data/genomes_src/genomes/Athaliana_167_TAIR10.fa
REF=/home/pgl/scratch1/wyim/transgenic_data/genomes_src/genomes/Athaliana_167_TAIR10.gene.clean.gff3
SIF=/tmp/builddir/Sylvan_20260930_helixer.sif
CHR5_TEST_BLOCKS="8257536:9289728,17547264:18579456,18579456:19611648,21676032:22708224"

export S4_DIR="$A2/step4_unified_20261202"
export V2S_DIR="$A2/boundary_refine_20261107/frozen_v2"
export TRANSGENIC_REPO_DIR="$A2/src_head"
export HF_HOME=/home/wyim/lsativa_rerun/HFmodels
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

mkdir -p "$OUT" "$D/out/diag_f336502"

echo "=== 1. Post-f336502 dev boundary table ==="
"$PY" "$D/diag_dev_boundaries_and_chr4_bridges.py" \
  --run-dev \
  --repo-dir "$A2/src_head" \
  --config "$A2/src_head/configs/b6_400m_win_v3.json" \
  --out-dir "$D/out/diag_f336502"

echo "=== 2. Extract Chr5 FASTA & run Helixer ==="
"$PY" - "$FA" "$OUT/Chr5.fa" "$OUT/helixer_chr5.gff3" "$SIF" "$S4_DIR" <<'PY2'
import sys
from pathlib import Path
fa, chr5_fa, hel_gff, sif, s4_dir = sys.argv[1:6]
sys.path.insert(0, s4_dir)
import step4_core as S4
import step4_pipeline as P4

seq = S4.read_fasta(Path(fa), chroms=["Chr5"])["Chr5"]
chr5_p = Path(chr5_fa)
with open(chr5_p, "w") as f:
    f.write(">Chr5\n")
    for i in range(0, len(seq), 80):
        f.write(seq[i:i+80] + "\n")
print("Wrote Chr5.fa len=", len(seq), flush=True)
hel_p = Path(hel_gff)
if not hel_p.is_file():
    P4.maybe_run_helixer_singularity(Path(sif), chr5_p, hel_p)
print("Helixer Chr5 ready:", hel_p, hel_p.stat().st_size, flush=True)
PY2

echo "=== 3. Step 2 DAG de_novo (FWD+RC, f336502) on Chr5 ==="
"$PY" "$D/eval_step2_dag_oof.py" \
  --run-chr4 \
  --chrom Chr5 \
  --chr4-modes de_novo \
  --use-rc-ensemble \
  --repo-dir "$A2/src_head" \
  --config "$A2/src_head/configs/b6_400m_win_v3.json" \
  --fasta "$FA" \
  --ref-gff3 "$REF" \
  --test-blocks "$CHR5_TEST_BLOCKS" \
  --helixer-chr4-gff3 "$OUT/helixer_chr5.gff3" \
  --out-dir "$OUT"

echo "=== 4. Interim 2-arm Chr5 comparison (dag_de_novo vs helixer) ==="
"$PY" "$D/compare_chrom_arms.py" \
  --chrom Chr5 \
  --fasta "$FA" \
  --ref-gff3 "$REF" \
  --test-blocks "$CHR5_TEST_BLOCKS" \
  --arm "dag_de_novo=$OUT/chr5_oof_rc/dag_de_novo/pred.cds_only.gff3" \
  --arm "helixer=$OUT/helixer_chr5.gff3" \
  --out-dir "$OUT/cmp_phase_a"

echo "PHASE_A_CHR5_DONE"
