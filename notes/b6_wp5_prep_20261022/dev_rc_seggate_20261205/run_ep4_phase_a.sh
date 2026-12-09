#!/usr/bin/env bash
set -euo pipefail

A2=/home/pgl/scratch1/wyim/wp5_decode/a2
D="$A2/dev_rc_seggate_20261205"
S4_DIR="$A2/step4_unified_20261202"
BUNDLES="$A2/step4_eval_bundles"
CLEAN="$BUNDLES/clean_eval_20261205"
S1="$A2/step1_bench_20261201"
FA=/home/pgl/scratch1/wyim/transgenic_data/genomes_src/genomes/Athaliana_167_TAIR10.fa
REF=/home/pgl/scratch1/wyim/transgenic_data/genomes_src/genomes/Athaliana_167_TAIR10.gene.clean.gff3
PY=/home/wyim/micromamba/envs/transgenic_wp5/bin/python

EP4_CKPT="$A2/step3_biptr_v2_ep34_20261204/best_valid.pt"
EP3_CKPT="$A2/step3_biptr_v2_ep34_20261204/epoch_03.pt"
OUT="$D/out/ep4_3727029_20261209"
EP3_OUT="$D/out/ep3_3727029_20261209"
CHR5_TEST_BLOCKS="8257536:9289728,17547264:18579456,18579456:19611648,21676032:22708224"

export S4_DIR
export V2S_DIR="$A2/boundary_refine_20261107/frozen_v2"
export TRANSGENIC_REPO_DIR="$A2/src_head"
export HF_HOME=/home/wyim/lsativa_rerun/HFmodels
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

mkdir -p "$OUT" "$EP3_OUT"

run_oof_bundle() {
  local ckpt="$1" out="$2" bname="$3" blabel="$4" jsonl="$5" evnpz="$6" helgff="$7"
  "$PY" "$D/eval_step2_dag_oof.py" \
    --ckpt "$ckpt" \
    --repo-dir "$A2/src_head" \
    --config "$A2/src_head/configs/b6_400m_win_v3.json" \
    --run-holdout \
    --use-rc-ensemble \
    --score-subgroups \
    --bench-name "$bname" \
    --bench-label "$blabel" \
    --holdout-jsonl "$jsonl" \
    --holdout-ev-npz "$evnpz" \
    --helixer-holdout-gff "$helgff" \
    --holdout-cache-dir "$out/${bname}_dense_cache" \
    --holdout-rc-cache-dir "$out/${bname}_rc_dense_cache" \
    --holdout-ens-cache-dir "$out/${bname}_ens_cache" \
    --out-dir "$out"
}

echo "=== [1/7] Epoch 4 dev (N=102) Step 2 DAG FWD+RC ==="
run_oof_bundle "$EP4_CKPT" "$OUT" dev "Clean Dev Ep4" \
  "$CLEAN/dev_multitier_t1clean_ev.jsonl" \
  "$CLEAN/dev_multitier_t1clean_ev.npz" \
  "$D/out/helixer_dev.gff3"

echo "=== [2/7] Epoch 4 holdout (N=102) Step 2 DAG FWD+RC ==="
run_oof_bundle "$EP4_CKPT" "$OUT" holdout "Unseen Holdout Ep4" \
  "$CLEAN/holdout_multitier_t1clean_fresh_ev.jsonl" \
  "$CLEAN/holdout_multitier_t1clean_fresh_ev.npz" \
  "$D/out/helixer_holdout.gff3"

echo "=== [3/7] Epoch 4 cohort180 (N=180) Step 2 DAG FWD+RC ==="
run_oof_bundle "$EP4_CKPT" "$OUT" cohort180 "Cohort180 Ep4" \
  "$S1/cohort180.jsonl" \
  "$S1/evidence180.npz" \
  "$S1/helixer_180.gff3"

echo "=== [4/7] Epoch 4 valid240 (N=240) Step 2 DAG FWD+RC ==="
run_oof_bundle "$EP4_CKPT" "$OUT" valid240 "ValidClean240 Ep4" \
  "$BUNDLES/valid_clean_240.jsonl" \
  "$BUNDLES/valid_clean_240_ev.npz" \
  "$BUNDLES/helixer_valid_clean_240.gff3"

echo "=== [5/7] Epoch 4 Chr5 (878 tiles, de_novo + unseen 4.13-Mb test + BUSCO/OMArk) ==="
"$PY" "$D/eval_step2_dag_oof.py" \
  --ckpt "$EP4_CKPT" \
  --repo-dir "$A2/src_head" \
  --config "$A2/src_head/configs/b6_400m_win_v3.json" \
  --run-chr4 \
  --chrom Chr5 \
  --chr4-modes de_novo \
  --use-rc-ensemble \
  --fasta "$FA" \
  --ref-gff3 "$REF" \
  --test-blocks "$CHR5_TEST_BLOCKS" \
  --helixer-chr4-gff3 "$D/out/chr5_unseen_20261208/helixer_chr5.gff3" \
  --out-dir "$OUT"

"$PY" "$S4_DIR/step4_proteome_eval.py" \
  --fasta "$FA" \
  --chroms Chr5 \
  --ref-gff3 "$REF" \
  --tg-gff3 "$OUT/chr5_oof_rc/dag_de_novo/pred.cds_only.gff3" \
  --helixer-gff3 "$D/out/chr5_unseen_20261208/helixer_chr5.gff3" \
  --omark-taxid 3702 \
  --out-dir "$OUT/chr5_oof_rc/proteome_dag_dn"

echo "=== [6/7] Epoch 4 Chr4 (604 tiles, DN+EV + unseen 1.03-Mb test + BUSCO/OMArk) ==="
"$PY" "$D/eval_step2_dag_oof.py" \
  --ckpt "$EP4_CKPT" \
  --repo-dir "$A2/src_head" \
  --config "$A2/src_head/configs/b6_400m_win_v3.json" \
  --run-chr4 \
  --chrom Chr4 \
  --chr4-modes de_novo,evidence_on \
  --use-rc-ensemble \
  --fasta "$FA" \
  --ref-gff3 "$REF" \
  --genome-ev "$BUNDLES/ath_chr4_ev.npz" \
  --helixer-chr4-gff3 "$A2/step4_step3_v2_20261204/whole_genome/helixer_subset.cds_only.gff3" \
  --out-dir "$OUT"

for mode in de_novo evidence_on; do
  "$PY" "$S4_DIR/step4_proteome_eval.py" \
    --fasta "$FA" \
    --chroms Chr4 \
    --ref-gff3 "$REF" \
    --tg-gff3 "$OUT/chr4_oof_rc/dag_${mode}/pred.cds_only.gff3" \
    --helixer-gff3 "$A2/step4_step3_v2_20261204/whole_genome/helixer_subset.cds_only.gff3" \
    --omark-taxid 3702 \
    --out-dir "$OUT/chr4_oof_rc/proteome_dag_${mode}"
done

echo "=== [7/7] Epoch 3 check on dev + holdout (Step 2 DAG FWD+RC) ==="
run_oof_bundle "$EP3_CKPT" "$EP3_OUT" dev "Clean Dev Ep3" \
  "$CLEAN/dev_multitier_t1clean_ev.jsonl" \
  "$CLEAN/dev_multitier_t1clean_ev.npz" \
  "$D/out/helixer_dev.gff3"
run_oof_bundle "$EP3_CKPT" "$EP3_OUT" holdout "Unseen Holdout Ep3" \
  "$CLEAN/holdout_multitier_t1clean_fresh_ev.jsonl" \
  "$CLEAN/holdout_multitier_t1clean_fresh_ev.npz" \
  "$D/out/helixer_holdout.gff3"

echo "EP4_PHASE_A_DONE"
