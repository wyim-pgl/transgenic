#!/usr/bin/env bash
set -euo pipefail

A2="${A2:-/home/pgl/scratch1/wyim/wp5_decode/a2}"
D="$A2/dev_rc_seggate_20261205"
W="$A2/wg_recall_fix_20261205"
S4_DIR="$A2/step4_unified_20261202"
BUNDLES="$A2/step4_eval_bundles"
CLEAN="$BUNDLES/clean_eval_20261205"
S1="$A2/step1_bench_20261201"
FA="${FA:-/home/pgl/scratch1/wyim/transgenic_data/genomes_src/genomes/Athaliana_167_TAIR10.fa}"
REF="${REF:-/home/pgl/scratch1/wyim/transgenic_data/genomes_src/genomes/Athaliana_167_TAIR10.gene.clean.gff3}"
PY="${PY:-/home/wyim/micromamba/envs/transgenic_wp5/bin/python}"

EP4_CKPT="$A2/step3_biptr_v2_ep34_20261204/best_valid.pt"
OUT_B="$D/out/ep4_3727029_phase_b_20261209"
RUN_WG=${RUN_WG:-1}
RUN_B5=${RUN_B5:-$RUN_WG}
RUN_B6=${RUN_B6:-$RUN_WG}

export S4_DIR
export V2S_DIR="$A2/boundary_refine_20261107/frozen_v2"
export TRANSGENIC_REPO_DIR="$A2/src_head"
export HF_HOME=/home/wyim/lsativa_rerun/HFmodels
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

mkdir -p "$OUT_B"

run_b2_bundle() {
  local name="$1" jsonl="$2" evnpz="$3" helgff="$4"
  local bdir="$OUT_B/${name}_b2_eos05"
  if [ -f "$bdir/scores_seg050.json" ]; then
    echo "=== Reusing completed B2 eos>=0.5 + seg>=0.50: $name ==="
    return 0
  fi
  echo "=== B2 eos>=0.5 + seg>=0.50: $name ==="
  "$PY" "$D/eval_dev_rc_seggate.py" \
    --ckpt "$EP4_CKPT" \
    --repo-dir "$A2/src_head" \
    --config "$A2/src_head/configs/b6_400m_win_v3.json" \
    --jsonl "$jsonl" \
    --ev-npz "$evnpz" \
    --eos-min-prob 0.5 \
    --out-dir "$bdir"
  "$PY" "$D/audit_ep4_phase_a.py" score-records \
    --records-jsonl "$bdir/records.jsonl" \
    --helixer-gff "$helgff" \
    --seg-thr 0.50 \
    --out-json "$bdir/scores_seg050.json"
}

# B1. Unseen holdout (N=102) B2 + seg>=0.50 (~50 min)
run_b2_bundle holdout \
  "$CLEAN/holdout_multitier_t1clean_fresh_ev.jsonl" \
  "$CLEAN/holdout_multitier_t1clean_fresh_ev.npz" \
  "$D/out/helixer_holdout.gff3"

# B2. Chr5 unseen 4.13-Mb test blocks + 32 empty centromere tiles DN D2 + seg>=0.50 (~75 min)
echo "=== Chr5 unseen 4.13-Mb test + 32 empty tiles: DN D2 adaptive eos>=0.5 + seg>=0.50 ==="
C5_ARMS="$OUT_B/chr5_d2_arms"
mkdir -p "$C5_ARMS"
for SPEC in \
  "C5T_B1_D2:8226816:9320448" \
  "C5T_B23_D2:17516544:19642368" \
  "C5T_B4_D2:21645312:22738944" \
  "C5T_CEN_D2:10997760:13332480"
do
  IFS=':' read -r ARM_NAME RS RE <<< "$SPEC"
  SUMM="$C5_ARMS/$ARM_NAME/whole_genome/summary.json"
  if [ ! -f "$SUMM" ]; then
    rm -rf "$C5_ARMS/$ARM_NAME"
    WG_REGION="$RS:$RE" WG_MODE=adaptive WG_EOS_MIN_PROB=0.5 \
    "$PY" "$W/wg_recall_driver.py" \
      --ckpt "$EP4_CKPT" \
      --base-v2-ckpt "$A2/step25_gate_20261202/runs_v2/step25v2_best_dev.pt" \
      --e22-safetensors "$A2/ckpt_e22/B6/epoch_22/model.safetensors" \
      --config "$A2/src_head/configs/b6_400m_win_v3.json" \
      --repo-dir "$A2/src_head" \
      --v2s-dir "$V2S_DIR" \
      --step25-scripts-dir "$A2/step25_gate_20261202/scripts" \
      --out-dir "$C5_ARMS/$ARM_NAME" \
      --eval-genome-fasta "$FA" \
      --genome-ref-gff3 "$REF" \
      --genome-chroms Chr5 \
      --tile-len 61440 \
      --stride 30720 \
      --edge-margin 1000
  fi
done

C5_COMB="$OUT_B/chr5_dn_d2_test_cen.tiles.jsonl"
"$PY" - "$C5_ARMS" "$C5_COMB" <<'PYCOMB'
import json, sys
from pathlib import Path
arms_root = Path(sys.argv[1])
out_p = Path(sys.argv[2])
rows = []
idx = 0
for name in ("C5T_B1_D2", "C5T_B23_D2", "C5T_B4_D2", "C5T_CEN_D2"):
    for ln in open(arms_root / name / "whole_genome" / "tiles.jsonl"):
        if ln.strip():
            r = json.loads(ln)
            r["tile_idx"] = idx
            idx += 1
            rows.append(r)
out_p.write_text("".join(json.dumps(r) + "\n" for r in rows))
print(f"Combined {len(rows)} Ep4 Chr5 DN D2 tiles -> {out_p}", flush=True)
PYCOMB

C5_SEG="$OUT_B/chr5_dn_d2_seggate"
if [[ ! -s "$C5_SEG/chr4_seggate_summary.json" ||
      ! -s "$C5_SEG/dn_d2_thr000/pred.cds_only.gff3" ||
      ! -s "$C5_SEG/dn_d2_seg050/pred.cds_only.gff3" ]]; then
"$PY" "$D/eval_chr4_seggate.py" \
  --mode denovo \
  --chrom Chr5 \
  --ckpt "$EP4_CKPT" \
  --repo-dir "$A2/src_head" \
  --config "$A2/src_head/configs/b6_400m_win_v3.json" \
  --fasta "$FA" \
  --ref-gff3 "$REF" \
  --helixer-gff3 "$D/out/chr5_unseen_20261208/helixer_chr5.gff3" \
  --base-tiles "" \
  --base-expected-summary "" \
  --dn-b2-tiles "" \
  --dn-b2-expected-summary "" \
  --dn-d2-tiles "$C5_COMB" \
  --dn-d2-expected-summary "" \
  --out-dir "$C5_SEG"
fi

# Score strictly unseen Chr5 test blocks and centromere empty tiles using the exported predictions.
"$PY" - "$FA" "$REF" "$OUT_B" "$D/out/ep4_3727029_20261209" "$D" <<'PYC5'
import sys, numpy as np
from pathlib import Path
fa_p, ref_p, outb_s, outa_s, d_s = [Path(x) for x in sys.argv[1:6]]
sys.path.insert(0, str(d_s))
import _dag_cache_utils as CU
import eval_step2_dag_oof as EO
with CU.temporary_torch_stub_if_missing():
    import step4_core as S4

out_dir = outb_s / "cmp_chr5_unseen_4mb"
out_dir.mkdir(parents=True, exist_ok=True)
test_spans = [(8257536, 9289728), (17547264, 19611648), (21676032, 22708224)]
seq = S4.read_fasta(fa_p, chroms=["Chr5"])["Chr5"]
clen = len(seq)
all_tiles = S4.plan_tiles({"Chr5": clen}, tile_len=61440, stride=30720)
ref_full = S4.filter_and_normalize_ref_gff3(ref_p, out_dir / "ref_chr5.cds_only.gff3", chroms=["Chr5"], cds_only=True)
ref_test = out_dir / "ref_chr5_test_4mb.cds_only.gff3"
n_test_mrna = EO.subset_gff3_by_spans(ref_full, ref_test, "Chr5", test_spans)
gffcmp = S4.find_gffcompare()
arms = {
    "ep4_dn_d2_raw": outb_s / "chr5_dn_d2_seggate" / "dn_d2_thr000" / "pred.cds_only.gff3",
    "ep4_dn_d2_seg050": outb_s / "chr5_dn_d2_seggate" / "dn_d2_seg050" / "pred.cds_only.gff3",
    "ep4_dag_de_novo": outa_s / "chr5_oof_rc" / "dag_de_novo" / "pred.cds_only.gff3",
    "helixer": d_s / "out" / "chr5_unseen_20261208" / "helixer_chr5.gff3",
}
results = {"scoring_version": S4.TEST_BLOCK_SCORING_VERSION, "n_test_ref_mrna": n_test_mrna, "arms": {}}
ref_tx_t, mrna2g_t = EO.parse_gff3_txs(ref_test, "Chr5")
rgbounds = {}
for tid, ivs in ref_tx_t.items():
    gid = mrna2g_t.get(tid, tid)
    for a, b, _ in ivs:
        if gid not in rgbounds: rgbounds[gid] = [a, b]
        else: rgbounds[gid] = [min(rgbounds[gid][0], a), max(rgbounds[gid][1], b)]
rspan = np.zeros(clen, dtype=bool)
for lo0, hi0 in rgbounds.values():
    rspan[lo0:hi0] = True
for name, gff_p in arms.items():
    norm_full = S4.filter_and_normalize_ref_gff3(gff_p, out_dir / f"{name}_full_norm.gff3", chroms=["Chr5"], cds_only=True)
    emp_audit = EO.audit_empty_tiles_and_intergenic_fp(ref_full, norm_full, "Chr5", clen, all_tiles)
    pred_test = out_dir / f"{name}_test_4mb.cds_only.gff3"
    EO.subset_gff3_by_spans(norm_full, pred_test, "Chr5", test_spans)
    test_sc = S4.score_test_block_cds(ref_full, norm_full, ref_test, pred_test, "Chr5", test_spans)
    test_oa = EO.audit_gff_orf_fusions_and_exact(seq, ref_test, pred_test, "Chr5")
    pred_tx_t, _ = EO.parse_gff3_txs(pred_test, "Chr5")
    pmask = np.zeros(clen, dtype=bool)
    for ivs in pred_tx_t.values():
        for a, b, _ in ivs:
            pmask[a:b] = True
    results["arms"][name] = {
        "test_scores": test_sc,
        "test_orf_fusions": test_oa,
        "test_intergenic_bp": int((pmask & (~rspan)).sum()),
        "test_gffcompare": S4.run_gffcompare(ref_test, pred_test, out_dir / f"cmp_{name}", gffcmp) if gffcmp else {},
        "chr5_empty_32_tiles": emp_audit,
    }
CU.write_json_atomic(out_dir / "ep4_chr5_unseen_4mb_summary.json", results, indent=1, sort_keys=False)
print("SAVED", out_dir / "ep4_chr5_unseen_4mb_summary.json", flush=True)
PYC5

# B3. cohort180 (N=180) & valid240 (N=240) B2 + seg>=0.50 (~2.1h)
run_b2_bundle cohort180 \
  "$S1/cohort180.jsonl" \
  "$S1/evidence180.npz" \
  "$S1/helixer_180.gff3"
run_b2_bundle valid240 \
  "$BUNDLES/valid_clean_240.jsonl" \
  "$BUNDLES/valid_clean_240_ev.npz" \
  "$BUNDLES/helixer_valid_clean_240.gff3"

# B4. dev (N=102) eos=0 + eos=0.5 + complete Stage 1 boundary/ORF/fusion audit (~1.8h)
if [ ! -f "$OUT_B/dev_boundary_stage/dev_audit/dev_boundary_stage_audit.json" ]; then
echo "=== Clean dev (N=102) eos=0 & eos>=0.5 + diag_dev_boundaries ==="
"$PY" "$D/eval_dev_rc_seggate.py" \
  --ckpt "$EP4_CKPT" \
  --repo-dir "$A2/src_head" \
  --config "$A2/src_head/configs/b6_400m_win_v3.json" \
  --jsonl "$CLEAN/dev_multitier_t1clean_ev.jsonl" \
  --ev-npz "$CLEAN/dev_multitier_t1clean_ev.npz" \
  --eos-min-prob 0.0 \
  --out-dir "$OUT_B/dev_base"
run_b2_bundle dev \
  "$CLEAN/dev_multitier_t1clean_ev.jsonl" \
  "$CLEAN/dev_multitier_t1clean_ev.npz" \
  "$D/out/helixer_dev.gff3"
"$PY" "$D/diag_dev_boundaries_and_chr4_bridges.py" \
  --run-dev \
  --ckpt "$EP4_CKPT" \
  --repo-dir "$A2/src_head" \
  --config "$A2/src_head/configs/b6_400m_win_v3.json" \
  --dev-base-records "$OUT_B/dev_base/records.jsonl" \
  --dev-b2-records "$OUT_B/dev_b2_eos05/records.jsonl" \
  --out-dir "$OUT_B/dev_boundary_stage"
fi

if [ "$RUN_B5" = "1" ]; then
  # B5. Whole Chr4 EV B2 (eos>=0.5) + seg>=0.50 + Proteome (~5.5h)
  echo "=== Chr4 Whole-Genome EV B2 eos>=0.5 + seg>=0.50 ==="
  if [ ! -f "$OUT_B/chr4_ev_b2/summary.json" ]; then
    "$PY" "$D/eval_chr4_ev_b2.py" \
      --ckpt "$EP4_CKPT" \
      --repo-dir "$A2/src_head" \
      --config "$A2/src_head/configs/b6_400m_win_v3.json" \
      --parity-n 0 \
      --eos-min-prob 0.5 \
      --out-dir "$OUT_B/chr4_ev_b2"
  fi
  if [ ! -f "$OUT_B/chr4_ev_seggate/chr4_seggate_summary.json" ]; then
    "$PY" "$D/eval_chr4_seggate.py" \
      --mode ev \
      --ckpt "$EP4_CKPT" \
      --repo-dir "$A2/src_head" \
      --config "$A2/src_head/configs/b6_400m_win_v3.json" \
      --b2-tiles "$OUT_B/chr4_ev_b2/tiles.jsonl" \
      --b2-expected-summary "$OUT_B/chr4_ev_b2/summary.json" \
      --base-tiles "" \
      --base-expected-summary "" \
      --out-dir "$OUT_B/chr4_ev_seggate"
  fi
  if [ ! -f "$OUT_B/chr4_ev_seggate/proteome_ev_b2_seg050/proteome_comparison.json" ]; then
    "$PY" "$S4_DIR/step4_proteome_eval.py" \
      --fasta "$FA" \
      --chroms Chr4 \
      --ref-gff3 "$REF" \
      --tg-gff3 "$OUT_B/chr4_ev_seggate/ev_b2_seg050/pred.cds_only.gff3" \
      --helixer-gff3 "$A2/step4_step3_v2_20261204/whole_genome/helixer_subset.cds_only.gff3" \
      --omark-taxid 3702 \
      --out-dir "$OUT_B/chr4_ev_seggate/proteome_ev_b2_seg050"
  fi
  "$PY" "$D/audit_ep4_phase_a.py" premerge \
    --tiles-jsonl "$OUT_B/chr4_ev_b2/tiles.jsonl" \
    --ref-cds-gff "$OUT_B/chr4_ev_seggate/ref.cds_only.gff3" \
    --fasta "$FA" \
    --chrom Chr4 \
    --arm-key ev_b2 \
    --out-json "$OUT_B/chr4_ev_seggate/premerge_ev_b2.json"
fi

if [ "$RUN_B6" = "1" ]; then
  # B6. Whole Chr4 DN D2 (adaptive eos>=0.5) + seg>=0.50 + Proteome (~10.5h)
  echo "=== Chr4 Whole-Genome DN D2 adaptive eos>=0.5 + seg>=0.50 ==="
  if [ ! -f "$OUT_B/chr4_dn_d2/whole_genome/summary.json" ]; then
    WG_REGION="0:18585056" WG_MODE=adaptive WG_EOS_MIN_PROB=0.5 \
    "$PY" "$W/wg_recall_driver.py" \
      --ckpt "$EP4_CKPT" \
      --base-v2-ckpt "$A2/step25_gate_20261202/runs_v2/step25v2_best_dev.pt" \
      --e22-safetensors "$A2/ckpt_e22/B6/epoch_22/model.safetensors" \
      --config "$A2/src_head/configs/b6_400m_win_v3.json" \
      --repo-dir "$A2/src_head" \
      --v2s-dir "$V2S_DIR" \
      --step25-scripts-dir "$A2/step25_gate_20261202/scripts" \
      --out-dir "$OUT_B/chr4_dn_d2" \
      --eval-genome-fasta "$FA" \
      --genome-ref-gff3 "$REF" \
      --genome-chroms Chr4 \
      --tile-len 61440 \
      --stride 30720 \
      --edge-margin 1000
  fi
  "$PY" "$D/eval_chr4_seggate.py" \
    --mode denovo \
    --ckpt "$EP4_CKPT" \
    --repo-dir "$A2/src_head" \
    --config "$A2/src_head/configs/b6_400m_win_v3.json" \
    --base-tiles "" \
    --base-expected-summary "" \
    --dn-b2-tiles "" \
    --dn-b2-expected-summary "" \
    --dn-d2-tiles "$OUT_B/chr4_dn_d2/whole_genome/tiles.jsonl" \
    --dn-d2-expected-summary "$OUT_B/chr4_dn_d2/whole_genome/summary.json" \
    --out-dir "$OUT_B/chr4_dn_seggate"
  "$PY" "$S4_DIR/step4_proteome_eval.py" \
    --fasta "$FA" \
    --chroms Chr4 \
    --ref-gff3 "$REF" \
    --tg-gff3 "$OUT_B/chr4_dn_seggate/dn_d2_seg050/pred.cds_only.gff3" \
    --helixer-gff3 "$A2/step4_step3_v2_20261204/whole_genome/helixer_subset.cds_only.gff3" \
    --omark-taxid 3702 \
    --out-dir "$OUT_B/chr4_dn_seggate/proteome_dn_d2_seg050"
  "$PY" "$D/audit_ep4_phase_a.py" premerge \
    --tiles-jsonl "$OUT_B/chr4_dn_d2/whole_genome/tiles.jsonl" \
    --ref-cds-gff "$OUT_B/chr4_dn_seggate/ref.cds_only.gff3" \
    --fasta "$FA" \
    --chrom Chr4 \
    --arm-key dn_d2 \
    --out-json "$OUT_B/chr4_dn_seggate/premerge_dn_d2.json"
fi

echo "EP4_PHASE_B_DONE"
