#!/usr/bin/env bash
set -euo pipefail

A2=/home/pgl/scratch1/wyim/wp5_decode/a2
D="$A2/dev_rc_seggate_20261205"
W="$A2/wg_recall_fix_20261205"
OUT="$D/out/chr5_unseen_20261208"
PY=/home/wyim/micromamba/envs/transgenic_wp5/bin/python
FA=/home/pgl/scratch1/wyim/transgenic_data/genomes_src/genomes/Athaliana_167_TAIR10.fa
REF=/home/pgl/scratch1/wyim/transgenic_data/genomes_src/genomes/Athaliana_167_TAIR10.gene.clean.gff3
CHR5_TEST_BLOCKS="8257536:9289728,17547264:18579456,18579456:19611648,21676032:22708224"

export S4_DIR="$A2/step4_unified_20261202"
export V2S_DIR="$A2/boundary_refine_20261107/frozen_v2"
export TRANSGENIC_REPO_DIR="$A2/src_head"
export HF_HOME=/home/wyim/lsativa_rerun/HFmodels
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

echo "=== 1. Whole-Chr5 Proteome BUSCO + OMArk (Ref, dag_de_novo, Helixer) ==="
"$PY" "$S4_DIR/step4_proteome_eval.py" \
  --fasta "$FA" \
  --chroms Chr5 \
  --ref-gff3 "$REF" \
  --tg-gff3 "$OUT/chr5_oof_rc/dag_de_novo/pred.cds_only.gff3" \
  --helixer-gff3 "$OUT/helixer_chr5.gff3" \
  --omark-taxid 3702 \
  --out-dir "$OUT/proteome_dag_dn"

echo "=== 2. DN D2 adaptive eos>=0.50 across Chr5 4 unseen test blocks (+30.7kb buffer) + centromere empty span ==="
for SPEC in \
  "C5T_B1_D2:8226816:9320448" \
  "C5T_B23_D2:17516544:19642368" \
  "C5T_B4_D2:21645312:22738944" \
  "C5T_CEN_D2:10997760:13332480"
do
  IFS=':' read -r ARM_NAME RS RE <<< "$SPEC"
  SUMM="$W/arms/$ARM_NAME/whole_genome/summary.json"
  if [ ! -f "$SUMM" ]; then
    rm -rf "$W/arms/$ARM_NAME"
    echo "Running $ARM_NAME Chr5 $RS:$RE ..."
    bash "$W/run_arm.sh" "$ARM_NAME" Chr5 "$RS:$RE" 61440 30720 adaptive 0.5
  else
    echo "Reusing $ARM_NAME: $SUMM"
  fi
done

echo "=== 3. Combine DN D2 tiles & apply seg_logits >= 0.50 filter ==="
COMB_TILES="$OUT/chr5_dn_d2_test_cen.tiles.jsonl"
"$PY" - "$W/arms" "$COMB_TILES" <<'PYCOMB'
import json, sys
from pathlib import Path
arms_root = Path(sys.argv[1])
out_p = Path(sys.argv[2])
rows = []
idx = 0
for name in ("C5T_B1_D2", "C5T_B23_D2", "C5T_B4_D2", "C5T_CEN_D2"):
    for ln in open(arms_root / name / "whole_genome" / "tiles.jsonl"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        r["tile_idx"] = idx
        idx += 1
        rows.append(r)
out_p.write_text("".join(json.dumps(r) + "\n" for r in rows))
print(f"Combined {len(rows)} DN D2 tiles -> {out_p}", flush=True)
PYCOMB

SEG_OUT="$OUT/chr5_dn_d2_test_cen_seggate"
"$PY" "$D/eval_chr4_seggate.py" \
  --mode denovo \
  --chrom Chr5 \
  --repo-dir "$A2/src_head" \
  --config "$A2/src_head/configs/b6_400m_win_v3.json" \
  --fasta "$FA" \
  --ref-gff3 "$REF" \
  --helixer-gff3 "$OUT/helixer_chr5.gff3" \
  --base-tiles "" \
  --base-expected-summary "" \
  --dn-b2-tiles "" \
  --dn-b2-expected-summary "" \
  --dn-d2-tiles "$COMB_TILES" \
  --dn-d2-expected-summary "" \
  --out-dir "$SEG_OUT"

echo "=== 4. Unified 4-arm comparison on Chr5 Unseen 4.13-Mb Test Blocks + 32 Empty Centromere Tiles ==="
"$PY" - "$FA" "$REF" "$OUT" "$SEG_OUT" "$D" <<'PYCMP'
import json, sys
from pathlib import Path
fa_p, ref_p, out_s, seg_s, d_s = [Path(x) for x in sys.argv[1:6]]
sys.path.insert(0, str(d_s))
import _dag_cache_utils as CU
import eval_step2_dag_oof as EO
with CU.temporary_torch_stub_if_missing():
    import step4_core as S4

out_dir = out_s / "cmp_unseen_4mb"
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
    "dn_d2_raw": seg_s / "dn_d2_thr000" / "pred.cds_only.gff3",
    "dn_d2_seg050": seg_s / "dn_d2_seg050" / "pred.cds_only.gff3",
    "dag_de_novo": out_s / "chr5_oof_rc" / "dag_de_novo" / "pred.cds_only.gff3",
    "helixer": out_s / "helixer_chr5.gff3",
}

results = {"scoring_version": S4.TEST_BLOCK_SCORING_VERSION, "n_test_ref_mrna": n_test_mrna, "test_spans": [list(s) for s in test_spans], "arms": {}}
md = [
    "# A. thaliana Chr5 Strictly Unseen Test Blocks (`4.13 Mb`, `1,027` Ref Genes) + `32` Empty `61.44-kb` Centromere Tiles",
    "",
    "| Arm (`0` Retraining) | Test Pred Tx | `cds_bp_f1` | `bf1` | `iv_f1` | **`tx_f1`** | **`ic_f1`** | Contained Base `Sn/Sp` | Exact Ref (`1,027`) | `Int *` | Fused (`Ref`) | Test Intergenic `bp` | `32` Empty Tiles FP (`bp`) |",
    "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---|",
]
for name, gff_p in arms.items():
    norm_full = S4.filter_and_normalize_ref_gff3(gff_p, out_dir / f"{name}_full_norm.gff3", chroms=["Chr5"], cds_only=True)
    emp_audit = EO.audit_empty_tiles_and_intergenic_fp(ref_full, norm_full, "Chr5", clen, all_tiles)
    pred_test = out_dir / f"{name}_test_4mb.cds_only.gff3"
    EO.subset_gff3_by_spans(norm_full, pred_test, "Chr5", test_spans)
    test_sc = S4.score_test_block_cds(ref_full, norm_full, ref_test, pred_test, "Chr5", test_spans)
    test_oa = EO.audit_gff_orf_fusions_and_exact(seq, ref_test, pred_test, "Chr5")
    # Intergenic FP within test_spans (computed via test_spans Ref CDS intervals vs pred_test)
    pred_tx_t, _ = EO.parse_gff3_txs(pred_test, "Chr5")
    ref_tx_t, mrna2g_t = EO.parse_gff3_txs(ref_test, "Chr5")
    import numpy as np
    rmask = np.zeros(clen, dtype=bool)
    rgbounds = {}
    for tid, ivs in ref_tx_t.items():
        gid = mrna2g_t.get(tid, tid)
        for a, b, _ in ivs:
            rmask[a:b] = True
            if gid not in rgbounds: rgbounds[gid] = [a, b]
            else: rgbounds[gid] = [min(rgbounds[gid][0], a), max(rgbounds[gid][1], b)]
    rspan = np.zeros(clen, dtype=bool)
    for lo0, hi0 in rgbounds.values():
        rspan[lo0:hi0] = True
    pmask = np.zeros(clen, dtype=bool)
    for ivs in pred_tx_t.values():
        for a, b, _ in ivs:
            pmask[a:b] = True
    test_ig_bp = int((pmask & (~rspan)).sum())
    gcmp = S4.run_gffcompare(ref_test, pred_test, out_dir / f"cmp_{name}", gffcmp) if gffcmp else {}
    bs = gcmp.get("levels", {}).get("base", {})
    base_sn_sp = f"{bs['sn']:.1f} / {bs['sp']:.1f}" if bs.get("sn") is not None and bs.get("sp") is not None else "N/A"
    results["arms"][name] = {
        "test_scores": test_sc,
        "test_orf_fusions": test_oa,
        "test_intergenic_bp": test_ig_bp,
        "test_gffcompare": gcmp,
        "chr5_empty_32_tiles": emp_audit,
    }
    md.append(
        f"| `{name}` | `{test_oa['n_tx']:,}` | `{test_sc['cds_bp_f1']:.4f}` | `{test_sc['boundary_f1']:.4f}` | "
        f"`{test_sc['interval_f1']:.4f}` | **`{test_sc['cds_tx_exact']:.4f}`** | **`{test_sc['intron_chain_exact']:.4f}`** | "
        f"`{base_sn_sp}` | **`{test_oa['exact_ref_genes']:,}`** | "
        f"`{test_oa['n_int_stop_tx']:,}` | `{test_oa['n_fused_tx']}` (`{test_oa['n_fused_ref_genes']}`) | "
        f"`{test_ig_bp:,}` | `{emp_audit['n_empty_ref_tiles_fp']}/{emp_audit['n_empty_ref_tiles']}` (`{emp_audit['empty_tile_fp_bp']:,}`) |"
    )

md_txt = "\n".join(md) + "\n"
(out_dir / "chr5_unseen_4mb_summary.json").write_text(json.dumps(results, indent=1) + "\n")
(out_dir / "chr5_unseen_4mb_summary.md").write_text(md_txt)
print(md_txt, flush=True)
PYCMP

echo "PHASE_B_CHR5_UNSEEN_DONE"
