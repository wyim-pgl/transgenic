#!/usr/bin/env python3
"""Single-shot frozen-rule evaluation on holdout_multitier_t1clean_fresh_ev (NO threshold sweeping)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_dev_rc_seggate as AN  # noqa: E402
import refine_boundaries as rb  # noqa: E402


def eval_frozen(hold_base: Path, hold_b2: Path, helixer_gff: Path, frozen_thr: float = 0.50) -> None:
    base_rows = [json.loads(l) for l in open(hold_base)]
    b2_rows = [json.loads(l) for l in open(hold_b2)] if hold_b2.is_file() else None
    hel_map = AN.load_helixer_cds_structures(helixer_gff) if helixer_gff.is_file() else None

    tiers = [("all", list(range(len(base_rows))))] + [
        (f"tier_{L}", [i for i, r in enumerate(base_rows) if int(r["window_len"]) == L])
        for L in sorted({int(r["window_len"]) for r in base_rows})
    ]
    print(f"=== Frozen Holdout Evaluation (n={len(base_rows)}, frozen_min_p_cds_same={frozen_thr:.2f}) ===")

    base_cache = {}
    for tname, idxs in tiers:
        sub_base = [base_rows[i] for i in idxs]
        sub_b2 = [b2_rows[i] for i in idxs] if b2_rows is not None else None
        print(f"  [{tname} n={len(sub_base)}]")
        for mode in ("de_novo", "evidence_on"):
            def _raw(r, m=mode):
                return r[m].get("gsf_v2s", "") if r[m].get("status") == "non-empty-valid" else rb.EMPTY
            def _filt(r, m=mode):
                raw = r[m].get("gsf_v2s", "") if r[m].get("status") == "non-empty-valid" else ""
                return AN.filter_gsf_by_gene_feats(raw, r[m].get("gene_feats", []), min_p_cds_same=frozen_thr)

            sc_base = AN.score_rows_detailed(sub_base, AN._gsf_pred_fn(_raw))
            sc_seg = AN.score_rows_detailed(sub_base, AN._gsf_pred_fn(_filt))
            if tname in ("all", "tier_129024"):
                base_cache[(tname, mode, "base")] = sc_base
                base_cache[(tname, mode, "seg")] = sc_seg
            print(f"    {mode:11s} base      | {AN._fmt_score(sc_base)}")
            print(f"    {mode:11s} seg>={frozen_thr:.2f} | {AN._fmt_score(sc_seg)}")
            if sub_b2 is not None:
                sc_b2_raw = AN.score_rows_detailed(sub_b2, AN._gsf_pred_fn(_raw))
                sc_b2_seg = AN.score_rows_detailed(sub_b2, AN._gsf_pred_fn(_filt))
                if tname in ("all", "tier_129024"):
                    base_cache[(tname, mode, "b2_raw")] = sc_b2_raw
                    base_cache[(tname, mode, "b2_seg")] = sc_b2_seg
                print(f"    {mode:11s} b2_raw    | {AN._fmt_score(sc_b2_raw)}")
                print(f"    {mode:11s} b2_s>={frozen_thr:.2f}| {AN._fmt_score(sc_b2_seg)}")
        if hel_map is not None:
            def _hel_fn(r: dict):
                tup = hel_map.get(r["locus_id"])
                if tup is None:
                    return set(), set(), set(), [], False
                c_s, tx_s, ic_s, grps = tup
                return c_s, tx_s, ic_s, grps, bool(grps)
            hsc = AN.score_rows_detailed(sub_base, _hel_fn)
            print(f"    {'helixer':21s} | {AN._fmt_score(hsc)}")

    print("\n=== Holdout Pre-Registered Gate Checks vs Baseline ===")
    for mode in ("de_novo", "evidence_on"):
        b_all = base_cache[("all", mode, "base")]
        b_129 = base_cache[("tier_129024", mode, "base")]
        for key, lbl in [("seg", f"seg>={frozen_thr:.2f}"), ("b2_raw", "b2_raw"), ("b2_seg", f"b2_seg>={frozen_thr:.2f}")]:
            if ("all", mode, key) not in base_cache:
                continue
            ok, rs = AN.check_prereg_gate(base_cache[("all", mode, key)], b_all, base_cache[("tier_129024", mode, key)], b_129)
            print(f"  {mode:11s} {lbl:12s}: {'PASS' if ok else 'FAIL(' + '; '.join(rs) + ')'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout-base", required=True)
    ap.add_argument("--holdout-b2", default="")
    ap.add_argument("--helixer-gff", required=True)
    ap.add_argument("--frozen-thr", type=float, default=0.50)
    args = ap.parse_args()
    eval_frozen(Path(args.holdout_base), Path(args.holdout_b2) if args.holdout_b2 else Path("/nonexistent"), Path(args.helixer_gff), args.frozen_thr)
