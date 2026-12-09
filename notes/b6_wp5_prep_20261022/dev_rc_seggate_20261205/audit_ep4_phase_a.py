#!/usr/bin/env python3
"""Post-evaluation audit for DeltaAI 3727029 (Epoch 3 / Epoch 4) on pgl-gpu.

Reuses existing project helpers to compute:
1. Dense bnd_logits boundary recall (50..1500/Mb, nms=0,3, +-0/3/50 bp) from cached dev dense logits.
2. Whole-Chr4 pre-merge union exact Ref gene recovery from per-tile GSF outputs.
3. Whole-Chr4 residual Ref-gene classification (exact, inexact subtypes, fused, missed subtypes) + Helixer overlap.
4. Direct scoring of autoregressive B2 / seg>=0.50 records.jsonl bundles (dev, holdout, cohort180, valid240).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
NOTES_ROOT = HERE.parent
S4_DIR = Path(
    os.environ.get(
        "S4_DIR",
        str(NOTES_ROOT / "step4_unified_20261202")
        if (NOTES_ROOT / "step4_unified_20261202").is_dir()
        else "/home/pgl/scratch1/wyim/wp5_decode/a2/step4_unified_20261202",
    )
)
V2S_DIR = Path(
    os.environ.get(
        "V2S_DIR",
        str(NOTES_ROOT / "a2_boundary_refine_20261107" / "v2s")
        if (NOTES_ROOT / "a2_boundary_refine_20261107" / "v2s").is_dir()
        else "/home/pgl/scratch1/wyim/wp5_decode/a2/boundary_refine_20261107/frozen_v2",
    )
)
for _p in (HERE, S4_DIR, V2S_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _dag_cache_utils as CU  # noqa: E402
import analyze_dev_rc_seggate as AN  # noqa: E402
import diag_dev_boundaries_and_chr4_bridges as DB  # noqa: E402
import eval_step2_dag_oof as EO  # noqa: E402
import refine_boundaries as rb  # noqa: E402
with CU.temporary_torch_stub_if_missing():
    import step4_core as S4  # noqa: E402


def compute_dense_bnd_recall(
    cache_dir: Path,
    bundle_jsonl: Path,
    budgets: Sequence[int] = (50, 100, 200, 400, 800, 1500),
    nms_radii: Sequence[int] = (0, 3),
    modes: Sequence[str] = ("de_novo", "evidence_on"),
) -> Dict[str, Any]:
    """Evaluate prior-debiased bnd_logits role recall over a cached dev dense-logits directory."""
    with open(bundle_jsonl, encoding="utf-8") as fh:
        rows = [json.loads(ln) for ln in fh if ln.strip()]
    total_mb = sum(len(r["sequence"]) for r in rows) / 1e6
    ref_by_win = [(int(r["rn"]), DB.extract_role_boundaries_from_gsf(r["gff"])) for r in rows]
    log_w_bnd = np.log(np.asarray(DB.W_BND_WEIGHTS, dtype=np.float32))[None, :]

    out: Dict[str, Any] = {"n_windows": len(rows), "total_mb": round(total_mb, 4), "modes": {}}
    for mode in modes:
        mdir = cache_dir / mode
        if not mdir.is_dir():
            continue
        dense_res: Dict[str, Any] = {}
        for nms_r in nms_radii:
            pools: Dict[str, List[Tuple[float, int, int, str]]] = {rl: [] for rl in DB.ROLES}
            for wi, (rn, _) in enumerate(ref_by_win):
                with np.load(mdir / f"rn_{rn}.npz") as arr:
                    bl = arr["bnd_logits"].astype(np.float32) - log_w_bnd
                bl -= bl.max(axis=1, keepdims=True)
                lse = np.log(np.exp(bl).sum(axis=1, keepdims=True))
                lp = bl - lse
                cap = max(50, int(math.ceil(max(budgets) * 1.5 * bl.shape[0] / 1e6)))
                for rl in DB.ROLES:
                    cand_all = []
                    for st in ("+", "-"):
                        col_s = lp[:, DB.ROLE_TO_IDX[(st, rl)]]
                        mask = DB.extract_local_maxima_1d(col_s, nms_r)
                        idxs = np.flatnonzero(mask)
                        if len(idxs) > cap:
                            top_sub = idxs[np.argpartition(col_s[idxs], -cap)[-cap:]]
                        else:
                            top_sub = idxs
                        for p_i in top_sub:
                            cand_all.append((float(col_s[p_i]), wi, int(p_i), st))
                    cand_all.sort(reverse=True)
                    pools[rl].extend(cand_all[:cap])

            budget_table = {}
            for k_mb in budgets:
                k_tot = max(1, int(round(k_mb * total_mb)))
                role_metrics = {}
                for rl in DB.ROLES:
                    top_k = sorted(pools[rl], reverse=True)[:k_tot]
                    pred_by_w = collections.defaultdict(list)
                    for _, wi, pi, st in top_k:
                        pred_by_w[wi].append((pi, st))
                    m_res = {}
                    for tol in (0, 3, 50):
                        tp_s = pr_s = rf_s = 0
                        for wi, (_, ref_roles) in enumerate(ref_by_win):
                            tp, pr, rf = DB.match_role_recall(ref_roles[rl], pred_by_w[wi], tol=tol)
                            tp_s += tp
                            pr_s += pr
                            rf_s += rf
                        m_res[f"tol_{tol}"] = {
                            "tp": tp_s,
                            "pred": pr_s,
                            "ref": rf_s,
                            "recall": round(tp_s / max(1, rf_s), 4),
                            "precision": round(tp_s / max(1, pr_s), 4),
                        }
                    role_metrics[rl] = m_res
                budget_table[f"{k_mb}_per_mb"] = role_metrics
            dense_res[f"nms_{nms_r}"] = budget_table
        out["modes"][mode] = dense_res
    return out


def compute_premerge_exact_ref_recovery(
    tiles_jsonl: Path,
    ref_cds_gff: Path,
    chrom: str,
    clen: int,
    arm_key: Optional[str] = None,
    min_p_cds_same: float = 0.0,
    edge_margin: int = 1000,
    tile_len: int = 61440,
    stride: int = 30720,
) -> Dict[str, Any]:
    """Compute union exact Ref-gene CDS recovery across pre-reconcile tile candidates."""
    ref_tx, mrna2g = EO.parse_gff3_txs(ref_cds_gff, chrom)
    ref_gene_txs: Dict[str, set] = collections.defaultdict(set)
    for tid, ivs in ref_tx.items():
        st = ivs[0][2]
        cds_s = tuple(sorted((a, b) for a, b, _ in ivs))
        ref_gene_txs[mrna2g.get(tid, tid)].add((st, cds_s))

    plan = S4.plan_tiles({chrom: clen}, tile_len=tile_len, stride=stride)
    pred_tx_set = set()
    n_tiles = 0
    n_valid = 0
    n_raw_cands = 0

    with open(tiles_jsonl, encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            r = json.loads(ln)
            n_tiles += 1
            tidx = int(r.get("tile_idx", n_tiles - 1))
            ws = int(r["ws"]) if "ws" in r else int(plan[tidx]["start0"])
            we = int(r["we"]) if "we" in r else min(clen, ws + tile_len)
            sub = r[arm_key] if (arm_key and arm_key in r and isinstance(r[arm_key], dict)) else r
            if sub.get("status") != "non-empty-valid":
                continue
            n_valid += 1
            gsf = sub.get("gsf_v2s") or ""
            if min_p_cds_same > 0.0 and sub.get("gene_feats"):
                gsf = AN.filter_gsf_by_gene_feats(gsf, sub["gene_feats"], min_p_cds_same=min_p_cds_same)
            if not gsf or gsf == rb.EMPTY:
                continue
            cands = S4.extract_tile_gene_candidates(
                gsf,
                chrom,
                ws,
                we,
                clen,
                rb,
                is_leftmost=(ws == 0),
                is_rightmost=(we >= clen),
                edge_margin=edge_margin,
                source_tile=tidx,
            )
            n_raw_cands += len(cands)
            for c in cands:
                for tx in c.txs:
                    cds_s = tuple(sorted((int(a), int(b)) for a, b in tx["cds_coords"]))
                    if cds_s:
                        pred_tx_set.add((tx.get("strand", c.strand), cds_s))

    exact_genes = sum(1 for ts in ref_gene_txs.values() if ts & pred_tx_set)
    return {
        "n_tiles": n_tiles,
        "n_valid_tiles": n_valid,
        "n_raw_candidates": n_raw_cands,
        "n_unique_premerge_tx": len(pred_tx_set),
        "exact_premerge_ref_genes": exact_genes,
        "n_ref_genes": len(ref_gene_txs),
        "exact_premerge_rate": round(exact_genes / max(1, len(ref_gene_txs)), 4),
    }


def _intron_chain(cds_s: Sequence[Tuple[int, int]]) -> Tuple[Tuple[int, int], ...]:
    if len(cds_s) < 2:
        return ()
    return tuple((cds_s[i][1], cds_s[i + 1][0]) for i in range(len(cds_s) - 1))


def classify_ref_genes(
    ref_cds_gff: Path,
    pred_gff: Path,
    chrom: str,
) -> Dict[str, Any]:
    """Classify every reference gene into mutually exclusive exact / fused / missed / inexact categories."""
    ref_tx, mrna2g = EO.parse_gff3_txs(ref_cds_gff, chrom)
    pred_tx, _ = EO.parse_gff3_txs(pred_gff, chrom)

    ref_by_gene: Dict[str, List[Tuple[str, Tuple[Tuple[int, int], ...]]]] = collections.defaultdict(list)
    g_union: Dict[str, Tuple[str, List[Tuple[int, int]]]] = {}
    for tid, ivs in ref_tx.items():
        st = ivs[0][2]
        cds_s = tuple(sorted((a, b) for a, b, _ in ivs))
        gid = mrna2g.get(tid, tid)
        ref_by_gene[gid].append((st, cds_s))
        if gid not in g_union:
            g_union[gid] = (st, [])
        g_union[gid][1].extend(cds_s)

    ref_spans = [
        (st, min(a for a, _ in ivs), max(b for _, b in ivs), sorted(set(ivs)), gid)
        for gid, (st, ivs) in g_union.items()
    ]
    ref_spans_no_gid = [(st, a0, b0, ivs) for st, a0, b0, ivs, _ in ref_spans]

    preds: List[Tuple[str, Tuple[Tuple[int, int], ...], int, int]] = []
    pred_tx_set = set()
    fused_gids = set()
    for ivs in pred_tx.values():
        st = ivs[0][2]
        cds_s = tuple(sorted((a, b) for a, b, _ in ivs))
        preds.append((st, cds_s, cds_s[0][0], cds_s[-1][1]))
        pred_tx_set.add((st, cds_s))
        chain = CU.find_disjoint_hit_chain(st, cds_s, ref_spans_no_gid)
        if len(chain) >= 2:
            for a0, b0 in chain:
                for rst, ra0, rb0, _, gid in ref_spans:
                    if rst == st and ra0 == a0 and rb0 == b0:
                        fused_gids.add(gid)

    counts = collections.Counter()
    missed_detail = collections.Counter()
    inexact = collections.Counter()
    per_gene_cat: Dict[str, str] = {}

    for gid, tx_list in ref_by_gene.items():
        st = tx_list[0][0]
        is_single_ref = all(len(cds_s) == 1 for _, cds_s in tx_list)
        min_cds_bp = min(sum(b - a for a, b in cds_s) for _, cds_s in tx_list)

        if any((rst, cds_s) in pred_tx_set for rst, cds_s in tx_list):
            counts["exact"] += 1
            per_gene_cat[gid] = "exact"
            continue

        # Overlapping predictions on same strand with >=1bp CDS overlap
        ov_preds: List[Tuple[Tuple[Tuple[int, int], ...], Tuple[Tuple[int, int], ...]]] = []
        r_ics = [set(_intron_chain(cds_s)) for _, cds_s in tx_list]
        r_ic_tuples = [_intron_chain(cds_s) for _, cds_s in tx_list]
        r_all_ivs = sorted({iv for _, cds_s in tx_list for iv in cds_s})
        r_lo, r_hi = r_all_ivs[0][0], r_all_ivs[-1][1]

        for pst, p_cds, plo, phi in preds:
            if pst != st or phi <= r_lo or plo >= r_hi:
                continue
            hit = False
            for _, r_cds in tx_list:
                if any(min(pb, rb_) > max(pa, ra) for pa, pb in p_cds for ra, rb_ in r_cds):
                    hit = True
                    break
            if hit:
                ov_preds.append((p_cds, _intron_chain(p_cds)))

        if gid in fused_gids:
            counts["fused"] += 1
            per_gene_cat[gid] = "fused"
            continue

        if not ov_preds:
            counts["missed"] += 1
            per_gene_cat[gid] = "missed"
            missed_detail["single" if is_single_ref else "multi"] += 1
            if min_cds_bp < 180:
                missed_detail["lt180bp"] += 1
            continue

        counts["inexact_other"] += 1
        per_gene_cat[gid] = "inexact_other"

        # Classify inexact subtype by best-explained overlapping prediction
        if any(p_ic and any(p_ic == r_ic for r_ic in r_ic_tuples) for _, p_ic in ov_preds):
            inexact["introns_exact_terminal_start_or_stop"] += 1
        elif is_single_ref and all(len(p_cds) == 1 for p_cds, _ in ov_preds):
            inexact["single_exon_start_or_stop"] += 1
        elif len(ov_preds) >= 2 and _has_disjoint_ov(ov_preds):
            inexact["split_into_multi_preds"] += 1
        elif any(p_ic and any(set(p_ic).issubset(r_ic_s) and len(p_ic) < len(r_ic_s) for r_ic_s in r_ics) for _, p_ic in ov_preds):
            inexact["truncated_subset_introns"] += 1
        elif (not is_single_ref) and all(len(p_cds) == 1 for p_cds, _ in ov_preds):
            inexact["truncated_subset_introns"] += 1
        else:
            inexact["splice_error_or_alt"] += 1

    return {
        "counts": {k: int(counts.get(k, 0)) for k in ("exact", "inexact_other", "fused", "missed")},
        "missed_detail": {k: int(missed_detail.get(k, 0)) for k in ("single", "multi", "lt180bp")},
        "inexact": {
            k: int(inexact.get(k, 0))
            for k in (
                "splice_error_or_alt",
                "truncated_subset_introns",
                "introns_exact_terminal_start_or_stop",
                "single_exon_start_or_stop",
                "split_into_multi_preds",
            )
        },
        "per_gene_cat": per_gene_cat,
    }


def _has_disjoint_ov(ov_preds: Sequence[Tuple[Tuple[Tuple[int, int], ...], Any]]) -> bool:
    spans = sorted((p[0][0], p[-1][1]) for p, _ in ov_preds)
    for i in range(len(spans) - 1):
        if spans[i][1] <= spans[i + 1][0]:
            return True
    return False


def build_chr4_gap_audit(
    ref_cds: Path,
    dn_gff: Path,
    ev_gff: Path,
    helixer_gff: Path,
    chrom: str = "Chr4",
) -> Dict[str, Any]:
    """Compute mutually exclusive Chr4 gene categories and pairwise sets across DN, EV, and Helixer."""
    dn = classify_ref_genes(ref_cds, dn_gff, chrom)
    ev = classify_ref_genes(ref_cds, ev_gff, chrom)
    hel = classify_ref_genes(ref_cds, helixer_gff, chrom)

    dn_cat = dn.pop("per_gene_cat")
    ev_cat = ev.pop("per_gene_cat")
    hel_cat = hel.pop("per_gene_cat")
    gids = sorted(ev_cat)

    pairwise = {
        "ev_rc_exact_helixer_not": sum(1 for g in gids if ev_cat[g] == "exact" and hel_cat[g] != "exact"),
        "helixer_exact_ev_rc_not": sum(1 for g in gids if hel_cat[g] == "exact" and ev_cat[g] != "exact"),
        "ev_rc_missed_helixer_exact": sum(1 for g in gids if ev_cat[g] == "missed" and hel_cat[g] == "exact"),
        "ev_rc_exact_helixer_missed": sum(1 for g in gids if ev_cat[g] == "exact" and hel_cat[g] == "missed"),
        "dn_rc_and_ev_rc_exact": sum(1 for g in gids if dn_cat[g] == "exact" and ev_cat[g] == "exact"),
        "dn_rc_only_exact": sum(1 for g in gids if dn_cat[g] == "exact" and ev_cat[g] != "exact"),
        "ev_rc_only_exact": sum(1 for g in gids if ev_cat[g] == "exact" and dn_cat[g] != "exact"),
    }
    return {
        "n_ref_genes": len(gids),
        "arms": {
            "dag_de_novo_rc": dn,
            "dag_evidence_on_rc": ev,
            "helixer": hel,
        },
        "pairwise": pairwise,
    }


def score_records_jsonl_bundle(
    records_jsonl: Path,
    helixer_gff: Optional[Path] = None,
    seg_thr: float = 0.50,
) -> Dict[str, Any]:
    """Score autoregressive records.jsonl with raw and seg>=thr filtering + optional tier/Helixer breakdown."""
    rows = [json.loads(ln) for ln in open(records_jsonl, encoding="utf-8") if ln.strip()]
    hel_map = AN.load_helixer_cds_structures(helixer_gff) if (helixer_gff and helixer_gff.is_file()) else None
    modes = [m for m in ("de_novo", "evidence_on") if any(m in r for r in rows)]
    tiers = [("all", list(range(len(rows))))]
    wlens = sorted({int(r["window_len"]) for r in rows if "window_len" in r})
    if len(wlens) > 1:
        tiers.extend((f"tier_{L}", [i for i, r in enumerate(rows) if int(r.get("window_len", 0)) == L]) for L in wlens)

    out: Dict[str, Any] = {"n_windows": len(rows), "seg_thr": seg_thr, "tiers": {}}
    for tname, idxs in tiers:
        sub = [rows[i] for i in idxs]
        t_res: Dict[str, Any] = {"n": len(sub)}
        for mode in modes:
            def _raw(r: dict, m: str = mode) -> str:
                d = r.get(m, {})
                return d.get("gsf_v2s", "") if d.get("status") == "non-empty-valid" else rb.EMPTY

            def _filt(r: dict, m: str = mode) -> str:
                d = r.get(m, {})
                raw = d.get("gsf_v2s", "") if d.get("status") == "non-empty-valid" else ""
                return AN.filter_gsf_by_gene_feats(raw, d.get("gene_feats", []), min_p_cds_same=seg_thr)

            t_res[f"{mode}_raw"] = AN.score_rows_detailed(sub, AN._gsf_pred_fn(_raw))
            t_res[f"{mode}_seg{int(round(seg_thr * 100)):03d}"] = AN.score_rows_detailed(sub, AN._gsf_pred_fn(_filt))
        if hel_map is not None:
            def _hel(r: dict):
                tup = hel_map.get(r["locus_id"])
                if tup is None:
                    return set(), set(), set(), [], False
                c_s, tx_s, ic_s, grps = tup
                return c_s, tx_s, ic_s, grps, bool(grps)

            t_res["helixer"] = AN.score_rows_detailed(sub, _hel)
        out["tiers"][tname] = t_res
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    ap_b = sub.add_parser("dev-bnd")
    ap_b.add_argument("--cache-dir", required=True)
    ap_b.add_argument("--bundle-jsonl", required=True)
    ap_b.add_argument("--out-json", required=True)

    ap_p = sub.add_parser("premerge")
    ap_p.add_argument("--tiles-jsonl", required=True)
    ap_p.add_argument("--ref-cds-gff", required=True)
    ap_p.add_argument("--fasta", required=True)
    ap_p.add_argument("--chrom", default="Chr4")
    ap_p.add_argument("--arm-key", default="")
    ap_p.add_argument("--min-p-cds-same", type=float, default=0.0)
    ap_p.add_argument("--out-json", required=True)

    ap_g = sub.add_parser("chr4-gap")
    ap_g.add_argument("--ref-cds-gff", required=True)
    ap_g.add_argument("--dn-gff", required=True)
    ap_g.add_argument("--ev-gff", required=True)
    ap_g.add_argument("--helixer-gff", required=True)
    ap_g.add_argument("--chrom", default="Chr4")
    ap_g.add_argument("--out-json", required=True)

    ap_r = sub.add_parser("score-records")
    ap_r.add_argument("--records-jsonl", required=True)
    ap_r.add_argument("--helixer-gff", default="")
    ap_r.add_argument("--seg-thr", type=float, default=0.50)
    ap_r.add_argument("--out-json", required=True)

    args = ap.parse_args()
    if args.cmd == "dev-bnd":
        res = compute_dense_bnd_recall(Path(args.cache_dir), Path(args.bundle_jsonl))
    elif args.cmd == "premerge":
        clen = len(S4.read_fasta(Path(args.fasta), chroms=[args.chrom])[args.chrom])
        res = compute_premerge_exact_ref_recovery(
            Path(args.tiles_jsonl), Path(args.ref_cds_gff), args.chrom, clen,
            arm_key=args.arm_key or None, min_p_cds_same=args.min_p_cds_same,
        )
    elif args.cmd == "chr4-gap":
        res = build_chr4_gap_audit(
            Path(args.ref_cds_gff), Path(args.dn_gff), Path(args.ev_gff), Path(args.helixer_gff), chrom=args.chrom,
        )
    else:
        res = score_records_jsonl_bundle(
            Path(args.records_jsonl),
            Path(args.helixer_gff) if args.helixer_gff else None,
            seg_thr=args.seg_thr,
        )
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(f"WROTE {out_p}", flush=True)


if __name__ == "__main__":
    main()
