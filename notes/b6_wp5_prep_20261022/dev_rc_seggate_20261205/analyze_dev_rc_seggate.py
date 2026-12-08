#!/usr/bin/env python3
"""Offline analysis & Track A-2 tuning on completed dev_multitier / dev_rc / cohort180 records.jsonls.

Computes:
1. Paired Forward vs Reverse-Complement quartile [Q1..Q4] and EdgeBins [0-2k, 2-8k, MID, -8..-2k, -2k-end]
   with paired bootstrap 95% CIs on (Q_fwd - Q_rc) AND Q1_model_input vs Q4_model_input!
2. Track A-2 gene-level seg_logits confidence + evidence-consistency gate sweep on dev_multitier_t1clean,
   plus diagnostics on cohort180 (= vs u vs j)!
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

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
import refine_boundaries as rb  # noqa: E402
import eval_refine as er  # noqa: E402
with CU.temporary_torch_stub_if_missing():
    import step4_core as S4  # noqa: E402


def filter_gsf_by_gene_feats(gsf: str, gene_feats: List[dict], min_p_cds_same: float = 0.0,
                              max_p_ig: float = 1.0, min_ev_cov: float = 0.0,
                              min_cds_bp: int = 0) -> str:
    if not gsf or gsf == rb.EMPTY:
        return rb.EMPTY
    blocks = gsf.split("<gene>")
    gf_by_idx = {int(g["gene_idx"]): g for g in gene_feats}
    kept = []
    for gi, blk in enumerate(blocks):
        gf = gf_by_idx.get(gi)
        if gf is None:
            kept.append(blk)
            continue
        if gf["p_cds_same"] < min_p_cds_same:
            continue
        if gf["p_ig"] > max_p_ig:
            continue
        if gf["cds_bp"] < min_cds_bp:
            continue
        if gf.get("ev_cov") is not None and gf["ev_cov"] < min_ev_cov:
            continue
        kept.append(blk)
    return "<gene>".join(kept) if kept else rb.EMPTY


def cds_list_from_gsf(gsf: str):
    if not gsf or gsf == rb.EMPTY:
        return []
    out = []
    for _, feats, plans in rb.parse_gsf(gsf):
        for pl in plans:
            for n in pl:
                if n in feats and re.sub(r"\d+$", "", n) == "CDS":
                    a0, b0, st = feats[n]
                    out.append((st, int(a0), int(b0)))
    return out


def score_region(ref_c, pred_c, lo, hi):
    rbp, pbp = collections.defaultdict(set), collections.defaultdict(set)
    for st, a, b in ref_c:
        ca, cb = max(lo, a), min(hi, b)
        if cb > ca:
            rbp[st].update(range(ca, cb))
    for st, a, b in pred_c:
        ca, cb = max(lo, a), min(hi, b)
        if cb > ca:
            pbp[st].update(range(ca, cb))
    tp = sum(len(rbp[s] & pbp[s]) for s in set(rbp) | set(pbp))
    pr = sum(len(v) for v in pbp.values())
    rf = sum(len(v) for v in rbp.values())
    return tp, pr, rf


def paired_rc_diagnostic(fwd_recs_p: Path, rc_recs_p: Path):
    fwd = {int(r["rn"]): r for r in map(json.loads, open(fwd_recs_p))}
    rc = {int(r["rn"]): r for r in map(json.loads, open(rc_recs_p))}
    common = sorted(set(fwd) & set(rc))
    print(f"\n=== Paired Forward vs Reverse-Complement (n={len(common)}) ===")
    rng = random.Random(123)

    for mode in ("de_novo", "evidence_on"):
        by_L = collections.defaultdict(list)
        for rn in common:
            if mode in fwd[rn] and mode in rc[rn]:
                by_L[int(fwd[rn]["window_len"])].append(rn)
        for L in sorted(by_L):
            rns = by_L[L]
            # Score in MODEL-INPUT orientation [0..L] for both Forward and RC!
            # Remember: in RC, genomic left Q1_gen becomes model right Q4_rc, so:
            # - Causal Hyena left-edge bias predicts Q1 < Q4 in BOTH Fwd and RC (Q1_rc < Q4_rc)!
            # - Locus-intrinsic artifact predicts Q1_fwd ~ Q4_rc!
            q_bins = [(i * L // 4, (i + 1) * L // 4, f"Q{i+1}") for i in range(4)]
            print(f"  [{mode:11s} L={L} n={len(rns)}]")
            for tag_lbl, recs in [("FWD", fwd), ("RC ", rc)]:
                q_tprf = [[] for _ in range(4)]
                all_tprf = []
                max_ends = []
                for rn in rns:
                    r = recs[rn]
                    ref_c = cds_list_from_gsf(r["gff"])
                    gsf_p = r[mode].get("gsf_v2s", "") if r[mode].get("status") == "non-empty-valid" else ""
                    pred_c = cds_list_from_gsf(gsf_p)
                    if pred_c:
                        max_ends.append(max(b for _, _, b in pred_c))
                    all_tprf.append(score_region(ref_c, pred_c, 0, L))
                    for qi, (lo, hi, _) in enumerate(q_bins):
                        q_tprf[qi].append(score_region(ref_c, pred_c, lo, hi))
                def f1_ci(arr):
                    tp = sum(x[0] for x in arr); pr = sum(x[1] for x in arr); rf = sum(x[2] for x in arr)
                    obs = 2 * tp / (pr + rf) if (pr + rf) else 0.0
                    boots = []
                    for _ in range(1000):
                        smp = [arr[rng.randrange(len(arr))] for _ in range(len(arr))]
                        stp = sum(x[0] for x in smp); spr = sum(x[1] for x in smp); srf = sum(x[2] for x in smp)
                        boots.append(2 * stp / (spr + srf) if (spr + srf) else 0.0)
                    boots.sort()
                    return obs, boots[25], boots[975]
                a_o, a_l, a_h = f1_ci(all_tprf)
                qs = [f"{q_bins[qi][2]}:{o:.3f}[{l:.2f},{h:.2f}]" for qi in range(4) for (o, l, h) in [f1_ci(q_tprf[qi])]]
                med_me = sorted(max_ends)[len(max_ends) // 2] if max_ends else 0
                print(f"    {tag_lbl} all={a_o:.3f}[{a_l:.2f},{a_h:.2f}] med_max_end={med_me:6d} | " + " ".join(qs))

            # Also print EdgeBins [0-2k, 2-8k, MID, -8..-2k, -2k-end] in MODEL-INPUT orientation
            ebins = [(0, 2000, "E0[0-2k]"), (2000, 8000, "E1[2-8k]"), (8000, L - 8000, "MID"), (L - 8000, L - 2000, "E2[-8..-2k]"), (L - 2000, L, "E3[-2k-end]")]
            for tag_lbl, recs in [("FWD", fwd), ("RC ", rc)]:
                eparts = []
                for lo, hi, lbl in ebins:
                    tp = pr = rf = 0
                    for rn in rns:
                        r = recs[rn]
                        gsf_p = r[mode].get("gsf_v2s", "") if r[mode].get("status") == "non-empty-valid" else ""
                        t_i, p_i, r_i = score_region(cds_list_from_gsf(r["gff"]), cds_list_from_gsf(gsf_p), lo, hi)
                        tp += t_i; pr += p_i; rf += r_i
                    f1 = 2 * tp / (pr + rf) if (pr + rf) else 0.0
                    sn = tp / rf if rf else 0.0
                    sp = tp / pr if pr else 0.0
                    eparts.append(f"{lbl}:{f1:.3f}({sn:.2f}/{sp:.2f})")
                print(f"    {tag_lbl} EdgeBins | " + " | ".join(eparts))


def load_helixer_cds_structures(helixer_gff: Path) -> Dict[str, Tuple[set, set, set, List[List[Tuple[str, int, int]]]]]:
    """Parse Helixer GFF3 keyed by seqid (locus_id) into (cds_set, tx_chains, ic_chains, gene_cds_groups)."""
    by_loc_tx: Dict[str, Dict[str, List[Tuple[str, int, int]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    mrna2gene: Dict[str, str] = {}
    tx2loc: Dict[str, str] = {}
    with open(helixer_gff) as fh:
        for ln in fh:
            if not ln or ln.startswith("#"):
                continue
            c = ln.rstrip("\n").split("\t")
            if len(c) != 9:
                continue
            at = dict(p.split("=", 1) for p in c[8].split(";") if "=" in p)
            if c[2] == "mRNA" and "ID" in at:
                mrna2gene[at["ID"]] = at.get("Parent", at["ID"])
                tx2loc[at["ID"]] = c[0]
            elif c[2] == "CDS" and c[6] in ("+", "-"):
                par = at.get("Parent", "").split(",")[0]
                by_loc_tx[c[0]][par].append((c[6], int(c[3]) - 1, int(c[4])))

    out = {}
    for loc, tx_map in by_loc_tx.items():
        cds_set, tx_chains, ic_chains = set(), set(), set()
        by_gene: Dict[str, List[Tuple[str, int, int]]] = collections.defaultdict(list)
        for tx_id, ivs in tx_map.items():
            st = ivs[0][0]
            coords = tuple(sorted((a, b) for _, a, b in ivs))
            for a, b in coords:
                cds_set.add((a, b, st))
                by_gene[mrna2gene.get(tx_id, tx_id)].append((st, a, b))
            tx_chains.add((st, coords))
            if len(coords) >= 2:
                ic_chains.add((st, tuple((coords[i][1], coords[i + 1][0]) for i in range(len(coords) - 1))))
        out[loc] = (cds_set, tx_chains, ic_chains, list(by_gene.values()))
    return out


def _gene_groups_from_gsf(gsf: str) -> List[List[Tuple[str, int, int]]]:
    if not gsf or gsf == rb.EMPTY:
        return []
    groups = []
    for _, feats, plans in rb.parse_gsf(gsf):
        cds_ivs = []
        for pl in plans:
            for n in pl:
                if n in feats and re.sub(r"\d+$", "", n) == "CDS":
                    a0, b0, st = feats[n]
                    cds_ivs.append((st, int(a0), int(b0)))
        if cds_ivs:
            groups.append(sorted(set(cds_ivs)))
    return groups


def score_rows_detailed(
    rows: List[dict],
    pred_fn: Callable[[dict], Tuple[set, set, set, List[List[Tuple[str, int, int]]], bool]],
) -> Dict[str, float]:
    """Compute bp/bnd/iv/tx/ic F1, <empty> FP, and same-strand >=1bp Ref gene recovery on rows."""
    pairs = []
    tx_tp = tx_pr = tx_rf = 0
    ic_tp = ic_pr = ic_rf = 0
    emp_fp = tot_emp = 0
    ref_genes = ref_hits = pred_genes = 0

    for r in rows:
        p_cds, p_tx, p_ic, p_groups, is_nonempty = pred_fn(r)
        r_cds, r_tx, r_ic, _ = S4.gsf_cds_structures(r["gff"], rb)
        r_groups = _gene_groups_from_gsf(r["gff"])
        pairs.append((p_cds, r_cds))
        tx_tp += len(p_tx & r_tx); tx_pr += len(p_tx); tx_rf += len(r_tx)
        ic_tp += len(p_ic & r_ic); ic_pr += len(p_ic); ic_rf += len(r_ic)
        pred_genes += len(p_groups)
        ref_genes += len(r_groups)

        p_flat = [iv for grp in p_groups for iv in grp]
        for r_grp in r_groups:
            if any(ps == rs and pb > ra and pa < rb_ for rs, ra, rb_ in r_grp for ps, pa, pb in p_flat):
                ref_hits += 1

        if r["gff"] == rb.EMPTY:
            tot_emp += 1
            if is_nonempty:
                emp_fp += 1

    m = er.metrics(pairs)
    f1 = lambda p, q: 2 * p * q / (p + q) if (p and q and p + q > 0) else 0.0
    return {
        "n_win": len(rows),
        "bp_f1": f1(m["cds_bp_precision"], m["cds_bp_recall"]),
        "bp_p": m["cds_bp_precision"] or 0.0,
        "bp_r": m["cds_bp_recall"] or 0.0,
        "bnd_f1": f1(m["boundary_precision"], m["boundary_recall"]),
        "iv_f1": f1(m["interval_precision"], m["interval_recall"]),
        "tx_f1": 2 * tx_tp / (tx_pr + tx_rf) if (tx_pr + tx_rf) else 0.0,
        "ic_f1": 2 * ic_tp / (ic_pr + ic_rf) if (ic_pr + ic_rf) else 0.0,
        "emp_fp": emp_fp,
        "tot_emp": tot_emp,
        "pred_genes": pred_genes,
        "ref_genes": ref_genes,
        "ref_hits": ref_hits,
    }


def check_prereg_gate(cand_all: Dict[str, float], base_all: Dict[str, float],
                      cand_129k: Optional[Dict[str, float]], base_129k: Optional[Dict[str, float]]) -> Tuple[bool, List[str]]:
    """Enforce CLEAN_DEV_HOLDOUT_PREREG_20261205.md acceptance rules."""
    reasons = []
    if cand_all["emp_fp"] > base_all["emp_fp"]:
        reasons.append(f"emp_fp {cand_all['emp_fp']} > base {base_all['emp_fp']}")
    if cand_all["tx_f1"] < base_all["tx_f1"] - 0.005:
        reasons.append(f"tx_f1 drop {cand_all['tx_f1'] - base_all['tx_f1']:+.4f} < -0.005")
    if cand_all["ic_f1"] < base_all["ic_f1"] - 0.005:
        reasons.append(f"ic_f1 drop {cand_all['ic_f1'] - base_all['ic_f1']:+.4f} < -0.005")
    improved_all = any(cand_all[k] > base_all[k] for k in ("bp_f1", "bnd_f1", "iv_f1"))
    improved_129k = bool(cand_129k and base_129k and any(cand_129k[k] > base_129k[k] for k in ("bp_f1", "bnd_f1", "iv_f1")))
    if not improved_all:
        reasons.append("no gain on all bp/bnd/iv")
    if cand_129k and base_129k and not improved_129k:
        reasons.append("no gain on 129k bp/bnd/iv")
    return len(reasons) == 0, reasons


def _fmt_score(s: Dict[str, float]) -> str:
    return (
        f"bp={s['bp_f1']:.4f}(P={s['bp_p']:.3f},R={s['bp_r']:.3f}) bnd={s['bnd_f1']:.4f} "
        f"iv={s['iv_f1']:.4f} tx={s['tx_f1']:.4f} ic={s['ic_f1']:.4f} "
        f"hit={s['ref_hits']}/{s['ref_genes']}(pred={s['pred_genes']}) emp_fp={s['emp_fp']}/{s['tot_emp']}"
    )


def _gsf_pred_fn(gsf_getter: Callable[[dict], str]):
    def _fn(r: dict):
        g = gsf_getter(r)
        p_cds, p_tx, p_ic, _ = S4.gsf_cds_structures(g, rb)
        groups = _gene_groups_from_gsf(g)
        return p_cds, p_tx, p_ic, groups, bool(g and g != rb.EMPTY)
    return _fn


def eval_arms_by_tier(recs_p: Path, base_recs_p: Optional[Path] = None, helixer_gff: Optional[Path] = None):
    rows = [json.loads(l) for l in open(recs_p)]
    base_rows = {int(r["rn"]): r for r in map(json.loads, open(base_recs_p))} if (base_recs_p and base_recs_p.is_file()) else None
    hel_map = load_helixer_cds_structures(helixer_gff) if (helixer_gff and helixer_gff.is_file()) else None

    def merge_ev_dn(ev_gsf: str, dn_gsf: str) -> str:
        if not ev_gsf or ev_gsf == rb.EMPTY:
            return dn_gsf if (dn_gsf and dn_gsf != rb.EMPTY) else rb.EMPTY
        if not dn_gsf or dn_gsf == rb.EMPTY:
            return ev_gsf
        ev_blocks = ev_gsf.split("<gene>")
        ev_spans = [(cds[0][0], min(a for _, a, _ in cds), max(b for _, _, b in cds))
                    for cds in (cds_list_from_gsf(b) for b in ev_blocks) if cds]
        kept = list(ev_blocks)
        for blk in dn_gsf.split("<gene>"):
            cds = cds_list_from_gsf(blk)
            if not cds:
                continue
            st, s0, e0 = cds[0][0], min(a for _, a, _ in cds), max(b for _, _, b in cds)
            if not any(est == st and not (e0 <= es or s0 >= ee) for est, es, ee in ev_spans):
                kept.append(blk)
        return "<gene>".join(kept) if kept else rb.EMPTY

    tiers = [("all", rows)] + [(f"tier_{L}", [r for r in rows if int(r["window_len"]) == L])
                               for L in sorted({int(r["window_len"]) for r in rows})]
    modes = ["de_novo"] + (["evidence_on", "ev_plus_dn"] if "evidence_on" in rows[0] else [])
    print(f"\n=== Detailed Multi-Tier Arm Summary ({recs_p.parent.name}, n={len(rows)}) ===")

    def get_gsf(r: dict, arm: str) -> str:
        if arm == "de_novo":
            return r["de_novo"].get("gsf_v2s", "") if r["de_novo"].get("status") == "non-empty-valid" else rb.EMPTY
        if arm == "evidence_on":
            return r["evidence_on"].get("gsf_v2s", "") if r["evidence_on"].get("status") == "non-empty-valid" else rb.EMPTY
        return merge_ev_dn(get_gsf(r, "evidence_on"), get_gsf(r, "de_novo"))

    for tname, trows in tiers:
        print(f"  [{tname} n={len(trows)}]")
        for arm in modes:
            sc = score_rows_detailed(trows, _gsf_pred_fn(lambda r, a=arm: get_gsf(r, a)))
            gate_str = ""
            if base_rows is not None and arm in ("de_novo", "evidence_on"):
                brows = [base_rows[int(r["rn"])] for r in trows if int(r["rn"]) in base_rows]
                if len(brows) == len(trows) and tname == "all":
                    ball = score_rows_detailed(rows, _gsf_pred_fn(lambda r, a=arm: get_gsf(base_rows[int(r["rn"])], a)))
                    rows_129 = [r for r in rows if int(r["window_len"]) == 129024]
                    c129 = score_rows_detailed(rows_129, _gsf_pred_fn(lambda r, a=arm: get_gsf(r, a))) if rows_129 else None
                    b129 = score_rows_detailed(rows_129, _gsf_pred_fn(lambda r, a=arm: get_gsf(base_rows[int(r["rn"])], a))) if rows_129 else None
                    ok, rs = check_prereg_gate(sc, ball, c129, b129)
                    gate_str = f" | PREREG={'PASS' if ok else 'FAIL(' + '; '.join(rs) + ')'}"
            print(f"    {arm:12s} | {_fmt_score(sc)}{gate_str}")
        if hel_map is not None:
            def _hel_fn(r: dict):
                tup = hel_map.get(r["locus_id"])
                if tup is None:
                    return set(), set(), set(), [], False
                c_s, tx_s, ic_s, grps = tup
                return c_s, tx_s, ic_s, grps, bool(grps)
            hsc = score_rows_detailed(trows, _hel_fn)
            print(f"    {'helixer':12s} | {_fmt_score(hsc)}")


def eval_ev_plus_dn(recs_p: Path):
    rows = [json.loads(l) for l in open(recs_p)]
    if "evidence_on" not in rows[0]:
        return
    eval_arms_by_tier(recs_p)


def sweep_seg_gate(dev_recs_p: Path, base_recs_p: Optional[Path] = None):
    rows = [json.loads(l) for l in open(dev_recs_p)]
    rows_129 = [r for r in rows if int(r["window_len"]) == 129024]
    print(f"\n=== Track A-2 seg_logits Gate Sweep on {dev_recs_p.parent.name} (n={len(rows)}) ===")
    for mode in ("de_novo", "evidence_on"):
        if mode not in rows[0]:
            continue
        print(f"  -- Mode: {mode} --")
        base_all = score_rows_detailed(
            rows,
            _gsf_pred_fn(lambda r, m=mode: r[m].get("gsf_v2s", "") if r[m].get("status") == "non-empty-valid" else rb.EMPTY),
        )
        base_129 = score_rows_detailed(
            rows_129,
            _gsf_pred_fn(lambda r, m=mode: r[m].get("gsf_v2s", "") if r[m].get("status") == "non-empty-valid" else rb.EMPTY),
        ) if rows_129 else None
        for thr in (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40):
            def _filt(r: dict, m=mode, t=thr) -> str:
                gsf_raw = r[m].get("gsf_v2s", "") if r[m].get("status") == "non-empty-valid" else ""
                return filter_gsf_by_gene_feats(gsf_raw, r[m].get("gene_feats", []), min_p_cds_same=t)
            sc = score_rows_detailed(rows, _gsf_pred_fn(_filt))
            sc_129 = score_rows_detailed(rows_129, _gsf_pred_fn(_filt)) if rows_129 else None
            ok, rs = check_prereg_gate(sc, base_all, sc_129, base_129) if thr > 0.0 else (True, [])
            tag = "" if thr == 0.0 else f" | PREREG={'PASS' if ok else 'FAIL(' + '; '.join(rs) + ')'}"
            print(f"    thr_cds_same>={thr:.2f} | {_fmt_score(sc)}{tag}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fwd", required=True)
    ap.add_argument("--rc", default=None)
    ap.add_argument("--compare-baseline", default=None, help="Baseline fwd records.jsonl for pre-reg gate comparison")
    ap.add_argument("--helixer-gff", default=None, help="Helixer GFF3 matching locus_id headers")
    args = ap.parse_args()
    base_p = Path(args.compare_baseline) if args.compare_baseline else None
    hel_p = Path(args.helixer_gff) if args.helixer_gff else None
    sweep_seg_gate(Path(args.fwd), base_recs_p=base_p)
    eval_arms_by_tier(Path(args.fwd), base_recs_p=base_p, helixer_gff=hel_p)
    if args.rc and Path(args.rc).is_file():
        paired_rc_diagnostic(Path(args.fwd), Path(args.rc))
