#!/usr/bin/env python3
"""Zero-GPU pre-flight & checkpoint-comparison diagnostic for Step 3 Track B on Clean Dev & Chr4.

Reuses cached FWD+RC dense logits (`dev_ens_cache`) and chromosome GFF3 predictions to quantify:
  1. `dev (N=102)` `de_novo` vs `evidence_on` exact/hit/miss stratified by length, exon count, tier, and evidence subgroup.
  2. Per-stratum dense `bnd_logits 800/Mb` recall and `seg_logits` `P(IG)`/`P(CDS)` distributions on Exact vs Missed genes.
  3. Non-Ref FP & empty-window FP breakdown across `ev:with_chains` vs `ev:tracks_only` (isolating `evidence_tracks`).
  4. Zero-GPU `DagConfig` short-gene & background-weight sensitivity probes (`min_cds_bp`, `max_p_ig`, `debias_seg_alpha`).
  5. Whole-chromosome (`Chr4`) `dag_de_novo`, `dag_evidence_on`, and `Helixer` exact recovery stratified by length/exons.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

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
import step2_dag_decoder as SD  # noqa: E402

STRATA_ORDER = (
    "len_lt180",
    "len_180_299",
    "len_lt300",
    "len_300_999",
    "len_ge1000",
    "ex_1",
    "ex_2_9",
    "ex_10plus",
    "tier_30720",
    "tier_61440",
    "tier_129024",
    "ev_with_chains",
    "ev_tracks_only",
)


def gene_strata_tags(cds_bp: int, n_exons: int, window_len: Optional[int] = None, ev_grp: Optional[str] = None) -> List[str]:
    """Return canonical length, exon-count, tier, and evidence strata tags for one Ref gene."""
    tags: List[str] = []
    if cds_bp < 180:
        tags.extend(("len_lt180", "len_lt300"))
    elif cds_bp < 300:
        tags.extend(("len_180_299", "len_lt300"))
    elif cds_bp < 1000:
        tags.append("len_300_999")
    else:
        tags.append("len_ge1000")

    if n_exons <= 1:
        tags.append("ex_1")
    elif n_exons <= 9:
        tags.append("ex_2_9")
    else:
        tags.append("ex_10plus")

    if window_len is not None:
        tags.append(f"tier_{int(window_len)}")
    if ev_grp:
        tags.append(f"ev_{ev_grp}")
    return tags


def window_ev_group(row: Mapping[str, Any]) -> str:
    """Classify a bundle window into `with_chains`, `tracks_only`, or `no_evidence`."""
    if int(row.get("n_chains", 0)) > 0:
        return "with_chains"
    if int(row.get("tracks_nonzero_bp", 0)) > 0:
        return "tracks_only"
    return "no_evidence"


def _top_bnd_peaks_by_window(
    rows: Sequence[Mapping[str, Any]], cache_dir: Path, k_per_mb: int = 800, nms_r: int = 3
) -> List[Dict[str, List[Tuple[int, str]]]]:
    """Extract global top-`k_per_mb` prior-debiased `bnd_logits` role peaks across windows."""
    total_mb = sum(len(r["sequence"]) for r in rows) / 1e6
    k_tot = max(1, int(round(k_per_mb * total_mb)))
    log_w_bnd = np.log(np.asarray(DB.W_BND_WEIGHTS, dtype=np.float32))[None, :]
    pools: Dict[str, List[Tuple[float, int, int, str]]] = {rl: [] for rl in DB.ROLES}

    for wi, r in enumerate(rows):
        rn = int(r["rn"])
        with np.load(cache_dir / f"rn_{rn}.npz") as arr:
            bl = arr["bnd_logits"].astype(np.float32) - log_w_bnd
        bl -= bl.max(axis=1, keepdims=True)
        lp = bl - np.log(np.exp(bl).sum(axis=1, keepdims=True))
        cap = max(50, int(math.ceil(k_per_mb * 1.5 * bl.shape[0] / 1e6)))
        for rl in DB.ROLES:
            cand_all = []
            for st in ("+", "-"):
                col_s = lp[:, DB.ROLE_TO_IDX[(st, rl)]]
                mask = DB.extract_local_maxima_1d(col_s, nms_r)
                idxs = np.flatnonzero(mask)
                if len(idxs) > cap:
                    idxs = idxs[np.argpartition(col_s[idxs], -cap)[-cap:]]
                for pi in idxs:
                    cand_all.append((float(col_s[pi]), wi, int(pi), st))
            cand_all.sort(reverse=True)
            pools[rl].extend(cand_all[:cap])

    by_win: List[Dict[str, List[Tuple[int, str]]]] = [{rl: [] for rl in DB.ROLES} for _ in rows]
    for rl in DB.ROLES:
        for _, wi, pi, st in sorted(pools[rl], reverse=True)[:k_tot]:
            by_win[wi][rl].append((pi, st))
    return by_win


def _role_boundaries_for_ivs(st: str, ivs: Sequence[Tuple[int, int]]) -> Dict[str, set]:
    ordered = sorted(ivs) if st == "+" else list(reversed(sorted(ivs)))
    out: Dict[str, set] = {rl: set() for rl in DB.ROLES}
    n_c = len(ordered)
    for i, (a, b) in enumerate(ordered):
        pa, pb = (a, b) if st == "+" else (b, a)
        out["start" if i == 0 else "acceptor"].add((pa, st))
        out["stop" if i == n_c - 1 else "donor"].add((pb, st))
    return out


def _count_tx_strata_hits(
    gsf: str, ref_txs: Sequence[Tuple[str, Sequence[Tuple[int, int]]]]
) -> Tuple[int, int, int]:
    """Count exact matches among `<300bp`, `1-exon`, and `10+-exon` reference transcripts in one window."""
    pset = {(st, tuple(ivs)) for st, ivs in DB.extract_tx_cds_list(gsf)}
    s_ex = ex1_ex = ex10_ex = 0
    for rst, rivs in ref_txs:
        if (rst, tuple(rivs)) not in pset:
            continue
        if sum(b - a for a, b in rivs) < 300:
            s_ex += 1
        if len(rivs) == 1:
            ex1_ex += 1
        elif len(rivs) >= 10:
            ex10_ex += 1
    return s_ex, ex1_ex, ex10_ex


def audit_dev_preflight(
    cache_root: Path,
    dev_jsonl: Path,
    cfg: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run stratified length/exon/tier/evidence audit, dense feature profiling, and DAG sensitivity sweeps on dev."""
    with open(dev_jsonl, encoding="utf-8") as fh:
        rows = [json.loads(ln) for ln in fh if ln.strip()]
    cfg_map = SD.resolve_mode_configs(cfg)
    ref_txs_by_win = [DB.extract_tx_cds_list(r["gff"]) for r in rows]

    short_n = sum(1 for rtxs in ref_txs_by_win for _, rivs in rtxs if sum(b - a for a, b in rivs) < 300)
    ex1_n = sum(1 for rtxs in ref_txs_by_win for _, rivs in rtxs if len(rivs) == 1)
    ex10_n = sum(1 for rtxs in ref_txs_by_win for _, rivs in rtxs if len(rivs) >= 10)

    out: Dict[str, Any] = {"n_windows": len(rows), "modes": {}, "counterfactuals": []}
    cached_arrays: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    locked_cf_scores: Dict[str, Dict[str, Any]] = {}

    for mode in ("de_novo", "evidence_on"):
        mdir = cache_root / mode
        mode_cfg = cfg_map[mode]
        peaks_800 = _top_bnd_peaks_by_window(rows, mdir, k_per_mb=800, nms_r=3)

        strata_acc: Dict[str, Dict[str, Any]] = collections.defaultdict(
            lambda: {
                "n_ref": 0, "exact": 0, "hit": 0, "missed": 0,
                "exact_p_ig": [], "missed_p_ig": [], "exact_p_cds": [], "missed_p_cds": [],
                "bnd_tp": collections.Counter(), "bnd_rf": collections.Counter(),
            }
        )
        fp_by_ev: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        fp_stats: Dict[str, Dict[str, List[float]]] = collections.defaultdict(lambda: collections.defaultdict(list))
        cached_arrays[mode] = []
        dec_rows = []
        s_tot = e1_tot = e10_tot = 0

        for wi, r in enumerate(rows):
            rn = int(r["rn"])
            seq = r["sequence"]
            L = len(seq)
            ev_g = window_ev_group(r)
            wlen = int(r.get("window_len", L))
            with np.load(mdir / f"rn_{rn}.npz") as npz:
                sl = npz["seg_logits"][:L].astype(np.float32)
                bl = npz["bnd_logits"][: L + 1].astype(np.float32)
            cached_arrays[mode].append((sl, bl))

            gsf, gf = SD.decode_window_dag(seq, sl, bl, mode_cfg)
            dec_rows.append({"rn": rn, "locus_id": r["locus_id"], "gff": r["gff"], "gsf": gsf})
            ds, d1, d10 = _count_tx_strata_hits(gsf, ref_txs_by_win[wi])
            s_tot += ds
            e1_tot += d1
            e10_tot += d10

            preds = DB.extract_tx_cds_list(gsf)
            pred_set = {(st, tuple(ivs)) for st, ivs in preds}
            ref_set = {(rst, tuple(rivs)) for rst, rivs in ref_txs_by_win[wi]}

            sl_n = sl - sl.max(axis=1, keepdims=True)
            seg_p = np.exp(sl_n)
            seg_p /= seg_p.sum(axis=1, keepdims=True)

            is_empty_win = r["gff"] == rb.EMPTY
            for gi, (pst, pivs) in enumerate(preds):
                ginfo = gf[gi] if gi < len(gf) else {}
                p_ig = float(ginfo.get("p_ig", 0.0))
                p_cds = float(ginfo.get("p_cds_same", 0.0))
                gsc = float(ginfo.get("gain_sc", 0.0))
                if (pst, tuple(pivs)) in ref_set:
                    cat = "exact_tp"
                elif any(rst == pst and b > ra and a < rb0 for rst, rivs in ref_txs_by_win[wi] for a, b in pivs for ra, rb0 in rivs):
                    cat = "inexact_ref"
                elif is_empty_win:
                    cat = "empty_fp"
                else:
                    cat = "nonref_fp"
                fp_by_ev[ev_g][cat] += 1
                fp_stats[cat]["p_ig"].append(p_ig)
                fp_stats[cat]["p_cds"].append(p_cds)
                fp_stats[cat]["gain_sc"].append(gsc)

            for rst, rivs in ref_txs_by_win[wi]:
                cds_bp = sum(b - a for a, b in rivs)
                n_ex = len(rivs)
                is_exact = (rst, tuple(rivs)) in pred_set
                is_hit = is_exact or any(
                    pst == rst and pb > ra and pa < rb0 for pst, pivs in preds for pa, pb in pivs for ra, rb0 in rivs
                )
                clipped = [np.arange(max(0, a), min(L, b), dtype=np.int64) for a, b in rivs if min(L, b) > max(0, a)]
                p_ig_ref = p_cds_ref = None
                if clipped:
                    cds_idx = np.concatenate(clipped)
                    same_cols = [5, 6, 7] if rst == "+" else [8, 9, 10]
                    p_ig_ref = float(seg_p[cds_idx, 0].mean())
                    p_cds_ref = float(seg_p[cds_idx][:, same_cols].sum(axis=1).mean())
                r_bnds = _role_boundaries_for_ivs(rst, rivs)

                for tag in gene_strata_tags(cds_bp, n_ex, window_len=wlen, ev_grp=ev_g):
                    acc = strata_acc[tag]
                    acc["n_ref"] += 1
                    if is_exact:
                        acc["exact"] += 1
                        if p_ig_ref is not None:
                            acc["exact_p_ig"].append(p_ig_ref)
                            acc["exact_p_cds"].append(p_cds_ref)
                    elif not is_hit:
                        acc["missed"] += 1
                        if p_ig_ref is not None:
                            acc["missed_p_ig"].append(p_ig_ref)
                            acc["missed_p_cds"].append(p_cds_ref)
                    if is_hit:
                        acc["hit"] += 1
                    for rl in DB.ROLES:
                        if r_bnds[rl]:
                            tp, _, rf = DB.match_role_recall(r_bnds[rl], peaks_800[wi][rl], tol=0)
                            acc["bnd_tp"][rl] += tp
                            acc["bnd_rf"][rl] += rf

        sc_locked = AN.score_rows_detailed(dec_rows, AN._gsf_pred_fn(lambda x: x["gsf"]))
        sc_locked["short_lt300_exact"] = f"{s_tot}/{short_n}"
        sc_locked["ex1_exact"] = f"{e1_tot}/{ex1_n}"
        sc_locked["ex10_exact"] = f"{e10_tot}/{ex10_n}"
        locked_cf_scores[mode] = sc_locked

        strata_summary: Dict[str, Any] = {}
        for tag in STRATA_ORDER:
            acc = strata_acc.get(tag)
            if not acc or acc["n_ref"] == 0:
                continue
            n_r = acc["n_ref"]
            strata_summary[tag] = {
                "n_ref": n_r,
                "exact": acc["exact"],
                "exact_rate": round(acc["exact"] / n_r, 4),
                "hit": acc["hit"],
                "hit_rate": round(acc["hit"] / n_r, 4),
                "missed": acc["missed"],
                "miss_rate": round(acc["missed"] / n_r, 4),
                "med_p_ig_exact": round(statistics.median(acc["exact_p_ig"]), 4) if acc["exact_p_ig"] else None,
                "med_p_ig_missed": round(statistics.median(acc["missed_p_ig"]), 4) if acc["missed_p_ig"] else None,
                "med_p_cds_exact": round(statistics.median(acc["exact_p_cds"]), 4) if acc["exact_p_cds"] else None,
                "med_p_cds_missed": round(statistics.median(acc["missed_p_cds"]), 4) if acc["missed_p_cds"] else None,
                "bnd800_0bp": {
                    rl: round(acc["bnd_tp"][rl] / max(1, acc["bnd_rf"][rl]), 4)
                    if acc["bnd_rf"][rl] > 0 else None
                    for rl in DB.ROLES
                },
            }

        out["modes"][mode] = {
            "strata": strata_summary,
            "pred_breakdown_by_ev": {k: dict(v) for k, v in sorted(fp_by_ev.items())},
            "pred_med_features": {
                cat: {f: round(statistics.median(vals), 4) for f, vals in d.items() if vals}
                for cat, d in sorted(fp_stats.items())
            },
        }

    out["counterfactuals"].append({"label": "locked_candc", "modes": locked_cf_scores})
    probes = (
        (
            "short_floor_60_90",
            {m: dataclasses.replace(c, min_cds_bp=60, min_multi_exon_cds_bp=90) for m, c in cfg_map.items()},
        ),
        (
            "low_open_18_short",
            {m: dataclasses.replace(c, gene_open_pen=18.0, min_cds_bp=60, min_multi_exon_cds_bp=90) for m, c in cfg_map.items()},
        ),
        (
            "strict_bg_a40_ig15",
            {m: dataclasses.replace(c, debias_seg_alpha=0.40, max_p_ig=0.15) for m, c in cfg_map.items()},
        ),
        (
            "high_debias_a70_pen25",
            {m: dataclasses.replace(c, debias_seg_alpha=0.70, gene_open_pen=25.0) for m, c in cfg_map.items()},
        ),
    )
    for label, p_cfg in probes:
        p_res: Dict[str, Any] = {"label": label, "modes": {}}
        for mode in ("de_novo", "evidence_on"):
            dec_rows = []
            s_tot = e1_tot = e10_tot = 0
            for wi, r in enumerate(rows):
                sl, bl = cached_arrays[mode][wi]
                gsf, _ = SD.decode_window_dag(r["sequence"], sl, bl, p_cfg[mode])
                dec_rows.append({"rn": int(r["rn"]), "locus_id": r["locus_id"], "gff": r["gff"], "gsf": gsf})
                ds, d1, d10 = _count_tx_strata_hits(gsf, ref_txs_by_win[wi])
                s_tot += ds
                e1_tot += d1
                e10_tot += d10
            sc = AN.score_rows_detailed(dec_rows, AN._gsf_pred_fn(lambda x: x["gsf"]))
            sc["short_lt300_exact"] = f"{s_tot}/{short_n}"
            sc["ex1_exact"] = f"{e1_tot}/{ex1_n}"
            sc["ex10_exact"] = f"{e10_tot}/{ex10_n}"
            p_res["modes"][mode] = sc
        out["counterfactuals"].append(p_res)
    return out


def audit_chrom_stratification(
    ref_cds_gff: Path, arm_gffs: Mapping[str, Path], chrom: str = "Chr4"
) -> Dict[str, Any]:
    """Stratify whole-chromosome Ref gene exact/hit/missed rates by CDS length & exon count."""
    ref_tx, mrna2g = EO.parse_gff3_txs(ref_cds_gff, chrom)
    by_gid: Dict[str, Dict[str, Any]] = {}
    for tid, ivs in ref_tx.items():
        gid = mrna2g.get(tid, tid)
        st = ivs[0][2]
        cds_s = tuple(sorted((a, b) for a, b, _ in ivs))
        rec = by_gid.setdefault(gid, {"strand": st, "txs": []})
        rec["txs"].append(cds_s)
    for rec in by_gid.values():
        rec["cds_bp"] = max(sum(b - a for a, b in t) for t in rec["txs"])
        rec["n_exons"] = max(len(t) for t in rec["txs"])

    arms_out: Dict[str, Any] = {}
    for arm, gp in arm_gffs.items():
        if not gp.is_file():
            continue
        ptx, _ = EO.parse_gff3_txs(gp, chrom)
        pred_set = set()
        preds_by_st: Dict[str, List[Tuple[Tuple[Tuple[int, int], ...], int, int]]] = collections.defaultdict(list)
        for ivs in ptx.values():
            st = ivs[0][2]
            cds_s = tuple(sorted((a, b) for a, b, _ in ivs))
            pred_set.add((st, cds_s))
            preds_by_st[st].append((cds_s, cds_s[0][0], cds_s[-1][1]))

        acc: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: {"n": 0, "exact": 0, "hit": 0, "missed": 0})
        for rec in by_gid.values():
            rst = rec["strand"]
            txs = rec["txs"]
            is_exact = any((rst, t) in pred_set for t in txs)
            r0, r1 = min(a for t in txs for a, _ in t), max(b for t in txs for _, b in t)
            is_hit = is_exact or any(
                p1 > r0 and p0 < r1 and any(b > ra and a < rb0 for a, b in pivs for t in txs for ra, rb0 in t)
                for pivs, p0, p1 in preds_by_st.get(rst, ())
            )
            for tag in gene_strata_tags(rec["cds_bp"], rec["n_exons"]):
                acc[tag]["n"] += 1
                acc[tag]["exact"] += int(is_exact)
                acc[tag]["hit"] += int(is_hit)
                acc[tag]["missed"] += int(not is_hit)

        arms_out[arm] = {
            k: {
                **v,
                "exact_pct": round(100.0 * v["exact"] / max(1, v["n"]), 1),
                "miss_pct": round(100.0 * v["missed"] / max(1, v["n"]), 1),
            }
            for k, v in acc.items()
            if v["n"] > 0
        }
    return {"chrom": chrom, "n_ref_genes": len(by_gid), "arms": arms_out}


def format_markdown(dev_rep: Dict[str, Any], chr4_rep: Optional[Dict[str, Any]]) -> str:
    """Format compact Markdown summary of Track B pre-flight diagnostics."""
    lines = ["# Track B Zero-GPU Pre-Flight Decomposition (`Ep4 + Step 2 DAG FWD+RC CandC`)", ""]
    for mode in ("de_novo", "evidence_on"):
        mres = dev_rep["modes"][mode]
        lines.append(f"## Clean `dev (N={dev_rep['n_windows']})` — `{mode}`")
        lines.append("| Stratum | Ref | Exact (%) | Hit | Miss | `med P(IG)` (Exact/Miss) | `med P(CDS)` (Exact/Miss) | `bnd800 0bp` `st/sp/don/acc` |")
        lines.append("|---|---:|---:|---:|---:|---|---|---|")
        for tag, s in mres["strata"].items():
            b = s["bnd800_0bp"]
            b_str = "/".join(f"{b[r]:.3f}" if b[r] is not None else "—" for r in DB.ROLES)
            ig_s = f"{s['med_p_ig_exact']} / {s['med_p_ig_missed']}"
            cd_s = f"{s['med_p_cds_exact']} / {s['med_p_cds_missed']}"
            lines.append(
                f"| `{tag}` | `{s['n_ref']}` | `{s['exact']}` (`{100.0*s['exact_rate']:.1f}%`) | `{s['hit']}` | `{s['missed']}` | `{ig_s}` | `{cd_s}` | `{b_str}` |"
            )
        lines.append("")
        lines.append(f"- Prediction breakdown (`{mode}`): `{json.dumps(mres['pred_breakdown_by_ev'])}`")
        lines.append(f"- Median prediction features (`{mode}`): `{json.dumps(mres['pred_med_features'])}`")
        lines.append("")

    lines.append("## Clean `dev` Zero-GPU `DagConfig` Short-Gene & Background Probes")
    lines.append("| Probe | Mode | `bp_f1` (`P/R`) | `tx_f1` | `ic_f1` | Hits (`Pred`) | `<empty> FP` | `<300bp` Exact | `1-ex` Exact | `10+ex` Exact |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for p in dev_rep["counterfactuals"]:
        for mode in ("de_novo", "evidence_on"):
            sc = p["modes"][mode]
            lines.append(
                f"| `{p['label']}` | `{mode}` | `{sc['bp_f1']:.4f}` (`{sc['bp_p']:.3f}/{sc['bp_r']:.3f}`) | "
                f"`{sc['tx_f1']:.4f}` | `{sc['ic_f1']:.4f}` | `{sc['ref_hits']}/{sc['ref_genes']}` (`{sc['pred_genes']}`) | "
                f"`{sc['emp_fp']}/{sc['tot_emp']}` | `{sc['short_lt300_exact']}` | `{sc['ex1_exact']}` | `{sc['ex10_exact']}` |"
            )
    lines.append("")

    if chr4_rep and chr4_rep.get("arms"):
        lines.append(f"## Whole `{chr4_rep['chrom']}` (`{chr4_rep['n_ref_genes']:,}` Ref Genes) Length & Exon Stratification")
        lines.append("| Arm | Stratum | Ref | Exact (%) | Hit | Missed (%) |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for arm, smap in chr4_rep["arms"].items():
            for tag in STRATA_ORDER:
                if tag in smap:
                    v = smap[tag]
                    lines.append(f"| `{arm}` | `{tag}` | `{v['n']}` | `{v['exact']}` (`{v['exact_pct']:.1f}%`) | `{v['hit']}` | `{v['missed']}` (`{v['miss_pct']:.1f}%`) |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-cache-root", default="/home/pgl/scratch1/wyim/wp5_decode/a2/dev_rc_seggate_20261205/out/ep4_3727029_20261209/dev_ens_cache")
    ap.add_argument("--dev-jsonl", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step4_eval_bundles/clean_eval_20261205/dev_multitier_t1clean_ev.jsonl")
    ap.add_argument("--chr4-ref-gff", default="/home/pgl/scratch1/wyim/wp5_decode/a2/dev_rc_seggate_20261205/out/ep4_3727029_20261209/chr4_oof_rc/ref.cds_only.gff3")
    ap.add_argument("--chr4-dn-gff", default="/home/pgl/scratch1/wyim/wp5_decode/a2/dev_rc_seggate_20261205/out/ep4_3727029_20261209/chr4_oof_rc/dag_de_novo/pred.cds_only.gff3")
    ap.add_argument("--chr4-ev-gff", default="/home/pgl/scratch1/wyim/wp5_decode/a2/dev_rc_seggate_20261205/out/ep4_3727029_20261209/chr4_oof_rc/dag_evidence_on/pred.cds_only.gff3")
    ap.add_argument("--helixer-chr4-gff", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step4_step3_v2_20261204/whole_genome/helixer_subset.cds_only.gff3")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_rep = audit_dev_preflight(Path(args.dev_cache_root), Path(args.dev_jsonl))
    chr4_rep = audit_chrom_stratification(
        Path(args.chr4_ref_gff),
        {
            "dag_de_novo": Path(args.chr4_dn_gff),
            "dag_evidence_on": Path(args.chr4_ev_gff),
            "helixer": Path(args.helixer_chr4_gff),
        },
        chrom="Chr4",
    ) if Path(args.chr4_ref_gff).is_file() else None

    full = {"dev": dev_rep, "chr4": chr4_rep}
    (out_dir / "trackb_preflight_diag.json").write_text(json.dumps(full, indent=1) + "\n")
    md_txt = format_markdown(dev_rep, chr4_rep)
    (out_dir / "trackb_preflight_diag.md").write_text(md_txt)
    print(md_txt, flush=True)


if __name__ == "__main__":
    main()
