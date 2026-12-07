#!/usr/bin/env python3
"""Stage-by-stage boundary/ORF/fusion audit on clean dev (N=102) & Chr4 EV B2 bridge-intron prototype.

Part 1 (--run-dev):
  Compares role-wise exact / +-3bp / +-50bp boundary recall across:
    1) bnd_logits (prior-debiased, fixed K/Mb budgets with NMS radius=3 and raw=0)
    2) gsf_raw (pre-v2s decoder output from saved records.jsonl)
    3) gsf_v2s (post-v2s output)
    4) seg>=0.50 filtered final output
  and measures transcript internal-stop (*) and multi-gene fusion rates for both DN and EV.
  Also caches float16 dense seg_logits + bnd_logits on dev windows for rapid Step 2 DAG prototyping.

Part 2 (--run-chr4):
  Scores every intron in Chr4 EV_B2_seg050 using seg_logits + bnd_logits (one 604-tile GPU pass),
  measures separation between bridge introns (fusing >=2 Ref genes) and true Ref introns,
  and benchmarks unsupervised seg/ORF fusion splitting + terminal stop/ATG recovery (full Chr4 + unseen test block).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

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
STEP25_DIR = NOTES_ROOT / "step25_gate_20261202" / "scripts"
if not STEP25_DIR.is_dir():
    STEP25_DIR = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/step25_gate_20261202/scripts")

os.environ.setdefault("S4_DIR", str(S4_DIR))
os.environ.setdefault("V2S_DIR", str(V2S_DIR))
for p in (HERE, S4_DIR, V2S_DIR, STEP25_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import analyze_dev_rc_seggate as AN  # noqa: E402
import eval_dev_rc_seggate as ED  # noqa: E402
import refine_boundaries as rb  # noqa: E402
import step4_core as S4  # noqa: E402
import step4_proteome_eval as P4P  # noqa: E402

ROLES = ("start", "stop", "donor", "acceptor")
ROLE_TO_IDX = {
    ("+", "start"): 1,
    ("+", "stop"): 2,
    ("+", "donor"): 3,
    ("+", "acceptor"): 4,
    ("-", "start"): 5,
    ("-", "stop"): 6,
    ("-", "donor"): 7,
    ("-", "acceptor"): 8,
}
W_BND_WEIGHTS = (0.05, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0)
STOP_CODONS = frozenset(("TAA", "TAG", "TGA"))


def translate_seq_5to3(dna: str) -> str:
    """Translate 5'->3' CDS sequence (phase 0) to amino acids keeping internal/terminal stops as '*'."""
    n = (len(dna) // 3) * 3
    if n < 3:
        return ""
    up = dna[:n].upper()
    return "".join(P4P.CODON_TABLE.get(up[i : i + 3], "X") for i in range(0, n, 3))


def extract_tx_cds_list(gsf: str) -> List[Tuple[str, List[Tuple[int, int]]]]:
    """Parse GSF string into list of (strand, sorted_genomic_CDS_intervals) per transcript."""
    if not gsf or gsf == rb.EMPTY:
        return []
    out: List[Tuple[str, List[Tuple[int, int]]]] = []
    for _, feats, plans in rb.parse_gsf(gsf):
        for pl in plans:
            ivs = []
            strands = set()
            for n in pl:
                if n in feats and re.sub(r"\d+$", "", n) == "CDS":
                    a0, b0, st = feats[n]
                    if int(b0) > int(a0):
                        ivs.append((int(a0), int(b0)))
                        strands.add(st)
            if ivs and len(strands) == 1:
                out.append((next(iter(strands)), sorted(set(ivs))))
    return out


def extract_role_boundaries_from_gsf(gsf: str) -> Dict[str, set]:
    """Extract unique (pos, strand) tuples per coding boundary role from GSF string."""
    by_role: Dict[str, set] = {r: set() for r in ROLES}
    for st, cds_sorted in extract_tx_cds_list(gsf):
        ordered = cds_sorted if st == "+" else list(reversed(cds_sorted))
        n_c = len(ordered)
        for i, (a, b) in enumerate(ordered):
            pa, pb = (a, b) if st == "+" else (b, a)
            by_role["start" if i == 0 else "acceptor"].add((pa, st))
            by_role["stop" if i == n_c - 1 else "donor"].add((pb, st))
    return by_role


def check_tx_internal_stop(seq: str, st: str, cds_sorted: Sequence[Tuple[int, int]]) -> bool:
    """Return True if concatenated CDS (5'->3' phase 0) contains a premature internal stop codon."""
    ordered = cds_sorted if st == "+" else list(reversed(cds_sorted))
    parts = [seq[a:b] if st == "+" else P4P._revcomp(seq[a:b]) for a, b in ordered]
    prot = translate_seq_5to3("".join(parts))
    return bool(prot) and ("*" in prot[:-1])


def count_window_orf_and_fusions(seq: str, ref_gsf: str, pred_gsf: str) -> Dict[str, int]:
    """Count transcripts, internal stops, and non-overlapping same-strand Ref gene fusions in one window."""
    ref_spans = []
    if ref_gsf and ref_gsf != rb.EMPTY:
        for _, feats, plans in rb.parse_gsf(ref_gsf):
            ivs = []
            sts = set()
            for pl in plans:
                for n in pl:
                    if n in feats and re.sub(r"\d+$", "", n) == "CDS":
                        a0, b0, st = feats[n]
                        ivs.append((int(a0), int(b0)))
                        sts.add(st)
            if ivs and len(sts) == 1:
                ivs_s = sorted(set(ivs))
                ref_spans.append((next(iter(sts)), ivs_s[0][0], ivs_s[-1][1], ivs_s))

    txs = extract_tx_cds_list(pred_gsf)
    n_int_stop = 0
    n_fused = 0
    for st, cds_s in txs:
        if check_tx_internal_stop(seq, st, cds_s):
            n_int_stop += 1
        pa, pb = cds_s[0][0], cds_s[-1][1]
        hits = []
        for rst, r0, r1, rivs in ref_spans:
            if rst != st or r1 <= pa or r0 >= pb:
                continue
            if any(b > ra and a < rb_ for a, b in cds_s for ra, rb_ in rivs):
                hits.append((r0, r1))
        hits.sort()
        chain = []
        for h in hits:
            if not chain or h[0] >= chain[-1][1]:
                chain.append(h)
        if len(chain) >= 2:
            n_fused += 1
    return {"n_tx": len(txs), "n_int_stop": n_int_stop, "n_fused": n_fused}


def match_role_recall(
    ref_pts: Iterable[Tuple[int, str]],
    pred_pts: Iterable[Tuple[int, str]],
    tol: int = 0,
) -> Tuple[int, int, int]:
    """Count true positives (exact or within +-tol bp on matching strand) cleanly."""
    r_list = sorted(set(ref_pts))
    p_by_s: Dict[str, List[int]] = {"+": [], "-": []}
    for pos, st in set(pred_pts):
        p_by_s[st].append(pos)
    for st in p_by_s:
        p_by_s[st].sort()

    tp = 0
    if tol == 0:
        p_set = {(pos, st) for st, arr in p_by_s.items() for pos in arr}
        tp = sum(1 for pt in r_list if pt in p_set)
    else:
        import bisect
        for rpos, rst in r_list:
            arr = p_by_s[rst]
            if not arr:
                continue
            idx = bisect.bisect_left(arr, rpos - tol)
            if idx < len(arr) and arr[idx] <= rpos + tol:
                tp += 1
    return tp, len({x for x in set(pred_pts)}), len(r_list)


def extract_local_maxima_1d(scores, radius: int):
    """Return boolean mask of positions that are local maxima within +-radius (left tie-break)."""
    import numpy as np
    if radius <= 0:
        return np.ones(len(scores), dtype=bool)
    n = len(scores)
    keep = np.ones(n, dtype=bool)
    for off in range(1, radius + 1):
        # Strictly higher than left neighbor if equal on tie, higher or equal vs right -> break ties left
        left = np.full(n, -np.inf, dtype=scores.dtype)
        right = np.full(n, -np.inf, dtype=scores.dtype)
        left[off:] = scores[:-off]
        right[:-off] = scores[off:]
        keep &= (scores > left) & (scores >= right)
    return keep


def run_dev_boundary_audit(args, out_dir: Path) -> Dict[str, Any]:
    """Run Stage 1 boundary/ORF/fusion stage separation on clean dev N=102 windows."""
    import numpy as np
    import torch
    import step4_pipeline as P4  # noqa: E402

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "dev_dense_cache"
    rows = [json.loads(ln) for ln in open(args.dev_jsonl) if ln.strip()]
    base_recs = {int(r["rn"]): r for r in map(json.loads, open(args.dev_base_records))}
    b2_recs = {int(r["rn"]): r for r in map(json.loads, open(args.dev_b2_records))}
    total_mb = sum(len(r["sequence"]) for r in rows) / 1e6

    # Encode or reuse float16 dense logits for DN and EV
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    if not os.environ.get("HF_HOME") and Path("/home/wyim/lsativa_rerun/HFmodels").is_dir():
        os.environ["HF_HOME"] = "/home/wyim/lsativa_rerun/HFmodels"

    model = ctx = ev_lk = None
    log_w_bnd_np = np.log(np.asarray(W_BND_WEIGHTS, dtype=np.float32))[None, :]

    def _ensure_model():
        nonlocal model, ctx, ev_lk
        if model is None:
            model, ctx = ED.setup_model_and_ctx(args)
            ev_lk = S4.EvidenceLookup(Path(args.dev_ev_npz)) if Path(args.dev_ev_npz).is_file() else None

    for mode in ("de_novo", "evidence_on"):
        is_dn = (mode == "de_novo")
        mdir = cache_dir / mode
        mdir.mkdir(parents=True, exist_ok=True)
        missing = [r for r in rows if not (mdir / f"rn_{int(r['rn'])}.npz").is_file()]
        if missing:
            _ensure_model()
            t0 = time.time()
            for idx, r in enumerate(missing):
                rn = int(r["rn"])
                L = len(r["sequence"])
                col, _ = P4.build_window_batch(
                    r["sequence"], rn, ev_lk, ctx["b6_dataset"], ctx["rt"], ctx["enc_tok"], is_denovo=is_dn
                )
                feats = P4.encode_window_features(model, col, is_dn, ctx["device"])
                sl = feats["seg_logits"][0, :L].float().cpu().numpy().astype(np.float16)
                bl = feats["bnd_logits"][0, : L + 1].float().cpu().numpy().astype(np.float16)
                del feats
                np.savez(mdir / f"rn_{rn}.npz", seg_logits=sl, bnd_logits=bl)
                if (idx + 1) % 25 == 0 or idx + 1 == len(missing):
                    torch.cuda.empty_cache()
                    print(f"  [dev dense cache {mode}: {idx+1}/{len(missing)} t={time.time()-t0:.1f}s]", flush=True)

    if ev_lk is not None:
        ev_lk.close()
    if model is not None:
        del model
        torch.cuda.empty_cache()

    # Collect per-role dense candidate pools and stage-by-stage GSF metrics
    budgets = [int(x) for x in args.budgets_per_mb.split(",") if x.strip()]
    summary: Dict[str, Any] = {"n_windows": len(rows), "total_mb": round(total_mb, 4), "modes": {}}

    ref_by_win = []
    for r in rows:
        ref_by_win.append((int(r["rn"]), r["sequence"], r["gff"], extract_role_boundaries_from_gsf(r["gff"])))

    for mode in ("de_novo", "evidence_on"):
        mdir = cache_dir / mode
        # Evaluate dense bnd_logits candidate pool per role across windows
        # Store (score, win_idx, pos, strand) per role for nms_radius=0 and nms_radius=3
        dense_res: Dict[str, Dict[str, Any]] = {}
        for nms_r in (0, 3):
            pools: Dict[str, List[Tuple[float, int, int, str]]] = {rl: [] for rl in ROLES}
            for wi, (rn, _, _, _) in enumerate(ref_by_win):
                arr = np.load(mdir / f"rn_{rn}.npz")
                bl = arr["bnd_logits"].astype(np.float32) - log_w_bnd_np
                # Exact debiased log posterior: log P(role=c | pos)
                bl -= bl.max(axis=1, keepdims=True)
                lse = np.log(np.exp(bl).sum(axis=1, keepdims=True))
                lp = bl - lse
                # Keep reasonable top candidates per window before global budget ranking (max(budgets)*2 per Mb)
                cap = max(50, int(math.ceil(max(budgets) * 1.5 * bl.shape[0] / 1e6)))
                for rl in ROLES:
                    cand_all = []
                    for st in ("+", "-"):
                        col_s = lp[:, ROLE_TO_IDX[(st, rl)]]
                        mask = extract_local_maxima_1d(col_s, nms_r)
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
                for rl in ROLES:
                    top_k = sorted(pools[rl], reverse=True)[:k_tot]
                    pred_by_w = collections.defaultdict(list)
                    for _, wi, pi, st in top_k:
                        pred_by_w[wi].append((pi, st))
                    m_res = {}
                    for tol in (0, 3, 50):
                        tp_s = pr_s = rf_s = 0
                        for wi, (_, _, _, ref_roles) in enumerate(ref_by_win):
                            tp, pr, rf = match_role_recall(ref_roles[rl], pred_by_w[wi], tol=tol)
                            tp_s += tp
                            pr_s += pr
                            rf_s += rf
                        m_res[f"tol_{tol}"] = {
                            "tp": tp_s, "pred": pr_s, "ref": rf_s,
                            "recall": round(tp_s / max(1, rf_s), 4),
                            "precision": round(tp_s / max(1, pr_s), 4),
                        }
                    role_metrics[rl] = m_res
                budget_table[f"{k_mb}_per_mb"] = role_metrics
            dense_res[f"nms_{nms_r}"] = budget_table

        # Stage comparison: raw -> v2s -> seg050 for both base (eos=0) and b2 (eos>=0.5)
        stages_out = {}
        for dec_lbl, recs_map in (("eos00", base_recs), ("eos05_b2", b2_recs)):
            for stage_lbl in ("gsf_raw", "gsf_v2s", "seg050"):
                role_acc = {rl: {tol: [0, 0, 0] for tol in (0, 3, 50)} for rl in ROLES}
                orf_acc = {"n_tx": 0, "n_int_stop": 0, "n_fused": 0}
                for wi, (rn, seq_w, ref_g, ref_roles) in enumerate(ref_by_win):
                    rec = recs_map[rn][mode]
                    valid = (rec.get("status") == "non-empty-valid")
                    if stage_lbl == "gsf_raw":
                        gsf = rec.get("gsf_raw", "") if valid else rb.EMPTY
                    elif stage_lbl == "gsf_v2s":
                        gsf = rec.get("gsf_v2s", "") if valid else rb.EMPTY
                    else:
                        raw_v2s = rec.get("gsf_v2s", "") if valid else ""
                        gsf = AN.filter_gsf_by_gene_feats(raw_v2s, rec.get("gene_feats", []), min_p_cds_same=0.50)

                    pred_roles = extract_role_boundaries_from_gsf(gsf)
                    for rl in ROLES:
                        for tol in (0, 3, 50):
                            tp, pr, rf = match_role_recall(ref_roles[rl], pred_roles[rl], tol=tol)
                            role_acc[rl][tol][0] += tp
                            role_acc[rl][tol][1] += pr
                            role_acc[rl][tol][2] += rf

                    oa = count_window_orf_and_fusions(seq_w, ref_g, gsf)
                    for k in orf_acc:
                        orf_acc[k] += oa[k]

                stages_out[f"{dec_lbl}_{stage_lbl}"] = {
                    "roles": {
                        rl: {
                            f"tol_{tol}": {
                                "tp": role_acc[rl][tol][0],
                                "pred": role_acc[rl][tol][1],
                                "pred_per_mb": round(role_acc[rl][tol][1] / total_mb, 2),
                                "ref": role_acc[rl][tol][2],
                                "recall": round(role_acc[rl][tol][0] / max(1, role_acc[rl][tol][2]), 4),
                                "precision": round(role_acc[rl][tol][0] / max(1, role_acc[rl][tol][1]), 4),
                            }
                            for tol in (0, 3, 50)
                        }
                        for rl in ROLES
                    },
                    "orf_and_fusions": orf_acc,
                }

        summary["modes"][mode] = {"dense_bnd_logits": dense_res, "decoder_stages": stages_out}

    (out_dir / "dev_boundary_stage_audit.json").write_text(json.dumps(summary, indent=1) + "\n")
    md = format_dev_audit_md(summary)
    (out_dir / "dev_boundary_stage_audit.md").write_text(md)
    print(md, flush=True)
    return summary


def format_dev_audit_md(summary: Dict[str, Any]) -> str:
    """Format concise human-readable role recall + ORF/fusion stage table for clean dev (N=102)."""
    lines = [
        f"# Stage 1: Clean Dev (N={summary['n_windows']}, {summary['total_mb']} Mb) Boundary & ORF/Fusion Stage Audit",
        "",
    ]
    for mode in ("de_novo", "evidence_on"):
        mobj = summary["modes"][mode]
        lines.extend([f"## Mode: `{mode}`", ""])
        lines.append("| Stage / Budget | `start` `±0/±3/±50` (pred/Mb) | `stop` `±0/±3/±50` | `donor` `±0/±3/±50` | `acceptor` `±0/±3/±50` | `tx` (internal `*`, fused) |")
        lines.append("|---|---|---|---|---|---|")
        for nms_key in ("nms_3", "nms_0"):
            for bk, rmap in mobj["dense_bnd_logits"][nms_key].items():
                parts = []
                for rl in ROLES:
                    d0, d3, d50 = rmap[rl]["tol_0"]["recall"], rmap[rl]["tol_3"]["recall"], rmap[rl]["tol_50"]["recall"]
                    s = f"{d0:.3f}/{d3:.3f}/{d50:.3f}"
                    if rl == "start":
                        s += f" ({rmap[rl]['tol_0']['pred']/summary['total_mb']:.0f})"
                    parts.append(s)
                lines.append(f"| `bnd ({nms_key}) {bk}` | " + " | ".join(parts) + " | — |")
        for sk, sobj in mobj["decoder_stages"].items():
            parts = []
            for rl in ROLES:
                rmap = sobj["roles"][rl]
                d0, d3, d50 = rmap["tol_0"]["recall"], rmap["tol_3"]["recall"], rmap["tol_50"]["recall"]
                s = f"{d0:.3f}/{d3:.3f}/{d50:.3f}"
                if rl == "start":
                    s += f" ({rmap['tol_0']['pred_per_mb']:.0f})"
                parts.append(s)
            oa = sobj["orf_and_fusions"]
            lines.append(f"| `{sk}` | " + " | ".join(parts) + f" | `{oa['n_tx']}` (`*={oa['n_int_stop']}`, `fused={oa['n_fused']}`) |")
        lines.append("")
    return "\n".join(lines)


def _split_and_recover_transcript_pair(
    seq: str,
    st: str,
    cds_s: List[Tuple[int, int]],
    split_idx: int,
    bnd_probs_deb: Optional[Any] = None,
    tile_ws: int = 0,
    max_scan_bp: int = 180,
) -> Optional[Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]]:
    """Split a single transcript at CDS gap split_idx (between cds_s[split_idx] and cds_s[split_idx+1]),
    and attempt local in-frame stop recovery on the 5' gene and in-frame ATG start recovery on the 3' gene.
    Coordinates in cds_s are 0-based genomic (ascending).
    """
    left_seg = [list(x) for x in cds_s[: split_idx + 1]]
    right_seg = [list(x) for x in cds_s[split_idx + 1 :]]
    if not left_seg or not right_seg:
        return None

    ia, ib = cds_s[split_idx][1], cds_s[split_idx + 1][0]
    if ib - ia < 6:
        return None

    if st == "+":
        # 5' half is left_seg; check coding frame at ia
        left_len = sum(b - a for a, b in left_seg)
        rem = left_len % 3
        need = (3 - rem) % 3  # extra bases needed after ia so codon ends mod 3 == 0? No: extend by need + 3*k
        # Actually left_len before adding ext: total (left_len + ext) divisible by 3 -> ext = need + 3*k
        # Wait: verify last partial codon spans across ia: start last codon at ia - (left_len % 3)!
        limit_stop = min(ib, ia + max_scan_bp)
        best_stop_end = None
        best_bnd_sc = -1.0
        cur_p = ia - rem
        while cur_p + 3 <= limit_stop:
            cod = seq[cur_p : cur_p + 3].upper()
            end_pos = cur_p + 3
            if cod in STOP_CODONS and end_pos >= ia:
                bnd_sc = 0.0
                if bnd_probs_deb is not None:
                    loc = end_pos - tile_ws
                    if 0 <= loc < bnd_probs_deb.shape[0]:
                        bnd_sc = float(bnd_probs_deb[loc, ROLE_TO_IDX[("+", "stop")]])
                if best_stop_end is None or bnd_sc > best_bnd_sc + 0.05:
                    best_stop_end = end_pos
                    best_bnd_sc = bnd_sc
                if bnd_sc <= 0.05:
                    # Earliest in-frame stop wins when dense score is silent
                    break
            cur_p += 3
        if best_stop_end is not None:
            left_seg[-1][1] = best_stop_end

        # Check right_seg (3' half on +): extend upstream from right_seg[0][0]=ib to nearest in-frame ATG (upstream up to max_scan_bp),
        # or if ATG already at ib, keep; search upstream in steps of 3 from ib (never crossing left_seg[-1][1])
        r_limit = max(left_seg[-1][1], ib - max_scan_bp)
        best_start = None
        if ib + 3 <= len(seq) and seq[ib : ib + 3].upper() == "ATG":
            best_start = ib
        else:
            best_sc = -1.0
            for back in range(0, ib - r_limit + 1, 3):
                cand = ib - back
                if cand + 3 > len(seq):
                    continue
                cod = seq[cand : cand + 3].upper()
                if cod in STOP_CODONS and cand < ib:
                    break  # hit upstream in-frame stop!
                if cod == "ATG":
                    bnd_sc = 0.0
                    if bnd_probs_deb is not None:
                        loc = cand - tile_ws
                        if 0 <= loc < bnd_probs_deb.shape[0]:
                            bnd_sc = float(bnd_probs_deb[loc, ROLE_TO_IDX[("+", "start")]])
                    if best_start is None or bnd_sc > best_sc + 0.05:
                        best_start = cand
                        best_sc = bnd_sc
                    if bnd_sc <= 0.05:
                        break
        if best_start is not None:
            right_seg[0][0] = best_start
    else:
        # '-' strand: 5' half is right_seg (genomic higher coords, transcript 5'->3' downward toward ib),
        # 3' half is left_seg (genomic lower coords, transcript starts near ia and moves down)
        right_len = sum(b - a for a, b in right_seg)
        rem = right_len % 3
        # Stop is downstream of right_seg in transcript direction = genomic <= ib (down toward ia)
        limit_stop = max(ia, ib - max_scan_bp)
        best_stop_start = None
        best_bnd_sc = -1.0
        # Last partial codon in 5'->3' ends at ib + rem (genomic) and extends 3 bases lower to cur_p - 3
        cur_high = ib + rem
        while cur_high - 3 >= limit_stop:
            cod = P4P._revcomp(seq[cur_high - 3 : cur_high]).upper()
            st_pos = cur_high - 3
            if cod in STOP_CODONS and st_pos <= ib:
                bnd_sc = 0.0
                if bnd_probs_deb is not None:
                    loc = st_pos - tile_ws
                    if 0 <= loc < bnd_probs_deb.shape[0]:
                        bnd_sc = float(bnd_probs_deb[loc, ROLE_TO_IDX[("-", "stop")]])
                if best_stop_start is None or bnd_sc > best_bnd_sc + 0.05:
                    best_stop_start = st_pos
                    best_bnd_sc = bnd_sc
                if bnd_sc <= 0.05:
                    break
            cur_high -= 3
        if best_stop_start is not None:
            right_seg[0][0] = best_stop_start

        # 3' half is left_seg: transcript starts at genomic upper coordinate ia (and might start upstream at higher coord <= right_seg[0][0])
        l_limit = min(right_seg[0][0], ia + max_scan_bp)
        best_start_end = None
        if ia - 3 >= 0 and P4P._revcomp(seq[ia - 3 : ia]).upper() == "ATG":
            best_start_end = ia
        else:
            best_sc = -1.0
            for fwd in range(0, l_limit - ia + 1, 3):
                cand_end = ia + fwd
                if cand_end - 3 < 0:
                    continue
                cod = P4P._revcomp(seq[cand_end - 3 : cand_end]).upper()
                if cod in STOP_CODONS and cand_end > ia:
                    break
                if cod == "ATG":
                    bnd_sc = 0.0
                    if bnd_probs_deb is not None:
                        loc = cand_end - tile_ws
                        if 0 <= loc < bnd_probs_deb.shape[0]:
                            bnd_sc = float(bnd_probs_deb[loc, ROLE_TO_IDX[("-", "start")]])
                    if best_start_end is None or bnd_sc > best_sc + 0.05:
                        best_start_end = cand_end
                        best_sc = bnd_sc
                    if bnd_sc <= 0.05:
                        break
        if best_start_end is not None:
            left_seg[-1][1] = best_start_end

    # Trim final CDS if still internal stop only when non-trivial? Return exact ordered genomic tuples
    return ([(int(a), int(b)) for a, b in left_seg], [(int(a), int(b)) for a, b in right_seg])


def run_chr4_bridge_audit(args, out_dir: Path) -> Dict[str, Any]:
    """Audit seg_logits/bnd_logits inside Chr4 EV B2 introns and benchmark seg/ORF fusion splitting."""
    import numpy as np
    import torch
    import step4_pipeline as P4  # noqa: E402

    out_dir.mkdir(parents=True, exist_ok=True)
    seq = S4.read_fasta(Path(args.fasta), chroms=[args.chrom])[args.chrom]
    clen = len(seq)
    tiles = S4.plan_tiles({args.chrom: clen}, tile_len=args.tile_len, stride=args.stride)
    ref_cds = Path(args.chr4_ref_cds)
    pred_cds = Path(args.chr4_pred_cds)
    ref_introns = set()
    ref_by_tx: Dict[str, List[Tuple[int, int, str]]] = collections.defaultdict(list)
    mrna2g_ref: Dict[str, str] = {}
    with open(ref_cds) as fh:
        for ln in fh:
            if not ln.strip() or ln.startswith("#"):
                continue
            c = ln.rstrip("\n").split("\t")
            if len(c) != 9 or c[0] != args.chrom:
                continue
            at = dict(p.split("=", 1) for p in c[8].split(";") if "=" in p)
            if c[2] == "mRNA":
                mrna2g_ref[at["ID"]] = at.get("Parent", at["ID"])
            elif c[2] == "CDS":
                ref_by_tx[at.get("Parent", "").split(",")[0]].append((int(c[3]) - 1, int(c[4]), c[6]))

    g_to_ivs: Dict[str, Tuple[str, List[Tuple[int, int]]]] = {}
    for tid, ivs in ref_by_tx.items():
        ivs_s = sorted((a, b) for a, b, _ in ivs)
        st = ivs[0][2]
        for i in range(len(ivs_s) - 1):
            ref_introns.add((st, ivs_s[i][1], ivs_s[i + 1][0]))
        gid = mrna2g_ref.get(tid, tid)
        if gid not in g_to_ivs:
            g_to_ivs[gid] = (st, [])
        g_to_ivs[gid][1].extend(ivs_s)
    ref_gene_spans = [
        (gid, st, min(a for a, _ in ivs), max(b for _, b in ivs), sorted(set(ivs)))
        for gid, (st, ivs) in g_to_ivs.items()
    ]

    pred_by_tx: Dict[str, List[Tuple[int, int, str]]] = collections.defaultdict(list)
    mrna2g_p: Dict[str, str] = {}
    with open(pred_cds) as fh:
        for ln in fh:
            if not ln.strip() or ln.startswith("#"):
                continue
            c = ln.rstrip("\n").split("\t")
            if len(c) != 9 or c[0] != args.chrom:
                continue
            at = dict(p.split("=", 1) for p in c[8].split(";") if "=" in p)
            if c[2] == "mRNA":
                mrna2g_p[at["ID"]] = at.get("Parent", at["ID"])
            elif c[2] == "CDS":
                pred_by_tx[at.get("Parent", "").split(",")[0]].append((int(c[3]) - 1, int(c[4]), c[6]))

    # Classify every predicted transcript and intron, map each tx midpoint to its optimal interior tile
    intron_records = []
    tx_to_tile = {}
    for tid, ivs in sorted(pred_by_tx.items()):
        cds_s = sorted((a, b) for a, b, _ in ivs)
        st = ivs[0][2]
        pa, pb = cds_s[0][0], cds_s[-1][1]
        mid_tx = (pa + pb) // 2
        best_ti = min(
            range(len(tiles)),
            key=lambda ti: (0 if tiles[ti]["start0"] <= pa and pb <= tiles[ti]["end0"] else 1, abs((tiles[ti]["start0"] + tiles[ti]["end0"]) // 2 - mid_tx)),
        )
        tx_to_tile[tid] = best_ti

        hits = []
        for rgid, rst, r0, r1, rivs in ref_gene_spans:
            if rst != st or r1 <= pa or r0 >= pb:
                continue
            if any(b > ra and a < rb_ for a, b in cds_s for ra, rb_ in rivs):
                hits.append((rgid, r0, r1))
        hits.sort(key=lambda x: (x[1], x[2]))
        chain = []
        for h in hits:
            if not chain or h[1] >= chain[-1][2]:
                chain.append(h)

        has_stop = check_tx_internal_stop(seq, st, cds_s)
        for ii in range(len(cds_s) - 1):
            ia, ib = cds_s[ii][1], cds_s[ii + 1][0]
            # Does this intron bridge consecutive non-overlapping ref genes in chain?
            is_bridge = any(chain[k][2] <= ib and chain[k + 1][1] >= ia for k in range(len(chain) - 1))
            if is_bridge:
                kind = "bridge_fused"
            elif (st, ia, ib) in ref_introns:
                kind = "ref_exact"
            else:
                kind = "other_nonref"
            mid_i = (ia + ib) // 2
            iti = best_ti if (tiles[best_ti]["start0"] <= ia and ib <= tiles[best_ti]["end0"]) else min(
                range(len(tiles)),
                key=lambda ti: (0 if tiles[ti]["start0"] <= ia and ib <= tiles[ti]["end0"] else 1, abs((tiles[ti]["start0"] + tiles[ti]["end0"]) // 2 - mid_i)),
            )
            intron_records.append({
                "tid": tid, "idx_in_tx": ii, "st": st, "ia": ia, "ib": ib,
                "kind": kind, "tx_has_stop": has_stop, "tile_idx": iti,
            })

    needed_tiles = collections.defaultdict(list)
    for ir in intron_records:
        needed_tiles[ir["tile_idx"]].append(ir)
    # Also map fused tx whose CDS span might need local bnd_probs even if needed_tiles covers them
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    if not os.environ.get("HF_HOME") and Path("/home/wyim/lsativa_rerun/HFmodels").is_dir():
        os.environ["HF_HOME"] = "/home/wyim/lsativa_rerun/HFmodels"

    model, ctx = ED.setup_model_and_ctx(args)
    ev_lk = S4.EvidenceLookup(Path(args.genome_ev))
    log_w_bnd = torch.log(torch.tensor(W_BND_WEIGHTS, dtype=torch.float32, device=ctx["device"]))[None, :]

    # Store scored intron dicts and run split prototype per tile
    split_tx_s1: Dict[str, List[Tuple[str, List[Tuple[int, int]]]]] = collections.defaultdict(list)
    split_tx_s2: Dict[str, List[Tuple[str, List[Tuple[int, int]]]]] = collections.defaultdict(list)
    split_tx_oracle: Dict[str, List[Tuple[str, List[Tuple[int, int]]]]] = collections.defaultdict(list)

    tile_tx_groups = collections.defaultdict(list)
    for ir in intron_records:
        tile_tx_groups[ir["tid"]].append(ir)

    # Index by best_ti for splitting pass
    txs_per_tile = collections.defaultdict(list)
    for tid, irs in tile_tx_groups.items():
        txs_per_tile[tx_to_tile[tid]].append((tid, irs))

    all_needed_tile_idxs = sorted(set(needed_tiles) | set(txs_per_tile))
    t0 = time.time()
    try:
        for k_ti, tidx in enumerate(all_needed_tile_idxs):
            tinfo = tiles[tidx]
            ws, we, ml = int(tinfo["start0"]), int(tinfo["end0"]), int(tinfo["model_len"])
            L_tile = we - ws
            ev_rn = ev_lk.resolve_tile_rn(tidx, args.chrom, ws, we)
            use_rn = ev_rn if ev_rn is not None else -(tidx + 1)

            col, _ = P4.build_window_batch(
                seq[ws:we], use_rn, ev_lk, ctx["b6_dataset"], ctx["rt"], ctx["enc_tok"],
                is_denovo=False, model_len=ml,
            )
            feats = P4.encode_window_features(model, col, False, ctx["device"])
            seg_p = torch.softmax(feats["seg_logits"][0, :L_tile].float(), dim=-1).cpu().numpy()
            bl_deb = feats["bnd_logits"][0, : L_tile + 1].float() - log_w_bnd
            bnd_p = torch.softmax(bl_deb, dim=-1).cpu().numpy()
            del feats

            for ir in needed_tiles[tidx]:
                a_loc = max(0, min(L_tile - 1, ir["ia"] - ws))
                b_loc = max(a_loc + 1, min(L_tile, ir["ib"] - ws))
                seg_sl = seg_p[a_loc:b_loc]
                in_col = 3 if ir["st"] == "+" else 4
                utr_col = 1 if ir["st"] == "+" else 2
                stop_col = ROLE_TO_IDX[(ir["st"], "stop")]
                start_col = ROLE_TO_IDX[(ir["st"], "start")]
                ir["p_intron_same"] = float(seg_sl[:, in_col].mean())
                ir["p_ig_mean"] = float(seg_sl[:, 0].mean())
                ir["p_ig_max"] = float(seg_sl[:, 0].max())
                ir["p_ig_utr_mean"] = float((seg_sl[:, 0] + seg_sl[:, 1] + seg_sl[:, 2]).mean())
                ir["p_cds_inside"] = float(seg_sl[:, 5:11].sum(axis=1).mean())
                p0, p1 = max(0, a_loc - 10), min(L_tile, b_loc + 10)
                ir["max_stop_p"] = float(bnd_p[p0 : p1 + 1, stop_col].max())
                ir["max_start_p"] = float(bnd_p[p0 : p1 + 1, start_col].max())

            # Note: use cached per-intron scores for transcripts assigned to tidx (even if intron was scored on same tile;
            # most share tidx anyway since max_tx_span < 61440, pass bnd_p for terminal scan)
            for tid, irs in txs_per_tile[tidx]:
                cds_s = sorted((a, b) for a, b, _ in pred_by_tx[tid])
                st = pred_by_tx[tid][0][2]
                has_stop = irs[0]["tx_has_stop"]
                # Find strongest candidate bridge index per rule
                # Ensure all irs already populated? Wait: tile ordering might visit another needed_tile later!
                # Store bnd_p slice only if needed? Even cleaner: collect irs on next CPU pass, except terminal scan!
                # Terminal scan is fast in Python if we only pass bnd_p for flagged introns: compute BOTH now if ir on same tile else None
                for ir in irs:
                    if "p_ig_utr_mean" not in ir:
                        a_loc = max(0, min(L_tile - 1, ir["ia"] - ws))
                        b_loc = max(a_loc + 1, min(L_tile, ir["ib"] - ws))
                        seg_sl = seg_p[a_loc:b_loc]
                        in_col = 3 if ir["st"] == "+" else 4
                        ir["p_intron_same"] = float(seg_sl[:, in_col].mean())
                        ir["p_ig_mean"] = float(seg_sl[:, 0].mean())
                        ir["p_ig_utr_mean"] = float((seg_sl[:, 0] + seg_sl[:, 1] + seg_sl[:, 2]).mean())
                # Choose best split under S1 (p_ig_utr_mean >= 0.35 or p_ig_mean >= 0.25) and S2 (has_stop & p_ig_utr_mean >= 0.15)
                cands_s1 = [ir for ir in irs if ir["p_ig_utr_mean"] >= 0.35 or ir["p_ig_mean"] >= 0.25]
                cands_s2 = [ir for ir in irs if ir["p_ig_utr_mean"] >= 0.35 or (has_stop and ir["p_ig_utr_mean"] >= 0.12)]
                cands_or = [ir for ir in irs if ir["kind"] == "bridge_fused"]
                for rule_dict, c_list in ((split_tx_s1, cands_s1), (split_tx_s2, cands_s2), (split_tx_oracle, cands_or)):
                    if not c_list:
                        rule_dict[tid] = [(st, cds_s)]
                    else:
                        best_ir = max(c_list, key=lambda x: x["p_ig_utr_mean"])
                        res_pair = _split_and_recover_transcript_pair(
                            seq, st, cds_s, best_ir["idx_in_tx"], bnd_probs_deb=bnd_p, tile_ws=ws
                        )
                        if res_pair is None:
                            rule_dict[tid] = [(st, cds_s)]
                        else:
                            rule_dict[tid] = [(st, res_pair[0]), (st, res_pair[1])]

            if (k_ti + 1) % 50 == 0 or k_ti + 1 == len(all_needed_tile_idxs):
                torch.cuda.empty_cache()
                print(f"  [Chr4 bridges GPU {k_ti+1}/{len(all_needed_tile_idxs)} t={time.time()-t0:.1f}s]", flush=True)
    finally:
        ev_lk.close()
        del model
        torch.cuda.empty_cache()

    # Summarize intron distributions across categories
    stats_by_kind = {}
    for kind in ("bridge_fused", "ref_exact", "other_nonref"):
        sub = [ir for ir in intron_records if ir["kind"] == kind]
        if not sub:
            continue
        def _q(key):
            arr = sorted(ir[key] for ir in sub)
            return {
                "p10": round(arr[int(0.1 * len(arr))], 4),
                "med": round(arr[len(arr) // 2], 4),
                "p90": round(arr[min(len(arr) - 1, int(0.9 * len(arr)))], 4),
                "mean": round(sum(arr) / len(arr), 4),
            }
        stats_by_kind[kind] = {
            "n": len(sub),
            "parent_tx_has_stop_frac": round(sum(1 for ir in sub if ir["tx_has_stop"]) / len(sub), 4),
            "p_intron_same": _q("p_intron_same"),
            "p_ig_mean": _q("p_ig_mean"),
            "p_ig_max": _q("p_ig_max"),
            "p_ig_utr_mean": _q("p_ig_utr_mean"),
            "max_stop_p": _q("max_stop_p"),
            "max_start_p": _q("max_start_p"),
            "frac_ig_utr_ge_035": round(sum(1 for ir in sub if ir["p_ig_utr_mean"] >= 0.35) / len(sub), 4),
            "frac_ig_ge_025": round(sum(1 for ir in sub if ir["p_ig_mean"] >= 0.25) / len(sub), 4),
        }

    # Write modified GFF3s and evaluate full Chr4 + unseen Chr4 test block [12386304..13418496)
    eval_arms = {}
    gffcmp_bin = S4.find_gffcompare()
    test_lo, test_hi = 12386304, 13418496
    ref_test_cds = out_dir / "ref_chr4_test_block.cds_only.gff3"
    test_mrnas = {tid for tid, ivs in ref_by_tx.items() if min(a for a, _, _ in ivs) >= test_lo and max(b for _, b, _ in ivs) <= test_hi}
    test_genes = {mrna2g_ref.get(tid, tid) for tid in test_mrnas}
    with open(ref_cds) as rfh, open(ref_test_cds, "w") as tf:
        tf.write("##gff-version 3\n")
        for ln in rfh:
            if not ln.strip() or ln.startswith("#"):
                continue
            c = ln.rstrip("\n").split("\t")
            at = dict(p.split("=", 1) for p in c[8].split(";") if "=" in p)
            ft = c[2]
            if ft == "gene" and at.get("ID") in test_genes:
                tf.write(ln)
            elif ft == "mRNA" and at.get("ID") in test_mrnas:
                tf.write(ln)
            elif ft == "CDS" and at.get("Parent", "").split(",")[0] in test_mrnas:
                tf.write(ln)

    def _build_and_score(lbl: str, tx_map: Dict[str, List[Tuple[str, List[Tuple[int, int]]]]]):
        cands = []
        gid_counter = 0
        for tid in sorted(pred_by_tx):
            parts = tx_map.get(tid) or [(pred_by_tx[tid][0][2], sorted((a, b) for a, b, _ in pred_by_tx[tid]))]
            for st_p, cds_p in parts:
                gid_counter += 1
                ordered = cds_p if st_p == "+" else list(reversed(cds_p))
                feats = []
                cum = 0
                for a, b in ordered:
                    ph = str((3 - (cum % 3)) % 3)
                    feats.append(("CDS", a, b, ph))
                    cum += (b - a)
                feats.sort(key=lambda x: (x[1], x[2]))
                cds_sig = tuple(sorted(cds_p))
                cands.append(
                    S4.GeneCandidate(
                        chrom=args.chrom, strand=st_p, start0=cds_sig[0][0], end0=cds_sig[-1][1],
                        cds_sig=cds_sig, utr_bp=0, is_interior=True, dist_center=0.0,
                        txs=[{"strand": st_p, "feats": feats, "cds_coords": cds_sig}],
                    )
                )
        arm_dir = out_dir / lbl
        out_gff = arm_dir / "pred.cds_only.gff3"
        n_g = S4.write_candidates_gff3(cands, out_gff, source=lbl, cds_only=True)
        sc = S4.score_whole_genome_cds(ref_cds, out_gff, chroms=[args.chrom])
        gcmp = S4.run_gffcompare(ref_cds, out_gff, arm_dir / "cmp", gffcmp_bin) if gffcmp_bin else {}
        # Count internal stops & fused ref genes on output
        _, out_tx_cds, _ = P4P._parse_gff3_gene_map(out_gff)
        # Parse 0-based cleanly
        fused_cnt = int_stop_cnt = exact_ref_genes = 0
        # exact ref gene structures
        ref_gene_tx_sets = collections.defaultdict(set)
        for tid_r, ivs_r in ref_by_tx.items():
            ref_gene_tx_sets[mrna2g_ref.get(tid_r, tid_r)].add((ivs_r[0][2], tuple(sorted((a, b) for a, b, _ in ivs_r))))
        pred_tx_set = set()
        # Test-block subset GFF
        test_out = arm_dir / "pred_test_block.cds_only.gff3"
        with open(test_out, "w") as tf:
            tf.write("##gff-version 3\n")
            for idx_c, gc_c in enumerate(cands, 1):
                st_c = gc_c.strand
                cds_c = sorted(gc_c.cds_sig)
                pred_tx_set.add((st_c, tuple(cds_c)))
                if check_tx_internal_stop(seq, st_c, cds_c):
                    int_stop_cnt += 1
                pa_c, pb_c = cds_c[0][0], cds_c[-1][1]
                hits_c = sorted((r0, r1) for _, rst, r0, r1, rivs in ref_gene_spans if rst == st_c and r1 > pa_c and r0 < pb_c and any(b > ra and a < rb_ for a, b in cds_c for ra, rb_ in rivs))
                chain_c = []
                for h_c in hits_c:
                    if not chain_c or h_c[0] >= chain_c[-1][1]:
                        chain_c.append(h_c)
                if len(chain_c) >= 2:
                    fused_cnt += 1
                if pa_c >= test_lo and pb_c <= test_hi:
                    tf.write(f"{args.chrom}\t{lbl}\tgene\t{pa_c+1}\t{pb_c}\t.\t{st_c}\t.\tID=g{idx_c}\n")
                    tf.write(f"{args.chrom}\t{lbl}\tmRNA\t{pa_c+1}\t{pb_c}\t.\t{st_c}\t.\tID=m{idx_c};Parent=g{idx_c}\n")
                    for _, a_c, b_c, ph_c in gc_c.txs[0]["feats"]:
                        tf.write(f"{args.chrom}\t{lbl}\tCDS\t{a_c+1}\t{b_c}\t.\t{st_c}\t{ph_c}\tParent=m{idx_c}\n")
        for _, txset in ref_gene_tx_sets.items():
            if txset & pred_tx_set:
                exact_ref_genes += 1
        sc_test = S4.score_whole_genome_cds(ref_test_cds, test_out, chroms=[args.chrom])
        return {
            "n_tx": len(cands), "n_fused_tx": fused_cnt, "n_int_stop_tx": int_stop_cnt,
            "exact_ref_genes": exact_ref_genes, "scores": sc, "gffcompare": gcmp.get("levels", {}),
            "test_block_scores": sc_test,
        }

    eval_arms["orig_tx_baseline"] = _build_and_score("orig_tx_baseline", {tid: [(pred_by_tx[tid][0][2], sorted((a, b) for a, b, _ in pred_by_tx[tid]))] for tid in pred_by_tx})
    eval_arms["split_seg_unsupervised_s1"] = _build_and_score("split_seg_unsupervised_s1", split_tx_s1)
    eval_arms["split_seg_plus_orf_s2"] = _build_and_score("split_seg_plus_orf_s2", split_tx_s2)
    eval_arms["split_oracle_bridges_ceiling"] = _build_and_score("split_oracle_bridges_ceiling", split_tx_oracle)

    out_obj = {"intron_stats_by_kind": stats_by_kind, "split_prototype_results": eval_arms}
    (out_dir / "chr4_bridge_audit.json").write_text(json.dumps(out_obj, indent=1) + "\n")
    md_lines = [
        "# Chr4 EV_B2_seg050 Bridge-Intron `seg/bnd` Audit & Fusion Split Prototype",
        "",
        "## 1. Intron `seg_logits` & `bnd_logits` Separation",
        "| Category | N | Parent tx has `*` | `P(INTRON same)` (p10/med/p90) | `P(IG)` med (mean) | `P(IG+UTR)` (p10/med/p90) | `P(IG+UTR)>=0.35` | `max P(stop)` med | `max P(start)` med |",
        "|---|---:|---:|---|---:|---|---:|---:|---:|",
    ]
    for kind, st in stats_by_kind.items():
        pi = st["p_intron_same"]
        pu = st["p_ig_utr_mean"]
        md_lines.append(
            f"| `{kind}` | `{st['n']}` | `{st['parent_tx_has_stop_frac']:.3f}` | "
            f"`{pi['p10']:.3f} / {pi['med']:.3f} / {pi['p90']:.3f}` | `{st['p_ig_mean']['med']:.3f}` (`{st['p_ig_mean']['mean']:.3f}`) | "
            f"`{pu['p10']:.3f} / {pu['med']:.3f} / {pu['p90']:.3f}` | `{st['frac_ig_utr_ge_035']:.3f}` | "
            f"`{st['max_stop_p']['med']:.3f}` | `{st['max_start_p']['med']:.3f}` |"
        )
    md_lines.extend(["", "## 2. Fusion-Splitting + Local Terminal Stop/ATG Recovery Prototype (`Chr4` + Unseen `test` 1-Mb Block)", "",
                     "| Arm | Tx | Fused tx | Int `*` tx | Exact Ref genes | `cds_bp_f1` | `iv_f1` | `tx_f1` | `ic_f1` | Unseen `1-Mb` `tx_f1` / `cds_bp_f1` |",
                     "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"])
    for lbl, r in eval_arms.items():
        sc, ts = r["scores"], r["test_block_scores"]
        md_lines.append(
            f"| `{lbl}` | `{r['n_tx']}` | `{r['n_fused_tx']}` | `{r['n_int_stop_tx']}` | **`{r['exact_ref_genes']}`** | "
            f"`{sc['cds_bp_f1']:.4f}` | `{sc['interval_f1']:.4f}` | **`{sc['cds_tx_exact']:.4f}`** | **`{sc['intron_chain_exact']:.4f}`** | "
            f"`{ts['cds_tx_exact']:.4f}` / `{ts['cds_bp_f1']:.4f}` |"
        )
    md = "\n".join(md_lines) + "\n"
    (out_dir / "chr4_bridge_audit.md").write_text(md)
    print(md, flush=True)
    return out_obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step3_biptr_v2_20261202/best_valid.pt")
    ap.add_argument("--base-v2-ckpt", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step25_gate_20261202/runs_v2/step25v2_best_dev.pt")
    ap.add_argument("--e22-safetensors", default="/home/pgl/scratch1/wyim/wp5_decode/a2/ckpt_e22/B6/epoch_22/model.safetensors")
    ap.add_argument("--config", default="/home/wyim/wp5/src_40c96b8/configs/b6_400m_win_v3.json")
    ap.add_argument("--repo-dir", default="/home/wyim/wp5/src_40c96b8")
    ap.add_argument("--v2s-dir", default=str(V2S_DIR))
    ap.add_argument("--step25-scripts-dir", default=str(STEP25_DIR))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--run-dev", action="store_true")
    ap.add_argument("--run-chr4", action="store_true")
    ap.add_argument("--dev-jsonl", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step4_eval_bundles/clean_eval_20261205/dev_multitier_t1clean_ev.jsonl")
    ap.add_argument("--dev-ev-npz", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step4_eval_bundles/clean_eval_20261205/dev_multitier_t1clean_ev.npz")
    ap.add_argument("--dev-base-records", default="/home/pgl/scratch1/wyim/wp5_decode/a2/dev_rc_seggate_20261205/out/dev_fwd/records.jsonl")
    ap.add_argument("--dev-b2-records", default="/home/pgl/scratch1/wyim/wp5_decode/a2/dev_rc_seggate_20261205/out/dev_fwd_b2_eos05/records.jsonl")
    ap.add_argument("--budgets-per-mb", default="50,100,200,400,800,1500")
    ap.add_argument("--fasta", default="/home/pgl/scratch1/wyim/transgenic_data/genomes_src/genomes/Athaliana_167_TAIR10.fa")
    ap.add_argument("--genome-ev", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step4_eval_bundles/ath_chr4_ev.npz")
    ap.add_argument("--chr4-ref-cds", default="/home/pgl/scratch1/wyim/wp5_decode/a2/dev_rc_seggate_20261205/out/chr4_seggate_20261207/ref.cds_only.gff3")
    ap.add_argument("--chr4-pred-cds", default="/home/pgl/scratch1/wyim/wp5_decode/a2/dev_rc_seggate_20261205/out/chr4_seggate_20261207/ev_b2_seg050/pred.cds_only.gff3")
    ap.add_argument("--chrom", default="Chr4")
    ap.add_argument("--tile-len", type=int, default=61440)
    ap.add_argument("--stride", type=int, default=30720)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.run_dev:
        run_dev_boundary_audit(args, out_dir / "dev_audit")
    if args.run_chr4:
        run_chr4_bridge_audit(args, out_dir / "chr4_bridges")
    print("DIAG_ALL_DONE", str(out_dir), flush=True)


if __name__ == "__main__":
    main()
