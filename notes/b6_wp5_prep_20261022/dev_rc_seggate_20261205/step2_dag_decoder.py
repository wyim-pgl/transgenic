#!/usr/bin/env python3
"""Step 2 Prototype: Phase-Exact Semi-Markov Boundary-DAG Decoder over cached seg_logits + bnd_logits.

Tests on unseen clean dev (N=102, non-Chr4) using ONLY the Epoch 2 model's cached dense 1-bp outputs
(zero retraining, zero ref peeking):
  1. Maps both strands (+ and revcomp -) into unified 5'->3' phase-aware coordinate frames.
  2. Extracts motif-filtered (ATG, TAA/TAG/TGA, GT/GC, AG) candidate boundary nodes ranked by prior-debiased bnd_logits.
  3. Precomputes O(1) prefix-sum seg_logits log-odds (CDS phases 0/1/2 and Intron vs background) and O(1)
     in-frame internal stop masks, plus split-codon stop checks across splice junctions.
  4. Solves exact dynamic programming over non-overlapping multi-exon genes per strand, outputs valid GSF,
     and benchmarks against autoregressive B2/base and Helixer on dev_multitier_t1clean_ev.
"""
from __future__ import annotations

import collections
import dataclasses
import heapq
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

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
for p in (HERE, S4_DIR, V2S_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _dag_cache_utils as CU  # noqa: E402
import analyze_dev_rc_seggate as AN  # noqa: E402
import diag_dev_boundaries_and_chr4_bridges as DG  # noqa: E402
import eval_dev_rc_seggate as ED  # noqa: E402
import refine_boundaries as rb  # noqa: E402
with CU.temporary_torch_stub_if_missing():
    import step4_proteome_eval as P4P  # noqa: E402

W_SEG_WEIGHTS = (0.25, 1.0, 1.0, 0.75, 0.75, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5)
W_BND_WEIGHTS = (0.05, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0)
LOG_W_SEG = np.log(np.asarray(W_SEG_WEIGHTS, dtype=np.float32))
LOG_W_BND = np.log(np.asarray(W_BND_WEIGHTS, dtype=np.float32))
STOP_CODONS = frozenset(("TAA", "TAG", "TGA"))


@dataclasses.dataclass
class DagConfig:
    debias_seg_alpha: float = 0.50
    debias_bnd_alpha: float = 0.0
    bnd_score_mode: str = "llr_bg"  # "llr_bg": (logit_role - logit_bg0) - offset; "log_prob": log_softmax
    bnd_llr_offset: float = 1.0
    w_seg: float = 0.06         # weight per 1-bp seg log-odds (calibrated with bnd LLR on dev)
    w_bnd: float = 2.0          # weight per boundary log-odds
    gc_donor_pen: float = 2.5   # penalty for GC vs GT donor
    gene_open_pen: float = 23.0 # minimum dense evidence needed to open a gene (suppresses empty/noise)
    intron_open_pen: float = 4.0
    cand_per_mb: int = 3500     # candidate budget per role per Mb (motif-filtered)
    min_exon: int = 3
    max_exon: int = 15000
    min_intron: int = 30
    max_intron: int = 25000
    min_cds_bp: int = 120
    min_multi_exon_cds_bp: int = 180
    min_p_cds_same: float = 0.55
    max_p_ig: float = 1.0
    resolve_opposite_strand_ov: float = 0.50


def default_dag_config(mode: str = "de_novo") -> DagConfig:
    """Return dev-locked (N=102) DagConfig preset for `de_novo` or `evidence_on`."""
    if mode == "de_novo":
        return DagConfig(cand_per_mb=3500, gene_open_pen=23.0, max_p_ig=0.25)
    if mode == "evidence_on":
        return DagConfig(
            debias_seg_alpha=0.60,
            cand_per_mb=1500,
            gene_open_pen=25.0,
            max_p_ig=0.25,
        )
    raise ValueError(f"Unsupported mode for default_dag_config: {mode}")


def resolve_mode_configs(
    cfg: Optional[Union[DagConfig, Dict[str, DagConfig]]] = None,
) -> Dict[str, DagConfig]:
    """Resolve optional single or per-mode DagConfig into {'de_novo': ..., 'evidence_on': ...}."""
    if cfg is None:
        return {m: default_dag_config(m) for m in ("de_novo", "evidence_on")}
    if isinstance(cfg, DagConfig):
        return {"de_novo": cfg, "evidence_on": cfg}
    return {
        "de_novo": cfg.get("de_novo", default_dag_config("de_novo")),
        "evidence_on": cfg.get("evidence_on", default_dag_config("evidence_on")),
    }


def _logsumexp_1d(arr: np.ndarray, axis: int = -1) -> np.ndarray:
    m = arr.max(axis=axis, keepdims=True)
    res = m + np.log(np.exp(arr - m).sum(axis=axis, keepdims=True))
    return np.squeeze(res, axis=axis)


def build_strand_view(
    seq: str,
    seg_logits: np.ndarray,
    bnd_logits: np.ndarray,
    strand: str,
    cfg: DagConfig,
) -> Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (dna_5to3, cds_adv[3, L], intron_adv[L], bnd_role_lp[L+1, 4], seg_probs_11_or_same[L]) in 5'->3' strand coords.

    bnd_role_lp columns: 0=start, 1=stop, 2=donor, 3=acceptor.
    """
    L = len(seq)
    sl = seg_logits[:L].astype(np.float32) - cfg.debias_seg_alpha * LOG_W_SEG[None, :]
    sl -= _logsumexp_1d(sl, axis=1)[:, None]
    bl = bnd_logits[: L + 1].astype(np.float32) - cfg.debias_bnd_alpha * LOG_W_BND[None, :]
    if cfg.bnd_score_mode == "llr_bg":
        bl = (bl - bl[:, 0:1]) - cfg.bnd_llr_offset
    elif cfg.bnd_score_mode == "log_prob":
        bl -= _logsumexp_1d(bl, axis=1)[:, None]
    else:
        raise ValueError(f"Unsupported bnd_score_mode: {cfg.bnd_score_mode}")

    if strand == "+":
        dna = seq.upper()
        bg_lp = _logsumexp_1d(sl[:, [0, 1, 2, 4, 8, 9, 10]], axis=1)
        cds_raw = np.stack([sl[:, 5], sl[:, 6], sl[:, 7]], axis=0)
        intron_raw = sl[:, 3]
        bnd_roles = bl[:, [1, 2, 3, 4]]
        seg_p_same_cds = np.exp(sl[:, [5, 6, 7]]).sum(axis=1)
    else:
        dna = P4P._revcomp(seq).upper()
        sl_r = sl[::-1]
        bl_r = bl[::-1]
        bg_lp = _logsumexp_1d(sl_r[:, [0, 1, 2, 3, 5, 6, 7]], axis=1)
        cds_raw = np.stack([sl_r[:, 8], sl_r[:, 9], sl_r[:, 10]], axis=0)
        intron_raw = sl_r[:, 4]
        bnd_roles = bl_r[:, [5, 6, 7, 8]]
        seg_p_same_cds = np.exp(sl_r[:, [8, 9, 10]]).sum(axis=1)

    cds_adv = cds_raw - bg_lp[None, :]
    intron_adv = intron_raw - bg_lp
    return dna, cds_adv, intron_adv, bnd_roles, seg_p_same_cds


@dataclasses.dataclass(frozen=True)
class StrandPath:
    """One possible gene at a stop, with and without the best preceding genes."""

    exons: Tuple[Tuple[int, int], ...]
    gain: float
    total: float
    rank: int


def _insert_frontier(frontier: List[Tuple[Any, ...]], cand: Tuple[Any, ...], k: int = 1) -> None:
    """Keep prefixes that may be in the top k for some terminal length requirement."""
    score, length = cand[:2]
    pos = 0
    better = 0
    for entry in frontier:
        if entry[0] < score or (entry[0] == score and entry[1] < length):
            break
        if entry[1] >= length:
            better += 1
            if better == k:
                return
        pos += 1
    frontier.insert(pos, cand)
    if len(frontier) <= k:
        return
    if k == 1:
        # The single-best frontier has strictly increasing lengths.
        while pos + 1 < len(frontier) and frontier[pos + 1][1] <= length:
            del frontier[pos + 1]
        return
    # A lower-scoring prefix is useful only if fewer than k better ones are as long.
    longest = [entry[1] for entry in frontier[:k]]
    heapq.heapify(longest)
    kept = k
    for entry in frontier[k:]:
        if entry[1] > longest[0]:
            heapq.heapreplace(longest, entry[1])
            frontier[kept] = entry
            kept += 1
    del frontier[kept:]


def _trace_exons(record):
    _, _, _, last_exon, from_start, acc_rec = record
    exons = [last_exon]
    while not from_start:
        _, _, don_rec, donor, _, _, _ = acc_rec
        _, _, from_start, acc_rec, exon_start, _, _, _ = don_rec
        exons.append((exon_start, donor))
    exons.reverse()
    return exons


def solve_strand_dag(
    dna: str,
    cds_adv: np.ndarray,       # [3, L]
    intron_adv: np.ndarray,    # [L]
    bnd_roles: np.ndarray,     # [L + 1, 4] (start, stop, donor, acceptor)
    cfg: DagConfig,
    *,
    top_k: int = 1,
    candidates: Optional[List[StrandPath]] = None,
) -> List[Tuple[float, List[Tuple[int, int]]]]:
    """Return the best nonoverlapping chain and optionally collect top-k paths per stop."""
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    L = len(dna)
    if L < cfg.min_cds_bp:
        return []
    min_len_req = max(cfg.min_cds_bp, cfg.min_multi_exon_cds_bp)

    # 1. Motif-filtered candidate boundary positions
    # Vectorized ASCII triplet/dimer checks via byte view
    arr = np.frombuffer(dna.encode("ascii"), dtype=np.uint8)
    A, C, G, T = ord("A"), ord("C"), ord("G"), ord("T")

    is_atg = np.zeros(L + 1, dtype=bool)
    is_atg[: L - 2] = (arr[:-2] == A) & (arr[1:-1] == T) & (arr[2:] == G)

    is_stop_cod = np.zeros(L, dtype=bool)
    is_stop_cod[: L - 2] = (
        ((arr[:-2] == T) & (arr[1:-1] == A) & (arr[2:] == A))
        | ((arr[:-2] == T) & (arr[1:-1] == A) & (arr[2:] == G))
        | ((arr[:-2] == T) & (arr[1:-1] == G) & (arr[2:] == A))
    )
    is_stop_end = np.zeros(L + 1, dtype=bool)
    is_stop_end[3:] = is_stop_cod[: L - 2]

    is_gt = np.zeros(L + 1, dtype=bool)
    is_gt[: L - 1] = (arr[:-1] == G) & (arr[1:] == T)
    is_gc = np.zeros(L + 1, dtype=bool)
    is_gc[: L - 1] = (arr[:-1] == G) & (arr[1:] == C)

    is_ag = np.zeros(L + 1, dtype=bool)
    is_ag[2:] = (arr[:-1] == A) & (arr[1:] == G)

    k_cap = max(24, int(round(cfg.cand_per_mb * (L / 1e6))))

    def _top_mask(mask: np.ndarray, scores: np.ndarray) -> np.ndarray:
        idx = np.flatnonzero(mask)
        if len(idx) > k_cap:
            idx = idx[np.argpartition(scores[idx], -k_cap)[-k_cap:]]
            idx.sort()
        return idx

    starts = _top_mask(is_atg, bnd_roles[:, 0])
    stops = _top_mask(is_stop_end, bnd_roles[:, 1])
    donor_scores = np.where(is_gc, bnd_roles[:, 2] - (cfg.gc_donor_pen / max(1e-6, cfg.w_bnd)), bnd_roles[:, 2])
    donors = _top_mask(is_gt | is_gc, donor_scores)
    acceptors = _top_mask(is_ag, bnd_roles[:, 3])

    if len(starts) == 0 or len(stops) == 0:
        return []

    # 2. Precompute O(1) prefix sums for frame-aligned CDS & Intron scores and frame-aligned stop counts!
    # For global frame g in {0, 1, 2}: base x has phase (x + g) % 3
    idx_pos = np.arange(L, dtype=np.int64)
    pref_cds = np.zeros((3, L + 1), dtype=np.float64)
    pref_stop = np.zeros((3, L + 1), dtype=np.int32)
    for g in range(3):
        ph_arr = (idx_pos + g) % 3
        val = cds_adv[ph_arr, idx_pos]
        pref_cds[g, 1:] = np.cumsum(val, dtype=np.float64)
        cod_hits = ((ph_arr == 0) & is_stop_cod).astype(np.int32)
        pref_stop[g, 1:] = np.cumsum(cod_hits, dtype=np.int32)

    pref_in = np.zeros(L + 1, dtype=np.float64)
    pref_in[1:] = np.cumsum(intron_adv, dtype=np.float64)

    # Node arrays sorted for fast DP
    # Open nodes: (pos, type 0=start 1=acceptor)
    # Wait: separate start transitions vs acceptor transitions cleanly
    # First: for each donor d, maintain best dp_donor[(d, g_d)] = (score, prev_ptr, start_pos_of_gene, cum_cds_bp)
    # Wait: faster event-sweep by position! Collect all event positions in sorted order.
    # For each exon edge (u -> v): u in starts or acceptors, v in donors or stops.
    # Notice: an acceptor ONLY becomes active after an earlier donor reaches it!
    # And we can pre-index valid exons from every open pos u? Even simpler & faster in sweep:
    # At u in starts: connect to future donors d in (u + min_exon .. u + max_exon) and future stops s in (u + min_cds_bp .. u + max_exon)!
    # Vectorize bisect ranges!
    import bisect

    starts_l = starts.tolist()
    stops_l = stops.tolist()
    donors_l = donors.tolist()
    acceptors_l = acceptors.tolist()

    # Best cumulative score of valid non-overlapping genes finished <= pos
    # Track completed gene hypotheses: (start_pos, end_pos, score, exons_list)
    # Maintain running best IG score up to current sweep coordinate using monotonic events (stop_pos, total_score, backptr)
    events: List[Tuple[int, int, int]] = []  # (pos, kind, local_idx) kind: 0=start, 1=acceptor, 2=donor, 3=stop
    for i, p in enumerate(starts_l):
        events.append((p, 0, i))
    for i, p in enumerate(acceptors_l):
        events.append((p, 1, i))
    for i, p in enumerate(donors_l):
        events.append((p, 2, i))
    for i, p in enumerate(stops_l):
        events.append((p, 3, i))
    # Sort so at identical pos: stop finishes before new start opens (kind 3 before 0? Wait: no zero-gap gene overlap, ok)
    events.sort(key=lambda x: (x[0], -x[1]))

    dp_donor: List[List[List[Tuple[Any, ...]]]] = [[[], [], []] for _ in range(len(donors_l))]
    dp_acc: List[List[List[Tuple[Any, ...]]]] = [[[], [], []] for _ in range(len(acceptors_l))]
    best_ig_score = 0.0
    best_ig_gene_idx = -1  # index into completed_genes
    completed_genes: List[Tuple[float, int, int, List[Tuple[int, int]]]] = []  # (total_score, prev_gene_idx, u0, exons)
    dp_stop = [[] for _ in stops_l]

    def offer_stop(index, record):
        choices = dp_stop[index]
        if len(choices) == top_k and record[0] <= choices[-1][0]:
            return
        i = len(choices)
        while i and record[0] > choices[i - 1][0]:
            i -= 1
        choices.insert(i, record)
        del choices[top_k:]
    # Entry in dp_donor[d_idx][g]: (score, eff_bp, is_start, prev_acc_rec, u_pos, gene_start, cum_bp, prev_g_idx)
    # Entry in dp_acc[a_idx][g_acc]: (score, eff_bp, prev_don_rec, d_pos, gene_start, cum_bp, prev_g_idx)
    # Entry in dp_stop[s_idx]: (total_score, prev_gene_idx, gene_start, exon_uv, is_start, acc_rec)

    for pos, kind, loc_i in events:
        if kind == 3:
            # STOP node reached: update best_ig if a valid gene finished here!
            choices = dp_stop[loc_i]
            if not choices:
                continue
            if candidates is not None:
                for rank, record in enumerate(choices, 1):
                    total, previous = record[:2]
                    prior = completed_genes[previous][0] if previous != -1 else 0.0
                    candidates.append(StrandPath(tuple(_trace_exons(record)), total - prior, total, rank))
            if choices[0][0] > best_ig_score:
                total_sc, prev_g, gene_u0 = choices[0][:3]
                exons = _trace_exons(choices[0])
                best_ig_gene_idx = len(completed_genes)
                completed_genes.append((total_sc, prev_g, gene_u0, exons))
                best_ig_score = total_sc

        elif kind == 0:
            # START node u = pos -> frame g = (-u) % 3
            u = pos
            g = (-u) % 3
            open_sc = best_ig_score + cfg.w_bnd * float(bnd_roles[u, 0]) - cfg.gene_open_pen
            prev_g_idx = best_ig_gene_idx

            # Transitions u -> DONOR d
            j0 = bisect.bisect_left(donors_l, u + cfg.min_exon)
            j1 = bisect.bisect_right(donors_l, min(L - 1, u + cfg.max_exon))
            b_cds_u = pref_cds[g, u]
            b_stp_u = pref_stop[g, u]
            for d_i in range(j0, j1):
                d = donors_l[d_i]
                # No internal stop up to d - 2 (since codon starting at <= d-3 completely lies inside [u, d))
                if pref_stop[g, max(u, d - 2)] != b_stp_u:
                    break  # Monotonic! Any donor past the first in-frame stop in [u, d) CANNOT be reached from u!
                ex_sc = cfg.w_seg * (pref_cds[g, d] - b_cds_u) + cfg.w_bnd * float(donor_scores[d])
                cand_sc = open_sc + ex_sc
                cum_bp = d - u
                eff_bp = min(cum_bp, min_len_req)
                _insert_frontier(
                    dp_donor[d_i][g],
                    (cand_sc, eff_bp, True, None, u, u, cum_bp, prev_g_idx),
                    top_k,
                )

            # Single-exon gene u -> STOP s ((s - u) % 3 == 0 and s - u >= min_cds_bp)
            s0 = bisect.bisect_left(stops_l, u + cfg.min_cds_bp)
            s1 = bisect.bisect_right(stops_l, min(L, u + cfg.max_exon))
            for s_i in range(s0, s1):
                s = stops_l[s_i]
                if (s - u) % 3 != 0:
                    continue
                if pref_stop[g, max(u, s - 5)] != b_stp_u:
                    break  # Monotonic internal stop!
                ex_sc = cfg.w_seg * (pref_cds[g, s] - b_cds_u) + cfg.w_bnd * float(bnd_roles[s, 1])
                tot_sc = open_sc + ex_sc
                offer_stop(s_i, (tot_sc, prev_g_idx, u, (u, s), True, None))

        elif kind == 2:
            # DONOR node d = pos -> transition to ACCEPTOR a in [d + min_intron, d + max_intron]
            d = pos
            d_i = loc_i
            a0 = bisect.bisect_left(acceptors_l, d + cfg.min_intron)
            a1 = bisect.bisect_right(acceptors_l, min(L - 1, d + cfg.max_intron))
            if a0 >= a1:
                continue
            b_in_d = pref_in[d]
            for g_d in range(3):
                don_frontier = dp_donor[d_i][g_d]
                if not don_frontier:
                    continue
                p_acc = (d + g_d) % 3  # 0=clean codon boundary, 1=1bp left from exon, 2=2bp left
                left_tail = dna[d - p_acc : d] if p_acc > 0 else ""
                need_r = 3 - p_acc if p_acc > 0 else 0
                valid_edges: List[Tuple[int, int, float]] = []
                for a_i in range(a0, a1):
                    a = acceptors_l[a_i]
                    if p_acc > 0:
                        if a + need_r > L:
                            continue
                        if (left_tail + dna[a : a + need_r]) in STOP_CODONS:
                            # Valid only if terminal stop is RIGHT at a + need_r, which makes an exon <3bp; skip split stops
                            continue
                    g_a = (p_acc - a) % 3
                    in_sc = cfg.w_seg * (pref_in[a] - b_in_d) + cfg.w_bnd * float(bnd_roles[a, 3]) - cfg.intron_open_pen
                    valid_edges.append((a_i, g_a, in_sc))
                if not valid_edges:
                    continue
                for don_rec in don_frontier:
                    d_sc, eff_bp, _, _, _, gene_u0, cum_bp, prev_g_idx = don_rec
                    for a_i, g_a, in_sc in valid_edges:
                        _insert_frontier(
                            dp_acc[a_i][g_a],
                            (d_sc + in_sc, eff_bp, don_rec, d, gene_u0, cum_bp, prev_g_idx),
                            top_k,
                        )

        elif kind == 1:
            # ACCEPTOR node a = pos -> transition to DONOR d or STOP s
            a = pos
            a_i = loc_i
            j0 = bisect.bisect_left(donors_l, a + cfg.min_exon)
            j1 = bisect.bisect_right(donors_l, min(L - 1, a + cfg.max_exon))
            s0 = bisect.bisect_left(stops_l, a + cfg.min_exon)
            s1 = bisect.bisect_right(stops_l, min(L, a + cfg.max_exon))
            for g_a in range(3):
                acc_frontier = dp_acc[a_i][g_a]
                if not acc_frontier:
                    continue
                b_cds_a = pref_cds[g_a, a]
                b_stp_a = pref_stop[g_a, a]

                # Internal exon a -> DONOR d
                if j0 < j1:
                    valid_don_edges: List[Tuple[int, int, float]] = []
                    for d_i in range(j0, j1):
                        d = donors_l[d_i]
                        if pref_stop[g_a, max(a, d - 2)] != b_stp_a:
                            break
                        ex_sc = cfg.w_seg * (pref_cds[g_a, d] - b_cds_a) + cfg.w_bnd * float(donor_scores[d])
                        valid_don_edges.append((d_i, d - a, ex_sc))
                    if valid_don_edges:
                        for acc_rec in acc_frontier:
                            a_sc, _, _, _, gene_u0, cum_bp, prev_g_idx = acc_rec
                            for d_i, ex_len, ex_sc in valid_don_edges:
                                new_cum = cum_bp + ex_len
                                new_eff = min(new_cum, min_len_req)
                                _insert_frontier(
                                    dp_donor[d_i][g_a],
                                    (a_sc + ex_sc, new_eff, False, acc_rec, a, gene_u0, new_cum, prev_g_idx),
                                    top_k,
                                )

                # Terminal exon a -> STOP s (multi-exon gene enforces min_len_req)
                for s_i in range(s0, s1):
                    s = stops_l[s_i]
                    # Check frame reaches 0 at stop s: phase at s is (s + g_a) % 3 == 0!
                    if (s + g_a) % 3 != 0:
                        continue
                    if pref_stop[g_a, max(a, s - 5)] != b_stp_a:
                        break
                    need_prev_bp = min_len_req - (s - a)
                    ex_sc = cfg.w_seg * (pref_cds[g_a, s] - b_cds_a) + cfg.w_bnd * float(bnd_roles[s, 1])
                    for acc_rec in acc_frontier:
                        if acc_rec[5] < need_prev_bp:
                            continue
                        tot_sc = acc_rec[0] + ex_sc
                        if len(dp_stop[s_i]) == top_k and tot_sc <= dp_stop[s_i][-1][0]:
                            break
                        offer_stop(s_i, (tot_sc, acc_rec[6], acc_rec[4], (a, s), False, acc_rec))

    # Backtrack winning chain of non-overlapping genes
    chain: List[Tuple[float, List[Tuple[int, int]]]] = []
    cur_g = best_ig_gene_idx
    while cur_g != -1:
        tot_sc, prev_g, _, exons = completed_genes[cur_g]
        # Gene's marginal gain over best IG prior = tot_sc - (completed_genes[prev_g][0] if prev_g != -1 else 0.0)
        prev_sc = completed_genes[prev_g][0] if prev_g != -1 else 0.0
        chain.append((tot_sc - prev_sc, exons))
        cur_g = prev_g
    chain.reverse()
    return chain


RawGene = Tuple[float, str, Tuple[Tuple[int, int], ...], float, float, int]


def filter_path(gain, exons, strand, seg_probs, cfg) -> Optional[RawGene]:
    """Apply the same per-gene acceptance criteria to winning and alternative paths."""
    if gain <= 0:
        return None
    length = len(seg_probs)
    genomic = tuple(exons) if strand == "+" else tuple((length - b, length - a) for a, b in reversed(exons))
    if len(genomic) > 1 and sum(b - a for a, b in genomic) < cfg.min_multi_exon_cds_bp:
        return None
    same_cols = [5, 6, 7] if strand == "+" else [8, 9, 10]
    idx = np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in genomic])
    p_cds = float(seg_probs[idx][:, same_cols].sum(axis=1).mean())
    p_ig = float(seg_probs[idx, 0].mean())
    if p_cds < cfg.min_p_cds_same or p_ig > cfg.max_p_ig:
        return None
    return gain, strand, genomic, p_cds, p_ig, int(len(idx))


def segment_probabilities(seg_logits):
    raw = seg_logits.astype(np.float32)
    return np.exp(raw - _logsumexp_1d(raw, axis=1)[:, None])


def decode_window_dag(
    seq: str,
    seg_logits: np.ndarray,
    bnd_logits: np.ndarray,
    cfg: DagConfig,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Decode both strands and return the selected GSF and gene features."""
    seg_probs = segment_probabilities(seg_logits[:len(seq)])
    raw_genes = []
    for strand in ("+", "-"):
        dna, cds, intron, bnd, _ = build_strand_view(seq, seg_logits, bnd_logits, strand, cfg)
        for gain, exons in solve_strand_dag(dna, cds, intron, bnd, cfg):
            gene = filter_path(gain, exons, strand, seg_probs, cfg)
            if gene is not None:
                raw_genes.append(gene)
    return render_genes(raw_genes, cfg)


def render_genes(raw_genes: List[RawGene], cfg: DagConfig) -> Tuple[str, List[Dict[str, Any]]]:
    """Resolve overlap and emit canonical GSF for the chosen strand paths."""
    # Resolve heavy opposite-strand CDS overlaps if any (> resolve_opposite_strand_ov)
    raw_genes.sort(key=lambda x: x[0], reverse=True)
    kept: List[RawGene] = []
    for cand in raw_genes:
        sc_c, st_c, ivs_c, p_c, _, _ = cand
        len_c = max(1, sum(b - a for a, b in ivs_c))
        conflict = False
        for _, st_k, ivs_k, _, _, _ in kept:
            if st_c == st_k:
                # Same strand: verify zero overlap
                if any(b > ak and a < bk for a, b in ivs_c for ak, bk in ivs_k):
                    conflict = True
                    break
            elif cfg.resolve_opposite_strand_ov < 1.0:
                ov = 0
                for a, b in ivs_c:
                    for ak, bk in ivs_k:
                        lo, hi = max(a, ak), min(b, bk)
                        if hi > lo:
                            ov += hi - lo
                if ov / float(len_c) >= cfg.resolve_opposite_strand_ov:
                    conflict = True
                    break
        if not conflict:
            kept.append(cand)

    if not kept:
        return rb.EMPTY, []

    kept.sort(key=lambda x: (x[2][0][0], x[2][-1][1], x[1]))
    blocks = []
    g_feats = []
    for gi, (gain_sc, st, ivs, p_cds, p_ig, cds_bp) in enumerate(kept):
        ordered = ivs if st == "+" else list(reversed(ivs))
        feat_entries: List[Tuple[int, int, str]] = []
        plan: List[str] = []
        cum = 0
        for ci, (a, b) in enumerate(ordered, 1):
            ph = ("A", "B", "C")[(3 - (cum % 3)) % 3]
            fname = f"CDS{ci}"
            feat_entries.append((a, b, f"{a}|{fname}|{b}|{st}|{ph}"))
            plan.append(fname)
            cum += (b - a)
        feat_entries.sort(key=lambda x: (x[0], x[1]))
        feats = [item for _, _, item in feat_entries]
        blocks.append(f"{';'.join(feats)}>{'|'.join(plan)}")
        g_feats.append({
            "gene_idx": gi,
            "strand": st,
            "start0": ivs[0][0],
            "end0": ivs[-1][1],
            "n_exons": len(ivs),
            "cds_bp": cds_bp,
            "p_cds_same": round(p_cds, 5),
            "p_ig": round(p_ig, 5),
            "gain_sc": round(float(gain_sc), 4),
        })
    return "<gene>".join(blocks), g_feats


def eval_dag_on_bundle(
    cache_root: Path,
    bundle_jsonl: Path,
    helixer_gff: Path,
    out_json: Path,
    cfg: Optional[Union[DagConfig, Dict[str, DagConfig]]] = None,
    benchmark_label: str = "Clean Dev",
    *,
    ranker=None,
) -> Dict[str, Any]:
    """Run Semi-Markov DAG decoder across cached windows (de_novo & evidence_on) and score vs Ref/Helixer."""
    cfg_by_mode = resolve_mode_configs(cfg)
    with open(bundle_jsonl, encoding="utf-8") as fh:
        rows = [json.loads(ln) for ln in fh if ln.strip()]
    hel_map = AN.load_helixer_cds_structures(helixer_gff) if helixer_gff.is_file() else None
    tiers = [("all", list(range(len(rows))))] + [
        (f"tier_{L}", [i for i, r in enumerate(rows) if int(r.get("window_len", len(r["sequence"]))) == L])
        for L in sorted({int(r.get("window_len", len(r["sequence"]))) for r in rows})
    ]

    report: Dict[str, Any] = {
        "config": {m: dataclasses.asdict(c) for m, c in cfg_by_mode.items()},
        "modes": {},
    }
    if ranker is not None:
        report["ranker_sha256"] = CU.json_sha256(ranker.to_dict())
        benchmark_label += " (ranked de novo)"
    lines = [f"# Step 2 Semi-Markov DAG Decoder Benchmark on {benchmark_label} (`N={len(rows)}`, `0` Retraining)", ""]
    for mode in ("de_novo", "evidence_on"):
        mode_cfg = cfg_by_mode[mode]
        decode = ranker.decode if ranker is not None and mode == "de_novo" else decode_window_dag
        mdir = cache_root / mode
        t0 = time.time()
        decoded_rows = []
        orf_tot = {"n_tx": 0, "n_int_stop": 0, "n_fused": 0}
        for r in rows:
            rn = int(r["rn"])
            with np.load(mdir / f"rn_{rn}.npz") as npz:
                gsf, gf = decode(r["sequence"], npz["seg_logits"], npz["bnd_logits"], mode_cfg)
            oa = DG.count_window_orf_and_fusions(r["sequence"], r["gff"], gsf)
            for k in orf_tot:
                orf_tot[k] += oa[k]
            decoded_rows.append({"rn": rn, "locus_id": r["locus_id"], "window_len": len(r["sequence"]), "gff": r["gff"], "gsf": gsf})
        dt = time.time() - t0
        lines.append(f"## Mode: `{mode}` (`dt={dt:.2f}s`, `tx={orf_tot['n_tx']}`, `internal_*={orf_tot['n_int_stop']}`, `fused={orf_tot['n_fused']}`)")
        lines.append("| Tier | `bp_f1` (`P/R`) | `bnd_f1` | `iv_f1` | `tx_f1` | `ic_f1` | Ref Hits (`Pred`) | `<empty> FP` |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        t_out = {}
        for tname, idxs in tiers:
            sub = [decoded_rows[i] for i in idxs]
            sc = AN.score_rows_detailed(sub, AN._gsf_pred_fn(lambda x: x["gsf"]))
            t_out[tname] = sc
            lines.append(
                f"| `{tname}` | `{sc['bp_f1']:.4f}` (`{sc['bp_p']:.3f}/{sc['bp_r']:.3f}`) | `{sc['bnd_f1']:.4f}` | "
                f"`{sc['iv_f1']:.4f}` | `{sc['tx_f1']:.4f}` | `{sc['ic_f1']:.4f}` | "
                f"`{sc['ref_hits']}/{sc['ref_genes']}` (`{sc['pred_genes']}`) | `{sc['emp_fp']}/{sc['tot_emp']}` |"
            )
        if hel_map is not None and mode == "de_novo":
            sub_all = [rows[i] for i in range(len(rows))]
            hsc = AN.score_rows_detailed(
                sub_all,
                lambda r: (hel_map[r["locus_id"]][0], hel_map[r["locus_id"]][1], hel_map[r["locus_id"]][2], hel_map[r["locus_id"]][3], bool(hel_map[r["locus_id"]][3]))
                if r["locus_id"] in hel_map else (set(), set(), set(), [], False),
            )
            t_out["helixer_all"] = hsc
            lines.append(
                f"| `helixer (all)` | `{hsc['bp_f1']:.4f}` (`{hsc['bp_p']:.3f}/{hsc['bp_r']:.3f}`) | `{hsc['bnd_f1']:.4f}` | "
                f"`{hsc['iv_f1']:.4f}` | `{hsc['tx_f1']:.4f}` | `{hsc['ic_f1']:.4f}` | "
                f"`{hsc['ref_hits']}/{hsc['ref_genes']}` (`{hsc['pred_genes']}`) | `{hsc['emp_fp']}/{hsc['tot_emp']}` |"
            )
        lines.append("")
        report["modes"][mode] = {"elapsed_sec": round(dt, 2), "orf_and_fusions": orf_tot, "tiers": t_out}

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=1) + "\n")
    md_path = out_json.with_suffix(".md")
    md_txt = "\n".join(lines) + "\n"
    md_path.write_text(md_txt)
    print(md_txt, flush=True)
    return report


def eval_dag_on_dev(
    cache_root: Path,
    dev_jsonl: Path,
    helixer_gff: Path,
    out_json: Path,
    cfg: Optional[Union[DagConfig, Dict[str, DagConfig]]] = None,
    benchmark_label: str = "Clean Dev",
    *,
    ranker=None,
) -> Dict[str, Any]:
    """Backwards-compatible alias for `eval_dag_on_bundle`."""
    return eval_dag_on_bundle(cache_root, dev_jsonl, helixer_gff, out_json, cfg=cfg, benchmark_label=benchmark_label, ranker=ranker)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", default="/home/pgl/scratch1/wyim/wp5_decode/a2/dev_rc_seggate_20261205/out/diag_20261207/dev_audit/dev_dense_cache")
    ap.add_argument("--dev-jsonl", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step4_eval_bundles/clean_eval_20261205/dev_multitier_t1clean_ev.jsonl")
    ap.add_argument("--helixer-gff", default="/home/pgl/scratch1/wyim/wp5_decode/a2/dev_rc_seggate_20261205/out/helixer_dev.gff3")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--debias-seg-alpha", type=float, default=0.50)
    ap.add_argument("--debias-bnd-alpha", type=float, default=0.0)
    ap.add_argument("--bnd-score-mode", default="llr_bg", choices=("llr_bg", "log_prob"))
    ap.add_argument("--bnd-llr-offset", type=float, default=1.0)
    ap.add_argument("--w-seg", type=float, default=0.06)
    ap.add_argument("--w-bnd", type=float, default=2.0)
    ap.add_argument("--gene-open-pen", type=float, default=23.0)
    ap.add_argument("--intron-open-pen", type=float, default=4.0)
    ap.add_argument("--min-cds-bp", type=int, default=120)
    ap.add_argument("--min-multi-exon-cds-bp", type=int, default=180)
    ap.add_argument("--min-p-cds-same", type=float, default=0.55)
    ap.add_argument("--max-p-ig", type=float, default=0.25)
    ap.add_argument("--cand-per-mb", type=int, default=3500)
    ap.add_argument("--ev-debias-seg-alpha", type=float, default=0.60)
    ap.add_argument("--ev-cand-per-mb", type=int, default=1500)
    ap.add_argument("--ev-gene-open-pen", type=float, default=25.0)
    ap.add_argument("--ev-max-p-ig", type=float, default=0.25)
    ap.add_argument("--shared-cfg", action="store_true", help="Apply identical base flags to both modes instead of EV-calibrated defaults")
    args = ap.parse_args()

    dn_cfg = DagConfig(
        debias_seg_alpha=args.debias_seg_alpha,
        debias_bnd_alpha=args.debias_bnd_alpha,
        bnd_score_mode=args.bnd_score_mode,
        bnd_llr_offset=args.bnd_llr_offset,
        w_seg=args.w_seg,
        w_bnd=args.w_bnd,
        gene_open_pen=args.gene_open_pen,
        intron_open_pen=args.intron_open_pen,
        min_cds_bp=args.min_cds_bp,
        min_multi_exon_cds_bp=args.min_multi_exon_cds_bp,
        min_p_cds_same=args.min_p_cds_same,
        max_p_ig=args.max_p_ig,
        cand_per_mb=args.cand_per_mb,
    )
    ev_cfg = dn_cfg if args.shared_cfg else dataclasses.replace(
        dn_cfg,
        debias_seg_alpha=args.ev_debias_seg_alpha,
        cand_per_mb=args.ev_cand_per_mb,
        gene_open_pen=args.ev_gene_open_pen,
        max_p_ig=args.ev_max_p_ig,
    )
    eval_dag_on_dev(
        Path(args.cache_root),
        Path(args.dev_jsonl),
        Path(args.helixer_gff),
        Path(args.out_json),
        {"de_novo": dn_cfg, "evidence_on": ev_cfg},
    )
    print("STEP2_DAG_DECODER_DONE", args.out_json, flush=True)


if __name__ == "__main__":
    main()
