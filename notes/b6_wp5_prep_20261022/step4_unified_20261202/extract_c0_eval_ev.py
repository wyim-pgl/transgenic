#!/usr/bin/env python3
"""Extract leakage-free Evidence-ON CSR NPZs for Stage 4 eval bundles from merged C0 DuckDB.

Rules enforced per B6 contract:
  - Only primary, accepted, arm='primary', role='training_eligible' alignments (excludes all validation_only / b6_score runs such as FLIC A-ONT1 and zhang2023 A-CCS23).
  - Double-checks against DATASET_ROLES.b6_v1.tsv so any dataset marked b6_score=true is excluded.
  - Excludes self-species OrthoDB protein taxids (belt-and-suspenders check).
  - Applies exact b6_tracks rasterisation (cov+, cov-, cov?, donor/acceptor, OrthoDB distinct-organism protein, route-B EST phase) + A48 eval_input.zero.tsv zeroing + exact species source masks + b6_chains chain construction.
  - Emits sparse CSR .npz files directly consumable by step4_core.EvidenceLookup (including tile_keys for whole-genome tiles).
"""
from __future__ import annotations

import argparse
import bisect
import collections
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SELF_TAXIDS = {
    "Athaliana": {"3702_0", "3702"},
    "Bdistachyon": {"15368_0", "15368"},
    "Gmax": {"3847_0", "3847"},
    "Osativa": {"39947_0", "4530_0", "39947", "4530"},
    "Ppatens": {"3218_0", "3218"},
    "Ptrichocarpa": {"3694_0", "3694"},
    "Sbicolor": {"4558_0", "4558"},
    "Sitalica": {"4555_0", "4555"},
    "Vvinifera": {"29760_0", "29760"},
}


def load_b6_score_pairs(roles_tsv: Optional[Path]) -> set[Tuple[str, str]]:
    bad: set[Tuple[str, str]] = set()
    if not roles_tsv or not roles_tsv.is_file():
        return bad
    lines = roles_tsv.read_text().splitlines()
    if not lines:
        return bad
    hdr = lines[0].split("\t")
    col = {k: i for i, k in enumerate(hdr)}
    for line in lines[1:]:
        if not line.strip():
            continue
        f = line.split("\t")
        if f[col["b6_score"]].strip().lower() == "true":
            bad.add((f[col["dataset"]].strip(), f[col["run"]].strip()))
    return bad


def load_zero_intervals(zero_dir: Optional[Path], species: str) -> Dict[str, List[Tuple[int, int]]]:
    out: Dict[str, List[Tuple[int, int]]] = collections.defaultdict(list)
    if not zero_dir or not zero_dir.is_dir():
        return out
    z_p = zero_dir / species / f"{species}.eval_input.zero.tsv"
    if not z_p.is_file():
        return out
    with open(z_p) as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        col = {k: i for i, k in enumerate(hdr)}
        for line in fh:
            if not line.strip():
                continue
            f = line.rstrip("\n").split("\t")
            out[f[col["chrom"]]].append((int(f[col["start0"]]), int(f[col["end0"]])))
    for ch in out:
        out[ch].sort()
    return out


def union_add(diff: np.ndarray, intervals: List[Tuple[int, int]]) -> None:
    lo = hi = None
    for a, b in intervals:
        if lo is None or a > hi:
            if lo is not None:
                diff[lo] += 1
                diff[hi] -= 1
            lo, hi = a, b
        else:
            hi = max(hi, b)
    if lo is not None:
        diff[lo] += 1
        diff[hi] -= 1


def plan_chr_tiles(chrom: str, chrom_len: int, tile_len: int = 61440, stride: int = 30720) -> List[Dict[str, object]]:
    starts = list(range(0, max(1, chrom_len - tile_len + 1), stride))
    if chrom_len > tile_len and starts[-1] + tile_len < chrom_len:
        starts.append(chrom_len - tile_len)
    tiles = []
    for idx, ws in enumerate(starts):
        tiles.append({
            "rn": idx,
            "tile_key": f"{chrom}:{ws}-{ws + tile_len}",
            "species": "Athaliana",
            "chrom": chrom,
            "ws": ws,
            "we": ws + tile_len,
            "row_key": f"eval:Athaliana:{chrom}:{ws}-{ws + tile_len}:fw:chr4",
        })
    return tiles


class WindowBucket:
    __slots__ = ("blocks", "junctions", "proteins", "phases", "chains")

    def __init__(self):
        self.blocks: List[Tuple[str, str, str, int, int]] = []      # (source, strand, mid, s0, e0)
        self.junctions: List[Tuple[str, str, str, int, int]] = []   # (source, strand, mid, s0, e0)
        self.proteins: List[Tuple[str, int, int]] = []              # (org, s0, e0)
        self.phases: List[Tuple[str, str, int, int, int]] = []      # (mid, strand, ph, g0, g1)
        self.chains: List[Tuple[str, str, str, str, str]] = []      # (source, strand, mid, introns, oks)


def build_window_arrays(
    bucket: WindowBucket,
    species: str,
    ws: int,
    we: int,
    row_key: str,
    zero_list: List[Tuple[int, int]],
    species_sources: set[str],
    TS,
    aug_seed: int = 20260925,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    L = we - ws
    out = np.zeros((L, TS.K), dtype=np.float32)

    # 1. Coverage per (channel, molecule_id)
    groups: Dict[Tuple[int, str], List[Tuple[int, int]]] = {}
    for src, st, mid, s0, e0 in bucket.blocks:
        if src not in TS.TRACK_SOURCES:
            continue
        a, b = max(s0 - ws, 0), min(e0 - ws, L)
        if a < b:
            ch = TS.source_base(src) + {"+": 0, "-": 1, "?": 2}[st]
            groups.setdefault((ch, mid), []).append((a, b))
    diffs: Dict[int, np.ndarray] = {}
    for (ch, _), ivs in groups.items():
        if ch not in diffs:
            diffs[ch] = np.zeros(L + 1, dtype=np.int64)
        union_add(diffs[ch], sorted(ivs))
    for ch, d in diffs.items():
        out[:, ch] = np.log1p(np.minimum(np.cumsum(d[:-1]), TS.COV_CLIP_MOLECULES))

    # 2. Junction donor / acceptor
    seen_j = set()
    for src, st, mid, s0, e0 in bucket.junctions:
        if src not in TS.TRACK_SOURCES or st not in ("+", "-"):
            continue
        donor, acceptor = (s0, e0 - 1) if st == "+" else (e0 - 1, s0)
        base = TS.source_base(src)
        off_d, off_a = ((TS.OFF_DONOR_PLUS, TS.OFF_ACCEPTOR_PLUS) if st == "+"
                        else (TS.OFF_DONOR_MINUS, TS.OFF_ACCEPTOR_MINUS))
        for pos, off in ((donor, off_d), (acceptor, off_a)):
            if ws <= pos < we:
                seen_j.add((pos - ws, base + off, mid))
    if seen_j:
        p, ch = np.array([(pp, cc) for pp, cc, _ in seen_j], dtype=np.int64).T
        cnt = np.bincount(p * TS.K + ch, minlength=L * TS.K).reshape(L, TS.K)
        dm = [TS.source_base(s) + o for s in TS.TRACK_SOURCES for o in range(3, 7)]
        out[:, dm] = np.log1p(cnt[:, dm])

    # 3. Protein distinct OrthoDB organisms
    org_iv: Dict[str, List[Tuple[int, int]]] = {}
    for org, s0, e0 in bucket.proteins:
        a, b = max(s0 - ws, 0), min(e0 - ws, L)
        if a < b and org:
            org_iv.setdefault(org, []).append((a, b))
    if org_iv:
        d = np.zeros(L + 1, dtype=np.int64)
        for ivs in org_iv.values():
            union_add(d, sorted(ivs))
        out[:, TS.PROTEIN_CHANNEL] = np.log1p(np.cumsum(d[:-1]))

    # 4. Route-B EST phase channels (only when est source is present)
    if "est" in species_sources and bucket.phases:
        by_mol: Dict[str, List[np.ndarray]] = {}
        p0 = int(TS.PHASE_CHANNELS[0])
        for mid, st, ph, g0, g1 in bucket.phases:
            if st not in ("+", "-"):
                continue
            a, b = max(g0, ws), min(g1, we)
            if a >= b:
                continue
            g = np.arange(a, b, dtype=np.int64)
            cpos_arr = (ph + (g - g0)) % 3 if st == "+" else (ph - (g - g0)) % 3
            ch_arr = p0 + (0 if st == "+" else 3) + cpos_arr
            by_mol.setdefault(mid, []).append((g - ws) * TS.K + ch_arr)
        if by_mol:
            mol_flats = [
                arrs[0] if len(arrs) == 1 else np.unique(np.concatenate(arrs))
                for arrs in by_mol.values()
            ]
            flat = np.concatenate(mol_flats)
            cnt = np.bincount(flat, minlength=L * TS.K).reshape(L, TS.K)
            pc = list(TS.PHASE_CHANNELS)
            out[:, pc] = np.log1p(cnt[:, pc])

    # 5. Apply A48 zero list intervals over [ws, we)
    if zero_list:
        starts_z = [z[0] for z in zero_list]
        idx_z = max(0, bisect.bisect_left(starts_z, ws) - 50)
        while idx_z < len(zero_list):
            za, zb = zero_list[idx_z]
            if za >= we:
                break
            if zb > ws:
                out[max(za - ws, 0):min(zb - ws, L), list(TS.PHASE_CHANNELS)] = 0.0
            idx_z += 1

    # 6. Set admitted track source masks (est=7, ont=15, pacbio=23)
    for src in TS.TRACK_SOURCES:
        out[:, TS.source_base(src) + TS.OFF_MASK] = 1.0 if src in species_sources else 0.0

    tracks_f16 = np.ascontiguousarray(out.astype(np.float16))

    # 7. Chain memory (exact b6_chains.build_chains contract)
    merged: Dict[Tuple[str, str, Tuple[Tuple[int, int], ...]], set[str]] = {}
    for src, st, mid, introns_s, oks_s in bucket.chains:
        if src not in TS.CHAIN_SOURCES or st not in TS.CHAIN_STRANDS or not introns_s:
            continue
        pairs = [tuple(int(x) for x in p.split("-")) for p in introns_s.split(",")]
        flags = [f == "1" for f in oks_s.split(",")]
        frags: List[List[Tuple[int, int]]] = []
        cur: List[Tuple[int, int]] = []
        for (d0, a0), ok in zip(pairs, flags):
            if ok and ws <= d0 < we and ws <= a0 < we:
                cur.append((d0, a0))
            else:
                if cur:
                    frags.append(cur)
                cur = []
        if cur:
            frags.append(cur)
        for frag in frags:
            merged.setdefault((src, st, tuple(frag)), set()).add(mid)

    cpos = np.zeros((TS.N_TOK, 2), dtype=np.int64)
    cfeat = np.zeros((TS.N_TOK, TS.N_FEAT), dtype=np.int16)
    cmask = np.zeros((TS.N_TOK,), dtype=bool)
    if merged:
        order = []
        for (src, st, introns_t), mols in merged.items():
            units = len(mols)
            key = TS.tie_key(species, st, introns_t)
            order.append((TS.fill_sort_key(src, units, len(introns_t), key), src, st, introns_t, units))
        order.sort(key=lambda x: x[0])
        pi = TS.slot_permutation(aug_seed, row_key, 0)
        used, rank = 1, 0
        for _, src, st, introns_t, units in order:
            n = len(introns_t)
            if rank >= TS.MAX_CHAINS or used + n > TS.N_TOK:
                continue
            slot = pi[rank]
            rank += 1
            for i_in, (d0, a0) in enumerate(introns_t):
                e = used + i_in
                cpos[e] = (d0 - ws, a0 - ws)
                cfeat[e] = (
                    min(i_in, TS.ORDER_CAP),
                    min(n - 1 - i_in, TS.ORDER_CAP),
                    slot,
                    TS.CHAIN_SOURCES.index(src),
                    TS.CHAIN_STRANDS.index(st),
                    min(units, TS.UNITS_CAP),
                )
                cmask[e] = True
            used += n

    return tracks_f16, cpos, cfeat, cmask


def extract_species_windows(
    con: Any,
    species: str,
    win_specs: List[Dict[str, object]],
    b6_score_pairs: set[Tuple[str, str]],
    zero_dir: Optional[Path],
    TS,
) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]]:
    t0 = time.time()
    chroms = sorted({str(w["chrom"]) for w in win_specs})
    c_in = ", ".join(repr(c) for c in chroms)
    sp_lit = repr(species)
    self_tax = SELF_TAXIDS.get(species, set())

    # Index windows by chrom sorted by ws for fast O(log N + k) interval assignment in Python
    by_ch_wins: Dict[str, List[Tuple[int, int, int]]] = collections.defaultdict(list)
    max_wlen: Dict[str, int] = collections.defaultdict(int)
    buckets: Dict[int, WindowBucket] = {}
    for w in win_specs:
        rn = int(w["rn"])
        ch = str(w["chrom"])
        ws, we = int(w["ws"]), int(w["we"])
        by_ch_wins[ch].append((ws, we, rn))
        max_wlen[ch] = max(max_wlen[ch], we - ws)
        buckets[rn] = WindowBucket()
    ch_starts: Dict[str, List[int]] = {}
    for ch, lst in by_ch_wins.items():
        lst.sort()
        ch_starts[ch] = [x[0] for x in lst]

    def assign_interval(ch: str, s0: int, e0: int) -> List[int]:
        lst = by_ch_wins[ch]
        starts = ch_starts[ch]
        mw = max_wlen[ch]
        lo = bisect.bisect_left(starts, s0 - mw)
        hits = []
        for k in range(lo, len(lst)):
            ws, we, rn = lst[k]
            if ws >= e0:
                break
            if we > s0:
                hits.append(rn)
        return hits

    con.execute("CREATE OR REPLACE TEMP TABLE tw (rn INT, chrom VARCHAR, ws BIGINT, we BIGINT)")
    con.executemany("INSERT INTO tw VALUES (?, ?, ?, ?)", [(int(w["rn"]), str(w["chrom"]), int(w["ws"]), int(w["we"])) for w in win_specs])

    # Species-level active RNA sources (from primary accepted training_eligible non-b6_score alignments on target chroms/species)
    src_rows = con.execute(f"""
        SELECT DISTINCT source, dataset, run
        FROM evidence_alignment
        WHERE species={sp_lit} AND placement_kind='primary' AND accepted AND arm='primary' AND role='training_eligible'
          AND source IN ('est', 'ont', 'pacbio')
    """).fetchall()
    species_sources = {s for s, ds, rn_s in src_rows if (ds, rn_s) not in b6_score_pairs}

    # Build filtered alignment table over target windows
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE aln_sub AS
        SELECT DISTINCT a.alignment_id, a.source, a.dataset, a.run, a.chrom, a.molecule_id, a.read_name
        FROM evidence_alignment a
        JOIN tw w ON a.chrom = w.chrom AND a.start0 < w.we AND a.end0 > w.ws
        WHERE a.species={sp_lit} AND a.chrom IN ({c_in})
          AND a.placement_kind='primary' AND a.accepted AND a.arm='primary' AND a.role='training_eligible'
    """)
    if b6_score_pairs:
        # Remove any validation_only b6_score rows if present
        con.execute("CREATE OR REPLACE TEMP TABLE bad_dr (dataset VARCHAR, run VARCHAR)")
        con.executemany("INSERT INTO bad_dr VALUES (?, ?)", list(b6_score_pairs))
        con.execute("DELETE FROM aln_sub WHERE (dataset, run) IN (SELECT dataset, run FROM bad_dr)")

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        aln_meta: Dict[str, Tuple[str, str, str, str]] = {}
        for aid, src, mid, rname in con.execute("SELECT alignment_id, source, molecule_id, read_name FROM aln_sub").fetchall():
            org = rname.partition(":")[0] if src == "protein" else ""
            if src == "protein" and org in self_tax:
                continue
            aln_meta[aid] = (src, mid, org, rname)

        # 1. Blocks & proteins (streamed in chunks to avoid holding giant SQL lists during GC)
        n_blks = n_jncs = n_chains = n_hsps = 0
        cur = con.execute(f"""
            SELECT b.alignment_id, b.chrom, b.strand, b.start0, b.end0
            FROM aligned_block b
            JOIN aln_sub a ON a.alignment_id = b.alignment_id
            WHERE b.species={sp_lit} AND b.chrom IN ({c_in})
        """)
        while True:
            rows = cur.fetchmany(200_000)
            if not rows:
                break
            n_blks += len(rows)
            for aid, ch, st, s0, e0 in rows:
                meta = aln_meta.get(aid)
                if meta is None:
                    continue
                src, mid, org, _ = meta
                for rn in assign_interval(ch, int(s0), int(e0)):
                    if src == "protein":
                        buckets[rn].proteins.append((org, int(s0), int(e0)))
                    else:
                        buckets[rn].blocks.append((src, st, mid, int(s0), int(e0)))

        # 2. Junctions
        cur = con.execute(f"""
            SELECT j.alignment_id, j.chrom, j.strand, j.start0, j.end0
            FROM junction_observation j
            JOIN aln_sub a ON a.alignment_id = j.alignment_id
            WHERE j.species={sp_lit} AND j.chrom IN ({c_in})
              AND j.accepted AND j.strand IN ('+', '-') AND j.start0 IS NOT NULL
        """)
        while True:
            rows = cur.fetchmany(200_000)
            if not rows:
                break
            n_jncs += len(rows)
            for aid, ch, st, s0, e0 in rows:
                meta = aln_meta.get(aid)
                if meta is None or meta[0] == "protein":
                    continue
                src, mid, _, _ = meta
                for rn in assign_interval(ch, int(s0), int(e0)):
                    buckets[rn].junctions.append((src, st, mid, int(s0), int(e0)))

        # 3. Chains
        cur = con.execute(f"""
            SELECT pc.alignment_id, pc.chrom, pc.strand, pc.start0, pc.end0,
                   string_agg(CAST(i.donor0 AS VARCHAR) || '-' || CAST(i.acceptor0 AS VARCHAR), ',' ORDER BY i.tx_order),
                   string_agg(CASE WHEN i.accepted AND i.donor0 IS NOT NULL THEN '1' ELSE '0' END, ',' ORDER BY i.tx_order)
            FROM partial_chain pc
            JOIN aln_sub a ON a.alignment_id = pc.alignment_id
            JOIN partial_chain_intron i ON i.chain_id = pc.chain_id
            WHERE pc.species={sp_lit} AND i.species={sp_lit} AND pc.chrom IN ({c_in})
              AND pc.strand IN ('+', '-') AND pc.n_introns >= 1
            GROUP BY pc.chain_id, pc.alignment_id, pc.chrom, pc.strand, pc.start0, pc.end0
        """)
        while True:
            rows = cur.fetchmany(100_000)
            if not rows:
                break
            n_chains += len(rows)
            for aid, ch, st, s0, e0, introns_s, oks_s in rows:
                meta = aln_meta.get(aid)
                if meta is None or meta[0] not in TS.CHAIN_SOURCES:
                    continue
                src, mid, _, _ = meta
                for rn in assign_interval(ch, int(s0), int(e0)):
                    buckets[rn].chains.append((src, st, mid, introns_s, oks_s))

        # 4. Route-B EST phase HSPs (EXISTS avoids 2x tile-overlap duplicates)
        if "est" in species_sources:
            all_est_mols = {
                r[0] for r in con.execute(f"""
                    SELECT DISTINCT molecule_id FROM evidence_alignment
                    WHERE species={sp_lit} AND source='est' AND placement_kind='primary' AND accepted AND arm='primary' AND role='training_eligible'
                """).fetchall()
            }
            cur = con.execute(f"""
                SELECT h.chrom, h.molecule_id, h.genomic_start0, h.genomic_end0, h.strand, h.phase
                FROM est_protein_hsp h
                WHERE h.species={sp_lit} AND h.chrom IN ({c_in})
                  AND EXISTS (SELECT 1 FROM tw w WHERE h.chrom = w.chrom AND h.genomic_start0 < w.we AND h.genomic_end0 > w.ws)
            """)
            while True:
                rows = cur.fetchmany(200_000)
                if not rows:
                    break
                n_hsps += len(rows)
                for ch, mid, g0, g1, st, ph in rows:
                    if mid not in all_est_mols:
                        continue
                    for rn in assign_interval(ch, int(g0), int(g1)):
                        buckets[rn].phases.append((mid, st, int(ph), int(g0), int(g1)))

        print(
            f"  [{species}] fetched alns={len(aln_meta)} blks={n_blks} jncs={n_jncs} chains={n_chains} hsps={n_hsps} ({time.time() - t0:.1f}s)",
            flush=True,
        )

        zeros_by_ch = load_zero_intervals(zero_dir, species)
        out: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]] = {}
        for idx_w, w in enumerate(win_specs, 1):
            rn = int(w["rn"])
            ch = str(w["chrom"])
            ws, we = int(w["ws"]), int(w["we"])
            tr, cpos, cfeat, cmask = build_window_arrays(
                buckets.pop(rn), species, ws, we, str(w["row_key"]), zeros_by_ch.get(ch, []), species_sources, TS
            )
            n_ch = int(cmask.sum())
            tr_sig = tr[:, list(TS.COUNT_CHANNELS)]
            tr_nz_sig = int((tr_sig != 0).any(axis=-1).sum()) if tr.size else 0
            out[rn] = (tr, cpos, cfeat, cmask, n_ch, tr_nz_sig)
            if idx_w % 150 == 0:
                print(f"    [{species}] built {idx_w}/{len(win_specs)} windows ({time.time() - t0:.1f}s)", flush=True)

        print(
            f"  [{species}] windows={len(win_specs)} sources={sorted(species_sources)} "
            f"alns={len(aln_meta)} blks={n_blks} jncs={n_jncs} chains={n_chains} ({time.time() - t0:.1f}s)",
            flush=True,
        )
        return out
    finally:
        if gc_was_enabled:
            gc.enable()
        gc.collect()


def save_csr_npz(
    items: List[Tuple[int, Optional[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    out_npz: Path,
) -> None:
    """Save [(rn, tile_key, tr, cpos, cfeat, cmask), ...] into sparse CSR NPZ compatible with EvidenceLookup."""
    rns_l, tkeys_l = [], []
    tr_ptr, tr_idx_l, tr_val_l = [0], [], []
    ch_ptr, ch_idx_l, ch_pos_l, ch_feat_l = [0], [], [], []
    use_tkeys = all(it[1] is not None for it in items)

    for rn, tkey, tr, cpos, cfeat, cmask in items:
        rns_l.append(int(rn))
        if use_tkeys:
            tkeys_l.append(str(tkey))
        nz_r = np.nonzero(np.any(tr != 0, axis=1))[0].astype(np.int64)
        tr_idx_l.append(nz_r)
        tr_val_l.append(tr[nz_r].astype(np.float16))
        tr_ptr.append(tr_ptr[-1] + int(nz_r.size))

        c_act = np.nonzero(cmask)[0].astype(np.int64)
        ch_idx_l.append(c_act)
        ch_pos_l.append(cpos[c_act].astype(np.int64))
        ch_feat_l.append(cfeat[c_act].astype(np.int16))
        ch_ptr.append(ch_ptr[-1] + int(c_act.size))

    payload = {
        "rns": np.asarray(rns_l, dtype=np.int64),
        "tr_ptr": np.asarray(tr_ptr, dtype=np.int64),
        "tr_idx": np.concatenate(tr_idx_l) if tr_idx_l else np.zeros((0,), dtype=np.int64),
        "tr_val": np.concatenate(tr_val_l, axis=0) if tr_val_l else np.zeros((0, 31), dtype=np.float16),
        "ch_ptr": np.asarray(ch_ptr, dtype=np.int64),
        "ch_idx": np.concatenate(ch_idx_l) if ch_idx_l else np.zeros((0,), dtype=np.int64),
        "ch_pos": np.concatenate(ch_pos_l, axis=0) if ch_pos_l else np.zeros((0, 2), dtype=np.int64),
        "ch_feat": np.concatenate(ch_feat_l, axis=0) if ch_feat_l else np.zeros((0, 6), dtype=np.int16),
    }
    if use_tkeys:
        payload["tile_keys"] = np.asarray(tkeys_l)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_npz.with_name(out_npz.stem + ".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(out_npz)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="/data/gpfs/assoc/pgl/data/Transgenic/evidence/b6_prepare_20260925/merged/b6_v1/evidence_c0.db")
    ap.add_argument("--roles", default="/data/gpfs/assoc/pgl/data/Transgenic/evidence/b6_prepare_20260925/source_v13/data/manifests/DATASET_ROLES.b6_v1.tsv")
    ap.add_argument("--zero-dir", default="/data/gpfs/assoc/pgl/data/Transgenic/evidence/b6_prepare_20260925/zero")
    ap.add_argument("--src-root", default="/data/gpfs/assoc/pgl/data/Transgenic/evidence/b6_prepare_20260925/source_v13/src")
    ap.add_argument("--test-jsonl", default=None)
    ap.add_argument("--out-test-npz", default=None)
    ap.add_argument("--out-test-jsonl", default=None)
    ap.add_argument("--chr4-chrom", default="Chr4")
    ap.add_argument("--chr4-len", type=int, default=18585056)
    ap.add_argument("--tile-len", type=int, default=61440)
    ap.add_argument("--stride", type=int, default=30720)
    ap.add_argument("--out-chr4-npz", default=None)
    ap.add_argument("--out-summary", default=None)
    args = ap.parse_args()

    import duckdb

    sys.path.insert(0, str(Path(args.src_root)))
    from transgenic.evidence import b6_track_spec as TS

    b6_score_pairs = load_b6_score_pairs(Path(args.roles))
    con = duckdb.connect(args.db, read_only=True)
    zero_dir = Path(args.zero_dir)
    summary: Dict[str, object] = {"db": args.db, "n_b6_score_pairs": len(b6_score_pairs)}

    if args.out_chr4_npz:
        tiles = plan_chr_tiles(args.chr4_chrom, args.chr4_len, args.tile_len, args.stride)
        res_map = extract_species_windows(con, "Athaliana", tiles, b6_score_pairs, zero_dir, TS)
        items = []
        n_with_ch = n_with_prot = n_with_rna = 0
        for t in tiles:
            rn = int(t["rn"])
            tr, cpos, cfeat, cmask, n_ch, _ = res_map[rn]
            if n_ch > 0:
                n_with_ch += 1
            if (tr[:, TS.PROTEIN_CHANNEL] != 0).any():
                n_with_prot += 1
            if (tr[:, :24][:, [c for c in range(24) if c not in (7, 15, 23)]] != 0).any():
                n_with_rna += 1
            items.append((rn, str(t["tile_key"]), tr, cpos, cfeat, cmask))
        save_csr_npz(items, Path(args.out_chr4_npz))
        summary["chr4"] = {
            "n_tiles": len(tiles),
            "with_chains": n_with_ch,
            "with_protein": n_with_prot,
            "with_rna": n_with_rna,
            "out_npz": args.out_chr4_npz,
        }
        print("[Chr4 Extracted]", summary["chr4"], flush=True)

    if args.test_jsonl and args.out_test_npz:
        trows = [json.loads(l) for l in open(args.test_jsonl) if l.strip()]
        by_sp: Dict[str, List[Dict[str, object]]] = collections.defaultdict(list)
        for r in trows:
            by_sp[r["species"]].append({
                "rn": int(r["rn"]),
                "species": r["species"],
                "chrom": r["chromosome"],
                "ws": int(r["start"]),
                "we": int(r["fin"]),
                "row_key": str(int(r["rn"])),
            })
        all_ext: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]] = {}
        for sp in sorted(by_sp):
            all_ext.update(extract_species_windows(con, sp, by_sp[sp], b6_score_pairs, zero_dir, TS))

        items = []
        strata = collections.Counter()
        new_lines = []
        for r in trows:
            rn = int(r["rn"])
            tr, cpos, cfeat, cmask, n_ch, tr_nz = all_ext[rn]
            items.append((rn, None, tr, cpos, cfeat, cmask))
            r_new = dict(r)
            r_new["n_chains"] = n_ch
            r_new["tracks_nonzero_bp"] = tr_nz
            new_lines.append(json.dumps(r_new))
            st = "with_chains" if n_ch > 0 else ("tracks_only" if tr_nz > 0 else "no_evidence")
            strata[st] += 1

        save_csr_npz(items, Path(args.out_test_npz))
        if args.out_test_jsonl:
            Path(args.out_test_jsonl).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_test_jsonl).write_text("\n".join(new_lines) + "\n")
        summary["test102"] = {"n_rows": len(trows), "strata": dict(strata), "out_npz": args.out_test_npz}
        print("[Test102 Extracted]", summary["test102"], flush=True)

    if args.out_summary:
        Path(args.out_summary).write_text(json.dumps(summary, indent=1) + "\n")
    print("C0_EVIDENCE_EXTRACTION_DONE", flush=True)


if __name__ == "__main__":
    main()
