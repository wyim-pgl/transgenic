"""Build T1-clean Step 2.5 training set (train_step25_10000: 9,200 coding + 800 empty) + sparse evidence caches."""
from __future__ import annotations

import bisect
import collections
import hashlib
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PREP = "/data/gpfs/assoc/pgl/data/Transgenic/evidence/b6_prepare_20260925"
sys.path.insert(0, f"{PREP}/duckdb_runtime")
sys.path.insert(0, f"{PREP}/source_v21/src")
sys.path.insert(0, "/data/gpfs/home/wyim/scratch/step2_gate_20261201/scripts")

import duckdb
_b6ds_spec = importlib.util.spec_from_file_location(
    "b6_dataset", f"{PREP}/source_v21/src/transgenic/datasets/b6_dataset.py"
)
b6_dataset = importlib.util.module_from_spec(_b6ds_spec)
_b6ds_spec.loader.exec_module(b6_dataset)
from transgenic.evidence import b6_context, b6_obs_cache
import build_step2_datasets as BSD

STEP1_COHORT = Path("/data/gpfs/home/wyim/scratch/step1_bench_20261201/cohort180.jsonl")
STEP2_DEV48 = Path("/data/gpfs/home/wyim/scratch/step2_gate_20261201/data/dev_valid_48.jsonl")
OUT_DIR = Path("/data/gpfs/home/wyim/scratch/step25_gate_20261202/data")


def merge_intervals(iv_list: List[Tuple[int, int]]) -> Tuple[List[int], List[int]]:
    if not iv_list:
        return [], []
    iv_sorted = sorted(iv_list)
    starts: List[int] = []
    ends: List[int] = []
    cs, ce = iv_sorted[0]
    for s, e in iv_sorted[1:]:
        if s <= ce:
            if e > ce:
                ce = e
        else:
            starts.append(cs)
            ends.append(ce)
            cs, ce = s, e
    starts.append(cs)
    ends.append(ce)
    return starts, ends


def overlaps_merged(merged: Dict[Tuple[str, str], Tuple[List[int], List[int]]], sp: str, ch: str, ws: int, we: int) -> bool:
    pair = merged.get((sp, ch))
    if pair is None:
        return False
    starts, ends = pair
    idx = bisect.bisect_right(starts, we - 1) - 1
    return idx >= 0 and ends[idx] > ws


def save_sparse_npz(out_path: Path, rns: List[int], ds, desc: str) -> dict:
    """Save extracted evidence & chains as 8 compact CSR arrays (zero slow zip-key overhead)."""
    t0 = time.time()
    n_chains_pos = 0
    n_tracks_pos = 0
    nz_bp_list = []
    nch_list = []
    check_samples = []

    tr_idx_parts, tr_val_parts = [], []
    ch_idx_parts, ch_pos_parts, ch_feat_parts = [], [], []
    tr_ptr = [0]
    ch_ptr = [0]

    for i, rn in enumerate(rns):
        s = ds[(int(rn), 0)]
        tr = np.asarray(s["evidence_tracks"], dtype=np.float16)  # [30720, 31]
        cpos = np.asarray(s["chain_pos"], dtype=np.int64)        # [512, 2]
        cfeat = np.asarray(s["chain_feat"], dtype=np.int16)      # [512, 6]
        cmask = np.asarray(s["chain_mask"], dtype=bool)          # [512]
        assert tr.shape == (30720, 31), (rn, tr.shape)
        assert not bool(cmask[0]), f"rn {rn}: chain_mask[0] must be False"

        tr_idx = np.flatnonzero((tr != 0).any(axis=1)).astype(np.uint16)
        tr_val = np.ascontiguousarray(tr[tr_idx], dtype=np.float16)
        ch_idx = np.flatnonzero(cmask).astype(np.uint16)
        ch_pos = np.ascontiguousarray(cpos[ch_idx], dtype=np.int64)
        ch_feat = np.ascontiguousarray(cfeat[ch_idx], dtype=np.int16)

        tr_idx_parts.append(tr_idx)
        tr_val_parts.append(tr_val)
        ch_idx_parts.append(ch_idx)
        ch_pos_parts.append(ch_pos)
        ch_feat_parts.append(ch_feat)

        tr_ptr.append(tr_ptr[-1] + len(tr_idx))
        ch_ptr.append(ch_ptr[-1] + len(ch_idx))

        nz_bp = int(len(tr_idx))
        n_ch = int(len(ch_idx))
        nz_bp_list.append(nz_bp)
        nch_list.append(n_ch)
        if n_ch > 0:
            n_chains_pos += 1
        elif nz_bp > 0:
            n_tracks_pos += 1

        if i < 20:
            check_samples.append((i, rn, tr, cpos, cfeat, cmask))

        if (i + 1) % 1000 == 0 or (i + 1) == len(rns):
            el = time.time() - t0
            print(f"[{desc}] extracted {i+1}/{len(rns)} ({el:.1f}s)", flush=True)

    np.savez_compressed(
        out_path,
        rns=np.asarray(rns, dtype=np.int64),
        tr_ptr=np.asarray(tr_ptr, dtype=np.int64),
        tr_idx=np.concatenate(tr_idx_parts) if tr_idx_parts else np.zeros((0,), dtype=np.uint16),
        tr_val=np.concatenate(tr_val_parts, axis=0) if tr_val_parts else np.zeros((0, 31), dtype=np.float16),
        ch_ptr=np.asarray(ch_ptr, dtype=np.int64),
        ch_idx=np.concatenate(ch_idx_parts) if ch_idx_parts else np.zeros((0,), dtype=np.uint16),
        ch_pos=np.concatenate(ch_pos_parts, axis=0) if ch_pos_parts else np.zeros((0, 2), dtype=np.int64),
        ch_feat=np.concatenate(ch_feat_parts, axis=0) if ch_feat_parts else np.zeros((0, 6), dtype=np.int16),
    )

    # Bitwise round-trip verification on first 20 samples
    loaded = np.load(out_path)
    l_rns = loaded["rns"]
    l_tr_ptr, l_tr_idx, l_tr_val = loaded["tr_ptr"], loaded["tr_idx"], loaded["tr_val"]
    l_ch_ptr, l_ch_idx, l_ch_pos, l_ch_feat = loaded["ch_ptr"], loaded["ch_idx"], loaded["ch_pos"], loaded["ch_feat"]
    for i, rn, tr, cpos, cfeat, cmask in check_samples:
        assert int(l_rns[i]) == int(rn)
        ts, te = int(l_tr_ptr[i]), int(l_tr_ptr[i + 1])
        r_tr = np.zeros((30720, 31), dtype=np.float16)
        if te > ts:
            r_tr[l_tr_idx[ts:te]] = l_tr_val[ts:te]
        assert np.array_equal(r_tr, tr), f"Track round-trip mismatch for {rn}"

        cs, ce = int(l_ch_ptr[i]), int(l_ch_ptr[i + 1])
        r_cpos = np.zeros((512, 2), dtype=np.int64)
        r_cfeat = np.zeros((512, 6), dtype=np.int16)
        r_cmask = np.zeros((512,), dtype=bool)
        if ce > cs:
            cidx = l_ch_idx[cs:ce]
            r_cpos[cidx] = l_ch_pos[cs:ce]
            r_cfeat[cidx] = l_ch_feat[cs:ce]
            r_cmask[cidx] = True
        assert np.array_equal(r_cpos, cpos), f"chain_pos mismatch for {rn}"
        assert np.array_equal(r_cfeat, cfeat), f"chain_feat mismatch for {rn}"
        assert np.array_equal(r_cmask, cmask), f"chain_mask mismatch for {rn}"
    loaded.close()

    return {
        "n": len(rns),
        "n_with_chains": n_chains_pos,
        "n_tracks_only": n_tracks_pos,
        "n_no_evidence": len(rns) - n_chains_pos - n_tracks_pos,
        "mean_nonzero_bp": float(np.mean(nz_bp_list)) if nz_bp_list else 0.0,
        "mean_n_chains": float(np.mean(nch_list)) if nch_list else 0.0,
        "bytes": out_path.stat().st_size,
        "sha256": BSD.sha256_file(out_path),
    }


def main():
    assert os.environ.get("B6_OBS_CACHE_REQUIRE_PREBUILT") == "1"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    species_list = sorted(BSD.FASTAS.keys())
    fai_lens = BSD.load_fai_lengths(species_list)

    cache = b6_obs_cache.ObsCache(f"{PREP}/obs_cache/train_v1", require_prebuilt=True)
    assert cache.require_prebuilt is True
    corpus = b6_context.B6Corpus(f"{PREP}/corpus/b5_full_b6_v1.db", cache, expected_sha256=None)
    con = corpus.con()

    # 1. Build exclusion intervals: E12 + STEP1_180 + dev_valid_48 + ISSUE T1 non-train intervals
    excl_raw: Dict[Tuple[str, str], List[Tuple[int, int]]] = collections.defaultdict(list)
    rn_cands = sorted({int(r) for r in BSD.COHORT_E12_RNS} | {int(r) + 1 for r in BSD.COHORT_E12_RNS})
    ph = ",".join(str(r) for r in rn_cands)
    for _, sp, ch, ws, we in con.execute(
        f"SELECT rn, species_id, chromosome, start, fin FROM geneList WHERE rn IN ({ph})"
    ).fetchall():
        excl_raw[(sp, ch)].append((int(ws), int(we)))
    for sp, ch, ws, we, _ in BSD.COHORT_E12_PILOTS:
        excl_raw[(sp, ch)].append((int(ws), int(we)))

    step1_rows = [json.loads(l) for l in open(STEP1_COHORT) if l.strip()]
    assert len(step1_rows) == 180
    for r in step1_rows:
        excl_raw[(r["species"], r["chromosome"])].append((int(r["start"]), int(r["fin"])))

    dev_rows = [json.loads(l) for l in open(STEP2_DEV48) if l.strip()]
    assert len(dev_rows) == 48
    for r in dev_rows:
        excl_raw[(r["species"], r["chromosome"])].append((int(r["start"]), int(r["fin"])))
    eval_dev_merged = {k: merge_intervals(v) for k, v in excl_raw.items()}

    # ISSUE T1: any geneList row with split != 'train', any tile_blocks with split != 'train', and non-train cache xints
    t1_raw: Dict[Tuple[str, str], List[Tuple[int, int]]] = collections.defaultdict(list, {k: list(v) for k, v in excl_raw.items()})
    for sp, ch, ws, we in con.execute(
        "SELECT species_id, chromosome, start, fin FROM geneList WHERE split != 'train'"
    ).fetchall():
        t1_raw[(sp, ch)].append((int(ws), int(we)))
    for sp, ch, s0, e0 in con.execute(
        "SELECT species_id, chromosome, start0, end0 FROM tile_blocks WHERE split IS DISTINCT FROM 'train'"
    ).fetchall():
        t1_raw[(sp, ch)].append((int(s0), int(e0)))
    for sp, ch in list(t1_raw.keys()):
        for s0, e0, _, scope, _ in cache.excluded_intervals(sp, ch):
            if scope != "train_tiles":
                t1_raw[(sp, ch)].append((int(s0), int(e0)))
    # Also scan any chrom present in split='train' that might have cache xints
    for sp, ch in con.execute(
        "SELECT DISTINCT species_id, chromosome FROM geneList WHERE split = 'train' AND is_rc = FALSE AND (fin - start) = 30720"
    ).fetchall():
        for s0, e0, _, scope, _ in cache.excluded_intervals(sp, ch):
            if scope != "train_tiles":
                t1_raw[(sp, ch)].append((int(s0), int(e0)))
    all_excl_merged = {k: merge_intervals(v) for k, v in t1_raw.items()}

    # T1c: train windows referencing any non-train gene in window_genes
    bad_wg_rns = {
        int(r[0])
        for r in con.execute("""
            SELECT DISTINCT g.rn
            FROM geneList g
            JOIN window_genes wg
              ON wg.species_id = g.species_id AND wg.window_id = g.gene_id AND wg.is_rc = FALSE
            LEFT JOIN gene_split gs
              ON gs.species_id = wg.species_id AND gs.gene_id = wg.gene_id
            WHERE g.split = 'train' AND g.is_rc = FALSE AND (g.fin - g.start) = 30720
              AND gs.split IS DISTINCT FROM 'train'
        """).fetchall()
    }
    print(f"T1c bad train coding rns: {len(bad_wg_rns)}", flush=True)

    train_rows = con.execute("""
        SELECT rn, species_id, gene_id, chromosome, start, fin, sequence, gff
        FROM geneList
        WHERE split = 'train' AND is_rc = FALSE AND (fin - start) = 30720
          AND length(sequence) = 30720
          AND gff IS NOT NULL AND gff != ''
    """).fetchall()
    print(f"Total train 30,720-bp fw rows scanned: {len(train_rows)}", flush=True)

    coding_by_sp = collections.defaultdict(list)
    empty_by_sp = collections.defaultdict(list)
    skipped_excl = 0
    for item in train_rows:
        rn, sp, gid, ch, ws, we, seq, gff = item
        if sp not in BSD.FASTAS:
            continue
        ws, we = int(ws), int(we)
        if fai_lens.get(sp) is not None and (ch not in fai_lens[sp] or ws < 0 or we > fai_lens[sp][ch]):
            continue
        if int(rn) in bad_wg_rns or overlaps_merged(all_excl_merged, sp, ch, ws, we):
            skipped_excl += 1
            continue
        if seq.upper().count("N") / 30720.0 > 0.05:
            continue
        if gff == "<empty>":
            empty_by_sp[sp].append((BSD.rank_hash("step25_train_20261202", rn), item))
        elif BSD.valid_gsf_quick(gff):
            coding_by_sp[sp].append((BSD.rank_hash("step25_train_20261202", rn), item))

    for sp in species_list:
        coding_by_sp[sp].sort(key=lambda x: x[0])
        empty_by_sp[sp].sort(key=lambda x: x[0])

    print(f"Skipped due to eval/dev/T1 exclusion: {skipped_excl}", flush=True)
    print("Clean train coding pool:", {sp: len(coding_by_sp[sp]) for sp in species_list}, flush=True)
    print("Clean train empty pool :", {sp: len(empty_by_sp[sp]) for sp in species_list}, flush=True)

    target_empty = min(800, sum(len(v) for v in empty_by_sp.values()))
    target_coding = 10000 - target_empty
    picked_coding = BSD.stratified_pick(coding_by_sp, species_list, target_coding)
    picked_empty = BSD.stratified_pick(empty_by_sp, species_list, target_empty, rng_rr_start=3)
    assert len(picked_coding) == target_coding, len(picked_coding)
    assert len(picked_empty) == target_empty, len(picked_empty)
    all_picked = list(picked_coding) + list(picked_empty)
    random.Random(20261202).shuffle(all_picked)
    assert len(all_picked) == 10000 and len({int(x[0]) for x in all_picked}) == 10000

    # Strict zero-overlap assertion
    for it in all_picked:
        rn, sp, _, ch, ws, we, _, _ = it
        assert not overlaps_merged(all_excl_merged, sp, ch, int(ws), int(we)), f"Overlap violation {rn}"
        assert not overlaps_merged(eval_dev_merged, sp, ch, int(ws), int(we)), f"Eval/dev overlap {rn}"

    # Write JSONLs
    tr_jsonl = OUT_DIR / "train_step25_10000.jsonl"
    with open(tr_jsonl, "w") as fh:
        for it in all_picked:
            fh.write(json.dumps(BSD.to_record(it, "s25tr")) + "\n")

    dev_jsonl = OUT_DIR / "dev_valid_48.jsonl"
    dev_jsonl.write_text(STEP2_DEV48.read_text())

    # Extract canonical sparse evidence caches for BOTH splits
    encode_dummy = lambda seq: (np.zeros(len(seq), np.int64), 0)
    train_ds = b6_dataset.B6Dataset(
        corpus, cache, mode="train_track", arm="B6", aug_seed=20261037, encode_dna=encode_dummy, training=False
    )
    valid_ds = b6_dataset.B6Dataset(
        corpus, cache, mode="valid_track", arm="B6", aug_seed=20261037, encode_dna=encode_dummy, training=False
    )

    tr_rns = [int(it[0]) for it in all_picked]
    dev_rns = [int(r["rn"]) for r in dev_rows]
    ev_tr_stats = save_sparse_npz(OUT_DIR / "evidence_train10k_sparse.npz", tr_rns, train_ds, "train10k")
    ev_dev_stats = save_sparse_npz(OUT_DIR / "evidence_dev48_sparse.npz", dev_rns, valid_ds, "dev48")

    def sp_counts(items):
        c = collections.Counter(x[1] for x in items)
        e = collections.Counter(x[1] for x in items if x[7] == "<empty>")
        return {sp: {"total": c[sp], "coding": c[sp] - e[sp], "empty": e[sp]} for sp in species_list}

    manifest = {
        "schema": "step25_dataset_10k_v1",
        "t1_clean": True,
        "train_step25_10000": {
            "n": 10000,
            "coding": len(picked_coding),
            "empty": len(picked_empty),
            "per_species": sp_counts(all_picked),
            "jsonl_bytes": tr_jsonl.stat().st_size,
            "jsonl_sha256": BSD.sha256_file(tr_jsonl),
            "evidence_sparse": ev_tr_stats,
        },
        "dev_valid_48": {
            "n": len(dev_rows),
            "jsonl_bytes": dev_jsonl.stat().st_size,
            "jsonl_sha256": BSD.sha256_file(dev_jsonl),
            "evidence_sparse": ev_dev_stats,
        },
    }
    mpath = OUT_DIR / "step25_data_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=1) + "\n")

    files = [
        "train_step25_10000.jsonl",
        "dev_valid_48.jsonl",
        "evidence_train10k_sparse.npz",
        "evidence_dev48_sparse.npz",
        "step25_data_manifest.json",
    ]
    sums = [f"{BSD.sha256_file(OUT_DIR / fn)}  {fn}" for fn in files]
    (OUT_DIR / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print("DONE_BUILD_STEP25_10K", json.dumps({"train_ev": ev_tr_stats, "dev_ev": ev_dev_stats}), flush=True)


if __name__ == "__main__":
    main()
