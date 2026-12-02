"""Build T1-clean multi-tier Step 3 train/valid manifest on DeltaAI (fast read-only SQL + ObsCache)."""
from __future__ import annotations

import bisect
import collections
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import duckdb

sys.path.insert(0, "/work/repo/src")
from transgenic.evidence import b6_obs_cache

CORPUS_DB = "/work/b6_prep_20260925/corpus/b5_full_b6_v1.db"
CACHE_DIR = "/work/b6_prep_20260925/obs_cache/train_v1"
OPS_DIR = Path("/work/ops/step3_biptr_v2_20261202")
HOLDOUT_PATH = OPS_DIR / "eval_holdout_intervals.json"


def merge_intervals(iv_list: List[Tuple[int, int]]) -> Tuple[List[int], List[int]]:
    if not iv_list:
        return [], []
    iv_sorted = sorted(iv_list)
    starts, ends = [], []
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


def rank_hash(seed_tag: str, rn: int) -> str:
    return hashlib.sha256(f"{seed_tag}:{rn}".encode()).hexdigest()


def main():
    assert os.environ.get("B6_OBS_CACHE_REQUIRE_PREBUILT") == "1"
    OPS_DIR.mkdir(parents=True, exist_ok=True)
    cache = b6_obs_cache.ObsCache(CACHE_DIR, require_prebuilt=True)
    con = duckdb.connect(CORPUS_DB, read_only=True)

    # 1. Holdout intervals (cohort180 + dev48 + COHORT_E12 + twin rns)
    holdout_raw: Dict[Tuple[str, str], List[Tuple[int, int]]] = collections.defaultdict(list)
    holdout_rows = json.loads(HOLDOUT_PATH.read_text())
    e12_rns = set()
    for row in holdout_rows:
        if row.get("species") and row.get("chromosome") and row.get("start") is not None and row.get("fin") is not None:
            holdout_raw[(row["species"], row["chromosome"])].append((int(row["start"]), int(row["fin"])))
        if row.get("rn") is not None:
            e12_rns.add(int(row["rn"]))
            e12_rns.add(int(row["rn"]) + 1)
    if e12_rns:
        ph = ",".join(str(r) for r in sorted(e12_rns))
        for sp, ch, ws, we in con.execute(
            f"SELECT species_id, chromosome, start, fin FROM geneList WHERE rn IN ({ph})"
        ).fetchall():
            holdout_raw[(sp, ch)].append((int(ws), int(we)))

    # 2. T1 exclusion intervals for split = 'train'
    train_excl: Dict[Tuple[str, str], List[Tuple[int, int]]] = collections.defaultdict(list, {k: list(v) for k, v in holdout_raw.items()})
    for sp, ch, ws, we in con.execute("SELECT species_id, chromosome, start, fin FROM geneList WHERE split != 'train'").fetchall():
        train_excl[(sp, ch)].append((int(ws), int(we)))
    for sp, ch, s0, e0 in con.execute("SELECT species_id, chromosome, start0, end0 FROM tile_blocks WHERE split IS DISTINCT FROM 'train'").fetchall():
        train_excl[(sp, ch)].append((int(s0), int(e0)))
    train_excl_merged = {k: merge_intervals(v) for k, v in train_excl.items()}

    train_tb_set = {
        int(r[0])
        for r in con.execute("""
            SELECT DISTINCT g.rn
            FROM geneList g
            JOIN tile_blocks tb
              ON g.species_id = tb.species_id AND g.chromosome = tb.chromosome
             AND g.start < tb.end0 AND tb.start0 < g.fin
            WHERE g.split = 'train' AND tb.split = 'train'
        """).fetchall()
    }

    # window_genes T1c exclusion for split = 'train' (forward & RC share wg via window_id + is_rc)
    bad_train_wg = {
        int(r[0])
        for r in con.execute("""
            SELECT DISTINCT g.rn
            FROM geneList g
            JOIN window_genes wg
              ON wg.species_id = g.species_id AND wg.window_id = g.gene_id AND wg.is_rc = g.is_rc
            LEFT JOIN gene_split gs
              ON gs.species_id = wg.species_id AND gs.gene_id = wg.gene_id
            WHERE g.split = 'train' AND gs.split IS DISTINCT FROM 'train'
        """).fetchall()
    }
    print(f"bad_train_wg rns: {len(bad_train_wg)} | train_tb_set: {len(train_tb_set)}", flush=True)

    cols = {r[1] for r in con.execute("PRAGMA table_info('geneList')").fetchall()}
    w_cond = "COALESCE(train_weight, 1.0) > 0" if "train_weight" in cols else "TRUE"

    train_candidates = con.execute(f"""
        SELECT rn, species_id, chromosome, start, fin, (fin - start) AS L, is_rc
        FROM geneList
        WHERE split = 'train'
          AND (fin - start) IN (30720, 61440, 129024)
          AND length(sequence) = (fin - start)
          AND gff IS NOT NULL AND gff != ''
          AND {w_cond}
        ORDER BY rn
    """).fetchall()

    train_rns: List[int] = []
    train_by_tier = collections.Counter()
    train_by_sp = collections.Counter()
    train_skipped = 0
    for rn, sp, ch, ws, we, L, is_rc in train_candidates:
        rn_i = int(rn)
        if rn_i not in train_tb_set or rn_i in bad_train_wg or overlaps_merged(train_excl_merged, sp, ch, int(ws), int(we)):
            train_skipped += 1
            continue
        train_rns.append(rn_i)
        train_by_tier[str(int(L))] += 1
        train_by_sp[sp] += 1
    assert len(train_rns) >= 185000, f"Unexpectedly few train rows: {len(train_rns)}"

    # 3. T1-clean valid_clean_240 (all unseen coding T1-clean + stratified unseen <empty>, 0 holdout/train overhang)
    valid_excl: Dict[Tuple[str, str], List[Tuple[int, int]]] = collections.defaultdict(list, {k: list(v) for k, v in holdout_raw.items()})
    for sp, ch, ws, we in con.execute("SELECT species_id, chromosome, start, fin FROM geneList WHERE split != 'valid'").fetchall():
        valid_excl[(sp, ch)].append((int(ws), int(we)))
    for sp, ch, s0, e0 in con.execute("SELECT species_id, chromosome, start0, end0 FROM tile_blocks WHERE split IS DISTINCT FROM 'valid'").fetchall():
        valid_excl[(sp, ch)].append((int(s0), int(e0)))
    valid_excl_merged = {k: merge_intervals(v) for k, v in valid_excl.items()}

    valid_tb_set = {
        int(r[0])
        for r in con.execute("""
            SELECT DISTINCT g.rn
            FROM geneList g
            JOIN tile_blocks tb
              ON g.species_id = tb.species_id AND g.chromosome = tb.chromosome
             AND g.start < tb.end0 AND tb.start0 < g.fin
            WHERE g.split = 'valid' AND g.is_rc = FALSE AND tb.split = 'valid'
        """).fetchall()
    }
    has_valid_wg = {
        int(r[0])
        for r in con.execute("""
            SELECT DISTINCT g.rn
            FROM geneList g
            JOIN window_genes wg
              ON wg.species_id = g.species_id AND wg.window_id = g.gene_id AND wg.is_rc = FALSE
            WHERE g.split = 'valid' AND g.is_rc = FALSE
        """).fetchall()
    }
    bad_valid_wg = {
        int(r[0])
        for r in con.execute("""
            SELECT DISTINCT g.rn
            FROM geneList g
            JOIN window_genes wg
              ON wg.species_id = g.species_id AND wg.window_id = g.gene_id AND wg.is_rc = FALSE
            LEFT JOIN gene_split gs
              ON gs.species_id = wg.species_id AND gs.gene_id = wg.gene_id
            WHERE g.split = 'valid' AND g.is_rc = FALSE AND gs.split IS DISTINCT FROM 'valid'
        """).fetchall()
    }

    valid_coding_cands = con.execute("""
        SELECT rn, species_id, chromosome, start, fin, (fin - start) AS L
        FROM geneList
        WHERE split = 'valid' AND is_rc = FALSE
          AND (fin - start) IN (30720, 61440, 129024)
          AND length(sequence) = (fin - start)
          AND gff IS NOT NULL AND gff != '' AND gff != '<empty>'
        ORDER BY rn
    """).fetchall()

    valid_by_tier = collections.Counter()
    valid_by_sp = collections.Counter()
    valid_coding: List[int] = []
    valid_coding_tiers = set()
    for rn, sp, ch, ws, we, L in valid_coding_cands:
        rn_i = int(rn)
        if (
            rn_i not in valid_tb_set
            or rn_i not in has_valid_wg
            or rn_i in bad_valid_wg
            or overlaps_merged(valid_excl_merged, sp, ch, int(ws), int(we))
        ):
            continue
        valid_coding.append(rn_i)
        valid_coding_tiers.add(int(L))
        valid_by_tier[str(int(L))] += 1
        valid_by_sp[sp] += 1
    assert len(valid_coding) >= 180, len(valid_coding)
    assert valid_coding_tiers == {30720, 61440, 129024}, valid_coding_tiers

    valid_empty_cands = con.execute("""
        SELECT rn, species_id, chromosome, start, fin, (fin - start) AS L
        FROM geneList
        WHERE split = 'valid' AND is_rc = FALSE
          AND (fin - start) IN (30720, 61440, 129024)
          AND length(sequence) = (fin - start)
          AND gff = '<empty>'
        ORDER BY rn
    """).fetchall()

    empty_buckets = collections.defaultdict(list)
    for rn, sp, ch, ws, we, L in valid_empty_cands:
        rn_i = int(rn)
        if rn_i not in valid_tb_set or overlaps_merged(valid_excl_merged, sp, ch, int(ws), int(we)):
            continue
        empty_buckets[(sp, int(L))].append((rank_hash("step3_valid_empty_20261202", rn_i), rn_i, sp, int(L)))
    for k in empty_buckets:
        empty_buckets[k].sort(key=lambda x: x[0])

    target_valid = 240
    valid_rns = list(valid_coding)
    keys = sorted(empty_buckets.keys())
    ptrs = {k: 0 for k in keys}
    while len(valid_rns) < target_valid:
        progressed = False
        for k in keys:
            if len(valid_rns) >= target_valid:
                break
            if ptrs[k] < len(empty_buckets[k]):
                _, rn_i, sp, L = empty_buckets[k][ptrs[k]]
                ptrs[k] += 1
                valid_rns.append(rn_i)
                valid_by_tier[str(L)] += 1
                valid_by_sp[sp] += 1
                progressed = True
        if not progressed:
            break
    n_valid_coding = len(valid_coding)
    n_valid_empty = len(valid_rns) - n_valid_coding
    assert len(valid_rns) == target_valid, len(valid_rns)
    assert len(valid_rns) % 4 == 0
    assert set(train_rns).isdisjoint(set(valid_rns))
    con.close()

    manifest = {
        "schema": "step3_t1_clean_indices_v1",
        "n_train": len(train_rns),
        "n_train_skipped_excl": train_skipped,
        "train_by_tier": dict(train_by_tier),
        "train_by_species": dict(train_by_sp),
        "n_valid_clean": len(valid_rns),
        "n_valid_coding": n_valid_coding,
        "n_valid_empty": n_valid_empty,
        "valid_by_tier": dict(valid_by_tier),
        "valid_by_species": dict(valid_by_sp),
        "train_rns": train_rns,
        "valid_rns": valid_rns,
    }
    out_path = OPS_DIR / "step3_t1_clean_indices.json"
    out_bytes = (json.dumps(manifest) + "\n").encode()
    out_path.write_bytes(out_bytes)
    idx_sha = hashlib.sha256(out_bytes).hexdigest()

    summary = {k: v for k, v in manifest.items() if k not in ("train_rns", "valid_rns")}
    summary["indices_sha256"] = idx_sha
    (OPS_DIR / "step3_t1_clean_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("STEP3_MANIFEST_DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
