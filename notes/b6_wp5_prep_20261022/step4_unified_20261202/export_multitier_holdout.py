"""Export T1-clean multi-tier (30k/61k/129k) valid_clean & test_clean evaluation bundles with evidence + FASTA.

Run on DeltaAI or pronghorn (where corpus/b5_full_b6_v1.db + obs_cache/train_v1 reside):
  python export_multitier_holdout.py --corpus ... --cache ... --manifest ... --out-dir ...
Produces portable .jsonl, _ev.npz, and .fa (for Helixer) usable on pgl-gpu, DeltaAI, or CloudBank EC2.
"""
from __future__ import annotations

import argparse
import bisect
import collections
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import duckdb
import numpy as np


def merge_intervals(iv_list: List[Tuple[int, int]]) -> Tuple[List[int], List[int]]:
    if not iv_list:
        return [], []
    iv_sorted = sorted(iv_list)
    starts, ends = [], []
    cs, ce = iv_sorted[0]
    for s, e in iv_sorted[1:]:
        if s <= ce:
            ce = max(ce, e)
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


def select_t1_clean_test_rns(con, holdout_path: Path, max_per_tier: int = 40, empty_per_tier: int = 4) -> List[int]:
    """Select stratified T1-clean forward-strand test windows across 30720, 61440, 129024."""
    excl_raw: Dict[Tuple[str, str], List[Tuple[int, int]]] = collections.defaultdict(list)
    if holdout_path.is_file():
        for row in json.loads(holdout_path.read_text()):
            if row.get("species") and row.get("chromosome") and row.get("start") is not None and row.get("fin") is not None:
                excl_raw[(row["species"], row["chromosome"])].append((int(row["start"]), int(row["fin"])))
    for sp, ch, ws, we in con.execute("SELECT species_id, chromosome, start, fin FROM geneList WHERE split != 'test'").fetchall():
        excl_raw[(sp, ch)].append((int(ws), int(we)))
    for sp, ch, s0, e0 in con.execute("SELECT species_id, chromosome, start0, end0 FROM tile_blocks WHERE split IS DISTINCT FROM 'test'").fetchall():
        excl_raw[(sp, ch)].append((int(s0), int(e0)))
    excl_merged = {k: merge_intervals(v) for k, v in excl_raw.items()}

    test_tb = {
        int(r[0])
        for r in con.execute("""
            SELECT DISTINCT g.rn
            FROM geneList g JOIN tile_blocks tb
              ON g.species_id = tb.species_id AND g.chromosome = tb.chromosome
             AND g.start < tb.end0 AND tb.start0 < g.fin
            WHERE g.split = 'test' AND g.is_rc = FALSE AND tb.split = 'test'
        """).fetchall()
    }
    has_wg = {
        int(r[0])
        for r in con.execute("""
            SELECT DISTINCT g.rn
            FROM geneList g JOIN window_genes wg
              ON wg.species_id = g.species_id AND wg.window_id = g.gene_id AND wg.is_rc = FALSE
            WHERE g.split = 'test' AND g.is_rc = FALSE
        """).fetchall()
    }
    bad_wg = {
        int(r[0])
        for r in con.execute("""
            SELECT DISTINCT g.rn
            FROM geneList g JOIN window_genes wg
              ON wg.species_id = g.species_id AND wg.window_id = g.gene_id AND wg.is_rc = FALSE
            LEFT JOIN gene_split gs ON gs.species_id = wg.species_id AND gs.gene_id = wg.gene_id
            WHERE g.split = 'test' AND g.is_rc = FALSE AND gs.split IS DISTINCT FROM 'test'
        """).fetchall()
    }

    cands = con.execute("""
        SELECT rn, species_id, chromosome, start, fin, (fin - start) AS L, gff
        FROM geneList
        WHERE split = 'test' AND is_rc = FALSE
          AND (fin - start) IN (30720, 61440, 129024)
          AND length(sequence) = (fin - start)
          AND gff IS NOT NULL AND gff != ''
        ORDER BY rn
    """).fetchall()

    coding_by_tier: Dict[int, List[Tuple[str, int]]] = collections.defaultdict(list)
    empty_by_tier: Dict[int, List[Tuple[str, int]]] = collections.defaultdict(list)
    for rn, sp, ch, ws, we, L, gff in cands:
        rn_i = int(rn)
        L_i = int(L)
        if overlaps_merged(excl_merged, sp, ch, int(ws), int(we)) or rn_i not in test_tb:
            continue
        digest = hashlib.sha256(f"step4_test:{rn_i}".encode()).hexdigest()
        if gff == "<empty>":
            empty_by_tier[L_i].append((digest, rn_i))
        else:
            if rn_i in has_wg and rn_i not in bad_wg:
                coding_by_tier[L_i].append((digest, rn_i))

    selected: List[int] = []
    for L_i in (30720, 61440, 129024):
        c_list = sorted(coding_by_tier[L_i])
        e_list = sorted(empty_by_tier[L_i])
        if max_per_tier > 0:
            c_list = c_list[:max_per_tier]
            e_list = e_list[:empty_per_tier]
        selected.extend(rn for _, rn in c_list)
        selected.extend(rn for _, rn in e_list)
    return selected


def export_rns(
    con,
    cache,
    ds,
    rns: List[int],
    tag: str,
    out_dir: Path,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{tag}.jsonl"
    npz_path = out_dir / f"{tag}_ev.npz"
    fa_path = out_dir / f"{tag}.fa"

    ev_dict = {}
    counts = collections.Counter()
    with open(jsonl_path, "w") as jf, open(fa_path, "w") as ff:
        for rn in rns:
            row = con.execute(
                "SELECT rn, species_id, chromosome, start, fin, sequence, gff, split FROM geneList WHERE rn = ?",
                [int(rn)],
            ).fetchone()
            if row is None:
                continue
            rn_i, sp, ch, ws, we, seq, gff_s, sp_split = row
            L = len(seq)
            lid = f"{sp}_{ch}_{ws}_{we}_rn{rn_i}"
            if sp_split != "test":
                sample = ds[(int(rn_i), 0)]
                tracks = np.asarray(sample["evidence_tracks"], dtype=np.float16)
                cpos = np.asarray(sample["chain_pos"], dtype=np.int64)
                cfeat = np.asarray(sample["chain_feat"], dtype=np.int16)
                cmsk = np.asarray(sample["chain_mask"], dtype=bool)
                n_chains = int(cmsk.sum())
                tracks_nz = int((tracks.sum(axis=-1) != 0).sum()) if tracks.size else 0
                ev_dict[f"{rn_i}_tracks"] = tracks
                ev_dict[f"{rn_i}_chain_pos"] = cpos
                ev_dict[f"{rn_i}_chain_feat"] = cfeat
                ev_dict[f"{rn_i}_chain_mask"] = cmsk
            else:
                # Corpus rule 4 forbids B6 obs_cache lookup on test split -> export de novo multi-tier JSONL + FASTA
                n_chains = 0
                tracks_nz = 0

            rec = {
                "rn": int(rn_i),
                "locus_id": lid,
                "species": sp,
                "chromosome": ch,
                "start": int(ws),
                "fin": int(we),
                "window_len": L,
                "split": sp_split,
                "sequence": seq,
                "gff": gff_s,
                "n_chains": n_chains,
                "tracks_nonzero_bp": tracks_nz,
            }
            jf.write(json.dumps(rec) + "\n")
            ff.write(f">{lid}\n{seq}\n")
            counts[f"L_{L}_{'empty' if gff_s == '<empty>' else 'coding'}"] += 1

    if ev_dict:
        np.savez_compressed(npz_path, **ev_dict)
    summary = {"tag": tag, "n_rows": len(rns), "counts": dict(sorted(counts.items()))}
    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"[Exported {tag}] rows={len(rns)} counts={dict(sorted(counts.items()))} -> {jsonl_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-dir", default="/work/repo")
    ap.add_argument("--config", default="/work/repo/configs/b6_400m_win_v3.json")
    ap.add_argument("--corpus", default="/work/b6_prep_20260925/corpus/b5_full_b6_v1.db")
    ap.add_argument("--cache", default="/work/b6_prep_20260925/obs_cache/train_v1")
    ap.add_argument("--manifest", default="/work/ops/step3_biptr_v2_20261202/step3_t1_clean_indices.json")
    ap.add_argument("--holdout", default="/work/ops/step3_biptr_v2_20261202/eval_holdout_intervals.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-test-per-tier", type=int, default=40)
    ap.add_argument("--empty-test-per-tier", type=int, default=4)
    ap.add_argument("--skip-valid", action="store_true")
    ap.add_argument("--skip-test", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.repo_dir) / "src"))
    sys.path.insert(0, args.repo_dir)
    os.environ["B6_OBS_CACHE_REQUIRE_PREBUILT"] = "1"
    from transgenic.datasets import b6_dataset
    from transgenic.evidence import b6_context, b6_obs_cache
    from transgenic.training import b6_runtime as rt

    cfg = rt.load_b6_config(args.config)
    cache = b6_obs_cache.ObsCache(args.cache, require_prebuilt=True)
    corpus = b6_context.B6Corpus(args.corpus, cache, expected_sha256=None)
    orig_cwd = os.getcwd()
    try:
        if (Path(args.repo_dir) / "HFmodels").is_dir():
            os.chdir(args.repo_dir)
        encode_dna = b6_dataset.hyena_char_encoder(cfg["encoder_model"])
    finally:
        os.chdir(orig_cwd)
    ds = b6_dataset.B6Dataset(corpus, cache, mode="valid_track", arm="B6", aug_seed=rt.AUG_SEED,
                              encode_dna=encode_dna, tokenize_gsf=None, training=False)

    con = duckdb.connect(args.corpus, read_only=True)
    out_dir = Path(args.out_dir)

    if not args.skip_valid:
        mf = json.loads(Path(args.manifest).read_text())
        valid_rns = [int(r) for r in mf["valid_rns"]]
        export_rns(con, cache, ds, valid_rns, "valid_clean_240", out_dir)

    if not args.skip_test:
        test_rns = select_t1_clean_test_rns(
            con, Path(args.holdout), max_per_tier=args.max_test_per_tier, empty_per_tier=args.empty_test_per_tier
        )
        export_rns(con, cache, ds, test_rns, "test_t1_clean_multitier", out_dir)


if __name__ == "__main__":
    main()
