"""Fail-closed export of the complete Step 3 training manifest into length buckets."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import chain
import json
from pathlib import Path

import numpy as np

import _dag_cache_utils as CU
import rank_panel

CORPUS_SHA = "6583b1b202c4c5b93b88f893e6c15f267a5ec54f0c2db675b29466071f15111c"
SIZES = {30720: 94780, 61440: 60743, 129024: 35285}
PANELS = {
    "valid240": ("step4_eval_bundles/valid_clean_240.jsonl",
                 "b1657d9f41b6cec11f3725b00fa64048d030ca1a27b312f8583960ca774f2118"),
    "cohort180": ("step1_bench_20261201/cohort180.jsonl",
                  "7bb1468694027bf8c2bf7c587738009331e08ad78c54e3e17f81554575221a81"),
    "dev": ("step4_eval_bundles/clean_eval_20261205/dev_multitier_t1clean_ev.jsonl",
            "7fb1043939de0bd52209ff7f6e605dddd931ee853baa734c2b43401e0f4ce5da"),
    "holdout": ("step4_eval_bundles/clean_eval_20261205/holdout_multitier_t1clean_fresh_ev.jsonl",
                "a22e4bfc68e5baab51cbeb496ecd8d9dd95e8ca599a9a1eae0afa14c1fec25a5"),
}


def panel(a2, name):
    rel, sha = PANELS[name]
    path = a2 / rel
    if CU.file_sha256(path) != sha:
        raise ValueError(f"Benchmark changed: {name}")
    return [json.loads(line) for line in path.read_text().splitlines()]


def audit(rows, ids, held):
    if len(rows) != len(ids) or {r[0] for r in rows} != ids:
        raise ValueError("Missing, unknown or duplicate training IDs")
    metadata = (dict(rn=i, species=s, chromosome=c, start=a, fin=b) for i,s,c,a,b in rows)
    rank_panel.check_disjoint(metadata, chain.from_iterable(held))
    return dict(Counter(b-a for _,_,_,a,b in rows))


def write_parts(root, rows, rows_per_file=192):
    buckets = defaultdict(list)

    def save(buf):
        i, dna, gff = zip(*buf)
        path = root / f"{len(dna[0])}_{i[0]}.npz"
        if path.exists():
            raise FileExistsError(path)
        CU.savez_atomic(path, ids=np.asarray(i), sequence=np.asarray(dna, dtype="S"),
                        labels=np.frombuffer(json.dumps(gff).encode(), dtype=np.uint8))
        return dict(file=path.name, rows=len(buf), bp=len(dna[0]), sha256=CU.file_sha256(path))

    for row in rows:
        buf = buckets[len(row[1])]
        buf.append(row)
        if len(buf) == rows_per_file:
            yield save(buf)
            buf.clear()
    for buf in buckets.values():
        if buf:
            yield save(buf)


def read_part(root, record):
    path = root / record["file"]
    if CU.file_sha256(path) != record["sha256"]:
        raise ValueError(f"Input hash changed: {path}")
    with np.load(path, allow_pickle=False) as z:
        ids, dna, gff = z["ids"], z["sequence"], json.loads(z["labels"].tobytes())
    if not (len(ids) == len(dna) == len(gff) == record["rows"] and dna.dtype.itemsize == record["bp"]):
        raise ValueError(f"Incorrect input part: {path}")
    return ids, dna, gff


def run(args):
    import duckdb
    if CU.file_sha256(args.indices) != rank_panel.INDEX_SHA or CU.file_sha256(args.db) != CORPUS_SHA:
        raise ValueError("Unexpected training corpus or manifest")
    manifest = json.loads(args.indices.read_text())
    ids = set(manifest["train_rns"])
    if len(ids) != len(manifest["train_rns"]) or len(ids) != sum(SIZES.values()):
        raise ValueError("Step 3 manifest differs from the registered population")
    con = duckdb.connect(str(args.db), read_only=True, config={"threads": 1, "memory_limit": "4GB"})
    rows = [r for r in con.execute("SELECT rn,species_id,chromosome,start,fin FROM geneList WHERE split='train'").fetchall()
            if r[0] in ids]
    if audit(rows, ids, [panel(args.a2, name) for name in PANELS]) != SIZES:
        raise ValueError("Length counts differ")
    if dict(Counter(r[1] for r in rows)) != manifest["train_by_species"]:
        raise ValueError("Species counts differ")
    print("Verified IDs, intervals and species", len(ids), flush=True)
    lengths = {i:b-a for i,_,_,a,b in rows}
    args.out.mkdir(parents=True, exist_ok=False)

    def records():
        query = con.execute("SELECT rn,sequence,gff FROM geneList WHERE split='train'")
        while block := query.fetchmany(96):
            for i, seq, gff in block:
                if i not in ids:
                    continue
                if len(seq) != lengths.pop(i) or not gff:
                    raise ValueError(f"Invalid training row {i}")
                yield i, seq, gff

    parts = []
    for part in write_parts(args.out, records()):
        parts.append(part)
        if len(parts) % 100 == 0:
            print(len(parts), "parts", flush=True)
    con.close()
    if lengths or sum(r["rows"] for r in parts) != len(ids):
        raise ValueError("Training export incomplete")
    CU.write_json_atomic(args.out/"manifest.json",
                         dict(parts=parts, counts=SIZES, database=CORPUS_SHA, indices=rank_panel.INDEX_SHA))
    print("ALL_TRAIN_ROWS_EXPORTED", len(ids), len(parts), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("db", "indices", "a2", "out"):
        ap.add_argument("--"+name, type=Path, required=True)
    run(ap.parse_args())
