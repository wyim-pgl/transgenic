"""Select the registered 2,304-window pilot from the frozen Step 2.5 train set."""
import argparse
import json
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

import numpy as np

import _dag_cache_utils as CU


TRAIN_SHA = "8a7414f2c67e94d4a04489df723f6c7b6ed68c8f1e1504dea4dc6c183108ed57"
INDEX_SHA = "3403df301351439cc921dc7b0599f6e528d9853e59eadaf5dfc6336871be53f1"
EVIDENCE_SHA = "c12e792ff77b69282ab92909ab57bc80e11d041f4f89d6a3b773fab9af1ccb65"


def _overlaps(row, intervals):
    spans = intervals.get((row["species"], row["chromosome"]), ())
    return any(row["start"] < end and row["fin"] > start for start, end in spans)


def select_panel(rows, train_ids, n):
    """Round robin across species. The source panel is already seeded and shuffled."""
    by_species = defaultdict(list)
    intervals = defaultdict(list)
    for row in rows:
        if row["rn"] not in train_ids:
            continue
        key = (row["species"], row["chromosome"])
        if key in (("Athaliana", "Chr4"), ("Athaliana", "Chr5")) or _overlaps(row, intervals):
            continue
        intervals[key].append((row["start"], row["fin"]))
        by_species[row["species"]].append(row)
    selected = []
    for batch in zip_longest(*(by_species[s] for s in sorted(by_species))):
        selected.extend(r for r in batch if r is not None)
        if len(selected) >= n:
            return selected[:n]
    raise ValueError(f"Only {len(selected)} nonoverlapping training windows for {n} requested")


def check_disjoint(rows, evaluation):
    ids = set()
    intervals = defaultdict(list)
    for row in evaluation:
        ids.add(row["rn"])
        intervals[row["species"], row["chromosome"]].append((row["start"], row["fin"]))
    for row in rows:
        if row["rn"] in ids or _overlaps(row, intervals):
            raise ValueError(f"Evaluation overlap at training row {row['rn']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a2", type=Path, required=True)
    parser.add_argument("--indices", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    data = args.a2 / "step25_gate_20261202/data"
    panels = args.a2 / "step4_eval_bundles"
    clean = panels / "clean_eval_20261205"
    source = data / "train_step25_10000.jsonl"
    evidence = data / "evidence_train10k_sparse.npz"
    for path, digest in ((source, TRAIN_SHA), (evidence, EVIDENCE_SHA), (args.indices, INDEX_SHA)):
        if CU.file_sha256(path) != digest:
            raise ValueError(f"Training input digest mismatch: {path}")

    ids = set(json.loads(args.indices.read_text())["train_rns"])
    with source.open() as stream:
        rows = select_panel(map(json.loads, stream), ids, 2304)
    selected = {r["rn"] for r in rows}
    with np.load(evidence, allow_pickle=False) as archive:
        if len(selected) != len(rows) or not selected.issubset(archive["rns"].tolist()):
            raise ValueError("Training IDs are duplicated or lack evidence")

    excluded = {}
    for path in (clean / "dev_multitier_t1clean_ev.jsonl", clean / "holdout_multitier_t1clean_fresh_ev.jsonl",
                 panels / "valid_clean_240.jsonl", panels / "test_t1_clean_multitier.jsonl",
                 args.a2 / "step1_bench_20261201/cohort180.jsonl", data / "dev_valid_48.jsonl"):
        with path.open() as stream:
            check_disjoint(rows, map(json.loads, stream))
        excluded[path.name] = CU.file_sha256(path)

    target = args.out_dir / "train.jsonl"
    contents = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    if target.exists() and target.read_text() != contents:
        raise FileExistsError(target)
    CU.write_text_atomic(target, contents)
    report = dict(n=len(rows), training_sha256=CU.file_sha256(target), source_sha256=TRAIN_SHA,
                  indices_sha256=INDEX_SHA, evidence_sha256=EVIDENCE_SHA, disjoint_from=excluded,
                  empty=sum(r["gff"] == "<empty>" for r in rows),
                  by_species=dict(Counter(r["species"] for r in rows)))
    CU.write_json_atomic(args.out_dir / "panel.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
