"""Evaluate one locked precision policy. No target labels are used in selection."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np

from ep4_precision import (CU, CostScore, DETECTOR_SHA, covered, det, key, pilot, rank, read_frozen,
                           reference_bases)


def policy(path, digest, detector):
    if CU.file_sha256(path) != digest:
        raise ValueError("Precision policy digest changed")
    doc = json.loads(path.read_text())
    if (doc["detector_sha256"] != DETECTOR_SHA or doc["k5_sha256"] != det.FROZEN
            or doc["train_sha256"] != rank.PANEL_SHA or doc["features"] != list(det.FEATURES)
            or doc["selected"] != max(doc["trials"], key=key)):
        raise ValueError("Incompatible precision policy")
    winner = doc["selected"]
    source, factor = winner["cost"], winner["multiplier"]
    if not ((source == "none" and factor == 0) or
            (source in ("expected", "length") and factor in (1, 2, 4))):
        raise ValueError("Unknown scoring rule")
    coverage = rank.LinearScores(**doc["coverage"]) if source == "expected" else None
    threshold = winner["cutoff"]
    if threshold is not None and not np.isfinite(threshold):
        raise ValueError("Nonfinite cutoff")
    return det.Additions(CostScore(detector, coverage, factor), dict(strict=False, cutoff=threshold))


def addition_stats(examples, model):
    counts = Counter(added=0, added_bp=0, matched_bp=0, zero_overlap=0, exact=0,
                     extra_in_empty=0, new_empty_errors=0)
    for pool, gold, _ in examples:
        ref = reference_bases(gold)
        prior = {c.key for c in pool if c.selected}
        chosen = model.pick(pool)
        new = {c.key for c in chosen}
        if not prior <= new or len(new) != len(chosen):
            raise ValueError("Lost original or duplicated call")
        if not gold:
            counts["extra_in_empty"] += len(new-prior)
            counts["new_empty_errors"] += int(bool(new) and not prior)
        for c in chosen:
            if c.key in prior:
                continue
            overlap = covered(ref, c.key)
            counts.update(added=1, added_bp=c.gene[5], matched_bp=overlap,
                          zero_overlap=int(not overlap), exact=int(c.key in gold))
    counts["unmatched_bp"] = counts["added_bp"] - counts["matched_bp"]
    return dict(counts)


def passes(base, current, previous):
    return (det.promising(base, current) and current["all"]["bp_p"] > previous["all"]["bp_p"]
            and all(current["additions"][k] < previous["additions"][k]
                    for k in ("unmatched_bp", "zero_overlap")))


def require_pass(doc, digest):
    if doc["panel"] != "dev" or doc["policy_sha256"] != digest or doc["passed"] is not True:
        raise ValueError("A passing development result for this policy is required")


def evaluate(args):
    if args.panel == "holdout":
        require_pass(json.loads((args.out / "dev.json").read_text()), args.sha256)
    tag = args.panel
    out = args.out / (tag + ".json")
    if out.exists():
        raise FileExistsError(out)
    cache = args.cache
    k5, detector, prior = read_frozen(args.previous, cache)
    current = policy(args.policy, args.sha256, detector)
    expected, ev = rank.BENCHMARKS[tag]
    meta = json.loads((cache / "meta.json").read_text())
    if (CU.file_sha256(args.jsonl) != expected or meta["bundle_jsonl_sha256"] != expected
            or meta["ev_npz_sha256"] != ev or meta["n_rows"] != 102):
        raise ValueError("Wrong evaluation data or cache")
    rows = [json.loads(line) for line in args.jsonl.read_text().splitlines()]
    if len(rows) != 102 or len({r["rn"] for r in rows}) != 102:
        raise ValueError("Wrong or repeated evaluation IDs")
    with ProcessPoolExecutor(4) as workers:
        examples = list(workers.map(det.decode, rows, repeat(cache), repeat(k5), chunksize=2))
    base = pilot.evaluate(rows, examples)
    target = (118/356, 113) if tag == "dev" else (130/317, 108)
    if (base["all"]["tx_f1"], base["all"]["ref_hits"]) != target:
        raise ValueError("Frozen K=5 baseline changed")

    def score(model):
        result = pilot.evaluate(rows, examples, model)
        added = addition_stats(examples, model)
        if (result["all"]["pred_genes"] != base["all"]["pred_genes"] + added["added"]
                or result["all"]["gained_exact"] != added["exact"] or result["all"]["lost_exact"]):
            raise ValueError("Inconsistent rendered predictions")
        return dict(result, additions=added)

    updated = score(current)
    report = dict(panel=tag, policy_sha256=args.sha256, input_sha256=expected, k5=base, updated=updated)
    if tag == "dev":
        previous = score(det.Additions(detector, prior))
        a = previous["additions"]
        if (a["added"], a["exact"], a["zero_overlap"], a["unmatched_bp"]) != (22, 9, 11, 14307):
            raise ValueError("Prior detector did not reproduce")
        report.update(previous=previous, passed=passes(base, updated, previous))
    else:
        report["no_regression"] = updated["all"]["tx_f1"] >= base["all"]["tx_f1"]
    CU.write_json_atomic(out, report)
    print("PRECISION_EVAL_DONE", tag, updated["all"], updated["additions"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("previous", "policy", "cache", "jsonl", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--panel", choices=["dev", "holdout"], required=True)
    evaluate(parser.parse_args())
