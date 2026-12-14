"""Train/dev-only audit of nonpositive-gain candidates outside frozen K=5 calls."""
from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import groupby, repeat
from pathlib import Path

import numpy as np

import _dag_cache_utils as CU
import dag_rank as rank
import run_ep4_ranking as pilot
import step2_dag_decoder as dag


FROZEN = "a00e908a3e407a6286d7ba89fa76fd2293468cd1e608991854d438782f546fbd"
CFG = pilot.CONFIG
RELAXED = replace(CFG, min_p_cds_same=0.0, max_p_ig=1.0)
FEATURES = tuple({"log_gain": "log_deficit", "gain_per_bp": "deficit_per_bp"}.get(f, f)
                 for f in rank.FEATURES)


def partition(rows):
    return [row for i, row in enumerate(rows) if i % 5 != 4], rows[4::5]


def free_span(left, right, occupied):
    return all(right <= c.gene[2][0][0] or left >= c.gene[2][-1][1] for c in occupied)


def excluded(seq, seg, bnd, existing):
    """Recover raw paths for diagnostics without relaxing the production filters."""
    probs = dag.segment_probabilities(seg)
    n = len(seq)
    results = []
    for strand in ("+", "-"):
        dna, cds, intron, roles, _ = dag.build_strand_view(seq, seg, bnd, strand, CFG)
        paths = []
        dag.solve_strand_dag(dna, cds, intron, roles, CFG, top_k=5, candidates=paths)
        for path in paths:
            if path.rank == 1:
                best = path.total
            if path.gain > 0:
                continue
            left, right = path.exons[0][0], path.exons[-1][1]
            if strand == "-":
                left, right = n - right, n - left
            if not free_span(left, right, existing):
                continue
            # Compute the two segment probabilities for a path below the normal score cutoff.
            raw = dag.filter_path(1.0, path.exons, strand, probs, RELAXED)
            if raw is None:
                raise ValueError("Unexpected rejection of a raw length-valid path")
            gene = (path.gain, *raw[1:])
            # The deficit is nonnegative. Keep the actual marginal score on the gene.
            features = rank._features(gene, replace(path, gain=-path.gain), best, cds, intron, roles)
            results.append(rank.Candidate(gene, path.rank, False, features))
    return results


def decode(row, cache, frozen):
    seq = row["sequence"]
    with np.load(cache / "de_novo" / f"rn_{row['rn']}.npz", allow_pickle=False) as data:
        seg, bnd = data["seg_logits"], data["bnd_logits"]
    base = frozen.pick(rank.propose(seq, seg, bnd, CFG, frozen.top_k))
    gsf = dag.render_genes([c.gene for c in base], CFG)[0]
    keys = pilot.S4.gsf_cds_structures(gsf, pilot.rb)[1]
    fixed = [replace(c, selected=True) for c in base if c.key in keys]
    if rank.render_baseline(fixed, CFG)[0] != gsf:
        raise ValueError("Frozen K=5 prediction changed")
    options = excluded(seq, seg, bnd, fixed)
    labels = pilot.S4.gsf_cds_structures(row["gff"], pilot.rb)[1]
    if (row["gff"] == pilot.rb.EMPTY) != (not labels):
        raise ValueError("Unexpected empty-window definition")
    return fixed + options, labels, None


def greedy(options, model, strict):
    """Keep an ordered, nonoverlapping set. Any cutoff retains a prefix of this list."""
    if strict:
        options = [c for c in options if c.gene[3] >= CFG.min_p_cds_same and c.gene[4] <= CFG.max_p_ig]
    scores = model.score(options)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite addition score")
    ordered = sorted(zip(scores, options, strict=True),
                     key=lambda pair: (-pair[0], pair[1].gene[2][0][0], pair[1].gene[2][-1][1],
                                       pair[1].gene[1], pair[1].gene[2]))
    chosen = []
    for score, c in ordered:
        if free_span(c.gene[2][0][0], c.gene[2][-1][1], (item for _, item in chosen)):
            chosen.append((float(score), c))
    return chosen


def calibrate(examples, model):
    """Optimize micro F1 using only reserved training rows. Stop before a new empty error."""
    ref = sum(len(gold) for _, gold, _ in examples)
    calls = [{c.key for c in pool if c.selected} for pool, _, _ in examples]
    pred = sum(map(len, calls))
    tp = sum(len(keys & ex[1]) for keys, ex in zip(calls, examples, strict=True))
    initial = 2 * tp / (pred + ref) if pred + ref else 0.0
    best = dict(strict=True, cutoff=None, tx_f1=initial, added=0, tp=tp)
    for strict in (True, False):
        events = []
        for fixed, (pool, gold, _) in zip(calls, examples, strict=True):
            options = [c for c in pool if not c.selected]
            for score, c in greedy(options, model, strict):
                events.append((score, c.key in gold, not gold and not fixed))
        added = correct = 0
        for score, tied in groupby(sorted(events, reverse=True), key=lambda e: e[0]):
            block = list(tied)
            if any(new_empty for _, _, new_empty in block):
                break
            added += len(block)
            correct += sum(match for _, match, _ in block)
            f1 = 2 * (tp + correct) / (ref + pred + added)
            if (f1, -added, strict) > (best["tx_f1"], -best["added"], best["strict"]):
                best = dict(strict=strict, cutoff=score, tx_f1=f1, added=added, tp=tp + correct)
    return {**best, "base_tx_f1": initial, "base_tp": tp, "base_pred": pred, "ref": ref}


class Additions:
    def __init__(self, model, plan):
        self.model = model
        self.plan = plan

    def pick(self, pool):
        existing = [c for c in pool if c.selected]
        cutoff = self.plan["cutoff"]
        if cutoff is None:
            return existing
        options = [c for c in pool if not c.selected]
        more = greedy(options, self.model, self.plan["strict"])
        return existing + [c for score, c in more if score >= cutoff]


def promising(base, after):
    a, b = base["all"], after["all"]
    return (not b["lost_exact"] and b["tx_f1"] > a["tx_f1"] and b["ref_hits"] > a["ref_hits"]
            and b["emp_fp"] <= a["emp_fp"] and b["ic_f1"] >= a["ic_f1"] - 0.005
            and after["tier_129024"]["tx_f1"] >= base["tier_129024"]["tx_f1"])


def run(args):
    train = pilot.read_panel(args.train_jsonl, args.train_cache, "train")
    dev = pilot.read_panel(args.dev_jsonl, args.dev_cache, "dev")
    pilot.rank_panel.check_disjoint(train, dev)
    metadata = json.loads((args.train_cache / "meta.json").read_text())
    frozen = rank.load_ranker(args.frozen, CFG, metadata, FROZEN)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    fit_rows, reserve_rows = partition(train)
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        def collect(rows, cache):
            return workers.map(decode, rows, repeat(cache), repeat(frozen), chunksize=4)

        examples = []
        for pool, gold, _ in collect(fit_rows, args.train_cache):
            examples.append(([c for c in pool if not c.selected], gold, None))
            if len(examples) % 128 == 0:
                print("Fit windows", len(examples), flush=True)
        counts = dict(candidates=sum(len(pool) for pool, _, _ in examples),
                      exact=sum(c.key in gold for pool, gold, _ in examples for c in pool))
        print("Training on", len(examples), counts, flush=True)
        model = rank.fit(examples, 0.0)
        del examples
        reserve = list(collect(reserve_rows, args.train_cache))
        plan = calibrate(reserve, model)
        del reserve
        lock = args.out_dir / "training_decision.json"
        CU.write_json_atomic(lock, dict(frozen_sha256=FROZEN, train_sha256=rank.PANEL_SHA,
                             fit_windows=len(fit_rows), reserved_windows=len(reserve_rows), fit_counts=counts,
                             features=list(FEATURES), model=asdict(model), calibration=plan))
        print("Training decision", CU.file_sha256(lock), plan, flush=True)
        dev_examples = list(collect(dev, args.dev_cache))
    base = pilot.evaluate(dev, dev_examples)
    if (base["all"]["ref_hits"] != 113 or base["all"]["emp_fp"] != 2
            or not math.isclose(base["all"]["tx_f1"], 118 / 356, abs_tol=1e-12)):
        raise ValueError("Frozen K=5 reference mismatch")
    add = Additions(model, plan)
    for pool, _, _ in dev_examples:
        chosen = add.pick(pool)
        gsf = dag.render_genes([c.gene for c in chosen], CFG)[0]
        keys = pilot.S4.gsf_cds_structures(gsf, pilot.rb)[1]
        if keys != {c.key for c in chosen} or not {c.key for c in pool if c.selected} <= keys:
            raise ValueError("A frozen or added call was lost")
    after = pilot.evaluate(dev, dev_examples, add)
    report = dict(scope="dev_only", dev_sha256=rank.DEV_SHA, decision_sha256=CU.file_sha256(lock),
                  base=base, with_additions=after, promising=promising(base, after))
    CU.write_json_atomic(args.out_dir / "dev_detection.json", report)
    print("DEV_DETECTION_DIAGNOSTIC_DONE", report["promising"], after["all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train-jsonl", "train-cache", "dev-jsonl", "dev-cache", "frozen", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    run(parser.parse_args())
