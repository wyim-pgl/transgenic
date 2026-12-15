"""Select a precision-aware rule for disjoint extra calls on the two training partitions."""
from __future__ import annotations

import argparse
import json
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import groupby, repeat
from pathlib import Path

import numpy as np

import dag_rank as rank
import run_ep4_detection as det
from run_ep4_detection import CU, pilot

DETECTOR_SHA = "b81d9e067999f936424ae3c431aec39ebe923fb1bf2e269847d3d71a9d5e69bd"


def reference_bases(gold):
    return sorted({(st, pos) for st, exons in gold for a, b in exons for pos in range(a, b)})


def covered(ref, chain):
    st, exons = chain
    return sum(bisect_left(ref, (st, b)) - bisect_left(ref, (st, a)) for a, b in exons)


def fit_coverage(features, lengths, matched):
    """Fit the conditional fraction of matching bases with a binomial likelihood."""
    from scipy.optimize import minimize
    from scipy.special import expit

    if (features.shape != (len(lengths), len(det.FEATURES)) or lengths.shape != matched.shape
            or lengths.ndim != 1 or not np.isfinite(features).all() or np.any(lengths <= 0)
            or not np.all((0 <= matched) & (matched <= lengths))
            or not 0 < matched.sum() < lengths.sum()):
        raise ValueError("Invalid coverage training set")
    center, scale = features.mean(axis=0), features.std(axis=0)
    scale[scale < 1e-8] = 1
    x = (features - center) / scale
    weight = lengths / lengths.sum()
    target = matched / lengths

    def objective(coef):
        z = x @ coef[:-1] + coef[-1]
        penalty = 0.0001
        loss = weight @ (np.logaddexp(0.0, z) - target * z)
        residual = weight * (expit(z) - target)
        grad = x.T @ residual + penalty * coef[:-1]
        return loss + 0.5 * penalty * (coef[:-1] @ coef[:-1]), np.r_[grad, residual.sum()]

    result = minimize(objective, np.zeros(x.shape[1]+1), jac=True, method="L-BFGS-B",
                      options={"gtol": 1e-8, "ftol": 1e-12})
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Coverage fit failed: {result.message}")
    weights = result.x[:-1] / scale
    return rank.LinearScores(tuple(map(float, weights)), float(result.x[-1] - weights @ center))


@dataclass(frozen=True)
class CostScore:
    detector: rank.LinearScores
    coverage: rank.LinearScores | None
    multiplier: int

    def score(self, options):
        from scipy.special import expit

        value = self.detector.score(options)
        if not self.multiplier:
            return value
        cost = np.array([c.gene[5] for c in options], dtype=float)
        if self.coverage is not None:
            cost *= expit(-self.coverage.score(options))
        return value - self.multiplier * np.log1p(cost / 300)


@dataclass
class Counts:
    ref: int = 0
    pred: int = 0
    exact: int = 0
    ref_bp: int = 0
    pred_bp: int = 0
    match_bp: int = 0

    def metrics(self):
        return dict(tx_f1=2 * self.exact / (self.ref + self.pred),
                    bp_p=self.match_bp / self.pred_bp,
                    bp_f1=2 * self.match_bp / (self.ref_bp + self.pred_bp))


def key(plan):
    return plan["tx_f1"], plan["bp_p"], -plan["added"]


def cutoff(base, events):
    threshold = base.metrics()
    best = dict(cutoff=None, added=0, gained=0, unmatched_bp=0, **threshold)
    total = Counts(**asdict(base))
    for score, batch in groupby(sorted(events, reverse=True), key=lambda e: e[0]):
        for _, exact, length, match, empty in batch:
            if empty:
                return best
            total.pred += 1
            total.exact += int(exact)
            total.pred_bp += length
            total.match_bp += match
        metrics = total.metrics()
        if metrics["bp_p"] < threshold["bp_p"] - 0.015 or metrics["bp_f1"] < threshold["bp_f1"]:
            continue
        plan = dict(cutoff=score, added=total.pred-base.pred, gained=total.exact-base.exact,
                    unmatched_bp=total.pred_bp-base.pred_bp-total.match_bp+base.match_bp, **metrics)
        if key(plan) > key(best):
            best = plan
    return best


def calibrate(reserve, detector, coverage):
    base = Counts()
    rules = [("none", 0)] + [(name, level) for name in ("length", "expected") for level in (1, 2, 4)]
    events = {rule: [] for rule in rules}
    for pool, gold, _ in reserve:
        ref = reference_bases(gold)
        base.ref += len(gold)
        base.ref_bp += len(ref)
        for c in pool:
            if c.selected:
                base.pred += 1
                base.exact += int(c.key in gold)
                base.pred_bp += c.gene[5]
                base.match_bp += covered(ref, c.key)
        options = [c for c in pool if not c.selected]
        for (name, level), scores in events.items():
            model = CostScore(detector, coverage if name == "expected" else None, level)
            for score, c in det.greedy(options, model, False):
                scores.append((score, c.key in gold, c.gene[5], covered(ref, c.key), not gold))
    trials = [dict(cost=name, multiplier=level, **cutoff(base, e)) for (name, level), e in events.items()]
    return dict(base=asdict(base), trials=trials, selected=max(trials, key=key))


def read_frozen(previous, cache):
    manifest = json.loads((cache / "meta.json").read_text())
    k5 = rank.load_ranker(previous / "pilot/winner.json", det.CFG, manifest, det.FROZEN)
    path = previous / "detection/training_decision.json"
    if CU.file_sha256(path) != DETECTOR_SHA:
        raise ValueError("Detector differs from the frozen training decision")
    saved = json.loads(path.read_text())
    if saved["features"] != list(det.FEATURES):
        raise ValueError("Incompatible deficit features")
    return k5, rank.LinearScores(**saved["model"]), saved["calibration"]


def design(row, cache, frozen):
    pool, gold, _ = det.decode(row, cache, frozen)
    options = [c for c in pool if not c.selected]
    ref = reference_bases(gold)
    x = np.array([c.features for c in options], dtype=float).reshape(-1, len(det.FEATURES))
    return x, np.array([c.gene[5] for c in options]), np.array([covered(ref, c.key) for c in options])


def train(previous, out):
    cache = previous / "train_predictions/ensemble"
    rows = pilot.read_panel(previous / "input/train.jsonl", cache, "train")
    fit, reserve = det.partition(rows)
    k5, detector, _ = read_frozen(previous, cache)
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(4) as workers:
        parts = []
        for batch in workers.map(design, fit, repeat(cache), repeat(k5), chunksize=4):
            parts.append(batch)
            if len(parts) % 256 == 0:
                print("Training windows", len(parts), flush=True)
        x, lengths, matched = map(np.concatenate, zip(*parts))
        del parts
        if len(lengths) != 737518:
            raise ValueError("Frozen training candidates differ from the previous detector")
        print("Fit", x.shape, "predicted bases", int(lengths.sum()), flush=True)
        model = fit_coverage(x, lengths, matched)
        del x
        reserved = workers.map(det.decode, reserve, repeat(cache), repeat(k5), chunksize=4)
        summary = calibrate(reserved, detector, model)
    b = summary["base"]
    if (b["pred"], b["ref"], b["exact"]) != (615, 1018, 321):
        raise ValueError("Frozen calibration baseline changed")
    lock = dict(train_sha256=rank.PANEL_SHA, k5_sha256=det.FROZEN, detector_sha256=DETECTOR_SHA,
                fit_rows=len(fit), calibration_rows=len(reserve), candidates=len(lengths),
                features=list(det.FEATURES), coverage=asdict(model), **summary)
    CU.write_json_atomic(out / "policy.json", lock)
    print("TRAIN_PRECISION_DONE", CU.file_sha256(out / "policy.json"), summary["selected"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train(args.previous, args.out)
