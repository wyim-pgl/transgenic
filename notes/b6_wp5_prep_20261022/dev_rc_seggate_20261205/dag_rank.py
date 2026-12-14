"""Sequence-only structure candidates from a frozen, phase-aware DAG."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math

import numpy as np

import step2_dag_decoder as dag


PANEL_SHA = "27be16d617b1decace38fb5ea85dd5a0910baae27594a92736638bf81fd10ba9"
DEV_SHA = "7fb1043939de0bd52209ff7f6e605dddd931ee853baa734c2b43401e0f4ce5da"
DEV_EV_SHA = "921f1f64a053c44a9bacec3b05124a96d4abc42505b91004bf90895858159a76"
BENCHMARKS = {
    "dev": (DEV_SHA, DEV_EV_SHA),
    "holdout": (
        "a22e4bfc68e5baab51cbeb496ecd8d9dd95e8ca599a9a1eae0afa14c1fec25a5",
        "fe24ffa5bee1596240edac95e65be1310d950fde6751f3bd1fb8eee52428e83f",
    ),
}
FROZEN_ENCODERS = {
    "ckpt_sha256": "2b73712a5ed6a6ccb8d6d1076689ae32112554394cb65050923088958bd98fa8",
    "base_v2_sha256": "516cf6d6a8ee7f55841c18725f93231ba416085a3327ab7255fea96a320f7744",
    "e22_safetensors_sha256": "da780969ff736726380a4bb51cb9d0d30987a76bcc39e09d069116f6034da630",
    "config_sha256": "fedc402a26eced1283121b2f03aa87f952475a15a08db5fdc481a5067f46a364",
    "w_rc": 0.25,
    "max_bnd_boost": 0.15,
}


def check_encoders(meta):
    for key, digest in FROZEN_ENCODERS.items():
        if meta.get(key) != digest:
            raise ValueError(f"Expected frozen Ep4 ensemble: mismatch for {key}")


def load_ranker(path, config, meta, expected_sha256):
    check_encoders(meta)
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("Ranker digest differs from the frozen artifact")
    artifact = json.loads(payload)
    if not isinstance(artifact, dict) or artifact.get("dev_sha256") != DEV_SHA:
        raise ValueError("Missing registered development panel")
    if artifact.get("encoders") != FROZEN_ENCODERS or artifact.get("train_sha256") != PANEL_SHA:
        raise ValueError("Ranker belongs to a different checkpoint or training panel")
    if artifact.get("config") != asdict(config):
        raise ValueError("Ranker decoder settings differ from the fitted settings")
    model = Ranker.from_dict(artifact["ranker"])
    trial = artifact.get("trial")
    if not isinstance(trial, dict) or trial.get("rejected_by") != []:
        raise ValueError("Ranker did not pass the registered development gate")
    settings = (trial.get("k"), trial.get("strength"), trial.get("selection"))
    if settings != (model.top_k, model.strength, model.selection):
        raise ValueError("Inconsistent trial and ranker settings")
    return model


@dataclass(frozen=True)
class Candidate:
    gene: dag.RawGene
    rank: int
    selected: bool
    features: tuple[float, ...]

    @property
    def span(self):
        """Order both strands in transcription direction so that the stop is the right edge."""
        left, right = self.gene[2][0][0], self.gene[2][-1][1]
        return (left, right) if self.gene[1] == "+" else (-right, -left)

    @property
    def key(self):
        return self.gene[1], self.gene[2]


FEATURES = (
    "log_cds_length", "log_exons", "log_shortest_exon", "log_longest_intron",
    "log_first_exon", "log_last_exon", "single_exon", "cds_probability", "intergenic_probability",
    "start", "stop", "weakest_boundary", "mean_boundary", "min_splice", "mean_splice",
    "cds_per_bp", "weakest_exon_per_bp", "intron_per_bp", "weakest_intron_per_bp",
    "log_gain", "gain_per_bp", "log_gap", "log_rank",
)


def _features(gene, path, best, cds, intron, bnd):
    """No label, chromosome, input ID or teacher signal is available to the scorer."""
    exons = path.exons
    lengths = [b - a for a, b in exons]
    start = float(bnd[exons[0][0], 0])
    stop = float(bnd[exons[-1][1], 1])
    coding = []
    noncoding = []
    gaps = []
    splice = []
    offset = 0
    for i, (a, b) in enumerate(exons):
        pos = np.arange(a, b)
        coding.append(float(cds[(pos - a + offset) % 3, pos].sum(dtype=np.float64)))
        offset += b - a
        if i:
            donor = exons[i - 1][1]
            gaps.append(a - donor)
            noncoding.append(float(intron[donor:a].sum(dtype=np.float64)))
            splice.extend((float(bnd[donor, 2]), float(bnd[a, 3])))
    boundaries = [start, stop, *splice]
    return (
        math.log(offset), math.log(len(exons)), math.log(min(lengths)), math.log1p(max(gaps, default=0)),
        math.log(lengths[0]), math.log(lengths[-1]), float(len(exons) == 1), gene[3], gene[4],
        start, stop, min(boundaries), sum(boundaries) / len(boundaries),
        min(splice, default=0.0), sum(splice) / max(1, len(splice)),
        sum(coding) / offset, min(x / n for x, n in zip(coding, lengths)),
        sum(noncoding) / max(1, sum(gaps)), min((x / n for x, n in zip(noncoding, gaps)), default=0.0),
        math.log1p(path.gain), path.gain / offset, math.log1p(best - path.total),
        math.log(path.rank),
    )


def validate_logits(n, seg_logits, bnd_logits):
    if seg_logits.shape != (n, 11) or bnd_logits.shape != (n + 1, 11):
        raise ValueError("Logit shape does not match the input window")
    if not np.isfinite(seg_logits).all() or not np.isfinite(bnd_logits).all():
        raise ValueError("Non-finite cached logits")


def propose(seq, seg_logits, bnd_logits, cfg, top_k):
    """Retain eligible paths ranked within each stop, in genomic coordinates."""
    validate_logits(len(seq), seg_logits, bnd_logits)
    probs = dag.segment_probabilities(seg_logits)
    pool = []
    for strand in ("+", "-"):
        dna, cds, intron, bnd, _ = dag.build_strand_view(seq, seg_logits, bnd_logits, strand, cfg)
        paths = []
        winners = dag.solve_strand_dag(dna, cds, intron, bnd, cfg, top_k=top_k, candidates=paths)
        chosen = {tuple(exons) for _, exons in winners}
        for path in paths:
            if path.rank == 1:
                best = path.total
            gene = dag.filter_path(path.gain, path.exons, strand, probs, cfg)
            if gene is not None:
                selected = path.exons in chosen
                features = _features(gene, path, best, cds, intron, bnd)
                pool.append(Candidate(gene, path.rank, selected, features))
    return pool


def render_baseline(pool, cfg):
    return dag.render_genes([c.gene for c in pool if c.selected], cfg)


def training_pairs(pool, labels):
    """Contrast a correct chain with wrong chains at the same locus, never against another correct isoform."""
    negatives = [i for i, item in enumerate(pool) if item.key not in labels]
    pairs = []
    for i, item in enumerate(pool):
        strand, exons = item.key
        if item.key not in labels:
            continue
        for j in negatives:
            other_strand, other = pool[j].key
            if strand != other_strand or exons[-1][1] <= other[0][0] or other[-1][1] <= exons[0][0]:
                continue
            if any(a < d and c < b for a, b in exons for c, d in other):
                pairs.append((i, j))
    return pairs


@dataclass(frozen=True)
class LinearScores:
    weights: tuple[float, ...]
    intercept: float

    def score(self, pool):
        if not pool:
            return np.empty(0)
        features = np.asarray([c.features for c in pool], dtype=np.float64)
        return features @ self.weights + self.intercept


def fit(examples, teacher_weight):
    """Fit a contrastive model on CPU. Teacher labels enter only the training loss."""
    from scipy.optimize import minimize
    from scipy.special import expit

    if not 0 <= teacher_weight < 1:
        raise ValueError("Invalid teacher weight")
    examples = list(examples)
    x = np.asarray([c.features for pool, _, _ in examples for c in pool], dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(FEATURES) or not np.isfinite(x).all():
        raise ValueError("Missing or invalid training features")
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-8] = 1
    x = (x - center) / scale

    design = []
    weights = []
    for target_idx, mass in ((1, 1 - teacher_weight), (2, teacher_weight)):
        if not mass:
            continue
        offset = 0
        points = {True: [], False: []}
        pairs = []
        pair_weights = []
        for example in examples:
            pool, target = example[0], example[target_idx]
            if target is not None:
                for i, item in enumerate(pool):
                    points[item.key in target].append(offset + i)
                local = training_pairs(pool, target)
                if local:
                    pairs.extend((offset + i, offset + j) for i, j in local)
                    pair_weights.extend([1.0 / len(local)] * len(local))
            offset += len(pool)
        if not pairs:
            raise ValueError("No informative training pairs for this target")
        # Half ranks overlapping structures, half calibrates the score for calling a gene.
        left, right = np.asarray(pairs).T
        diff = x[left] - x[right]
        design.append(np.column_stack((diff, np.zeros(len(diff)))))
        weights.append(0.5 * mass * np.asarray(pair_weights) / sum(pair_weights))
        for positive, indices in points.items():
            sign = 1 if positive else -1
            design.append(sign * np.column_stack((x[indices], np.ones(len(indices)))))
            weights.append(np.full(len(indices), 0.25 * mass / len(indices)))
    matrix, weights = np.vstack(design), np.concatenate(weights)

    def objective(coef):
        logits = matrix @ coef
        reg = 0.001
        loss = weights @ np.logaddexp(0.0, -logits) + 0.5 * reg * (coef @ coef)
        gradient = reg * coef - matrix.T @ (weights * expit(-logits))
        return loss, gradient

    solution = minimize(objective, np.zeros(matrix.shape[1]), jac=True, method="L-BFGS-B")
    if not solution.success or not np.isfinite(solution.x).all():
        raise RuntimeError(f"Ranking optimizer failed: {solution.message}")
    w = solution.x[:-1] / scale
    return LinearScores(tuple(map(float, w)), float(solution.x[-1] - center @ w))


def best_disjoint(pool, scores):
    """Weighted interval scheduling on one strand, allowing adjacent calls."""
    order = sorted(range(len(pool)), key=lambda i: pool[i].span[1])
    ends = [pool[i].span[1] for i in order]
    totals = [0.0]
    previous = []
    for n, index in enumerate(order):
        start, _ = pool[index].span
        prior = bisect_right(ends, start, 0, n)
        previous.append(prior)
        totals.append(max(totals[-1], totals[prior] + scores[index]))
    selected = []
    n = len(order)
    while n:
        if totals[n] > totals[n - 1]:
            selected.append(pool[order[n - 1]])
            n = previous[n - 1]
        else:
            n -= 1
    return selected[::-1]


def best_at_anchors(pool, scores):
    """Allow a new start or splice path while preserving every selected stop on a strand."""
    groups = defaultdict(list)
    for item, value in zip(pool, scores):
        groups[item.span[1]].append((item, value))
    selected = []
    previous_end = -math.inf
    for stop in sorted(groups):
        group = groups[stop]
        if not any(item.selected for item, _ in group):
            continue
        choices = ((item, value) for item, value in group if item.span[0] >= previous_end)
        winner, _ = max(choices, key=lambda pair: (pair[1], pair[0].selected))
        selected.append(winner)
        previous_end = stop
    return selected


@dataclass(frozen=True)
class Ranker:
    model: LinearScores
    top_k: int
    strength: float
    selection: str

    def __post_init__(self):
        if type(self.top_k) is not int or self.top_k < 1:
            raise ValueError("Invalid top_k")
        if self.selection not in ("anchors", "global"):
            raise ValueError("Unknown path selection")
        values = (*self.model.weights, self.model.intercept, self.strength)
        if len(self.model.weights) != len(FEATURES) or not all(math.isfinite(x) for x in values) or self.strength < 0:
            raise ValueError("Invalid ranker parameters")

    def pick(self, pool):
        if self.strength == 0:
            return [item for item in pool if item.selected]
        select = best_disjoint if self.selection == "global" else best_at_anchors
        chosen = []
        for strand in ("+", "-"):
            options = [c for c in pool if c.gene[1] == strand and c.rank <= self.top_k]
            scores = self.strength * self.model.score(options) + np.asarray([c.gene[0] for c in options])
            chosen.extend(select(options, scores))
        return chosen

    def decode(self, seq, seg_logits, bnd_logits, cfg):
        pool = propose(seq, seg_logits, bnd_logits, cfg, self.top_k)
        return dag.render_genes([c.gene for c in self.pick(pool)], cfg)

    def to_dict(self):
        return dict(features=list(FEATURES), weights=list(self.model.weights), intercept=self.model.intercept,
                    top_k=self.top_k, strength=self.strength, selection=self.selection)

    @classmethod
    def from_dict(cls, data):
        if data.get("features") != list(FEATURES):
            raise ValueError("Incompatible feature schema")
        scores = LinearScores(tuple(data["weights"]), data["intercept"])
        return cls(scores, data["top_k"], data["strength"], data["selection"])
