"""Sequence-only structure candidates from a frozen, phase-aware DAG."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

import step2_dag_decoder as dag


@dataclass(frozen=True)
class Candidate:
    gene: dag.RawGene
    rank: int
    selected: bool
    features: tuple[float, ...]

    @property
    def key(self):
        return self.gene[1], self.gene[2]


FEATURES = (
    "log_cds_length", "log_exons", "log_shortest_exon", "log_longest_intron",
    "log_first_exon", "log_last_exon", "single_exon", "cds_probability", "intergenic_probability",
    "start", "stop", "weakest_boundary", "mean_boundary", "min_splice", "mean_splice",
    "cds_per_bp", "weakest_exon_per_bp", "intron_per_bp", "weakest_intron_per_bp",
    "log_gain", "gain_per_bp", "log_gap", "log_rank", "selected",
)


def _features(gene, path, best, selected, cds, intron, bnd):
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
        math.log(path.rank), float(selected),
    )


def propose(seq, seg_logits, bnd_logits, cfg, top_k):
    """Retain eligible paths ranked within each stop, in genomic coordinates."""
    n = len(seq)
    if seg_logits.shape != (n, 11) or bnd_logits.shape != (n + 1, 11):
        raise ValueError("Logit shape does not match the input window")
    if not np.isfinite(seg_logits).all() or not np.isfinite(bnd_logits).all():
        raise ValueError("Non-finite cached logits")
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
                features = _features(gene, path, best, selected, cds, intron, bnd)
                pool.append(Candidate(gene, path.rank, selected, features))
    return pool


def render_baseline(pool, cfg):
    return dag.render_genes([c.gene for c in pool if c.selected], cfg)
