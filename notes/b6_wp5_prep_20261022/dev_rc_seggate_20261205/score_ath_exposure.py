"""Contrast actual Step 3 exposure, assigned chromosome blocks and gene label membership."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import _dag_cache_utils as cu


def union(spans):
    merged = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def regions(length, windows, blocks):
    groups = {"train": [], "valid": [], "test": []}
    end = 0
    for a, b, split in sorted(blocks):
        if a != end or b <= a or split not in groups:
            raise ValueError("Invalid genomic block partition")
        groups[split].append((a, b))
        end = b
    if end != length:
        raise ValueError("Block partition does not cover the full chromosome")
    train = union(groups["train"])
    seen = union(windows)
    if any(not 0 <= a < b <= length or not any(l <= a and b <= h for l, h in train) for a, b in windows):
        raise ValueError("Training window outside assigned train blocks")
    edges = [(0, 0), *seen, (length, length)]
    unseen = [(a, b) for (_, a), (b, _) in zip(edges, edges[1:]) if a < b]
    gaps = [(max(a, x), min(b, y)) for a, b in unseen for x, y in train if a < y and x < b]
    return dict(whole=[(0, length)], seen=seen, unseen=unseen, test=union(groups["test"]),
                valid=union(groups["valid"]), uncovered_train=gaps, assigned_train=train)


def contained(chain, spans):
    return any(l <= chain[0][0] and chain[-1][1] <= h for l, h in spans)


def chains(path, chrom, length):
    txs, genes = cu.parse_gff3_txs(path, chrom)
    if not txs or not txs.keys() <= genes.keys():
        raise ValueError(f"Missing transcripts or parents in {path}")
    grouped = defaultdict(set)
    for tid, parts in txs.items():
        if (len({s for a, b, s in parts}) != 1
                or any(s not in ("+", "-") or not 0 <= a < b <= length for a, b, s in parts)):
            raise ValueError(f"Invalid CDS in {tid}")
        grouped[genes[tid]].add(tuple(sorted(parts)))
    return grouped


def bases(keys, length):
    mask = np.zeros((2, length), dtype=bool)
    for chain in keys:
        for a, b, st in chain:
            mask[int(st == "-"), a:b] = True
    return mask


def introns(keys):
    return {(c[0][2], tuple((p[1], q[0]) for p, q in zip(c, c[1:]))) for c in keys if len(c) > 1}


def scores(ref, pred, length, masks):
    gold = set().union(*ref.values())
    rb, pb = bases(gold, length), bases(pred, length)
    both = rb & pb
    result = {}
    for name, spans in masks.items():
        refs = {c for c in gold if contained(c, spans)}
        calls = {c for c in pred if contained(c, spans)}
        genes = {g for g, tx in ref.items() if not tx.isdisjoint(refs)}
        shared = refs & calls
        exact = sum(not ref[g].isdisjoint(shared) for g in genes)
        # A CDS hit, like base coverage, also counts the part of a crossing call inside the region.
        hits = sum(any(pb[int(s == "-"), a:b].any() for c in ref[g] if c in refs for a, b, s in c)
                   for g in genes)
        counts = dict(bp_span=sum(b-a for a, b in spans), gene_ref=len(genes), gene_exact=exact, gene_hits=hits)
        for unit, r, p in (("tx", refs, calls), ("ic", introns(refs), introns(calls)), ("bp", rb, pb)):
            if unit == "bp":
                nr, npred, tp = [sum(np.count_nonzero(m[:, a:b]) for a, b in spans) for m in (rb, pb, both)]
            else:
                nr, npred, tp = len(r), len(p), len(r & p)
            counts.update({unit+"_ref": nr, unit+"_pred": npred, unit+"_tp": tp,
                           unit+"_f1": 2 * tp / (nr+npred) if nr+npred else "NA"})
        result[name] = counts
    return result


def gene_scores(ref, calls, assigned, labeled, spans):
    groups = defaultdict(set)
    for gene, txs in ref.items():
        split = assigned[gene]
        groups["assigned_" + split].add(gene)
        groups["labeled" if gene in labeled else "not_labeled"].add(gene)
        region = next((k for k in ("seen", "unseen") if all(contained(c, spans[k]) for c in txs)), "crossing")
        groups[region + ("_labeled" if gene in labeled else "_not_labeled")].add(gene)
    for label, genes in sorted(groups.items()):
        exact = sum(not ref[g].isdisjoint(calls) for g in genes)
        yield dict(group=label, ref_genes=len(genes), exact_genes=exact, exact_recall=exact/len(genes))


def summarize(rows):
    grouped = defaultdict(dict)
    by_region = defaultdict(list)
    for row in rows:
        grouped[row["chrom"], row["method"]][row["region"]] = row
        by_region[row["method"], row["region"]].append(row)
    crossing = []
    for (chrom, method), groups in sorted(grouped.items()):
        counts = {k: groups["whole"][k] - groups["seen"][k] - groups["unseen"][k]
                  for k in ("tx_ref", "tx_pred", "tx_tp")}
        crossing.append(dict(chrom=chrom, method=method, **counts))
    pooled = []
    for (method, region), pair in by_region.items():
        if {r["chrom"] for r in pair} != {"Chr4", "Chr5"}:
            continue
        out = dict(method=method, region=region)
        for k in pair[0]:
            if k not in ("method", "chrom", "region") and not k.endswith("_f1"):
                out[k] = sum(r[k] for r in pair)
        for unit in ("tx", "ic", "bp"):
            n = out[unit+"_ref"] + out[unit+"_pred"]
            out[unit+"_f1"] = 2 * out[unit+"_tp"] / n if n else "NA"
        pooled.append(out)
    return crossing, sorted(pooled, key=lambda row: row["method"])


def write_table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gff", nargs=3, action="append", required=True, metavar=("CHROM", "METHOD", "PATH"))
    args = parser.parse_args()
    data = json.loads((args.inputs / "ath.json").read_text())
    key = json.loads((args.inputs / "key.json").read_text())
    if (data["step3_indices_sha256"] != "3403df301351439cc921dc7b0599f6e528d9853e59eadaf5dfc6336871be53f1"
            or len({x[0] for x in data["train"]}) != len(data["train"]) or len(data["train"]) != 7124):
        raise ValueError("Unexpected Step 3 source")
    ids = set(data["step3_labeled_ids"])
    stats, by_gene, intervals, sources = [], [], [], []
    for chrom, length in (("Chr4", 18585056), ("Chr5", 26975502)):
        paths = {m: Path(p) for ch, m, p in args.gff if ch == chrom}
        if len(paths) != sum(ch == chrom for ch, _, _ in args.gff) or len(paths) < 2 or "reference" not in paths:
            raise ValueError("Need a reference and uniquely named predictions for each chromosome")
        sources.extend(dict(chrom=chrom, method=m, sha256=cu.file_sha256(p)) for m, p in paths.items())
        windows = [(a, b) for _, ch, a, b, _ in data["train"] if ch == chrom]
        blocks = [(a, b, split) for ch, a, b, split in data["blocks"] if ch == chrom]
        masks = regions(length, windows, blocks)
        for name, spans in masks.items():
            intervals.extend(dict(chrom=chrom, region=name, start0=a, end0=b) for a, b in spans)
        ref = chains(paths.pop("reference"), chrom, length)
        assigned = {g: s for _, g, ch, _, _, s in key if ch == chrom}
        labeled = {g for short, g, ch, _, _, _ in key if ch == chrom and short in ids}
        if set(ref) != set(assigned) or any(assigned[g] != "train" for g in labeled):
            raise ValueError("Gene IDs or training label assignments differ")
        for method, path in paths.items():
            calls = set().union(*chains(path, chrom, length).values())
            result = scores(ref, calls, length, masks)
            stats.extend(dict(chrom=chrom, method=method, region=name, **s) for name, s in result.items())
            by_gene.extend(dict(chrom=chrom, method=method, **s)
                           for s in gene_scores(ref, calls, assigned, labeled, masks))
    args.out.mkdir(parents=True, exist_ok=False)
    crossing, pooled = summarize(stats)
    if pooled:
        write_table(args.out / "pooled_scores.tsv", pooled)
    write_table(args.out / "crossing.tsv", crossing)
    for name, rows in (("regional_scores", stats), ("gene_recovery", by_gene),
                       ("regions", intervals), ("input_hashes", sources)):
        write_table(args.out / (name + ".tsv"), rows)


if __name__ == "__main__":
    main()
