"""Audit the Step 4 Chr4 run before/after reconciliation and DN gap filling."""
import argparse
import csv
import json
import statistics
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import step4_core as core


def gene_spans(path):
    with path.open() as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            chrom, _, kind, a, b, _, strand, _, attrs = line.rstrip().split("\t")
            if kind == "gene":
                gid = dict(p.split("=", 1) for p in attrs.split(";") if "=" in p)["ID"]
                yield chrom, int(a) - 1, int(b), gid, 0, strand


def write_bed(path, rows):
    with path.open("w") as fh:
        csv.writer(fh, delimiter="\t", lineterminator="\n").writerows(rows)


def hits(a, b):
    result = subprocess.run(["bedtools", "intersect", "-s", "-u", "-a", a, "-b", b],
                            check=True, text=True, capture_output=True)
    return {line.split("\t")[3] for line in result.stdout.splitlines()}


def audit(run, pilot, output):
    meta = json.loads((run / "tiles_meta.json").read_text())
    tiles = core.plan_tiles(meta["chrom_lengths"], meta["tile_len"], meta["stride"])
    records = [json.loads(line) for line in (run / "tiles_progress.jsonl").read_text().splitlines()]
    if set(meta["chrom_lengths"]) != {"Chr4"} or [r["tile_idx"] for r in records] != list(range(len(tiles))):
        raise ValueError("Expected a complete, ordered single-chromosome Chr4 run")
    rb = core.load_module("refine_boundaries", Path(__file__).resolve().parents[1] /
                          "a2_boundary_refine_20261107/v2s/refine_boundaries.py")
    raw, prefixes, ends = [], [], []
    for tile, record in zip(tiles, records):
        ev = record["evidence_on"]
        if ev["status"] != "non-empty-valid":
            continue
        start = tile["start0"]
        candidates = core.extract_tile_gene_candidates(
            ev["gsf_v2s"], tile["chrom"], start, tile["end0"], tile["chrom_len"], rb,
            tile["is_leftmost"], tile["is_rightmost"], source_tile=record["tile_idx"])
        if candidates:
            end = max(c.end0 for c in candidates)
            prefixes.append((start, end))
            ends.append(end - start)
        for c in candidates:
            raw.append((c.chrom, min(a for a, b in c.cds_sig), max(b for a, b in c.cds_sig),
                        len(raw), 0, c.strand))
    reference = list(gene_spans(run / "ref_subset.full.gff3"))
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ref = tmp / "ref"
        write_bed(ref, reference)
        recovered = {}
        for label, rows in [("raw", raw), ("ev", gene_spans(run / "transgenic_v2_ev.cds_only.gff3")),
                            ("pilot", gene_spans(pilot / "ev_dn_gap.cds_only.gff3"))]:
            path = tmp / label
            write_bed(path, rows)
            recovered[label] = hits(ref, path)
            print(label, "reference hits", len(recovered[label]), "prediction hits", len(hits(path, ref)))
    if recovered["ev"] - recovered["raw"] or recovered["ev"] - recovered["pilot"]:
        raise ValueError("Reconciliation or rescue failed the expected subset relation")
    counts = Counter()
    with output.open("x") as fh:
        tsv = csv.writer(fh, delimiter="\t", lineterminator="\n")
        tsv.writerow(["gene_id", "chrom", "start0", "end0", "strand", "ev_gap_class", "rescued"])
        for chrom, start, end, gid, _, strand in reference:
            if gid in recovered["ev"]:
                continue
            if gid in recovered["raw"]:
                group = "lost_in_reconciliation"
            elif any(a <= start and end <= b for a, b in prefixes):
                group = "fully_inside_one_prefix"
            elif any(a < end and start < b for a, b in prefixes):
                group = "partly_inside_or_split"
            else:
                group = "outside_all_prefixes"
            rescued = gid in recovered["pilot"]
            counts[group, rescued] += 1
            tsv.writerow([gid, chrom, start, end, strand, group, int(rescued)])
    print("valid tiles with candidates", len(ends), "median max_end", statistics.median(ends))
    for (group, rescued), count in sorted(counts.items()):
        print(group, "rescued" if rescued else "still missing", count)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("whole_genome", type=Path)
    ap.add_argument("pilot", type=Path)
    ap.add_argument("missing_tsv", type=Path)
    args = ap.parse_args()
    audit(args.whole_genome, args.pilot, args.missing_tsv)
