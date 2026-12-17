"""Verify external gene predictions before they can become refinement inputs."""
import argparse
import csv
from collections import Counter
from pathlib import Path

from independent_inputs import check_cds, digest


def verify(lines, lengths):
    genes, tx, counts = {}, {}, Counter()
    seen, coding = set(), set()
    for i, raw in enumerate(lines, 1):
        if not raw.strip() or raw.startswith("#"):
            continue
        row = raw.rstrip("\n").split("\t")
        if len(row) != 9:
            raise ValueError(f"Malformed GFF3 line {i}")
        chrom, _, kind, start, end, _, strand, _, attrs = row
        a, b = int(start), int(end)
        if strand not in ("+", "-") or not 1 <= a <= b <= lengths.get(chrom, 0):
            raise ValueError(f"Coordinates outside assembly on line {i}")
        if kind not in ("gene", "mRNA", "transcript", "CDS", "exon", "five_prime_UTR", "three_prime_UTR"):
            continue
        attr = dict(p.split("=", 1) for p in attrs.split(";") if "=" in p)
        key = attr.get("ID")
        counts[kind] += 1
        if kind in ("gene", "mRNA", "transcript"):
            if not key or key in genes or key in tx:
                raise ValueError(f"Missing or repeated ID on line {i}: {key}")
            target = genes if kind == "gene" else tx
            target[key] = (chrom, strand, a, b)
        if kind == "gene":
            continue
        parents = genes if kind in ("mRNA", "transcript") else tx
        for name in attr.get("Parent", "").split(","):
            parent = parents.get(name)
            if not parent or parent[:2] != (chrom, strand) or not parent[2] <= a <= b <= parent[3]:
                raise ValueError(f"Missing or inconsistent parent {name} on line {i}")
            if kind == "CDS":
                check_cds(row)
                coding.add(name)
                seen.add(chrom)
    if seen != set(lengths) or coding != tx.keys() or not coding:
        raise ValueError(f"Check coverage: missing chromosomes {set(lengths)-seen}, noncoding={len(tx)-len(coding)}")
    return dict(sequences=len(seen), genes=len(genes), transcripts=len(coding),
                cds=counts["CDS"], exons=counts["exon"])


def validate(fasta, gff, expected):
    if digest(fasta) != expected:
        raise ValueError("Unregistered FASTA")
    lengths = {}
    with fasta.open() as fh:
        for line in fh:
            if line.startswith(">"):
                chrom = line[1:].split()[0]
                if chrom in lengths:
                    raise ValueError(f"Duplicate chromosome {chrom}")
                lengths[chrom] = 0
            else:
                lengths[chrom] += len(line.strip())
    before = digest(gff)
    with gff.open() as fh:
        stats = verify(fh, lengths)
    if digest(gff) != before:
        raise ValueError("Prediction changed during check")
    return dict(**stats, sha256=before)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("species")
    p.add_argument("tool")
    p.add_argument("fasta", type=Path)
    p.add_argument("gff", type=Path)
    args = p.parse_args()
    with (args.manifest / "assemblies.tsv").open() as fh:
        row, = [r for r in csv.DictReader(fh, delimiter="\t") if r["species"] == args.species]
    result = validate(args.fasta, args.gff, row["nuclear_fasta_sha256"])
    if result["sequences"] != int(row["n_seq"]):
        raise ValueError("Incorrect chromosome count")
    print(args.species, args.tool, *result.values(), sep="\t")
