"""Apply the frozen B6 placement rules to disjoint miniprot protein shards."""
import argparse
from collections import Counter
import gzip
from itertools import groupby
import json
from pathlib import Path


def unique_primary(rows, stats):
    seen = set()
    for protein, group in groupby(rows, lambda r: r["protein"]):
        if protein in seen:
            raise ValueError(f"Nonconsecutive placements for {protein}")
        seen.add(protein)
        records = list(group)
        stats["query_with_placements"] += 1
        stats["placements"] += len(records)
        best = max(records, key=lambda r: r["score"])
        if len(records) >= 21:
            stats["capped"] += 1
        elif sum(x["score"] == best["score"] for x in records) > 1:
            stats["tied"] += 1
        elif not best["ok"]:
            stats["rejected"] += 1
        else:
            stats["accepted"] += 1
            yield best


def process(path, dest, sha, count, sp):
    import b6_protein_placement as mp

    if mp.sha256(path) != sha:
        raise ValueError("miniprot digest mismatch")
    dest.mkdir(exist_ok=False, parents=True)
    out = dest / "primary.tsv.gz"
    counts = Counter()
    with gzip.open(out, "xt", compresslevel=2) as fh:
        for r in unique_primary(mp.iter_records(path), counts):
            if sp == "Vpi" and r["organism"].split("_")[0] in {"29760", "96939", "103349"}:
                raise ValueError("Excluded genus")
            if not r["cds"] or r["strand"] not in ("+", "-"):
                raise ValueError("Invalid accepted CDS")
            blocks = []
            last = 0
            for start, end, phase in r["cds"]:
                if not last < start <= end or phase not in (0, 1, 2):
                    raise ValueError("Invalid coding coordinates")
                blocks.append(f"{start-1}-{end}-{phase}")
                last = end
            print(r["chrom"], r["strand"], r["organism"], r["protein"], ",".join(blocks),
                  sep="\t", file=fh)
            counts["blocks"] += len(blocks)
    if counts["placements"] != count or not counts["accepted"]:
        raise ValueError(f"Unexpected mRNA counts: {counts}, expected {count}")
    with gzip.open(out, "rt") as fh:
        if sum(1 for _ in fh) != counts["accepted"]:
            raise ValueError("Truncated primary record table")
    meta = dict(source=sha, output=mp.sha256(out), species=sp, stats=dict(counts),
                coordinates="0-based half-open", code=mp.sha256(__file__))
    (dest / "qc.json").write_text(json.dumps(meta, sort_keys=True)+"\n")
    print("PRIMARY_OK", sp, meta["output"], counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("sha")
    p.add_argument("count", type=int)
    p.add_argument("sp", choices=("Zjp", "Cro", "Pse", "Vpi"))
    process(**vars(p.parse_args()))
