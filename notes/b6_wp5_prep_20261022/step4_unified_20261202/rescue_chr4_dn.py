"""Fill Stage 4 EV gaps with intact DN models from the same run, without reference labels."""
import argparse
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory


@dataclass
class Gene:
    chrom: str
    start: int
    end: int
    strand: str
    lines: list


def read_genes(path):
    # The Stage 4 writer emits one contiguous gene/mRNA/feature hierarchy per gene.
    genes = {}
    current = None
    for line in path.read_text().splitlines(keepends=True):
        if line.startswith("#") or not line.strip():
            continue
        chrom, _, kind, start, end, _, strand, _, attrs = line.rstrip().split("\t")
        if kind == "gene":
            gid = dict(x.split("=", 1) for x in attrs.split(";") if "=" in x)["ID"]
            if gid in genes:
                raise ValueError(f"Duplicate gene ID {gid} in {path}")
            current = genes[gid] = Gene(chrom, int(start) - 1, int(end), strand, [])
        if current is None:
            raise ValueError(f"Expected a Stage 4 gene block in {path}")
        current.lines.append(line)
    return genes


def select_donors(ev, dn):
    by_strand = defaultdict(list)
    for gene in ev.values():
        by_strand[gene.chrom, gene.strand].append((gene.start, gene.end))
    index = {}
    for key, spans in by_strand.items():
        starts, ends = [], []
        for start, end in sorted(spans):
            starts.append(start)
            ends.append(max(end, ends[-1]) if ends else end)
        index[key] = starts, ends
    selected = set()
    for gid, gene in dn.items():
        starts, ends = index.get((gene.chrom, gene.strand), ([], []))
        i = bisect_left(starts, gene.end)
        if i == 0 or ends[i - 1] <= gene.start:
            selected.add(gid)
    return selected


def rescue(run, output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "result"
        staged.mkdir()
        for mode in ("full", "cds_only"):
            ev = read_genes(run / f"transgenic_v2_ev.{mode}.gff3")
            dn = read_genes(run / f"transgenic_v2.{mode}.gff3")
            if ev.keys() & dn.keys():
                raise ValueError("Stage 4 DN and EV must have distinct gene IDs")
            if mode == "full":
                selected = select_donors(ev, dn)
                full_ids = (set(ev), set(dn))
            elif full_ids != (set(ev), set(dn)):
                raise ValueError("Full and CDS-only arms contain different genes")
            genes = [*ev.values(), *(dn[gid] for gid in selected)]
            with (staged / f"ev_dn_gap.{mode}.gff3").open("w") as fh:
                fh.write("##gff-version 3\n")
                for gene in sorted(genes, key=lambda g: (g.chrom, g.start, g.end, g.lines[0])):
                    fh.writelines(gene.lines)
        staged.rename(output)
    print(f"EV genes {len(ev)}, DN genes added {len(selected)}, combined {len(genes)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("whole_genome", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    rescue(args.whole_genome, args.output_dir)
