"""Audit mapped FL-cDNA records. Count SRA reads separately from independent molecules."""
import argparse
import csv
from collections import Counter
import gzip
import importlib.util
import json
from pathlib import Path
import sys

from independent_inputs import digest


def select(sp, role, run):
    if (sp, role, run) == ("Vpi", "lr_holdout", "SRR33464596"):
        return .95, .90, 30
    if (sp, role) == ("Zjp", "lr_input") and run in {f"SRR3524722{i}" for i in range(6, 10)}:
        return .98, .80, 20
    raise ValueError(f"Unregistered or unqualified FL-cDNA source: {sp}, {role}, {run}")


def eligible(matches, errors, aligned, length, floor, minimum):
    if not length or aligned / length < minimum:
        return "aligned_fraction"
    if matches + errors <= 0 or matches / (matches + errors) < floor:
        return "identity"
    return None


def support_module(path):
    if digest(path) != "f20b376da894dd1506252646cdd04c665a197d2854c3a40a346b79f2aacfec33":
        raise ValueError("Unexpected B6 evidence code")
    spec = importlib.util.spec_from_file_location("frozen59", path)
    es = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = es
    spec.loader.exec_module(es)
    return es


def inspect(root, run, evidence):
    src = root / "manifest" / "rna_roles.tsv"
    if digest(src) != "939b9f3d2541ff82e3d17de653272fb62953ef305cf9382fe76b758e9dbe14e0":
        raise ValueError("RNA assignment changed")
    with src.open() as fh:
        row, = [r for r in csv.DictReader(fh, delimiter="\t") if r["run_accession"] == run]
    sp, role = row["species_id"], row["role"]
    floor, minimum, mapq = select(sp, role, run)
    es = support_module(evidence)
    fa = root / "data" / "prepped" / sp / "nuclear.fa"
    with (root / "manifest" / "assemblies.tsv").open() as fh:
        assembly, = [x for x in csv.DictReader(fh, delimiter="\t") if x["species"] == sp]
    if digest(fa) != assembly["nuclear_fasta_sha256"]:
        raise ValueError("Assembly mismatch")
    genome = es.load_genome(fa)
    folder = root / "data" / role / sp / run
    bam = folder / "reads.bam"
    hashes = {name: h for h, name in (line.split() for line in (folder / "alignment.sha256").read_text().splitlines())}
    if hashes["reads.bam"] != digest(bam):
        raise ValueError("Alignment changed")
    out = folder / "audit"
    out.mkdir(exist_ok=False)
    n = int(row["read_count"])
    primary = bytearray(n+1)
    split = set()
    for line in es.sam_lines(bam):
        if line.startswith("@"):
            continue
        read, flag, _ = line.split("\t", 2)
        if int(flag) & 2048:
            split.add(read)
    stats, by_chrom = Counter(), Counter()
    chains, junctions = Counter(), Counter()
    dest = out / "intervals.tsv.gz"
    with gzip.open(dest, "xt", compresslevel=2) as fh:
        for line in es.sam_lines(bam):
            if line.startswith("@"):
                continue
            read, flag, _ = line.split("\t", 2)
            if int(flag) & 2304:
                continue
            prefix, spot = read.rsplit(".", 1)
            i = int(spot)
            if prefix != run or not 1 <= i <= n or primary[i]:
                raise ValueError(f"Wrong or repeated primary {read}")
            primary[i] = 1
            stats["primary"] += 1
            stats["mapped"] += (int(flag) & 4) == 0
            if read in split:
                stats["supplementary_or_chimeric"] += 1
                continue
            try:
                aln = es.parse_sam(line)
            except es.EmptyExonError:
                stats["empty_exon"] += 1
                continue
            reason = es.alignment_rejection([aln], mapq=mapq)
            if not reason:
                edits = es.parse_cs(aln)
                reason = eligible(sum(e.length for e in edits if e.op in ":="),
                                  sum(e.length for e in edits if e.op in "*+-"),
                                  aln.aligned_query, aln.query_length, floor, minimum)
            if reason:
                stats[reason] += 1
                continue
            strand = es.transcript_strand(aln) or "?"
            chrom = aln.contig
            if not 1 <= aln.start <= aln.end <= len(genome[chrom]):
                raise ValueError(f"Alignment outside assembly: {read}")
            stats["filtered"] += 1
            by_chrom[chrom] += 1
            if not aln.introns:
                stats["unspliced"] += 1
            elif strand == "?":
                stats["unstranded_spliced"] += 1
            else:
                stats["stranded_spliced"] += 1
            if role == "lr_input":
                js = [j.corrected for j in es.call_junctions(aln, genome, None if strand == "?" else strand, "PacBio")
                      if j.accepted and j.canonical]
            else:
                js = aln.introns if strand != "?" else ()
                if js:
                    chains[chrom, strand, tuple(js)] += 1
                    junctions.update((chrom, strand, a, b) for a, b in set(js))
            blocks = ",".join(f"{a-1}-{b}" for a, b in aln.blocks)
            introns = ",".join(f"{a-1}-{b}" for a, b in js)
            fh.write(f"{chrom}\t{strand}\t{read}\t{blocks}\t{introns}\n")
    if stats["primary"] != n or sum(primary) != n or not by_chrom:
        raise ValueError("Primary coverage failed")
    with gzip.open(dest, "rt") as fh:
        if sum(1 for _ in fh) != stats["filtered"]:
            raise ValueError("Output count differs from accepted inputs")
    if role == "lr_holdout":
        for name, c in [("raw_junctions", junctions), ("raw_chains", chains)]:
            stats[name] = len(c)
            stats[name+"_two_reads"] = sum(m >= 2 for m in c.values())
    report = dict(run=run, species=sp, role=role, min_identity=floor, min_fraction=minimum,
                  min_mapq=mapq, stats=dict(stats), by_chrom=dict(by_chrom),
                  coordinates="0-based half-open", unit="SRA spot", bam=hashes["reads.bam"],
                  intervals=digest(dest), source=digest(evidence), code=digest(Path(__file__)))
    (out / "qc.json").write_text(json.dumps(report, sort_keys=True, indent=2)+"\n")
    print("FLCDNA_VERIFIED", run, len(by_chrom), stats, report["intervals"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("run")
    p.add_argument("evidence", type=Path)
    inspect(**vars(p.parse_args()))
