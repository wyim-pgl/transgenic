"""Read-only audit of CDS and exact intron overlaps in indexed RNA alignments."""
import csv
import hashlib
from pathlib import Path
import sys

import pysam


def introns(record):
    start = record.reference_start
    for op,n in record.cigartuples:
        if op == 3:
            yield start,start+n
        if op in (0,2,3,7,8):
            start += n


def observe(alignments, strand, cds):
    left = cds[0][0]
    width = max(b for a,b in cds)-left
    gaps = {(b,c):i for i, ((a,b),(c,d)) in enumerate(zip(cds,cds[1:]),1) if b<c}
    names, unique, split, specific, js, ujs = (set() for _ in range(6))
    cov, ucov = bytearray(width), bytearray(width)
    for r in alignments:
        if r.flag & 2308:
            continue
        high = 30<=r.mapping_quality<255 and r.has_tag("NH") and r.get_tag("NH")==1
        aligned = r.get_blocks()
        used = False
        for a,b in aligned:
            for c,d in cds:
                if c>=b:
                    break
                if a<d:
                    lo, hi = max(a,c)-left, min(b,d)-left
                    cov[lo:hi] = b"\x01"*(hi-lo)
                    if high:
                        ucov[lo:hi] = b"\x01"*(hi-lo)
                    used = True
        if not used:
            continue
        if not r.query_name:
            raise ValueError("Missing fragment name")
        names.add(r.query_name)
        if high:
            unique.add(r.query_name)
        if gaps and r.has_tag("XS") and r.get_tag("XS")==strand:
            for a,b in introns(r):
                if ((a,b) not in gaps or not any(end==a for _,end in aligned)
                        or not any(start==b for start,_ in aligned)):
                    continue
                split.add(r.query_name)
                js.add(gaps[a,b])
                if high:
                    specific.add(r.query_name)
                    ujs.add(gaps[a,b])
    return dict(covered_bp=cov.count(1), unique_covered_bp=ucov.count(1),
                fragments=len(names), unique_fragments=len(unique),
                junction_fragments=len(split), unique_junction_fragments=len(specific),
                junctions=",".join(map(str,sorted(js))) or "NA",
                unique_junctions=",".join(map(str,sorted(ujs))) or "NA")


def run(targets, expected, fai, bam, out):
    if hashlib.sha256(targets.read_bytes()).hexdigest()!=expected:
        raise ValueError("Unverified target intervals")
    reference = {a:int(n) for a,n,*_ in (s.split("\t") for s in fai.read_text().splitlines())}
    seen, results = set(), {}
    with targets.open() as f:
        rows = list(csv.DictReader(f,delimiter="\t"))
    with pysam.AlignmentFile(bam,"rb",require_index=True) as source, out.open("x") as f:
        if dict(zip(source.references,source.lengths)) != reference or not rows:
            raise ValueError("Empty targets or incompatible reference")
        for r in rows:
            ch, strand = r["chrom"], r["strand"]
            cds = tuple(tuple(map(int,s.split("-"))) for s in r["cds"].split(","))
            tag = r["arm"],r["protein_id"]
            if (tag in seen or strand not in ("+","-") or tuple(sorted(cds))!=cds
                    or not all(0<=a<b<=reference[ch] for a,b in cds)):
                raise ValueError(f"Invalid target {tag}")
            key = ch,strand,cds
            if key not in results:
                alignments = source.fetch(ch,cds[0][0],max(end for _,end in cds))
                results[key] = observe(alignments,strand,cds)
            rec = dict(arm=r["arm"],protein_id=r["protein_id"],group=r["group"],
                       n_junctions=sum(b<c for (_,b),(c,_) in zip(cds,cds[1:])),**results[key])
            if not seen:
                writer = csv.DictWriter(f,fieldnames=list(rec),delimiter="\t",lineterminator="\n")
                writer.writeheader()
            seen.add(tag)
            writer.writerow(rec)
    print("RNA_EVIDENCE_CHECKED",len(seen),len(results),hashlib.sha256(out.read_bytes()).hexdigest())


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],*map(Path,sys.argv[3:]))
