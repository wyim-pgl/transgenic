"""Reduce all 12 verified placement shards to distinct CDS projections and organism coverage."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from independent_inputs import digest
from plant_rna_tracks import frozen


def aggregate(lines, length, ex):
    organisms = defaultdict(set)
    sig = {}
    for line in lines:
        strand, org, query, coords = line.rstrip().split("\t")
        if strand not in ("+", "-") or not org or not query.startswith(org+":"):
            raise ValueError("Incorrect query, organism or strand")
        blocks = [tuple(map(int, block.split("-"))) for block in coords.split(",")]
        prev = 0
        for a,b,phase in blocks:
            if not prev <= a < b <= length or phase not in (0,1,2):
                raise ValueError("Invalid miniprot coordinates")
            prev = b
            organisms[org].add((a,b))
        key = (strand,tuple((a,b) for a,b,_ in blocks))
        phases = tuple(p for _,_,p in blocks)
        # Preserve a deterministic tie break; all equivalent projections retain their query in primary.tsv.gz.
        if key not in sig or (phases,query) < sig[key]:
            sig[key] = (phases,query)
    diff = np.zeros(length+1, dtype=np.int64)
    for blocks in organisms.values():
        ex.union_add(diff, sorted(blocks))
    counts = np.cumsum(diff)
    if counts.min() < 0 or counts.max() > len(organisms) or counts[-1] != 0:
        raise ValueError("Inconsistent organism coverage")
    return sig, np.log1p(counts[:-1]).astype(np.float32).astype(np.float16).reshape(-1,1)


def write_projection(fh, ch, sig, offset):
    for i, ((st, blocks), (phases, query)) in enumerate(sorted(sig.items(), key=lambda r:(r[0][1],r[0][0])),offset+1):
        key = f"mp.g{i}"
        a, b = blocks[0][0]+1, blocks[-1][1]
        print(ch,"miniprot","gene",a,b,".",st,".",f"ID={key}",sep="\t",file=fh)
        print(ch,"miniprot","mRNA",a,b,".",st,".",f"ID={key}.t1;Parent={key};Name={query}",sep="\t",file=fh)
        for (start,end),ph in zip(blocks,phases,strict=True):
            print(ch,"miniprot","CDS",start+1,end,".",st,ph,f"Parent={key}.t1",sep="\t",file=fh)


def pack(root, sp, records, sha):
    ts, ex = frozen(root / "a2")
    manifest = root / "manifest/assemblies.tsv"
    if digest(manifest) != "4e3d0532f76277d0bebddd31feb79c98f96761ae88832df1ad90a2133cfef5cd":
        raise ValueError("Genome register changed")
    with manifest.open() as fh:
        row, = [x for x in csv.DictReader(fh,delimiter="\t") if x["species"]==sp]
    fa = root / "data/prepped" / sp / "nuclear.fa"
    if digest(fa)!=row["nuclear_fasta_sha256"] or digest(records)!=sha:
        raise ValueError("Source digest changed")
    lengths = {l.split()[0]:int(l.split()[1]) for l in Path(str(fa)+".fai").read_text().splitlines()}
    if len(lengths)!=int(row["n_seq"]) or sum(lengths.values())!=int(row["bp"]):
        raise ValueError("Incorrect chromosome index")
    with records.open() as fh:
        parts = sorted([r for r in csv.DictReader(fh,delimiter="\t") if r["species"]==sp],
                       key=lambda r:int(r["chunk"]))
    if [int(r["chunk"]) for r in parts] != list(range(12)):
        raise ValueError("Missing or overlapping protein shards")
    if sum(int(r["queries"]) for r in parts) != (12024281 if sp == "Vpi" else 12115085):
        raise ValueError("Protein source count mismatch")
    work = root / "data/projection" / sp
    target = root / "data/tracks" / sp / "protein"
    bins = work / "by_chrom"
    bins.mkdir(exist_ok=False,parents=True)
    target.mkdir(exist_ok=False,parents=True)
    sources, hashes = {}, {}
    raw = unique = 0
    with ExitStack() as stack:
        files = {ch:stack.enter_context((bins/f"{ch}.tsv").open("x")) for ch in lengths}
        for part in parts:
            folder = root / "data/accepted" / Path(part["file"]).parent.name
            info = json.loads((folder/"qc.json").read_text())
            p = folder / "primary.tsv.gz"
            if (info["code"]!="c7bea735937fd0d80018c356f78ba0b8caf8fbd01ca58058326924448fca25ec"
                    or info["species"]!=sp or info["source"]!=part["sha256"] or digest(p)!=info["output"]
                    or info["stats"]["placements"]!=int(part["mrna"])):
                raise ValueError("Unverified alignment source")
            before = raw
            with gzip.open(p,"rt") as fh:
                for line in fh:
                    ch, rest = line.split("\t",1)
                    files[ch].write(rest)
                    raw += 1
            if raw-before != info["stats"]["accepted"]:
                raise ValueError("Lost protein placements")
            sources[part["chunk"]] = info["output"]
            print("SPLIT",sp,part["chunk"],raw-before)
    gff = work / "projected.gff3.gz"
    with gzip.open(gff,"xt",compresslevel=2) as fh:
        fh.write("##gff-version 3\n")
        for ch, length in lengths.items():
            with (bins/f"{ch}.tsv").open() as inp:
                sig, track = aggregate(inp, length, ex)
            write_projection(fh,ch,sig,unique)
            unique += len(sig)
            dest = target / f"{ch}.npz"
            np.savez_compressed(dest,tracks=track)
            with np.load(dest,allow_pickle=False) as f:
                if not np.array_equal(f["tracks"],track):
                    raise ValueError("Corrupt protein tracks")
            hashes[ch] = digest(dest)
            print("PROJECTION",sp,ch,len(sig),int(np.count_nonzero(track)),hashes[ch])
            del sig,track
    with gzip.open(gff,"rt") as fh:
        if not unique or sum("\tmRNA\t" in l for l in fh)!=unique:
            raise ValueError("Truncated projection")
    meta = dict(species=sp,mode="protein",fasta=row["nuclear_fasta_sha256"],sources=sources,
                primary=raw, unique=unique, gff=digest(gff), hashes=hashes, register=sha,
                track_spec=ts.TRACK_SPEC_SHA, code=digest(Path(__file__)))
    (target/"tracks.json").write_text(json.dumps(meta,sort_keys=True,indent=1)+"\n")
    print("PROTEIN_TRACKS_VERIFIED",sp,raw,unique,digest(target/"tracks.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("sp",choices=("Vpi","Pse","Zjp","Cro"))
    p.add_argument("records",type=Path)
    p.add_argument("sha")
    pack(**vars(p.parse_args()))
