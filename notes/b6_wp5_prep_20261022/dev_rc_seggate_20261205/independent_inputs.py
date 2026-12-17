"""Select nuclear chromosomes and pin reference coordinate names before prediction."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
from pathlib import Path
import re

SPECIES = {"Vitis piasezkii":"Vpi", "Periploca sepium":"Pse",
           "Cyperus rotundus":"Cro", "Zoysia japonica":"Zjp"}


def targets(lines):
    keep = {}
    for line in lines:
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split("\t")
        if fields[1]=="assembled-molecule" and fields[3]=="Chromosome":
            if fields[4] in keep:
                raise ValueError("Repeated chromosome")
            keep[fields[4]] = (fields[0],int(fields[8]))
    return keep


def write_fasta(lines,keep,output):
    current = None
    sizes = {}
    for line in lines:
        if line.startswith(">"):
            current = line[1:].split()[0]
            if current in keep:
                if current in sizes:
                    raise ValueError(f"Duplicate record {current}")
                sizes[current] = 0
                output.write(f">{current}\n")
        elif current in keep:
            seq = line.strip().upper()
            if re.search("[^ACGTRYSWKMBDHVN]",seq):
                raise ValueError(f"Unexpected DNA in {current}")
            sizes[current] += len(seq)
            output.write(seq+"\n")
    if not keep or any(sizes.get(k)!=v for k,(_,v) in keep.items()):
        raise ValueError(f"Nuclear length or IDs changed: {sizes}")
    return sizes


def digest(p,kind="sha256"):
    h=hashlib.new(kind)
    with p.open("rb") as f:
        while block:=f.read(1024*1024):
            h.update(block)
    return h.hexdigest()


def prepare(row,parent):
    code=SPECIES[row["species"]]
    raw=parent/"raw"
    if code=="Zjp":
        fa=raw/"ZJN_r1.1.pseudomol.gz"
        gff=raw/"ZJN_r1.1_pseudomol.gff3.gz"
        if (digest(fa)!="05fabfbaed75b08448629bfdc35dd5c88a8bfdfcf7e837ce6a0bd47ef682d8bb"
             or digest(gff)!="c7d0734032b3e0bcce4fbe80e4f8cfd3eb3cfcf48ff1cdaa00f950de50425869"):
            raise ValueError("Wrong Zoysia input")
        sizes=Counter()
        with gzip.open(fa,"rt") as src:
            for line in src:
                if line.startswith(">"):
                    name=line[1:].split()[0]
                    if not re.fullmatch("Zjn_chr[0-9]{2}",name):
                        raise ValueError(name)
                else:
                    sizes[name]+=len(line.strip())
        keep={k:(k,n) for k,n in sizes.items()}
    else:
        fa=raw/row["fasta"]
        gff=(parent/"ref" if code=="Cro" else raw)/row["annotation"]
        if digest(fa,"md5")!=row["fasta_reported_md5"] or digest(gff,"md5")!=row["annotation_reported_md5"]:
            raise ValueError("Archive checksum mismatch")
        keep=targets((raw/fa.name.replace("_genomic.fna.gz","_assembly_report.txt")).read_text().splitlines())
    path=parent/"prepped"/code
    path.mkdir(parents=True,exist_ok=False)
    dna=path/"nuclear.fa"
    with gzip.open(fa,"rt") as src,dna.open("x") as dst:
        sizes=write_fasta(src,keep,dst)
    if (len(sizes),sum(sizes.values()))!=(int(row["nuclear_sequences"]),int(row["nuclear_bp"])):
        raise ValueError("Panel size differs")
    aliases={v[0] if code=="Cro" else k:k for k,v in keep.items()}
    if len(aliases)!=len(keep):
        raise ValueError("Ambiguous seqid")
    cds=Counter()
    omitted=Counter()
    ref=parent/"ref"/(code+".nuclear.gff3")
    with (gzip.open(gff,"rt") if gff.suffix==".gz" else gff.open()) as src,ref.open("x") as dst:
        dst.write("##gff-version 3\n")
        for l in src:
            if not l.strip() or l.startswith("#"):
                continue
            f=l.rstrip("\r\n").split("\t")
            if len(f)!=9:
                raise ValueError(f"Invalid annotation {l[:100]}")
            if f[0] not in aliases:
                omitted[f[2]]+=1
                continue
            f[0]=aliases[f[0]]
            if not 1<=int(f[3])<=int(f[4])<=sizes[f[0]]:
                raise ValueError(f"Bad interval {f[:6]}")
            if f[2]=="CDS":
                cds[f[0]]+=1
            dst.write("\t".join(f)+"\n")
    if cds.keys()!=keep.keys():
        raise ValueError(f"Missing CDS for {keep.keys()-cds.keys()}")
    with (path/"chroms.tsv").open("x") as out:
        out.write("seqid\tname\tlength\n")
        for k in sizes:
            out.write(f"{k}\t{keep[k][0]}\t{sizes[k]}\n")
    return dict(species=code,assembly=row["assembly"],n_seq=len(sizes),bp=sum(sizes.values()),
                cds_records=sum(cds.values()),excluded_off_chromosome_cds=omitted["CDS"],
                source_sha256=digest(fa),annotation_sha256=digest(gff),seqids_sha256=digest(path/"chroms.tsv"),
                nuclear_fasta_sha256=digest(dna),nuclear_gff_sha256=digest(ref))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("manifest",type=Path)
    p.add_argument("parent",type=Path)
    p.add_argument("species",choices=SPECIES.values())
    a=p.parse_args()
    rows=[r for r in csv.DictReader(a.manifest.open(),delimiter="\t") if SPECIES[r["species"]]==a.species]
    if len(rows)!=1:
        raise ValueError("Expected exactly one registered genome")
    r=prepare(rows[0],a.parent)
    with (a.parent/"provenance"/(a.species+".tsv")).open("x") as o:
        w=csv.DictWriter(o,fieldnames=list(r),delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerow(r)
    print("NUCLEAR_VERIFIED",r)
