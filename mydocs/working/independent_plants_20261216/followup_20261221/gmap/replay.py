"""Replay only queries whose native GMAP output has a discontinuity."""
from collections import defaultdict
from pathlib import Path
import re
import sys


def features(file):
    with file.open() as stream:
        for line in stream:
            if not line.strip() or line.startswith("#"):
                continue
            fields=line.rstrip("\n").split("\t")
            if len(fields)!=9:
                raise ValueError("Bad row")
            attrs=dict(x.split("=",1) for x in fields[8].strip(";").split(";") if x)
            q=attrs.get("Name") or attrs["Parent"].split(".")[0]
            if not re.fullmatch("D[0-9]{6}",q):
                raise ValueError(f"Unexpected query {q}")
            yield q,fields,attrs,line


def suspects(file):
    bounds={}
    pieces=defaultdict(list)
    numbers=defaultdict(list)
    for q,f,t,_ in features(file):
        kind=f[2]
        if kind=="mRNA":
            bounds[t["ID"]]=(q,int(f[3]),int(f[4]))
        if kind in ("exon","CDS"):
            tid=t["Parent"]
            if kind=="exon":
                pieces[tid].append((int(f[3]),int(f[4])))
            if "ID" in t:
                m=re.fullmatch(re.escape(tid)+"\\."+kind.lower()+"([0-9]+)",t["ID"])
                if m is None:
                    raise ValueError(f"Unexpected feature numbering {t['ID']}")
                numbers[tid,kind].append(int(m[1]))
    queries=set()
    for tid,(q,a,b) in bounds.items():
        exons=pieces[tid]
        if not exons or a!=min(x for x,y in exons) or b!=max(y for x,y in exons):
            queries.add(q)
        for feature in ("exon","CDS"):
            ids=numbers[tid,feature]
            if sorted(ids)!=list(range(1,len(ids)+1)):
                queries.add(q)
    return queries


def rows(path, names):
    d=defaultdict(list)
    for q,_,_,line in features(path):
        if names is None or q in names:
            d[q].append(line)
    return d


def verify(original, rerun):
    selected=suspects(original)
    if selected:
        before=rows(original,selected)
        after=rows(rerun,None)
        if before.keys()!=selected or before!=after:
            raise ValueError("Replayed queries differ from the original GMAP rows")
    elif rerun.exists() and rerun.stat().st_size:
        raise ValueError("Unexpected replay")
    return selected


def extract(original, source, path):
    selected=suspects(original)
    seen=set()
    with source.open() as inp, path.open("x") as out:
        for header in inp:
            seq=inp.readline()
            q=header[1:].strip()
            if not header.startswith(">") or not seq.strip():
                raise ValueError("Not a two-line CDS FASTA")
            if q in selected:
                if q in seen:
                    raise ValueError("Duplicate selected sequence")
                seen.add(q)
                out.write(header+seq)
    if seen!=selected:
        raise ValueError("Missing candidate")
    print(len(seen))


if __name__=="__main__":
    if sys.argv[1]=="select":
        extract(*map(Path,sys.argv[2:]))
    elif sys.argv[1]=="check":
        names=verify(*map(Path,sys.argv[2:]))
        print("VERIFIED_REPLAY",len(names))
    else:
        raise ValueError("Unknown mode")
