"""Validate mapping and source-contig links without reading target annotations."""
from collections import Counter, defaultdict
import csv
import hashlib
from pathlib import Path
import re


def attrs(field):
    pairs=[a.split("=",1) for a in field.strip(";").split(";") if a]
    details=dict(pairs)
    if len(details)!=len(pairs):
        raise ValueError("Ambiguous GFF3 attributes")
    return details


def source_genes(folder, expected):
    manifest={}
    with (folder/"crosswalk.tsv").open() as stream:
        for row in csv.DictReader(stream,delimiter="\t"):
            if row["query"] in manifest:
                raise ValueError("Duplicate donor query")
            manifest[row["query"]] = row
    for k in ('gene','source_cds'):
        values={row[k] for row in manifest.values()}
        if not values or '' in values or len(values)!=expected:
            raise ValueError(f'Duplicate or empty donor {k}')
    origins={}
    with (folder/"reference.gff3").open() as stream:
        for line in stream:
            if line.startswith("#"):
                continue
            ch,_,kind,a,b,_,strand,_,info=line.rstrip("\n").split("\t")
            names=attrs(info)
            q=names["Name"]
            if kind!="gene" or q!=names["ID"] or q in origins or not 1<=int(a)<=int(b) or strand not in ("+","-"):
                raise ValueError("Invalid reference gene")
            origins[q]=(ch,int(a))
    seen=set()
    with (folder/"reference.cds.fasta").open() as stream:
        for title in stream:
            q=title.removeprefix(">").strip()
            seq=stream.readline().strip()
            if (not title.startswith(">") or q in seen or q not in origins or q not in manifest or
                not seq or len(seq)!=int(manifest[q]["length"]) or
                hashlib.sha256(seq.encode()).hexdigest()!=manifest[q]["sha256"]):
                raise ValueError(f"Unexpected CDS {q}")
            seen.add(q)
    if len(seen)!=expected or seen!=origins.keys() or seen!=manifest.keys():
        raise ValueError("Donor gene, CDS and crosswalk disagree")
    return origins


def audit(folder, origins, lengths, limit, replayed=frozenset()):
    log=(folder/"gmap.log").read_text()
    if (re.findall(r"^Processed (\d+) queries",log,re.M)!=[str(len(origins))]
        or f"-f 2 -n {limit} " not in log or "GMAP version 2025-07-31" not in log):
        raise ValueError("Wrong GMAP completion or settings")
    failed=re.findall(r"^No paths found for (\S+)",log,re.M)
    genes, transcripts, mapped = {}, {}, defaultdict(list)
    with (folder/"gmap.gff3").open() as f:
        for i,line in enumerate(f,1):
            if line.startswith("#") or not line.strip():
                continue
            ch,_,kind,a,b,_,s,_,x = line.rstrip("\n").split("\t")
            a,b = int(a)-1,int(b)
            if ch not in lengths or not 0<=a<b<=lengths[ch] or s not in ("+","-"):
                raise ValueError(f"Bad chromosome, strand or bounds at {i}")
            row=attrs(x)
            if kind=="gene":
                q,ident=row["Name"],row["ID"]
                if q not in origins or ident in genes or not re.fullmatch(re.escape(q)+r"\.path\d+",ident):
                    raise ValueError(f"Wrong donor or repeated path at {i}")
                genes[ident]=(ch,s,a,b,q)
                mapped[q].append(ch)
                continue
            parent=row["Parent"]
            if kind=="mRNA":
                if (parent not in genes or row["ID"] in transcripts
                    or genes[parent]!=(ch,s,a,b,row["Name"])):
                    raise ValueError(f"Mismatched transcript at {i}")
                transcripts[row["ID"]]=(parent,[],[])
                continue
            if kind not in ("exon","CDS") or parent not in transcripts:
                raise ValueError(f"Unlinked feature {kind} at {i}")
            p,exons,cds=transcripts[parent]
            chrom,strand,left,right,query=genes[p]
            if (ch,s)!=(chrom,strand) or not left<=a<b<=right or row.get("Name",query)!=query:
                raise ValueError(f"Feature inconsistent with path at {i}")
            (cds if kind=="CDS" else exons).append((a,b))
    if (not transcripts or genes.keys() & transcripts.keys() or len(transcripts)!=len(genes)
        or {v[0] for v in transcripts.values()}!=genes.keys()):
        raise ValueError("Missing transcripts")
    if (len(set(failed))!=len(failed) or set(failed)!=origins.keys()-mapped.keys()
        or any(len(v)>limit for v in mapped.values())):
        raise ValueError("Unaccounted queries or excess paths")
    actual=Counter()
    for line in (folder/"Allele.ctg.table").read_text().splitlines():
        ch,start,*seqs=line.split()
        if not seqs or len(set(seqs))!=len(seqs) or not set(seqs)<=lengths.keys():
            raise ValueError("Duplicate or invalid contig")
        actual[ch,int(start),tuple(sorted(seqs))]+=1
    expected=Counter((*origins[q],tuple(sorted(set(seqs)))) for q,seqs in mapped.items())
    if actual!=expected:
        raise ValueError("Source position or target set differs in allele table")
    calls=dict(cds=set(),mapped_exons=set())
    n_empty=disagreements=0
    if not replayed <= mapped.keys():
        raise ValueError('Unregistered replay query')
    for parent,exons,cds in transcripts.values():
        ch,s,left,right,q=genes[parent]
        if exons and (min(x for x,_ in exons)!=left or max(y for _,y in exons)!=right):
            if q not in replayed:
                raise ValueError(f"Unverified parent span discrepancy: {q}")
            disagreements+=1
        if (not exons or len(set(exons))!=len(exons) or len(set(cds))!=len(cds)
            or any(not any(x<=a<b<=y for x,y in exons) for a,b in cds)):
            raise ValueError(f"Invalid exon/CDS relationship for {parent}")
        calls["mapped_exons"].add((ch,s,tuple(sorted(exons))))
        if cds:
            calls["cds"].add((ch,s,tuple(sorted(cds))))
        else:
            n_empty+=1
    return dict(queries=len(origins),unmapped=len(failed),mapped_queries=len(mapped),paths=len(genes),
        multi_path=sum(len(v)>1 for v in mapped.values()), multi_contig=sum(len(set(v))>1 for v in mapped.values()),
        contig_links=sum(len(set(v)) for v in mapped.values()), paths_without_cds=n_empty,
        span_disagreements=disagreements,replayed_queries=len(replayed),
        unique_cds=len(calls["cds"]),unique_exon_paths=len(calls["mapped_exons"])), calls
