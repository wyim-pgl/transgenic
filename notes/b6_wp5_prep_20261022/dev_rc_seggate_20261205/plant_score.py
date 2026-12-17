"""CDS-only measures on frozen predictions. No fitting or model inputs."""
from collections import Counter, defaultdict
import gzip
import re

import numpy as np

from _dag_cache_utils import find_disjoint_hit_chain
from score_ath_exposure import union

MB = 1_000_000
COMP = str.maketrans("ACGT", "TGCA")
STOPS = {"TAA","TAG","TGA"}


def coding_dna(genome, key):
    ch, st, ivs = key
    x = "".join(genome[ch][a:b] for a,b in ivs)
    return x if st == "+" else x.translate(COMP)[::-1]


def _terminal(genome, ch, st, ivs, stops, phase):
    if sum(b-a for a,b in stops)!=3:
        return ivs
    bases = {p for a,b in stops for p in range(a,b)}
    if len(bases)!=3:
        return ivs
    extra = sorted(p for p in bases if not any(a<=p<b for a,b in ivs))
    if not extra:
        return ivs
    # Attach only terminal bases. Adjacent existing CDS features remain separate.
    tail = union((p,p+1) for p in extra)
    if st=="+":
        if extra[0] < ivs[-1][1]:
            return ivs
        merged = ivs[:-1] + tuple(union([ivs[-1],*tail]))
    else:
        if extra[-1] >= ivs[0][0]:
            return ivs
        merged = tuple(union([*tail,ivs[0]])) + ivs[1:]
    dna = coding_dna(genome, (ch, st, merged))
    if (phase is not None and (len(dna)-phase)%3) or dna[-3:] not in STOPS:
        return ivs
    terminal = []
    for a,b in (reversed(merged) if st=="+" else merged):
        end = range(b-1,a-1,-1) if st=="+" else range(a,b)
        terminal.extend(end[:3-len(terminal)])
        if len(terminal)==3:
            break
    return merged if bases==set(terminal) else ivs


def read_models(path, genome):
    """Return gene→structures, first phases and counts. A CDS may directly name a gene."""
    genes, tx, cds, stops, audit = set(), {}, defaultdict(dict), defaultdict(set), Counter()
    declared = set()
    with (gzip.open(path,"rt") if str(path).endswith(".gz") else open(path)) as fh:
        for line in fh:
            if line.startswith("##FASTA"):
                break
            if not line.strip() or line.startswith("#"):
                continue
            ch, _, kind, start, end, _, st, phase, fields = line.rstrip("\n").split("\t")
            if kind not in ("gene","mRNA","transcript","CDS","stop_codon"):
                continue
            a,b = int(start)-1, int(end)
            if not 0 <= a < b <= len(genome[ch]):
                raise ValueError(f"Coordinate out of range: {ch} {start} {end}")
            attr = dict(x.split("=",1) for x in fields.split(";") if "=" in x)
            if not attr:
                attr = dict(re.findall(r'(\w+)\s+"([^"]+)"',fields))
            if kind=="gene":
                gid = attr.get("ID") or attr.get("gene_id")
                if gid:
                    genes.add((ch,st,gid))
                continue
            if kind in ("mRNA","transcript"):
                name = attr.get("ID") or attr.get("transcript_id")
                gene = attr.get("Parent") or attr.get("gene_id") or name
                if not name or (ch,st,name) in declared:
                    raise ValueError(f"Missing or repeated transcript {name}")
                declared.add((ch,st,name))
                if tx.setdefault((ch,st,name),tuple(gene.split(","))) != tuple(gene.split(",")):
                    raise ValueError(f"Conflicting transcript parents: {name}")
                continue
            parent = attr.get("Parent") or attr.get("transcript_id")
            if not parent or st not in ("+","-"):
                raise ValueError("Feature lacks parent or strand")
            for tid in parent.split(","):
                k = ch,st,tid
                if "gene_id" in attr and tx.setdefault(k,(attr["gene_id"],)) != (attr["gene_id"],):
                    raise ValueError(f"Conflicting gene IDs for {tid}")
                if kind=="stop_codon":
                    stops[k].add((a,b))
                else:
                    if phase not in ("0","1","2","."):
                        raise ValueError("Invalid CDS phase")
                    cds[k][a,b] = phase
    grouped, phases = defaultdict(set), {}
    for (ch,st,tid), parts in cds.items():
        k = ch,st,tid
        parents = tx.get(k)
        if not parents:
            if k not in genes:
                raise ValueError(f"Unknown coding parent: {k}")
            parents = (tid,)
            audit["direct_gene_parent"] += 1
        ivs = tuple(sorted(parts))
        raw_phase = parts[ivs[0 if st=="+" else -1]]
        audit["unknown_first_phase"] += raw_phase=="."
        first = 0 if raw_phase=="." else int(raw_phase)
        if k in stops:
            longer = _terminal(genome,ch,st,ivs,stops[k],None if raw_phase=="." else first)
            audit["extended_stop"] += longer!=ivs
            ivs = longer
        key = ch,st,ivs
        for gene in parents:
            grouped[ch,st,gene].add(key)
        if key in phases and phases[key]!=first:
            audit["conflicting_phase"] += 1
            first = min(phases[key],first)
        phases[key] = first
    audit["coding_ids"] = len(cds)
    audit["unique_cds"] = len(phases)
    audit["coding_genes"] = len(grouped)
    return grouped, phases, audit


def metric(tp, pred, gold):
    if not 0<=tp<=min(pred,gold):
        raise ValueError("Impossible overlap")
    return dict(tp=tp, pred=pred, ref=gold, precision=tp/pred if pred else None,
                recall=tp/gold if gold else None, f1=2*tp/(pred+gold) if pred+gold else None)


def bp_counts(ref, pred):
    def segments(keys):
        d = defaultdict(list)
        for ch, st, iv in keys:
            d[ch,st].extend(iv)
        return {k:union(s) for k,s in d.items()}
    def size(x):
        return sum(b-a for ivs in x.values() for a,b in ivs)
    r, p = segments(ref), segments(pred)
    shared = 0
    for k in r.keys() & p.keys():
        left, right = r[k],p[k]
        i = j = 0
        while i<len(left) and j<len(right):
            a,b = left[i]
            c,d = right[j]
            shared += max(0, min(b,d)-max(a,c))
            if b<d:
                i+=1
            else:
                j+=1
    return shared,size(p),size(r)


def lengths(key):
    return sum(b-a for a,b in key[2])


def longest(genes):
    return {max(s,key=lambda k:(lengths(k),k)) for s in genes.values()}


def introns(ivs):
    blocks = union(ivs)
    return tuple((x[1],y[0]) for x,y in zip(blocks,blocks[1:]))


def structures(ref, pred):
    out = {"cds_bp":metric(*bp_counts(ref,pred))}
    classes = {
        "tx":lambda s:s,
        "exon":lambda s:{(ch,st,x) for ch,st,ivs in s for x in ivs},
        "intron":lambda s:{(ch,st,x) for ch,st,ivs in s for x in introns(ivs)},
        "ic":lambda s:{(ch,st,gaps) for ch,st,ivs in s if (gaps:=introns(ivs))},
        "single":lambda s:{k for k in s if not introns(k[2])},
        "multi":lambda s:{k for k in s if introns(k[2])},
        "cds_lt1kb":lambda s:{k for k in s if lengths(k)<1000},
        "cds_ge1kb":lambda s:{k for k in s if lengths(k)>=1000},
    }
    for name, fn in classes.items():
        r,p=fn(ref),fn(pred)
        out[name] = metric(len(p & r),len(p),len(r))
    return out


def span_index(grouped):
    by_bin = defaultdict(list)
    for genes in grouped.values():
        ch,st,_=next(iter(genes))
        ivs=union([iv for _,_,parts in genes for iv in parts])
        a,b=ivs[0][0],ivs[-1][1]
        for i in range(a//20000,(b-1)//20000+1):
            by_bin[ch,st,i].append((st,a,b,ivs))
    return by_bin


def contacts(index, ch, st, ivs):
    chunks = range(ivs[0][0]//20000,(ivs[-1][1]-1)//20000+1)
    local = [entry for i in chunks for entry in index.get((ch,st,i),())]
    return len(find_disjoint_hit_chain(st,ivs,local))


def gene_diagnostics(ref, pred):
    idx = span_index(pred)
    missed = split = 0
    for keys in ref.values():
        ch,st,_=next(iter(keys))
        n = contacts(idx,ch,st,union([iv for _,_,ivs in keys for iv in ivs]))
        missed += n==0
        split += n>=2
    idx = span_index(ref)
    modes = set().union(*pred.values())
    fused = sum(contacts(idx,ch,st,ivs)>=2 for ch,st,ivs in modes)
    return dict(ref_genes=len(ref), exact_genes=sum(not models.isdisjoint(modes) for models in ref.values()),
                missed_genes=missed, split_genes=split, fused_tx=fused)


def block_index(genome, size=MB):
    return {key:i for i,key in enumerate((ch,x) for ch,seq in genome.items()
                                         for x in range((len(seq)+size-1)//size))}


def block_counts(ref, pred, order, size=MB):
    counts = np.zeros((len(order),3),dtype=np.int64)
    for j,keys in enumerate((ref & pred,pred,ref)):
        for ch,st,ivs in keys:
            counts[order[ch,ivs[0][0]//size],j]+=1
    return counts


def weights(index, reps=10000, rng=None):
    if rng is None:
        rng = np.random.default_rng(20261216)
    results = np.empty((reps,len(index)),dtype=np.int16)
    by_chrom = defaultdict(list)
    for (ch,i),col in index.items():
        by_chrom[ch].append(col)
    for cols in by_chrom.values():
        n=len(cols)
        results[:,cols] = rng.multinomial(n,[1/n]*n,size=reps)
    return results


def replicates(counts, w):
    hit,pred,gold = (w @ counts).T
    return np.divide(2*hit,pred+gold,where=(pred+gold)>0,out=np.full(len(hit),np.nan))
