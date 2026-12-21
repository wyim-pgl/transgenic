"""Recover all previously flagged CDS structures without conditioning on reference truth."""
import json
from pathlib import Path
import sys


def removed_after_support(original, baseline, held_out):
    if not (baseline | held_out) <= original:
        raise ValueError("Support was joined to a different set of proteins")
    return original - baseline - held_out


def evaluate(matched, gene_hits, removed, tp, pred, ref):
    lost = len(removed & matched)
    left = tp-lost
    n = pred-len(removed)
    if not (0<=left<=min(n,ref) and n>0 and matched and ref>0):
        raise ValueError("Invalid original denominators")
    return dict(removed_tp=lost,removed_fp=len(removed)-lost,
                lost_genes=sum(bool(g) and g<=removed for g in gene_hits),
                tp=left,pred=n,ref=ref,precision=left/n,recall=left/ref,f1=2*left/(n+ref))


def gene_hits(genes,ids):
    # Each gene has a handful of structures. Scan those once per gene.
    hits = (sorted(ids[key] for key in variants if key in ids) for variants in genes)
    return [row for row in hits if row]


def build(base,work,out):
    from refinement_overlap import SOURCES, frozen, inputs, rs
    paths, scores = frozen(base,work)
    prior=rs.panel.read_tsv(rs.red.checked(work/"repeat/support/filters.tsv",
        "b64828454df1938409a4189a94251c4f3d7c2e63364d8aa8c39e1d2ba576954d"))
    expected={(r["species"],r["arm"]):r for r in prior
              if r["filter"]=="repeat_without_evidence" and r["cut"]=="ge50"}
    checks=[]
    out.mkdir()
    for row in rs.red.registers(work/"manifest",work/"repeat/inputs.tsv"):
        sp=row["species"]
        genome,masks,gold,ref,rna,protein=inputs(row,base,paths)
        genes=rs.sc.read_models(base/"ref"/(sp+".nuclear.gff3"),genome)[0]
        targets=[]
        for arm in (*SOURCES,"TG_DN"):
            calls=rs.sc.read_models(paths[sp,arm],genome)[1]
            ids={k:f"p{i}" for i,k in enumerate(sorted(calls),1)}
            selected={k for k in ids if rs.red.describe(k,masks)[2]>=3
                      and not rs.support(k,rna) and not rs.support(k,protein)}
            for ch,strand,cds in sorted(selected):
                targets.append(dict(arm=arm,protein_id=ids[ch,strand,cds],group="ge50_without_tracks",
                             chrom=ch,strand=strand,cds=",".join(f"{a}-{b}"for a,b in cds)))
            hits=gene_hits(genes.values(),ids)
            matched=sorted(ids[k] for k in (gold & ids.keys()))
            counts=scores[sp,arm]
            assert len(matched)==counts[0] and len(ids)==counts[1] and len(gold)==counts[2]
            got=evaluate(set(matched),list(map(set,hits)),{ids[k] for k in selected},*counts)
            old=expected[sp,arm]
            for col,x in got.items():
                if abs(float(old[col])-x)>1e-11:
                    raise ValueError(f"Frozen filter mismatch: {sp} {arm} {col}")
            checks.append(dict(species=sp,arm=arm,n=len(selected),**got))
            (out/f"{sp}_{arm}.json").write_text(json.dumps(dict(matched=matched,hits=hits,counts=counts)))
        p=out/(sp+".tsv")
        rs.panel.write(p,targets)
        print("FLAGGED",sp,len(targets),rs.digest(p),flush=True)
        del genome,masks,gold,ref,rna,protein,genes
    assert sum(x["n"] for x in checks)==10273 and len(checks)==16
    rs.panel.write(out/"filter_reproduction.tsv",checks)
    print("REPRODUCED_ORIGINAL_FILTER")


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))
