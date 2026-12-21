"""Use the original units for side-by-side comparisons with one GMAP path."""
import csv
from math import isclose
from pathlib import Path
from statistics import mean

TARGETS=("Vpi","Pse","Zjp","Cro")
TOTALS=("tx_tp","tx_pred","tx_ref","exact_genes","ref_genes","n_proteins","omark_assessed","omark_below_k")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f,delimiter="\t"))


def select(rows,**keys):
    item,=(r for r in rows if all(r[k]==v for k,v in keys.items()))
    return item


def row(mode,arm,donor,role,sp,metrics,genes,protein,longest):
    tx=select(metrics,unit="tx")
    n,used,short=(int(protein[k]) for k in TOTALS[-3:])
    complete,single,duplicated,fragmented,missing=(int(protein[k]) for k in
        ("complete","single","duplicated","fragments","missing"))
    groups=[int(protein[k]) for k in ("consistent","inconsistent","unknown","contamination")]
    if (min(*groups,single,duplicated,fragmented,missing,short)<0 or complete!=single+duplicated
            or complete+fragmented+missing!=1614 or sum(groups)!=used or n!=used+short or used<=0):
        raise ValueError(f"Invalid protein categories for {sp} {arm}")
    assert int(genes["unique_cds"])==int(tx["pred"])
    assert isclose(int(protein["consistent"])/used,float(protein["omark_consistency"]))
    assert isclose(int(protein["complete"])/1614,float(protein["busco_complete"]))
    return dict(species=sp,mode=mode,arm=arm,donor=donor,role=role,
        tx_tp=int(tx["tp"]),tx_pred=int(tx["pred"]),tx_ref=int(tx["ref"]),
        tx_precision=float(tx["precision"]),tx_recall=float(tx["recall"]),tx_f1=float(tx["f1"]),
        ic_f1=float(select(metrics,unit="ic")["f1"]),cds_bp_f1=float(select(metrics,unit="cds_bp")["f1"]),
        longest_tx_f1=float(longest),exact_genes=int(genes["exact_genes"]),ref_genes=int(genes["ref_genes"]),
        n_proteins=n,omark_assessed=used,omark_below_k=short,
        busco_complete=float(protein["busco_complete"]),omark_consistency=float(protein["omark_consistency"]))


def averages(rows):
    result=[]
    for arm in dict.fromkeys(r["arm"] for r in rows if r["role"]=="main"):
        values=[r for r in rows if r["arm"]==arm and r["role"]=="main"]
        if len(values)!=4 or {r["species"] for r in values}!=set(TARGETS):
            raise ValueError(f"Missing or repeated species for {arm}")
        columns=[k for k in values[0] if k not in ("species","mode","arm","donor","role")]
        data={k:(sum if k in TOTALS else mean)(x[k] for x in values) for k in columns}
        result.append(dict(mode=values[0]["mode"],arm=arm,n_species=4,**data))
    return result


def original_rows(base):
    summary=read(base/"overview.tsv")
    structural=read(base/"structural.tsv")
    genes=read(base/"diagnostics.tsv")
    quality=read(base/"protein/proteomes.tsv")
    rows=[]
    for item in summary:
        if item["mode"] not in ("DNA","protein","ETP"):
            continue
        a=item["arm"]
        for sp in TARGETS:
            metrics=[r for r in structural if (r["species"],r["arm"])==(sp,a)]
            rows.append(row(item["mode"],a,"NA","main",sp,metrics,select(genes,species=sp,arm=a),
                            select(quality,species=sp,arm=a),select(metrics,unit="longest_tx")["f1"]))
    assert len(rows)==36
    for result in averages(rows):
        old=select(summary,arm=result["arm"])
        for k in ("tx_tp","tx_pred","tx_ref","exact_genes","ref_genes"):
            assert int(old["sum_"+k])==result[k]
        for k in ("tx_precision","tx_recall","tx_f1","longest_tx_f1","ic_f1","cds_bp_f1"):
            assert isclose(float(old["mean_"+k]),result[k],rel_tol=1e-13)
    return rows


def compare(base,folder):
    from score_gmap import SOURCES
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    rows=original_rows(base)
    metrics=read(folder/"structural.tsv")
    genes=read(folder/"diagnostics.tsv")
    quality=read(folder/"proteomes.tsv")
    peptides=read(folder/"peptides.tsv")
    macro=read(folder/"macro.tsv")
    jobs=read(folder/"verified_jobs.tsv")
    keys={(s,"GMAP_"+d) for s,d in SOURCES}
    if (len(peptides)!=len(SOURCES) or {(p["species"],p["donor"]) for p in peptides}!=SOURCES.keys()
            or any(len(data)!=len(keys) or {(x["species"],x["arm"]) for x in data}!=keys for data in (quality,jobs))):
        raise ValueError("Missing, duplicate or unexpected GMAP donor")
    for records in (peptides,genes,metrics):
        if any(SOURCES.get((r["species"],r["donor"]))!=r["role"] for r in records):
            raise ValueError("Inconsistent donor role")
    for p in peptides:
        sp,d=p["species"],p["donor"]
        label="GMAP_"+d
        job=select(jobs,species=sp,arm=label)
        assert p["n"]=="1" and p["protein_sha256"]==job["protein_sha256"]
        q=select(quality,species=sp,arm=label)
        if (p["representative_proteins"]!=job["proteins"] or q["n_proteins"]!=job["proteins"]
                or any(q[k]!=job[k] for k in ("omark_assessed","omark_below_k","busco_sha","omark_sha"))):
            raise ValueError(f"Quality record differs from the verified job for {sp} {d}")
        g=select(genes,species=sp,donor=d,n="1")
        native=[r for r in metrics if (r["species"],r["donor"],r["n"],r["method"])==(sp,d,"1","cds")]
        record=row("donor_CDS","GMAP",d,p["role"],sp,native,g,q,g["longest_f1"])
        assert all(r["ref_genes"]==record["ref_genes"] and r["tx_ref"]==record["tx_ref"] for r in rows if r["species"]==sp)
        rows.append(record)
    means=averages(rows)
    assert len(rows)==42 and len(means)==10 and len(quality)==len(jobs)==len(peptides)==6
    tx=select(means,arm="GMAP")["tx_f1"]
    for arm in means:
        if arm["arm"]!="GMAP":
            c=select(macro,method="cds",n="1",baseline=arm["arm"])
            assert isclose(float(c["gmap_f1"]),tx) and isclose(float(c["baseline_f1"]),arm["tx_f1"])
            assert isclose(float(c["delta"]),tx-arm["tx_f1"],abs_tol=1e-12)
    for name,data in (("target_comparison",rows),("four_species",means)):
        with (folder/(name+".tsv")).open("x") as f:
            w=csv.DictWriter(f,fieldnames=data[0].keys(),delimiter="\t",lineterminator="\n")
            w.writeheader()
            w.writerows(data)


if __name__=="__main__":
    root=Path(__file__).resolve().parent
    compare(root.parents[1]/"results",root/"results")
