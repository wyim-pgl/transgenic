"""Link evidence by frozen protein ID. No reference labels enter a filter decision."""
from collections import Counter, defaultdict
import math
from pathlib import Path
import re
import sys

from combine import checked,read,write


def model(r):
    return r["species"],r["arm"],r["protein_id"]


def load_domains(classes,domains,limits):
    found={}
    scores=defaultdict(list)
    for d in domains:
        e=float(d["evalue"])
        if not math.isfinite(e) or e<0:
            raise ValueError("Bad domain score")
        scores[d["#id"].split("|")[0]].append(e)
    for r in classes:
        item=r["#TE"]
        sp,rest=item.split("_",1)
        arm,protein=rest.rsplit("_",1)
        label=sp,arm,protein
        if (label in found or not re.fullmatch(r"p[1-9][0-9]*",protein)
                or int(protein[1:])>limits[sp,arm] or not scores.get(item)):
            raise ValueError(f"Unexpected domain ID {label}")
        found[label]=dict(te_order=r["Order"],te_family=r["Superfamily"],te_domains=r["Domains"],
                          n_domains=len(scores[item]),min_evalue=min(scores[item]))
    if len(scores)!=len(found):
        raise ValueError("Different classification and domain sets")
    return found


def projections(data):
    result=defaultdict(dict)
    for row in data:
        if row["role"]!="main" or row["n"]!="1":
            continue
        item=result[model(row)]
        field={"cds":"gm_cds","mapped_exons":"gm_exons"}[row["method"]]
        if field in item or item.setdefault("donor",row["donor"])!=row["donor"]:
            raise ValueError("Different donor or duplicate observation")
        item[field]=row["overlap"]
    if any(len(r)!=3 for r in result.values()):
        raise ValueError("Incomplete primary projections")
    return result


def totals(rows):
    return dict(n=len(rows),te_hits=sum(r["n_domains"]>0 for r in rows),
                old_any=sum(int(r["old_fragments"])>0 for r in rows),
                old_unique=sum(int(r["old_unique"])>0 for r in rows),
                extra_any=sum(int(r["runs"])>0 for r in rows),
                extra_unique=sum(int(r["unique_runs"])>0 for r in rows),
                extra_only_unique=sum(int(r["unique_runs"])>0 and not int(r["old_unique"]) for r in rows),
                combined_unique=sum(int(r["unique_runs"])+int(r["old_unique"])>0 for r in rows),
                multi=sum(int(r["n_junctions"])>0 for r in rows),
                old_splice=sum(int(r["old_unique_junctions"])>0 for r in rows),
                extra_splice=sum(int(r["unique_junctions"])>0 for r in rows),
                all_junctions_pooled=sum(r["all_junctions_pooled"]=="1" for r in rows),
                gm_cds_exact=sum(r["gm_cds"]=="identical" for r in rows),
                gm_exons_exact=sum(r["gm_exons"]=="identical" for r in rows),
                gm_cds_same_or_exact=sum(r["gm_cds"] in ("identical","same_strand") for r in rows),
                te_without_unique_rna=sum(r["n_domains"]>0 and int(r["unique_runs"])+int(r["old_unique"])==0 for r in rows))


def run(folder):
    source=Path(__file__).resolve().parent
    registry=read(source/"../../repeat/evidence/candidate_registry.tsv")
    limits={(r["species"],r["arm"]):int(r["proteins"]) for r in read(source/"te_inputs.tsv")}
    te=load_domains(read(source/"screen.cls.tsv"),read(source/"screen.dom.tsv"),limits)
    gm=projections(checked(source.parent/"gmap/results/cds_overlap.tsv",
                           "a311978f403b39e967f936425da2c7baaee2f25660245d33466d2aabf35431c3"))
    rows=checked(folder/"review_support.tsv","787543a4165adba13d5902f26f82080a450491ab1043df81e12b6e9ae9c51ab9")
    screen=checked(folder/"screen_support.tsv","d2464126fc866134c657ac9eea6ce37a463d37d9ae372276701679377838a556")
    extra={model(r):r for r in screen}
    assert len(registry)==5095 and len(te)==5020 and len(limits)==16
    assert len(rows)==len(gm)==19555 and set(gm)=={model(r) for r in rows}
    assert len(screen)==len(extra)==10273
    groups=defaultdict(list)
    linked={}
    for r in rows:
        k=model(r)
        if r["group"] in ("candidate","exact_unobserved"):
            if any(extra[k][x]!=v for x,v in r.items() if x!="group"):
                raise ValueError(f"Inconsistent RNA join {k}")
        obs=dict(**r,**te.get(k,dict(te_order="NA",te_family="NA",te_domains="NA",n_domains=0,min_evalue="NA")),**gm[k])
        groups[k[:2]+(r["group"],)].append(obs)
        if r["group"]=="candidate":
            linked[k]=obs
    if linked.keys()!={model(r) for r in registry}:
        raise ValueError("Changed candidate set")
    report=[{**r,**linked[model(r)]} for r in registry]
    assert all(int(r["peak_unique_bp"])<=int(r["cds_bp"]) for r in report)
    write(folder/"candidates.tsv",report)
    tables=[]
    for (sp,a) in limits:
        for g in ("candidate","exact_unobserved","exact_observed"):
            tables.append(dict(species=sp,arm=a,group=g,**totals(groups[sp,a,g])))
    write(folder/"observations.tsv",tables)
    total=[]
    for a in ("HEL","TG_DN","ANN","TIB"):
        for g in ("candidate","exact_unobserved","exact_observed"):
            total.append(dict(arm=a,group=g,**totals([r for sp,tool in limits if tool==a for r in groups[sp,a,g]])))
    cases=[r for r in report if r["arm"]=="HEL" and r["omark"]=="Consistent_Full" and r["Hybrid"]=="no_overlap"]
    assert len(cases)==46
    total.append(dict(arm="HEL",group="full_without_hybrid_overlap",**totals(cases)))
    write(folder/"evidence_totals.tsv",total)
    write(folder/"review_46.tsv",cases)
    num=Counter(k[:2] for k in te)
    write(folder/"domain_counts.tsv",[dict(species=s,arm=a,proteins=n,classified=num[s,a],
          fraction=num[s,a]/n) for (s,a),n in limits.items()])
    print("ALL_EVIDENCE_JOINED",len(report),len(cases),len(te))


if __name__=="__main__":
    run(Path(sys.argv[1]))
