"""Describe the extent of unique RNA alignments. No structures are removed."""
from pathlib import Path
import sys

from combine import checked,read,write

HERE=Path(__file__).resolve().parent


def stats(rows):
    any_bp=half=full=multi=one=pooled=0
    for r in rows:
        n,covered,junctions=(int(r[k]) for k in ("cds_bp","peak_unique_bp","n_junctions"))
        if n<=0 or not 0<=covered<=n or junctions<0:
            raise ValueError("Invalid coding length or read coverage")
        any_bp+=covered>0
        half+=2*covered>=n
        full+=covered==n
        if junctions:
            x,y=int(r["runs_with_all_junctions"]),int(r["all_junctions_pooled"])
            if y not in (0,1) or x<0 or (x and not y):
                raise ValueError("Inconsistent junction evidence")
            multi+=1
            one+=x>0
            pooled+=y
        elif (r["runs_with_all_junctions"],r["all_junctions_pooled"])!=("NA","NA"):
            raise ValueError("Unexpected junction evidence")
    return dict(n=len(rows),any_bp=any_bp,half_or_more=half,full=full,multi=multi,
                all_in_one_library=one,all_across_libraries=pooled)


def lengths(targets):
    for line in (HERE/"targets.sha256").read_text().splitlines():
        sha,name=line.split()
        for r in checked(targets/name,sha):
            parts=[tuple(map(int,k.split("-"))) for k in r["cds"].split(",")]
            if any(a<0 or b<=a for a,b in parts) or any(b>c for (_,b),(c,_) in zip(parts,parts[1:])):
                raise ValueError("Non-disjoint coding intervals")
            yield dict(species=Path(name).stem,arm=r["arm"],protein_id=r["protein_id"],cds_bp=sum(b-a for a,b in parts))


if __name__=="__main__":
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    table=HERE/"coding_lengths.tsv"
    if len(sys.argv)==2:
        write(table,list(lengths(Path(sys.argv[1]))))
    key=lambda r:(r["species"],r["arm"],r["protein_id"])
    sizes=checked(table,"f6db75eb6541ce4248c29235fee4b85f30373907b597a0fd16977fef31853f8f")
    size={key(r):r["cds_bp"] for r in sizes}
    result=HERE.parent/"results"
    observations=checked(result/"review_support.tsv","787543a4165adba13d5902f26f82080a450491ab1043df81e12b6e9ae9c51ab9")
    assert len(size)==len(sizes)==len(observations)==len({key(r) for r in observations})==19555
    for r in observations:
        r["cds_bp"]=size[key(r)]
    assert {key(r):r["cds_bp"] for r in observations if r["group"]=="candidate"}=={
        key(r):r["cds_bp"] for r in read(HERE/"../../repeat/evidence/candidate_registry.tsv")}
    rows=[]
    for s in ("all","Vpi","Pse","Zjp","Cro"):
        for a in ("HEL","TG_DN","ANN","TIB"):
            for g in ("candidate","exact_unobserved","exact_observed"):
                data=[r for r in observations if (s=="all" or r["species"]==s) and r["arm"]==a and r["group"]==g]
                rows.append(dict(species=s,arm=a,group=g,**stats(data)))
    assert sum(r["n"] for r in rows)==39110
    write(result/"rna_coverage.tsv",rows)
