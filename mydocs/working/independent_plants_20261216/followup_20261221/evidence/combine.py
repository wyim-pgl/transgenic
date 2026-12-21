"""Pool observations across libraries without interpreting them as full molecules."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys


def read(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f,delimiter="\t"))


def write(path, rows):
    with Path(path).open("x") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def key(r):
    return r["arm"],r["protein_id"]


def parse_hits(value, n):
    if value=="NA":
        return set()
    ints=[int(v) for v in value.split(",")]
    if len(set(ints))!=len(ints) or not all(1<=i<=n for i in ints):
        raise ValueError("Bad junction index")
    return set(ints)


def summarize(rows):
    first=rows[0][1]
    n=int(first["n_junctions"])
    covered=set()
    high=set()
    samples=set()
    totals=Counter()
    for sample, r in rows:
        if (key(first)!=key(r) or n!=int(r["n_junctions"]) or n<0 or r["group"]!=first["group"]):
            raise ValueError("Different target cohort")
        obs=parse_hits(r["junctions"],n)
        unique=parse_hits(r["unique_junctions"],n)
        bp,ubp,all_reads,uniq_reads,split,usplit=(int(r[k]) for k in
           ("covered_bp","unique_covered_bp","fragments","unique_fragments","junction_fragments","unique_junction_fragments"))
        if not (unique<=obs and 0<=ubp<=bp and 0<=usplit<=split<=all_reads and
                usplit<=uniq_reads<=all_reads and bool(all_reads)==bool(bp) and bool(uniq_reads)==bool(ubp)
                and bool(obs)==bool(split) and bool(unique)==bool(usplit)):
            raise ValueError("Inconsistent support")
        covered.update(obs)
        high.update(unique)
        if uniq_reads:
            samples.add(sample)
        totals.update(runs=int(all_reads>0),unique_runs=int(uniq_reads>0),unique_fragments=uniq_reads,
                      unique_junction_fragments=usplit,unique_junction_runs=int(usplit>0),
                      runs_with_all_junctions=int(n>0 and len(unique)==n))
    return dict(n_junctions=n,runs=totals["runs"],unique_runs=totals["unique_runs"],unique_samples=len(samples),
                unique_fragments=totals["unique_fragments"],peak_unique_bp=max(int(r["unique_covered_bp"]) for _,r in rows),
                junctions=len(covered),unique_junctions=len(high),unique_junction_runs=totals["unique_junction_runs"],
                unique_junction_fragments=totals["unique_junction_fragments"],
                all_junctions_pooled=int(len(high)==n) if n else "NA",
                runs_with_all_junctions=totals["runs_with_all_junctions"] if n else "NA")


def combine(root, destination, secondary=False):
    panel=read(root/"short_runs.tsv")
    if len(panel)!=43 or len({r["run"] for r in panel})!=43:
        raise ValueError("Missing or repeated validation libraries")
    evidence=[]
    label="screen" if secondary else "review"
    for sp in ("Vpi","Pse","Zjp","Cro"):
        previous=read(root/("baseline_extra" if secondary else "baseline")/(sp+".tsv"))
        prior={key(r):r for r in previous}
        if len(prior)!=len(previous) or not prior:
            raise ValueError("Empty or duplicate control")
        library=[(r["run"],r["sample"]) for r in panel if r["species"]==sp]
        store=defaultdict(list)
        for acc,sample in library:
            obs=read(root/"libraries"/acc/(label+".tsv"))
            if len(obs)!=len(prior) or {key(r) for r in obs}!=prior.keys():
                raise ValueError(f"Incomplete {acc}")
            for row in obs:
                store[key(row)].append((sample,row))
        for k,records in sorted(store.items()):
            source=prior[k]
            if len(records)!=len(library) or source["group"]!=records[0][1]["group"]:
                raise ValueError("Different library or target count")
            before=summarize([("input",source)])
            stats=summarize(records)
            if before["n_junctions"]!=stats["n_junctions"]:
                raise ValueError("Mismatched denominator")
            evidence.append(dict(species=sp,arm=k[0],protein_id=k[1],group=source["group"],
                                  old_fragments=int(source["fragments"]),old_unique=before["unique_fragments"],
                                  old_unique_junctions=before["unique_junctions"],**stats))
    if len(evidence)!=(10273 if secondary else 19555):
        raise ValueError("Incomplete source set")
    write(destination/(label+"_support.tsv"), evidence)


if __name__=="__main__":
    for mode in (False,True):
        combine(Path(sys.argv[1]),Path(sys.argv[2]),mode)
