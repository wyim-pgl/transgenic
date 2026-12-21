"""Rescore virtual exclusions using RNA observations. Never rewrite any GFF."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from combine import read,write
from filter_set import removed_after_support,evaluate
import plant_panel as panel
import plant_score as sc


def policies(records):
    ids=set(records)
    result={"unfiltered":set(),"assembly_only":set(ids)}
    for label,a,b in [("unique","old_unique","unique_runs"),("any","old_fragments","runs")]:
        original={k for k,r in records.items() if int(r[a])>0}
        extra={k for k,r in records.items() if int(r[b])>0}
        result["original_"+label]=removed_after_support(ids,original,set())
        result["both_"+label]=removed_after_support(ids,original,extra)
    return result


def changes(base,matched,removed,positions):
    counts=base.copy()
    for item in removed:
        idx=positions[item]
        counts[idx,1]-=1
        counts[idx,0]-=int(item in matched)
    if np.any(counts<0) or np.any(counts[:,0]>counts[:,1]):
        raise ValueError("Block counts went out of range")
    return counts


def main(work,subset,observations,output):
    if not __debug__:
        raise ValueError("Use regular Python")
    from independent_inputs import digest
    assert digest(work/"panel/blocks.tsv")=="6948ed2ff6281d73bc419d764cbaca991af99b8b3a71dbb1484059f79b8d4746"
    previous=work/"repeat/support/filters.tsv"
    assert digest(previous)=="b64828454df1938409a4189a94251c4f3d7c2e63364d8aa8c39e1d2ba576954d"
    old={(r["species"],r["arm"]):r for r in read(previous)
         if r["filter"]=="repeat_without_evidence" and r["cut"]=="ge50"}
    all_blocks=read(work/"panel/blocks.tsv")
    data=read(observations)
    assert len(data)==10273
    rng=np.random.default_rng(20261216)
    results, averages=[],defaultdict(list)
    for sp in ("Vpi","Pse","Zjp","Cro"):
        by_arm=defaultdict(list)
        for row in all_blocks:
            if row["species"]==sp:
                by_arm[row["arm"]].append(row)
        order={(r["chrom"],int(r["start0"])//sc.MB):i for i,r in enumerate(by_arm["TG_DN"])}
        weights=sc.weights(order,rng=rng)
        selected=read(subset/(sp+".tsv"))
        for arm in ("HEL","TG_DN","ANN","TIB"):
            current=[r for r in data if r["arm"]==arm and r["species"]==sp]
            inputs={r["protein_id"]:r for r in current}
            masks=policies(inputs)
            positions={r["protein_id"]:order[r["chrom"],int(r["cds"].split("-")[0])//sc.MB]
                       for r in selected if r["arm"]==arm}
            assert len(current)==len(inputs)==len(positions) and inputs.keys()==positions.keys()
            # Load held-back labels only after building every removal set.
            gold=json.loads((subset/f"{sp}_{arm}.json").read_text())
            exact=set(gold["matched"])
            genes=list(map(set,gold["hits"]))
            assert len(exact)==gold["counts"][0] and set().union(*genes)==exact
            obs=by_arm[arm]
            assert [(r["chrom"],int(r["start0"])//sc.MB) for r in obs]==list(order)
            before=np.array([[int(r[c]) for c in ("tp","pred","ref")] for r in obs],dtype=np.int64)
            assert before.sum(axis=0).tolist()==gold["counts"]
            base_draw=sc.replicates(before,weights)
            base_f1=sc.metric(*gold["counts"])["f1"]
            for name,removed in masks.items():
                point=evaluate(exact,genes,removed,*gold["counts"])
                matrix=changes(before,exact,removed,positions)
                assert tuple(matrix.sum(axis=0))==tuple(point[x] for x in ("tp","pred","ref"))
                draws=sc.replicates(matrix,weights)-base_draw
                low,high=panel.interval(draws)
                delta=point["f1"]-base_f1
                if name=="assembly_only":
                    for label,x in dict(**point,delta_f1=delta,low=low,high=high).items():
                        if abs(float(old[sp,arm][label])-x)>1e-10:
                            raise ValueError(f"Baseline mismatch {sp} {arm} {label}")
                results.append(dict(species=sp,arm=arm,rule=name,**point,delta_f1=delta,low=low,high=high))
                averages[arm,name].append((point,delta,draws))
    combined=[]
    for (arm,name),v in averages.items():
        assert len(v)==4
        points,deltas,draws=zip(*v)
        low,high=panel.interval(np.mean(draws,axis=0))
        combined.append(dict(arm=arm,rule=name,removed_tp=sum(r["removed_tp"] for r in points),
                             removed_fp=sum(r["removed_fp"] for r in points),
                             lost_genes=sum(r["lost_genes"] for r in points),
                             mean_f1=np.mean([r["f1"] for r in points]),delta_f1=np.mean(deltas),low=low,high=high))
    assert len(combined)==24 and len(results)==96
    output.mkdir()
    write(output/"rna_filter_species.tsv",results)
    write(output/"rna_filter_means.tsv",combined)
    print("FILTERS_VERIFIED",len(results),len(combined))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
