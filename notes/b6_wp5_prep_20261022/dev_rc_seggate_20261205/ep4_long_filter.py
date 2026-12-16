"""Calibrate one location filter using only the frozen training panel."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import repeat
import json
import math
from pathlib import Path

import numpy as np

import ep4_precision as precision
from ep4_long_panel import bi, CU, e, HEAD, rank, TRAINED


PANEL = "2a3a2777ea9f829d3e42fa51a364cbcf2c2e76aaddd74ed5f8d94cceab663bdf"


def structures(gsf):
    return e.pilot.S4.gsf_cds_structures(gsf,e.pilot.rb)[1]


def new_locations(old, corrected):
    occupied = precision.reference_bases(old)
    return [not precision.covered(occupied,c.key) for c in corrected]


def value(model,c):
    score = float(precision.CostScore(model,model,1).score([c])[0])
    if not math.isfinite(score):
        raise ValueError("Invalid location score")
    return score


def keep(corrected,flags,model,threshold):
    if not math.isfinite(threshold):
        raise ValueError("Invalid threshold")
    return [c for c,new in zip(corrected,flags,strict=True) if not new or value(model,c)>=threshold]


def cutoff(scores):
    if set(scores)!=set(bi.SIZES) or not all(scores.values()):
        raise ValueError("Each length needs an exact new call in reserved training windows")
    pooled = [v for vals in scores.values() for v in vals]
    if not all(map(math.isfinite,pooled)):
        raise ValueError("Nonfinite calibration scores")
    # Ascending index is the maximum number we may lose. Keep every tie.
    bounds = [sorted(values)[len(values)//5] for values in scores.values()]
    return min(sorted(pooled)[len(pooled)//10],*bounds)


def render(calls):
    return e.det.dag.render_genes([c.gene for c in calls],e.det.CFG)[0]


def decode(seq,old,changed,k5):
    original = k5.decode(seq,*old,e.det.CFG)[0]
    options = k5.pick(rank.propose(seq,*changed,e.det.CFG,k5.top_k))
    full = render(options)
    # Resolve opposing strands before filtering. Dropped calls must never admit runners-up.
    emitted = structures(full)
    options = [c for c in options if c.key in emitted]
    if len(options)!=len(emitted) or render(options)!=full:
        raise ValueError("Rendered calls do not match selected structures")
    return original,full,options,new_locations(structures(original),options)


@dataclass(frozen=True)
class Example:
    bp: int
    reserve: bool
    call: rank.Candidate
    new: bool
    matched: int
    exact: bool


def examples(row,root,k5,digest):
    path = root/f"rn_{row['rn']}.npz"
    if CU.file_sha256(path)!=digest:
        raise ValueError(f"Logits changed at {row['rn']}")
    with np.load(path,allow_pickle=False) as a:
        _,_,calls,flags = decode(row["sequence"],(a["old_seg"],a["old_bnd"]),(a["seg"],a["bnd"]),k5)
    gold = structures(row["gff"])
    ref = precision.reference_bases(gold)
    return [Example(len(row["sequence"]),row["reserve"],c,new,precision.covered(ref,c.key),c.key in gold)
            for c,new in zip(calls,flags,strict=True)]


def calibrate(samples):
    fit = [x for x in samples if not x.reserve]
    model = precision.fit_coverage(np.array([x.call.features for x in fit]),
                                  np.array([x.call.gene[5] for x in fit]),
                                  np.array([x.matched for x in fit]))
    reserved = [x for x in samples if x.reserve]
    scored = [(x,value(model,x.call)) for x in reserved if x.new]
    threshold = cutoff({bp:[v for x,v in scored if x.exact and x.bp==bp] for bp in bi.SIZES})
    counts = {}
    for bp in [*bi.SIZES,None]:
        sub = [x for x in reserved if bp is None or x.bp==bp]
        new = [x for x in sub if x.new]
        removed = [x for x,v in scored if (bp is None or x.bp==bp) and v<threshold]
        counts[str(bp or "all")] = dict(calls=len(sub),new=len(new),removed=len(removed),
            exact_new=sum(x.exact for x in new),exact_removed=sum(x.exact for x in removed),
            unmatched_bp=sum(x.call.gene[5]-x.matched for x in sub),
            unmatched_removed=sum(x.call.gene[5]-x.matched for x in removed),
            matched_removed=sum(x.matched for x in removed))
    return dict(model=asdict(model),threshold=threshold,fit_calls=len(fit),reserved=counts)


def train(root,manifest_sha,frozen,out):
    if CU.file_sha256(root/"manifest.json")!=manifest_sha:
        raise ValueError("Calibration cache digest mismatch")
    meta = json.loads((root/"manifest.json").read_text())
    if (meta["training"]!=TRAINED or meta["head"]!=HEAD or meta["encoder"]!=rank.FROZEN_ENCODERS
            or meta["corpus"]!=bi.CORPUS_SHA or meta["indices"]!=bi.rank_panel.INDEX_SHA
            or meta["prior"]!=rank.PANEL_SHA or meta["excluded"]!={k:list(v) for k,v in bi.PANELS.items()}
            or meta["panel"]!=PANEL or CU.file_sha256(root/"train.jsonl")!=PANEL):
        raise ValueError("Unregistered calibration inputs")
    k5 = rank.load_ranker(frozen,e.det.CFG,meta["encoder"],e.det.FROZEN)
    rows = [json.loads(line) for line in (root/"train.jsonl").read_text().splitlines()]
    counts = Counter((len(r["sequence"]),r["empty"],r["reserve"]) for r in rows)
    if (counts!={(bp,b,r):n//3 if r else 2*n//3 for bp in bi.SIZES
                 for b,n in [(True,120),(False,600)] for r in (True,False)}
            or len(meta["files"])!=len(rows) or {str(r["rn"]) for r in rows}!=set(meta["files"])):
        raise ValueError("Wrong partitions or row IDs")
    digests = (meta["files"][str(r["rn"])] for r in rows)
    samples = []
    with ProcessPoolExecutor(4) as pool:
        for i,group in enumerate(pool.map(examples,rows,repeat(root),repeat(k5),digests,chunksize=2),1):
            samples.extend(group)
            if i%200==0 or i==len(rows):
                print("DECODED",i,len(samples),flush=True)
    policy = dict(calibrate(samples),features=rank.FEATURES,manifest=manifest_sha,panel=meta["panel"],
                  training=TRAINED,head=HEAD,k5=e.det.FROZEN,code=CU.file_sha256(Path(__file__)))
    if out.exists():
        raise FileExistsError(out)
    CU.write_json_atomic(out,policy)
    print("CALIBRATED",CU.file_sha256(out),policy["threshold"],policy["reserved"]["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root","frozen","out"):
        p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--manifest-sha",required=True)
    train(**vars(p.parse_args()))
