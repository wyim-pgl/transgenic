"""Apply a committed training-only filter to cached development calls. No holdout access."""
import argparse
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np

import ep4_long_filter as lf
from ep4_long_filter import CU, e, rank, HEAD

LOGITS = "f2d6621f35aa063da451ed6f890971a8102a94cce61da1954499c5a7b8d05220"
ORIGINAL = "25ccd130d567e0c656c809a7403b8e48e88a7eb8bac95ce12ccd32ff1f01a847"
CALLS = {"k5":"4cc0839cdc37f929fc5b30d686aae4927b7622a118e483c87fc51bc921194e96",
         HEAD:"477c09cb44a68b57c43a55d9f2b74b7b1064a3f6a37f56a6097f2635cab619d9"}


def read_policy(path,digest):
    if CU.file_sha256(path)!=digest:
        raise ValueError("Unpinned policy")
    p = json.loads(path.read_text())
    expected = dict(code=CU.file_sha256(Path(lf.__file__)),training=lf.TRAINED,panel=lf.PANEL,
                    head=HEAD,k5=e.det.FROZEN,features=list(rank.FEATURES))
    if any(p.get(k)!=v for k,v in expected.items()):
        raise ValueError("Unexpected model, inputs or code")
    model = rank.LinearScores(**p["model"])
    if len(model.weights)!=len(rank.FEATURES) or not all(map(math.isfinite,(*model.weights,model.intercept,p["threshold"]))):
        raise ValueError("Invalid coverage weights or threshold")
    return model,p["threshold"]


def counts(gold,calls,flags):
    ref = lf.precision.reference_bases(gold)
    matched = [lf.precision.covered(ref,c.key) for c in calls]
    return dict(calls=len(calls),exact=sum(c.key in gold for c in calls),
                matched_bp=sum(matched),unmatched_bp=sum(c.gene[5] for c in calls)-sum(matched),
                new=sum(flags),new_zero=sum(new and m==0 for m,new in zip(matched,flags,strict=True)),
                new_exact=sum(new and c.key in gold for c,new in zip(calls,flags,strict=True)))


def reject(base,trial,before,after):
    reasons = e.reject(trial,base)
    for n in (30720,61440):
        tier = f"tier_{n}"
        if not trial[tier]["tx_f1"]>base[tier]["tx_f1"]:
            reasons.append(tier+" transcript F1")
    for key in ("unmatched_bp","new_zero"):
        if not after[key]<before[key]:
            reasons.append(key)
    return reasons


def apply(row,old,corrected,k5,model,threshold):
    original,full,choices,flags = lf.decode(row["sequence"],old,corrected,k5)
    selected = lf.keep(choices,flags,model,threshold)
    filtered = lf.render(selected)
    if lf.structures(filtered)!={c.key for c in selected}:
        raise ValueError("Output changed during filtering")
    gold = lf.structures(row["gff"])
    kept_flags = lf.new_locations(lf.structures(original),selected)
    return original,full,filtered,{HEAD:counts(gold,choices,flags),"filtered":counts(gold,selected,kept_flags)}


def totals(records):
    result = {}
    for bp in [None,*lf.bi.SIZES]:
        group = [r for r in records if bp is None or r["bp"]==bp]
        result[str(bp or "all")] = {arm:{k:sum(r[arm][k] for r in group) for k in group[0][arm]}
                                   for arm in (HEAD,"filtered")}
    return result


def checked(folder,name,digests):
    if name not in digests:
        raise ValueError(f"Unregistered logit file {name}")
    data = (folder/name).read_bytes()
    if hashlib.sha256(data).hexdigest()!=digests[name]:
        raise ValueError(f"Changed logit file {folder/name}")
    return BytesIO(data)


def evaluate(a2,base,boundary,frozen,policy,policy_sha,logits,out):
    model,threshold = read_policy(policy,policy_sha)
    if CU.file_sha256(logits)!=LOGITS:
        raise ValueError("Expected the frozen dev logits manifest")
    hashes = json.loads(logits.read_text())
    dev = boundary/"score/dev"
    if CU.file_sha256(dev/"report.json")!=ORIGINAL:
        raise ValueError("Original development scores changed")
    reference = json.loads((dev/"report.json").read_text())
    saved = {}
    for name,digest in CALLS.items():
        path = dev/(name+"_calls.json")
        if CU.file_sha256(path)!=digest:
            raise ValueError("Reference calls changed")
        saved[name] = json.loads(path.read_text())
    cache = base/"dev_ens_cache"
    meta = json.loads((cache/"meta.json").read_text())
    if (meta["bundle_jsonl_sha256"],meta["ev_npz_sha256"])!=rank.BENCHMARKS["dev"]:
        raise ValueError("Wrong development cache")
    k5 = rank.load_ranker(frozen,e.det.CFG,meta,e.det.FROZEN)
    rows = lf.bi.panel(a2,"dev")
    records,original,full,filtered = [],[],[],[]
    out.mkdir(parents=True,exist_ok=False)
    for r in rows:
        rn = str(r["rn"])
        f = f"rn_{rn}.npz"
        original_npz = checked(cache/"de_novo",f,hashes["k5"])
        corrected_npz = checked(dev/HEAD,f,hashes[HEAD])
        with np.load(original_npz,allow_pickle=False) as x, np.load(corrected_npz,allow_pickle=False) as y:
            a,b,c,stats = apply(r,(x["seg_logits"],x["bnd_logits"]),(y["seg_logits"],y["bnd_logits"]),
                                k5,model,threshold)
        if a!=saved["k5"][rn] or b!=saved[HEAD][rn]:
            raise ValueError(f"Original output changed at {rn}")
        records.append(dict(rn=r["rn"],bp=len(r["sequence"]),**stats))
        original.append(a)
        full.append(b)
        filtered.append(c)
    control = e.score(rows,original,original)
    raw = e.score(rows,original,full)
    if control!=reference["k5"] or raw!=reference["trials"][HEAD]:
        raise ValueError("Failed to reproduce the two registered development reports")
    trial = e.score(rows,original,filtered)
    changes = totals(records)
    for size,arms in changes.items():
        for arm,sc in [(HEAD,raw),("filtered",trial)]:
            values = arms[arm]
            precision = values["matched_bp"]/max(1,values["matched_bp"]+values["unmatched_bp"])
            group = sc["all" if size=="all" else "tier_"+size]
            if group["pred_genes"]!=values["calls"] or abs(group["bp_p"]-precision)>1e-10:
                raise ValueError("Inconsistent transcript or base accounting")
    reasons = reject(control,trial,changes["all"][HEAD],changes["all"]["filtered"])
    report = dict(panel="dev",data_sha256=rank.DEV_SHA,policy_sha256=policy_sha,baseline=ORIGINAL,logits=LOGITS,
                  code=CU.file_sha256(Path(__file__)),k5=control,full=raw,filtered=trial,
                  changes=changes,passed=not reasons,rejected_by=reasons)
    by_id = {str(r["rn"]):c for r,c in zip(rows,filtered,strict=True)}
    CU.write_json_atomic(out/"filtered_calls.json",by_id)
    CU.write_json_atomic(out/"counts.json",records)
    CU.write_json_atomic(out/"report.json",report)
    print("FILTER_EVAL_DONE",len(rows),not reasons,reasons,trial["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("a2","base","boundary","frozen","policy","logits","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--policy-sha",required=True)
    evaluate(**vars(p.parse_args()))
