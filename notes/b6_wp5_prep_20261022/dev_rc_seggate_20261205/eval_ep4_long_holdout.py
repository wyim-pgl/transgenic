"""One evaluation of the locked location filter on the existing 102 held-out windows."""
import argparse
import json
from pathlib import Path

import numpy as np

import eval_ep4_long_filter as dev
from eval_ep4_long_filter import CU, HEAD, e, lf as f, rank


DEV = "7c127b0fc2babdc05fce9a6ec63ca5e35f7956d996ac0ee13decf7e2830cd179"
POLICY = "9e8f7cdc7b048d626fc02a848a0ea6179b99f530d371e7cc39ab88540a08c941"


def require_dev(record):
    expected = dict(panel="dev",passed=True,rejected_by=[],data_sha256=rank.DEV_SHA,policy_sha256=POLICY,
                    logits=dev.LOGITS,baseline=dev.ORIGINAL,code=CU.file_sha256(Path(dev.__file__)))
    if any(record.get(k)!=v for k,v in expected.items()):
        raise ValueError("The passing dev record and its code must be frozen before holdout")
    changes = record["changes"]["all"]
    if dev.reject(record["k5"],record["filtered"],changes[HEAD],changes["filtered"]):
        raise ValueError("Failed development gate")


def filtered(seq,old,changed,k5,model,threshold):
    original,_,choices,flags = f.decode(seq,old,changed,k5)
    selected = f.keep(choices,flags,model,threshold)
    result = f.render(selected)
    if f.structures(result)!={c.key for c in selected}:
        raise ValueError("Selection changed on rendering")
    return original,result


def control(metrics):
    expected = dict(n_win=102,pred_genes=137,ref_genes=147,tx_f1=130/317,ref_hits=108,
                    emp_fp=2,tot_emp=12,bp_f1=.786446045195526,ic_f1=.4330708661417323)
    if any(metrics.get(k)!=v for k,v in expected.items()):
        raise ValueError("K5 holdout control no longer reproduces")


def evaluate(root,a2,base,boundary,frozen):
    require_dev(json.loads(dev.verified(root/"dev/report.json",DEV)))
    model,threshold = dev.read_policy(root/"policy.json",POLICY)
    out = root/"holdout"
    if out.exists():
        raise FileExistsError(out)
    import torch
    torch.set_float32_matmul_precision("highest")
    heads = e.load_heads(boundary/"trained",f.TRAINED,[HEAD])
    encoder,ctx = e.enc.load_ep4(a2)
    k5 = rank.load_ranker(frozen,e.det.CFG,rank.FROZEN_ENCODERS,e.det.FROZEN)
    cache = base/"holdout_ens_cache"
    meta = json.loads((cache/"meta.json").read_text())
    rank.check_encoders(meta)
    if (meta["bundle_jsonl_sha256"],meta["ev_npz_sha256"])!=rank.BENCHMARKS["holdout"] or meta["n_rows"]!=102:
        raise ValueError("Holdout ensemble mismatch")
    rows = e.bi.panel(a2,"holdout")
    if len(rows)!=102 or len({r["rn"] for r in rows})!=102:
        raise ValueError("Wrong holdout window count")
    out.mkdir(exist_ok=False)
    original,trial,digests = [],[],{}
    for i,r in enumerate(rows,1):
        rn = r["rn"]
        pred = e.predict(encoder,ctx,heads,[HEAD],r["sequence"],rn)
        filename = f"rn_{rn}.npz"
        with np.load(cache/"de_novo"/filename,allow_pickle=False) as prev:
            for name,x in zip(("seg_logits","bnd_logits"),pred["k5"],strict=True):
                if not np.array_equal(prev[name],x):
                    raise ValueError(f"Ep4 holdout mismatch at {rn} {name}")
        pair = out/"paired"/filename
        CU.savez_atomic(pair,old_seg=pred["k5"][0],old_bnd=pred["k5"][1],
                        seg=pred[HEAD][0],bnd=pred[HEAD][1])
        digests[filename] = CU.file_sha256(pair)
        old,new = filtered(r["sequence"],pred["k5"],pred[HEAD],k5,model,threshold)
        original.append(old)
        trial.append(new)
        if i%20==0 or i==len(rows):
            print("HOLDOUT_REPLAY",i,flush=True)
    base_report = e.score(rows,original,original)
    control(base_report["all"])
    candidate = e.score(rows,original,trial)
    for name,calls in (("k5",original),("filtered",trial)):
        CU.write_json_atomic(out/(name+"_calls.json"),{str(r["rn"]):z for r,z in zip(rows,calls,strict=True)})
    CU.write_json_atomic(out/"paired_sha256.json",digests)
    result = dict(panel="holdout",data_sha256=rank.BENCHMARKS["holdout"][0],dev_sha256=DEV,policy_sha256=POLICY,
                  code=CU.file_sha256(Path(__file__)),k5=base_report,filtered=candidate,
                  passed=e.holdout_ok(base_report,candidate))
    CU.write_json_atomic(out/"report.json",result)
    print("HOLDOUT_DONE",result["passed"],candidate["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root","a2","base","boundary","frozen"):
        p.add_argument("--"+key,type=Path,required=True)
    evaluate(**vars(p.parse_args()))
