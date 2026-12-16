"""Replay the two previously scored chromosomes after both location-filter decisions."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np

import eval_ep4_long_holdout as h
import replay_ep4_k5 as old
from eval_ep4_long_holdout import CU, HEAD, dev, e, f, rank
from replay_ep4_k5 import cache, oof

HOLDOUT = "f87820aacedf7908b08b67d0e9097aebf767e4b99b3a64587f4b79005271e618"
TILES = {"Chr4":"1d3879bb9402b2015c0960f7ab70bba8d544028e05d01bb5a62abe84756c2ce3",
         "Chr5":"9d8821dff2db2464ec3ad2ad57a86b1e933168ac834b3049ad40e644086747ca"}
LOGITS = {"Chr4":"a04352692049729790df713601fe68cef4ee96d57ea60e3f3d2975675c4dd492",
          "Chr5":"616079a3918e6a712c877e6284868cff1706f126b6d79a7eae17d7e43350b548"}
GFF = {"Chr4":"f64f9fedac1e006ffbfb852b9451a11f649db1865594a8362d24256bc0885a7e",
       "Chr5":"8e6fec445ce382d65541b78a69d5ed273774a7c9e479dd8fb4ba566c56b15718"}


def validate(root):
    h.require_dev(json.loads(dev.verified(root/"dev/report.json",h.DEV)))
    decision = json.loads(dev.verified(root/"holdout/report.json",HOLDOUT))
    expected = dict(panel="holdout",passed=True,code=CU.file_sha256(Path(h.__file__)),
                    policy_sha256=h.POLICY,dev_sha256=h.DEV,data_sha256=rank.BENCHMARKS["holdout"][0])
    if any(decision.get(k)!=v for k,v in expected.items()):
        raise ValueError("Different or ineligible holdout decision")
    h.control(decision["k5"]["all"])
    if not e.holdout_ok(decision["k5"],decision["filtered"]):
        raise ValueError("Holdout failed")
    return dev.read_policy(root/"policy.json",h.POLICY)


def same(before,current):
    for a,b in zip(before,current,strict=True):
        if a.dtype!=b.dtype or not np.array_equal(a,b):
            raise ValueError("Chromosome control logits do not reproduce")


def process(i,tile,record,seq,orig,changed,k5,model,limit):
    baseline,_,calls,flags = f.decode(seq,orig,changed,k5)
    old.check_baseline(i,tile,record,baseline)
    selected = f.keep(calls,flags,model,limit)
    gsf,feats = e.det.dag.render_genes([c.gene for c in selected],e.det.CFG)
    if f.structures(gsf)!={c.key for c in selected} or len(feats)!=len(selected):
        raise ValueError("Filtered chromosome structures changed on rendering")
    return gsf,feats,len(calls)-len(selected)


def check_report(summary,total):
    qc = summary["gff3_integrity"]
    if (summary["n_tiles"]!=total or sum(summary["tile_status"].values())!=total
            or summary["gffcompare"].get("status")!="ok"
            or not 0<summary["n_pred_genes"]==qc["n_genes"]==qc["n_mrnas"]<=qc["n_cds"]
            or any(qc[k] for k in ("bad_coords","bad_phase","bad_strand","dup_g","dup_m"))):
        raise ValueError("Incomplete chromosome evaluation or invalid GFF3")


def run(root,a2,base,previous,fasta,frozen,chrom):
    model,limit = validate(root)
    out = root/"chrom"/chrom
    if out.exists():
        raise FileExistsError(out)
    cache_folder = previous/"tiles"
    if CU.file_sha256(cache_folder/chrom/"manifest.json")!=LOGITS[chrom]:
        raise ValueError("Control tile manifest changed")
    manifest = cache.read_manifest(cache_folder,chrom)
    k5 = rank.load_ranker(frozen,e.det.CFG,manifest,e.det.FROZEN)
    ref = base/(chrom.lower()+"_oof_rc")/"ref.cds_only.gff3"
    if CU.file_sha256(ref)!=old.REF[chrom]:
        raise ValueError("Reference changed")
    archive = previous/"replay"/chrom/"tiles_dag_de_novo.jsonl"
    controls = [json.loads(s) for s in dev.verified(archive,TILES[chrom]).splitlines()]
    seq,tiles = cache.chromosome(fasta,chrom)
    if len(controls)!=len(tiles):
        raise ValueError("K5 tile count mismatch")
    grammar = CU.load_gsf_grammar(str(a2/"src_head"))
    compare = old.S4.find_gffcompare()
    if not compare:
        raise FileNotFoundError("gffcompare")
    out.mkdir(parents=True,exist_ok=False)

    def reconcile(records,target):
        summary,_ = oof.EC.filter_and_reconcile_arm(records,tiles,chrom,len(seq),"dag_de_novo",
            e.det.CFG.min_p_cds_same,1000,ref,None,compare,target,"transgenic_dag_de_novo")
        check_report(summary,len(tiles))
        return summary

    reconcile(controls,out/"k5")
    if CU.file_sha256(out/"k5/pred.cds_only.gff3")!=GFF[chrom]:
        raise ValueError("Frozen K5 reconciliation differs")
    import torch
    torch.set_float32_matmul_precision("highest")
    heads = e.load_heads(a2/"ep4_boundary_20261215/trained",f.TRAINED,[HEAD])
    encoder,ctx = cache.load_ep4(a2)
    rows,files,waiting = [],{},deque()

    def collect():
        i,t,job = waiting.popleft()
        gsf,feats,removed = job.result()
        a,b = t["start0"],t["end0"]
        status = oof.classify_dag_gsf_status(gsf,b-a,grammar)
        if status=="invalid":
            raise ValueError(f"Invalid structure in {chrom} tile {i}")
        rows.append(dict(tile_idx=i,ws=a,we=b,removed=removed,
                         dag_de_novo=dict(status=status,gsf_v2s=gsf,gene_feats=feats)))
        if len(rows)%100==0 or len(rows)==len(tiles):
            print("TILE_VERIFIED",chrom,len(rows),len(tiles),flush=True)

    # Keep only a few windows in flight while the CPU decodes and the GPU predicts.
    with ProcessPoolExecutor(3,mp_context=multiprocessing.get_context("spawn")) as pool:
        for i,t in enumerate(tiles):
            dna = seq[t["start0"]:t["end0"]]
            pred = e.predict(encoder,ctx,heads,[HEAD],dna,-(i+1),t["model_len"])
            name = f"{i:04d}.npz"
            same(cache.read_tile(cache_folder/chrom/name,t,manifest["files"][i]),pred["k5"])
            path = out/"logits"/name
            CU.savez_atomic(path,start=t["start0"],end=t["end0"],seg=pred[HEAD][0],bnd=pred[HEAD][1])
            files[name] = CU.file_sha256(path)
            job = pool.submit(process,i,t,controls[i],dna,pred["k5"],pred[HEAD],k5,model,limit)
            waiting.append((i,t,job))
            if len(waiting)>=6:
                collect()
        while waiting:
            collect()
    if len(rows)!=len(tiles) or len(files)!=len(tiles):
        raise ValueError("Incomplete chromosome")
    CU.write_json_atomic(out/"corrected_sha256.json",files)
    CU.write_text_atomic(out/"filtered.jsonl","".join(json.dumps(r)+"\n" for r in rows))
    summary = reconcile(rows,out/"filtered")
    pred = out/"filtered/pred.cds_only.gff3"
    audit = oof.audit_gff_orf_fusions_and_exact(seq,ref,pred,chrom)
    result = dict(chrom=chrom,checked=len(rows),removed_before_merge=sum(r["removed"] for r in rows),
                  holdout_sha256=HOLDOUT,policy_sha256=h.POLICY,code=CU.file_sha256(Path(__file__)),
                  k5_tiles_sha256=TILES[chrom],k5_gff_sha256=GFF[chrom],control_cache_sha256=LOGITS[chrom],
                  filtered_tiles_sha256=CU.file_sha256(out/"filtered.jsonl"),
                  filtered_gff_sha256=CU.file_sha256(pred),scores=summary,orf=audit)
    CU.write_json_atomic(out/"report.json",result)
    print("CHROMOSOME_DONE",chrom,len(rows),summary["scores"],audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root","a2","base","previous","fasta","frozen"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--chrom",choices=sorted(TILES),required=True)
    run(**vars(p.parse_args()))
