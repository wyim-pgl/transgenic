"""Select a residual scale on dev and evaluate only its frozen winner on holdout."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import multiprocessing
from pathlib import Path

import numpy as np

import boundary_inputs as bi
import cache_ep4_chrom as enc
import dag_rank as rank
import run_ep4_detection as det
import run_ep4_ranking as pilot
import train_boundary_heads as fit
from boundary_features import CU

TRIALS = {f"e{epoch}_{tag}": (epoch, scale) for epoch in (1,2) for tag,scale in (("half",.5),("full",1.))}
LONG = "tier_129024"


def reject(report, base):
    sc, ref = report["all"], base["all"]
    guards = {
        "transcript F1": sc["tx_f1"] > ref["tx_f1"],
        "long-window transcript F1": report[LONG]["tx_f1"] > base[LONG]["tx_f1"],
        "reference hits": sc["ref_hits"] >= 113,
        "single-exon matches": report["ex1_exact"] >= 13,
        "short matches": report["short_exact"] >= 1,
        "empty windows": sc["emp_fp"] <= 2,
        "base precision": sc["bp_p"] >= .828,
        "base F1": sc["bp_f1"] >= ref["bp_f1"] - .005,
        "intron-chain F1": sc["ic_f1"] >= ref["ic_f1"] - .005,
    }
    return [k for k,v in guards.items() if not v]


def choose(base, trials):
    def key(name):
        sc = trials[name]["all"]
        return sc["tx_f1"], sc["bp_p"], sc["ref_hits"]
    return max((k for k,v in sorted(trials.items()) if not reject(v,base)), key=key, default=None)


def require_winner(record, digest):
    name = record["chosen"]
    if (record["panel"] != "dev" or record["training_sha256"] != digest or name not in TRIALS
            or record["data_sha256"] != rank.DEV_SHA or record["k5_sha256"] != det.FROZEN
            or set(record["trials"]) != set(TRIALS) or name != choose(record["k5"],record["trials"])):
        raise ValueError("A passing frozen dev decision for this training run is required")
    return name


def holdout_ok(base, candidate):
    sc, ref = candidate["all"], base["all"]
    return (sc["tx_f1"] >= ref["tx_f1"] and sc["ref_hits"] >= ref["ref_hits"]
            and sc["emp_fp"] <= ref["emp_fp"] and sc["bp_f1"] >= ref["bp_f1"] - .005)


def score(rows, base, current):
    return pilot.score_predictions(rows, (
        (pilot.S4.gsf_cds_structures(row["gff"],pilot.rb)[1], original, gsf)
        for row, original, gsf in zip(rows,base,current,strict=True)))


def blend(fwd, rc, length, panel=False):
    # Existing window caches store both directions in FP16 before blending.
    if panel:
        fwd = tuple(x.astype(np.float16) for x in fwd)
        rc = tuple(x.astype(np.float16) for x in rc)
    # Reverse the padded coordinates before cropping the final partial tile.
    seg, bnd = enc.oof.RE.ensemble_fwd_rc_logits(*fwd, *rc, w_rc=.25, max_bnd_boost=.15)
    result = seg[:length].astype(np.float16), bnd[:length+1].astype(np.float16)
    rank.validate_logits(length,*result)
    return result


def load_heads(folder, digest, names):
    import torch
    path = folder/"training.json"
    if CU.file_sha256(path) != digest:
        raise ValueError("Training record digest mismatch")
    report = json.loads(path.read_text())
    meta = report["provenance"]
    if (meta["train"] != fit.INPUT_SHA or meta["encoder"] != rank.FROZEN_ENCODERS
            or meta["code"] != CU.file_sha256(Path(fit.__file__)) or meta["indices"] != bi.rank_panel.INDEX_SHA
            or len(report["history"]) != 2 or len(report["checkpoints"]) != 2):
        raise ValueError("Unexpected training settings")
    heads = {}
    for epoch in sorted({TRIALS[name][0] for name in names}):
        ckpt = folder / f"epoch_{epoch}.pt"
        if CU.file_sha256(ckpt) != report["checkpoints"][epoch-1]:
            raise ValueError("Head checkpoint digest mismatch")
        data = torch.load(ckpt, map_location="cpu", weights_only=True)
        if data["provenance"] != meta or data["history"] != report["history"][:epoch]:
            raise ValueError("Head does not belong to the registered training run")
        h = data["history"][-1]
        if h["epoch"] != epoch or h["rows"] != sum(bi.SIZES.values()) or h["updates"] != 1988:
            raise ValueError("Incomplete training pass")
        model = fit.make_head()
        model.load_state_dict(data["head"],strict=True)
        heads[epoch] = model.eval().requires_grad_(False).cuda()
    return heads


def predict(model, ctx, heads, names, seq, rn, model_len=None):
    import torch
    import step4_pipeline as p4
    views = []
    for reverse in (False,True):
        make = enc.oof.RE.build_rc_window_batch if reverse else p4.build_window_batch
        kwargs = dict(ts_mod=None) if reverse else {}
        batch, _ = make(seq, rn, None, ctx["b6_dataset"], ctx["rt"], ctx["enc_tok"],
                        is_denovo=True, model_len=model_len, **kwargs)
        f = p4.encode_window_features(model,batch,True,ctx["device"])
        sl, bl = f["seg_logits"][0].float(), f["bnd_logits"][0].float()
        hidden = f["f_1bp"][0].to(torch.bfloat16)
        del f
        result = {"k5": (sl.cpu().numpy(),bl.cpu().numpy())}
        with torch.no_grad():
            for epoch, model_head in heads.items():
                delta = fit.correction(model_head, hidden)
                for name in names:
                    idx, scale = TRIALS[name]
                    if idx == epoch:
                        s = sl + scale*delta[:-1,11:]
                        b = bl + scale*delta[:,:11]
                        result[name] = s.cpu().numpy(), b.cpu().numpy()
        views.append(result)
    fwd, rc = views
    return {k:blend(v,rc[k],len(seq),panel=model_len is None) for k,v in fwd.items()}


def decode(row, folder, k5):
    with np.load(folder/f"rn_{row['rn']}.npz", allow_pickle=False) as z:
        return k5.decode(row["sequence"], z["seg_logits"], z["bnd_logits"], det.CFG)[0]


def evaluate(args):
    import torch
    torch.set_float32_matmul_precision("highest")
    names = list(TRIALS)
    if args.panel == "holdout":
        path = args.out / "dev/report.json"
        if not args.dev_sha256 or CU.file_sha256(path) != args.dev_sha256:
            raise ValueError("The dev result must be pinned before holdout")
        names = [require_winner(json.loads(path.read_text()),args.sha256)]
    heads = load_heads(args.trained,args.sha256,names)
    out = args.out / args.panel
    rows = bi.panel(args.a2,args.panel)
    cache = args.base / (args.panel+"_ens_cache")
    meta = json.loads((cache / "meta.json").read_text())
    if ((meta["bundle_jsonl_sha256"],meta["ev_npz_sha256"]) != rank.BENCHMARKS[args.panel]
            or meta["n_rows"] != 102 or len(rows) != 102 or len({r["rn"] for r in rows}) != 102):
        raise ValueError("Wrong benchmark or cache")
    k5 = rank.load_ranker(args.frozen, det.CFG, meta, det.FROZEN)
    model, ctx = enc.load_ep4(args.a2)
    out.mkdir(parents=True,exist_ok=False)
    for i,row in enumerate(rows,1):
        rn = row["rn"]
        arrays = predict(model,ctx,heads,names,row["sequence"],rn)
        with np.load(cache / "de_novo" / f"rn_{rn}.npz", allow_pickle=False) as prev:
            for key,arr in zip(("seg_logits","bnd_logits"),arrays["k5"],strict=True):
                if not np.array_equal(prev[key],arr):
                    raise ValueError(f"Ep4 replay mismatch at {rn} {key}")
        for name in names:
            s,b = arrays[name]
            CU.savez_atomic(out/name/f"rn_{rn}.npz", seg_logits=s, bnd_logits=b)
        if i%25 == 0 or i==len(rows):
            print("ENCODED",args.panel,i,flush=True)
    del model,ctx,heads
    torch.cuda.empty_cache()
    calls = {}
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as workers:
        for name in ["k5", *names]:
            source = cache/"de_novo" if name == "k5" else out/name
            calls[name] = list(workers.map(decode, rows, repeat(source), repeat(k5), chunksize=2))
            CU.write_json_atomic(out/(name+"_calls.json"),dict(zip((str(r["rn"]) for r in rows),calls[name],strict=True)))
            print("DECODED", args.panel, name, len(calls[name]), flush=True)
    base = score(rows,calls["k5"],calls["k5"])
    if (base["all"]["tx_f1"],base["all"]["ref_hits"]) != (
            (118/356,113) if args.panel == "dev" else (130/317,108)):
        raise ValueError("K=5 control no longer reproduces")
    trials = {k:score(rows,calls["k5"],calls[k]) for k in names}
    record = dict(panel=args.panel,training_sha256=args.sha256,k5_sha256=det.FROZEN,
                  data_sha256=meta["bundle_jsonl_sha256"],k5=base,trials=trials)
    if args.panel == "dev":
        record.update(chosen=choose(base,trials), rejected_by={k:reject(v,base) for k,v in trials.items()},
                      above_prior={k:v["all"]["tx_f1"]>136/372 for k,v in trials.items()})
    else:
        record.update(chosen=names[0], dev_sha256=args.dev_sha256, passed=holdout_ok(base,trials[names[0]]))
    CU.write_json_atomic(out/"report.json",record)
    print("BOUNDARY_EVAL_DONE",args.panel,record["chosen"],record.get("passed"),flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("a2","base","frozen","trained","out"):
        ap.add_argument("--"+arg,type=Path,required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--panel", choices=["dev","holdout"], required=True)
    ap.add_argument("--dev-sha256")
    evaluate(ap.parse_args())
