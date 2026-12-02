"""Prospective unseen evaluation of Step 2.5 checkpoint on STEP1_COHORT_180 (De Novo & Evidence-ON vs Helixer, B6 e22, Step 2)."""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/pgl/scratch1/wyim/wp5_decode/a2/run_e12_20261107/audit")
sys.path.insert(0, "/home/pgl/scratch1/wyim/wp5_decode/a2/step1_bench_20261201/scripts")
sys.path.insert(0, str(Path(__file__).parent))

import decision_audit_ckpt as A
import score_180 as SC1
import step25_biptr_model as M
import step25_v2_biptr_model as M2

STEP1_BASE = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/step1_bench_20261201")
STEP2_BASE = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/step2_gate_20261201")
STEP25_BASE = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/step25_gate_20261202")
FROZEN_V2 = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/boundary_refine_20261107/frozen_v2")


def stratum_of(row) -> str:
    if row["n_chains"] > 0:
        return "with_chains"
    if row["tracks_nonzero_bp"] > 0:
        return "tracks_only"
    return "no_evidence"


def build_180_sample_batch(row, ev_npz, D, env, b6_dataset, is_denovo: bool):
    rn = int(row["rn"])
    ids, _ = D.encode_window(row["sequence"], env.enc)
    lab = env.gff.encode(row["gff"])
    if len(lab) > 8192:
        lab = lab[:8191] + [env.E]
    sample = {
        "input_ids": np.asarray(ids, dtype=np.int64),
        "attention_mask": np.ones(len(row["sequence"]), dtype=bool),
        "evidence_tracks": ev_npz[f"{rn}_tracks"],
        "labels": np.asarray(lab, dtype=np.int64),
        "chain_pos": ev_npz[f"{rn}_chain_pos"],
        "chain_feat": ev_npz[f"{rn}_chain_feat"],
        "chain_mask": ev_npz[f"{rn}_chain_mask"],
        "meta": {"row": str(rn), "epoch": 0, "arm": "B6", "uniforms_sha256": "0" * 64, "resolved": {}, "context_kind": "corpus"},
    }
    collated = b6_dataset.b6_collate_fn_torch([sample])
    if is_denovo:
        collated = env.rt.de_novo_view(collated)
    dec_in = torch.tensor([[env.E] + lab[:-1]], dtype=torch.long)
    bnd_t = torch.from_numpy(M.extract_boundary_targets(row["gff"], max_pos=30720)).unsqueeze(0)
    seg_t = torch.from_numpy(M.extract_seg_targets(row["gff"], seq_len=30720)).unsqueeze(0)
    ct_t = torch.from_numpy(M.extract_coord_targets(dec_in[0].tolist(), lab, max_pos=30720)).unsqueeze(0)
    return collated, dec_in, bnd_t, seg_t, ct_t, lab


_W_BND_LOG_PRIOR = np.log(np.array([0.05, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0], dtype=np.float32))


@torch.no_grad()
def calibrate_bnd_prior_on_dev48(model: M.Step25BiPtrModel, D, env):
    """Select boundary log-prior debiasing scale strictly on independent dev_valid_48 (de_novo)."""
    dev_rows = [json.loads(l) for l in open(STEP25_BASE / "data" / "dev_valid_48.jsonl") if l.strip()]
    model.eval()
    dev = env.dev
    ev0 = torch.zeros((1, 30720, 31), dtype=torch.float16, device=dev)
    bl_list, bt_list = [], []
    for row in dev_rows:
        if row["gff"] == "<empty>":
            continue
        ids, _ = D.encode_window(row["sequence"], env.enc)
        ii = torch.from_numpy(np.asarray([ids], dtype=np.int64)).to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            feats = model.encode_features(ii, ev0)
        bl_list.append(feats["bnd_logits"][0].float().cpu().numpy())
        bt_list.append(M.extract_boundary_targets(row["gff"], max_pos=30720))
    bl_all = np.concatenate(bl_list, axis=0)
    bt_all = np.concatenate(bt_list, axis=0)

    best_scale, best_f1 = 0.0, -1.0
    table = {}
    for s in (0.0, 0.25, 0.40, 0.50, 0.60, 0.75, 1.0):
        bp = (bl_all - s * _W_BND_LOG_PRIOR[None, :]).argmax(-1)
        tp = int(((bp == bt_all) & (bt_all > 0)).sum())
        pr = int((bp > 0).sum())
        rf = int((bt_all > 0).sum())
        f1 = (2 * tp / (pr + rf)) if (pr + rf) > 0 else 0.0
        table[str(s)] = f1
        if f1 > best_f1:
            best_f1 = f1
            best_scale = s
    print(f"[DEV48 BND CALIBRATION] scale={best_scale} f1={best_f1:.4f} grid={table}", flush=True)
    return best_scale, best_f1, table


@torch.no_grad()
def run_tf_digits_180_dual(model: M.Step25BiPtrModel, cohort, ev_npz, D, env, b6_dataset, mode: str, bnd_prior_scale: float = 0.0):
    model.eval()
    dev = env.dev
    is_dn = (mode == "de_novo")
    per_row = []

    for row in cohort:
        collated, dec_in, bnd_t, seg_t, ct_t, raw_lab = build_180_sample_batch(
            row, ev_npz, D, env, b6_dataset, is_denovo=is_dn
        )
        ii = collated["input_ids"].to(dev)
        ev = collated["evidence_tracks"].to(dev)
        cidx = None if is_dn else collated["chain_idx"].to(dev)
        cft = None if is_dn else collated["chain_feat"].to(dev)
        cmsk = None if is_dn else collated["chain_mask"].to(dev)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            res = model.forward_train(
                ii, ev, dec_in.to(dev), collated["labels"].to(dev),
                bnd_targets=bnd_t.to(dev), seg_targets=seg_t.to(dev), coord_targets=ct_t.to(dev),
                chain_idx=cidx, chain_feat=cft, chain_mask=cmsk,
            )

        bl_np = res["feats"]["bnd_logits"][0].float().cpu().numpy()
        bt = bnd_t[0].numpy()
        bp = bl_np.argmax(-1)
        bp_cal = (bl_np - bnd_prior_scale * _W_BND_LOG_PRIOR[None, :]).argmax(-1)
        role_tp = int(((bp == bt) & (bt > 0)).sum())
        role_pred = int((bp > 0).sum())
        role_ref = int((bt > 0).sum())
        role_cal_tp = int(((bp_cal == bt) & (bt > 0)).sum())
        role_cal_pred = int((bp_cal > 0).sum())

        spred = res["feats"]["seg_logits"][0].float().argmax(-1).cpu().numpy()
        sref = seg_t[0].numpy()
        seg_tp = [int(((spred == c) & (sref == c)).sum()) for c in range(M.N_SEG)]
        seg_fp = [int(((spred == c) & (sref != c)).sum()) for c in range(M.N_SEG)]
        seg_fn = [int(((spred != c) & (sref == c)).sum()) for c in range(M.N_SEG)]

        ptr_hits = {t: 0 for t in (0, 1, 3, 10, 50)}
        ptr_tot = 0
        act, plen, _ = M.parse_coord_prefixes_batch(dec_in.to(dev), max_digits=M.MAX_DIGITS)
        ct_dev = ct_t.to(dev)
        idx_p0 = torch.nonzero((act[0]) & (plen[0] == 0) & (ct_dev[0] >= 0), as_tuple=False).squeeze(-1)
        if len(idx_p0) > 0:
            third_arg = res["feats"]["struct_feats"][0] if "struct_feats" in res["feats"] else res["feats"]["bnd_logits"][0]
            sc = model.ptr_head.score_batch_item(
                res["dec_h"][0, idx_p0], res["feats"]["k_bin"][0], res["feats"]["k_fine"][0], third_arg
            )
            pred_p = sc.argmax(dim=-1).cpu().numpy()
            true_p = ct_t[0].numpy()[idx_p0.cpu().numpy()]
            d_err = np.abs(pred_p - true_p)
            ptr_tot = len(d_err)
            for t in ptr_hits:
                ptr_hits[t] = int((d_err <= t).sum())

        lg = res["logits"][0].float().cpu().numpy()
        am = lg.argmax(-1)
        nd_hit = nd_tot = 0
        hits = collections.defaultdict(lambda: [0, 0])
        frac09 = [0, 0]
        seen = set()
        i, n = 0, len(raw_lab)
        while i < n:
            tok = raw_lab[i]
            if tok not in M.DIG_SET:
                nd_hit += int(am[i] == tok)
                nd_tot += 1
                i += 1
            else:
                j = i
                while j < n and raw_lab[j] in M.DIG_SET:
                    j += 1
                num_s = "".join(str(raw_lab[k] - M.DIG_START) for k in range(i, j))
                kind = "copy" if num_s in seen else "novel"
                seen.add(num_s)
                for k in range(i, j):
                    fe = j - k
                    if fe <= 3:
                        true_d = raw_lab[k] - M.DIG_START
                        pred_d = int(lg[k, M.DIG_START:M.DIG_END + 1].argmax())
                        hits[(kind, fe)][0] += int(pred_d == true_d)
                        hits[(kind, fe)][1] += 1
                        if kind == "novel" and fe == 1:
                            frac09[0] += int(pred_d in (0, 9))
                            frac09[1] += 1
                i = j

        per_row.append({
            "gsf_loss": float(res["loss_gsf"].item()),
            "seg_loss": float(res["loss_seg"].item()),
            "nd_hit": nd_hit,
            "nd_tot": nd_tot,
            "hits": hits,
            "frac09": frac09,
            "ptr_hits": ptr_hits,
            "ptr_tot": ptr_tot,
            "role_tp": role_tp,
            "role_pred": role_pred,
            "role_ref": role_ref,
            "role_cal_tp": role_cal_tp,
            "role_cal_pred": role_cal_pred,
            "seg_tp": seg_tp,
            "seg_fp": seg_fp,
            "seg_fn": seg_fn,
        })

    subsets = {
        "all_180": list(range(len(cohort))),
        "exact_fasta_92": [i for i, r in enumerate(cohort) if r["exact_fasta"]],
        "tier2_masked_88": [i for i, r in enumerate(cohort) if not r["exact_fasta"]],
        "with_chains": [i for i, r in enumerate(cohort) if stratum_of(r) == "with_chains"],
        "tracks_only": [i for i, r in enumerate(cohort) if stratum_of(r) == "tracks_only"],
        "no_evidence": [i for i, r in enumerate(cohort) if stratum_of(r) == "no_evidence"],
    }
    for sp_name in sorted({r["species"] for r in cohort}):
        subsets[f"sp_{sp_name}"] = [i for i, r in enumerate(cohort) if r["species"] == sp_name]

    out = {}
    for sname, idxs in subsets.items():
        if not idxs:
            continue
        gsf_l = float(np.mean([per_row[i]["gsf_loss"] for i in idxs]))
        seg_l = float(np.mean([per_row[i]["seg_loss"] for i in idxs]))
        nd_h = sum(per_row[i]["nd_hit"] for i in idxs)
        nd_t = sum(per_row[i]["nd_tot"] for i in idxs)
        f09_h = sum(per_row[i]["frac09"][0] for i in idxs)
        f09_t = sum(per_row[i]["frac09"][1] for i in idxs)
        pt_t = sum(per_row[i]["ptr_tot"] for i in idxs)
        rt_tp = sum(per_row[i]["role_tp"] for i in idxs)
        rt_pr = sum(per_row[i]["role_pred"] for i in idxs)
        rt_rf = sum(per_row[i]["role_ref"] for i in idxs)
        rc_tp = sum(per_row[i]["role_cal_tp"] for i in idxs)
        rc_pr = sum(per_row[i]["role_cal_pred"] for i in idxs)
        agg_h = collections.defaultdict(lambda: [0, 0])
        for i in idxs:
            for k, v in per_row[i]["hits"].items():
                agg_h[k][0] += v[0]
                agg_h[k][1] += v[1]
        seg_f1s = []
        for c in range(M.N_SEG):
            tp_c = sum(per_row[i]["seg_tp"][c] for i in idxs)
            fp_c = sum(per_row[i]["seg_fp"][c] for i in idxs)
            fn_c = sum(per_row[i]["seg_fn"][c] for i in idxs)
            den = 2 * tp_c + fp_c + fn_c
            if den > 0:
                seg_f1s.append(2 * tp_c / den)
        acc = lambda k, fe: (agg_h[(k, fe)][0] / agg_h[(k, fe)][1]) if agg_h[(k, fe)][1] else 0.0
        out[sname] = {
            "n_windows": len(idxs),
            "gsf_loss": gsf_l,
            "seg_loss": seg_l,
            "seg_macro_f1": float(np.mean(seg_f1s)) if seg_f1s else 0.0,
            "nondigit_acc": nd_h / max(1, nd_t),
            "novel_fe1": acc("novel", 1),
            "novel_fe1_n": agg_h[("novel", 1)][1],
            "novel_fe2": acc("novel", 2),
            "novel_fe3": acc("novel", 3),
            "copy_fe1": acc("copy", 1),
            "novel_fe1_frac09": f09_h / max(1, f09_t),
            "bnd_role_f1": (2 * rt_tp / (rt_pr + rt_rf)) if (rt_pr + rt_rf) > 0 else 0.0,
            "bnd_role_f1_cal": (2 * rc_tp / (rc_pr + rt_rf)) if (rc_pr + rt_rf) > 0 else 0.0,
            "bnd_prior_scale": bnd_prior_scale,
            "ptr_p0_acc": {str(t): sum(per_row[i]["ptr_hits"][t] for i in idxs) / max(1, pt_t) for t in (0, 1, 3, 10, 50)},
        }
    return out


def decode_one_window(model: M.Step25BiPtrModel, row, ev_npz, D, env, b6_dataset, norm_mod, rb, mode: str, empty_prob_threshold=None):
    from transformers import LogitsProcessorList

    is_dn = (mode == "de_novo")
    collated, _, _, _, _, _ = build_180_sample_batch(row, ev_npz, D, env, b6_dataset, is_denovo=is_dn)
    ii = collated["input_ids"].to(env.dev)
    ev = collated["evidence_tracks"].to(env.dev)
    cidx = None if is_dn else collated["chain_idx"].to(env.dev)
    cft = None if is_dn else collated["chain_feat"].to(env.dev)
    cmsk = None if is_dn else collated["chain_mask"].to(env.dev)

    proc = D.start_aware_processor_cls(env.proc_base)(env.gff, [D.WINDOW_LENGTH], num_beams=2, v2=True, v3=True)
    t0 = time.time()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        seq_ids = model.generate_beam2(
            ii, ev, LogitsProcessorList([proc]),
            chain_idx=cidx, chain_feat=cft, chain_mask=cmsk,
            eos_token_id=env.E, pad_token_id=env.vocab["<pad>"],
            num_beams=2, max_length=D.GENERATION["max_length"], use_cache=True,
            empty_prob_threshold=empty_prob_threshold,
        )
    secs = round(time.time() - t0, 2)
    while len(seq_ids) > 1 and seq_ids[-1] == env.vocab["<pad>"]:
        seq_ids = seq_ids[:-1]

    w_local = D.Window(row["locus_id"], row["locus_id"], "+", 0, 30720, 0, 30720, D.sha256_bytes(row["sequence"].encode()))
    out_raw, _, wp5_st, reason = D.window_outputs(seq_ids, env.gff, w_local, f"step25_{mode}", 30720, grammar="txnum-v1")
    raw_status = ("empty" if out_raw["gsf"] == "<empty>" else "non-empty-valid") if wp5_st == "ok" else "invalid"

    gsf_norm = out_raw["gsf"]
    final_status = raw_status
    rescued = False
    canon_err = None
    if raw_status == "invalid" and out_raw.get("gsf_decoded") and out_raw["gsf_decoded"] != "<empty>":
        try:
            cgsf = M.canonicalize_gsf_v1(out_raw["gsf_decoded"])
            if cgsf == "<empty>":
                gsf_norm = "<empty>"
                final_status = "empty"
                rescued = True
            else:
                normed = norm_mod.normalize_v3(cgsf)
                if not rb.in_window(normed, 30720):
                    raise ValueError("out-of-window coordinate after canonicalize")
                D.gsf_gff(normed, w_local.chrom, 0, f"step25_{mode}.{w_local.locus_id}", f"arm=step25_{mode}", 30720)
                gsf_norm = normed
                final_status = "non-empty-valid"
                rescued = True
        except Exception as exc:
            canon_err = f"{type(exc).__name__}: {exc}"

    return {
        "n_tokens": len(seq_ids),
        "secs": secs,
        "raw_status": raw_status,
        "status": final_status,
        "canon_rescued": rescued,
        "canon_err": canon_err,
        "reason": reason,
        "gsf_normalized": gsf_norm,
        "gsf_decoded": out_raw.get("gsf_decoded"),
    }


def boundary_error_anatomy(per_locus_arm, idxs):
    dists = []
    tot_pred = 0
    for i in idxs:
        d = per_locus_arm[i]
        pb = {("a", a, s) for a, b, s in d["cds_pred"]} | {("b", b, s) for a, b, s in d["cds_pred"]}
        rbd = {("a", a, s) for a, b, s in d["cds_ref"]} | {("b", b, s) for a, b, s in d["cds_ref"]}
        tot_pred += len(pb)
        for kind, pos, st in pb:
            cands = [abs(pos - rpos) for rkind, rpos, rst in rbd if rkind == kind and rst == st]
            if cands:
                dists.append(min(cands))
    n = len(dists)
    if n == 0:
        return {"n_pred_boundaries": tot_pred, "n_matched_strand_side": 0}
    arr = np.asarray(dists, dtype=np.int64)
    return {
        "n_pred_boundaries": tot_pred,
        "n_matched_strand_side": n,
        "frac_exact_0bp": float((arr == 0).mean()),
        "frac_le_6bp": float((arr <= 6).mean()),
        "frac_le_20bp": float((arr <= 20).mean()),
        "frac_le_50bp": float((arr <= 50).mean()),
        "frac_gt_50bp": float((arr > 50).mean()),
        "median_dist_bp": float(np.median(arr)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(STEP25_BASE / "runs" / "step25_best_dev.pt"))
    ap.add_argument("--out-subdir", "--eval-subdir", dest="out_subdir", default="eval_180")
    ap.add_argument("--model-version", choices=["v1", "v2"], default="v1")
    ap.add_argument("--empty-prob-threshold", type=float, default=None)
    args = ap.parse_args()

    eval_dir = STEP25_BASE / args.out_subdir
    eval_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.ckpt)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    print(f"Evaluating Step 2.5 ({args.model_version}) ckpt={ckpt_path} (update={ckpt.get('update')}, score={ckpt.get('score')}, tau_empty={args.empty_prob_threshold})", flush=True)

    SC1.verify_frozen_v2(FROZEN_V2)
    rb = SC1.load_module("refine_boundaries", FROZEN_V2 / "refine_boundaries.py")
    er = SC1.load_module("eval_refine", FROZEN_V2 / "eval_refine.py")
    v2 = SC1.load_module("refine_v2", FROZEN_V2 / "refine_v2.py")
    sp = SC1.load_module("splice_pwm", FROZEN_V2 / "splice_pwm.py")
    hooks = sp.load_hooks(FROZEN_V2 / "v2s_rule.json")

    P = A.import_src()
    D = P.D
    b6_dataset = D._mod("transgenic.datasets.b6_dataset")
    norm_mod = D._mod("transgenic.utils.gsf_txnum_normalize")
    ckdir = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/ckpt_e22/B6")
    H = {l.split("\t")[1]: l.split("\t")[0] for l in open(ckdir / "HASHES.tsv") if l.strip()}
    env = A.Env(P, {"dir": ckdir / "epoch_22", "meta": H["epoch_22/meta.json"],
                    "model": H["epoch_22/model.safetensors"], "comp": H["step_45094/meta.json"]}, "cuda:0")
    env.load_model()
    model_cls = M2.Step25BiPtrModelV2 if args.model_version == "v2" else M.Step25BiPtrModel
    model = model_cls(env.model, max_L=129024, zero_init_poe=False).to(env.dev)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    cohort = [json.loads(l) for l in open(STEP1_BASE / "cohort180.jsonl") if l.strip()]
    assert len(cohort) == 180
    ev_npz = np.load(STEP1_BASE / "evidence180.npz")

    # 0) Calibrate boundary log-prior scale strictly on dev_valid_48 (de_novo)
    dev_bnd_scale, dev_bnd_f1, dev_bnd_grid = calibrate_bnd_prior_on_dev48(model, D, env)

    # 1) Teacher-forced digits & pointer accuracy in BOTH modes (reuse if matching ckpt_update + bnd_prior_scale already saved)
    tf_path = eval_dir / "step25_tf_digits_180_summary.json"
    if tf_path.is_file():
        tf_cached = json.loads(tf_path.read_text())
        if (
            tf_cached.get("ckpt_update") == ckpt.get("update")
            and tf_cached.get("dev_bnd_prior_scale") == dev_bnd_scale
            and "de_novo" in tf_cached
            and "evidence_on" in tf_cached
        ):
            tf_dn = tf_cached["de_novo"]
            tf_ev = tf_cached["evidence_on"]
            print(f"[TF-180 cached] DN fe1={tf_dn['all_180']['novel_fe1']:.4f} EV fe1={tf_ev['all_180']['novel_fe1']:.4f}", flush=True)
        else:
            tf_dn = run_tf_digits_180_dual(model, cohort, ev_npz, D, env, b6_dataset, "de_novo", bnd_prior_scale=dev_bnd_scale)
            tf_ev = run_tf_digits_180_dual(model, cohort, ev_npz, D, env, b6_dataset, "evidence_on", bnd_prior_scale=dev_bnd_scale)
            tf_sum = {
                "schema": "step25_tf_digits_180_v1",
                "ckpt_update": ckpt.get("update"),
                "dev_bnd_prior_scale": dev_bnd_scale,
                "dev_bnd_role_f1": dev_bnd_f1,
                "dev_bnd_grid": dev_bnd_grid,
                "de_novo": tf_dn,
                "evidence_on": tf_ev,
            }
            tf_path.write_text(json.dumps(tf_sum, indent=1) + "\n")
    else:
        tf_dn = run_tf_digits_180_dual(model, cohort, ev_npz, D, env, b6_dataset, "de_novo", bnd_prior_scale=dev_bnd_scale)
        tf_ev = run_tf_digits_180_dual(model, cohort, ev_npz, D, env, b6_dataset, "evidence_on", bnd_prior_scale=dev_bnd_scale)
        tf_sum = {
            "schema": "step25_tf_digits_180_v1",
            "ckpt_update": ckpt.get("update"),
            "dev_bnd_prior_scale": dev_bnd_scale,
            "dev_bnd_role_f1": dev_bnd_f1,
            "dev_bnd_grid": dev_bnd_grid,
            "de_novo": tf_dn,
            "evidence_on": tf_ev,
        }
        tf_path.write_text(json.dumps(tf_sum, indent=1) + "\n")
    print(
        f"[TF-180] DN(fe1={tf_dn['all_180']['novel_fe1']:.4f} ptr0={tf_dn['all_180']['ptr_p0_acc']['0']:.4f} bnd_raw={tf_dn['all_180']['bnd_role_f1']:.4f} bnd_cal={tf_dn['all_180']['bnd_role_f1_cal']:.4f} seg={tf_dn['all_180']['seg_macro_f1']:.4f}) | "
        f"EV(fe1={tf_ev['all_180']['novel_fe1']:.4f} ptr0={tf_ev['all_180']['ptr_p0_acc']['0']:.4f} bnd_raw={tf_ev['all_180']['bnd_role_f1']:.4f} bnd_cal={tf_ev['all_180']['bnd_role_f1_cal']:.4f} seg={tf_ev['all_180']['seg_macro_f1']:.4f})",
        flush=True,
    )

    # 2) COHORT_E12 12 empty controls (de_novo)
    e12 = A.load_cohort(
        "/home/pgl/scratch1/wyim/wp5_decode/a2/run_e12_20261107/audit/COHORT_E12.json",
        "bd2a64d6b9ab8d4e1137d31068834f42dd78d95e309f56ce053985a700773d98",
    )
    e12_wins, e12_dna, _, _ = A.setup(P, e12)
    empty_ctrl = [{"locus_id": w.locus_id, "sequence": e12_dna[w.locus_id]} for w in e12_wins if w.locus_id.startswith("empty")]
    from transformers import LogitsProcessorList
    empty_fp = 0
    ev0 = torch.zeros((1, 30720, 31), dtype=torch.float16, device=env.dev)
    for ec in empty_ctrl:
        ids, _ = D.encode_window(ec["sequence"], env.enc)
        ii = torch.from_numpy(np.asarray([ids], dtype=np.int64)).to(env.dev)
        proc = D.start_aware_processor_cls(env.proc_base)(env.gff, [D.WINDOW_LENGTH], num_beams=2, v2=True, v3=True)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            seq_ids = model.generate_beam2(
                ii, ev0, LogitsProcessorList([proc]),
                eos_token_id=env.E, pad_token_id=env.vocab["<pad>"],
                num_beams=2, max_length=D.GENERATION["max_length"], use_cache=True,
                empty_prob_threshold=args.empty_prob_threshold,
            )
        w_local = D.Window(ec["locus_id"], ec["locus_id"], "+", 0, 30720, 0, 30720, D.sha256_bytes(ec["sequence"].encode()))
        out_raw, _, wp5_st, _ = D.window_outputs(seq_ids, env.gff, w_local, "step25_empty", 30720, grammar="txnum-v1")
        if wp5_st != "ok" or out_raw["gsf"] != "<empty>":
            empty_fp += 1
    print(f"[EMPTY CTRL] {empty_fp}/{len(empty_ctrl)} false positives", flush=True)

    # 3) Resumable dual-mode beam-2 decode over STEP1_COHORT_180
    rec_path = eval_dir / "step25_decode_180.records.jsonl"
    done_rns = set()
    if rec_path.is_file():
        for line in open(rec_path):
            if line.strip():
                done_rns.add(json.loads(line)["rn"])
    print(f"Resuming step25_decode_180: {len(done_rns)}/180 done", flush=True)

    t0 = time.time()
    with open(rec_path, "a") as fh:
        for idx_w, row in enumerate(cohort):
            if row["rn"] in done_rns:
                continue
            r_dn = decode_one_window(model, row, ev_npz, D, env, b6_dataset, norm_mod, rb, "de_novo", empty_prob_threshold=args.empty_prob_threshold)
            r_ev = decode_one_window(model, row, ev_npz, D, env, b6_dataset, norm_mod, rb, "evidence_on", empty_prob_threshold=args.empty_prob_threshold)
            rec = {
                "rn": row["rn"],
                "locus_id": row["locus_id"],
                "species": row["species"],
                "step25_denovo": r_dn,
                "step25_evidence": r_ev,
            }
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if (idx_w + 1) % 20 == 0 or idx_w == 179:
                print(
                    f"  [decode {idx_w+1}/180 t={time.time()-t0:.0f}s] "
                    f"DN={r_dn['status']}({r_dn['secs']}s) EV={r_ev['status']}({r_ev['secs']}s)",
                    flush=True,
                )

    ev_npz.close()
    del model, env
    torch.cuda.empty_cache()

    # 4) Score Step 2.5 arms alongside Step 1 & Step 2 baselines + Helixer
    step1_recs = {r["rn"]: r for r in (json.loads(l) for l in open(STEP1_BASE / "decode_180.records.jsonl") if l.strip())}
    step2_recs = {r["rn"]: r for r in (json.loads(l) for l in open(STEP2_BASE / "step2_decode_180.records.jsonl") if l.strip())}
    step25_recs = {r["rn"]: r for r in (json.loads(l) for l in open(rec_path) if l.strip())}
    helixer_raw_lines, helixer_cds_lines, helixer_structs = SC1.parse_helixer_gff3(STEP1_BASE / "helixer_180.gff3")

    EVAL_ARMS = (
        "step25_denovo",
        "step25_denovo_v2s",
        "step25_evidence",
        "step25_evidence_v2s",
        "step2_denovo_v2s",
        "b6_denovo",
        "b6_denovo_v2s",
        "b6_evidence",
        "b6_evidence_v2s",
        "helixer",
    )
    arm_gsfs = {a: {} for a in EVAL_ARMS if a != "helixer"}
    status_counts = {"de_novo_raw": collections.Counter(), "de_novo_final": collections.Counter(),
                     "evidence_on_raw": collections.Counter(), "evidence_on_final": collections.Counter()}
    canon_rescued = {"de_novo": 0, "evidence_on": 0}
    phase_checks = {
        "step25_denovo_v2s": {"before_mismatch_genes": 0, "after_mismatch_genes": 0},
        "step25_evidence_v2s": {"before_mismatch_genes": 0, "after_mismatch_genes": 0},
    }
    per_locus_metrics = {a: [] for a in EVAL_ARMS}

    for row in cohort:
        rn = row["rn"]
        lid = row["locus_id"]
        seq = row["sequence"]
        ref_cds, ref_tx, ref_intron, ref_mono = SC1.gsf_cds_structures(row["gff"], rb)

        for mode_k, arm_raw, arm_v2s in (
            ("de_novo", "step25_denovo", "step25_denovo_v2s"),
            ("evidence_on", "step25_evidence", "step25_evidence_v2s"),
        ):
            rec_m = step25_recs[rn][arm_raw]
            status_counts[f"{mode_k}_raw"][rec_m["raw_status"]] += 1
            status_counts[f"{mode_k}_final"][rec_m["status"]] += 1
            if rec_m.get("canon_rescued"):
                canon_rescued[mode_k] += 1
            g_raw = rec_m["gsf_normalized"] if rec_m["status"] == "non-empty-valid" else ""
            arm_gsfs[arm_raw][rn] = g_raw
            if g_raw:
                ri = v2.refine_info_v2(g_raw, seq, 50, **hooks)
                gsf_ph, bmm, amm = SC1.recompute_cds_phases(ri["gsf"], rb, v2)
                phase_checks[arm_v2s]["before_mismatch_genes"] += bmm
                phase_checks[arm_v2s]["after_mismatch_genes"] += amm
                assert amm == 0, f"phase mismatch at {arm_v2s} {lid}"
                arm_gsfs[arm_v2s][rn] = gsf_ph
            else:
                arm_gsfs[arm_v2s][rn] = ""

        # Step 2 baseline (with its best dedup_tx v2s if available, raw step2_denovo v2s matching report)
        s2r = step2_recs[rn]["step2_denovo"]
        s2_raw = s2r["gsf_normalized"] if s2r["status"] == "non-empty-valid" else ""
        arm_gsfs["step2_denovo_v2s"][rn] = (
            SC1.recompute_cds_phases(v2.refine_info_v2(s2_raw, seq, 50, **hooks)["gsf"], rb, v2)[0] if s2_raw else ""
        )

        # Step 1 baselines
        for b_arm, b_v2s in (("b6_denovo", "b6_denovo_v2s"), ("b6_evidence", "b6_evidence_v2s")):
            br = step1_recs[rn][b_arm]
            b_raw = br["gsf_normalized"] if br["status"] == "non-empty-valid" else ""
            arm_gsfs[b_arm][rn] = b_raw
            arm_gsfs[b_v2s][rn] = (
                SC1.recompute_cds_phases(v2.refine_info_v2(b_raw, seq, 50, **hooks)["gsf"], rb, v2)[0] if b_raw else ""
            )

        for arm_k in EVAL_ARMS:
            if arm_k == "helixer":
                hs = helixer_structs.get(lid, {"cds": set(), "tx": set(), "intron": set(), "mono": set()})
                p_cds, p_tx, p_intron, p_mono = hs["cds"], hs["tx"], hs["intron"], hs["mono"]
            else:
                p_cds, p_tx, p_intron, p_mono = SC1.gsf_cds_structures(arm_gsfs[arm_k][rn], rb)
            pb = {("a", a, s) for a, b, s in p_cds} | {("b", b, s) for a, b, s in p_cds}
            rbd = {("a", a, s) for a, b, s in ref_cds} | {("b", b, s) for a, b, s in ref_cds}
            P_bp = {s: set() for s in "+-"}
            R_bp = {s: set() for s in "+-"}
            for a, b, s in p_cds:
                P_bp[s].update(range(a, b))
            for a, b, s in ref_cds:
                R_bp[s].update(range(a, b))
            per_locus_metrics[arm_k].append({
                "rn": rn, "locus_id": lid, "species": row["species"], "exact_fasta": bool(row["exact_fasta"]),
                "stratum": stratum_of(row), "cds_pred": p_cds, "cds_ref": ref_cds,
                "b_tp": len(pb & rbd), "b_pred": len(pb), "b_ref": len(rbd),
                "iv_tp": len(p_cds & ref_cds), "iv_pred": len(p_cds), "iv_ref": len(ref_cds),
                "bp_tp": sum(len(P_bp[s] & R_bp[s]) for s in "+-"),
                "bp_pred": sum(len(P_bp[s]) for s in "+-"),
                "bp_ref": sum(len(R_bp[s]) for s in "+-"),
                "tx_tp": len(p_tx & ref_tx), "tx_pred": len(p_tx), "tx_ref": len(ref_tx),
                "intron_tp": len(p_intron & ref_intron), "intron_pred": len(p_intron), "intron_ref": len(ref_intron),
                "mono_tp": len(p_mono & ref_mono), "mono_pred": len(p_mono), "mono_ref": len(ref_mono),
            })

    idx_all = list(range(len(cohort)))
    idx_ef = [i for i, r in enumerate(cohort) if r["exact_fasta"]]
    subsets = {
        "all_180": idx_all,
        "exact_fasta_92": idx_ef,
        "tier2_masked_88": [i for i, r in enumerate(cohort) if not r["exact_fasta"]],
    }
    for st in ("with_chains", "tracks_only", "no_evidence"):
        subsets[f"all_{st}"] = [i for i in idx_all if stratum_of(cohort[i]) == st]
    for sp_name in sorted({r["species"] for r in cohort}):
        subsets[f"sp_{sp_name}"] = [i for i in idx_all if cohort[i]["species"] == sp_name]

    scores = {}
    for sname, idxs in subsets.items():
        if not idxs:
            continue
        srows = [cohort[i] for i in idxs]
        scores[sname] = {arm_k: SC1.score_subset(srows, [per_locus_metrics[arm_k][i] for i in idxs], er) for arm_k in EVAL_ARMS}

    # 2000x paired bootstrap
    rng = np.random.default_rng(20261202)
    metric_keys = {
        "cds_bp_f1": ("bp_tp", "bp_pred", "bp_ref"),
        "boundary_f1": ("b_tp", "b_pred", "b_ref"),
        "interval_f1": ("iv_tp", "iv_pred", "iv_ref"),
        "cds_tx_exact_f1": ("tx_tp", "tx_pred", "tx_ref"),
        "intron_chain_exact_f1": ("intron_tp", "intron_pred", "intron_ref"),
    }
    delta_pairs = [
        ("step25_denovo_v2s", "b6_denovo_v2s"),
        ("step25_denovo_v2s", "step2_denovo_v2s"),
        ("step25_denovo_v2s", "helixer"),
        ("step25_evidence_v2s", "b6_evidence_v2s"),
        ("step25_evidence_v2s", "helixer"),
        ("step25_evidence_v2s", "step25_denovo_v2s"),
    ]
    bootstrap = {}
    for sname in ("all_180", "exact_fasta_92"):
        idxs = subsets[sname]
        b_idx = rng.integers(0, len(idxs), size=(2000, len(idxs)))
        arm_vecs = {
            arm_k: {
                mname: SC1.compute_f1_vec(
                    np.array([[per_locus_metrics[arm_k][i][c0], per_locus_metrics[arm_k][i][c1], per_locus_metrics[arm_k][i][c2]] for i in idxs], dtype=np.int64),
                    b_idx, mname,
                )
                for mname, (c0, c1, c2) in metric_keys.items()
            }
            for arm_k in EVAL_ARMS
        }
        bootstrap[sname] = {
            "n_windows": len(idxs),
            "arms": {arm_k: {mname: SC1.bootstrap_ci(arm_vecs[arm_k][mname]) for mname in metric_keys} for arm_k in EVAL_ARMS},
            "paired_deltas": {
                f"{a}_minus_{b}": {mname: SC1.bootstrap_ci(arm_vecs[a][mname] - arm_vecs[b][mname]) for mname in metric_keys}
                for a, b in delta_pairs
            },
        }

    # gffcompare on all_180 and exact_fasta_92
    gc_dir = eval_dir / "gffcompare_runs"
    gc_dir.mkdir(exist_ok=True)
    gffcompare_results = {}
    for cohort_tag, idxs in (("all_180", idx_all), ("exact_fasta_92", idx_ef)):
        sub_rows = [cohort[i] for i in idxs]
        gffcompare_results[cohort_tag] = {}
        for mode_tag, cds_only in (("cds_only", True), ("full_gff3", False)):
            wdir = gc_dir / f"{cohort_tag}_{mode_tag}"
            wdir.mkdir(parents=True, exist_ok=True)
            ref_path = wdir / "ref.gff3"
            with open(ref_path, "w") as rf:
                rf.write("##gff-version 3\n")
                for row in sub_rows:
                    for line in SC1.gsf_to_gff3_lines(row["gff"], row["locus_id"], "ref", rb, cds_only=cds_only):
                        rf.write(line + "\n")
            gffcompare_results[cohort_tag][mode_tag] = {}
            for arm_k in ("step25_denovo", "step25_denovo_v2s", "step25_evidence", "step25_evidence_v2s",
                          "b6_denovo_v2s", "b6_evidence_v2s", "helixer"):
                pred_path = wdir / f"{arm_k}.gff3"
                with open(pred_path, "w") as pf:
                    pf.write("##gff-version 3\n")
                    for row in sub_rows:
                        lid, rn = row["locus_id"], row["rn"]
                        lines = (helixer_cds_lines[lid] if cds_only else helixer_raw_lines[lid]) if arm_k == "helixer" else SC1.gsf_to_gff3_lines(arm_gsfs[arm_k][rn], lid, arm_k, rb, cds_only=cds_only)
                        for line in lines:
                            pf.write(line + "\n")
                gffcompare_results[cohort_tag][mode_tag][arm_k] = SC1.run_gffcompare(ref_path, pred_path, wdir / f"cmp_{arm_k}")

    anatomy = {
        sname: {
            arm_k: boundary_error_anatomy(per_locus_metrics[arm_k], subsets[sname])
            for arm_k in ("step25_denovo", "step25_denovo_v2s", "step25_evidence", "step25_evidence_v2s",
                          "b6_denovo_v2s", "b6_evidence_v2s", "helixer")
        }
        for sname in ("all_180", "exact_fasta_92")
    }

    # Evaluate Stage I Hard Gate criteria
    a180 = scores["all_180"]
    tf_all_dn = tf_dn["all_180"]
    gate_checks = {
        "ptr_p0_ge_030": bool(tf_all_dn["ptr_p0_acc"]["0"] >= 0.30),
        "bnd_role_f1_ge_035": bool(tf_all_dn["bnd_role_f1_cal"] >= 0.35),
        "denovo_beats_b6_bf1": bool((a180["step25_denovo_v2s"]["boundary_f1"] or 0.0) > 0.4206),
        "denovo_beats_b6_ivf1": bool((a180["step25_denovo_v2s"]["interval_f1"] or 0.0) > 0.3134),
        "evidence_beats_b6_bf1": bool((a180["step25_evidence_v2s"]["boundary_f1"] or 0.0) > 0.4740),
        "evidence_beats_b6_ivf1": bool((a180["step25_evidence_v2s"]["interval_f1"] or 0.0) > 0.3792),
        "empty_ctrl_le_1": bool(empty_fp <= 1),
        "zero_phase_mismatch": bool(
            phase_checks["step25_denovo_v2s"]["after_mismatch_genes"] == 0
            and phase_checks["step25_evidence_v2s"]["after_mismatch_genes"] == 0
        ),
    }
    gate_checks["ALL_PASSED"] = all(gate_checks.values())

    summary = {
        "schema": "step25_score_180_v1",
        "model_version": args.model_version,
        "ckpt_update": ckpt.get("update"),
        "ckpt_score": ckpt.get("score"),
        "empty_prob_threshold": args.empty_prob_threshold,
        "dev_bnd_prior_scale": dev_bnd_scale,
        "dev_bnd_role_f1": dev_bnd_f1,
        "empty_ctrl_fp": empty_fp,
        "empty_ctrl_n": len(empty_ctrl),
        "decode_status_counts": {k: dict(v) for k, v in status_counts.items()},
        "canonicalize_rescued": canon_rescued,
        "phase_checks": phase_checks,
        "hard_gate": gate_checks,
        "scores": scores,
        "boundary_anatomy": anatomy,
        "gffcompare": gffcompare_results,
        "bootstrap_2000_seed20261202": bootstrap,
    }
    (eval_dir / "step25_score_180_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(
        "STEP25_SCORE_180_DONE",
        json.dumps({
            "hard_gate": gate_checks,
            "all_180_boundary_f1": {a: round(a180[a]["boundary_f1"] or 0, 4) for a in EVAL_ARMS},
            "all_180_interval_f1": {a: round(a180[a]["interval_f1"] or 0, 4) for a in EVAL_ARMS},
        }),
        flush=True,
    )


if __name__ == "__main__":
    main()
