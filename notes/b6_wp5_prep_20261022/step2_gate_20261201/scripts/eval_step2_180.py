"""Prospective unseen evaluation of Step 2 Gate 2B checkpoint on STEP1_COHORT_180 (N=180, pure de novo vs Helixer & B6 e22)."""
import argparse
import collections
import importlib.util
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
import step2_coord_model as S2
import run_gate2a_ablation as G2A
import score_180 as SC1

STEP1_BASE = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/step1_bench_20261201")
STEP2_BASE = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/step2_gate_20261201")
FROZEN_V2 = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/boundary_refine_20261107/frozen_v2")


def stratum_of(row) -> str:
    if row["n_chains"] > 0:
        return "with_chains"
    if row["tracks_nonzero_bp"] > 0:
        return "tracks_only"
    return "no_evidence"


def dedup_isoforms_gsf(gsf_decoded, gc, norm_mod):
    blocks = gc.split_v3(gsf_decoded)
    new_blocks = []
    changed = False
    for blk in blocks:
        fstr, sep, tstr = blk.partition(">")
        if not sep:
            new_blocks.append(blk)
            continue
        txs = tstr.split(";")
        seen = set()
        kept = []
        for t in txs:
            key = frozenset(t.split("|"))
            if key not in seen:
                seen.add(key)
                kept.append(t)
            else:
                changed = True
        new_blocks.append(fstr + ">" + ";".join(kept))
    if not changed:
        return None
    return norm_mod.normalize_v3(gc.GENE_SEP.join(new_blocks))


def run_tf_digits_180(model, cohort, D, env, mixed_radix: bool):
    enc_180 = G2A.encode_dataset(cohort, D, env, env.gff.encode, mixed_radix=mixed_radix)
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
    for k, idxs in subsets.items():
        out[k] = G2A.eval_tf_digits(model, [enc_180[i] for i in idxs], env.dev, mixed_radix=mixed_radix)
    return out


def decode_one_window(model, row, D, env, gc, norm_mod, mixed_radix: bool):
    from transformers import LogitsProcessorList

    ids, _ = D.encode_window(row["sequence"], env.enc)
    ii = torch.from_numpy(np.asarray([ids], dtype=np.int64)).to(env.dev)
    ev = torch.zeros((1, 30720, 31), dtype=torch.float16, device=env.dev)
    wl = 51205 if mixed_radix else D.WINDOW_LENGTH
    proc = D.start_aware_processor_cls(env.proc_base)(env.gff, [wl], num_beams=2, v2=True, v3=True)

    t0 = time.time()
    seq_ids = model.generate_beam2(
        ii, ev, LogitsProcessorList([proc]),
        eos_token_id=env.E, pad_token_id=env.vocab["<pad>"],
        num_beams=2, max_length=D.GENERATION["max_length"], use_cache=True,
    )
    secs = round(time.time() - t0, 2)
    while len(seq_ids) > 1 and seq_ids[-1] == env.vocab["<pad>"]:
        seq_ids = seq_ids[:-1]

    w_local = D.Window(row["locus_id"], row["locus_id"], "+", 0, 30720, 0, 30720, D.sha256_bytes(row["sequence"].encode()))
    if mixed_radix:
        toks = [env.gff._convert_id_to_token(int(t)) for t in seq_ids if int(t) not in (env.vocab["<s>"], env.vocab["</s>"], env.vocab["<pad>"])]
        gsf_dec = env.gff.convert_tokens_to_string(toks)
        gsf_10 = S2.decode_gsf_mixed_radix(gsf_dec)
        dedup_rec = {"rescued": False, "gsf_normalized": None, "reason": None}
        if gsf_10 == "<empty>":
            return {"n_tokens": len(seq_ids), "secs": secs, "status": "empty", "wp5_status": "ok",
                    "reason": None, "gsf_normalized": "<empty>", "gsf_decoded": gsf_dec, "dedup_tx": dedup_rec}
        try:
            gsf_norm = norm_mod.normalize_v3(gsf_10)
            D.gsf_gff(gsf_norm, w_local.chrom, 0, f"step2_denovo.{w_local.locus_id}", "arm=step2_denovo", 30720)
            return {"n_tokens": len(seq_ids), "secs": secs, "status": "non-empty-valid", "wp5_status": "ok",
                    "reason": None, "gsf_normalized": gsf_norm, "gsf_decoded": gsf_dec, "dedup_tx": dedup_rec}
        except Exception as exc:
            return {"n_tokens": len(seq_ids), "secs": secs, "status": "invalid", "wp5_status": "err",
                    "reason": f"{type(exc).__name__}: {exc}", "gsf_normalized": "", "gsf_decoded": gsf_dec, "dedup_tx": dedup_rec}

    out_raw, _, wp5_st, reason = D.window_outputs(seq_ids, env.gff, w_local, "step2_denovo", 30720, grammar="txnum-v1")
    status = ("empty" if out_raw["gsf"] == "<empty>" else "non-empty-valid") if wp5_st == "ok" else "invalid"
    dedup_rec = {"rescued": False, "gsf_normalized": None, "reason": None}
    if status == "invalid" and reason and "duplicate isoforms" in reason and out_raw.get("gsf_decoded"):
        try:
            dgsf = dedup_isoforms_gsf(out_raw["gsf_decoded"], gc, norm_mod)
            if dgsf:
                D.gsf_gff(dgsf, w_local.chrom, 0, f"step2_denovo_dedup.{w_local.locus_id}", "arm=step2_denovo_dedup", 30720)
                dedup_rec = {"rescued": True, "gsf_normalized": dgsf, "reason": None}
        except Exception as exc:
            dedup_rec = {"rescued": False, "gsf_normalized": None, "reason": f"{type(exc).__name__}: {exc}"}

    return {
        "n_tokens": len(seq_ids),
        "secs": secs,
        "status": status,
        "wp5_status": wp5_st,
        "reason": reason,
        "gsf_normalized": out_raw["gsf"],
        "gsf_decoded": out_raw.get("gsf_decoded"),
        "dedup_tx": dedup_rec,
    }


def boundary_error_anatomy(per_locus_arm, idxs):
    """Per-locus matching of predicted boundaries to nearest ref boundary on same side & strand."""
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
    ap.add_argument("--ckpt", default=str(STEP2_BASE / "gate2b_best_dev.pt"))
    ap.add_argument("--arm", default=None)
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    arm = args.arm or ckpt["arm"]
    mixed = (arm == "A3_mixed_radix_bin_offset")
    print(f"Evaluating Step 2 ckpt={ckpt_path} (arm={arm}, update={ckpt.get('update')})", flush=True)

    verified_v2 = SC1.verify_frozen_v2(FROZEN_V2)
    rb = SC1.load_module("refine_boundaries", FROZEN_V2 / "refine_boundaries.py")
    er = SC1.load_module("eval_refine", FROZEN_V2 / "eval_refine.py")
    v2 = SC1.load_module("refine_v2", FROZEN_V2 / "refine_v2.py")
    sp = SC1.load_module("splice_pwm", FROZEN_V2 / "splice_pwm.py")
    hooks = sp.load_hooks(FROZEN_V2 / "v2s_rule.json")

    P = A.import_src()
    D = P.D
    ckdir = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/ckpt_e22/B6")
    H = {l.split("\t")[1]: l.split("\t")[0] for l in open(ckdir / "HASHES.tsv") if l.strip()}
    env = A.Env(P, {"dir": ckdir / "epoch_22", "meta": H["epoch_22/meta.json"],
                    "model": H["epoch_22/model.safetensors"], "comp": H["step_45094/meta.json"]}, "cuda:0")
    env.load_model()
    model = S2.Step2CoordModel(env.model, arm=arm, max_L=30720, zero_init_poe=False).to(env.dev)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    cohort = [json.loads(l) for l in open(STEP1_BASE / "cohort180.jsonl") if l.strip()]
    assert len(cohort) == 180

    # 1) Teacher-forced digits summary on STEP1_COHORT_180
    tf_path = STEP2_BASE / "step2_tf_digits_180_summary.json"
    tf_sum = {"schema": "step2_tf_digits_180_v1", "arm": arm, "update": ckpt.get("update"),
              "subsets": run_tf_digits_180(model, cohort, D, env, mixed_radix=mixed)}
    tf_path.write_text(json.dumps(tf_sum, indent=1) + "\n")
    print("STEP2_TF_180:", json.dumps({
        "all_180": tf_sum["subsets"]["all_180"]["novel_fe1"],
        "exact_fasta_92": tf_sum["subsets"]["exact_fasta_92"]["novel_fe1"],
        "frac09": tf_sum["subsets"]["all_180"]["novel_fe1_frac09"],
    }), flush=True)

    # 2) Empty controls (12/12 FP check)
    e12 = A.load_cohort(
        "/home/pgl/scratch1/wyim/wp5_decode/a2/run_e12_20261107/audit/COHORT_E12.json",
        "bd2a64d6b9ab8d4e1137d31068834f42dd78d95e309f56ce053985a700773d98",
    )
    e12_wins, e12_dna, _, _ = A.setup(P, e12)
    empty_ctrl = [{"locus_id": w.locus_id, "sequence": e12_dna[w.locus_id]} for w in e12_wins if w.locus_id.startswith("empty")]
    from transformers import LogitsProcessorList
    wl = 51205 if mixed else D.WINDOW_LENGTH
    empty_fp = 0
    for erow in empty_ctrl:
        ids, _ = D.encode_window(erow["sequence"], env.enc)
        ii = torch.from_numpy(np.asarray([ids], dtype=np.int64)).to(env.dev)
        ev = torch.zeros((1, 30720, 31), dtype=torch.float16, device=env.dev)
        proc = D.start_aware_processor_cls(env.proc_base)(env.gff, [wl], num_beams=2, v2=True, v3=True)
        seq_ids = model.generate_beam2(ii, ev, LogitsProcessorList([proc]), eos_token_id=env.E,
                                       pad_token_id=env.vocab["<pad>"], num_beams=2, max_length=256, use_cache=True)
        toks = [env.gff._convert_id_to_token(int(t)) for t in seq_ids if int(t) not in (env.vocab["<s>"], env.vocab["</s>"], env.vocab["<pad>"])]
        if env.gff.convert_tokens_to_string(toks) != "<empty>":
            empty_fp += 1
    print(f"Empty ctrl FP: {empty_fp}/{len(empty_ctrl)}", flush=True)

    # 3) Resumable beam-2 pure de novo decode on 180 windows
    gc = D._mod("transgenic.utils.gsf_contract")
    norm_mod = D._mod("transgenic.utils.gsf_txnum_normalize")
    rec_path = STEP2_BASE / "step2_decode_180.records.jsonl"
    done_rns = set()
    if rec_path.exists():
        for line in open(rec_path):
            if line.strip():
                done_rns.add(json.loads(line)["rn"])
    print(f"Resuming step2_decode_180: {len(done_rns)}/180 already done", flush=True)

    t0 = time.time()
    with open(rec_path, "a") as fh:
        for idx_w, row in enumerate(cohort):
            if row["rn"] in done_rns:
                continue
            res_s2 = decode_one_window(model, row, D, env, gc, norm_mod, mixed_radix=mixed)
            rec = {"rn": row["rn"], "locus_id": row["locus_id"], "species": row["species"], "step2_denovo": res_s2}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if (idx_w + 1) % 20 == 0 or idx_w == 179:
                print(f"  [decode {idx_w+1}/180 t={time.time()-t0:.0f}s] status={res_s2['status']} secs={res_s2['secs']}", flush=True)

    # Free GPU memory before gffcompare/scoring
    del model, env
    torch.cuda.empty_cache()

    # 4) Score step2_denovo, step2_denovo_v2s alongside baselines
    step1_recs = {r["rn"]: r for r in (json.loads(l) for l in open(STEP1_BASE / "decode_180.records.jsonl") if l.strip())}
    step2_recs = {r["rn"]: r for r in (json.loads(l) for l in open(rec_path) if l.strip())}
    helixer_raw_lines, helixer_cds_lines, helixer_structs = SC1.parse_helixer_gff3(STEP1_BASE / "helixer_180.gff3")

    EVAL_ARMS = ("step2_denovo", "step2_denovo_v2s", "step2_denovo_dedup", "step2_denovo_dedup_v2s",
                 "b6_denovo", "b6_denovo_v2s", "b6_evidence_v2s", "helixer")
    arm_gsfs = {arm_k: {} for arm_k in EVAL_ARMS if arm_k != "helixer"}
    per_locus_metrics = {arm_k: [] for arm_k in EVAL_ARMS}
    status_counts = collections.Counter()
    phase_checks = collections.defaultdict(lambda: {"before_mismatch_genes": 0, "after_mismatch_genes": 0})
    v2s_diag = collections.Counter()

    for row in cohort:
        rn = row["rn"]
        lid = row["locus_id"]
        seq = row["sequence"]
        ref_cds, ref_tx, ref_intron, ref_mono = SC1.gsf_cds_structures(row["gff"], rb)

        # Step 2 arm
        s2r = step2_recs[rn]["step2_denovo"]
        status_counts[s2r["status"]] += 1
        s2_raw = s2r["gsf_normalized"] if s2r["status"] == "non-empty-valid" else ""
        arm_gsfs["step2_denovo"][rn] = s2_raw
        if s2_raw:
            ri = v2.refine_info_v2(s2_raw, seq, 50, **hooks)
            for k in ("genes", "orf", "v1_fallback", "unchanged", "mixed_strand_genes", "lock_fail", "role_conflicts"):
                v2s_diag[k] += ri[k]
            gsf_ph, bmm, amm = SC1.recompute_cds_phases(ri["gsf"], rb, v2)
            phase_checks["step2_denovo_v2s"]["before_mismatch_genes"] += bmm
            phase_checks["step2_denovo_v2s"]["after_mismatch_genes"] += amm
            assert amm == 0, f"phase_mismatch at {lid}"
            arm_gsfs["step2_denovo_v2s"][rn] = gsf_ph
        else:
            arm_gsfs["step2_denovo_v2s"][rn] = ""

        dd = s2r.get("dedup_tx") or {}
        dd_gsf = dd["gsf_normalized"] if dd.get("rescued") else s2_raw
        arm_gsfs["step2_denovo_dedup"][rn] = dd_gsf or ""
        if dd_gsf:
            ri_d = v2.refine_info_v2(dd_gsf, seq, 50, **hooks)
            gsf_d_ph, bmm_d, amm_d = SC1.recompute_cds_phases(ri_d["gsf"], rb, v2)
            phase_checks["step2_denovo_dedup_v2s"]["before_mismatch_genes"] += bmm_d
            phase_checks["step2_denovo_dedup_v2s"]["after_mismatch_genes"] += amm_d
            assert amm_d == 0
            arm_gsfs["step2_denovo_dedup_v2s"][rn] = gsf_d_ph
        else:
            arm_gsfs["step2_denovo_dedup_v2s"][rn] = ""

        # Step 1 baselines
        for b_arm in ("b6_denovo", "b6_evidence"):
            br = step1_recs[rn][b_arm]
            b_raw = br["gsf_normalized"] if br["status"] == "non-empty-valid" else ""
            if b_arm == "b6_denovo":
                arm_gsfs["b6_denovo"][rn] = b_raw
                arm_gsfs["b6_denovo_v2s"][rn] = SC1.recompute_cds_phases(v2.refine_info_v2(b_raw, seq, 50, **hooks)["gsf"], rb, v2)[0] if b_raw else ""
            else:
                arm_gsfs["b6_evidence_v2s"][rn] = SC1.recompute_cds_phases(v2.refine_info_v2(b_raw, seq, 50, **hooks)["gsf"], rb, v2)[0] if b_raw else ""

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
    idx_t2 = [i for i, r in enumerate(cohort) if not r["exact_fasta"]]
    subsets = {"all_180": idx_all, "exact_fasta_92": idx_ef, "tier2_masked_88": idx_t2}
    for st in ("with_chains", "tracks_only", "no_evidence"):
        subsets[f"all_{st}"] = [i for i in idx_all if stratum_of(cohort[i]) == st]
    for sp_name in sorted({r["species"] for r in cohort}):
        subsets[f"sp_{sp_name}"] = [i for i in idx_all if cohort[i]["species"] == sp_name]

    scores = {}
    for sname, idxs in subsets.items():
        srows = [cohort[i] for i in idxs]
        scores[sname] = {arm_k: SC1.score_subset(srows, [per_locus_metrics[arm_k][i] for i in idxs], er) for arm_k in EVAL_ARMS}

    # Bootstrap paired deltas (2000x, seed=20261201)
    rng = np.random.default_rng(20261201)
    metric_keys = {
        "cds_bp_f1": ("bp_tp", "bp_pred", "bp_ref"),
        "boundary_f1": ("b_tp", "b_pred", "b_ref"),
        "interval_f1": ("iv_tp", "iv_pred", "iv_ref"),
        "cds_tx_exact_f1": ("tx_tp", "tx_pred", "tx_ref"),
        "intron_chain_exact_f1": ("intron_tp", "intron_pred", "intron_ref"),
    }
    delta_pairs = [
        ("step2_denovo", "helixer"),
        ("step2_denovo_v2s", "helixer"),
        ("step2_denovo", "b6_denovo"),
        ("step2_denovo_v2s", "b6_denovo_v2s"),
        ("step2_denovo_v2s", "b6_evidence_v2s"),
        ("step2_denovo_v2s", "step2_denovo"),
    ]
    bootstrap = {}
    for sname in ("all_180", "exact_fasta_92"):
        idxs = subsets[sname]
        b_idx = rng.integers(0, len(idxs), size=(2000, len(idxs)))
        arm_vecs = {
            arm_k: {
                mname: SC1.compute_f1_vec(np.array([[per_locus_metrics[arm_k][i][c0], per_locus_metrics[arm_k][i][c1], per_locus_metrics[arm_k][i][c2]] for i in idxs], dtype=np.int64), b_idx, mname)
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
    gc_dir = STEP2_BASE / "gffcompare_runs"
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
            for arm_k in ("step2_denovo", "step2_denovo_v2s", "b6_denovo", "b6_denovo_v2s", "helixer"):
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
        sname: {arm_k: boundary_error_anatomy(per_locus_metrics[arm_k], subsets[sname]) for arm_k in ("step2_denovo", "step2_denovo_v2s", "b6_denovo", "b6_denovo_v2s", "helixer")}
        for sname in ("all_180", "exact_fasta_92")
    }

    summary = {
        "schema": "step2_score_180_v1",
        "arm": arm,
        "ckpt_update": ckpt.get("update"),
        "empty_ctrl_fp": empty_fp,
        "empty_ctrl_n": len(empty_ctrl),
        "decode_status_counts": dict(status_counts),
        "v2s_diagnostics": dict(v2s_diag),
        "phase_checks": dict(phase_checks),
        "scores": scores,
        "boundary_anatomy": anatomy,
        "gffcompare": gffcompare_results,
        "bootstrap_2000_seed20261201": bootstrap,
    }
    (STEP2_BASE / "step2_score_180_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("STEP2_SCORE_180_DONE", json.dumps({
        "all_180_boundary_f1": {a: round(scores["all_180"][a]["boundary_f1"] or 0, 4) for a in ("step2_denovo", "step2_denovo_v2s", "b6_denovo_v2s", "helixer")},
        "all_180_cds_bp_f1": {a: round(scores["all_180"][a]["cds_bp_f1"] or 0, 4) for a in ("step2_denovo", "step2_denovo_v2s", "b6_denovo_v2s", "helixer")},
    }), flush=True)


if __name__ == "__main__":
    main()
