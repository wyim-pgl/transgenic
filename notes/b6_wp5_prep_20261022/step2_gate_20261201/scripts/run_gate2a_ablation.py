"""Gate 2A: 72-window (64 coding + 8 empty) 4-arm ablation on pgl-gpu + dev_valid_48 & empty_ctrl_12 eval."""
import argparse
import collections
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, "/home/pgl/scratch1/wyim/wp5_decode/a2/run_e12_20261107/audit")
sys.path.insert(0, str(Path(__file__).parent))
import decision_audit_ckpt as A
import step2_coord_model as S2

BASE = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/step2_gate_20261201")
DATA = BASE / "data"
FROZEN_V2 = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/boundary_refine_20261107/frozen_v2")


def load_mod(name: str, path: Path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


def encode_dataset(rows, D, env, gff_encode_fn, mixed_radix: bool = False):
    out = []
    for row in rows:
        ids, _ = D.encode_window(row["sequence"], env.enc)
        gff_txt = S2.encode_gsf_mixed_radix(row["gff"]) if mixed_radix else row["gff"]
        lab = gff_encode_fn(gff_txt)
        if len(lab) > 8192:
            lab = lab[:8191] + [env.E]
        dec_in = [env.E] + lab[:-1]
        bnd_t = S2.extract_boundary_targets(row["gff"], max_pos=30720)
        ct_t = S2.extract_coord_targets(dec_in, lab, max_pos=30720, mixed_radix=mixed_radix)
        out.append({
            "row": row,
            "input_ids": torch.from_numpy(np.asarray(ids, dtype=np.int64)).unsqueeze(0),
            "ev_zero": torch.zeros((1, 30720, 31), dtype=torch.float16),
            "decoder_input_ids": torch.from_numpy(np.asarray(dec_in, dtype=np.int64)).unsqueeze(0),
            "labels": torch.from_numpy(np.asarray(lab, dtype=np.int64)).unsqueeze(0),
            "bnd_targets": torch.from_numpy(np.asarray(bnd_t, dtype=np.int64)).unsqueeze(0),
            "coord_targets": torch.from_numpy(np.asarray(ct_t, dtype=np.int64)).unsqueeze(0),
            "raw_lab": lab,
        })
    return out


def eval_tf_digits(model: S2.Step2CoordModel, encoded_rows, dev: str, mixed_radix: bool = False):
    """Evaluate teacher-forced novel_fe1/2/3, copy_fe1, nondigit_acc, gsf_loss, and (for A2) 1-bp pointer accuracy."""
    model.eval()
    total_loss = 0.0
    nd_hit = nd_tot = 0
    hits = collections.defaultdict(lambda: [0, 0])  # (kind, fe) -> [hit, tot]
    frac09 = [0, 0]
    ptr_hits = {0: 0, 1: 0, 3: 0, 10: 0, 50: 0, "tot": 0}
    role_tp = role_pred = role_ref = 0
    attn_hits = {0: 0, 1: 0, 3: 0, "tot": 0}

    with torch.inference_mode():
        for item in encoded_rows:
            if item["row"]["gff"] == "<empty>":
                continue
            ii = item["input_ids"].to(dev)
            ev = item["ev_zero"].to(dev)
            dec = item["decoder_input_ids"].to(dev)
            lab = item["labels"].to(dev)
            bnd_t = item["bnd_targets"].to(dev)
            ct_t = item["coord_targets"].to(dev)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                res = model.forward_train(ii, ev, dec, lab, bnd_t, ct_t)
            total_loss += float(res["loss_gsf"].item())
            lg = res["logits"][0].float().cpu().numpy()
            am = lg.argmax(-1)
            raw_lab = item["raw_lab"]

            if "bnd_logits" in res["feats"]:
                bp = res["feats"]["bnd_logits"][0].float().argmax(-1).cpu().numpy()
                bt = item["bnd_targets"][0].numpy()
                pm = bp > 0
                rm = bt > 0
                role_tp += int(((bp == bt) & rm).sum())
                role_pred += int(pm.sum())
                role_ref += int(rm.sum())

            if "top_cross_attn" in res:
                act, plen, _ = S2.parse_coord_prefixes_batch(dec)
                idx_p0 = torch.nonzero((act[0]) & (plen[0] == 0) & (ct_t[0] >= 0), as_tuple=False).squeeze(-1)
                if len(idx_p0) > 0:
                    ca_p0 = res["top_cross_attn"][0, :, idx_p0, :].mean(dim=0)  # [M, S] avg heads 0,1
                    pred_j = ca_p0.argmax(dim=-1).cpu().numpy()
                    true_j = (ct_t[0, idx_p0] // 6).cpu().numpy()
                    j_err = np.abs(pred_j - true_j)
                    attn_hits["tot"] += len(j_err)
                    for tol in (0, 1, 3):
                        attn_hits[tol] += int((j_err <= tol).sum())

            if model.arm == "A2_explicit_1bp_ptr_poe":
                act, plen, _ = S2.parse_coord_prefixes_batch(dec)
                ct_np = item["coord_targets"][0].numpy()
                feats = res["feats"]
                dec_h = res["dec_h"]
                idx_p0 = torch.nonzero((act[0]) & (plen[0] == 0) & (ct_t[0] >= 0), as_tuple=False).squeeze(-1)
                if len(idx_p0) > 0:
                    sc = model.ptr_head.score_batch_item(
                        dec_h[0, idx_p0], feats["k_bin"][0], feats["k_fine"][0], feats["bnd_logits"][0]
                    )
                    pred_p = sc.argmax(dim=-1).cpu().numpy()
                    true_p = ct_np[idx_p0.cpu().numpy()]
                    d_err = np.abs(pred_p - true_p)
                    ptr_hits["tot"] += len(d_err)
                    for tol in (0, 1, 3, 10, 50):
                        ptr_hits[tol] += int((d_err <= tol).sum())

            seen = set()
            i = 0
            n = len(raw_lab)
            while i < n:
                tok = raw_lab[i]
                if tok not in S2.DIG_SET:
                    nd_hit += int(am[i] == tok)
                    nd_tot += 1
                    i += 1
                else:
                    j = i
                    while j < n and raw_lab[j] in S2.DIG_SET:
                        j += 1
                    num_s = "".join(str(raw_lab[k] - S2.DIG_START) for k in range(i, j))
                    kind = "copy" if num_s in seen else "novel"
                    seen.add(num_s)
                    for k in range(i, j):
                        fe = j - k
                        if fe <= 3:
                            true_d = raw_lab[k] - S2.DIG_START
                            pred_d = int(lg[k, S2.DIG_START:S2.DIG_END + 1].argmax())
                            hits[(kind, fe)][0] += int(pred_d == true_d)
                            hits[(kind, fe)][1] += 1
                            if kind == "novel" and fe == 1:
                                frac09[0] += int(pred_d in (0, 9))
                                frac09[1] += 1
                    i = j

    n_rows = sum(1 for item in encoded_rows if item["row"]["gff"] != "<empty>")
    acc = lambda k, fe: (hits[(k, fe)][0] / hits[(k, fe)][1]) if hits[(k, fe)][1] else 0.0
    out = {
        "n_coding": n_rows,
        "gsf_loss": total_loss / max(1, n_rows),
        "nondigit_acc": nd_hit / max(1, nd_tot),
        "novel_fe1": acc("novel", 1),
        "novel_fe1_n": hits[("novel", 1)][1],
        "novel_fe2": acc("novel", 2),
        "novel_fe3": acc("novel", 3),
        "copy_fe1": acc("copy", 1),
        "novel_fe1_frac09": frac09[0] / max(1, frac09[1]),
        "bnd_role_f1": (2 * role_tp / (role_pred + role_ref)) if (role_pred + role_ref) > 0 else 0.0,
    }
    if ptr_hits["tot"] > 0:
        out["ptr_p0_acc"] = {str(t): ptr_hits[t] / ptr_hits["tot"] for t in (0, 1, 3, 10, 50)}
    if attn_hits["tot"] > 0:
        out["attn_bin_p0_acc"] = {str(t): attn_hits[t] / attn_hits["tot"] for t in (0, 1, 3)}
    return out


def eval_beam2_subset(model: S2.Step2CoordModel, encoded_rows, empty_rows, D, env, rb, er, v2, hooks, mixed_radix: bool = False):
    """Run constrained beam-2 decode on dev coding subset + empty_ctrl_12 and score raw & v2s."""
    from transformers import LogitsProcessorList

    model.eval()
    wl = 51205 if mixed_radix else D.WINDOW_LENGTH
    pairs_raw, pairs_v2s = [], []
    statuses = collections.Counter()
    dists_raw = []

    for item in encoded_rows:
        row = item["row"]
        proc = D.start_aware_processor_cls(env.proc_base)(env.gff, [wl], num_beams=2, v2=True, v3=True)
        seq_ids = model.generate_beam2(
            item["input_ids"].to(env.dev),
            item["ev_zero"].to(env.dev),
            LogitsProcessorList([proc]),
            eos_token_id=env.E,
            pad_token_id=env.vocab["<pad>"],
            num_beams=2,
            max_length=D.GENERATION["max_length"],
            use_cache=True,
        )
        # Convert tokens -> string
        if mixed_radix:
            toks = [env.gff._convert_id_to_token(int(t)) for t in seq_ids if int(t) not in (env.vocab["<s>"], env.vocab["</s>"], env.vocab["<pad>"])]
            gsf_dec = env.gff.convert_tokens_to_string(toks)
            gsf_10 = S2.decode_gsf_mixed_radix(gsf_dec)
            # Re-encode gsf_10 and run standard window_outputs validation? Use rb.in_window check cleanly:
            try:
                norm_mod = D._mod("transgenic.utils.gsf_txnum_normalize")
                if gsf_10 == "<empty>":
                    st = "empty"; gsf_raw = ""
                else:
                    gsf_norm = norm_mod.normalize_v3(gsf_10)
                    assert rb.in_window(gsf_norm, 30720)
                    st = "non-empty-valid"; gsf_raw = gsf_norm
            except Exception:
                st = "invalid"; gsf_raw = ""
        else:
            w_local = D.Window(row["locus_id"], row["locus_id"], "+", 0, 30720, 0, 30720, D.sha256_bytes(row["sequence"].encode()))
            out_raw, _, wp5_st, _ = D.window_outputs(seq_ids, env.gff, w_local, "step2", 30720, grammar="txnum-v1")
            if wp5_st == "ok":
                if out_raw["gsf"] == "<empty>":
                    st = "empty"; gsf_raw = ""
                else:
                    st = "non-empty-valid"; gsf_raw = out_raw["gsf"]
            else:
                st = "invalid"; gsf_raw = ""

        statuses[st] += 1
        ref_cds = er.cds(row["gff"])
        raw_cds = er.cds(gsf_raw) if gsf_raw else set()
        pairs_raw.append((raw_cds, ref_cds))
        if gsf_raw:
            ri = v2.refine_info_v2(gsf_raw, row["sequence"], 50, **hooks)
            pairs_v2s.append((er.cds(ri["gsf"]), ref_cds))
        else:
            pairs_v2s.append((set(), ref_cds))

    empty_fp = 0
    for row in empty_rows:
        ids, _ = D.encode_window(row["sequence"], env.enc)
        ii = torch.from_numpy(np.asarray([ids], dtype=np.int64)).to(env.dev)
        ev = torch.zeros((1, 30720, 31), dtype=torch.float16, device=env.dev)
        proc = D.start_aware_processor_cls(env.proc_base)(env.gff, [wl], num_beams=2, v2=True, v3=True)
        seq_ids = model.generate_beam2(ii, ev, LogitsProcessorList([proc]), eos_token_id=env.E,
                                       pad_token_id=env.vocab["<pad>"], num_beams=2, max_length=256, use_cache=True)
        toks = [env.gff._convert_id_to_token(int(t)) for t in seq_ids if int(t) not in (env.vocab["<s>"], env.vocab["</s>"], env.vocab["<pad>"])]
        txt = env.gff.convert_tokens_to_string(toks)
        if txt != "<empty>":
            empty_fp += 1

    f1 = lambda p, r: (2 * p * r / (p + r)) if (p is not None and r is not None and (p + r) > 0) else 0.0
    mr = er.metrics(pairs_raw)
    mv = er.metrics(pairs_v2s)
    return {
        "statuses": dict(statuses),
        "empty_ctrl_fp": empty_fp,
        "empty_ctrl_n": len(empty_rows),
        "raw": {
            "cds_bp_f1": f1(mr["cds_bp_precision"], mr["cds_bp_recall"]),
            "boundary_f1": f1(mr["boundary_precision"], mr["boundary_recall"]),
            "interval_f1": f1(mr["interval_precision"], mr["interval_recall"]),
            "dist_median": mr["dist_median"],
        },
        "v2s": {
            "cds_bp_f1": f1(mv["cds_bp_precision"], mv["cds_bp_recall"]),
            "boundary_f1": f1(mv["boundary_precision"], mv["boundary_recall"]),
            "interval_f1": f1(mv["interval_precision"], mv["interval_recall"]),
            "dist_median": mv["dist_median"],
        },
    }


def build_gate2a_optimizer(model: S2.Step2CoordModel, freeze_base: bool, arm: str):
    """2-phase optimizer: Phase 1 warms Step 2 modules only; Phase 2 unfreezes Hyena 10..11 + downsample + top decoder 8..11 conservatively."""
    for name, p in model.named_parameters():
        if "evidence_proj" in name or "chain_" in name or "tx_count_head" in name:
            p.requires_grad_(False)
        elif name.startswith("base."):
            if freeze_base or arm == "A0_ctrl_cont":
                keep = (not freeze_base) and (not name.startswith("base.transgenic.encoder.hyena.") or
                                              any(f"layers.{k}." in name for k in (8, 9, 10, 11)) or "ln_f" in name)
                p.requires_grad_(keep)
            elif name.startswith("base.transgenic.encoder.hyena."):
                keep = any(f"layers.{k}." in name for k in (10, 11)) or "ln_f" in name
                p.requires_grad_(keep)
            elif name.startswith("base.transgenic.encoder."):
                p.requires_grad_(False)
            elif name.startswith("base.transgenic.decoder.layers."):
                keep = any(f"decoder.layers.{k}." in name for k in (8, 9, 10, 11))
                p.requires_grad_(keep)
            elif "decoder.embed_tokens" in name:
                p.requires_grad_(arm == "A3_mixed_radix_bin_offset")
            elif "decoder.embed_positions" in name:
                p.requires_grad_(False)
            else:
                # downsample, decoder.layernorm_embedding, decoder.layer_norm, lm_head, final_logits_bias
                p.requires_grad_(True)
        else:
            p.requires_grad_(True)

    model.base.transgenic.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    g_enc_d, g_enc_nd = [], []
    g_base_d, g_base_nd = [], []
    g_new_d, g_new_nd = [], []
    new_lr = 5e-4 if freeze_base else 4e-4
    base_lr = 2e-5 if arm == "A0_ctrl_cont" else 8e-6
    enc_lr = 5e-6 if arm == "A0_ctrl_cont" else 3e-6

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_nd = (p.ndim <= 1) or name.endswith(".bias") or ("norm" in name.lower()) or ("alpha" in name) or ("beta" in name)
        if name.startswith("base.transgenic.encoder."):
            (g_enc_nd if is_nd else g_enc_d).append(p)
        elif name.startswith("base."):
            (g_base_nd if is_nd else g_base_d).append(p)
        else:
            (g_new_nd if is_nd else g_new_d).append(p)

    groups = []
    for params, lr, wd in (
        (g_enc_d, enc_lr, 0.01), (g_enc_nd, enc_lr, 0.0),
        (g_base_d, base_lr, 0.01), (g_base_nd, base_lr, 0.0),
        (g_new_d, new_lr, 0.01), (g_new_nd, new_lr, 0.0),
    ):
        if params:
            groups.append({"params": params, "lr": lr, "weight_decay": wd})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_tot = sum(p.numel() for p in model.parameters())
    print(f"[{arm} freeze_base={freeze_base}] Trainable params: {n_train:,} / {n_tot:,}", flush=True)
    return opt


def lr_multiplier(step: int, total_steps: int = 300, warmup: int = 30, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total_steps - warmup))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-completed", action="store_true")
    args = ap.parse_args()

    rb = load_mod("refine_boundaries", FROZEN_V2 / "refine_boundaries.py")
    er = load_mod("eval_refine", FROZEN_V2 / "eval_refine.py")
    v2 = load_mod("refine_v2", FROZEN_V2 / "refine_v2.py")
    sp = load_mod("splice_pwm", FROZEN_V2 / "splice_pwm.py")
    hooks = sp.load_hooks(FROZEN_V2 / "v2s_rule.json")

    P = A.import_src()
    D = P.D
    ckdir = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/ckpt_e22/B6")
    H = {l.split("\t")[1]: l.split("\t")[0] for l in open(ckdir / "HASHES.tsv") if l.strip()}

    train_rows = [json.loads(l) for l in open(DATA / "train_gate2a_72.jsonl") if l.strip()]
    dev_rows = [json.loads(l) for l in open(DATA / "dev_valid_48.jsonl") if l.strip()]
    assert len(train_rows) == 72 and len(dev_rows) == 48

    # Extract COHORT_E12 12 empty controls
    e12 = A.load_cohort(
        "/home/pgl/scratch1/wyim/wp5_decode/a2/run_e12_20261107/audit/COHORT_E12.json",
        "bd2a64d6b9ab8d4e1137d31068834f42dd78d95e309f56ce053985a700773d98",
    )
    e12_wins, e12_dna, _, _ = A.setup(P, e12)
    empty_ctrl = [{"locus_id": w.locus_id, "sequence": e12_dna[w.locus_id]} for w in e12_wins if w.locus_id.startswith("empty")]
    if len(empty_ctrl) != 12:
        raise RuntimeError(f"Expected 12 empty controls, got {len(empty_ctrl)}")

    # Pick stratified 24 windows from dev_valid_48 for free-running generate eval
    by_sp = collections.defaultdict(list)
    for r in dev_rows:
        by_sp[r["species"]].append(r)
    dev24_rows = []
    ptrs = {sp_: 0 for sp_ in sorted(by_sp)}
    while len(dev24_rows) < 24:
        for sp_ in sorted(by_sp):
            if len(dev24_rows) >= 24:
                break
            if ptrs[sp_] < len(by_sp[sp_]):
                dev24_rows.append(by_sp[sp_][ptrs[sp_]])
                ptrs[sp_] += 1

    results = {"schema": "step2_gate2a_v1", "arms": {}}
    ckpt_dir = BASE / "gate2a_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for arm in S2.STEP2_ARMS:
        arm_json = BASE / f"gate2a_arm_{arm}.json"
        if args.skip_completed and arm_json.exists():
            print(f"\n[SKIP] {arm} already completed at {arm_json}", flush=True)
            results["arms"][arm] = json.loads(arm_json.read_text())
            continue

        print(f"\n==================== GATE 2A ARM: {arm} ====================", flush=True)
        mixed = (arm == "A3_mixed_radix_bin_offset")
        env = A.Env(P, {"dir": ckdir / "epoch_22", "meta": H["epoch_22/meta.json"],
                        "model": H["epoch_22/model.safetensors"], "comp": H["step_45094/meta.json"]}, "cuda:0")
        env.load_model()
        model = S2.Step2CoordModel(env.model, arm=arm, max_L=30720, zero_init_poe=False).to(env.dev)

        enc_tr = encode_dataset(train_rows, D, env, env.gff.encode, mixed_radix=mixed)
        enc_dev = encode_dataset(dev_rows, D, env, env.gff.encode, mixed_radix=mixed)
        enc_tr_coding = [x for x in enc_tr if x["row"]["gff"] != "<empty>"]
        dev24_ids = {r["locus_id"] for r in dev24_rows}
        enc_dev24 = [x for x in enc_dev if x["row"]["locus_id"] in dev24_ids]

        grad_accum = 8
        warmup_updates = 0 if arm == "A0_ctrl_cont" else 50
        joint_updates = 300 if arm == "A0_ctrl_cont" else 250
        total_updates = warmup_updates + joint_updates

        arm_log = []
        best_score = -1e9
        best_ckpt = ckpt_dir / f"{arm}_best.pt"
        t0 = time.time()

        # Baseline update 0
        m_tr0 = eval_tf_digits(model, enc_tr_coding, env.dev, mixed)
        m_dv0 = eval_tf_digits(model, enc_dev, env.dev, mixed)
        print(f"[{arm} upd=0] tr_fe1={m_tr0['novel_fe1']:.4f} tr_loss={m_tr0['gsf_loss']:.4f} | dv_fe1={m_dv0['novel_fe1']:.4f} dv_loss={m_dv0['gsf_loss']:.4f}", flush=True)
        arm_log.append({"update": 0, "train": m_tr0, "dev": m_dv0})

        rng = np.random.default_rng(20261201)
        order = []

        def run_phase(phase_name: str, freeze_base: bool, n_updates: int, start_upd: int, lr_warmup: int, eval_at):
            nonlocal best_score
            opt = build_gate2a_optimizer(model, freeze_base=freeze_base, arm=arm)
            base_lrs = [g["lr"] for g in opt.param_groups]
            opt.zero_grad(set_to_none=True)
            for s_idx in range(1, n_updates + 1):
                upd = start_upd + s_idx
                model.train()
                mult = lr_multiplier(s_idx - 1, total_steps=n_updates, warmup=lr_warmup, min_ratio=0.1)
                for g, blr in zip(opt.param_groups, base_lrs):
                    g["lr"] = blr * mult
                acc_loss = 0.0
                for _ in range(grad_accum):
                    if not order:
                        order.extend(rng.permutation(len(enc_tr)).tolist())
                    item = enc_tr[order.pop()]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model.forward_train(
                            item["input_ids"].to(env.dev), item["ev_zero"].to(env.dev),
                            item["decoder_input_ids"].to(env.dev), item["labels"].to(env.dev),
                            item["bnd_targets"].to(env.dev), item["coord_targets"].to(env.dev),
                        )
                        loss = out["loss"] / grad_accum
                    loss.backward()
                    acc_loss += float(loss.item())
                    del out, loss
                trainable = [p for p in model.parameters() if p.requires_grad]
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

                if s_idx == 1 or upd % 25 == 0:
                    vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                    print(f"  [{arm} {phase_name}] upd={upd:3d}/{total_updates} loss={acc_loss:.3f} t={time.time()-t0:.1f}s peak_vram={vram_gb:.2f}GB", flush=True)

                if upd in eval_at:
                    m_tr = eval_tf_digits(model, enc_tr_coding, env.dev, mixed)
                    m_dv = eval_tf_digits(model, enc_dev, env.dev, mixed)
                    sc_dev = m_dv["novel_fe1"] + 0.3 * m_dv["novel_fe2"] - 0.1 * m_dv["gsf_loss"]
                    if sc_dev > best_score:
                        best_score = sc_dev
                        torch.save({"model": {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}, "update": upd}, best_ckpt)
                    extra = ""
                    if "ptr_p0_acc" in m_dv:
                        extra += f" ptr_p0(0/±3/±50)={m_dv['ptr_p0_acc']['0']:.3f}/{m_dv['ptr_p0_acc']['3']:.3f}/{m_dv['ptr_p0_acc']['50']:.3f}"
                    if "attn_bin_p0_acc" in m_dv:
                        extra += f" attn_bin(0/±1/±3)={m_dv['attn_bin_p0_acc']['0']:.3f}/{m_dv['attn_bin_p0_acc']['1']:.3f}/{m_dv['attn_bin_p0_acc']['3']:.3f}"
                    if hasattr(model, "beta_poe"):
                        wv = [round(x, 3) for x in model.w_poe.detach().cpu().tolist()]
                        extra += f" w_poe={wv}"
                    print(
                        f"[{arm} upd={upd:3d} t={time.time()-t0:.0f}s] loss={acc_loss:.3f} | "
                        f"tr fe1={m_tr['novel_fe1']:.4f} fe2={m_tr['novel_fe2']:.4f} nd={m_tr['nondigit_acc']:.3f} | "
                        f"dv fe1={m_dv['novel_fe1']:.4f} fe2={m_dv['novel_fe2']:.4f} gsf={m_dv['gsf_loss']:.3f} bnd_f1={m_dv['bnd_role_f1']:.3f}{extra}",
                        flush=True,
                    )
                    arm_log.append({"update": upd, "phase": phase_name, "train_batch_loss": acc_loss, "train": m_tr, "dev": m_dv})
            del opt

        if warmup_updates > 0:
            run_phase("warmup", True, warmup_updates, 0, lr_warmup=10, eval_at={warmup_updates})
        run_phase("joint", False, joint_updates, warmup_updates, lr_warmup=25, eval_at={100, 200, 300})

        # Evaluate free-running beam-2 on dev24 + empty_ctrl_12 at update 300 & best_dev
        eval_u300 = eval_beam2_subset(model, enc_dev24, empty_ctrl, D, env, rb, er, v2, hooks, mixed_radix=mixed)
        print(f"[{arm} GEN upd=300] dev24={eval_u300['statuses']} empty_fp={eval_u300['empty_ctrl_fp']}/12 "
              f"raw={eval_u300['raw']} v2s={eval_u300['v2s']}", flush=True)

        # Also check best_dev checkpoint if saved before upd=300
        ckpt_loaded = torch.load(best_ckpt, map_location=env.dev)
        if ckpt_loaded["update"] != 300:
            model.load_state_dict(ckpt_loaded["model"], strict=False)
            eval_best = eval_beam2_subset(model, enc_dev24, empty_ctrl, D, env, rb, er, v2, hooks, mixed_radix=mixed)
            print(f"[{arm} GEN best@{ckpt_loaded['update']}] dev24={eval_best['statuses']} empty_fp={eval_best['empty_ctrl_fp']}/12 "
                  f"raw={eval_best['raw']} v2s={eval_best['v2s']}", flush=True)
        else:
            eval_best = eval_u300

        max_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        torch.cuda.reset_peak_memory_stats()
        arm_res = {
            "elapsed_secs": round(time.time() - t0, 1),
            "peak_vram_gb": round(max_vram_gb, 2),
            "best_update": int(ckpt_loaded["update"]),
            "trajectory": arm_log,
            "gen_upd300": eval_u300,
            "gen_best": eval_best,
        }
        arm_json.write_text(json.dumps(arm_res, indent=1) + "\n")
        results["arms"][arm] = arm_res
        del model, env
        torch.cuda.empty_cache()

    (BASE / "gate2a_ablation_summary.json").write_text(json.dumps(results, indent=1) + "\n")
    print("GATE2A_DONE", flush=True)


if __name__ == "__main__":
    main()
