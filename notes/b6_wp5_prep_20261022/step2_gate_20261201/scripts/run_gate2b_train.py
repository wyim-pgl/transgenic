"""Gate 2B: 2,400-window (2,160 coding + 240 empty) 9-species de novo fine-tune with dev12 beam-2 selection."""
import argparse
import collections
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/pgl/scratch1/wyim/wp5_decode/a2/run_e12_20261107/audit")
sys.path.insert(0, str(Path(__file__).parent))
import decision_audit_ckpt as A
import step2_coord_model as S2
import run_gate2a_ablation as G2A

BASE = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/step2_gate_20261201")
DATA = BASE / "data"
FROZEN_V2 = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/boundary_refine_20261107/frozen_v2")


def _phase2_trainable_flag(name: str, arm: str) -> bool:
    if "evidence_proj" in name or "chain_" in name or "tx_count_head" in name:
        return False
    if name.startswith("base."):
        if name.startswith("base.transgenic.encoder.hyena."):
            return ("layers.11." in name) or ("ln_f" in name)
        if name.startswith("base.transgenic.encoder."):
            return False
        if name.startswith("base.transgenic.decoder.layers."):
            return ("decoder.layers.10." in name) or ("decoder.layers.11." in name)
        if "decoder.embed_tokens" in name:
            return arm == "A3_mixed_radix_bin_offset"
        if "decoder.embed_positions" in name:
            return False
        return True  # downsample, layernorm_embedding, decoder.layer_norm, lm_head, final_logits_bias
    return True


def build_stage_optimizer(model: S2.Step2CoordModel, freeze_base: bool, arm: str):
    """Phase 1 (freeze_base=True): Step 2 modules only at 6e-4. Phase 2: unfreeze Hyena 11 (1.5e-6) + downsample/decoder 10..11 (3e-6) + Step 2 (3e-4)."""
    for name, p in model.named_parameters():
        if freeze_base:
            p.requires_grad_(not name.startswith("base."))
        else:
            p.requires_grad_(_phase2_trainable_flag(name, arm))

    model.base.transgenic.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    g_enc_d, g_enc_nd = [], []
    g_base_d, g_base_nd = [], []
    g_new_d, g_new_nd = [], []
    new_lr = 6e-4 if freeze_base else 3e-4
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
        (g_enc_d, 1.5e-6, 0.01), (g_enc_nd, 1.5e-6, 0.0),
        (g_base_d, 3e-6, 0.01), (g_base_nd, 3e-6, 0.0),
        (g_new_d, new_lr, 0.01), (g_new_nd, new_lr, 0.0),
    ):
        if params:
            groups.append({"params": params, "lr": lr, "weight_decay": wd})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Gate2B freeze_base={freeze_base}] Trainable params: {n_train:,}", flush=True)
    return opt


def extract_save_state(model: S2.Step2CoordModel, arm: str):
    return {k: v.detach().cpu() for k, v in model.named_parameters() if _phase2_trainable_flag(k, arm)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=S2.STEP2_ARMS)
    ap.add_argument("--warmup-updates", type=int, default=120)
    ap.add_argument("--joint-updates", type=int, default=240)
    ap.add_argument("--grad-accum", type=int, default=16)
    args = ap.parse_args()

    arm = args.arm
    mixed = (arm == "A3_mixed_radix_bin_offset")
    total_updates = args.warmup_updates + args.joint_updates

    rb = G2A.load_mod("refine_boundaries", FROZEN_V2 / "refine_boundaries.py")
    er = G2A.load_mod("eval_refine", FROZEN_V2 / "eval_refine.py")
    v2 = G2A.load_mod("refine_v2", FROZEN_V2 / "refine_v2.py")
    sp = G2A.load_mod("splice_pwm", FROZEN_V2 / "splice_pwm.py")
    hooks = sp.load_hooks(FROZEN_V2 / "v2s_rule.json")

    P = A.import_src()
    D = P.D
    ckdir = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/ckpt_e22/B6")
    H = {l.split("\t")[1]: l.split("\t")[0] for l in open(ckdir / "HASHES.tsv") if l.strip()}
    env = A.Env(P, {"dir": ckdir / "epoch_22", "meta": H["epoch_22/meta.json"],
                    "model": H["epoch_22/model.safetensors"], "comp": H["step_45094/meta.json"]}, "cuda:0")
    env.load_model()
    model = S2.Step2CoordModel(env.model, arm=arm, max_L=30720, zero_init_poe=False).to(env.dev)

    train_rows = [json.loads(l) for l in open(DATA / "train_gate2b_2400.jsonl") if l.strip()]
    dev_rows = [json.loads(l) for l in open(DATA / "dev_valid_48.jsonl") if l.strip()]
    assert len(train_rows) == 2400 and len(dev_rows) == 48

    # Stratified 12-window dev subset + COHORT_E12 12 empty controls for beam-2 checkpoint selection
    by_sp = collections.defaultdict(list)
    for r in dev_rows:
        by_sp[r["species"]].append(r)
    dev12_rows, ptrs = [], {sp_: 0 for sp_ in sorted(by_sp)}
    while len(dev12_rows) < 12:
        for sp_ in sorted(by_sp):
            if len(dev12_rows) >= 12:
                break
            if ptrs[sp_] < len(by_sp[sp_]):
                dev12_rows.append(by_sp[sp_][ptrs[sp_]])
                ptrs[sp_] += 1
    dev12_ids = {r["locus_id"] for r in dev12_rows}

    e12 = A.load_cohort(
        "/home/pgl/scratch1/wyim/wp5_decode/a2/run_e12_20261107/audit/COHORT_E12.json",
        "bd2a64d6b9ab8d4e1137d31068834f42dd78d95e309f56ce053985a700773d98",
    )
    e12_wins, e12_dna, _, _ = A.setup(P, e12)
    empty_ctrl = [{"locus_id": w.locus_id, "sequence": e12_dna[w.locus_id]} for w in e12_wins if w.locus_id.startswith("empty")]

    print("Encoding 2,400 train + 48 dev windows...", flush=True)
    enc_tr = G2A.encode_dataset(train_rows, D, env, env.gff.encode, mixed_radix=mixed)
    enc_dev = G2A.encode_dataset(dev_rows, D, env, env.gff.encode, mixed_radix=mixed)
    enc_dev12 = [x for x in enc_dev if x["row"]["locus_id"] in dev12_ids]

    best_ckpt = BASE / "gate2b_best_dev.pt"
    last_ckpt = BASE / "gate2b_last.pt"
    history = []
    best_score = -1e9
    best_upd = 0
    t0 = time.time()

    m_dv0 = G2A.eval_tf_digits(model, enc_dev, env.dev, mixed)
    print(f"[Gate2B upd=0] dv_fe1={m_dv0['novel_fe1']:.4f} dv_fe2={m_dv0['novel_fe2']:.4f} dv_loss={m_dv0['gsf_loss']:.4f}", flush=True)
    history.append({"update": 0, "phase": "init", "dev": m_dv0})

    def evaluate_and_maybe_save(upd: int, phase: str, train_loss_val: float):
        nonlocal best_score, best_upd
        m_dv = G2A.eval_tf_digits(model, enc_dev, env.dev, mixed)
        g_dv = G2A.eval_beam2_subset(model, enc_dev12, empty_ctrl, D, env, rb, er, v2, hooks, mixed_radix=mixed)
        n_inv = g_dv["statuses"].get("invalid", 0)
        raw_bf1 = g_dv["raw"]["boundary_f1"] or 0.0
        raw_bp = g_dv["raw"]["cds_bp_f1"] or 0.0
        sc = raw_bf1 + 0.5 * raw_bp + 0.25 * m_dv["novel_fe1"] - 0.5 * (n_inv / 12.0) - 0.2 * m_dv["gsf_loss"]
        if sc > best_score:
            best_score = sc
            best_upd = upd
            torch.save({"model": extract_save_state(model, arm), "arm": arm, "update": upd, "score": sc}, best_ckpt)
        extra = ""
        if "ptr_p0_acc" in m_dv:
            extra += f" ptr_p0(0/±3/±50)={m_dv['ptr_p0_acc']['0']:.3f}/{m_dv['ptr_p0_acc']['3']:.3f}/{m_dv['ptr_p0_acc']['50']:.3f}"
        if hasattr(model, "beta_poe"):
            extra += f" w_poe={[round(x, 3) for x in model.w_poe.detach().cpu().tolist()]}"
        print(
            f"[Gate2B DEV upd={upd}] fe1={m_dv['novel_fe1']:.4f} fe2={m_dv['novel_fe2']:.4f} "
            f"nd={m_dv['nondigit_acc']:.4f} gsf={m_dv['gsf_loss']:.4f} bnd_f1={m_dv['bnd_role_f1']:.3f}{extra}\n"
            f"  [GEN dev12] status={g_dv['statuses']} empty_fp={g_dv['empty_ctrl_fp']}/12 "
            f"raw_bf1={raw_bf1:.4f} raw_bp={raw_bp:.4f} raw_iv={g_dv['raw']['interval_f1']:.4f} med={g_dv['raw']['dist_median']} "
            f"v2s_bf1={g_dv['v2s']['boundary_f1']:.4f} sc={sc:.4f} best={best_upd}",
            flush=True,
        )
        history.append({"update": upd, "phase": phase, "train_batch_loss": train_loss_val, "score": sc, "dev": m_dv, "gen_dev12": g_dv})

    rng = np.random.default_rng(20261201)
    order = []

    # Phase 1: Adapter/pointer head warmup (updates 1..warmup_updates)
    if args.warmup_updates > 0:
        opt = build_stage_optimizer(model, freeze_base=True, arm=arm)
        base_lrs = [g["lr"] for g in opt.param_groups]
        opt.zero_grad(set_to_none=True)
        last_acc_loss = 0.0
        for upd in range(1, args.warmup_updates + 1):
            model.train()
            mult = min(1.0, float(upd) / 15.0)
            for g, blr in zip(opt.param_groups, base_lrs):
                g["lr"] = blr * mult
            acc_loss = 0.0
            for _ in range(args.grad_accum):
                if not order:
                    order.extend(rng.permutation(len(enc_tr)).tolist())
                item = enc_tr[order.pop()]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model.forward_train(
                        item["input_ids"].to(env.dev), item["ev_zero"].to(env.dev),
                        item["decoder_input_ids"].to(env.dev), item["labels"].to(env.dev),
                        item["bnd_targets"].to(env.dev), item["coord_targets"].to(env.dev),
                    )
                    loss = out["loss"] / args.grad_accum
                loss.backward()
                acc_loss += float(loss.item())
                del out, loss
            trainable = [p for p in model.parameters() if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            last_acc_loss = acc_loss
            if upd in (1, 30, 60, 90, args.warmup_updates):
                vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                print(f"  [Gate2B warmup {upd}/{args.warmup_updates}] loss={acc_loss:.3f} t={time.time()-t0:.1f}s vram={vram_gb:.2f}GB", flush=True)
        evaluate_and_maybe_save(args.warmup_updates, "warmup", last_acc_loss)
        del opt

    # Phase 2: Joint fine-tuning (updates warmup_updates+1 .. total_updates)
    opt = build_stage_optimizer(model, freeze_base=False, arm=arm)
    base_lrs = [g["lr"] for g in opt.param_groups]
    opt.zero_grad(set_to_none=True)
    eval_points = {args.warmup_updates + k for k in (60, 120, 180, args.joint_updates)}

    for step_j in range(1, args.joint_updates + 1):
        upd = args.warmup_updates + step_j
        model.train()
        mult = G2A.lr_multiplier(step_j - 1, total_steps=args.joint_updates, warmup=20, min_ratio=0.1)
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * mult
        acc_loss = 0.0
        for _ in range(args.grad_accum):
            if not order:
                order.extend(rng.permutation(len(enc_tr)).tolist())
            item = enc_tr[order.pop()]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.forward_train(
                    item["input_ids"].to(env.dev), item["ev_zero"].to(env.dev),
                    item["decoder_input_ids"].to(env.dev), item["labels"].to(env.dev),
                    item["bnd_targets"].to(env.dev), item["coord_targets"].to(env.dev),
                )
                loss = out["loss"] / args.grad_accum
            loss.backward()
            acc_loss += float(loss.item())
            del out, loss
        trainable = [p for p in model.parameters() if p.requires_grad]
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

        if step_j == 1 or step_j % 30 == 0 or upd in eval_points:
            vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(f"  [Gate2B joint upd={upd}/{total_updates}] loss={acc_loss:.3f} t={time.time()-t0:.1f}s vram={vram_gb:.2f}GB", flush=True)

        if upd in eval_points:
            evaluate_and_maybe_save(upd, "joint", acc_loss)

    torch.save({"model": extract_save_state(model, arm), "arm": arm, "update": total_updates}, last_ckpt)
    summary = {
        "schema": "step2_gate2b_train_v1",
        "arm": arm,
        "total_updates": total_updates,
        "best_update": best_upd,
        "best_score": best_score,
        "elapsed_secs": round(time.time() - t0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
        "history": history,
    }
    (BASE / "gate2b_train_history.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("GATE2B_TRAIN_DONE", json.dumps({"arm": arm, "best_upd": best_upd, "best_score": best_score}), flush=True)


if __name__ == "__main__":
    main()
