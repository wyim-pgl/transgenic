"""Step 3 Multi-Tier T1-Clean 4-GPU DDP Training of Step25BiPtrModelV2 on DeltaAI."""
from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

OPS_DIR = Path(os.environ.get("STEP3_OPS_DIR", "/work/ops/step3_biptr_v2_20261202"))
sys.path.insert(0, str(OPS_DIR))
sys.path.insert(0, "/work/repo/src")
sys.path.insert(0, "/work/repo")

import step25_v2_biptr_model as M2  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from transgenic.datasets import b6_dataset  # noqa: E402
from transgenic.evidence import b6_context, b6_obs_cache  # noqa: E402
from transgenic.model.modeling_b6 import B6TransgenicForConditionalGeneration, b6_config  # noqa: E402
from transgenic.training import b6_runtime as rt  # noqa: E402

_W_BND_LOG_PRIOR = np.log(np.array(M2.W_BND_WEIGHTS, dtype=np.float32))


def step3_trainable_flag(name: str) -> bool:
    """Full-corpus selective unfreezing: preserve lm_head, layers.0..3, Hyena.0..7, and evidence_proj."""
    if "tx_count_head" in name:
        return False
    if name.startswith("base."):
        if name.startswith("base.transgenic.encoder.hyena."):
            return any(f".layers.{i}." in name for i in (8, 9, 10, 11)) or (".ln_f." in name)
        if name.startswith("base.transgenic.encoder."):
            return False
        if (
            "decoder.embed_tokens" in name
            or "decoder.embed_positions" in name
            or "decoder.layernorm_embedding" in name
        ):
            return False
        if name.startswith("base.lm_head") or name.startswith("base.final_logits_bias"):
            return False
        if "decoder.layers." in name:
            layer_str = name.split("decoder.layers.", 1)[1].split(".", 1)[0]
            try:
                li = int(layer_str)
            except ValueError:
                return False
            if li >= 6:
                return True
            if li >= 4:
                return any(k in name for k in (".encoder_attn.", ".encoder_attn_layer_norm.", ".chain_attn."))
            return False
        # downsample, chain_memory, decoder.layer_norm
        return True
    return True


def build_step3_optimizer(model: M2.Step25BiPtrModelV2):
    for name, p in model.named_parameters():
        p.requires_grad_(step3_trainable_flag(name))

    model.base.transgenic.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    g_enc_d, g_enc_nd = [], []
    g_base_d, g_base_nd = [], []
    g_new_d, g_new_nd = [], []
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
        (g_enc_d, 2.5e-6, 0.01), (g_enc_nd, 2.5e-6, 0.0),
        (g_base_d, 6.0e-6, 0.01), (g_base_nd, 6.0e-6, 0.0),
        (g_new_d, 1.5e-4, 0.01), (g_new_nd, 1.5e-4, 0.0),
    ):
        if params:
            groups.append({"params": params, "lr": lr, "weight_decay": wd})
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)


def lr_mult_cosine(step_idx: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if step_idx < warmup_steps:
        return max(1e-3, float(step_idx + 1) / float(max(1, warmup_steps)))
    prog = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))


def is_denovo_deterministic(rn: int, epoch: int, p_denovo: float, seed: int = 20261203) -> bool:
    digest = hashlib.blake2b(f"{seed}:{epoch}:{rn}".encode(), digest_size=8).digest()
    val = int.from_bytes(digest, "little") / float(1 << 64)
    return val < p_denovo


def load_warm_model(cfg_path: str, e22_path: str, v2_ckpt_path: str, device: torch.device) -> M2.Step25BiPtrModelV2:
    cfg = rt.load_b6_config(cfg_path)
    torch.manual_seed(rt.SEED)
    base_model = B6TransgenicForConditionalGeneration(b6_config(**rt.b6_model_kwargs(cfg)))
    rt.load_weights(base_model, e22_path)
    if hasattr(base_model, "tie_weights"):
        base_model.tie_weights()

    model = M2.Step25BiPtrModelV2(base_model, max_L=129024, zero_init_poe=False)
    ck = torch.load(v2_ckpt_path, map_location="cpu")
    ck_sd = ck["model"]
    m_v2, u_v2 = model.load_state_dict(ck_sd, strict=False)
    if u_v2:
        raise RuntimeError(f"Unexpected keys from step25v2 ckpt: {u_v2[:10]}")
    v2_new_keys = [k for k, _ in model.named_parameters() if not k.startswith("base.")]
    missing_v2_new = [k for k in v2_new_keys if k not in ck_sd]
    if missing_v2_new:
        raise RuntimeError(f"Missing Step25 V2 head keys in {v2_ckpt_path}: {missing_v2_new[:10]}")
    return model.to(device)


def build_epoch_order(train_rns: List[int], epoch: int, world_size: int, grad_accum: int, seed: int = 20261203) -> List[int]:
    rng = np.random.default_rng(seed + epoch)
    perm = rng.permutation(len(train_rns)).tolist()
    order = [int(train_rns[i]) for i in perm]
    unit = world_size * grad_accum
    rem = len(order) % unit
    if rem != 0:
        order.extend(order[: unit - rem])
    return order


def make_step3_inputs(sample: Dict, gff_str: str, eos_id: int, is_dn: bool, device: torch.device):
    collated = b6_dataset.b6_collate_fn_torch([sample])
    if is_dn:
        collated = rt.de_novo_view(collated)
    L = int(collated["input_ids"].shape[1])
    lab_list = sample["labels"].tolist()
    dec_in_list = [eos_id] + lab_list[:-1]

    bnd_t = torch.from_numpy(M2.extract_boundary_targets(gff_str, max_pos=L)).unsqueeze(0)
    seg_t = torch.from_numpy(M2.extract_seg_targets(gff_str, seq_len=L)).unsqueeze(0)
    ct_t = torch.from_numpy(M2.extract_coord_targets(dec_in_list, lab_list, max_pos=L)).unsqueeze(0)
    dec_in_t = torch.tensor([dec_in_list], dtype=torch.long)

    return (
        collated["input_ids"].to(device, non_blocking=True),
        collated["evidence_tracks"].to(device, non_blocking=True),
        dec_in_t.to(device, non_blocking=True),
        collated["labels"].to(device, non_blocking=True),
        bnd_t.to(device, non_blocking=True),
        seg_t.to(device, non_blocking=True),
        ct_t.to(device, non_blocking=True),
        collated["chain_idx"].to(device, non_blocking=True),
        collated["chain_feat"].to(device, non_blocking=True),
        collated["chain_mask"].to(device, non_blocking=True),
    )


@torch.no_grad()
def evaluate_valid_clean(
    raw_model: M2.Step25BiPtrModelV2,
    valid_ds,
    corpus,
    valid_rns: List[int],
    eos_id: int,
    device: torch.device,
    rank: int,
    world_size: int,
    bnd_scale: float = 0.6,
) -> Dict[str, Dict[str, float]]:
    raw_model.eval()
    my_rns = valid_rns[rank::world_size]
    out_modes: Dict[str, Dict[str, float]] = {}

    for mode in ("de_novo", "evidence_on"):
        is_dn = mode == "de_novo"
        # Accumulators: [gsf_sum, n_gsf, seg_sum, n_seg, role_tp, role_pr, role_rf, fe1_hit, fe1_tot, ptr0_hit, ptr0_tot]
        vec = torch.zeros(11, dtype=torch.float64, device=device)
        for rn in my_rns:
            s = valid_ds[(int(rn), 0)]
            gff_str = corpus.row(int(rn))[9]
            if not gff_str:
                continue
            ii, ev, di, lb, bnd_t, seg_t, ct_t, cidx, cft, cmsk = make_step3_inputs(s, gff_str, eos_id, is_dn, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                res = raw_model.forward_train(
                    ii, ev, di, lb, bnd_targets=bnd_t, seg_targets=seg_t, coord_targets=ct_t,
                    chain_idx=cidx, chain_feat=cft, chain_mask=cmsk,
                )
            vec[2] += float(res["loss_seg"].item())
            vec[3] += 1.0
            if gff_str != "<empty>":
                vec[0] += float(res["loss_gsf"].item())
                vec[1] += 1.0
                bl_np = res["feats"]["bnd_logits"][0].float().cpu().numpy()
                bt = bnd_t[0].cpu().numpy()
                bp_cal = (bl_np - bnd_scale * _W_BND_LOG_PRIOR[None, :]).argmax(-1)
                vec[4] += float(((bp_cal == bt) & (bt > 0)).sum())
                vec[5] += float((bp_cal > 0).sum())
                vec[6] += float((bt > 0).sum())

                act, plen, _ = M2.parse_coord_prefixes_batch(di, max_digits=M2.MAX_DIGITS)
                idx_p0 = torch.nonzero((act[0]) & (plen[0] == 0) & (ct_t[0] >= 0), as_tuple=False).squeeze(-1)
                if len(idx_p0) > 0:
                    sc = raw_model.ptr_head.score_batch_item(
                        res["dec_h"][0, idx_p0], res["feats"]["k_bin"][0], res["feats"]["k_fine"][0], res["feats"]["struct_feats"][0]
                    )
                    pred_p = sc.argmax(dim=-1)
                    vec[9] += float((pred_p == ct_t[0, idx_p0]).sum().item())
                    vec[10] += float(len(idx_p0))

                lg = res["logits"][0].float().cpu().numpy()
                raw_lab = lb[0].cpu().tolist()
                seen = set()
                i, n = 0, len(raw_lab)
                while i < n:
                    if raw_lab[i] not in M2.DIG_SET:
                        i += 1
                    else:
                        j = i
                        while j < n and raw_lab[j] in M2.DIG_SET:
                            j += 1
                        num_s = "".join(str(raw_lab[k] - M2.DIG_START) for k in range(i, j))
                        if num_s not in seen:
                            seen.add(num_s)
                            true_d = raw_lab[j - 1] - M2.DIG_START
                            pred_d = int(lg[j - 1, M2.DIG_START:M2.DIG_END + 1].argmax())
                            vec[7] += float(int(pred_d == true_d))
                            vec[8] += 1.0
                        i = j

        if world_size > 1:
            dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        out_modes[mode] = {
            "gsf_loss": float(vec[0] / max(1.0, vec[1])),
            "seg_loss": float(vec[2] / max(1.0, vec[3])),
            "bnd_role_f1_cal": float((2.0 * vec[4]) / max(1.0, vec[5] + vec[6])),
            "novel_fe1": float(vec[7] / max(1.0, vec[8])),
            "ptr_p0_acc_0bp": float(vec[9] / max(1.0, vec[10])),
        }
    return out_modes


def save_atomic_ckpt(
    path: Path,
    raw_model: M2.Step25BiPtrModelV2,
    opt: torch.optim.Optimizer,
    epoch: int,
    step_in_epoch: int,
    global_step: int,
    best_score: float,
    history: List[dict],
    save_full_state: bool = False,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    payload = {
        "model": {k: v.detach().cpu() for k, v in raw_model.named_parameters() if step3_trainable_flag(k)},
        "epoch": epoch,
        "step_in_epoch": step_in_epoch,
        "update": global_step,
        "best_score": best_score,
        "history": history,
    }
    if save_full_state:
        payload["optimizer"] = opt.state_dict()
    torch.save(payload, tmp)
    os.replace(tmp, path)


def run_dry_run(args):
    cfg = rt.load_b6_config(args.config)
    with open(args.bindings) as fh:
        paths = json.load(fh)
    manifest = json.loads(Path(args.manifest).read_text())
    print(f"[DRY-RUN] manifest n_train={manifest['n_train']} by_tier={manifest['train_by_tier']} n_valid={manifest['n_valid_clean']}", flush=True)

    cache = b6_obs_cache.ObsCache(paths["cache"], require_prebuilt=True)
    corpus = b6_context.B6Corpus(paths["corpus"], cache, expected_sha256=None)
    encode_dna = b6_dataset.hyena_char_encoder(cfg["encoder_model"])
    tok_gsf = b6_dataset.gff_label_tokenizer(cfg.get("gff_vocab_version", "v3"))
    from transgenic.model.tokenization_transgenic import GFFTokenizer
    dt = GFFTokenizer(vocab_version=cfg.get("gff_vocab_version", "v3"))
    eos_id = int(dt.vocab["</s>"])

    train_ds = b6_dataset.B6Dataset(corpus, cache, mode="train_track", arm="B6", aug_seed=rt.AUG_SEED,
                                    encode_dna=encode_dna, tokenize_gsf=tok_gsf, training=True)
    valid_ds_lbl = b6_dataset.B6Dataset(corpus, cache, mode="valid_track", arm="B6", aug_seed=rt.AUG_SEED,
                                        encode_dna=encode_dna, tokenize_gsf=tok_gsf, training=True)

    model = load_warm_model(args.config, args.e22_safetensors, args.v2_ckpt, torch.device("cpu"))
    opt = build_step3_optimizer(model)
    n_train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[DRY-RUN] Loaded B6 epoch_22 + Step25v2 checkpoint OK | Trainable params: {n_train_p:,} | opt_groups={len(opt.param_groups)}", flush=True)

    # Check one coding sample from each tier in train_rns (30720, 61440, 129024)
    seen_tiers = {}
    for rn in manifest["train_rns"]:
        row = corpus.row(int(rn))
        gff_str = row[9]
        if not gff_str or gff_str == "<empty>":
            continue
        L = int(row[4]) - int(row[3])
        if L not in seen_tiers:
            s = train_ds[(int(rn), 0)]
            seen_tiers[L] = (rn, gff_str, s)
        if len(seen_tiers) == 3:
            break
    assert len(seen_tiers) == 3, f"Did not see all 3 tiers: {list(seen_tiers)}"
    for L in sorted(seen_tiers):
        rn, gff_str, s = seen_tiers[L]
        t_tup = make_step3_inputs(s, gff_str, eos_id, is_dn=False, device=torch.device("cpu"))
        assert t_tup[0].shape == (1, L) and t_tup[4].shape == (1, L + 1) and t_tup[5].shape == (1, L)
        print(f"[DRY-RUN] Train tier L={L:6d} rn={rn}: input_ids={tuple(t_tup[0].shape)} seg={tuple(t_tup[5].shape)} bnd={tuple(t_tup[4].shape)} OK", flush=True)

    # Check one coding and one <empty> sample in valid_rns via valid_ds_lbl
    got_v_coding = got_v_empty = False
    for rn in manifest["valid_rns"]:
        gff_str = corpus.row(int(rn))[9]
        if gff_str == "<empty>" and not got_v_empty:
            s = valid_ds_lbl[(int(rn), 0)]
            t_tup = make_step3_inputs(s, gff_str, eos_id, is_dn=True, device=torch.device("cpu"))
            print(f"[DRY-RUN] Valid <empty> rn={rn}: input_ids={tuple(t_tup[0].shape)} OK", flush=True)
            got_v_empty = True
        elif gff_str and gff_str != "<empty>" and not got_v_coding:
            s = valid_ds_lbl[(int(rn), 0)]
            t_tup = make_step3_inputs(s, gff_str, eos_id, is_dn=False, device=torch.device("cpu"))
            print(f"[DRY-RUN] Valid coding rn={rn}: input_ids={tuple(t_tup[0].shape)} OK", flush=True)
            got_v_coding = True
        if got_v_coding and got_v_empty:
            break
    assert got_v_coding and got_v_empty, (got_v_coding, got_v_empty)
    print("STEP3_DRY_RUN_PASSED", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/work/repo/configs/b6_400m_win_v3.json")
    ap.add_argument("--bindings", default="/work/b6_prep_20260925/bindings/train_v1.deltaai.json")
    ap.add_argument("--e22-safetensors", default="/work/runs/b6_a2_bridge/B6/epoch_22/model.safetensors")
    ap.add_argument("--v2-ckpt", default=str(OPS_DIR / "step25v2_best_dev.pt"))
    ap.add_argument("--manifest", default=str(OPS_DIR / "step3_t1_clean_indices.json"))
    ap.add_argument("--output-dir", default="/work/runs/step3_biptr_v2_20261202")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=24)
    ap.add_argument("--p-denovo", type=float, default=0.60)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--resume", default="auto")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        run_dry_run(args)
        return

    assert os.environ.get("B6_OBS_CACHE_REQUIRE_PREBUILT") == "1"
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    out_dir = Path(args.output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    cfg = rt.load_b6_config(args.config)
    with open(args.bindings) as fh:
        paths = json.load(fh)
    manifest = json.loads(Path(args.manifest).read_text())
    train_rns = [int(r) for r in manifest["train_rns"]]
    valid_rns = [int(r) for r in manifest["valid_rns"]]

    cache = b6_obs_cache.ObsCache(paths["cache"], require_prebuilt=True)
    corpus = b6_context.B6Corpus(paths["corpus"], cache, expected_sha256=None)
    encode_dna = b6_dataset.hyena_char_encoder(cfg["encoder_model"])
    tok_gsf = b6_dataset.gff_label_tokenizer(cfg.get("gff_vocab_version", "v3"))
    from transgenic.model.tokenization_transgenic import GFFTokenizer
    dt = GFFTokenizer(vocab_version=cfg.get("gff_vocab_version", "v3"))
    eos_id = int(dt.vocab["</s>"])

    train_ds = b6_dataset.B6Dataset(corpus, cache, mode="train_track", arm="B6", aug_seed=rt.AUG_SEED,
                                    encode_dna=encode_dna, tokenize_gsf=tok_gsf, training=True)
    valid_ds_lbl = b6_dataset.B6Dataset(corpus, cache, mode="valid_track", arm="B6", aug_seed=rt.AUG_SEED,
                                        encode_dna=encode_dna, tokenize_gsf=tok_gsf, training=True)

    raw_model = load_warm_model(args.config, args.e22_safetensors, args.v2_ckpt, device)
    opt = build_step3_optimizer(raw_model)
    base_lrs = [g["lr"] for g in opt.param_groups]

    start_epoch = 0
    resume_step = 0
    global_step = 0
    best_score = -1e9
    history: List[dict] = []

    latest_path = out_dir / "latest_state.pt"
    if args.resume == "auto" and latest_path.is_file():
        ck_res = torch.load(latest_path, map_location="cpu")
        raw_model.load_state_dict(ck_res["model"], strict=False)
        if "optimizer" in ck_res:
            opt.load_state_dict(ck_res["optimizer"])
        start_epoch = int(ck_res.get("epoch", 0))
        resume_step = int(ck_res.get("step_in_epoch", 0))
        global_step = int(ck_res.get("update", 0))
        best_score = float(ck_res.get("best_score", -1e9))
        history = list(ck_res.get("history", []))
        if rank == 0:
            print(f"[RESUMED] from latest_state.pt epoch={start_epoch} step={resume_step} update={global_step}", flush=True)

    ddp_model = DDP(raw_model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    # Calculate exact global updates across epochs
    sample_order0 = build_epoch_order(train_rns, 0, world_size, args.grad_accum)
    steps_per_epoch = (len(sample_order0) // world_size) // args.grad_accum
    total_updates = steps_per_epoch * args.epochs
    warmup_steps = max(50, int(0.05 * total_updates))

    stop_requested = [False]

    def _on_term(signum, frame):
        stop_requested[0] = True

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGUSR1, _on_term)

    if rank == 0:
        print(
            f"[Step3 DDP] world={world_size} train_rns={len(train_rns)} valid_rns={len(valid_rns)} "
            f"updates/epoch={steps_per_epoch} total_updates={total_updates} warmup={warmup_steps}",
            flush=True,
        )

    t0 = time.time()
    opt.zero_grad(set_to_none=True)

    for epoch in range(start_epoch, args.epochs):
        order = build_epoch_order(train_rns, epoch, world_size, args.grad_accum)
        my_rns = order[rank::world_size]
        start_idx = resume_step if epoch == start_epoch else 0

        acc_loss = 0.0
        for micro_idx in range(start_idx, len(my_rns)):
            rn = my_rns[micro_idx]
            is_dn = is_denovo_deterministic(rn, epoch, args.p_denovo)
            s = train_ds[(rn, epoch)]
            gff_str = corpus.row(rn)[9]
            ii, ev, di, lb, bnd_t, seg_t, ct_t, cidx, cft, cmsk = make_step3_inputs(s, gff_str, eos_id, is_dn, device)

            is_sync = ((micro_idx + 1) % args.grad_accum == 0)
            ddp_model.train()
            if not is_sync:
                with ddp_model.no_sync():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = ddp_model(ii, ev, di, lb, bnd_targets=bnd_t, seg_targets=seg_t, coord_targets=ct_t,
                                        chain_idx=cidx, chain_feat=cft, chain_mask=cmsk)
                        loss = out["loss"] / args.grad_accum
                    loss.backward()
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = ddp_model(ii, ev, di, lb, bnd_targets=bnd_t, seg_targets=seg_t, coord_targets=ct_t,
                                    chain_idx=cidx, chain_feat=cft, chain_mask=cmsk)
                    loss = out["loss"] / args.grad_accum
                loss.backward()

            acc_loss += float(loss.item())
            del out, loss

            if is_sync:
                mult = lr_mult_cosine(global_step, total_updates, warmup_steps, min_ratio=0.1)
                for g, blr in zip(opt.param_groups, base_lrs):
                    g["lr"] = blr * mult
                trainable = [p for p in raw_model.parameters() if p.requires_grad]
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1

                if rank == 0 and (global_step <= 3 or global_step % 50 == 0):
                    vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    print(
                        f"  [Step3 ep={epoch+1}/{args.epochs} upd={global_step}/{total_updates}] "
                        f"loss={acc_loss:.3f} lr_new={opt.param_groups[-1]['lr']:.2e} "
                        f"t={time.time()-t0:.1f}s peak_vram={vram_gb:.2f}GB",
                        flush=True,
                    )
                acc_loss = 0.0

                if torch.cuda.memory_reserved(device) > 80 * (1024 ** 3):
                    torch.cuda.empty_cache()

                if global_step % args.save_every == 0:
                    dist.barrier()
                    if rank == 0:
                        save_atomic_ckpt(out_dir / f"step_{global_step:05d}.pt", raw_model, opt, epoch, micro_idx + 1, global_step, best_score, history, save_full_state=False)
                        save_atomic_ckpt(latest_path, raw_model, opt, epoch, micro_idx + 1, global_step, best_score, history, save_full_state=True)
                    dist.barrier()

                # Check rank-0 signal consistently across all ranks before deciding to exit
                sig_t = torch.tensor([1 if stop_requested[0] else 0], dtype=torch.int64, device=device)
                dist.all_reduce(sig_t, op=dist.ReduceOp.MAX)
                if int(sig_t.item()) > 0:
                    if rank == 0:
                        save_atomic_ckpt(latest_path, raw_model, opt, epoch, micro_idx + 1, global_step, best_score, history, save_full_state=True)
                        print(f"[SIGTERM/USR1] Saved latest_state.pt cleanly at epoch={epoch} step={micro_idx+1} upd={global_step}", flush=True)
                    dist.barrier()
                    dist.destroy_process_group()
                    return

        # End of epoch evaluation across all 4 ranks
        val_res = evaluate_valid_clean(raw_model, valid_ds_lbl, corpus, valid_rns, eos_id, device, rank, world_size)
        dn = val_res["de_novo"]
        ev_m = val_res["evidence_on"]
        val_score = (
            0.5 * (dn["ptr_p0_acc_0bp"] + ev_m["ptr_p0_acc_0bp"])
            + 0.3 * (dn["bnd_role_f1_cal"] + ev_m["bnd_role_f1_cal"])
            + 0.2 * (dn["novel_fe1"] + ev_m["novel_fe1"])
            - 0.2 * (dn["gsf_loss"] + ev_m["gsf_loss"])
        )
        dist.barrier()
        if rank == 0:
            history.append({"epoch": epoch + 1, "update": global_step, "score": val_score, "de_novo": dn, "evidence_on": ev_m})
            print(
                f"[Step3 EPOCH {epoch+1} upd={global_step}] sc={val_score:.4f} | "
                f"DN(gsf={dn['gsf_loss']:.4f} seg={dn['seg_loss']:.4f} fe1={dn['novel_fe1']:.4f} ptr0={dn['ptr_p0_acc_0bp']:.4f} bnd_cal={dn['bnd_role_f1_cal']:.4f}) | "
                f"EV(gsf={ev_m['gsf_loss']:.4f} seg={ev_m['seg_loss']:.4f} fe1={ev_m['novel_fe1']:.4f} ptr0={ev_m['ptr_p0_acc_0bp']:.4f} bnd_cal={ev_m['bnd_role_f1_cal']:.4f})",
                flush=True,
            )
            save_atomic_ckpt(out_dir / f"epoch_{epoch+1:02d}.pt", raw_model, opt, epoch + 1, 0, global_step, best_score, history, save_full_state=False)
            if val_score > best_score:
                best_score = val_score
                save_atomic_ckpt(out_dir / "best_valid.pt", raw_model, opt, epoch + 1, 0, global_step, best_score, history, save_full_state=False)
            save_atomic_ckpt(latest_path, raw_model, opt, epoch + 1, 0, global_step, best_score, history, save_full_state=True)
            (out_dir / "train_history.json").write_text(json.dumps({"best_score": best_score, "history": history}, indent=1) + "\n")
        dist.barrier()
        resume_step = 0

    if rank == 0:
        (out_dir / "TRAINING_DONE").write_text(json.dumps({"global_step": global_step, "best_score": best_score}) + "\n")
        print(f"STEP3_TRAINING_DONE upd={global_step} best_score={best_score:.4f}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
