"""Track B dense-head retraining losses, selective Hyena unfreezing/checkpointing, and metrics."""
from __future__ import annotations

import dataclasses
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt_utils

# Base Step25v2 weights reproduced here so pure unit tests stay decoupled from cluster paths.
BASE_BND_WEIGHTS: Tuple[float, ...] = (0.05, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0)
BASE_SEG_WEIGHTS: Tuple[float, ...] = (0.25, 1.0, 1.0, 0.75, 0.75, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5)

ROLE_STOP_POS = 2
ROLE_STOP_NEG = 6


@dataclasses.dataclass
class TrackBLossConfig:
    """Loss weights and hard-negative mining knobs for Track B dense-head retraining."""

    bnd_loss_weight: float = 1.5
    seg_loss_weight: float = 1.5
    gsf_loss_weight: float = 0.5
    ptr_loss_weight: float = 0.5
    bnd_focal_gamma: float = 1.5
    seg_focal_gamma: float = 1.5
    bnd_bg_ohem_per_kb: float = 8.0
    bnd_bg_ohem_mult: float = 4.0
    seg_bg_ohem_per_kb: float = 16.0
    seg_bg_ohem_mult: float = 3.0
    seg_ig_weight: float = 0.45
    bnd_stop_weight_mult: float = 1.25


def build_trackb_class_weights(
    cfg: TrackBLossConfig,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(bnd_weights[11], seg_weights[11])` incorporating IG and stop-codon emphases."""
    wb = list(BASE_BND_WEIGHTS)
    wb[ROLE_STOP_POS] *= float(cfg.bnd_stop_weight_mult)
    wb[ROLE_STOP_NEG] *= float(cfg.bnd_stop_weight_mult)
    ws = list(BASE_SEG_WEIGHTS)
    ws[0] = float(cfg.seg_ig_weight)
    return (
        torch.tensor(wb, dtype=dtype, device=device),
        torch.tensor(ws, dtype=dtype, device=device),
    )


def focal_ohem_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_weights: torch.Tensor,
    focal_gamma: float = 1.5,
    bg_ohem_topk: int = 0,
    bg_ohem_mult: float = 1.0,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Weighted focal cross-entropy with optional top-k hard-negative boost on background class 0."""
    flat_logits = logits.reshape(-1, logits.shape[-1]).float()
    flat_tgt = targets.reshape(-1).to(flat_logits.device)
    valid = flat_tgt != ignore_index
    if not bool(valid.any()):
        return flat_logits.new_zeros((), dtype=torch.float32)

    v_logits = flat_logits[valid]
    v_tgt = flat_tgt[valid]
    log_p = F.log_softmax(v_logits, dim=-1)
    ce = -log_p.gather(-1, v_tgt[:, None]).squeeze(-1)

    pt = torch.exp(-ce.detach()).clamp(1e-6, 1.0)
    mod = (1.0 - pt).pow(float(focal_gamma)) if focal_gamma > 0.0 else torch.ones_like(pt)

    cw = class_weights.to(device=v_logits.device, dtype=torch.float32)
    w = cw[v_tgt].clone()

    if bg_ohem_topk > 0 and bg_ohem_mult > 1.0:
        bg_mask = v_tgt == 0
        n_bg = int(bg_mask.sum().item())
        if n_bg > 0:
            bg_idx = torch.nonzero(bg_mask, as_tuple=False).squeeze(-1)
            k = min(int(bg_ohem_topk), n_bg)
            # 1 - p_0 == sum_{c>0} p_c ranks background positions where false genic signal intrudes.
            hardness = 1.0 - pt[bg_idx]
            _, top_rel = torch.topk(hardness, k=k, sorted=False)
            w[bg_idx[top_rel]] *= float(bg_ohem_mult)

    return (w * mod * ce).sum() / w.sum().clamp_min(1e-6)


def compute_trackb_dense_losses(
    bnd_logits: torch.Tensor,
    seg_logits: torch.Tensor,
    bnd_targets: Optional[torch.Tensor],
    seg_targets: Optional[torch.Tensor],
    cfg: TrackBLossConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute focal+OHEM dense boundary and segmentation losses scaled to sequence length L."""
    L = int(seg_logits.shape[1])
    w_bnd, w_seg = build_trackb_class_weights(cfg, device=seg_logits.device, dtype=torch.float32)
    loss_bnd = seg_logits.new_zeros((), dtype=torch.float32)
    loss_seg = seg_logits.new_zeros((), dtype=torch.float32)

    if bnd_targets is not None:
        k_bnd = int(round(max(0.0, cfg.bnd_bg_ohem_per_kb) * float(L) / 1000.0)) * int(seg_logits.shape[0])
        loss_bnd = focal_ohem_cross_entropy(
            bnd_logits[:, : L + 1, :],
            bnd_targets[:, : L + 1],
            w_bnd,
            focal_gamma=cfg.bnd_focal_gamma,
            bg_ohem_topk=k_bnd,
            bg_ohem_mult=cfg.bnd_bg_ohem_mult,
        )

    if seg_targets is not None:
        k_seg = int(round(max(0.0, cfg.seg_bg_ohem_per_kb) * float(L) / 1000.0)) * int(seg_logits.shape[0])
        loss_seg = focal_ohem_cross_entropy(
            seg_logits[:, :L, :],
            seg_targets[:, :L],
            w_seg,
            focal_gamma=cfg.seg_focal_gamma,
            bg_ohem_topk=k_seg,
            bg_ohem_mult=cfg.seg_bg_ohem_mult,
        )
    return loss_bnd, loss_seg


def trackb_trainable_flag(
    name: str,
    hyena_unfreeze_from: int = 4,
    unfreeze_evidence_proj: bool = True,
    freeze_decoder: bool = False,
) -> bool:
    """Selective parameter mask for Track B: dense heads, evidence_proj, deeper Hyena, upper decoder."""
    if "tx_count_head" in name:
        return False
    if name.startswith("base."):
        if name.startswith("base.transgenic.encoder.hyena."):
            if hyena_unfreeze_from >= 12:
                return False
            if ".ln_f." in name:
                return True
            if ".layers." in name:
                tail = name.split(".layers.", 1)[1].split(".", 1)[0]
                try:
                    return int(tail) >= int(hyena_unfreeze_from)
                except ValueError:
                    return False
            return False
        if name.startswith("base.transgenic.encoder.evidence_proj."):
            return bool(unfreeze_evidence_proj)
        if name.startswith("base.transgenic.encoder."):
            return False
        if freeze_decoder:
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
        return True
    return True


def _find_hyena_backbone(model: nn.Module) -> Optional[nn.Module]:
    cur = getattr(model, "core", model)
    base = getattr(cur, "base", cur)
    tg = getattr(base, "transgenic", None)
    enc = getattr(tg, "encoder", None) if tg is not None else None
    hyena = getattr(enc, "hyena", None) if enc is not None else None
    if hyena is None:
        return None
    return getattr(hyena, "backbone", hyena)


def enable_hyena_selective_grad_ckpt(model: nn.Module) -> int:
    """Checkpoint only Hyena blocks that require grad or receive grad-carrying activations."""
    backbone = _find_hyena_backbone(model)
    if backbone is None or not hasattr(backbone, "layers"):
        return 0

    n_trainable = sum(
        1 for blk in backbone.layers if any(p.requires_grad for p in blk.parameters())
    )
    if n_trainable == 0:
        backbone.gradient_checkpointing = False
        return 0

    def _selective_ckpt(fn, hidden_states, *args, **kwargs):
        mod = getattr(fn, "__self__", None)
        mod_trainable = mod is not None and any(p.requires_grad for p in mod.parameters())
        if not mod_trainable and not getattr(hidden_states, "requires_grad", False):
            return fn(hidden_states, *args, **kwargs)
        return ckpt_utils.checkpoint(fn, hidden_states, *args, use_reentrant=False, **kwargs)

    backbone.gradient_checkpointing = True
    backbone._gradient_checkpointing_func = _selective_ckpt
    return n_trainable


def build_weighted_epoch_order(
    train_rns: Sequence[int],
    rns_to_len: Mapping[int, int],
    epoch: int,
    world_size: int,
    grad_accum: int,
    tier_weights: Optional[Mapping[int, int]] = None,
    seed: int = 20261209,
) -> List[int]:
    """Build deterministically shuffled epoch sample list with per-tier integer replication."""
    weights = dict(tier_weights) if tier_weights is not None else {30720: 1, 61440: 1, 129024: 2}
    expanded: List[int] = []
    for rn in train_rns:
        rn_i = int(rn)
        w = max(1, int(weights.get(int(rns_to_len[rn_i]), 1)))
        expanded.extend([rn_i] * w)

    rng = np.random.default_rng(int(seed) + int(epoch))
    perm = rng.permutation(len(expanded)).tolist()
    order = [expanded[i] for i in perm]
    unit = max(1, int(world_size) * int(grad_accum))
    rem = len(order) % unit
    if rem != 0:
        order.extend(order[: unit - rem])
    return order


def compute_trackb_val_score(
    dn_metrics: Mapping[str, float],
    ev_metrics: Mapping[str, float],
    dn_weight: float = 0.55,
) -> float:
    """Compute dense-first validation selection score prioritizing DAG boundary/seg fidelity."""
    w_ev = 1.0 - float(dn_weight)

    def _mode_sc(m: Mapping[str, float]) -> float:
        return (
            0.40 * float(m["bnd_role_f1_cal"])
            + 0.35 * float(m["seg_cds_f1"])
            + 0.15 * float(m["ptr_p0_acc_0bp"])
            + 0.10 * float(m["novel_fe1"])
            - 0.15 * float(m["seg_loss"])
            - 0.05 * float(m["gsf_loss"])
        )

    return float(dn_weight) * _mode_sc(dn_metrics) + w_ev * _mode_sc(ev_metrics)
