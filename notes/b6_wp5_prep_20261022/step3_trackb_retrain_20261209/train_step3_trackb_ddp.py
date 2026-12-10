"""Step 3 Track B Dense-Head DDP Retraining of Step25BiPtrModelV2.

Addresses #73 (de_novo short/single-exon, 10+ exon, and 129k boundary/seg deficits) and #74
(frozen evidence_proj + under-weighted intergenic class 0) by combining:
  - Focal + top-k hard-negative background OHEM on 1-bp bnd_logits and seg_logits
  - Unfreezing evidence_proj + deeper Hyena layers (layers.4..11 on 80GB; 10..11 on 48GB)
  - Selective Hyena gradient checkpointing (only trainable/active blocks)
  - 129k tier upweighting and dense-first checkpoint selection (bnd_role_f1_cal + seg_cds_f1)
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

HERE = Path(__file__).resolve().parent
STEP3_OPS_DIR = Path(os.environ.get("STEP3_OPS_DIR", str(HERE.parent / "step3_dtai_20261202")))
STEP25_OPS_DIR = Path(os.environ.get("STEP25_OPS_DIR", str(HERE.parent / "step25_gate_20261202" / "scripts")))
REPO_DIR = Path(os.environ.get("STEP3_REPO_DIR", str(HERE.parents[2])))

for p in (HERE, STEP3_OPS_DIR, STEP25_OPS_DIR, REPO_DIR / "src", REPO_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import trackb_retrain_loss as TR  # noqa: E402

try:
    import step25_v2_biptr_model as M2  # noqa: E402
    from transgenic.model.modeling_b6 import B6TransgenicForConditionalGeneration, b6_config  # noqa: E402
    from transgenic.training import b6_runtime as rt  # noqa: E402
except ImportError:  # Allows pure unit tests without full Step3 cluster dependencies.
    M2 = None
    B6TransgenicForConditionalGeneration = b6_config = rt = None

# Lazy-loaded for DDP training/--dry-run so pyarrow-free eval/smoke envs can import TrackBRetrainWrapper.
S3 = b6_dataset = b6_context = b6_obs_cache = None


def _require_train_runtime() -> None:
    global S3, b6_dataset, b6_context, b6_obs_cache
    if S3 is None:
        import train_step3_ddp as _s3  # noqa: E402
        from transgenic.datasets import b6_dataset as _b6d  # noqa: E402
        from transgenic.evidence import b6_context as _b6c, b6_obs_cache as _b6o  # noqa: E402

        S3, b6_dataset, b6_context, b6_obs_cache = _s3, _b6d, _b6c, _b6o


def load_warm_model(cfg_path: str, e22_path: str, v2_ckpt_path: str, device: torch.device):
    """Load B6 Epoch-22 base model and overlay Step 2.5v2 / Epoch-4 / Track-B parameter deltas."""
    if M2 is None or rt is None:
        raise ImportError("step25_v2_biptr_model and transgenic.training.b6_runtime are required")
    cfg = rt.load_b6_config(cfg_path)
    torch.manual_seed(rt.SEED)
    base_model = B6TransgenicForConditionalGeneration(b6_config(**rt.b6_model_kwargs(cfg)))
    rt.load_weights(base_model, e22_path)
    if hasattr(base_model, "tie_weights"):
        base_model.tie_weights()

    model = M2.Step25BiPtrModelV2(base_model, max_L=129024, zero_init_poe=False)
    ck_sd = torch.load(v2_ckpt_path, map_location="cpu")["model"]
    _, u_v2 = model.load_state_dict(ck_sd, strict=False)
    if u_v2:
        raise RuntimeError(f"Unexpected keys from warm ckpt {v2_ckpt_path}: {u_v2[:10]}")
    v2_new_keys = [k for k, _ in model.named_parameters() if not k.startswith("base.")]
    missing_v2_new = [k for k in v2_new_keys if k not in ck_sd]
    if missing_v2_new:
        raise RuntimeError(f"Missing Step25 V2 head keys in {v2_ckpt_path}: {missing_v2_new[:10]}")
    model._trackb_warm_ckpt_keys = set(ck_sd.keys())
    return model.to(device)

SEG_CDS_IDX = (5, 6, 7, 8, 9, 10)
_LOG_W_BND = np.log(np.array(TR.BASE_BND_WEIGHTS, dtype=np.float32))
_LOG_W_SEG = np.log(np.array(TR.BASE_SEG_WEIGHTS, dtype=np.float32))


class TrackBRetrainWrapper(nn.Module):
    """Wraps Step25BiPtrModelV2 with focal+OHEM dense losses without modifying frozen scripts."""

    def __init__(
        self,
        core: nn.Module,
        loss_cfg: TR.TrackBLossConfig,
        gsf_loss_fn: Optional[Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]] = None,
    ):
        super().__init__()
        self.core = core
        self.loss_cfg = loss_cfg
        self._gsf_loss_fn = gsf_loss_fn

    def _compute_gsf_loss(self, lm_logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if self._gsf_loss_fn is not None:
            return self._gsf_loss_fn(lm_logits, labels, int(self.core.vocab_size))
        from transgenic.model.modeling_b6 import b5_gsf_loss

        return b5_gsf_loss(lm_logits, labels, self.core.vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        evidence_tracks: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        labels: torch.Tensor,
        bnd_targets: Optional[torch.Tensor] = None,
        seg_targets: Optional[torch.Tensor] = None,
        coord_targets: Optional[torch.Tensor] = None,
        chain_idx: Optional[torch.Tensor] = None,
        chain_feat: Optional[torch.Tensor] = None,
        chain_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        B, L = input_ids.shape
        feats = self.core.encode_features(
            input_ids,
            evidence_tracks,
            chain_idx=chain_idx,
            chain_feat=chain_feat,
            chain_mask=chain_mask,
        )
        loss_bnd, loss_seg = TR.compute_trackb_dense_losses(
            feats["bnd_logits"], feats["seg_logits"], bnd_targets, seg_targets, self.loss_cfg
        )

        need_dec = (self.loss_cfg.gsf_loss_weight > 0.0) or (self.loss_cfg.ptr_loss_weight > 0.0) or (not self.training)
        loss_ptr = feats["m_enriched"].new_zeros((), dtype=torch.float32)
        loss_gsf = feats["m_enriched"].new_zeros((), dtype=torch.float32)
        lm_logits = None
        dec_h = None

        if need_dec and M2 is not None:
            dec_out = self.core._run_decoder(decoder_input_ids, feats, past_key_values=None, use_cache=False)
            dec_h = dec_out.last_hidden_state
            lm_logits = (self.core.base.lm_head(dec_h) + self.core.base.final_logits_bias).float()

            active, plen, pval = M2.parse_coord_prefixes_batch(decoder_input_ids, max_digits=M2.MAX_DIGITS)
            ptr_losses: List[torch.Tensor] = []
            w_poe = self.core.w_poe
            chunk_m = 64 if L > 65536 else 256
            do_poe = float(w_poe.max().detach()) > 1e-6

            for b in range(B):
                act_b = active[b]
                if not act_b.any():
                    continue
                act_idx = torch.nonzero(act_b, as_tuple=False).squeeze(-1)
                k_bin_b, k_fine_b, struct_b = feats["k_bin"][b], feats["k_fine"][b], feats["struct_feats"][b]
                for s0 in range(0, len(act_idx), chunk_m):
                    sub_idx = act_idx[s0 : s0 + chunk_m]
                    sc_sub = self.core.ptr_head.score_batch_item(dec_h[b, sub_idx], k_bin_b, k_fine_b, struct_b)
                    if coord_targets is not None:
                        ct_sub = coord_targets[b, sub_idx]
                        valid_ct = ct_sub >= 0
                        if valid_ct.any():
                            ptr_losses.append(F.cross_entropy(sc_sub[valid_ct], ct_sub[valid_ct]))
                    if do_poe:
                        lp_act, has_act = self.core.marg.marginalize(sc_sub, plen[b, sub_idx], pval[b, sub_idx])
                        lm_logits[b, sub_idx] = M2.fuse_poe_logits(
                            lm_logits[b, sub_idx], lp_act, has_act, plen[b, sub_idx], w_poe
                        )
            if ptr_losses:
                loss_ptr = torch.stack(ptr_losses).mean()
            if self.loss_cfg.gsf_loss_weight > 0.0 or not self.training:
                loss_gsf = self._compute_gsf_loss(lm_logits, labels)

        total_loss = (
            float(self.loss_cfg.bnd_loss_weight) * loss_bnd
            + float(self.loss_cfg.seg_loss_weight) * loss_seg
            + float(self.loss_cfg.ptr_loss_weight) * loss_ptr
            + float(self.loss_cfg.gsf_loss_weight) * loss_gsf
        )
        if self.training:
            # Touch every trainable parameter so DDP find_unused_parameters=False handles <empty>/de_novo safely.
            touch_terms = [p.reshape(-1)[0].float() for p in self.core.parameters() if p.requires_grad]
            if touch_terms:
                total_loss = total_loss + 0.0 * torch.stack(touch_terms).sum()

        out: Dict[str, object] = {
            "loss": total_loss,
            "loss_gsf": loss_gsf.detach(),
            "loss_bnd": loss_bnd.detach(),
            "loss_ptr": loss_ptr.detach(),
            "loss_seg": loss_seg.detach(),
            "feats": feats,
        }
        if lm_logits is not None:
            out["logits"] = lm_logits
        if not self.training and dec_h is not None:
            out["dec_h"] = dec_h.detach()
        return out


def build_trackb_optimizer(
    raw_core: nn.Module,
    hyena_unfreeze_from: int = 4,
    unfreeze_evidence_proj: bool = True,
    freeze_decoder: bool = False,
    hyena_lr: float = 2.5e-6,
    ev_proj_lr: float = 1.5e-5,
    dec_lr: float = 4.0e-6,
    head_lr: float = 1.0e-4,
) -> Tuple[torch.optim.Optimizer, int]:
    """Configure Track B trainable mask, selective Hyena/decoder checkpointing, and AdamW groups."""
    for name, p in raw_core.named_parameters():
        p.requires_grad_(
            TR.trackb_trainable_flag(
                name,
                hyena_unfreeze_from=hyena_unfreeze_from,
                unfreeze_evidence_proj=unfreeze_evidence_proj,
                freeze_decoder=freeze_decoder,
            )
        )

    if not freeze_decoder and hasattr(raw_core, "base") and hasattr(raw_core.base, "transgenic"):
        dec = getattr(raw_core.base.transgenic, "decoder", None)
        if dec is not None and hasattr(dec, "gradient_checkpointing_enable"):
            dec.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    n_ckpt_hyena = TR.enable_hyena_selective_grad_ckpt(raw_core)

    buckets: Dict[str, List[nn.Parameter]] = {
        k: [] for k in ("hy_d", "hy_nd", "ev_d", "ev_nd", "dec_d", "dec_nd", "hd_d", "hd_nd")
    }
    for name, p in raw_core.named_parameters():
        if not p.requires_grad:
            continue
        is_nd = (p.ndim <= 1) or name.endswith(".bias") or ("norm" in name.lower()) or ("alpha" in name) or ("beta" in name)
        if name.startswith("base.transgenic.encoder.hyena."):
            buckets["hy_nd" if is_nd else "hy_d"].append(p)
        elif name.startswith("base.transgenic.encoder.evidence_proj."):
            buckets["ev_nd" if is_nd else "ev_d"].append(p)
        elif name.startswith("base."):
            buckets["dec_nd" if is_nd else "dec_d"].append(p)
        else:
            buckets["hd_nd" if is_nd else "hd_d"].append(p)

    groups = []
    for key, lr, wd in (
        ("hy_d", hyena_lr, 0.01),
        ("hy_nd", hyena_lr, 0.0),
        ("ev_d", ev_proj_lr, 0.01),
        ("ev_nd", ev_proj_lr, 0.0),
        ("dec_d", dec_lr, 0.01),
        ("dec_nd", dec_lr, 0.0),
        ("hd_d", head_lr, 0.01),
        ("hd_nd", head_lr, 0.0),
    ):
        if buckets[key]:
            groups.append({"params": buckets[key], "lr": float(lr), "weight_decay": wd, "role": key})
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8), n_ckpt_hyena


def load_resume_state(
    latest_path: Path,
    raw_core: nn.Module,
    opt: torch.optim.Optimizer,
    args: argparse.Namespace,
) -> Tuple[int, int, int, float, List[dict]]:
    """Restore model, optimizer, and step counters from `latest_state.pt` after flag parity checks."""
    ck_res = torch.load(latest_path, map_location="cpu")
    prev_args = ck_res.get("trackb_args") or {}
    for flag in ("hyena_unfreeze_from", "unfreeze_evidence_proj", "freeze_decoder"):
        if flag in prev_args and prev_args[flag] != getattr(args, flag):
            raise ValueError(
                f"Cannot --resume from {latest_path}: {flag}={prev_args[flag]!r} != current {getattr(args, flag)!r}"
            )
    _, unexp = raw_core.load_state_dict(ck_res["model"], strict=False)
    if unexp:
        raise RuntimeError(f"Unexpected keys in resume checkpoint {latest_path}: {unexp[:10]}")
    if "optimizer" in ck_res:
        opt.load_state_dict(ck_res["optimizer"])
    return (
        int(ck_res.get("epoch", 0)),
        int(ck_res.get("step_in_epoch", 0)),
        int(ck_res.get("update", 0)),
        float(ck_res.get("best_score", -1e9)),
        list(ck_res.get("history", [])),
    )


def prepare_done_marker(
    out_dir: Path,
    start_epoch: int,
    target_epochs: int,
    global_step: int,
    best_score: float,
) -> bool:
    """Clear stale `TRAINING_DONE` when more epochs remain; return True if target epochs already complete."""
    done_path = out_dir / "TRAINING_DONE"
    if start_epoch >= target_epochs:
        if not done_path.is_file():
            done_path.write_text(json.dumps({"global_step": global_step, "best_score": best_score}) + "\n")
        return True
    done_path.unlink(missing_ok=True)
    return False


def save_trackb_ckpt(
    path: Path,
    raw_core: nn.Module,
    opt: torch.optim.Optimizer,
    epoch: int,
    step_in_epoch: int,
    global_step: int,
    best_score: float,
    history: List[dict],
    loss_cfg: TR.TrackBLossConfig,
    train_args: Mapping[str, object],
    save_full_state: bool = False,
    warm_ckpt_keys: Optional[Iterable[str]] = None,
) -> None:
    """Save standalone Step25BiPtrModelV2 delta (Track B trainable + warm Ep4 keys) atomically."""
    keep_keys = (
        set(warm_ckpt_keys)
        if warm_ckpt_keys is not None
        else set(getattr(raw_core, "_trackb_warm_ckpt_keys", ()))
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    payload: Dict[str, object] = {
        "model": {
            k: v.detach().cpu()
            for k, v in raw_core.named_parameters()
            if (v.requires_grad or k in keep_keys)
        },
        "epoch": epoch,
        "step_in_epoch": step_in_epoch,
        "update": global_step,
        "best_score": best_score,
        "history": history,
        "trackb_loss_cfg": dataclasses.asdict(loss_cfg),
        "trackb_args": dict(train_args),
    }
    if save_full_state:
        payload["optimizer"] = opt.state_dict()
    torch.save(payload, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate_trackb_valid_clean(
    wrapper: TrackBRetrainWrapper,
    valid_ds,
    corpus,
    valid_rns: List[int],
    eos_id: int,
    device: torch.device,
    rank: int,
    world_size: int,
    bnd_scale: float = 0.6,
    seg_scale: float = 0.5,
) -> Dict[str, Dict[str, float]]:
    """Evaluate coding + empty clean validation windows with Track B dense CDS/IG/boundary metrics."""
    wrapper.eval()
    raw_core = wrapper.core
    my_rns = valid_rns[rank::world_size]
    out_modes: Dict[str, Dict[str, float]] = {}

    for mode in ("de_novo", "evidence_on"):
        is_dn = mode == "de_novo"
        # [0:gsf_s, 1:n_gsf, 2:seg_s, 3:n_seg, 4:bnd_l_s, 5:role_tp, 6:role_pr, 7:role_rf,
        #  8:fe1_hit, 9:fe1_tot, 10:ptr0_hit, 11:ptr0_tot, 12:cds_tp, 13:cds_fp, 14:cds_fn,
        #  15:emp_ig_hit, 16:emp_tot]
        vec = torch.zeros(17, dtype=torch.float64, device=device)
        for rn in my_rns:
            s = valid_ds[(int(rn), 0)]
            gff_str = corpus.row(int(rn))[9]
            if not gff_str:
                continue
            ii, ev, di, lb, bnd_t, seg_t, ct_t, cidx, cft, cmsk = S3.make_step3_inputs(s, gff_str, eos_id, is_dn, device)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                res = wrapper(
                    ii, ev, di, lb, bnd_targets=bnd_t, seg_targets=seg_t, coord_targets=ct_t,
                    chain_idx=cidx, chain_feat=cft, chain_mask=cmsk,
                )
            vec[2] += float(res["loss_seg"].item())
            vec[3] += 1.0
            vec[4] += float(res["loss_bnd"].item())

            sl_np = res["feats"]["seg_logits"][0].float().cpu().numpy()
            sp_cal = (sl_np - seg_scale * _LOG_W_SEG[None, :]).argmax(-1)
            st_np = seg_t[0].cpu().numpy()
            valid_seg = st_np >= 0
            pred_cds = np.isin(sp_cal, SEG_CDS_IDX) & valid_seg
            ref_cds = np.isin(st_np, SEG_CDS_IDX) & valid_seg
            vec[12] += float(np.sum(pred_cds & ref_cds))
            vec[13] += float(np.sum(pred_cds & (~ref_cds)))
            vec[14] += float(np.sum((~pred_cds) & ref_cds))

            if gff_str == "<empty>":
                vec[15] += float(np.sum((sp_cal == 0) & valid_seg))
                vec[16] += float(np.sum(valid_seg))
            else:
                vec[0] += float(res["loss_gsf"].item())
                vec[1] += 1.0
                bl_np = res["feats"]["bnd_logits"][0].float().cpu().numpy()
                bt = bnd_t[0].cpu().numpy()
                bp_cal = (bl_np - bnd_scale * _LOG_W_BND[None, :]).argmax(-1)
                vec[5] += float(((bp_cal == bt) & (bt > 0)).sum())
                vec[6] += float((bp_cal > 0).sum())
                vec[7] += float((bt > 0).sum())

                act, plen, _ = M2.parse_coord_prefixes_batch(di, max_digits=M2.MAX_DIGITS)
                idx_p0 = torch.nonzero((act[0]) & (plen[0] == 0) & (ct_t[0] >= 0), as_tuple=False).squeeze(-1)
                if len(idx_p0) > 0 and "dec_h" in res:
                    sc = raw_core.ptr_head.score_batch_item(
                        res["dec_h"][0, idx_p0], res["feats"]["k_bin"][0], res["feats"]["k_fine"][0], res["feats"]["struct_feats"][0]
                    )
                    vec[10] += float((sc.argmax(dim=-1) == ct_t[0, idx_p0]).sum().item())
                    vec[11] += float(len(idx_p0))

                if "logits" in res:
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
                                pred_d = int(lg[j - 1, M2.DIG_START : M2.DIG_END + 1].argmax())
                                vec[8] += float(int(pred_d == true_d))
                                vec[9] += 1.0
                            i = j

        if world_size > 1:
            dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        out_modes[mode] = {
            "gsf_loss": float(vec[0] / max(1.0, vec[1])),
            "seg_loss": float(vec[2] / max(1.0, vec[3])),
            "bnd_loss": float(vec[4] / max(1.0, vec[3])),
            "bnd_role_f1_cal": float((2.0 * vec[5]) / max(1.0, vec[6] + vec[7])),
            "novel_fe1": float(vec[8] / max(1.0, vec[9])),
            "ptr_p0_acc_0bp": float(vec[10] / max(1.0, vec[11])),
            "seg_cds_f1": float((2.0 * vec[12]) / max(1.0, 2.0 * vec[12] + vec[13] + vec[14])),
            "seg_empty_ig_acc": float(vec[15] / max(1.0, vec[16])),
        }
    return out_modes


def _load_rns_to_len(corpus, rns: List[int]) -> Dict[int, int]:
    return {int(rn): int(corpus.row(int(rn))[4]) - int(corpus.row(int(rn))[3]) for rn in rns}


def _loss_cfg_from_args(args: argparse.Namespace) -> TR.TrackBLossConfig:
    return TR.TrackBLossConfig(
        bnd_loss_weight=args.bnd_loss_weight,
        seg_loss_weight=args.seg_loss_weight,
        gsf_loss_weight=args.gsf_loss_weight,
        ptr_loss_weight=args.ptr_loss_weight,
        bnd_focal_gamma=args.bnd_focal_gamma,
        seg_focal_gamma=args.seg_focal_gamma,
        bnd_bg_ohem_per_kb=args.bnd_bg_ohem_per_kb,
        bnd_bg_ohem_mult=args.bnd_bg_ohem_mult,
        seg_bg_ohem_per_kb=args.seg_bg_ohem_per_kb,
        seg_bg_ohem_mult=args.seg_bg_ohem_mult,
        seg_ig_weight=args.seg_ig_weight,
        bnd_stop_weight_mult=args.bnd_stop_weight_mult,
    )


def run_dry_run(args: argparse.Namespace) -> None:
    """Validate Track B manifest tier upweighting, warm Ep4 loading, optimizer groups, and dense forward."""
    _require_train_runtime()
    cfg = rt.load_b6_config(args.config)
    with open(args.bindings) as fh:
        paths = json.load(fh)
    manifest = json.loads(Path(args.manifest).read_text())

    cache = b6_obs_cache.ObsCache(paths["cache"], require_prebuilt=True)
    corpus = b6_context.B6Corpus(paths["corpus"], cache, expected_sha256=None)
    encode_dna = b6_dataset.hyena_char_encoder(cfg["encoder_model"])
    tok_gsf = b6_dataset.gff_label_tokenizer(cfg.get("gff_vocab_version", "v3"))
    from transgenic.model.tokenization_transgenic import GFFTokenizer

    eos_id = int(GFFTokenizer(vocab_version=cfg.get("gff_vocab_version", "v3")).vocab["</s>"])
    train_ds = b6_dataset.B6Dataset(corpus, cache, mode="train_track", arm="B6", aug_seed=rt.AUG_SEED,
                                    encode_dna=encode_dna, tokenize_gsf=tok_gsf, training=True)

    train_rns = [int(r) for r in manifest["train_rns"]]
    rns_to_len = _load_rns_to_len(corpus, train_rns)
    tier_weights = {30720: args.tier_30k_weight, 61440: args.tier_61k_weight, 129024: args.tier_129k_weight}
    order = TR.build_weighted_epoch_order(train_rns, rns_to_len, 0, world_size=4, grad_accum=args.grad_accum, tier_weights=tier_weights)

    raw_core = load_warm_model(args.config, args.e22_safetensors, args.v2_ckpt, torch.device("cpu"))
    opt, n_ckpt_hyena = build_trackb_optimizer(
        raw_core,
        hyena_unfreeze_from=args.hyena_unfreeze_from,
        unfreeze_evidence_proj=args.unfreeze_evidence_proj,
        freeze_decoder=args.freeze_decoder,
        hyena_lr=args.hyena_lr,
        ev_proj_lr=args.ev_proj_lr,
        dec_lr=args.dec_lr,
        head_lr=args.head_lr,
    )
    wrapper = TrackBRetrainWrapper(raw_core, _loss_cfg_from_args(args))
    n_train = sum(p.numel() for p in raw_core.parameters() if p.requires_grad)
    print(
        f"[TRACKB DRY-RUN] weighted_order={len(order)} (base={len(train_rns)}) "
        f"trainable={n_train:,} hyena_ckpt_blocks={n_ckpt_hyena} opt_groups={len(opt.param_groups)}",
        flush=True,
    )
    rn0 = order[0]
    s0 = train_ds[(rn0, 0)]
    ii, ev, di, lb, bnd_t, seg_t, ct_t, cidx, cft, cmsk = S3.make_step3_inputs(s0, corpus.row(rn0)[9], eos_id, False, torch.device("cpu"))
    wrapper.train()
    out = wrapper(ii, ev, di, lb, bnd_targets=bnd_t, seg_targets=seg_t, coord_targets=ct_t,
                  chain_idx=cidx, chain_feat=cft, chain_mask=cmsk)
    print(f"[TRACKB DRY-RUN] sample rn={rn0} loss={float(out['loss'].item()):.4f} bnd={float(out['loss_bnd']):.4f} seg={float(out['loss_seg']):.4f}", flush=True)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Step 3 Track B dense-head DDP retraining")
    ap.add_argument("--config", default="/work/repo/configs/b6_400m_win_v3.json")
    ap.add_argument("--bindings", default="/work/b6_prep_20260925/bindings/train_v1.deltaai.json")
    ap.add_argument("--e22-safetensors", default="/work/runs/b6_a2_bridge/B6/epoch_22/model.safetensors")
    ap.add_argument("--v2-ckpt", default="/work/runs/step3_biptr_v2_ep34_20261204/best_valid.pt")
    ap.add_argument("--manifest", default="/work/ops/step3_biptr_v2_20261202/step3_t1_clean_indices.json")
    ap.add_argument("--output-dir", default="/work/runs/step3_trackb_retrain_20261209")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=24)
    ap.add_argument("--p-denovo", type=float, default=0.65)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--resume", default="auto")
    ap.add_argument("--dry-run", action="store_true")

    # Selective unfreezing & LR
    ap.add_argument("--hyena-unfreeze-from", type=int, default=4)
    ap.add_argument("--freeze-hyena-to-2", action="store_true", help="48GB VRAM fallback: override hyena-unfreeze-from=10")
    ap.add_argument("--unfreeze-evidence-proj", action="store_true", default=True)
    ap.add_argument("--no-unfreeze-evidence-proj", action="store_false", dest="unfreeze_evidence_proj")
    ap.add_argument("--freeze-decoder", action="store_true")
    ap.add_argument("--hyena-lr", type=float, default=2.5e-6)
    ap.add_argument("--ev-proj-lr", type=float, default=1.5e-5)
    ap.add_argument("--dec-lr", type=float, default=4.0e-6)
    ap.add_argument("--head-lr", type=float, default=1.0e-4)

    # Track B dense focal+OHEM & tier weighting knobs
    ap.add_argument("--bnd-loss-weight", type=float, default=1.5)
    ap.add_argument("--seg-loss-weight", type=float, default=1.5)
    ap.add_argument("--gsf-loss-weight", type=float, default=0.5)
    ap.add_argument("--ptr-loss-weight", type=float, default=0.5)
    ap.add_argument("--bnd-focal-gamma", type=float, default=1.5)
    ap.add_argument("--seg-focal-gamma", type=float, default=1.5)
    ap.add_argument("--bnd-bg-ohem-per-kb", type=float, default=8.0)
    ap.add_argument("--bnd-bg-ohem-mult", type=float, default=4.0)
    ap.add_argument("--seg-bg-ohem-per-kb", type=float, default=16.0)
    ap.add_argument("--seg-bg-ohem-mult", type=float, default=3.0)
    ap.add_argument("--seg-ig-weight", type=float, default=0.45)
    ap.add_argument("--bnd-stop-weight-mult", type=float, default=1.25)
    ap.add_argument("--tier-30k-weight", type=int, default=1)
    ap.add_argument("--tier-61k-weight", type=int, default=1)
    ap.add_argument("--tier-129k-weight", type=int, default=2)
    args = ap.parse_args(argv)
    if args.freeze_hyena_to_2:
        args.hyena_unfreeze_from = 10
    return args


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    if args.dry_run:
        run_dry_run(args)
        return

    _require_train_runtime()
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

    eos_id = int(GFFTokenizer(vocab_version=cfg.get("gff_vocab_version", "v3")).vocab["</s>"])
    train_ds = b6_dataset.B6Dataset(corpus, cache, mode="train_track", arm="B6", aug_seed=rt.AUG_SEED,
                                    encode_dna=encode_dna, tokenize_gsf=tok_gsf, training=True)
    valid_ds_lbl = b6_dataset.B6Dataset(corpus, cache, mode="valid_track", arm="B6", aug_seed=rt.AUG_SEED,
                                        encode_dna=encode_dna, tokenize_gsf=tok_gsf, training=True)

    rns_to_len = _load_rns_to_len(corpus, train_rns)
    tier_weights = {30720: args.tier_30k_weight, 61440: args.tier_61k_weight, 129024: args.tier_129k_weight}
    loss_cfg = _loss_cfg_from_args(args)

    raw_core = load_warm_model(args.config, args.e22_safetensors, args.v2_ckpt, device)
    opt, n_ckpt_hyena = build_trackb_optimizer(
        raw_core,
        hyena_unfreeze_from=args.hyena_unfreeze_from,
        unfreeze_evidence_proj=args.unfreeze_evidence_proj,
        freeze_decoder=args.freeze_decoder,
        hyena_lr=args.hyena_lr,
        ev_proj_lr=args.ev_proj_lr,
        dec_lr=args.dec_lr,
        head_lr=args.head_lr,
    )
    base_lrs = [g["lr"] for g in opt.param_groups]
    wrapper = TrackBRetrainWrapper(raw_core, loss_cfg)

    start_epoch = resume_step = global_step = 0
    best_score = -1e9
    history: List[dict] = []
    latest_path = out_dir / "latest_state.pt"
    if args.resume == "auto" and latest_path.is_file():
        start_epoch, resume_step, global_step, best_score, history = load_resume_state(
            latest_path, raw_core, opt, args
        )
        if rank == 0:
            print(f"[TrackB RESUMED] epoch={start_epoch} step={resume_step} update={global_step}", flush=True)

    already_done = False
    if rank == 0:
        already_done = prepare_done_marker(out_dir, start_epoch, args.epochs, global_step, best_score)
    done_t = torch.tensor([1 if already_done else 0], dtype=torch.int64, device=device)
    dist.broadcast(done_t, src=0)
    if int(done_t.item()) > 0:
        if rank == 0:
            print(f"[TrackB RESUME] already reached epochs={args.epochs} (upd={global_step}); exiting cleanly", flush=True)
        dist.barrier()
        dist.destroy_process_group()
        return

    ddp_model = DDP(wrapper, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    steps_per_epoch = (len(TR.build_weighted_epoch_order(train_rns, rns_to_len, 0, world_size, args.grad_accum, tier_weights)) // world_size) // args.grad_accum
    total_updates = steps_per_epoch * args.epochs
    warmup_steps = max(50, int(0.05 * total_updates))

    stop_requested = [False]

    def _on_term(signum, frame):
        stop_requested[0] = True

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGUSR1, _on_term)

    if rank == 0:
        n_train_p = sum(p.numel() for p in raw_core.parameters() if p.requires_grad)
        print(
            f"[TrackB DDP] world={world_size} train_rns={len(train_rns)} updates/ep={steps_per_epoch} "
            f"total_updates={total_updates} trainable={n_train_p:,} hyena_from={args.hyena_unfreeze_from} "
            f"hyena_ckpt={n_ckpt_hyena} ev_proj={args.unfreeze_evidence_proj} tier_w={tier_weights}",
            flush=True,
        )

    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    args_dict = {k: v for k, v in vars(args).items()}

    for epoch in range(start_epoch, args.epochs):
        order = TR.build_weighted_epoch_order(train_rns, rns_to_len, epoch, world_size, args.grad_accum, tier_weights)
        my_rns = order[rank::world_size]
        start_idx = resume_step if epoch == start_epoch else 0

        acc_loss = acc_bnd = acc_seg = 0.0
        for micro_idx in range(start_idx, len(my_rns)):
            rn = my_rns[micro_idx]
            is_dn = S3.is_denovo_deterministic(rn, epoch, args.p_denovo, seed=20261209)
            ii, ev, di, lb, bnd_t, seg_t, ct_t, cidx, cft, cmsk = S3.make_step3_inputs(
                train_ds[(rn, epoch)], corpus.row(rn)[9], eos_id, is_dn, device
            )
            is_sync = (micro_idx + 1) % args.grad_accum == 0
            ddp_model.train()
            if not is_sync:
                with ddp_model.no_sync():
                    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        out = ddp_model(ii, ev, di, lb, bnd_targets=bnd_t, seg_targets=seg_t, coord_targets=ct_t,
                                        chain_idx=cidx, chain_feat=cft, chain_mask=cmsk)
                        loss = out["loss"] / args.grad_accum
                    loss.backward()
            else:
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = ddp_model(ii, ev, di, lb, bnd_targets=bnd_t, seg_targets=seg_t, coord_targets=ct_t,
                                    chain_idx=cidx, chain_feat=cft, chain_mask=cmsk)
                    loss = out["loss"] / args.grad_accum
                loss.backward()

            acc_loss += float(loss.item())
            acc_bnd += float(out["loss_bnd"].item()) / args.grad_accum
            acc_seg += float(out["loss_seg"].item()) / args.grad_accum
            del out, loss

            if is_sync:
                mult = S3.lr_mult_cosine(global_step, total_updates, warmup_steps, min_ratio=0.1)
                for g, blr in zip(opt.param_groups, base_lrs):
                    g["lr"] = blr * mult
                torch.nn.utils.clip_grad_norm_([p for p in raw_core.parameters() if p.requires_grad], 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1

                if rank == 0 and (global_step <= 3 or global_step % 50 == 0):
                    vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    print(
                        f"  [TrackB ep={epoch+1}/{args.epochs} upd={global_step}/{total_updates}] "
                        f"tot={acc_loss:.3f} bnd={acc_bnd:.3f} seg={acc_seg:.3f} "
                        f"t={time.time()-t0:.1f}s peak_vram={vram_gb:.2f}GB",
                        flush=True,
                    )
                acc_loss = acc_bnd = acc_seg = 0.0

                if torch.cuda.memory_reserved(device) > 76 * (1024 ** 3):
                    torch.cuda.empty_cache()

                if args.save_every > 0 and global_step % args.save_every == 0:
                    dist.barrier()
                    if rank == 0:
                        save_trackb_ckpt(out_dir / f"step_{global_step:05d}.pt", raw_core, opt, epoch, micro_idx + 1, global_step, best_score, history, loss_cfg, args_dict, save_full_state=False)
                        save_trackb_ckpt(latest_path, raw_core, opt, epoch, micro_idx + 1, global_step, best_score, history, loss_cfg, args_dict, save_full_state=True)
                    dist.barrier()

                sig_t = torch.tensor([1 if stop_requested[0] else 0], dtype=torch.int64, device=device)
                dist.all_reduce(sig_t, op=dist.ReduceOp.MAX)
                if int(sig_t.item()) > 0:
                    if rank == 0:
                        save_trackb_ckpt(latest_path, raw_core, opt, epoch, micro_idx + 1, global_step, best_score, history, loss_cfg, args_dict, save_full_state=True)
                        print(f"[SIGTERM/USR1] Saved TrackB latest_state.pt at ep={epoch} step={micro_idx+1} upd={global_step}", flush=True)
                    dist.barrier()
                    dist.destroy_process_group()
                    return

        val_res = evaluate_trackb_valid_clean(wrapper, valid_ds_lbl, corpus, valid_rns, eos_id, device, rank, world_size)
        dn = val_res["de_novo"]
        ev_m = val_res["evidence_on"]
        val_score = TR.compute_trackb_val_score(dn, ev_m)
        dist.barrier()
        if rank == 0:
            history.append({"epoch": epoch + 1, "update": global_step, "score": val_score, "de_novo": dn, "evidence_on": ev_m})
            print(
                f"[TrackB EPOCH {epoch+1} upd={global_step}] sc={val_score:.4f} | "
                f"DN(bnd={dn['bnd_role_f1_cal']:.4f} segF1={dn['seg_cds_f1']:.4f} empIG={dn['seg_empty_ig_acc']:.4f} ptr0={dn['ptr_p0_acc_0bp']:.4f} segL={dn['seg_loss']:.4f}) | "
                f"EV(bnd={ev_m['bnd_role_f1_cal']:.4f} segF1={ev_m['seg_cds_f1']:.4f} empIG={ev_m['seg_empty_ig_acc']:.4f} ptr0={ev_m['ptr_p0_acc_0bp']:.4f} segL={ev_m['seg_loss']:.4f})",
                flush=True,
            )
            save_trackb_ckpt(out_dir / f"epoch_{epoch+1:02d}.pt", raw_core, opt, epoch + 1, 0, global_step, best_score, history, loss_cfg, args_dict, save_full_state=False)
            if val_score > best_score:
                best_score = val_score
                save_trackb_ckpt(out_dir / "best_valid.pt", raw_core, opt, epoch + 1, 0, global_step, best_score, history, loss_cfg, args_dict, save_full_state=False)
            save_trackb_ckpt(latest_path, raw_core, opt, epoch + 1, 0, global_step, best_score, history, loss_cfg, args_dict, save_full_state=True)
            (out_dir / "train_history.json").write_text(json.dumps({"best_score": best_score, "history": history}, indent=1) + "\n")
        dist.barrier()
        resume_step = 0

    if rank == 0:
        (out_dir / "TRAINING_DONE").write_text(json.dumps({"global_step": global_step, "best_score": best_score}) + "\n")
        print(f"TRACKB_TRAINING_DONE upd={global_step} best_score={best_score:.4f}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
