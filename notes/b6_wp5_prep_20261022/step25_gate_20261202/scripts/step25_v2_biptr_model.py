"""Step 2.5r & Step 3 V2 Bidirectional Helixer-in-TransGenic + 1-bp Pointer PoE + Canonicalizer.

Improvements over step25_biptr_model.py (v1):
1. OneBpBiPtrAdapterV2 injects direct 1-bp raw DNA motif embeddings (Conv1d k=9 over input_ids)
   alongside causal Hyena hidden states into the bidirectional dilated ResConv1d + 2-layer BiGRU.
2. Dense 11-class seg_head and 11-class boundary role_head are computed BEFORE bi_bin_proj and fed
   back (detached, prior-debiased probabilities) into m_enriched via zero-init alpha_bi_bin, so
   decoder cross-attention directly sees Helixer-style bidirectional gene/CDS-phase/intron evidence.
3. Explicit1bpPointerHeadV2 upgrades query projection with a zero-init residual MLP adapter and
   precomputes 33-dim structure transition features [lp_bnd(i), lp_seg_left(i-1), lp_seg_right(i)]
   for every 1-bp coordinate i in 0..L once per window.
4. forward_train adds a 0.0-weighted dummy_touch over all requires_grad params so DDP with
   find_unused_parameters=False never hits unused-parameter errors on <empty> or de_novo windows.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt_utils

from step25_biptr_model import (
    COORD_TRIGGERS,
    DIG_END,
    DIG_IDS,
    DIG_SET,
    DIG_START,
    FEAT_NAME_MAX,
    FEAT_NAME_MIN,
    MAX_DIGITS,
    N_ROLES,
    N_SEG,
    ROLE_MAP,
    ROLE_NONE,
    SEG_CDS_NEG_0,
    SEG_CDS_POS_0,
    SEG_INTERGENIC,
    SEG_INTRON_NEG,
    SEG_INTRON_POS,
    SEG_UTR_NEG,
    SEG_UTR_POS,
    TOK_BOS,
    TOK_EMPTY,
    TOK_EOS,
    TOK_GENE,
    TOK_GT,
    TOK_PAD,
    TOK_SEMI,
    BinDecimalPE,
    PrefixMarginalizer,
    _DilatedResBlock1d,
    canonicalize_gsf_v1,
    extract_boundary_targets,
    extract_coord_targets,
    extract_seg_targets,
    fuse_poe_logits,
    parse_coord_prefixes_batch,
    parse_gsf_quick,
)

W_BND_WEIGHTS = (0.05, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0)
W_SEG_WEIGHTS = (0.25, 1.0, 1.0, 0.75, 0.75, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5)


class OneBpBiPtrAdapterV2(nn.Module):
    """Per-offset skip + raw-DNA & Hyena bidirectional ResConv1d/BiGRU + seg/bnd feedback to m_enriched."""

    def __init__(
        self,
        d_enc: int = 768,
        d_dec: int = 1536,
        d_fine: int = 128,
        dna_vocab: int = 16,
        n_roles: int = N_ROLES,
        n_seg: int = N_SEG,
    ):
        super().__init__()
        self.d_fine = d_fine
        self.dna_vocab = dna_vocab
        self.n_roles = n_roles
        self.n_seg = n_seg

        # 1. Per-offset 1-bp -> 6-bp skip (zero-init gate)
        self.off_w = nn.Parameter(torch.empty(6, d_enc, d_fine))
        self.off_b = nn.Parameter(torch.zeros(6, d_fine))
        nn.init.xavier_uniform_(self.off_w.view(6 * d_enc, d_fine))

        self.skip_conv = nn.Conv1d(6 * d_fine, d_dec, kernel_size=3, padding=1)
        self.skip_norm = nn.LayerNorm(d_dec)
        self.alpha_skip = nn.Parameter(torch.zeros(()))

        # 2. Direct 1-bp DNA motif branch + bidirectional ResConv1d (d=1,2,4) + 2-layer BiGRU
        self.dna_emb = nn.Embedding(dna_vocab, 32)
        self.dna_conv = nn.Conv1d(32, d_fine, kernel_size=9, padding=4)
        self.conv_in = nn.Conv1d(d_enc, d_fine, kernel_size=7, padding=3)
        self.res_blocks = nn.ModuleList([
            _DilatedResBlock1d(d_fine, kernel_size=7, dilation=d) for d in (1, 2, 4)
        ])
        self.bigru = nn.GRU(
            input_size=d_fine,
            hidden_size=d_fine,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
        )
        self.bi_proj = nn.Linear(2 * d_fine, d_fine)
        self.bi_norm = nn.LayerNorm(d_fine)

        # 3. Pre-feedback 1-bp core + dense seg/boundary heads
        self.mod6_emb = nn.Embedding(6, d_fine)
        self.down_proj = nn.Linear(d_dec, d_fine)
        self.norm_1bp = nn.LayerNorm(d_fine)
        self.right_edge = nn.Parameter(torch.zeros(1, 1, d_fine))

        self.role_head = nn.Linear(d_fine, n_roles)
        self.seg_head = nn.Linear(d_fine, n_seg)

        # 4. Feedback (f_bi + prior-debiased seg_p + bnd_p) -> 6-bp m_enriched (zero-init gate)
        self.register_buffer("log_w_seg", torch.log(torch.tensor(W_SEG_WEIGHTS, dtype=torch.float32)), persistent=False)
        self.register_buffer("log_w_bnd", torch.log(torch.tensor(W_BND_WEIGHTS, dtype=torch.float32)), persistent=False)
        self.bi_bin_proj = nn.Linear(6 * (d_fine + n_seg + n_roles), d_dec)
        self.bi_bin_norm = nn.LayerNorm(d_dec)
        self.alpha_bi_bin = nn.Parameter(torch.zeros(()))

    def _run_bi_tower(self, h_1bp: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        dna_x = self.dna_emb(input_ids.clamp(0, self.dna_vocab - 1)).to(h_1bp.dtype).transpose(1, 2)
        x = F.gelu(self.conv_in(h_1bp.transpose(1, 2)) + self.dna_conv(dna_x))
        for blk in self.res_blocks:
            x = blk(x)
        w_dtype = self.bigru.weight_ih_l0.dtype
        seq = x.transpose(1, 2).to(w_dtype).contiguous()
        self.bigru.flatten_parameters()
        L_seq = seq.shape[1]
        if seq.is_cuda and L_seq > 65535:
            chunk, halo = 49152, 4096
            parts = []
            pos = 0
            while pos < L_seq:
                end = min(L_seq, pos + chunk)
                w0 = max(0, pos - halo)
                w1 = min(L_seq, end + halo)
                sub_out, _ = self.bigru(seq[:, w0:w1, :].contiguous())
                parts.append(sub_out[:, (pos - w0) : (end - w0), :])
                pos = end
            gru_out = torch.cat(parts, dim=1)
        else:
            gru_out, _ = self.bigru(seq)
        return self.bi_norm(seq.to(x.dtype) + self.bi_proj(gru_out.to(x.dtype)))

    def forward(
        self,
        h_1bp: torch.Tensor,
        m_bin: torch.Tensor,
        input_ids: torch.Tensor,
        grad_ckpt_long: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, H = h_1bp.shape
        S = m_bin.shape[1]
        assert L == 6 * S, f"Expected L == 6 * S, got {L} vs {6 * S}"

        # 1. Per-offset 1-bp -> 6-bp skip
        h_off = h_1bp.view(B, S, 6, H)
        off_proj = torch.einsum("bsrh,rhd->bsrd", h_off, self.off_w.to(h_off.dtype)) + self.off_b.to(h_off.dtype)
        off_flat = F.gelu(off_proj).reshape(B, S, 6 * self.d_fine).transpose(1, 2)
        skip = F.gelu(self.skip_norm(self.skip_conv(off_flat).transpose(1, 2)))
        m_pre = m_bin + torch.tanh(self.alpha_skip).to(m_bin.dtype) * skip

        # 2. Raw-DNA + Hyena bidirectional 1-bp tower
        if self.training and grad_ckpt_long and L > 65536 and h_1bp.requires_grad:
            f_bi = ckpt_utils.checkpoint(self._run_bi_tower, h_1bp, input_ids, use_reentrant=False)
        else:
            f_bi = self._run_bi_tower(h_1bp, input_ids)

        # 3. Compute dense 1-bp seg & boundary heads BEFORE feeding into m_enriched
        f_ctx = self.down_proj(m_pre).repeat_interleave(6, dim=1)
        mod6 = self.mod6_emb(torch.arange(L, device=h_1bp.device) % 6).unsqueeze(0).to(f_bi.dtype)
        f_core = self.norm_1bp(f_bi + f_ctx + mod6)
        seg_logits = self.seg_head(f_core)  # [B, L, 11]

        right = self.right_edge.expand(B, -1, -1).to(f_core.dtype) + f_core[:, -1:, :]
        f_1bp = torch.cat([f_core, right], dim=1)  # [B, L + 1, d_fine]
        bnd_logits = self.role_head(f_1bp)          # [B, L + 1, 11]

        # 4. Feed detached prior-debiased seg + boundary probs + f_bi back into m_enriched
        seg_p = torch.softmax(seg_logits.detach().float() - 0.5 * self.log_w_seg, dim=-1).to(f_bi.dtype)
        bnd_p = torch.softmax(bnd_logits[:, :L, :].detach().float() - 0.5 * self.log_w_bnd, dim=-1).to(f_bi.dtype)
        bi_cat = torch.cat([f_bi, seg_p, bnd_p], dim=-1).reshape(B, S, 6 * (self.d_fine + self.n_seg + self.n_roles))
        bi_6bp = F.gelu(self.bi_bin_norm(self.bi_bin_proj(bi_cat)))
        m_enriched = m_pre + torch.tanh(self.alpha_bi_bin).to(m_bin.dtype) * bi_6bp
        return m_enriched, f_1bp, bnd_logits, seg_logits


class Explicit1bpPointerHeadV2(nn.Module):
    """Decomposed 1-bp pointer with residual query MLP + precomputed 33-dim left/right seg & role transitions."""

    def __init__(
        self,
        d_dec: int = 1536,
        d_fine: int = 128,
        d_kbin: int = 128,
        d_kfine: int = 64,
        n_roles: int = N_ROLES,
        n_seg: int = N_SEG,
    ):
        super().__init__()
        self.scale_bin = d_kbin ** -0.5
        self.scale_fine = d_kfine ** -0.5
        self.n_struct = n_roles + 2 * n_seg  # 33

        self.q_norm = nn.LayerNorm(d_dec)
        self.q_fc1 = nn.Linear(d_dec, 512)
        self.q_fc2 = nn.Linear(512, d_dec)
        nn.init.zeros_(self.q_fc2.weight)
        nn.init.zeros_(self.q_fc2.bias)

        self.k_bin_proj = nn.Linear(d_dec, d_kbin)
        self.q_bin_proj = nn.Linear(d_dec, d_kbin)
        self.k_fine_proj = nn.Linear(d_fine, d_kfine)
        self.q_fine_proj = nn.Linear(d_dec, d_kfine)
        self.q_struct_proj = nn.Linear(d_dec, self.n_struct)
        self.beta_struct = nn.Parameter(torch.tensor(math.log(math.expm1(0.35)), dtype=torch.float32))

        self.register_buffer("log_w_bnd", torch.log(torch.tensor(W_BND_WEIGHTS, dtype=torch.float32)), persistent=False)
        self.register_buffer("log_w_seg", torch.log(torch.tensor(W_SEG_WEIGHTS, dtype=torch.float32)), persistent=False)

    def precompute_keys(
        self,
        m_for_key: torch.Tensor,
        f_1bp: torch.Tensor,
        bnd_logits: torch.Tensor,
        seg_logits: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = m_for_key.shape[0]
        k_bin = self.k_bin_proj(m_for_key)
        k_fine = self.k_fine_proj(f_1bp)

        lp_bnd = F.log_softmax(bnd_logits.detach().float() - 0.5 * self.log_w_bnd, dim=-1).clamp(min=-15.0)
        lp_seg = F.log_softmax(seg_logits.detach().float() - 0.5 * self.log_w_seg, dim=-1).clamp(min=-15.0)
        ig_pad = lp_seg.new_full((B, 1, lp_seg.shape[-1]), -15.0)
        ig_pad[:, :, SEG_INTERGENIC] = 0.0
        seg_left = torch.cat([ig_pad, lp_seg], dim=1)   # [B, L + 1, 11] state at i - 1
        seg_right = torch.cat([lp_seg, ig_pad], dim=1)  # [B, L + 1, 11] state at i
        struct_feats = torch.cat([lp_bnd, seg_left, seg_right], dim=-1)  # [B, L + 1, 33]
        return k_bin, k_fine, struct_feats

    def score_batch_item(
        self,
        dec_h_act: torch.Tensor,
        k_bin_b: torch.Tensor,
        k_fine_b: torch.Tensor,
        struct_feats_b: torch.Tensor,
    ) -> torch.Tensor:
        q_h = dec_h_act + self.q_fc2(F.gelu(self.q_fc1(self.q_norm(dec_h_act))))
        qb = (self.q_bin_proj(q_h) * self.scale_bin).float()
        qf = (self.q_fine_proj(q_h) * self.scale_fine).float()
        qs = self.q_struct_proj(q_h).float()

        s_bin = qb @ k_bin_b.float().transpose(0, 1)  # [m, S]
        s_bin_1bp = s_bin.repeat_interleave(6, dim=-1)
        s_bin_pad = torch.cat([s_bin_1bp, s_bin[:, -1:]], dim=-1)  # [m, L + 1]
        s_fine = qf @ k_fine_b.float().transpose(0, 1)  # [m, L + 1]
        s_struct = F.softplus(self.beta_struct) * (qs @ struct_feats_b.transpose(0, 1))
        return s_bin_pad + s_fine + s_struct


class Step25BiPtrModelV2(nn.Module):
    """Bidirectional Helixer-in-TransGenic V2 + Explicit 1-bp Pointer PoE V2 around B6."""

    def __init__(
        self,
        base_model: nn.Module,
        max_L: int = 129024,
        zero_init_poe: bool = False,
        d_fine: int = 128,
        dna_vocab: int = 16,
    ):
        super().__init__()
        self.base = base_model
        self.max_L = max_L
        self.vocab_size = base_model.config.vocab_size
        d_enc = getattr(base_model.config, "encoder_d_model", base_model.config.d_model)
        d_dec = getattr(base_model.config, "decoder_d_model", d_enc * 2)

        self.bin_pe = BinDecimalPE(max_bins=max(21506, max_L // 6 + 16), d_out=d_dec)
        self.adapter = OneBpBiPtrAdapterV2(
            d_enc=d_enc, d_dec=d_dec, d_fine=d_fine, dna_vocab=dna_vocab, n_roles=N_ROLES, n_seg=N_SEG
        )
        self.ptr_head = Explicit1bpPointerHeadV2(
            d_dec=d_dec, d_fine=d_fine, d_kbin=128, d_kfine=64, n_roles=N_ROLES, n_seg=N_SEG
        )
        self.marg = PrefixMarginalizer(max_L=max_L, max_digits=MAX_DIGITS)

        if zero_init_poe:
            init_beta = [-30.0] * (MAX_DIGITS + 1)
        else:
            init_beta = [math.log(math.expm1(v)) for v in (0.15, 0.35, 0.75, 1.0, 1.0, 1.0, 1.0)]
        self.beta_poe = nn.Parameter(torch.tensor(init_beta, dtype=torch.float32))

    @property
    def w_poe(self) -> torch.Tensor:
        return F.softplus(self.beta_poe)

    def encode_features(
        self,
        input_ids: torch.Tensor,
        evidence_tracks: torch.Tensor,
        chain_idx: Optional[torch.Tensor] = None,
        chain_feat: Optional[torch.Tensor] = None,
        chain_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        enc_out = self.base.get_encoder()(input_ids, evidence_tracks=evidence_tracks)
        h_1bp = enc_out.last_hidden_state
        m0 = self.base.transgenic.downsample_states(h_1bp)
        m_pe, pe_raw = self.bin_pe(m0)
        m_enriched, f_1bp, bnd_logits, seg_logits = self.adapter(h_1bp, m_pe, input_ids=input_ids)
        m_enriched = m_enriched.to(m0.dtype)
        k_bin, k_fine, struct_feats = self.ptr_head.precompute_keys(
            m_enriched + pe_raw.to(m_enriched.dtype), f_1bp, bnd_logits, seg_logits
        )
        feats: Dict[str, torch.Tensor] = {
            "m_enriched": m_enriched,
            "f_1bp": f_1bp,
            "bnd_logits": bnd_logits,
            "seg_logits": seg_logits,
            "k_bin": k_bin,
            "k_fine": k_fine,
            "struct_feats": struct_feats,
        }
        if (
            chain_idx is not None
            and chain_feat is not None
            and chain_mask is not None
            and hasattr(self.base, "transgenic")
            and hasattr(self.base.transgenic, "chain_memory")
        ):
            cmem = self.base.transgenic.chain_memory(m_enriched, chain_idx, chain_feat)
            feats["chain_memory"] = cmem
            feats["chain_key_mask"] = chain_mask.bool()
        return feats

    def _run_decoder(self, dec_in: torch.Tensor, feats: Dict[str, torch.Tensor], past_key_values=None, use_cache: bool = False):
        m_enr = feats["m_enriched"]
        B, S, _ = m_enr.shape
        cross_mask = torch.ones((B, S), device=m_enr.device, dtype=torch.long)
        if "chain_memory" in feats:
            from transgenic.model.modeling_b6 import b6_decoder_forward

            return b6_decoder_forward(
                self.base.transgenic.decoder,
                input_ids=dec_in,
                encoder_hidden_states=m_enr,
                encoder_attention_mask=cross_mask,
                past_key_values=past_key_values,
                use_cache=use_cache,
                output_attentions=False,
                return_dict=True,
                chain_memory=feats["chain_memory"],
                chain_key_mask=feats["chain_key_mask"],
            )
        return self.base.transgenic.decoder(
            input_ids=dec_in,
            encoder_hidden_states=m_enr,
            encoder_attention_mask=cross_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=False,
        )

    def forward_train(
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
    ) -> Dict[str, torch.Tensor]:
        from transgenic.model.modeling_b6 import b5_gsf_loss

        B, L = input_ids.shape
        feats = self.encode_features(
            input_ids,
            evidence_tracks,
            chain_idx=chain_idx,
            chain_feat=chain_feat,
            chain_mask=chain_mask,
        )
        dec_out = self._run_decoder(decoder_input_ids, feats, past_key_values=None, use_cache=False)
        dec_h = dec_out.last_hidden_state
        lm_logits = (self.base.lm_head(dec_h) + self.base.final_logits_bias).float()

        loss_bnd = feats["m_enriched"].new_zeros((), dtype=torch.float32)
        loss_seg = feats["m_enriched"].new_zeros((), dtype=torch.float32)
        loss_ptr = feats["m_enriched"].new_zeros((), dtype=torch.float32)

        if bnd_targets is not None:
            bl = feats["bnd_logits"][:, : L + 1, :].reshape(-1, N_ROLES).float()
            w_bnd = bl.new_tensor(W_BND_WEIGHTS)
            loss_bnd = F.cross_entropy(bl, bnd_targets[:, : L + 1].reshape(-1).to(bl.device), weight=w_bnd, ignore_index=-100)

        if seg_targets is not None:
            sl = feats["seg_logits"][:, :L, :].reshape(-1, N_SEG).float()
            w_seg = sl.new_tensor(W_SEG_WEIGHTS)
            loss_seg = F.cross_entropy(sl, seg_targets[:, :L].reshape(-1).to(sl.device), weight=w_seg, ignore_index=-100)

        active, plen, pval = parse_coord_prefixes_batch(decoder_input_ids, max_digits=MAX_DIGITS)
        ptr_losses = []
        w_poe = self.w_poe
        chunk_m = 64 if L > 65536 else 256
        do_poe = float(w_poe.max().detach()) > 1e-6

        for b in range(B):
            act_b = active[b]
            if not act_b.any():
                continue
            act_idx = torch.nonzero(act_b, as_tuple=False).squeeze(-1)
            k_bin_b = feats["k_bin"][b]
            k_fine_b = feats["k_fine"][b]
            struct_b = feats["struct_feats"][b]
            for s0 in range(0, len(act_idx), chunk_m):
                sub_idx = act_idx[s0:s0 + chunk_m]
                sc_sub = self.ptr_head.score_batch_item(dec_h[b, sub_idx], k_bin_b, k_fine_b, struct_b)
                if coord_targets is not None:
                    ct_sub = coord_targets[b, sub_idx]
                    valid_ct = ct_sub >= 0
                    if valid_ct.any():
                        ptr_losses.append(F.cross_entropy(sc_sub[valid_ct], ct_sub[valid_ct]))
                if do_poe:
                    lp_act, has_act = self.marg.marginalize(sc_sub, plen[b, sub_idx], pval[b, sub_idx])
                    lm_logits[b, sub_idx] = fuse_poe_logits(
                        lm_logits[b, sub_idx], lp_act, has_act, plen[b, sub_idx], w_poe
                    )

        if ptr_losses:
            loss_ptr = torch.stack(ptr_losses).mean()

        loss_gsf = b5_gsf_loss(lm_logits, labels, self.vocab_size)
        total_loss = loss_gsf + 1.0 * loss_bnd + 1.0 * loss_ptr + 0.75 * loss_seg

        if self.training:
            touch_terms = [p.reshape(-1)[0].float() for p in self.parameters() if p.requires_grad]
            if touch_terms:
                total_loss = total_loss + 0.0 * torch.stack(touch_terms).sum()

        out_dict = {
            "loss": total_loss,
            "loss_gsf": loss_gsf.detach(),
            "loss_bnd": loss_bnd.detach(),
            "loss_ptr": loss_ptr.detach(),
            "loss_seg": loss_seg.detach(),
            "logits": lm_logits,
            "feats": feats,
        }
        if not self.training:
            out_dict["dec_h"] = dec_h.detach()
        return out_dict

    forward = forward_train

    @torch.no_grad()
    def forward_decode_step(
        self,
        full_decoder_input_ids: torch.Tensor,
        feats: Dict[str, torch.Tensor],
        past_key_values=None,
        use_cache: bool = True,
    ) -> Tuple[torch.Tensor, object]:
        B = full_decoder_input_ids.shape[0]
        if use_cache and past_key_values is not None and past_key_values.get_seq_length() > 0:
            step_ids = full_decoder_input_ids[:, -1:]
        else:
            step_ids = full_decoder_input_ids

        dec_out = self._run_decoder(step_ids, feats, past_key_values=past_key_values, use_cache=use_cache)
        last_h = dec_out.last_hidden_state[:, -1:, :]
        logits = (self.base.lm_head(last_h) + self.base.final_logits_bias)[:, 0, :].float()
        new_kv = dec_out.past_key_values

        w_poe = self.w_poe
        if float(w_poe.max().detach()) > 1e-8:
            active, plen, pval = parse_coord_prefixes_batch(full_decoder_input_ids, max_digits=MAX_DIGITS)
            act_last = active[:, -1]
            plen_last = plen[:, -1]
            pval_last = pval[:, -1]
            if act_last.any():
                for b in range(B):
                    if act_last[b]:
                        sc_b = self.ptr_head.score_batch_item(
                            last_h[b], feats["k_bin"][b], feats["k_fine"][b], feats["struct_feats"][b]
                        )
                        lp_act, has_act = self.marg.marginalize(sc_b, plen_last[b:b+1], pval_last[b:b+1])
                        logits[b:b+1] = fuse_poe_logits(
                            logits[b:b+1], lp_act, has_act, plen_last[b:b+1], w_poe
                        )
        return logits, new_kv

    @torch.no_grad()
    def generate_beam2(
        self,
        input_ids: torch.Tensor,
        evidence_tracks: torch.Tensor,
        logits_processor,
        chain_idx: Optional[torch.Tensor] = None,
        chain_feat: Optional[torch.Tensor] = None,
        chain_mask: Optional[torch.Tensor] = None,
        eos_token_id: int = TOK_EOS,
        pad_token_id: int = TOK_PAD,
        num_beams: int = 2,
        max_length: int = 2048,
        use_cache: bool = True,
        empty_prob_threshold: Optional[float] = None,
    ) -> List[int]:
        assert input_ids.shape[0] == 1
        dev = input_ids.device
        feats = self.encode_features(
            input_ids,
            evidence_tracks,
            chain_idx=chain_idx,
            chain_feat=chain_feat,
            chain_mask=chain_mask,
        )
        feats_beam = {k: v.expand(num_beams, *v.shape[1:]) for k, v in feats.items()}

        sequences = torch.full((num_beams, 1), eos_token_id, dtype=torch.long, device=dev)
        beam_scores = torch.zeros((num_beams,), dtype=torch.float32, device=dev)
        if num_beams > 1:
            beam_scores[1:] = -1e9

        past_kv = None
        V = self.vocab_size
        finished_hyps: List[Tuple[float, List[int]]] = []

        for _ in range(max_length - 1):
            next_logits, past_kv = self.forward_decode_step(
                sequences, feats_beam, past_key_values=past_kv if use_cache else None, use_cache=use_cache
            )
            next_scores = F.log_softmax(next_logits, dim=-1)
            next_scores = logits_processor(sequences, next_scores)

            if empty_prob_threshold is not None and sequences.shape[1] == 2:
                p_emp = float(torch.softmax(next_scores[0].float(), dim=-1)[TOK_EMPTY].item())
                if p_emp >= empty_prob_threshold:
                    return sequences[0].tolist() + [TOK_EMPTY, eos_token_id]
                next_scores = next_scores.clone()
                next_scores[:, TOK_EMPTY] = float("-inf")

            cand_scores = (next_scores + beam_scores[:, None]).view(-1)
            topk_scores, topk_idx = torch.topk(cand_scores, k=2 * num_beams, dim=-1)

            next_seqs = []
            next_b_scores = []
            reorder_idx = []
            for sc, flat_id in zip(topk_scores.tolist(), topk_idx.tolist()):
                b_i = flat_id // V
                tok_id = flat_id % V
                if tok_id == eos_token_id:
                    hyp = sequences[b_i].tolist() + [eos_token_id]
                    finished_hyps.append((sc / float(len(hyp)), hyp))
                elif len(next_seqs) < num_beams:
                    next_seqs.append(torch.cat([sequences[b_i], torch.tensor([tok_id], device=dev)]))
                    next_b_scores.append(sc)
                    reorder_idx.append(b_i)

            if not next_seqs:
                break
            sequences = torch.stack(next_seqs, dim=0)
            beam_scores = torch.tensor(next_b_scores, dtype=torch.float32, device=dev)
            if use_cache and past_kv is not None:
                idx_t = torch.tensor(reorder_idx, dtype=torch.long, device=dev)
                if hasattr(past_kv, "reorder_cache"):
                    past_kv.reorder_cache(idx_t)
                else:
                    past_kv = self.base._reorder_cache(past_kv, idx_t)
            if len(finished_hyps) >= num_beams:
                top_fins = sorted(finished_hyps, key=lambda x: x[0], reverse=True)[:num_beams]
                worst_fin = top_fins[-1][0]
                if float(beam_scores[0]) / float(max_length) <= worst_fin:
                    break

        if finished_hyps:
            return max(finished_hyps, key=lambda x: x[0])[1]
        return sequences[0].tolist() + [eos_token_id]
