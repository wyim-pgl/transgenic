"""Step 2 coordinate-precision modules wrapping B6 epoch_22 for pure de novo decoding (0 DeltaAI GPU-h)."""
from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DIG_START = 4
DIG_END = 13  # '0'..'9' are token ids 4..13
DIG_IDS = list(range(DIG_START, DIG_END + 1))
DIG_SET = frozenset(DIG_IDS)
TOK_BOS = 0
TOK_PAD = 1
TOK_EOS = 2
TOK_GT = 17
TOK_SEMI = 21
TOK_GENE = 288
TOK_EMPTY = 289
FEAT_NAME_MIN = 22
FEAT_NAME_MAX = 271

COORD_TRIGGERS = frozenset([TOK_BOS, TOK_SEMI, TOK_GENE] + list(range(FEAT_NAME_MIN, FEAT_NAME_MAX + 1)))

ROLE_NONE = 0
ROLE_MAP = {
    ("+", "start"): 1,
    ("+", "stop"): 2,
    ("+", "donor"): 3,
    ("+", "acceptor"): 4,
    ("-", "start"): 5,
    ("-", "stop"): 6,
    ("-", "donor"): 7,
    ("-", "acceptor"): 8,
    ("+", "utr"): 9,
    ("-", "utr"): 10,
}
N_ROLES = 11

STEP2_ARMS = (
    "A0_ctrl_cont",
    "A1_pe_skip_ptr_attn",
    "A2_explicit_1bp_ptr_poe",
    "A3_mixed_radix_bin_offset",
)


def parse_gsf_quick(gsf: str):
    """Parse window-frame GSF into [(feats_dict, plans_list)] without depending on external modules."""
    out = []
    if not gsf or gsf.strip() == "<empty>":
        return out
    for gene in gsf.split("<gene>"):
        if not gene or gene == "<empty>":
            continue
        ftxt, _, ptxt = gene.partition(">")
        feats = {}
        for item in (ftxt.split(";") if ftxt else []):
            q = item.split("|")
            if len(q) >= 4:
                feats[q[1]] = (int(q[0]), int(q[2]), q[3])
        plans = [pl.split("|") for pl in ptxt.split(";")] if ">" in gene else []
        out.append((feats, plans))
    return out


def extract_boundary_targets(gsf: str, max_pos: int = 30720) -> np.ndarray:
    """Return int64[max_pos + 1] target boundary role IDs (0..10) for OneBpBoundaryAdapter dense supervision."""
    targets = np.zeros(max_pos + 1, dtype=np.int64)
    for feats, plans in parse_gsf_quick(gsf):
        for pl in plans:
            cds = [n for n in pl if n in feats and n.startswith("CDS")]
            if cds:
                strands = {feats[n][2] for n in cds}
                if len(strands) == 1:
                    st = next(iter(strands))
                    minus = st == "-"
                    ordered = sorted(cds, key=lambda n: feats[n][0], reverse=minus)
                    n_c = len(ordered)
                    for i, name in enumerate(ordered):
                        a, b, _ = feats[name]
                        if not minus:
                            ra, rb_ = ("start" if i == 0 else "acceptor"), ("stop" if i == n_c - 1 else "donor")
                            pa, pb = a, b
                        else:
                            ra, rb_ = ("start" if i == 0 else "acceptor"), ("stop" if i == n_c - 1 else "donor")
                            # On minus strand: coding start in transcript order is genomic high coord b, stop is low coord a
                            pa, pb = b, a
                        if 0 <= pa <= max_pos and targets[pa] == 0:
                            targets[pa] = ROLE_MAP[(st, ra)]
                        if 0 <= pb <= max_pos and targets[pb] == 0:
                            targets[pb] = ROLE_MAP[(st, rb_)]
            for n in pl:
                if n in feats and not n.startswith("CDS"):
                    a, b, st = feats[n]
                    rid = ROLE_MAP.get((st, "utr"), 0)
                    if 0 <= a <= max_pos and targets[a] == 0:
                        targets[a] = rid
                    if 0 <= b <= max_pos and targets[b] == 0:
                        targets[b] = rid
    return targets


def extract_coord_targets(
    decoder_input_ids: Sequence[int],
    labels: Sequence[int],
    max_pos: int = 30720,
    mixed_radix: bool = False,
) -> np.ndarray:
    """For each label position t, return target 1-bp coordinate int p* in [0, max_pos] if t is a digit or
    terminating separator of a coordinate in the features section (before '>'), else -100."""
    T = len(labels)
    out = np.full(T, -100, dtype=np.int64)
    in_features = True
    t = 0
    while t < T:
        ltok = int(labels[t])
        if ltok == -100 or ltok == TOK_PAD:
            break
        if ltok == TOK_GT:
            in_features = False
            t += 1
            continue
        if ltok == TOK_GENE or ltok == TOK_BOS:
            in_features = True
            t += 1
            continue
        if in_features and ltok in DIG_SET:
            prev = int(decoder_input_ids[t])
            if prev in COORD_TRIGGERS:
                k = t
                digits = []
                while k < T and int(labels[k]) in DIG_SET:
                    digits.append(str(int(labels[k]) - DIG_START))
                    k += 1
                num_s = "".join(digits)
                if not (len(num_s) > 1 and num_s[0] == "0"):
                    if mixed_radix:
                        val = int(num_s) if len(num_s) == 1 else (int(num_s[:-1]) * 6 + int(num_s[-1]))
                    else:
                        val = int(num_s)
                    if 0 <= val <= max_pos:
                        # Mark digit steps AND terminating separator right after last digit
                        end_mark = min(k + 1, T)
                        out[t:end_mark] = val
                t = k + 1
                continue
        t += 1
    return out


def encode_gsf_mixed_radix(gsf: str) -> str:
    """Convert decimal coordinates p in feature section (before '>') to mixed-radix (p // 6, p % 6) as f'{p//6}{p%6}'.
    If p < 6, e.g. 3 -> '3' (single digit r, bin 0) or if p >= 6 e.g. 24783 -> '41303'."""
    if not gsf or gsf.strip() == "<empty>":
        return gsf
    genes = []
    for gene in gsf.split("<gene>"):
        if not gene or gene == "<empty>":
            genes.append(gene)
            continue
        ftxt, sep, ptxt = gene.partition(">")
        new_feats = []
        for item in ftxt.split(";"):
            q = item.split("|")
            if len(q) >= 4 and q[0].isdigit() and q[2].isdigit():
                a, b = int(q[0]), int(q[2])
                q[0] = f"{a // 6}{a % 6}" if a >= 6 else f"{a % 6}"
                q[2] = f"{b // 6}{b % 6}" if b >= 6 else f"{b % 6}"
            new_feats.append("|".join(q))
        genes.append(";".join(new_feats) + (sep + ptxt if sep else ""))
    return "<gene>".join(genes)


def decode_gsf_mixed_radix(gsf: str) -> str:
    """Convert mixed-radix coordinate strings in GSF feature section back to standard base-10 coordinates."""
    if not gsf or gsf.strip() == "<empty>":
        return gsf
    genes = []
    for gene in gsf.split("<gene>"):
        if not gene or gene == "<empty>":
            genes.append(gene)
            continue
        ftxt, sep, ptxt = gene.partition(">")
        new_feats = []
        for item in ftxt.split(";"):
            q = item.split("|")
            if len(q) >= 4 and q[0].isdigit() and q[2].isdigit():
                for idx in (0, 2):
                    s = q[idx]
                    if len(s) == 1:
                        val = int(s)
                    else:
                        val = int(s[:-1]) * 6 + int(s[-1])
                    q[idx] = str(val)
            new_feats.append("|".join(q))
        genes.append(";".join(new_feats) + (sep + ptxt if sep else ""))
    return "<gene>".join(genes)


def parse_coord_prefixes_batch(decoder_input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministically parse coordinate prefix state (in_coord, plen, pval, mod6_pos_after_digits)
    purely from decoder_input_ids [B, T] without touching labels.

    Returns tensors on CPU/same device? Computes fast in Python over integer list or numpy and returns GPU tensors:
      active: bool[B, T]
      plen: int64[B, T] in 0..5
      pval: int64[B, T]
      is_last_mr: bool[B, T] (for A3 when prefix could be bin; not needed for A2)
    """
    dev = decoder_input_ids.device
    ids_np = decoder_input_ids.detach().cpu().numpy()
    B, T = ids_np.shape
    active = np.zeros((B, T), dtype=bool)
    plen = np.zeros((B, T), dtype=np.int64)
    pval = np.zeros((B, T), dtype=np.int64)

    for b in range(B):
        in_features = True
        in_num = False
        cur_digits: List[int] = []
        cur_val = 0
        invalid_num = False
        row = ids_np[b]
        for t in range(T):
            tok = int(row[t])
            if tok == TOK_PAD:
                break
            if tok == TOK_GT:
                in_features = False
                in_num = False
                cur_digits.clear()
                cur_val = 0
                invalid_num = False
                continue
            if tok == TOK_BOS or tok == TOK_GENE:
                in_features = True
                in_num = True
                cur_digits.clear()
                cur_val = 0
                invalid_num = False
                active[b, t] = True
                plen[b, t] = 0
                pval[b, t] = 0
                continue
            if not in_features:
                continue
            if DIG_START <= tok <= DIG_END:
                if in_num:
                    d = tok - DIG_START
                    if len(cur_digits) == 1 and cur_digits[0] == 0:
                        invalid_num = True
                    cur_digits.append(d)
                    cur_val = cur_val * 10 + d
                    if not invalid_num and 1 <= len(cur_digits) <= 5:
                        active[b, t] = True
                        plen[b, t] = len(cur_digits)
                        pval[b, t] = cur_val
                else:
                    # Digit outside triggered coord context (should not happen in valid GSF)
                    in_num = False
                    cur_digits.clear()
            else:
                # Non-digit token while in_features
                in_num = False
                cur_digits.clear()
                cur_val = 0
                invalid_num = False
                if tok in COORD_TRIGGERS:
                    in_num = True
                    active[b, t] = True
                    plen[b, t] = 0
                    pval[b, t] = 0

    return (
        torch.from_numpy(active).to(dev),
        torch.from_numpy(plen).to(dev),
        torch.from_numpy(pval).to(dev),
    )


class BinDecimalPE(nn.Module):
    """Unaliased log-spaced binary + exact decimal-period + base-10 digit embeddings per 6-bp bin."""

    def __init__(self, max_bins: int = 21506, d_out: int = 1536):
        super().__init__()
        self.max_bins = max_bins
        # 32 log-spaced binary wavelengths from 12 bp to 262,144 bp (unaliased up to >260 kb)
        pos = torch.arange(max_bins, dtype=torch.float32) * 6.0  # base coord of bin start [max_bins]
        wls_bin = torch.from_numpy(np.geomspace(12.0, 262144.0, 32).astype(np.float32))
        wls_dec = torch.tensor([10.0, 100.0, 1000.0, 10000.0, 100000.0], dtype=torch.float32)
        wls = torch.cat([wls_bin, wls_dec], dim=0)  # [37]
        angles = (2.0 * math.pi) * pos[:, None] / wls[None, :]  # [max_bins, 37]
        sin_feat = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # [max_bins, 74]
        self.register_buffer("sin_feat", sin_feat, persistent=True)

        # Base-10 digit indices for 6*j (places 10^0..10^5) + j % 5 (mod 30 cycle)
        pos_i = (torch.arange(max_bins, dtype=torch.int64) * 6)
        digs = [(pos_i // (10 ** p)) % 10 for p in range(6)]
        digs.append(torch.arange(max_bins, dtype=torch.int64) % 5)
        self.register_buffer("dig_idx", torch.stack(digs, dim=-1), persistent=True)  # [max_bins, 7]

        self.emb = nn.ModuleList([nn.Embedding(10, 32) for _ in range(6)] + [nn.Embedding(5, 32)])
        in_dim = 74 + 7 * 32  # 298
        self.proj = nn.Linear(in_dim, d_out)
        self.norm = nn.LayerNorm(d_out)
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, downsampled: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        S = downsampled.shape[1]
        d_idx = self.dig_idx[:S]
        embs = [self.emb[i](d_idx[:, i]) for i in range(7)]
        feat = torch.cat([self.sin_feat[:S]] + embs, dim=-1).to(dtype=downsampled.dtype)
        pe = self.norm(self.proj(feat)).unsqueeze(0)  # [1, S, d_out]
        return downsampled + torch.tanh(self.alpha).to(downsampled.dtype) * pe, pe


class OneBpBoundaryAdapter(nn.Module):
    """Per-offset 1-bp -> 6-bp skip connection AND dense 1-bp boundary-role predictor."""

    def __init__(self, d_enc: int = 768, d_dec: int = 1536, d_fine: int = 128, n_roles: int = N_ROLES):
        super().__init__()
        self.d_fine = d_fine
        # Offset-aware 6-bp projection: 6 separate 768 -> 128 linear maps
        self.off_w = nn.Parameter(torch.empty(6, d_enc, d_fine))
        self.off_b = nn.Parameter(torch.zeros(6, d_fine))
        nn.init.xavier_uniform_(self.off_w.view(6 * d_enc, d_fine))

        self.skip_conv = nn.Conv1d(6 * d_fine, d_dec, kernel_size=3, padding=1)
        self.skip_norm = nn.LayerNorm(d_dec)
        self.alpha_skip = nn.Parameter(torch.zeros(()))

        # 1-bp tower for fine pointer & boundary role prediction (±8 bp bidirectional receptive field + mod6 offset)
        self.conv_1bp_1 = nn.Conv1d(d_enc, d_fine, kernel_size=9, padding=4)
        self.conv_1bp_2 = nn.Conv1d(d_fine, d_fine, kernel_size=9, padding=4)
        self.mod6_emb = nn.Embedding(6, d_fine)
        self.down_proj = nn.Linear(d_dec, d_fine)
        self.norm_1bp = nn.LayerNorm(d_fine)
        self.right_edge = nn.Parameter(torch.zeros(1, 1, d_fine))
        self.role_head = nn.Linear(d_fine, n_roles)

    def forward(self, h_1bp: torch.Tensor, m_bin: torch.Tensor):
        """
        Args:
            h_1bp: [B, L, 768] where L = 6 * S
            m_bin: [B, S, 1536] (already BinDecimalPE-enriched downsampled states)
        Returns:
            m_enriched: [B, S, 1536]
            f_1bp: [B, L + 1, d_fine]
            bnd_logits: [B, L + 1, N_ROLES]
        """
        B, L, H = h_1bp.shape
        S = m_bin.shape[1]
        assert L == 6 * S, f"Expected L == 6 * S, got {L} vs {6 * S}"

        # Per-offset 1-bp skip into bin states
        h_off = h_1bp.view(B, S, 6, H)
        off_proj = torch.einsum("bsrh,rhd->bsrd", h_off, self.off_w.to(h_off.dtype)) + self.off_b.to(h_off.dtype)
        off_flat = F.gelu(off_proj).reshape(B, S, 6 * self.d_fine).transpose(1, 2)  # [B, 768, S]
        skip = self.skip_norm(self.skip_conv(off_flat).transpose(1, 2))
        skip = F.gelu(skip)
        m_enriched = m_bin + torch.tanh(self.alpha_skip).to(m_bin.dtype) * skip

        # 1-bp dense features (fused with 6-bp bin context + exact mod-6 offset) + right-edge p = L slot
        x_1bp = F.gelu(self.conv_1bp_1(h_1bp.transpose(1, 2)))
        f_local = F.gelu(self.conv_1bp_2(x_1bp)).transpose(1, 2)  # [B, L, d_fine]
        f_ctx = self.down_proj(m_enriched).repeat_interleave(6, dim=1)  # [B, L, d_fine]
        mod6 = self.mod6_emb(torch.arange(L, device=h_1bp.device) % 6).unsqueeze(0).to(f_local.dtype)
        f_core = self.norm_1bp(f_local + f_ctx + mod6)
        right = self.right_edge.expand(B, -1, -1).to(f_core.dtype) + f_core[:, -1:, :]
        f_1bp = torch.cat([f_core, right], dim=1)  # [B, L + 1, d_fine]
        bnd_logits = self.role_head(f_1bp)  # [B, L + 1, N_ROLES]
        return m_enriched, f_1bp, bnd_logits


class PrefixMarginalizer(nn.Module):
    """Exact Bayes decimal-prefix marginalizer over p in [0, max_L].

    Given coordinate logits s_coord [M, max_L + 1] and prefix state (plen [M], pval [M]), computes
    action log-probabilities log P_ptr(a | pi) for a in {0..9 digits, 10=stop}, exact up to mask precision.
    """

    def __init__(self, max_L: int = 30720):
        super().__init__()
        self.max_L = max_L
        prefix_id = torch.full((6, max_L + 1), -1, dtype=torch.int32)
        next_act = torch.full((6, max_L + 1), -1, dtype=torch.int8)

        for p in range(max_L + 1):
            s = str(p)
            n = len(s)
            prefix_id[0, p] = 0
            next_act[0, p] = ord(s[0]) - 48
            for plen in range(1, 6):
                if n < plen:
                    continue
                elif n == plen:
                    prefix_id[plen, p] = int(s)
                    next_act[plen, p] = 10  # stop
                else:
                    prefix_id[plen, p] = int(s[:plen])
                    next_act[plen, p] = ord(s[plen]) - 48

        self.register_buffer("prefix_id", prefix_id, persistent=False)
        self.register_buffer("next_act", next_act, persistent=False)

    def marginalize(self, logits_coord: torch.Tensor, plen: torch.Tensor, pval: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute log_p_act [M, 11] and has_act bool[M, 11] in float32."""
        # Clamp pval >= 0 safely for mask match; invalid prefix gives has_act=False
        pid_mat = self.prefix_id[plen]  # [M, L+1]
        act_mat = self.next_act[plen]   # [M, L+1]
        valid_pos = (pid_mat == pval[:, None].to(torch.int32))  # [M, L+1]

        log_s = []
        has_l = []
        neg_inf = logits_coord.new_full((), -1e9)
        for a in range(11):
            mask_a = valid_pos & (act_mat == a)
            has_a = mask_a.any(dim=-1)  # [M]
            # Avoid empty row inside logsumexp: put 0 at col 0 when empty, then overwrite with -30.0 via torch.where
            safe_logits = logits_coord.masked_fill(~mask_a, -1e9)
            lse_a = torch.logsumexp(safe_logits, dim=-1)
            log_s.append(torch.where(has_a, lse_a, torch.full_like(lse_a, -1e9)))
            has_l.append(has_a)

        raw = torch.stack(log_s, dim=-1)    # [M, 11]
        has_act = torch.stack(has_l, dim=-1)  # [M, 11]
        has_any = has_act.any(dim=-1, keepdim=True)  # [M, 1]
        log_z = torch.logsumexp(raw.masked_fill(~has_act, -1e9), dim=-1, keepdim=True)
        log_p = raw - log_z
        log_p = torch.where(has_act & has_any, log_p, torch.full_like(log_p, -30.0))
        return log_p, has_act


def fuse_poe_logits(
    lm_logits_flat: torch.Tensor,
    log_p_act: torch.Tensor,
    has_act: torch.Tensor,
    plen: torch.Tensor,
    w_poe_vec: torch.Tensor,
) -> torch.Tensor:
    """Fuse per-plen pointer action log-probs into active LM logits [M, V], preserving digit mass."""
    out = lm_logits_flat.float()
    M, V = out.shape
    w = w_poe_vec.float()[plen].unsqueeze(-1)  # [M, 1]
    dig_slice = out[:, DIG_START:DIG_END + 1]  # [M, 10]
    lp_dig = log_p_act[:, :10]                  # [M, 10]
    has_dig = has_act[:, :10]                   # [M, 10]
    has_stop = has_act[:, 10:11]                # [M, 1]
    has_any_dig = has_dig.any(dim=-1, keepdim=True)  # [M, 1]
    is_p0 = (plen == 0).unsqueeze(-1)                # [M, 1]

    base_dig_lse = torch.logsumexp(dig_slice, dim=-1, keepdim=True)
    fused_raw = (dig_slice + w * lp_dig).masked_fill(~has_dig, -1e9)
    # Safe finite logsumexp input on rows with zero valid digits
    fused_safe = torch.where(has_any_dig, fused_raw, torch.zeros_like(fused_raw))
    fused_lse = torch.logsumexp(fused_safe, dim=-1, keepdim=True)
    renorm_dig = fused_raw - fused_lse + base_dig_lse
    new_dig = torch.where(has_dig & has_any_dig, renorm_dig, torch.full_like(dig_slice, -1e4))

    non_dig_mask = torch.ones((1, V), dtype=torch.bool, device=out.device)
    non_dig_mask[0, DIG_START:DIG_END + 1] = False
    invalid_stop_mask = (~is_p0) & (~has_stop) & has_any_dig
    stop_shift = torch.where(
        invalid_stop_mask,
        torch.full_like(has_stop, -1e4, dtype=out.dtype),
        torch.zeros_like(has_stop, dtype=out.dtype),
    )

    fused = out + stop_shift * non_dig_mask.to(out.dtype)
    fused[:, DIG_START:DIG_END + 1] = new_dig
    return fused


class Explicit1bpPointerHead(nn.Module):
    """Decomposed [M, L + 1] 1-bp coordinate pointer logits = bin_score + fine_1bp_score + boundary_role_score."""

    def __init__(self, d_dec: int = 1536, d_fine: int = 128, d_kbin: int = 128, d_kfine: int = 64, n_roles: int = N_ROLES):
        super().__init__()
        self.scale_bin = d_kbin ** -0.5
        self.scale_fine = d_kfine ** -0.5
        self.k_bin_proj = nn.Linear(d_dec, d_kbin)
        self.q_bin_proj = nn.Linear(d_dec, d_kbin)
        self.k_fine_proj = nn.Linear(d_fine, d_kfine)
        self.q_fine_proj = nn.Linear(d_dec, d_kfine)
        self.q_role_proj = nn.Linear(d_dec, n_roles)

    def precompute_keys(self, m_enriched: torch.Tensor, f_1bp: torch.Tensor):
        k_bin = self.k_bin_proj(m_enriched)   # [B, S, 128]
        k_fine = self.k_fine_proj(f_1bp)      # [B, L + 1, 64]
        return k_bin, k_fine

    def score_batch_item(
        self,
        dec_h_act: torch.Tensor,
        k_bin_b: torch.Tensor,
        k_fine_b: torch.Tensor,
        bnd_logits_b: torch.Tensor,
    ) -> torch.Tensor:
        """Compute [m, L + 1] float32 logits for one sample's active coordinate steps."""
        qb = (self.q_bin_proj(dec_h_act) * self.scale_bin).float()
        qf = (self.q_fine_proj(dec_h_act) * self.scale_fine).float()
        qr = self.q_role_proj(dec_h_act).float()

        s_bin = qb @ k_bin_b.float().transpose(0, 1)  # [m, S]
        s_bin_1bp = s_bin.repeat_interleave(6, dim=-1)  # [m, L]
        s_bin_pad = torch.cat([s_bin_1bp, s_bin[:, -1:]], dim=-1)  # [m, L + 1]

        s_fine = qf @ k_fine_b.float().transpose(0, 1)          # [m, L + 1]
        s_role = 0.25 * (qr @ F.log_softmax(bnd_logits_b.detach().float(), dim=-1).transpose(0, 1))  # [m, L + 1]
        return s_bin_pad + s_fine + s_role


class LocalBinGather(nn.Module):
    """For Arm A3 (mixed-radix): inject local 3-bin + 6-offset features right before predicting r = p % 6."""

    def __init__(self, d_dec: int = 1536, d_fine: int = 128):
        super().__init__()
        in_dim = 3 * d_dec + 6 * d_fine
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_dec),
            nn.GELU(),
            nn.Linear(d_dec, d_dec),
        )
        self.norm = nn.LayerNorm(d_dec)
        self.alpha = nn.Parameter(torch.zeros(()))

    def gather(self, m_enriched: torch.Tensor, f_1bp: torch.Tensor, bin_ids: torch.Tensor) -> torch.Tensor:
        """Gather local context around bin_ids [M] -> [M, d_dec] for a single batch item (B index handled by caller)."""
        # m_enriched_b: [S, d_dec], f_1bp_b: [L + 1, d_fine]
        S, D = m_enriched.shape
        DF = f_1bp.shape[1]
        j = bin_ids.clamp(0, S - 1)
        jm = (j - 1).clamp(0, S - 1)
        jp = (j + 1).clamp(0, S - 1)
        m_ctx = torch.cat([m_enriched[jm], m_enriched[j], m_enriched[jp]], dim=-1)  # [M, 3*D]
        base = j.unsqueeze(-1) * 6 + torch.arange(6, device=j.device).unsqueeze(0)  # [M, 6]
        base = base.clamp(0, f_1bp.shape[0] - 1)
        f_ctx = f_1bp[base].reshape(len(j), 6 * DF)  # [M, 6*DF]
        feat = torch.cat([m_ctx, f_ctx], dim=-1)
        return self.norm(self.proj(feat))


class Step2CoordModel(nn.Module):
    """Unified wrapper around B6TransgenicForConditionalGeneration supporting A0, A1, A2, A3 in de novo mode."""

    def __init__(self, base_model: nn.Module, arm: str, max_L: int = 30720, zero_init_poe: bool = False):
        super().__init__()
        if arm not in STEP2_ARMS:
            raise ValueError(f"Unknown Step 2 arm: {arm!r}")
        self.base = base_model
        self.arm = arm
        self.max_L = max_L
        self.vocab_size = base_model.config.vocab_size
        d_enc = getattr(base_model.config, "encoder_d_model", base_model.config.d_model)
        d_dec = getattr(base_model.config, "decoder_d_model", d_enc * 2)

        if arm != "A0_ctrl_cont":
            self.bin_pe = BinDecimalPE(max_bins=max(5120, max_L // 6 + 16), d_out=d_dec)
            self.adapter = OneBpBoundaryAdapter(d_enc=d_enc, d_dec=d_dec, d_fine=128, n_roles=N_ROLES)

        if arm == "A1_pe_skip_ptr_attn" or arm == "A3_mixed_radix_bin_offset":
            # Disable decoder layerdrop so cross-attention layers 8..11 are always present for pointer supervision
            self.base.transgenic.decoder.layerdrop = 0.0

        if arm == "A2_explicit_1bp_ptr_poe":
            self.ptr_head = Explicit1bpPointerHead(d_dec=d_dec, d_fine=128, d_kbin=128, d_kfine=64, n_roles=N_ROLES)
            self.marg = PrefixMarginalizer(max_L=max_L)
            # Per-prefix-length (plen 0..5) softplus(beta_poe) weight on pointer action log-probs
            if zero_init_poe:
                init_beta = [-30.0] * 6
            else:
                init_beta = [math.log(math.expm1(v)) for v in (0.15, 0.35, 0.75, 1.0, 1.0, 1.0)]
            self.beta_poe = nn.Parameter(torch.tensor(init_beta, dtype=torch.float32))

        if arm == "A3_mixed_radix_bin_offset":
            self.bin_gather = LocalBinGather(d_dec=d_dec, d_fine=128)

    @property
    def w_poe(self) -> torch.Tensor:
        return F.softplus(self.beta_poe)

    def encode_features(self, input_ids: torch.Tensor, evidence_tracks: torch.Tensor) -> Dict[str, torch.Tensor]:
        enc_out = self.base.get_encoder()(input_ids, evidence_tracks=evidence_tracks)
        h_1bp = enc_out.last_hidden_state
        m0 = self.base.transgenic.downsample_states(h_1bp)
        if self.arm == "A0_ctrl_cont":
            return {"m_enriched": m0}
        m_pe, pe_raw = self.bin_pe(m0)
        m_enriched, f_1bp, bnd_logits = self.adapter(h_1bp, m_pe)
        feats = {"m_enriched": m_enriched, "f_1bp": f_1bp, "bnd_logits": bnd_logits}
        if self.arm == "A2_explicit_1bp_ptr_poe":
            k_bin, k_fine = self.ptr_head.precompute_keys(m_enriched + pe_raw.to(m_enriched.dtype), f_1bp)
            feats["k_bin"] = k_bin
            feats["k_fine"] = k_fine
        return feats

    def _compute_bnd_loss(self, bnd_logits: torch.Tensor, bnd_targets: torch.Tensor) -> torch.Tensor:
        w = bnd_logits.new_tensor([0.05, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0], dtype=torch.float32)
        return F.cross_entropy(bnd_logits.float().view(-1, N_ROLES), bnd_targets.view(-1), weight=w)

    def _compute_attn_6bp_loss(self, cross_attentions, coord_targets: torch.Tensor, plen: torch.Tensor) -> torch.Tensor:
        """Supervise top cross-attention layers heads 0,1 on j* = p* // 6 using NLL on active p0 steps."""
        cas = [ca for ca in (cross_attentions or ()) if ca is not None]
        valid = (coord_targets >= 0) & (plen == 0)
        if not valid.any() or not cas:
            return plen.new_zeros((), dtype=torch.float32)
        top_cas = cas[-4:]
        j_star = (coord_targets[valid] // 6).clamp(max=top_cas[-1].shape[-1] - 1)
        losses = []
        for ca in top_cas:
            B, H, T, S = ca.shape
            w_h = ca[:, :2, :, :].float().permute(0, 2, 1, 3).reshape(B * T, 2, S)[valid.view(-1)]  # [M, 2, S]
            tgt_prob = torch.gather(w_h, 2, j_star.view(-1, 1, 1).expand(-1, 2, 1)).clamp(min=1e-7)
            losses.append(-torch.log(tgt_prob).mean())
        return torch.stack(losses).mean() if losses else plen.new_zeros((), dtype=torch.float32)

    def forward_train(
        self,
        input_ids: torch.Tensor,
        evidence_tracks: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        labels: torch.Tensor,
        bnd_targets: Optional[torch.Tensor] = None,
        coord_targets: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        from transgenic.model.modeling_b6 import b5_gsf_loss

        feats = self.encode_features(input_ids, evidence_tracks)
        m_enriched = feats["m_enriched"]
        B, S, _ = m_enriched.shape
        cross_mask = torch.ones((B, S), device=m_enriched.device)

        need_attns = self.arm in ("A1_pe_skip_ptr_attn", "A3_mixed_radix_bin_offset")
        dec_out = self.base.transgenic.decoder(
            input_ids=decoder_input_ids,
            encoder_hidden_states=m_enriched,
            encoder_attention_mask=cross_mask,
            use_cache=False,
            output_attentions=need_attns,
        )
        dec_h = dec_out.last_hidden_state  # [B, T, D]
        lm_logits = self.base.lm_head(dec_h) + self.base.final_logits_bias  # [B, T, V]

        loss_bnd = m_enriched.new_zeros((), dtype=torch.float32)
        loss_ptr = m_enriched.new_zeros((), dtype=torch.float32)

        if self.arm != "A0_ctrl_cont" and bnd_targets is not None:
            loss_bnd = self._compute_bnd_loss(feats["bnd_logits"], bnd_targets)

        active, plen, pval = parse_coord_prefixes_batch(decoder_input_ids)

        if self.arm == "A1_pe_skip_ptr_attn" and coord_targets is not None:
            loss_ptr = self._compute_attn_6bp_loss(dec_out.cross_attentions, coord_targets, plen)

        elif self.arm == "A3_mixed_radix_bin_offset":
            if coord_targets is not None:
                loss_ptr = self._compute_attn_6bp_loss(dec_out.cross_attentions, coord_targets, plen)
            # In A3, when inside a number and previous tokens encode bin j = p // 6, apply LocalBinGather residual
            # Specifically on mixed-radix, we trigger bin_gather when active & plen >= 1 and pval <= 5120
            a3_mask = active & (plen >= 1) & (pval <= S)
            if a3_mask.any():
                dec_h_mod = dec_h.clone()
                for b in range(B):
                    bm = a3_mask[b]
                    if bm.any():
                        gathered = self.bin_gather.gather(feats["m_enriched"][b], feats["f_1bp"][b], pval[b, bm])
                        dec_h_mod[b, bm] = dec_h_mod[b, bm] + torch.tanh(self.bin_gather.alpha).to(dec_h.dtype) * gathered.to(dec_h.dtype)
                lm_logits = self.base.lm_head(dec_h_mod) + self.base.final_logits_bias

        elif self.arm == "A2_explicit_1bp_ptr_poe":
            lm_logits_f = lm_logits.float()
            ptr_losses = []
            w_poe = self.w_poe
            for b in range(B):
                act_b = active[b]
                if not act_b.any():
                    continue
                act_idx = torch.nonzero(act_b, as_tuple=False).squeeze(-1)
                k_bin_b = feats["k_bin"][b]
                k_fine_b = feats["k_fine"][b]
                bnd_b = feats["bnd_logits"][b]
                # Chunk active steps in blocks of 256 to bound peak VRAM
                for s0 in range(0, len(act_idx), 256):
                    sub_idx = act_idx[s0:s0 + 256]
                    dec_sub = dec_h[b, sub_idx]
                    plen_sub = plen[b, sub_idx]
                    pval_sub = pval[b, sub_idx]
                    sc_sub = self.ptr_head.score_batch_item(dec_sub, k_bin_b, k_fine_b, bnd_b)
                    if coord_targets is not None:
                        ct_sub = coord_targets[b, sub_idx]
                        valid_ct = ct_sub >= 0
                        if valid_ct.any():
                            ptr_losses.append(F.cross_entropy(sc_sub[valid_ct], ct_sub[valid_ct]))
                    if float(w_poe.max().detach()) > 1e-6:
                        lp_act, has_act = self.marg.marginalize(sc_sub, plen_sub, pval_sub)
                        lm_logits_f[b, sub_idx] = fuse_poe_logits(
                            lm_logits_f[b, sub_idx], lp_act, has_act, plen_sub, w_poe
                        )
            lm_logits = lm_logits_f
            if ptr_losses:
                loss_ptr = torch.stack(ptr_losses).mean()

        loss_gsf = b5_gsf_loss(lm_logits.float(), labels, self.vocab_size)
        if self.arm == "A0_ctrl_cont":
            total_loss = loss_gsf
        elif self.arm == "A1_pe_skip_ptr_attn" or self.arm == "A3_mixed_radix_bin_offset":
            total_loss = loss_gsf + 0.5 * loss_bnd + 0.5 * loss_ptr
        else:  # A2_explicit_1bp_ptr_poe
            total_loss = loss_gsf + 1.0 * loss_bnd + 1.0 * loss_ptr

        out_dict = {
            "loss": total_loss,
            "loss_gsf": loss_gsf.detach(),
            "loss_bnd": loss_bnd.detach(),
            "loss_ptr": loss_ptr.detach(),
            "logits": lm_logits,
            "feats": feats,
            "dec_h": dec_h.detach(),
        }
        if (not self.training) and need_attns and dec_out.cross_attentions:
            cas_eval = [ca for ca in dec_out.cross_attentions if ca is not None]
            if cas_eval:
                out_dict["top_cross_attn"] = cas_eval[-1][:, :2].detach()
        return out_dict

    @torch.no_grad()
    def forward_decode_step(
        self,
        full_decoder_input_ids: torch.Tensor,
        feats: Dict[str, torch.Tensor],
        past_key_values=None,
        use_cache: bool = True,
    ) -> Tuple[torch.Tensor, object]:
        """Single autoregressive decode step (or prefix evaluation) returning next_token_logits [B, V] & past_kv."""
        B, S, _ = feats["m_enriched"].shape
        cross_mask = torch.ones((B, S), device=feats["m_enriched"].device)
        if use_cache and past_key_values is not None and past_key_values.get_seq_length() > 0:
            step_ids = full_decoder_input_ids[:, -1:]
        else:
            step_ids = full_decoder_input_ids

        dec_out = self.base.transgenic.decoder(
            input_ids=step_ids,
            encoder_hidden_states=feats["m_enriched"],
            encoder_attention_mask=cross_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=False,
        )
        last_h = dec_out.last_hidden_state[:, -1:, :]  # [B, 1, D]
        logits = (self.base.lm_head(last_h) + self.base.final_logits_bias)[:, 0, :].float()  # [B, V]
        new_kv = dec_out.past_key_values

        if self.arm in ("A2_explicit_1bp_ptr_poe", "A3_mixed_radix_bin_offset"):
            active, plen, pval = parse_coord_prefixes_batch(full_decoder_input_ids)
            act_last = active[:, -1]
            plen_last = plen[:, -1]
            pval_last = pval[:, -1]

            if self.arm == "A3_mixed_radix_bin_offset":
                a3_m = act_last & (plen_last >= 1) & (pval_last <= S)
                if a3_m.any():
                    last_h_mod = last_h.clone()
                    for b in range(B):
                        if a3_m[b]:
                            gathered = self.bin_gather.gather(
                                feats["m_enriched"][b], feats["f_1bp"][b], pval_last[b:b+1]
                            )
                            last_h_mod[b, 0] = last_h_mod[b, 0] + torch.tanh(self.bin_gather.alpha).to(last_h.dtype) * gathered[0].to(last_h.dtype)
                    logits = (self.base.lm_head(last_h_mod) + self.base.final_logits_bias)[:, 0, :].float()

            elif self.arm == "A2_explicit_1bp_ptr_poe":
                w_poe = self.w_poe
                if float(w_poe.max().detach()) > 1e-8 and act_last.any():
                    for b in range(B):
                        if act_last[b]:
                            sc_b = self.ptr_head.score_batch_item(
                                last_h[b], feats["k_bin"][b], feats["k_fine"][b], feats["bnd_logits"][b]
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
        eos_token_id: int = TOK_EOS,
        pad_token_id: int = TOK_PAD,
        num_beams: int = 2,
        max_length: int = 2048,
        use_cache: bool = True,
    ) -> List[int]:
        """Exact deterministic KV-cached beam search matching HuggingFace LogitsProcessorList contract."""
        dev = input_ids.device
        feats = self.encode_features(input_ids, evidence_tracks)
        # Expand precomputed encoder features for beam search (B == 1)
        assert input_ids.shape[0] == 1
        feats_beam = {k: v.expand(num_beams, *v.shape[1:]) for k, v in feats.items()}

        sequences = torch.full((num_beams, 1), eos_token_id, dtype=torch.long, device=dev)
        beam_scores = torch.zeros((num_beams,), dtype=torch.float32, device=dev)
        if num_beams > 1:
            beam_scores[1:] = -1e9  # Only beam 0 active at step 0

        past_kv = None
        done = [[] for _ in range(1)]
        V = self.vocab_size
        finished_hyps: List[Tuple[float, List[int]]] = []

        for step in range(max_length - 1):
            next_logits, past_kv = self.forward_decode_step(
                sequences, feats_beam, past_key_values=past_kv if use_cache else None, use_cache=use_cache
            )
            next_scores = F.log_softmax(next_logits, dim=-1)
            next_scores = logits_processor(sequences, next_scores)

            cand_scores = (next_scores + beam_scores[:, None]).view(-1)  # [num_beams * V]
            topk_scores, topk_idx = torch.topk(cand_scores, k=2 * num_beams, dim=-1)

            next_seqs = []
            next_b_scores = []
            reorder_idx = []
            for sc, flat_id in zip(topk_scores.tolist(), topk_idx.tolist()):
                b_i = flat_id // V
                tok_id = flat_id % V
                if tok_id == eos_token_id:
                    hyp = sequences[b_i].tolist() + [eos_token_id]
                    # Compare normalized or unnormalized log-prob? Standard HF beam search length_penalty=1.0: score / len**1.0
                    # Check length normalization matching HF (B6 uses default GenerationConfig length_penalty=1.0)
                    finished_hyps.append((sc / float(len(hyp)), hyp))
                else:
                    if len(next_seqs) < num_beams:
                        next_seqs.append(torch.cat([sequences[b_i], torch.tensor([tok_id], device=dev)]))
                        next_b_scores.append(sc)
                        reorder_idx.append(b_i)
                if len(next_seqs) == num_beams and len(finished_hyps) >= num_beams:
                    # Also verify stopping condition: worst active beam / (cur_len+1) <= worst finished hyp
                    pass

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
            # Early stop matching HF beam search (upper bound at max_length <= worst of top-k finished hyps)
            if len(finished_hyps) >= num_beams:
                top_fins = sorted(finished_hyps, key=lambda x: x[0], reverse=True)[:num_beams]
                worst_fin = top_fins[-1][0]
                best_active_ub = float(beam_scores[0]) / float(max_length)
                if best_active_ub <= worst_fin:
                    break

        if finished_hyps:
            best_hyp = max(finished_hyps, key=lambda x: x[0])[1]
            return best_hyp
        return sequences[0].tolist() + [eos_token_id]
