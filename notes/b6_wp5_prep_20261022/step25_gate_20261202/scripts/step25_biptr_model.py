"""Step 2.5 & Step 3 Bidirectional Helixer-in-TransGenic + 1-bp Pointer PoE + Canonicalizer.

Unifies:
1. canonicalize_gsf_v1: deduplicates identical features (modulo ID), prunes orphan features,
   deduplicates isoform plans, and filters empty transcripts/genes prior to txnum normalization.
2. BinDecimalPE (up to 129kb+) + OneBpBiPtrAdapter:
   - Per-offset 1-bp -> 6-bp skip connection (zero-init gate)
   - Bidirectional dilated ResConv1d (d=1,2,4) + 2-layer BiGRU encoder context
   - Zero-init bidirectional 6-bp bin context residual into decoder encoder_hidden_states
   - Dense 11-class Helixer-equivalent 1-bp segmentation head (seg_head: intergenic, +/-UTR,
     +/-intron, +/-CDS phases 0/1/2)
   - Dense 11-class 1-bp boundary role head (role_head: start, stop, donor, acceptor, utr)
3. Multi-tier Explicit1bpPointerHead + PrefixMarginalizer (dynamic slice up to max_L=129024, 6 digits)
   + PoE fusion preserving digit mass and supporting both De Novo and Evidence+Chains modes.
"""
from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt_utils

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

# Helixer-equivalent 11-class dense 1-bp segmentation taxonomy
SEG_INTERGENIC = 0
SEG_UTR_POS = 1
SEG_UTR_NEG = 2
SEG_INTRON_POS = 3
SEG_INTRON_NEG = 4
SEG_CDS_POS_0 = 5  # +5,+6,+7 => + strand CDS phase 0,1,2
SEG_CDS_NEG_0 = 8  # +8,+9,+10 => - strand CDS phase 0,1,2
N_SEG = 11

MAX_DIGITS = 6
_FTYPE_RE = re.compile(r"\d+$")


def canonicalize_gsf_v1(gsf: str) -> str:
    """Canonicalize decoded/target GSF before txnum normalization.

    Fixes txnum refusals caused by:
    - duplicate feature declarations with identical (ftype_prefix, start, end, strand, phase)
    - orphan/unused features declared before '>' not referenced by any transcript plan
    - duplicate isoform plans or duplicate feature refs within a transcript plan
    """
    if not gsf or gsf.strip() == "<empty>":
        return "<empty>"

    kept_genes: List[str] = []
    for gblock in gsf.strip().split("<gene>"):
        if not gblock or gblock == "<empty>" or ">" not in gblock:
            continue
        ftxt, _, ptxt = gblock.partition(">")
        if not ftxt.strip() or not ptxt.strip():
            continue

        seen_content: Dict[Tuple[str, str, str, str, Tuple[str, ...]], str] = {}
        remap: Dict[str, str] = {}
        canon_feats: Dict[str, str] = {}
        feat_order: List[str] = []

        for raw_item in ftxt.split(";"):
            raw_item = raw_item.strip()
            if not raw_item:
                continue
            q = raw_item.split("|")
            if len(q) < 4:
                continue
            start_s, name, end_s, strand = q[0], q[1], q[2], q[3]
            extra = tuple(q[4:])
            ftype = _FTYPE_RE.sub("", name)
            sig = (ftype, start_s, end_s, strand, extra)
            if sig in seen_content:
                remap[name] = seen_content[sig]
            else:
                seen_content[sig] = name
                remap[name] = name
                canon_feats[name] = raw_item
                feat_order.append(name)

        if not canon_feats:
            continue

        kept_plans: List[List[str]] = []
        seen_plan_keys = set()
        for raw_pl in ptxt.split(";"):
            raw_pl = raw_pl.strip()
            if not raw_pl:
                continue
            remapped: List[str] = []
            seen_in_pl = set()
            for fn in raw_pl.split("|"):
                fn = fn.strip()
                if not fn:
                    continue
                cfn = remap.get(fn, fn)
                if cfn in canon_feats and cfn not in seen_in_pl:
                    remapped.append(cfn)
                    seen_in_pl.add(cfn)
            if not remapped:
                continue
            pkey = tuple(remapped)
            if pkey not in seen_plan_keys:
                seen_plan_keys.add(pkey)
                kept_plans.append(remapped)

        if not kept_plans:
            continue

        referenced = {fn for pl in kept_plans for fn in pl}
        final_feat_items = [canon_feats[fn] for fn in feat_order if fn in referenced]
        if not final_feat_items:
            continue

        feat_sec = ";".join(final_feat_items)
        plan_sec = ";".join("|".join(pl) for pl in kept_plans)
        kept_genes.append(f"{feat_sec}>{plan_sec}")

    if not kept_genes:
        return "<empty>"
    return "<gene>".join(kept_genes)


def parse_gsf_quick(gsf: str):
    """Parse window-frame GSF into [(feats_dict, plans_list)] without external dependencies."""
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
    """Return int64[max_pos + 1] target boundary role IDs (0..10) for dense supervision."""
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


def extract_seg_targets(gsf: str, seq_len: int = 30720) -> np.ndarray:
    """Return int64[seq_len] dense 11-class Helixer-equivalent 1-bp segmentation targets (0..10)."""
    seg = np.zeros(seq_len, dtype=np.int64)
    parsed = parse_gsf_quick(gsf)
    if not parsed:
        return seg

    for feats, plans in parsed:
        for pl in plans:
            exons = [feats[n] for n in pl if n in feats]
            if not exons:
                continue
            strands = {st for _, _, st in exons}
            if len(strands) != 1:
                continue
            st = next(iter(strands))
            if st not in ("+", "-"):
                continue
            utr_cls = SEG_UTR_POS if st == "+" else SEG_UTR_NEG
            intron_cls = SEG_INTRON_POS if st == "+" else SEG_INTRON_NEG

            # 1. UTRs (fill intergenic positions)
            for n in pl:
                if n in feats and not n.startswith("CDS"):
                    a, b, _ = feats[n]
                    a0, b0 = max(0, a), min(seq_len, b)
                    if b0 > a0:
                        sl = seg[a0:b0]
                        sl[sl == SEG_INTERGENIC] = utr_cls

            # 2. Introns strictly between sorted exon features (where still intergenic)
            sorted_ex = sorted(exons, key=lambda x: (x[0], x[1]))
            for e1, e2 in zip(sorted_ex[:-1], sorted_ex[1:]):
                ia, ib = max(0, e1[1]), min(seq_len, e2[0])
                if ib > ia:
                    sl = seg[ia:ib]
                    sl[sl == SEG_INTERGENIC] = intron_cls

            # 3. Coding sequence reading frame phases 0, 1, 2 in transcript 5'->3' order
            cds_names = [n for n in pl if n in feats and n.startswith("CDS")]
            if cds_names:
                minus = st == "-"
                ordered_cds = sorted(cds_names, key=lambda n: feats[n][0], reverse=minus)
                cum = 0
                for name in ordered_cds:
                    a, b, _ = feats[name]
                    if b <= a:
                        continue
                    a0, b0 = max(0, a), min(seq_len, b)
                    if b0 > a0:
                        if not minus:
                            k = cum + np.arange(a0 - a, b0 - a, dtype=np.int64)
                            seg[a0:b0] = SEG_CDS_POS_0 + (k % 3)
                        else:
                            pos = np.arange(a0, b0, dtype=np.int64)
                            k = cum + (b - 1 - pos)
                            seg[a0:b0] = SEG_CDS_NEG_0 + (k % 3)
                    cum += b - a

    return seg


def extract_coord_targets(
    decoder_input_ids: Sequence[int],
    labels: Sequence[int],
    max_pos: int = 30720,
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
                    val = int(num_s)
                    if 0 <= val <= max_pos:
                        end_mark = min(k + 1, T)
                        out[t:end_mark] = val
                t = k + 1
                continue
        t += 1
    return out


def parse_coord_prefixes_batch(
    decoder_input_ids: torch.Tensor,
    max_digits: int = MAX_DIGITS,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministically parse decimal coordinate prefix state purely from decoder_input_ids [B, T].

    Returns on decoder_input_ids.device:
      active: bool[B, T]
      plen: int64[B, T] in 0..max_digits
      pval: int64[B, T]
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
                    if not invalid_num and 1 <= len(cur_digits) <= max_digits:
                        active[b, t] = True
                        plen[b, t] = len(cur_digits)
                        pval[b, t] = cur_val
                else:
                    in_num = False
                    cur_digits.clear()
            else:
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
        pos = torch.arange(max_bins, dtype=torch.float32) * 6.0
        wls_bin = torch.from_numpy(np.geomspace(12.0, 262144.0, 32).astype(np.float32))
        wls_dec = torch.tensor([10.0, 100.0, 1000.0, 10000.0, 100000.0], dtype=torch.float32)
        wls = torch.cat([wls_bin, wls_dec], dim=0)  # [37]
        angles = (2.0 * math.pi) * pos[:, None] / wls[None, :]
        sin_feat = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # [max_bins, 74]
        self.register_buffer("sin_feat", sin_feat, persistent=True)

        pos_i = torch.arange(max_bins, dtype=torch.int64) * 6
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


class _DilatedResBlock1d(nn.Module):
    """Bidirectional dilated Conv1d residual block for 1-bp feature refinement."""

    def __init__(self, channels: int, kernel_size: int = 7, dilation: int = 1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.gn1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.gn2 = nn.GroupNorm(8, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.gelu(x + h)


class OneBpBiPtrAdapter(nn.Module):
    """Per-offset 1-bp -> 6-bp skip + Bidirectional Dilated ResConv1d + 2-layer BiGRU + dual dense heads."""

    def __init__(
        self,
        d_enc: int = 768,
        d_dec: int = 1536,
        d_fine: int = 128,
        n_roles: int = N_ROLES,
        n_seg: int = N_SEG,
    ):
        super().__init__()
        self.d_fine = d_fine
        # Per-offset 1-bp -> 6-bp bin skip (zero-init gate)
        self.off_w = nn.Parameter(torch.empty(6, d_enc, d_fine))
        self.off_b = nn.Parameter(torch.zeros(6, d_fine))
        nn.init.xavier_uniform_(self.off_w.view(6 * d_enc, d_fine))

        self.skip_conv = nn.Conv1d(6 * d_fine, d_dec, kernel_size=3, padding=1)
        self.skip_norm = nn.LayerNorm(d_dec)
        self.alpha_skip = nn.Parameter(torch.zeros(()))

        # Bidirectional 1-bp tower: Conv1d projection -> dilated ResConv1d (1,2,4) -> 2-layer BiGRU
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

        # Bidirectional 6-bp bin context residual into m_enriched (zero-init gate)
        self.bi_bin_proj = nn.Linear(6 * d_fine, d_dec)
        self.bi_bin_norm = nn.LayerNorm(d_dec)
        self.alpha_bi_bin = nn.Parameter(torch.zeros(()))

        self.mod6_emb = nn.Embedding(6, d_fine)
        self.down_proj = nn.Linear(d_dec, d_fine)
        self.norm_1bp = nn.LayerNorm(d_fine)
        self.right_edge = nn.Parameter(torch.zeros(1, 1, d_fine))

        self.role_head = nn.Linear(d_fine, n_roles)
        self.seg_head = nn.Linear(d_fine, n_seg)

    def _run_bi_tower(self, h_1bp: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.conv_in(h_1bp.transpose(1, 2)))  # [B, d_fine, L]
        for blk in self.res_blocks:
            x = blk(x)
        seq = x.transpose(1, 2)  # [B, L, d_fine]
        # GRU runs cleanly in native bf16/fp16/fp32
        self.bigru.flatten_parameters()
        gru_out, _ = self.bigru(seq)  # [B, L, 2*d_fine]
        return self.bi_norm(seq + self.bi_proj(gru_out))

    def forward(
        self,
        h_1bp: torch.Tensor,
        m_bin: torch.Tensor,
        grad_ckpt_long: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, H = h_1bp.shape
        S = m_bin.shape[1]
        assert L == 6 * S, f"Expected L == 6 * S, got {L} vs {6 * S}"

        # 1. Per-offset 1-bp skip into bin states
        h_off = h_1bp.view(B, S, 6, H)
        off_proj = torch.einsum("bsrh,rhd->bsrd", h_off, self.off_w.to(h_off.dtype)) + self.off_b.to(h_off.dtype)
        off_flat = F.gelu(off_proj).reshape(B, S, 6 * self.d_fine).transpose(1, 2)
        skip = F.gelu(self.skip_norm(self.skip_conv(off_flat).transpose(1, 2)))

        # 2. Bidirectional 1-bp ResConv + 2-layer BiGRU
        if self.training and grad_ckpt_long and L > 65536 and h_1bp.requires_grad:
            f_bi = ckpt_utils.checkpoint(self._run_bi_tower, h_1bp, use_reentrant=False)
        else:
            f_bi = self._run_bi_tower(h_1bp)

        bi_6bp = F.gelu(self.bi_bin_norm(self.bi_bin_proj(f_bi.view(B, S, 6 * self.d_fine))))
        m_enriched = (
            m_bin
            + torch.tanh(self.alpha_skip).to(m_bin.dtype) * skip
            + torch.tanh(self.alpha_bi_bin).to(m_bin.dtype) * bi_6bp
        )

        # 3. Fused 1-bp representation + dense seg & boundary heads
        f_ctx = self.down_proj(m_enriched).repeat_interleave(6, dim=1)
        mod6 = self.mod6_emb(torch.arange(L, device=h_1bp.device) % 6).unsqueeze(0).to(f_bi.dtype)
        f_core = self.norm_1bp(f_bi + f_ctx + mod6)  # [B, L, d_fine]
        seg_logits = self.seg_head(f_core)           # [B, L, N_SEG]

        right = self.right_edge.expand(B, -1, -1).to(f_core.dtype) + f_core[:, -1:, :]
        f_1bp = torch.cat([f_core, right], dim=1)    # [B, L + 1, d_fine]
        bnd_logits = self.role_head(f_1bp)           # [B, L + 1, N_ROLES]
        return m_enriched, f_1bp, bnd_logits, seg_logits


class PrefixMarginalizer(nn.Module):
    """Exact Bayes decimal-prefix marginalizer supporting variable window length <= max_L (up to 6 digits)."""

    def __init__(self, max_L: int = 129024, max_digits: int = MAX_DIGITS):
        super().__init__()
        self.max_L = max_L
        self.max_digits = max_digits
        n_rows = max_digits + 1  # plen in 0..max_digits

        # Vectorized decimal table build in NumPy for fast initialization (< 0.1s for 129k)
        prefix_id = np.full((n_rows, max_L + 1), -1, dtype=np.int32)
        next_act = np.full((n_rows, max_L + 1), -1, dtype=np.int8)
        p_arr = np.arange(max_L + 1, dtype=np.int64)
        lengths = np.floor(np.log10(np.maximum(p_arr, 1))).astype(np.int64) + 1  # len("0")==1

        # plen = 0: leading digit for all p
        pow_lead = (10 ** (lengths - 1)).astype(np.int64)
        prefix_id[0] = 0
        next_act[0] = (p_arr // pow_lead).astype(np.int8)

        for plen in range(1, max_digits + 1):
            # Case lengths == plen: stop action 10
            eq_mask = lengths == plen
            prefix_id[plen, eq_mask] = p_arr[eq_mask].astype(np.int32)
            next_act[plen, eq_mask] = 10
            # Case lengths > plen: prefix is top plen digits, next_act is (plen)-th digit
            gt_mask = lengths > plen
            if gt_mask.any():
                shift = (10 ** (lengths[gt_mask] - plen)).astype(np.int64)
                shift_next = (10 ** (lengths[gt_mask] - plen - 1)).astype(np.int64)
                pref_vals = p_arr[gt_mask] // shift
                prefix_id[plen, gt_mask] = pref_vals.astype(np.int32)
                next_act[plen, gt_mask] = ((p_arr[gt_mask] // shift_next) % 10).astype(np.int8)

        self.register_buffer("prefix_id", torch.from_numpy(prefix_id), persistent=False)
        self.register_buffer("next_act", torch.from_numpy(next_act), persistent=False)

    def marginalize(
        self,
        logits_coord: torch.Tensor,
        plen: torch.Tensor,
        pval: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute log_p_act [M, 11] and has_act bool[M, 11] in float32, sliced to logits_coord.shape[1]."""
        Lp1 = logits_coord.shape[1]
        if Lp1 > self.max_L + 1:
            raise ValueError(f"logits_coord length {Lp1} exceeds max_L+1 ({self.max_L + 1})")
        pid_mat = self.prefix_id[plen, :Lp1]  # [M, Lp1]
        act_mat = self.next_act[plen, :Lp1]   # [M, Lp1]
        valid_pos = pid_mat == pval[:, None].to(torch.int32)

        log_s = []
        has_l = []
        for a in range(11):
            mask_a = valid_pos & (act_mat == a)
            has_a = mask_a.any(dim=-1)
            safe_logits = logits_coord.masked_fill(~mask_a, -1e9)
            lse_a = torch.logsumexp(safe_logits, dim=-1)
            log_s.append(torch.where(has_a, lse_a, torch.full_like(lse_a, -1e9)))
            has_l.append(has_a)

        raw = torch.stack(log_s, dim=-1)
        has_act = torch.stack(has_l, dim=-1)
        has_any = has_act.any(dim=-1, keepdim=True)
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
    _, V = out.shape
    w = w_poe_vec.float()[plen].unsqueeze(-1)
    dig_slice = out[:, DIG_START:DIG_END + 1]
    lp_dig = log_p_act[:, :10]
    has_dig = has_act[:, :10]
    has_stop = has_act[:, 10:11]
    has_any_dig = has_dig.any(dim=-1, keepdim=True)
    is_p0 = (plen == 0).unsqueeze(-1)

    base_dig_lse = torch.logsumexp(dig_slice, dim=-1, keepdim=True)
    fused_raw = (dig_slice + w * lp_dig).masked_fill(~has_dig, -1e9)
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
    """Decomposed [m, L + 1] 1-bp coordinate pointer logits = bin + fine_1bp + role + seg context."""

    def __init__(
        self,
        d_dec: int = 1536,
        d_fine: int = 128,
        d_kbin: int = 128,
        d_kfine: int = 64,
        n_roles: int = N_ROLES,
    ):
        super().__init__()
        self.scale_bin = d_kbin ** -0.5
        self.scale_fine = d_kfine ** -0.5
        self.k_bin_proj = nn.Linear(d_dec, d_kbin)
        self.q_bin_proj = nn.Linear(d_dec, d_kbin)
        self.k_fine_proj = nn.Linear(d_fine, d_kfine)
        self.q_fine_proj = nn.Linear(d_dec, d_kfine)
        self.q_role_proj = nn.Linear(d_dec, n_roles)

    def precompute_keys(self, m_for_key: torch.Tensor, f_1bp: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.k_bin_proj(m_for_key), self.k_fine_proj(f_1bp)

    def score_batch_item(
        self,
        dec_h_act: torch.Tensor,
        k_bin_b: torch.Tensor,
        k_fine_b: torch.Tensor,
        bnd_logits_b: torch.Tensor,
    ) -> torch.Tensor:
        qb = (self.q_bin_proj(dec_h_act) * self.scale_bin).float()
        qf = (self.q_fine_proj(dec_h_act) * self.scale_fine).float()
        qr = self.q_role_proj(dec_h_act).float()

        s_bin = qb @ k_bin_b.float().transpose(0, 1)  # [m, S]
        s_bin_1bp = s_bin.repeat_interleave(6, dim=-1)
        s_bin_pad = torch.cat([s_bin_1bp, s_bin[:, -1:]], dim=-1)  # [m, L + 1]

        s_fine = qf @ k_fine_b.float().transpose(0, 1)  # [m, L + 1]
        s_role = 0.25 * (qr @ F.log_softmax(bnd_logits_b.detach().float(), dim=-1).transpose(0, 1))
        return s_bin_pad + s_fine + s_role


class Step25BiPtrModel(nn.Module):
    """Bidirectional Helixer-in-TransGenic + Explicit 1-bp Pointer PoE wrapper around B6."""

    def __init__(
        self,
        base_model: nn.Module,
        max_L: int = 129024,
        zero_init_poe: bool = False,
        d_fine: int = 128,
    ):
        super().__init__()
        self.base = base_model
        self.max_L = max_L
        self.vocab_size = base_model.config.vocab_size
        d_enc = getattr(base_model.config, "encoder_d_model", base_model.config.d_model)
        d_dec = getattr(base_model.config, "decoder_d_model", d_enc * 2)

        # Same bin capacity (21506 >= 129024//6 + 2) in Step 2.5 and Step 3 for clean checkpoint load
        self.bin_pe = BinDecimalPE(max_bins=max(21506, max_L // 6 + 16), d_out=d_dec)
        self.adapter = OneBpBiPtrAdapter(d_enc=d_enc, d_dec=d_dec, d_fine=d_fine, n_roles=N_ROLES, n_seg=N_SEG)
        self.ptr_head = Explicit1bpPointerHead(d_dec=d_dec, d_fine=d_fine, d_kbin=128, d_kfine=64, n_roles=N_ROLES)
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
        m_enriched, f_1bp, bnd_logits, seg_logits = self.adapter(h_1bp, m_pe)
        m_enriched = m_enriched.to(m0.dtype)
        k_bin, k_fine = self.ptr_head.precompute_keys(m_enriched + pe_raw.to(m_enriched.dtype), f_1bp)
        feats: Dict[str, torch.Tensor] = {
            "m_enriched": m_enriched,
            "f_1bp": f_1bp,
            "bnd_logits": bnd_logits,
            "seg_logits": seg_logits,
            "k_bin": k_bin,
            "k_fine": k_fine,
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
            w_bnd = bl.new_tensor([0.05, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0])
            loss_bnd = F.cross_entropy(bl, bnd_targets[:, : L + 1].reshape(-1).to(bl.device), weight=w_bnd, ignore_index=-100)

        if seg_targets is not None:
            sl = feats["seg_logits"][:, :L, :].reshape(-1, N_SEG).float()
            w_seg = sl.new_tensor([0.25, 1.0, 1.0, 0.75, 0.75, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5])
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
            bnd_b = feats["bnd_logits"][b]
            for s0 in range(0, len(act_idx), chunk_m):
                sub_idx = act_idx[s0:s0 + chunk_m]
                sc_sub = self.ptr_head.score_batch_item(dec_h[b, sub_idx], k_bin_b, k_fine_b, bnd_b)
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

    # DDP forward alias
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
