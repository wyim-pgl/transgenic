"""Shared core utilities for Stage 4 unified inference-tuning, multi-tier (30k/61k/129k) eval, and whole-genome GFF3 pipeline.

Supports Step25BiPtrModelV2 across pgl-gpu, DeltaAI, and CloudBank AWS without modifying frozen Step 3 checkpoints/scripts.
"""
from __future__ import annotations

import collections
import dataclasses
import gzip
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

PHASE_INV = {0: "A", 1: "B", 2: "C"}
PHASE_TO_GFF3 = {"A": "0", "B": "1", "C": "2", ".": "."}
GFF3_TO_PHASE = {"0": "A", "1": "B", "2": "C", ".": "."}
PHASE_LEN = {"A": 0, "B": 1, "C": 2}


@dataclasses.dataclass(frozen=True)
class DecodeConfig:
    """Inference-time decoding and boundary refinement tuning parameters (no retraining)."""

    num_beams: int = 2
    empty_prob_threshold: Optional[float] = 0.85
    poe_scale: float = 1.0
    v2s_k: int = 50
    v2s_lam: float = 0.05

    def label(self) -> str:
        tau = "none" if self.empty_prob_threshold is None else f"{self.empty_prob_threshold:.2f}".rstrip("0").rstrip(".")
        ps = f"{self.poe_scale:.2f}".rstrip("0").rstrip(".")
        lm = f"{self.v2s_lam:.3f}".rstrip("0").rstrip(".")
        return f"b{self.num_beams}_tau{tau}_poe{ps}_lam{lm}"


class EvidenceLookup:
    """Unified loader for both per-rn dense NPZs (evidence180, valid_clean_240) and CSR SparseEvidenceStore NPZs (dev48)."""

    def __init__(self, npz_path: Path):
        self.path = Path(npz_path)
        z = np.load(self.path)
        self.is_csr = "tr_ptr" in z.files
        if self.is_csr:
            self.rns = z["rns"]
            self.rn_to_idx = {int(rn): i for i, rn in enumerate(self.rns)}
            self.tr_ptr = z["tr_ptr"]
            self.tr_idx = z["tr_idx"]
            self.tr_val = z["tr_val"]
            self.ch_ptr = z["ch_ptr"]
            self.ch_idx = z["ch_idx"]
            self.ch_pos = z["ch_pos"]
            self.ch_feat = z["ch_feat"]
            self.tile_key_to_rn = (
                {str(k): int(r) for k, r in zip(z["tile_keys"], self.rns)}
                if "tile_keys" in z.files
                else {}
            )
            z.close()
            self._z = None
        else:
            self._z = z
            self.rn_to_idx = {}
            self.tile_key_to_rn = {}

    def has_rn(self, rn: int) -> bool:
        if self.is_csr:
            return int(rn) in self.rn_to_idx
        return self._z is not None and f"{rn}_tracks" in self._z

    def resolve_tile_rn(self, tile_idx: int, chrom: str, start0: int, end0: int) -> Optional[int]:
        """Resolve an integer lookup key for a sliding genomic tile, preferring exact coordinate keys when stored."""
        if self.tile_key_to_rn:
            return self.tile_key_to_rn.get(f"{chrom}:{start0}-{end0}")
        return tile_idx if self.has_rn(tile_idx) else None

    def get(self, rn: int, seq_len: int):
        if self.is_csr:
            i = self.rn_to_idx[int(rn)]
            tr = np.zeros((seq_len, 31), dtype=np.float16)
            ts, te = int(self.tr_ptr[i]), int(self.tr_ptr[i + 1])
            if te > ts:
                tr[self.tr_idx[ts:te]] = self.tr_val[ts:te]
            cpos = np.zeros((512, 2), dtype=np.int64)
            cfeat = np.zeros((512, 6), dtype=np.int16)
            cmask = np.zeros((512,), dtype=bool)
            cs, ce = int(self.ch_ptr[i]), int(self.ch_ptr[i + 1])
            if ce > cs:
                cidx = self.ch_idx[cs:ce]
                cpos[cidx] = self.ch_pos[cs:ce]
                cfeat[cidx] = self.ch_feat[cs:ce]
                cmask[cidx] = True
            return tr, cpos, cfeat, cmask
        return (
            self._z[f"{rn}_tracks"],
            self._z[f"{rn}_chain_pos"],
            self._z[f"{rn}_chain_feat"],
            self._z[f"{rn}_chain_mask"],
        )

    def close(self):
        if self._z is not None:
            self._z.close()
            self._z = None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_v2s_toolkit(v2s_dir: Path):
    """Load boundary refinement v2s modules cleanly, verifying SHA256SUMS_v2 if present."""
    sums_v2 = v2s_dir / "SHA256SUMS_v2"
    if sums_v2.is_file():
        for line in sums_v2.read_text().splitlines():
            if not line.strip():
                continue
            expected, fname = line.split(None, 1)
            fpath = v2s_dir / fname.strip()
            actual = sha256_file(fpath)
            if actual != expected:
                raise RuntimeError(f"SHA256 mismatch for {fpath}: {actual} != {expected}")
    rb = load_module("refine_boundaries", v2s_dir / "refine_boundaries.py")
    er = load_module("eval_refine", v2s_dir / "eval_refine.py")
    v2 = load_module("refine_v2", v2s_dir / "refine_v2.py")
    sp = load_module("splice_pwm", v2s_dir / "splice_pwm.py")
    hooks = sp.load_hooks(v2s_dir / "v2s_rule.json")
    return rb, er, v2, sp, hooks


def find_gffcompare(explicit: Optional[str] = None) -> Optional[str]:
    if explicit and Path(explicit).is_file():
        return explicit
    for cand in (
        shutil.which("gffcompare"),
        "/home/pgl/scratch1/jlomas/miniforge3/bin/gffcompare",
        os.path.expanduser("~/micromamba/envs/transgenic_wp5/bin/gffcompare"),
    ):
        if cand and Path(cand).is_file():
            return cand
    return None


def find_gffread(explicit: Optional[str] = None) -> Optional[str]:
    if explicit and Path(explicit).is_file():
        return explicit
    for cand in (
        shutil.which("gffread"),
        "/home/wyim/micromamba/envs/b5tools/bin/gffread",
        "/home/pgl/scratch1/jlomas/miniforge3/bin/gffread",
    ):
        if cand and Path(cand).is_file():
            return cand
    return None


def auto_detect_paths(
    repo_dir: Optional[str] = None,
    v2s_dir: Optional[str] = None,
    step25_scripts_dir: Optional[str] = None,
) -> Dict[str, Path]:
    here = Path(__file__).resolve()
    notes_root = here.parents[1]

    if step25_scripts_dir:
        s25 = Path(step25_scripts_dir)
    elif (notes_root / "step25_gate_20261202" / "scripts").is_dir():
        s25 = notes_root / "step25_gate_20261202" / "scripts"
    else:
        s25 = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/step25_gate_20261202/scripts")

    if v2s_dir:
        v2d = Path(v2s_dir)
    elif Path("/home/pgl/scratch1/wyim/wp5_decode/a2/boundary_refine_20261107/frozen_v2").is_dir():
        v2d = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/boundary_refine_20261107/frozen_v2")
    else:
        v2d = notes_root / "a2_boundary_refine_20261107" / "v2s"

    repo = None
    for cand in (
        repo_dir,
        os.environ.get("STEP3_REPO_DIR"),
        "/work/repo",
        os.path.expanduser("~/wp5/src_40c96b8"),
        str(notes_root.parent),
    ):
        if cand and (Path(cand) / "src" / "transgenic" / "model" / "modeling_b6.py").is_file():
            repo = Path(cand)
            break
    if repo is None:
        repo = notes_root.parent
    return {"repo": repo, "v2s": v2d, "step25_scripts": s25, "notes_root": notes_root}


def load_step25_v2_model(
    ckpt_path: Path,
    repo_dir: Path,
    step25_scripts_dir: Path,
    device: torch.device,
    config_path: Optional[Path] = None,
    e22_safetensors: Optional[Path] = None,
    base_v2_ckpt: Optional[Path] = None,
):
    """Load Step25BiPtrModelV2 cleanly on pgl-gpu, DeltaAI, or CloudBank EC2."""
    for p in (str(step25_scripts_dir), str(repo_dir / "src"), str(repo_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import step25_v2_biptr_model as M2
    from transgenic.model.modeling_b6 import B6TransgenicForConditionalGeneration, b6_config
    from transgenic.training import b6_runtime as rt

    if config_path is None:
        for c in (
            repo_dir / "configs" / "b6_400m_win_v3.json",
            repo_dir / "configs" / "b6_400m_win_v3_wp5_pilot.json",
        ):
            if c.is_file():
                config_path = c
                break
    if e22_safetensors is None:
        for e in (
            Path("/home/pgl/scratch1/wyim/wp5_decode/a2/ckpt_e22/B6/epoch_22/model.safetensors"),
            Path("/work/runs/b6_a2_bridge/B6/epoch_22/model.safetensors"),
            Path("/opt/dlami/nvme/transgenic/runs/b6_a2_bridge/B6/epoch_22/model.safetensors"),
            Path.home() / "transgenic_work/runs/b6_a2_bridge/B6/epoch_22/model.safetensors",
        ):
            if e.is_file():
                e22_safetensors = e
                break

    if config_path is None or not config_path.is_file():
        raise FileNotFoundError(f"Could not find B6 config JSON (pass --config): {config_path}")
    if e22_safetensors is None or not e22_safetensors.is_file():
        raise FileNotFoundError(f"Could not find B6 epoch_22 model.safetensors (pass --e22-safetensors): {e22_safetensors}")

    cfg = rt.load_b6_config(str(config_path))
    if not os.environ.get("HF_HOME") and (repo_dir / "HFmodels").is_dir():
        os.environ["HF_HOME"] = str(repo_dir / "HFmodels")

    torch.manual_seed(rt.SEED)
    b6_kw = rt.b6_model_kwargs(cfg)
    b6_kw["load_pretrained_encoder"] = False
    base_model = B6TransgenicForConditionalGeneration(b6_config(**b6_kw))
    rt.load_weights(base_model, str(e22_safetensors))
    if hasattr(base_model, "tie_weights"):
        base_model.tie_weights()

    model = M2.Step25BiPtrModelV2(base_model, max_L=129024, zero_init_poe=False)
    if base_v2_ckpt is not None and base_v2_ckpt.is_file() and base_v2_ckpt.resolve() != ckpt_path.resolve():
        bck = torch.load(base_v2_ckpt, map_location="cpu")
        model.load_state_dict(bck["model"], strict=False)

    ck = torch.load(ckpt_path, map_location="cpu")
    sd = ck["model"] if "model" in ck else ck
    _, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys in {ckpt_path}: {unexpected[:8]}")
    model = model.to(device).eval()
    return model, ck, cfg


def _inv_softplus(y: torch.Tensor) -> torch.Tensor:
    y_c = y.clamp(min=1e-7)
    return torch.where(y_c > 20.0, y_c, torch.log(torch.expm1(y_c)))


@torch.no_grad()
def beam_decode_from_feats(
    model,
    feats: Dict[str, torch.Tensor],
    logits_processor,
    num_beams: int = 2,
    max_length: int = 8193,
    eos_token_id: int = 2,
    empty_token_id: int = 3,
    use_cache: bool = True,
    empty_prob_threshold: Optional[float] = None,
    poe_scale: float = 1.0,
) -> List[int]:
    """Run beam search directly from cached encoder/pointer features without re-encoding DNA."""
    first_t = next(iter(feats.values()))
    dev = first_t.device
    orig_beta = model.beta_poe.data.clone()
    try:
        if poe_scale != 1.0:
            scaled_w = model.w_poe.data * float(poe_scale)
            model.beta_poe.data.copy_(_inv_softplus(scaled_w))

        feats_beam = {k: v.expand(num_beams, *v.shape[1:]) for k, v in feats.items()}
        sequences = torch.full((num_beams, 1), eos_token_id, dtype=torch.long, device=dev)
        beam_scores = torch.zeros((num_beams,), dtype=torch.float32, device=dev)
        if num_beams > 1:
            beam_scores[1:] = -1e9

        past_kv = None
        V = model.vocab_size
        finished_hyps: List[Tuple[float, List[int]]] = []

        for _ in range(max_length - 1):
            feats_cur = {k: v[: sequences.shape[0]] for k, v in feats_beam.items()}
            next_logits, past_kv = model.forward_decode_step(
                sequences, feats_cur, past_key_values=past_kv if use_cache else None, use_cache=use_cache
            )
            next_scores = F.log_softmax(next_logits, dim=-1)
            next_scores = logits_processor(sequences, next_scores)

            if empty_prob_threshold is not None and sequences.shape[1] == 2:
                p_emp = float(torch.softmax(next_scores[0].float(), dim=-1)[empty_token_id].item())
                if p_emp >= empty_prob_threshold:
                    return sequences[0].tolist() + [empty_token_id, eos_token_id]
                next_scores = next_scores.clone()
                next_scores[:, empty_token_id] = float("-inf")

            cand_scores = (next_scores + beam_scores[:, None]).view(-1)
            topk_scores, topk_idx = torch.topk(cand_scores, k=2 * num_beams, dim=-1)

            next_seqs = []
            next_b_scores = []
            reorder_idx = []
            for sc, flat_id in zip(topk_scores.tolist(), topk_idx.tolist()):
                if not math.isfinite(sc):
                    break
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
                    past_kv = model.base._reorder_cache(past_kv, idx_t)
            if len(finished_hyps) >= num_beams:
                top_fins = sorted(finished_hyps, key=lambda x: x[0], reverse=True)[:num_beams]
                worst_fin = top_fins[-1][0]
                if float(beam_scores[0]) / float(max_length) <= worst_fin:
                    break

        if finished_hyps:
            return max(finished_hyps, key=lambda x: x[0])[1]
        return sequences[0].tolist() + [eos_token_id]
    finally:
        model.beta_poe.data.copy_(orig_beta)


def validate_and_refine_ids(
    seq_ids: Sequence[int],
    gff_tok,
    norm_mod,
    gc,
    gg,
    rb,
    v2,
    hooks: Dict[str, Any],
    seq_dna: str,
    window_len: int,
    max_length: int,
    canonicalize_fn,
    v2s_k: int = 50,
    v2s_lam: float = 0.05,
) -> Dict[str, Any]:
    """Validate/normalize general-L (30k/61k/129k) token stream, rescue via canonicalize_gsf_v1, apply v2s + phase_fix."""
    ids = list(seq_ids)
    pad_id = gff_tok.get_vocab()["<pad>"]
    while len(ids) > 1 and ids[-1] == pad_id:
        ids = ids[:-1]

    inv = {v: k for k, v in gff_tok.get_vocab().items()}
    if len(ids) > max_length:
        return {"raw_status": "error", "status": "error", "reason": f"len {len(ids)} > {max_length}", "gsf_raw": "", "gsf_v2s": "", "canon_rescued": False}
    if any(i not in inv for i in ids):
        return {"raw_status": "error", "status": "error", "reason": "unknown token ID", "gsf_raw": "", "gsf_v2s": "", "canon_rescued": False}

    toks = [inv[i] for i in ids]
    if len(toks) < 4 or toks[0] != "</s>" or toks[1] != "<s>":
        return {"raw_status": "grammar_dead_end", "status": "grammar_dead_end", "reason": "missing </s> <s> prefix", "gsf_raw": "", "gsf_v2s": "", "canon_rescued": False}
    inner = toks[1:]
    if "</s>" not in inner:
        st = "truncated" if len(ids) == max_length else "grammar_dead_end"
        return {"raw_status": st, "status": st, "reason": "no </s> terminator", "gsf_raw": "", "gsf_v2s": "", "canon_rescued": False}
    if inner[-1] != "</s>" or "</s>" in inner[1:-1]:
        return {"raw_status": "grammar_dead_end", "status": "grammar_dead_end", "reason": "misplaced </s>", "gsf_raw": "", "gsf_v2s": "", "canon_rescued": False}

    for pos in range(1, len(inner)):
        if inner[pos] not in gg.allowed_next(inner[:pos], window_len, v2=True, v3=True):
            return {"raw_status": "grammar_dead_end", "status": "grammar_dead_end", "reason": f"grammar violation at {pos}", "gsf_raw": "", "gsf_v2s": "", "canon_rescued": False}

    gsf_decoded = gff_tok.convert_tokens_to_string(inner[1:-1])
    if gsf_decoded == "<empty>":
        return {"raw_status": "empty", "status": "empty", "reason": None, "gsf_raw": "<empty>", "gsf_v2s": "", "canon_rescued": False}

    raw_status = "non-empty-valid"
    rescued = False
    reason = None
    gsf_norm = ""

    def _check_canonical(g_txt: str) -> str:
        normed = norm_mod.normalize_v3(g_txt)
        gc.check_caps_v3(normed, window_len=window_len)
        if gc.canonicalize_v3(normed) != normed:
            raise ValueError("noncanonical GSF after normalize")
        if not rb.in_window(normed, window_len):
            raise ValueError(f"coordinate outside [0, {window_len}]")
        return normed

    try:
        gsf_norm = _check_canonical(gsf_decoded)
    except Exception as exc:
        raw_status = "invalid"
        reason = f"{type(exc).__name__}: {exc}"
        try:
            cgsf = canonicalize_fn(gsf_decoded)
            if cgsf == "<empty>":
                return {"raw_status": raw_status, "status": "empty", "reason": reason, "gsf_raw": "", "gsf_v2s": "", "canon_rescued": True}
            gsf_norm = _check_canonical(cgsf)
            rescued = True
        except Exception as exc2:
            return {"raw_status": raw_status, "status": "invalid", "reason": f"{reason} | rescue_err: {exc2}", "gsf_raw": "", "gsf_v2s": "", "canon_rescued": False}

    # v2s boundary refinement + exact 5'->3' CDS phase recomputation
    gsf_v2s = gsf_norm
    if v2s_k > 0:
        ri = v2.refine_info_v2(gsf_norm, seq_dna, v2s_k, score=hooks.get("score"), lam=float(v2s_lam))
        gsf_v2s = ri["gsf"]
    gsf_v2s, _, amm = recompute_cds_phases(gsf_v2s, rb, v2)
    if amm != 0:
        raise RuntimeError(f"Non-zero phase mismatch ({amm}) after recompute_cds_phases")
    return {
        "raw_status": raw_status,
        "status": "non-empty-valid",
        "reason": reason,
        "gsf_raw": gsf_norm,
        "gsf_v2s": gsf_v2s,
        "canon_rescued": rescued,
    }


def recompute_cds_phases(gsf: str, rb, v2) -> Tuple[str, int, int]:
    """Recompute CDS phases in 5'->3' transcription order on each gene's transcript plans."""
    if not gsf or gsf == rb.EMPTY:
        return gsf, 0, 0
    out_genes = []
    before_mm = 0
    after_mm = 0
    for gene in gsf.split("<gene>"):
        if not gene or gene == rb.EMPTY:
            out_genes.append(gene)
            continue
        items, feats, plans = rb.parse_gene(gene)
        before_mm += v2._phase_mismatch(items, feats, plans)
        if ">" not in gene or not plans:
            out_genes.append(gene)
            continue
        seen = set()
        cds_phase = {}
        for pl in plans:
            cds = [n for n in pl if n in feats and n.startswith("CDS")]
            if not cds:
                continue
            cum = 0
            for n in sorted(cds, key=lambda n: feats[n][0], reverse=(feats[cds[0]][2] == "-")):
                if n not in seen:
                    seen.add(n)
                    cds_phase[n] = PHASE_INV[(3 - cum % 3) % 3]
                cum += feats[n][1] - feats[n][0]
        new_items = []
        for q in items:
            q2 = list(q)
            if q2[1] in cds_phase and len(q2) > 4:
                q2[4] = cds_phase[q2[1]]
            new_items.append(q2)
        after_mm += v2._phase_mismatch(new_items, feats, plans)
        ftxt = ";".join("|".join(q) for q in new_items)
        ptxt = gene.split(">", 1)[1]
        out_genes.append(f"{ftxt}>{ptxt}")
    return "<gene>".join(out_genes), before_mm, after_mm


def gsf_cds_structures(gsf: str, rb):
    if not gsf or gsf == rb.EMPTY:
        return set(), set(), set(), set()
    cds_set, tx_chains, intron_chains, mono_cds = set(), set(), set(), set()
    for _, feats, plans in rb.parse_gsf(gsf):
        for name, (a, b, st) in feats.items():
            if name.startswith("CDS"):
                cds_set.add((a, b, st))
        for pl in plans:
            cds_names = [n for n in pl if n in feats and n.startswith("CDS")]
            if not cds_names:
                continue
            strands = {feats[n][2] for n in cds_names}
            if len(strands) != 1:
                continue
            st = next(iter(strands))
            coords = tuple(sorted((feats[n][0], feats[n][1]) for n in cds_names))
            tx_chains.add((st, coords))
            if len(coords) >= 2:
                intron_chains.add((st, tuple((coords[i][1], coords[i + 1][0]) for i in range(len(coords) - 1))))
            else:
                mono_cds.add((st, coords[0]))
    return cds_set, tx_chains, intron_chains, mono_cds


def gsf_to_gff3_lines(gsf: str, seqid: str, source: str, rb, cds_only: bool = False, offset0: int = 0) -> List[str]:
    """Convert window-frame 0-based half-open GSF into 1-based closed GFF3 lines shifted by offset0."""
    if not gsf or gsf == rb.EMPTY:
        return []
    lines: List[str] = []
    for gi, (items, feats, plans) in enumerate(rb.parse_gsf(gsf), 1):
        phase_map = {q[1]: q[4] for q in items if len(q) > 4}
        gene_id = f"{source}.{seqid}.g{gi}"
        tx_records = []
        for ti, pl in enumerate(plans, 1):
            kept = [n for n in pl if n in feats and (not cds_only or n.startswith("CDS"))]
            if not kept:
                continue
            strands = {feats[n][2] for n in kept}
            if len(strands) != 1:
                continue
            st = next(iter(strands))
            tx_id = f"{gene_id}.t{ti}"
            ivs_1, feat_rows = [], []
            for n in kept:
                a0, b0, _ = feats[n]
                if b0 <= a0:
                    continue
                s1, e1 = offset0 + a0 + 1, offset0 + b0
                ivs_1.append((s1, e1))
                ftype = re.sub(r"\d+$", "", n)
                ph = PHASE_TO_GFF3.get(phase_map.get(n, "."), ".") if ftype == "CDS" else "."
                feat_rows.append((s1, e1, f"{seqid}\t{source}\t{ftype}\t{s1}\t{e1}\t.\t{st}\t{ph}\tID={tx_id}.{n};Parent={tx_id}"))
            if not ivs_1:
                continue
            ivs_1.sort(key=lambda x: (x[0], x[1]))
            merged_exons = [list(ivs_1[0])]
            for s1, e1 in ivs_1[1:]:
                if s1 <= merged_exons[-1][1] + 1:
                    merged_exons[-1][1] = max(merged_exons[-1][1], e1)
                else:
                    merged_exons.append([s1, e1])
            exon_rows = [
                f"{seqid}\t{source}\texon\t{es}\t{ee}\t.\t{st}\t.\tID={tx_id}.exon{ei};Parent={tx_id}"
                for ei, (es, ee) in enumerate(merged_exons, 1)
            ]
            feat_rows.sort(key=lambda x: (x[0], x[1]))
            tx_min = min(es for es, _ in merged_exons)
            tx_max = max(ee for _, ee in merged_exons)
            tx_records.append((tx_min, tx_max, st, tx_id, exon_rows, [r[2] for r in feat_rows]))
        if not tx_records:
            continue
        g_min = min(x[0] for x in tx_records)
        g_max = max(x[1] for x in tx_records)
        g_st = tx_records[0][2]
        lines.append(f"{seqid}\t{source}\tgene\t{g_min}\t{g_max}\t.\t{g_st}\t.\tID={gene_id}")
        for tx_min, tx_max, st, tx_id, exon_rows, feat_lines in tx_records:
            lines.append(f"{seqid}\t{source}\tmRNA\t{tx_min}\t{tx_max}\t.\t{st}\t.\tID={tx_id};Parent={gene_id}")
            lines.extend(exon_rows)
            lines.extend(feat_lines)
    return lines


def read_fasta(path: Path, chroms: Optional[Sequence[str]] = None) -> Dict[str, str]:
    want = set(chroms) if chroms else None
    seqs: Dict[str, List[str]] = {}
    cur: Optional[str] = None
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                cid = line[1:].split()[0]
                cur = cid if (want is None or cid in want) else None
                if cur is not None and cur not in seqs:
                    seqs[cur] = []
            elif cur is not None:
                seqs[cur].append(line.upper())
    return {k: "".join(v) for k, v in seqs.items()}


def plan_tiles(chrom_lengths: Dict[str, int], tile_len: int = 61440, stride: int = 30720) -> List[Dict[str, Any]]:
    """Plan sliding tiles aligned to multiples of 6 bp covering every chromosome cleanly from 0 to chrom_len."""
    assert tile_len % 6 == 0 and tile_len <= 129024, f"tile_len must be <= 129024 and % 6 == 0, got {tile_len}"
    assert 0 < stride <= tile_len
    tiles: List[Dict[str, Any]] = []
    for chrom, clen in chrom_lengths.items():
        if clen <= 0:
            continue
        if clen <= tile_len:
            # Pad short contig right side with N to nearest valid multiple of 6 >= 6
            eff_len = max(6, ((clen + 5) // 6) * 6)
            tiles.append({
                "chrom": chrom,
                "chrom_len": clen,
                "start0": 0,
                "end0": clen,
                "model_len": eff_len,
                "is_leftmost": True,
                "is_rightmost": True,
            })
            continue
        starts = list(range(0, max(1, clen - tile_len + 1), stride))
        if starts[-1] + tile_len < clen:
            # Left-extend terminal tile to exact [clen - tile_len, clen) with tile_len % 6 == 0
            starts.append(clen - tile_len)
        for ti, ws in enumerate(starts):
            tiles.append({
                "chrom": chrom,
                "chrom_len": clen,
                "start0": ws,
                "end0": ws + tile_len,
                "model_len": tile_len,
                "is_leftmost": (ws == 0),
                "is_rightmost": (ws + tile_len >= clen),
            })
    return tiles


@dataclasses.dataclass
class GeneCandidate:
    chrom: str
    strand: str
    start0: int
    end0: int
    cds_sig: Tuple[Tuple[int, int], ...]
    utr_bp: int
    is_interior: bool
    dist_center: float
    txs: List[Dict[str, Any]]  # list of {"strand": str, "feats": [(ftype, s0, e0, ph)], "cds_coords": tuple}
    source_tile: int = -1


def extract_tile_gene_candidates(
    gsf: str,
    chrom: str,
    tile_start0: int,
    tile_end0: int,
    chrom_len: int,
    rb,
    is_leftmost: bool = False,
    is_rightmost: bool = False,
    edge_margin: int = 1000,
    source_tile: int = -1,
) -> List[GeneCandidate]:
    """Translate window-local GSF gene blocks into 0-based genomic GeneCandidates clipped/checked against chrom_len."""
    if not gsf or gsf == rb.EMPTY:
        return []
    tile_len = tile_end0 - tile_start0
    center = 0.5 * tile_len
    cands: List[GeneCandidate] = []
    for items, feats, plans in rb.parse_gsf(gsf):
        phase_map = {q[1]: q[4] for q in items if len(q) > 4}
        txs = []
        all_cds: List[Tuple[int, int]] = []
        utr_bp = 0
        g_min_local = tile_len
        g_max_local = 0
        strands_seen = set()
        for pl in plans:
            kept = [n for n in pl if n in feats]
            if not kept:
                continue
            pl_strands = {feats[n][2] for n in kept}
            if len(pl_strands) != 1:
                continue
            st = next(iter(pl_strands))
            strands_seen.add(st)
            feat_list = []
            cds_coords = []
            for n in kept:
                a0, b0, _ = feats[n]
                ga0, gb0 = tile_start0 + a0, min(chrom_len, tile_start0 + b0)
                if gb0 <= ga0 or ga0 < 0:
                    continue
                ftype = re.sub(r"\d+$", "", n)
                ph = PHASE_TO_GFF3.get(phase_map.get(n, "."), ".") if ftype == "CDS" else "."
                feat_list.append((ftype, ga0, gb0, ph))
                if ftype == "CDS":
                    cds_coords.append((ga0, gb0))
                    all_cds.append((ga0, gb0))
                else:
                    utr_bp += gb0 - ga0
                g_min_local = min(g_min_local, a0)
                g_max_local = max(g_max_local, b0)
            if cds_coords:
                cds_sorted = tuple(sorted(cds_coords))
                txs.append({"strand": st, "feats": sorted(feat_list, key=lambda x: (x[1], x[2])), "cds_coords": cds_sorted})
        if not txs or len(strands_seen) != 1:
            continue
        g_strand = next(iter(strands_seen))
        cds_sig = tuple(sorted(set(all_cds)))
        left_ok = is_leftmost or (g_min_local >= edge_margin)
        right_ok = is_rightmost or (g_max_local <= tile_len - edge_margin)
        is_interior = bool(left_ok and right_ok)
        g_mid = 0.5 * (g_min_local + g_max_local)
        g_start0 = min(x[1] for tx in txs for x in tx["feats"])
        g_end0 = max(x[2] for tx in txs for x in tx["feats"])
        cands.append(
            GeneCandidate(
                chrom=chrom,
                strand=g_strand,
                start0=g_start0,
                end0=g_end0,
                cds_sig=cds_sig,
                utr_bp=utr_bp,
                is_interior=is_interior,
                dist_center=abs(g_mid - center),
                txs=txs,
                source_tile=source_tile,
            )
        )
    return cands


def _shares_cds_boundary(sig_a: Tuple[Tuple[int, int], ...], sig_b: Tuple[Tuple[int, int], ...]) -> bool:
    ba = {(x, "a") for x, _ in sig_a} | {(y, "b") for _, y in sig_a}
    bb = {(x, "a") for x, _ in sig_b} | {(y, "b") for _, y in sig_b}
    return bool(ba & bb)


def _cds_overlap_bp(sig_a: Tuple[Tuple[int, int], ...], sig_b: Tuple[Tuple[int, int], ...]) -> int:
    ov = 0
    i = j = 0
    while i < len(sig_a) and j < len(sig_b):
        a0, a1 = sig_a[i]
        b0, b1 = sig_b[j]
        lo, hi = max(a0, b0), min(a1, b1)
        if hi > lo:
            ov += hi - lo
        if a1 <= b1:
            i += 1
        else:
            j += 1
    return ov


def reconcile_whole_genome_candidates(candidates: Sequence[GeneCandidate], prune_edge_fragments: bool = True) -> List[GeneCandidate]:
    """Deduplicate identical CDS models and cross-tile overlapping redundant predictions across sliding windows."""
    # 1. Deduplicate identical (chrom, strand, cds_sig): keep interior + central + longest UTR
    best_by_sig: Dict[Tuple[str, str, Tuple[Tuple[int, int], ...]], GeneCandidate] = {}
    for c in candidates:
        key = (c.chrom, c.strand, c.cds_sig)
        prev = best_by_sig.get(key)
        rank = (1 if c.is_interior else 0, -c.dist_center, c.utr_bp, -c.start0)
        if prev is None:
            best_by_sig[key] = c
        else:
            prev_rank = (1 if prev.is_interior else 0, -prev.dist_center, prev.utr_bp, -prev.start0)
            if rank > prev_rank:
                best_by_sig[key] = c

    deduped = list(best_by_sig.values())
    if not prune_edge_fragments:
        deduped.sort(key=lambda g: (g.chrom, g.start0, g.end0, g.strand))
        return deduped

    # 2. Prune (a) strict subset-isoform duplicates, (b) edge fragments enclosed in interior genes, and
    #    (c) lower-ranked redundant cross-tile overlapping predictions sharing >=50% CDS bp with >=1 shared CDS boundary (or >=80% CDS bp)
    by_cs: Dict[Tuple[str, str], List[GeneCandidate]] = collections.defaultdict(list)
    for c in deduped:
        by_cs[(c.chrom, c.strand)].append(c)

    kept: List[GeneCandidate] = []
    for (_, _), group in by_cs.items():
        # Sort strongest first: interior > more CDS bp > closer to tile center > more UTR
        ordered = sorted(
            group,
            key=lambda g: (
                1 if g.is_interior else 0,
                sum(b - a for a, b in g.cds_sig),
                -g.dist_center,
                g.utr_bp,
                -g.start0,
            ),
            reverse=True,
        )
        survivors: List[GeneCandidate] = []
        for g in ordered:
            g_tx_sets = {tx["cds_coords"] for tx in g.txs}
            g_cds_len = max(1, sum(b - a for a, b in g.cds_sig))
            subsumed = False
            for prev in survivors:
                prev_tx_sets = {tx["cds_coords"] for tx in prev.txs}
                if g_tx_sets <= prev_tx_sets:
                    subsumed = True
                    break
                if prev.source_tile != g.source_tile or not g.is_interior:
                    ov = _cds_overlap_bp(g.cds_sig, prev.cds_sig)
                    if ov <= 0:
                        continue
                    frac = ov / float(g_cds_len)
                    if frac >= 0.80 or (frac >= 0.50 and _shares_cds_boundary(g.cds_sig, prev.cds_sig)):
                        subsumed = True
                        break
            if not subsumed:
                survivors.append(g)
        kept.extend(survivors)

    kept.sort(key=lambda g: (g.chrom, g.start0, g.end0, g.strand))
    return kept


def write_candidates_gff3(candidates: Sequence[GeneCandidate], out_path: Path, source: str = "transgenic_v2", cds_only: bool = False) -> int:
    """Write strictly valid hierarchical sorted GFF3 from reconciled GeneCandidates. Returns gene count."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_genes = 0
    with open(out_path, "w") as fh:
        fh.write("##gff-version 3\n")
        for gi, g in enumerate(candidates, 1):
            gid = f"{source}.{g.chrom}.g{gi}"
            tx_blocks = []
            for ti, tx in enumerate(g.txs, 1):
                feats = [f for f in tx["feats"] if (not cds_only or f[0] == "CDS")]
                if not feats:
                    continue
                st = tx["strand"]
                tid = f"{gid}.t{ti}"
                ivs_1 = sorted((s0 + 1, e0) for _, s0, e0, _ in feats)
                merged_exons = [list(ivs_1[0])]
                for s1, e1 in ivs_1[1:]:
                    if s1 <= merged_exons[-1][1] + 1:
                        merged_exons[-1][1] = max(merged_exons[-1][1], e1)
                    else:
                        merged_exons.append([s1, e1])
                tx_min, tx_max = min(x[0] for x in merged_exons), max(x[1] for x in merged_exons)
                ex_lines = [
                    f"{g.chrom}\t{source}\texon\t{es}\t{ee}\t.\t{st}\t.\tID={tid}.exon{ei};Parent={tid}"
                    for ei, (es, ee) in enumerate(merged_exons, 1)
                ]
                cnt = collections.Counter()
                f_lines = []
                for ftype, s0, e0, ph in sorted(feats, key=lambda x: (x[1], x[2], x[0])):
                    cnt[ftype] += 1
                    fid = f"{tid}.{ftype}{cnt[ftype]}"
                    f_lines.append(f"{g.chrom}\t{source}\t{ftype}\t{s0 + 1}\t{e0}\t.\t{st}\t{ph}\tID={fid};Parent={tid}")
                tx_blocks.append((tx_min, tx_max, st, tid, ex_lines, f_lines))
            if not tx_blocks:
                continue
            n_genes += 1
            g_min = min(x[0] for x in tx_blocks)
            g_max = max(x[1] for x in tx_blocks)
            fh.write(f"{g.chrom}\t{source}\tgene\t{g_min}\t{g_max}\t.\t{g.strand}\t.\tID={gid}\n")
            for tx_min, tx_max, st, tid, ex_lines, f_lines in tx_blocks:
                fh.write(f"{g.chrom}\t{source}\tmRNA\t{tx_min}\t{tx_max}\t.\t{st}\t.\tID={tid};Parent={gid}\n")
                for l in ex_lines:
                    fh.write(l + "\n")
                for l in f_lines:
                    fh.write(l + "\n")
    return n_genes


def filter_and_normalize_ref_gff3(ref_gff3: Path, out_gff3: Path, chroms: Optional[Sequence[str]] = None, cds_only: bool = False) -> Path:
    """Filter reference GFF3 to selected chromosomes (and optionally keep only CDS/mRNA/gene hierarchy for fair CDS gffcompare)."""
    want = set(chroms) if chroms else None
    keep_types = {"gene", "mRNA", "transcript", "CDS"} if cds_only else {"gene", "mRNA", "transcript", "exon", "CDS", "five_prime_UTR", "three_prime_UTR"}
    out_gff3.parent.mkdir(parents=True, exist_ok=True)
    with open(ref_gff3) as src, open(out_gff3, "w") as dst:
        dst.write("##gff-version 3\n")
        for line in src:
            if not line.strip() or line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) != 9:
                continue
            if want is not None and cols[0] not in want:
                continue
            if cols[2] not in keep_types:
                continue
            dst.write(line if line.endswith("\n") else line + "\n")
    return out_gff3


def parse_gff3_cds_structures(path: Path, chroms: Optional[Sequence[str]] = None):
    """Parse CDS intervals, boundaries, transcript chains, intron chains from any valid GFF3 file."""
    want = set(chroms) if chroms else None
    cds_set = set()
    tx_meta: Dict[str, Tuple[str, str]] = {}
    tx_cds: Dict[str, List[Tuple[int, int]]] = collections.defaultdict(list)
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) != 9:
            continue
        chrom, _, ftype, s1, e1, _, strand, _, attrs_s = cols
        if want is not None and chrom not in want:
            continue
        attrs = dict(part.split("=", 1) for part in attrs_s.split(";") if "=" in part)
        if ftype in ("mRNA", "transcript") and "ID" in attrs:
            tx_meta[attrs["ID"]] = (chrom, strand)
        elif ftype == "CDS":
            a0, b0 = int(s1) - 1, int(e1)
            cds_set.add((chrom, a0, b0, strand))
            for pid in attrs.get("Parent", "").split(","):
                if pid:
                    tx_cds[pid].append((a0, b0))
    tx_chains, intron_chains = set(), set()
    for tid, clist in tx_cds.items():
        if tid not in tx_meta:
            continue
        chrom, strand = tx_meta[tid]
        coords = tuple(sorted(clist))
        tx_chains.add((chrom, strand, coords))
        if len(coords) >= 2:
            intron_chains.add((chrom, strand, tuple((coords[i][1], coords[i + 1][0]) for i in range(len(coords) - 1))))
    return cds_set, tx_chains, intron_chains


def _f1(tp: int, pr: int, rf: int) -> Optional[float]:
    return (2.0 * tp / (pr + rf)) if (pr + rf) > 0 else None


def _merge_intervals(intervals: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    merged: List[Tuple[int, int]] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            prev_start, prev_end = merged[-1]
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _intersect_intervals(
    left: Sequence[Tuple[int, int]], right: Sequence[Tuple[int, int]],
) -> Iterator[Tuple[int, int]]:
    """Intersect two sorted lists of disjoint half-open intervals."""
    i = j = 0
    while i < len(left) and j < len(right):
        left_start, left_end = left[i]
        right_start, right_end = right[j]
        start, end = max(left_start, right_start), min(left_end, right_end)
        if start < end:
            yield start, end
        if left_end <= right_end:
            i += 1
        else:
            j += 1


def _cds_base_f1(
    ref_cds: Iterable[Tuple[str, int, int, str]],
    pred_cds: Iterable[Tuple[str, int, int, str]],
    spans: Optional[Sequence[Tuple[int, int]]] = None,
) -> Optional[float]:
    mask = _merge_intervals(spans) if spans is not None else None

    def coverage(cds):
        groups = collections.defaultdict(list)
        for chrom, start, end, strand in cds:
            groups[(chrom, strand)].append((start, end))
        merged = {key: _merge_intervals(intervals) for key, intervals in groups.items()}
        if mask is None:
            return merged
        return {key: list(_intersect_intervals(intervals, mask)) for key, intervals in merged.items()}

    ref = coverage(ref_cds)
    pred = coverage(pred_cds)
    tp = sum(
        end - start
        for key in ref.keys() & pred.keys()
        for start, end in _intersect_intervals(ref[key], pred[key])
    )
    pr = sum(end - start for intervals in pred.values() for start, end in intervals)
    rf = sum(end - start for intervals in ref.values() for start, end in intervals)
    return _f1(tp, pr, rf)


def score_cds_bases_in_spans(
    ref_gff3: Path, pred_gff3: Path, chrom: str, spans: Sequence[Tuple[int, int]],
) -> Optional[float]:
    """Score strand-specific CDS bases from both GFF3s inside the union of the given spans."""
    ref_cds, _, _ = parse_gff3_cds_structures(ref_gff3, chroms=[chrom])
    pred_cds, _, _ = parse_gff3_cds_structures(pred_gff3, chroms=[chrom])
    return _cds_base_f1(ref_cds, pred_cds, spans)


def score_whole_genome_cds(ref_gff3: Path, pred_gff3: Path, chroms: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Compute exact genome-wide CDS base, boundary, interval, transcript-chain, and intron-chain F1."""
    ref_cds, ref_tx, ref_ic = parse_gff3_cds_structures(ref_gff3, chroms=chroms)
    pred_cds, pred_tx, pred_ic = parse_gff3_cds_structures(pred_gff3, chroms=chroms)

    rb = {(c, a, s, "a") for c, a, b, s in ref_cds} | {(c, b, s, "b") for c, a, b, s in ref_cds}
    pb = {(c, a, s, "a") for c, a, b, s in pred_cds} | {(c, b, s, "b") for c, a, b, s in pred_cds}

    return {
        "n_ref_cds": len(ref_cds),
        "n_pred_cds": len(pred_cds),
        "n_ref_tx": len(ref_tx),
        "n_pred_tx": len(pred_tx),
        "cds_bp_f1": _cds_base_f1(ref_cds, pred_cds),
        "boundary_f1": _f1(len(rb & pb), len(pb), len(rb)),
        "interval_f1": _f1(len(ref_cds & pred_cds), len(pred_cds), len(ref_cds)),
        "cds_tx_exact": _f1(len(ref_tx & pred_tx), len(pred_tx), len(ref_tx)),
        "intron_chain_exact": _f1(len(ref_ic & pred_ic), len(pred_ic), len(ref_ic)),
    }


# Version the test-block metric because older summaries used only fully contained CDS.
TEST_BLOCK_SCORING_VERSION = "cds-span-union-v1"


def score_test_block_cds(
    ref_cds: Path,
    pred_cds: Path,
    ref_test_cds: Path,
    pred_test_cds: Path,
    chrom: str,
    spans: Sequence[Tuple[int, int]],
) -> Dict[str, Any]:
    """Score contained structures and all strand-specific CDS bases inside the test spans."""
    scores = score_whole_genome_cds(ref_test_cds, pred_test_cds, chroms=[chrom])
    scores["cds_bp_f1"] = score_cds_bases_in_spans(ref_cds, pred_cds, chrom, spans)
    return scores


def run_gffcompare(ref_path: Path, pred_path: Path, out_prefix: Path, gffcompare_bin: Optional[str]) -> Dict[str, Any]:
    if not gffcompare_bin:
        return {"status": "skipped_no_gffcompare"}
    if not pred_path.is_file():
        return {"status": "empty_prediction"}
    with pred_path.open() as pred_file:
        if not any(line.strip() and not line.startswith("#") for line in pred_file):
            return {"status": "empty_prediction"}

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    # Read this invocation's statistics from a fresh output prefix.
    with tempfile.TemporaryDirectory(prefix=f".{out_prefix.name}.", dir=out_prefix.parent) as run_dir:
        run_prefix = Path(run_dir) / out_prefix.name
        try:
            proc = subprocess.run(
                [gffcompare_bin, "-r", str(ref_path), "-o", str(run_prefix), str(pred_path)],
                capture_output=True, text=True,
            )
        except OSError as exc:
            return {"status": "error", "returncode": None, "stderr": str(exc)[-500:]}
        if proc.returncode != 0:
            return {"status": "error", "returncode": proc.returncode, "stderr": proc.stderr[-500:]}
        stats_path = Path(f"{run_prefix}.stats")
        txt = stats_path.read_text() if stats_path.is_file() else ""
        if not txt.strip():
            return {
                "status": "error",
                "returncode": 0,
                "stderr": proc.stderr[-500:] or "gffcompare did not write a nonempty .stats file",
            }
        for path in list(run_prefix.parent.iterdir()):
            path.replace(out_prefix.parent / path.name)

    levels = {}
    for lvl in ("Base", "Exon", "Intron", "Intron chain", "Transcript", "Locus"):
        pat = rf"^\s*{re.escape(lvl)} level:\s*([0-9.NAna]+)\s*\|\s*([0-9.NAna]+)\s*\|"
        m = re.search(pat, txt, re.MULTILINE)
        if m:
            sn = None if m.group(1).upper() == "NA" else float(m.group(1))
            sp = None if m.group(2).upper() == "NA" else float(m.group(2))
            f1 = (2.0 * sn * sp / (sn + sp)) if (sn is not None and sp is not None and (sn + sp) > 0) else None
            levels[lvl.lower().replace(" ", "_")] = {"sn": sn, "sp": sp, "f1": f1}
    loci_counts = {}
    for key, label in (("missed_loci", "Missed loci"), ("novel_loci", "Novel loci")):
        m = re.search(rf"{re.escape(label)}:\s+(\d+)/(\d+)", txt)
        if m:
            loci_counts[key] = int(m.group(1))
            loci_counts[f"{key}_total"] = int(m.group(2))
    return {"status": "ok", "levels": levels, "loci_counts": loci_counts}
