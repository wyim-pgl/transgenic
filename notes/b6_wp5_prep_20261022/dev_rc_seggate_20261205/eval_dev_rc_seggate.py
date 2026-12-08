#!/usr/bin/env python3
"""Diagnostic & Track A-2 runner on pgl-gpu:
1. Paired Forward vs Reverse-Complement decoding on dev_multitier_t1clean (+ seg_logits & bnd_logits per gene).
2. Optional fast encoder-only seg_logits scoring of already-decoded cohort180_records.jsonl (<20s GPU!).
3. CPU-side Track A-2 seg_logits gate sweep & Forward vs RC quartile/bootstrap audit.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
S4_DIR = Path(os.environ.get("S4_DIR", "/home/pgl/scratch1/wyim/wp5_decode/a2/step4_unified_20261202"))
for _p in (HERE, S4_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import _dag_cache_utils as CU  # noqa: E402
import eos_gate_fallback as EGF  # noqa: E402
with CU.temporary_torch_stub_if_missing():
    import step4_core as S4  # noqa: E402


def compute_gene_seg_features(
    gsf_v2s: str,
    seg_probs: np.ndarray,   # [L, 11] float32
    bnd_probs: np.ndarray,   # [L, 11] float32
    rb,
    tr_sig_mask: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    if not gsf_v2s or gsf_v2s == rb.EMPTY:
        return []
    L = int(seg_probs.shape[0])
    out = []
    for gi, (items, feats, plans) in enumerate(rb.parse_gsf(gsf_v2s)):
        cds_ivs = []
        strands = set()
        for pl in plans:
            for n in pl:
                if n not in feats:
                    continue
                a0, b0, st = feats[n]
                if re.sub(r"\d+$", "", n) == "CDS":
                    a = max(0, min(L, int(a0)))
                    b = max(0, min(L, int(b0)))
                    if b > a:
                        cds_ivs.append((a, b))
                        strands.add(st)
        if not cds_ivs or len(strands) != 1:
            continue
        st = next(iter(strands))
        cds_ivs = sorted(set(cds_ivs))
        # union CDS intervals
        merged = []
        for a, b in cds_ivs:
            if not merged or a > merged[-1][1]:
                merged.append([a, b])
            else:
                merged[-1][1] = max(merged[-1][1], b)
        cds_idx = np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in merged])
        cds_bp = int(cds_idx.size)
        if cds_bp == 0:
            continue
        same_cols = [5, 6, 7] if st == "+" else [8, 9, 10]
        p_cds_same = float(seg_probs[cds_idx][:, same_cols].sum(axis=1).mean())
        p_cds_any = float(seg_probs[cds_idx][:, 5:11].sum(axis=1).mean())
        p_ig = float(seg_probs[cds_idx, 0].mean())
        # max non-zero boundary prob over CDS endpoints
        edge_pts = []
        for a, b in merged:
            edge_pts.append(min(L - 1, a))
            edge_pts.append(max(0, min(L - 1, b - 1)))
        edge_arr = np.asarray(edge_pts, dtype=np.int64)
        p_bnd = float((1.0 - bnd_probs[edge_arr, 0]).mean())
        ev_cov = float(tr_sig_mask[cds_idx].mean()) if tr_sig_mask is not None else None
        out.append({
            "gene_idx": gi,
            "strand": st,
            "start0": int(merged[0][0]),
            "end0": int(merged[-1][1]),
            "cds_bp": cds_bp,
            "n_exons": len(merged),
            "p_cds_same": round(p_cds_same, 5),
            "p_cds_any": round(p_cds_any, 5),
            "p_ig": round(p_ig, 5),
            "p_bnd": round(p_bnd, 5),
            "ev_cov": round(ev_cov, 5) if ev_cov is not None else None,
        })
    return out


def setup_model_and_ctx(args):
    import torch

    paths = S4.auto_detect_paths(args.repo_dir, args.v2s_dir, args.step25_scripts_dir)
    rb, er, v2, _, hooks = S4.load_v2s_toolkit(paths["v2s"])
    dev = torch.device(args.device)
    model, ck, cfg = S4.load_step25_v2_model(
        Path(args.ckpt), paths["repo"], paths["step25_scripts"], dev,
        config_path=Path(args.config) if args.config else None,
        e22_safetensors=Path(args.e22_safetensors) if args.e22_safetensors else None,
        base_v2_ckpt=Path(args.base_v2_ckpt) if args.base_v2_ckpt else None,
    )
    from transformers import AutoTokenizer
    from transgenic.datasets import b6_dataset
    from transgenic.model import constrained_decoding_txnum as cd_tx
    from transgenic.model.tokenization_transgenic import GFFTokenizer
    from transgenic.training import b6_runtime as rt
    from transgenic.utils import gsf_contract as gc, gsf_grammar_txnum as gg, gsf_txnum_normalize as norm_mod
    import step25_biptr_model as M1

    hf_home = os.environ.get("HF_HOME")
    if not hf_home:
        for h_cand in (paths["repo"] / "HFmodels", Path.home() / "lsativa_rerun" / "HFmodels", Path.home() / ".cache" / "huggingface"):
            if h_cand.is_dir():
                hf_home = str(h_cand)
                break
    hyena_rev = os.environ.get("HYENA_REVISION", "0a629abf9c7f85b4ec9aa6a1aefa3adcf1907446")
    enc_tok = None
    for cdir in (hf_home, str(Path(hf_home) / "hub") if hf_home else None, None):
        for rev in (hyena_rev, None):
            try:
                kw = {"trust_remote_code": True, "local_files_only": True}
                if cdir:
                    kw["cache_dir"] = cdir
                if rev:
                    kw["revision"] = rev
                enc_tok = AutoTokenizer.from_pretrained(cfg["encoder_model"], **kw)
                break
            except Exception:
                pass
        if enc_tok is not None:
            break
    if enc_tok is None:
        raise RuntimeError(f"Failed to load tokenizer (HF_HOME={hf_home})")
    gff_tok = GFFTokenizer(vocab_version=cfg.get("gff_vocab_version", "v3"))

    class StartAwareTxnumProc(cd_tx.GSFGrammarTxnumLogitsProcessor):
        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
            if input_ids.shape[1] > 1:
                return super().__call__(input_ids[:, 1:], scores)
            mask = torch.full_like(scores, float("-inf"))
            mask[:, [self.tok2id["<s>"]]] = 0.0
            return scores + mask

    ctx = {
        "device": dev, "b6_dataset": b6_dataset, "rt": rt, "enc_tok": enc_tok, "gff_tok": gff_tok,
        "proc_cls": StartAwareTxnumProc, "norm_mod": norm_mod, "gc": gc, "gg": gg,
        "rb": rb, "er": er, "v2": v2, "hooks": hooks, "canonicalize_fn": M1.canonicalize_gsf_v1,
    }
    return model, ctx


def run_bundle(model, ctx, bundle_jsonl: Path, ev_npz_path: Optional[Path], out_dir: Path, decode_cfg: S4.DecodeConfig,
               max_length: int, existing_records_jsonl: Optional[Path] = None, eos_min_prob: Optional[float] = None):
    import torch
    import step4_pipeline as P4  # noqa: E402

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(bundle_jsonl) if l.strip()]
    ev_lk = S4.EvidenceLookup(ev_npz_path) if (ev_npz_path and ev_npz_path.is_file()) else None
    existing = {}
    if existing_records_jsonl and existing_records_jsonl.is_file():
        for l in open(existing_records_jsonl):
            if l.strip():
                r = json.loads(l)
                existing[int(r["rn"])] = r

    rec_path = out_dir / "records.jsonl"
    done = {}
    if rec_path.is_file():
        for l in open(rec_path):
            if l.strip():
                try:
                    r = json.loads(l)
                    done[int(r["rn"])] = r
                except json.JSONDecodeError:
                    break

    rb = ctx["rb"]
    gff_tok = ctx["gff_tok"]
    vocab = gff_tok.get_vocab()
    eos_id, empty_id = vocab["</s>"], vocab["<empty>"]
    sig_cols = [c for c in range(31) if c not in (7, 15, 23)]

    eos_gate = float(eos_min_prob) if (eos_min_prob is not None and float(eos_min_prob) > 0.0) else None
    bd_fn, val_fn, dec_trace = EGF.make_gated_decode_hooks(S4.validate_and_refine_ids, S4._inv_softplus, eos_min_prob=eos_gate)

    t0 = time.time()
    mode_open = "a" if done else "w"
    with open(rec_path, mode_open) as rf:
        for idx, row in enumerate(rows):
            rn = int(row["rn"])
            if rn in done:
                continue
            L = len(row["sequence"])
            rec = {
                "rn": rn, "locus_id": row["locus_id"], "species": row["species"],
                "window_len": L, "gff": row["gff"],
                "n_chains": row.get("n_chains", 0), "tracks_nonzero_bp": row.get("tracks_nonzero_bp", 0),
            }
            tr_sig_mask = None
            if ev_lk is not None and ev_lk.has_rn(rn):
                tr_arr = ev_lk.get(rn, L)[0]
                tr_sig_mask = np.any(np.asarray(tr_arr)[:, sig_cols] != 0, axis=1)

            modes = ("de_novo", "evidence_on") if ev_lk is not None else ("de_novo",)
            for mode in modes:
                is_dn = (mode == "de_novo")
                col, seq_p = P4.build_window_batch(
                    row["sequence"], rn, ev_lk, ctx["b6_dataset"], ctx["rt"], ctx["enc_tok"], is_denovo=is_dn
                )
                feats = P4.encode_window_features(model, col, is_dn, ctx["device"])
                seg_probs = torch.softmax(feats["seg_logits"][0, :L].float(), dim=-1).cpu().numpy()
                bnd_probs = torch.softmax(feats["bnd_logits"][0, :L].float(), dim=-1).cpu().numpy()
                if rn in existing and mode in existing[rn]:
                    res = dict(existing[rn][mode])
                else:
                    proc = ctx["proc_cls"](gff_tok, [len(seq_p)], num_beams=decode_cfg.num_beams, v2=True, v3=True)
                    ids = bd_fn(
                        model, feats, proc,
                        num_beams=decode_cfg.num_beams, max_length=max_length,
                        eos_token_id=eos_id, empty_token_id=empty_id, use_cache=True,
                        empty_prob_threshold=decode_cfg.empty_prob_threshold,
                        poe_scale=decode_cfg.poe_scale,
                    )
                    res = val_fn(
                        ids, gff_tok, ctx["norm_mod"], ctx["gc"], ctx["gg"], rb, ctx["v2"], ctx["hooks"],
                        seq_p, len(seq_p), max_length, ctx["canonicalize_fn"],
                        v2s_k=decode_cfg.v2s_k, v2s_lam=decode_cfg.v2s_lam,
                    )
                    res["dec"] = dec_trace.to_dict()
                del feats
                gsf_out = res.get("gsf_v2s", "") if res.get("status") == "non-empty-valid" else ""
                res["gene_feats"] = compute_gene_seg_features(
                    gsf_out, seg_probs, bnd_probs, rb, None if is_dn else tr_sig_mask
                )
                # Window-level max seg CDS confidence for <empty> check
                res["win_max_cds_p"] = round(float(seg_probs[:, 5:11].sum(axis=1).max()), 5)
                res["win_mean_cds_p"] = round(float(seg_probs[:, 5:11].sum(axis=1).mean()), 5)
                rec[mode] = res
            rf.write(json.dumps(rec) + "\n")
            rf.flush()
            if (idx + 1) % 20 == 0 or idx + 1 == len(rows):
                torch.cuda.empty_cache()
                print(f"  [{out_dir.name} {idx+1}/{len(rows)} t={time.time()-t0:.1f}s]", flush=True)
    if ev_lk is not None:
        ev_lk.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step3_biptr_v2_20261202/best_valid.pt")
    ap.add_argument("--base-v2-ckpt", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step25_gate_20261202/runs_v2/step25v2_best_dev.pt")
    ap.add_argument("--e22-safetensors", default="/home/pgl/scratch1/wyim/wp5_decode/a2/ckpt_e22/B6/epoch_22/model.safetensors")
    ap.add_argument("--config", default="/home/wyim/wp5/src_40c96b8/configs/b6_400m_win_v3.json")
    ap.add_argument("--repo-dir", default="/home/wyim/wp5/src_40c96b8")
    ap.add_argument("--v2s-dir", default="/home/pgl/scratch1/wyim/wp5_decode/a2/boundary_refine_20261107/frozen_v2")
    ap.add_argument("--step25-scripts-dir", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step25_gate_20261202/scripts")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-length", type=int, default=8193)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--ev-npz", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--existing-records", default=None, help="If given, skip beam search and only compute seg_logits features")
    ap.add_argument("--eos-min-prob", type=float, default=0.0, help="Optional EOS probability threshold (e.g., 0.5) with longest-valid fallback")
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    if not os.environ.get("HF_HOME") and Path("/home/wyim/lsativa_rerun/HFmodels").is_dir():
        os.environ["HF_HOME"] = "/home/wyim/lsativa_rerun/HFmodels"

    model, ctx = setup_model_and_ctx(args)
    dcfg = S4.DecodeConfig(num_beams=2, empty_prob_threshold=0.85, poe_scale=1.0, v2s_k=50, v2s_lam=0.05)
    run_bundle(
        model, ctx, Path(args.jsonl),
        Path(args.ev_npz) if args.ev_npz and args.ev_npz != "none" else None,
        Path(args.out_dir), dcfg, args.max_length,
        Path(args.existing_records) if args.existing_records else None,
        eos_min_prob=args.eos_min_prob,
    )
    print("EVAL_DEV_RC_SEGGATE_DONE", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
