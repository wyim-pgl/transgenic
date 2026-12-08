"""Unified Stage 4 Pipeline: Inference-Time Tuning (2a) + Multi-Tier (30k/61k/129k) & Cohort180 Eval + Whole-Genome GFF3 vs Helixer.

Works on pgl-gpu, DeltaAI, and CloudBank EC2 from one command.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import step4_core as S4  # noqa: E402
import step4_proteome_eval as P4P  # noqa: E402


def _load_dag_cache_utils():
    p = THIS_DIR.parent / "dev_rc_seggate_20261205" / "_dag_cache_utils.py"
    if not p.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_step4_dag_cache_utils", str(p))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_CACHE_UTILS = _load_dag_cache_utils()


def _file_sha256(path: Optional[Any]) -> Optional[str]:
    if _CACHE_UTILS is not None:
        return _CACHE_UTILS.file_sha256(path)
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _rows_sha256(rows: Sequence[Dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for r in rows:
        seq_sha = hashlib.sha256(str(r.get("sequence", "")).encode("ascii", errors="ignore")).hexdigest()
        h.update(f"{int(r['rn'])}|{r.get('locus_id', '')}|{seq_sha}\n".encode("utf-8"))
    return h.hexdigest()


def _resolve_model_provenance(
    ckpt_path: Path,
    repo_dir: Path,
    config_path: Optional[Path],
    e22_safetensors: Optional[Path],
    base_v2_ckpt: Optional[Path],
) -> Dict[str, Any]:
    cfg_p = config_path
    if cfg_p is None:
        for cand in (
            repo_dir / "configs" / "b6_400m_win_v3.json",
            repo_dir / "configs" / "b6_400m_win_v3_wp5_pilot.json",
        ):
            if cand.is_file():
                cfg_p = cand
                break
    e22_p = e22_safetensors
    if e22_p is None:
        for cand in (
            Path("/home/pgl/scratch1/wyim/wp5_decode/a2/ckpt_e22/B6/epoch_22/model.safetensors"),
            Path("/work/runs/b6_a2_bridge/B6/epoch_22/model.safetensors"),
            Path("/opt/dlami/nvme/transgenic/runs/b6_a2_bridge/B6/epoch_22/model.safetensors"),
            Path.home() / "transgenic_work/runs/b6_a2_bridge/B6/epoch_22/model.safetensors",
        ):
            if cand.is_file():
                e22_p = cand
                break
    return {
        "ckpt": str(ckpt_path),
        "ckpt_sha256": _file_sha256(ckpt_path),
        "base_v2_ckpt": str(base_v2_ckpt) if base_v2_ckpt else None,
        "base_v2_sha256": _file_sha256(base_v2_ckpt),
        "e22_safetensors": str(e22_p) if e22_p else None,
        "e22_safetensors_sha256": _file_sha256(e22_p),
        "config": str(cfg_p) if cfg_p else None,
        "config_sha256": _file_sha256(cfg_p),
    }


def stratum_of(row: Dict[str, Any]) -> str:
    if row.get("n_chains", 0) > 0:
        return "with_chains"
    if row.get("tracks_nonzero_bp", 0) > 0:
        return "tracks_only"
    return "no_evidence"


def _write_json_atomic(path: Path, obj: Any) -> None:
    if _CACHE_UTILS is not None:
        _CACHE_UTILS.write_json_atomic(path, obj, indent=1, sort_keys=False)
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(path)


def _load_jsonl_resume(
    meta_path: Path,
    rec_path: Path,
    expected_meta: Dict[str, Any],
    key_field: str,
) -> Dict[int, Dict[str, Any]]:
    """Load matching completed JSONL records cleanly; truncates any partial trailing line on resume."""
    if not (meta_path.is_file() and rec_path.is_file()):
        return {}
    try:
        if json.loads(meta_path.read_text()) != expected_meta:
            return {}
    except Exception:
        return {}
    loaded: Dict[int, Dict[str, Any]] = {}
    valid_raw_lines: List[str] = []
    truncated = False
    with open(rec_path) as rf:
        for line in rf:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                truncated = True
                break
            loaded[int(rec[key_field])] = rec
            valid_raw_lines.append(s)
    if truncated and valid_raw_lines:
        tmp = rec_path.with_suffix(rec_path.suffix + ".tmp")
        tmp.write_text("\n".join(valid_raw_lines) + "\n")
        tmp.replace(rec_path)
    return loaded


def build_window_batch(
    seq_dna: str,
    rn: int,
    ev_npz: Optional[Any],
    b6_dataset,
    rt_mod,
    enc_tok,
    is_denovo: bool,
    model_len: Optional[int] = None,
):
    L_eff = model_len if model_len is not None else len(seq_dna)
    if len(seq_dna) < L_eff:
        seq_padded = seq_dna + ("N" * (L_eff - len(seq_dna)))
    else:
        seq_padded = seq_dna[:L_eff]

    enc_out = enc_tok(seq_padded)
    ids = np.asarray(enc_out[0] if isinstance(enc_out, tuple) else enc_out["input_ids"][:-1], dtype=np.int64)
    if len(ids) != L_eff:
        raise ValueError(f"Encoded DNA length {len(ids)} != expected {L_eff} (rn={rn})")

    if is_denovo or ev_npz is None or not ev_npz.has_rn(rn):
        ev_tracks = np.zeros((L_eff, 31), dtype=np.float16)
        cpos = np.zeros((512, 2), dtype=np.int64)
        cfeat = np.zeros((512, 6), dtype=np.int16)
        cmask = np.zeros((512,), dtype=bool)
    else:
        ev_tracks, cpos, cfeat, cmask = ev_npz.get(rn, L_eff)

    sample = {
        "input_ids": ids,
        "attention_mask": np.ones(L_eff, dtype=bool),
        "evidence_tracks": ev_tracks,
        "labels": None,
        "chain_pos": cpos,
        "chain_feat": cfeat,
        "chain_mask": cmask,
        "meta": {"row": str(rn), "epoch": 0, "arm": "B6", "uniforms_sha256": "0" * 64, "resolved": {}, "context_kind": "eval"},
    }
    collated = b6_dataset.b6_collate_fn_torch([sample])
    if is_denovo:
        collated = rt_mod.de_novo_view(collated)
    return collated, seq_padded


def encode_window_features(model, collated, is_denovo: bool, device: torch.device) -> Dict[str, torch.Tensor]:
    ii = collated["input_ids"].to(device)
    ev = collated["evidence_tracks"].to(device)
    cidx = None if is_denovo else collated["chain_idx"].to(device)
    cft = None if is_denovo else collated["chain_feat"].to(device)
    cmsk = None if is_denovo else collated["chain_mask"].to(device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        return model.encode_features(ii, ev, chain_idx=cidx, chain_feat=cft, chain_mask=cmsk)


def _infer_window_gsf(
    model,
    seq_dna: str,
    rn: int,
    ev_npz: Optional[Any],
    decode_cfg: S4.DecodeConfig,
    runtime_ctx: Dict[str, Any],
    max_length: int,
    is_denovo: bool,
    model_len: Optional[int] = None,
) -> Dict[str, Any]:
    """Run single-window/tile encoding, constrained beam decoding, and v2s boundary refinement."""
    b6_ds, rt_mod, enc_tok, gff_tok, proc_cls = (
        runtime_ctx["b6_dataset"],
        runtime_ctx["rt"],
        runtime_ctx["enc_tok"],
        runtime_ctx["gff_tok"],
        runtime_ctx["proc_cls"],
    )
    vocab = gff_tok.get_vocab()
    eos_id, empty_id = vocab["</s>"], vocab["<empty>"]
    col, seq_p = build_window_batch(
        seq_dna, rn, ev_npz, b6_ds, rt_mod, enc_tok, is_denovo=is_denovo, model_len=model_len
    )
    feats = encode_window_features(model, col, is_denovo, runtime_ctx["device"])
    L_eff = len(seq_p)
    proc = proc_cls(gff_tok, [L_eff], num_beams=decode_cfg.num_beams, v2=True, v3=True)
    ids = S4.beam_decode_from_feats(
        model, feats, proc,
        num_beams=decode_cfg.num_beams,
        max_length=max_length,
        eos_token_id=eos_id,
        empty_token_id=empty_id,
        use_cache=True,
        empty_prob_threshold=decode_cfg.empty_prob_threshold,
        poe_scale=decode_cfg.poe_scale,
    )
    del feats
    return S4.validate_and_refine_ids(
        ids,
        gff_tok,
        runtime_ctx["norm_mod"],
        runtime_ctx["gc"],
        runtime_ctx["gg"],
        runtime_ctx["rb"],
        runtime_ctx["v2"],
        runtime_ctx["hooks"],
        seq_p,
        L_eff,
        max_length,
        runtime_ctx["canonicalize_fn"],
        v2s_k=decode_cfg.v2s_k,
        v2s_lam=decode_cfg.v2s_lam,
    )


def score_window_list(rows, pred_gsfs: Dict[int, str], rb, er) -> Dict[str, Any]:
    """Compute exact boundary, interval, CDS bp, transcript-chain, and intron-chain F1 over a list of window rows."""
    pairs = []
    sums = {k: [0, 0, 0] for k in ("tx", "ic")}
    for r in rows:
        rn = int(r["rn"])
        g_pred = pred_gsfs.get(rn, "")
        p_cds, p_tx, p_ic, _ = S4.gsf_cds_structures(g_pred, rb)
        r_cds, r_tx, r_ic, _ = S4.gsf_cds_structures(r["gff"], rb)
        pairs.append((p_cds, r_cds))
        sums["tx"][0] += len(p_tx & r_tx)
        sums["tx"][1] += len(p_tx)
        sums["tx"][2] += len(r_tx)
        sums["ic"][0] += len(p_ic & r_ic)
        sums["ic"][1] += len(p_ic)
        sums["ic"][2] += len(r_ic)

    m = er.metrics(pairs)
    f1 = lambda p, r_: (2.0 * p * r_ / (p + r_)) if (p is not None and r_ is not None and (p + r_) > 0) else 0.0
    prf = lambda tp, pr, rf: (2.0 * tp / (pr + rf)) if (pr + rf) > 0 else 0.0
    bf1 = f1(m["boundary_precision"], m["boundary_recall"])
    ivf1 = f1(m["interval_precision"], m["interval_recall"])
    bpf1 = f1(m["cds_bp_precision"], m["cds_bp_recall"])
    txf1 = prf(*sums["tx"])
    icf1 = prf(*sums["ic"])
    return {
        "n_windows": len(rows),
        "cds_bp_f1": bpf1,
        "boundary_f1": bf1,
        "boundary_precision": m["boundary_precision"],
        "boundary_recall": m["boundary_recall"],
        "interval_f1": ivf1,
        "cds_tx_exact": txf1,
        "intron_chain_exact": icf1,
    }


def build_tuning_candidates(args) -> List[S4.DecodeConfig]:
    explicit = getattr(args, "tune_configs", None)
    if explicit:
        out = []
        for item in explicit.split(","):
            item = item.strip()
            if not item:
                continue
            parts = [p.strip() for p in item.split(":")]
            b = int(parts[0])
            t = None if parts[1].lower() == "none" else float(parts[1])
            ps = float(parts[2]) if len(parts) > 2 else 1.0
            lm = float(parts[3]) if len(parts) > 3 else 0.05
            out.append(S4.DecodeConfig(num_beams=b, empty_prob_threshold=t, poe_scale=ps, v2s_k=args.v2s_k, v2s_lam=lm))
        return out
    beams = [int(x) for x in args.tune_beams.split(",") if x.strip()]
    taus = [None if x.strip().lower() == "none" else float(x) for x in args.tune_tau_empty.split(",") if x.strip()]
    poes = [float(x) for x in args.tune_poe_scale.split(",") if x.strip()]
    lams = [float(x) for x in args.tune_v2s_lam.split(",") if x.strip()]
    out = []
    for b in beams:
        for t in taus:
            for ps in poes:
                for lm in lams:
                    out.append(S4.DecodeConfig(num_beams=b, empty_prob_threshold=t, poe_scale=ps, v2s_k=args.v2s_k, v2s_lam=lm))
    return out


def tune_decoding_on_dev48(
    model,
    dev48_rows: List[Dict[str, Any]],
    empty12_rows: List[Dict[str, Any]],
    dev_ev_npz: Optional[Any],
    candidates: List[S4.DecodeConfig],
    runtime_ctx: Dict[str, Any],
    max_length: int,
    out_dir: Path,
) -> Tuple[S4.DecodeConfig, Dict[str, Any]]:
    """Cache encoder features once per dev_valid_48 + empty_12 window, then sweep decoding params cleanly."""
    dev = runtime_ctx["device"]
    b6_ds = runtime_ctx["b6_dataset"]
    rt_mod = runtime_ctx["rt"]
    enc_tok = runtime_ctx["enc_tok"]
    gff_tok = runtime_ctx["gff_tok"]
    proc_cls = runtime_ctx["proc_cls"]
    norm_mod, gc, gg, rb, v2, hooks = (
        runtime_ctx["norm_mod"],
        runtime_ctx["gc"],
        runtime_ctx["gg"],
        runtime_ctx["rb"],
        runtime_ctx["v2"],
        runtime_ctx["hooks"],
    )
    canonicalize_fn = runtime_ctx["canonicalize_fn"]

    vocab = gff_tok.get_vocab()
    eos_id, empty_id = vocab["</s>"], vocab["<empty>"]

    sweep_path = out_dir / "tuning_sweep.json"
    sweep_records: List[Dict[str, Any]] = []
    seen_labels: Dict[str, Dict[str, Any]] = {}
    if sweep_path.is_file():
        try:
            prev = json.loads(sweep_path.read_text())
            for r in prev.get("candidates", []):
                seen_labels[r["label"]] = r
        except Exception:
            seen_labels = {}

    best_cfg = candidates[0]
    best_obj = -1e9
    if all(cfg.label() in seen_labels for cfg in candidates):
        for cfg in candidates:
            rec = seen_labels[cfg.label()]
            sweep_records.append(rec)
            if rec["safe"] and rec["objective"] > best_obj:
                best_obj = rec["objective"]
                best_cfg = cfg
        sweep_out = {"selected": best_cfg.__dict__, "selected_label": best_cfg.label(), "best_objective": best_obj, "candidates": sweep_records}
        _write_json_atomic(sweep_path, sweep_out)
        print(f"[Stage1 Tune] All {len(candidates)} candidates loaded from {sweep_path}; selected={best_cfg.label()} obj={best_obj:.4f}", flush=True)
        return best_cfg, sweep_out

    # Encode all dev48 + empty12 windows ONCE onto GPU/CPU cache (48*30k ~ small memory)
    t0 = time.time()
    cached_dev = []
    for row in dev48_rows:
        rn = int(row["rn"])
        col_dn, seq_p = build_window_batch(row["sequence"], rn, None, b6_ds, rt_mod, enc_tok, is_denovo=True)
        feats_dn = {k: v.cpu() for k, v in encode_window_features(model, col_dn, True, dev).items()}
        feats_ev = None
        if dev_ev_npz is not None and dev_ev_npz.has_rn(rn):
            col_ev, _ = build_window_batch(row["sequence"], rn, dev_ev_npz, b6_ds, rt_mod, enc_tok, is_denovo=False)
            feats_ev = {k: v.cpu() for k, v in encode_window_features(model, col_ev, False, dev).items()}
        cached_dev.append((row, seq_p, feats_dn, feats_ev))

    cached_e12 = []
    for idx_e, row in enumerate(empty12_rows):
        col_e, _ = build_window_batch(row["sequence"], -(idx_e + 1), None, b6_ds, rt_mod, enc_tok, is_denovo=True)
        feats_e = {k: v.cpu() for k, v in encode_window_features(model, col_e, True, dev).items()}
        cached_e12.append((row, feats_e))
    print(f"[Stage1 Tune] Cached encoder features for {len(cached_dev)} dev + {len(cached_e12)} empty windows in {time.time() - t0:.1f}s", flush=True)

    for cfg in candidates:
        if cfg.label() in seen_labels:
            rec = seen_labels[cfg.label()]
            sweep_records.append(rec)
            if rec["safe"] and rec["objective"] > best_obj:
                best_obj = rec["objective"]
                best_cfg = cfg
            print(f"  [Tune {cfg.label()}] (cached obj={rec['objective']:.4f} e_fp={rec['empty_ctrl_fp']}/12)", flush=True)
            continue
        t_c = time.time()
        # 1. Empty controls safety check
        empty_fp = 0
        for row, feats_cpu in cached_e12:
            L = len(row["sequence"])
            feats_gpu = {k: v.to(dev) for k, v in feats_cpu.items()}
            proc = proc_cls(gff_tok, [L], num_beams=cfg.num_beams, v2=True, v3=True)
            ids = S4.beam_decode_from_feats(
                model, feats_gpu, proc, num_beams=cfg.num_beams, max_length=max_length,
                eos_token_id=eos_id, empty_token_id=empty_id, use_cache=True,
                empty_prob_threshold=cfg.empty_prob_threshold, poe_scale=cfg.poe_scale,
            )
            res = S4.validate_and_refine_ids(
                ids, gff_tok, norm_mod, gc, gg, rb, v2, hooks, row["sequence"], L, max_length, canonicalize_fn,
                v2s_k=cfg.v2s_k, v2s_lam=cfg.v2s_lam,
            )
            if res["status"] != "empty":
                empty_fp += 1

        # 2. dev_valid_48 De Novo + optional Evidence-ON decode
        preds_dn, preds_ev = {}, {}
        inv_dn = inv_ev = 0
        for row, seq_p, feats_dn_cpu, feats_ev_cpu in cached_dev:
            rn, L = int(row["rn"]), len(seq_p)
            proc = proc_cls(gff_tok, [L], num_beams=cfg.num_beams, v2=True, v3=True)
            ids_dn = S4.beam_decode_from_feats(
                model, {k: v.to(dev) for k, v in feats_dn_cpu.items()}, proc,
                num_beams=cfg.num_beams, max_length=max_length, eos_token_id=eos_id, empty_token_id=empty_id,
                use_cache=True, empty_prob_threshold=cfg.empty_prob_threshold, poe_scale=cfg.poe_scale,
            )
            r_dn = S4.validate_and_refine_ids(
                ids_dn, gff_tok, norm_mod, gc, gg, rb, v2, hooks, seq_p, L, max_length, canonicalize_fn,
                v2s_k=cfg.v2s_k, v2s_lam=cfg.v2s_lam,
            )
            if r_dn["status"] == "invalid":
                inv_dn += 1
            preds_dn[rn] = r_dn["gsf_v2s"] if r_dn["status"] == "non-empty-valid" else ""

            if feats_ev_cpu is not None:
                proc_ev = proc_cls(gff_tok, [L], num_beams=cfg.num_beams, v2=True, v3=True)
                ids_ev = S4.beam_decode_from_feats(
                    model, {k: v.to(dev) for k, v in feats_ev_cpu.items()}, proc_ev,
                    num_beams=cfg.num_beams, max_length=max_length, eos_token_id=eos_id, empty_token_id=empty_id,
                    use_cache=True, empty_prob_threshold=cfg.empty_prob_threshold, poe_scale=cfg.poe_scale,
                )
                r_ev = S4.validate_and_refine_ids(
                    ids_ev, gff_tok, norm_mod, gc, gg, rb, v2, hooks, seq_p, L, max_length, canonicalize_fn,
                    v2s_k=cfg.v2s_k, v2s_lam=cfg.v2s_lam,
                )
                if r_ev["status"] == "invalid":
                    inv_ev += 1
                preds_ev[rn] = r_ev["gsf_v2s"] if r_ev["status"] == "non-empty-valid" else ""

        m_dn = score_window_list(dev48_rows, preds_dn, rb, runtime_ctx["er"])
        m_ev = score_window_list(dev48_rows, preds_ev, rb, runtime_ctx["er"]) if preds_ev else m_dn
        # Composite objective emphasizing boundary, interval, exact transcript, and intron-chain vs Helixer
        obj = 0.5 * (
            (0.20 * m_dn["cds_bp_f1"] + 0.30 * m_dn["boundary_f1"] + 0.25 * m_dn["interval_f1"] + 0.15 * m_dn["cds_tx_exact"] + 0.10 * m_dn["intron_chain_exact"])
            + (0.20 * m_ev["cds_bp_f1"] + 0.30 * m_ev["boundary_f1"] + 0.25 * m_ev["interval_f1"] + 0.15 * m_ev["cds_tx_exact"] + 0.10 * m_ev["intron_chain_exact"])
        )
        safe = (empty_fp <= 1)
        rec = {
            "label": cfg.label(),
            "config": {"num_beams": cfg.num_beams, "empty_prob_threshold": cfg.empty_prob_threshold, "poe_scale": cfg.poe_scale, "v2s_k": cfg.v2s_k, "v2s_lam": cfg.v2s_lam},
            "empty_ctrl_fp": empty_fp,
            "safe": safe,
            "invalid_dn": inv_dn,
            "invalid_ev": inv_ev,
            "objective": round(obj, 5),
            "de_novo": m_dn,
            "evidence_on": m_ev if preds_ev else None,
            "secs": round(time.time() - t_c, 1),
        }
        sweep_records.append(rec)
        print(
            f"  [Tune {cfg.label()}] e_fp={empty_fp}/12 obj={obj:.4f} "
            f"DN(bf1={m_dn['boundary_f1']:.4f} iv={m_dn['interval_f1']:.4f} tx={m_dn['cds_tx_exact']:.4f}) "
            f"EV(bf1={m_ev['boundary_f1']:.4f} iv={m_ev['interval_f1']:.4f} tx={m_ev['cds_tx_exact']:.4f}) ({rec['secs']}s)",
            flush=True,
        )
        if safe and obj > best_obj:
            best_obj = obj
            best_cfg = cfg
        sweep_out = {"selected": best_cfg.__dict__, "selected_label": best_cfg.label(), "best_objective": best_obj, "candidates": sweep_records}
        _write_json_atomic(sweep_path, sweep_out)

    sweep_out = {"selected": best_cfg.__dict__, "selected_label": best_cfg.label(), "best_objective": best_obj, "candidates": sweep_records}
    _write_json_atomic(sweep_path, sweep_out)
    return best_cfg, sweep_out


def eval_multitier_dataset(
    model,
    rows: List[Dict[str, Any]],
    ev_npz: Optional[Any],
    decode_cfg: S4.DecodeConfig,
    runtime_ctx: Dict[str, Any],
    max_length: int,
    out_dir: Path,
    tag: str,
    helixer_gff3: Optional[Path] = None,
) -> Dict[str, Any]:
    """Evaluate De Novo & Evidence-ON across multi-tier (30720 / 61440 / 129024) windows + optional Helixer GFF3."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = runtime_ctx["device"]
    b6_ds, rt_mod, enc_tok, gff_tok, proc_cls = (
        runtime_ctx["b6_dataset"],
        runtime_ctx["rt"],
        runtime_ctx["enc_tok"],
        runtime_ctx["gff_tok"],
        runtime_ctx["proc_cls"],
    )
    norm_mod, gc, gg, rb, v2, hooks = (
        runtime_ctx["norm_mod"],
        runtime_ctx["gc"],
        runtime_ctx["gg"],
        runtime_ctx["rb"],
        runtime_ctx["v2"],
        runtime_ctx["hooks"],
    )
    canonicalize_fn = runtime_ctx["canonicalize_fn"]
    vocab = gff_tok.get_vocab()
    eos_id, empty_id = vocab["</s>"], vocab["<empty>"]

    preds_dn: Dict[int, str] = {}
    preds_ev: Dict[int, str] = {}
    statuses = {"de_novo": collections.Counter(), "evidence_on": collections.Counter()}
    rec_path = out_dir / f"{tag}_records.jsonl"
    meta_path = out_dir / f"{tag}_meta.json"
    mt_meta = {
        "decode_config": decode_cfg.__dict__,
        "max_length": int(max_length),
        "n_rows": len(rows),
        "bundle_rows_sha256": _rows_sha256(rows),
        "ev_npz_sha256": _file_sha256(getattr(ev_npz, "path", None)) if ev_npz is not None else None,
        "model_provenance": runtime_ctx.get("provenance", {}),
    }
    cached_mt = _load_jsonl_resume(meta_path, rec_path, mt_meta, "rn")
    for rn_p, r_prev in cached_mt.items():
        if "de_novo" in r_prev:
            st = r_prev["de_novo"]["status"]
            statuses["de_novo"][st] += 1
            preds_dn[rn_p] = r_prev["de_novo"].get("gsf_v2s", "") if st == "non-empty-valid" else ""
        if "evidence_on" in r_prev:
            st = r_prev["evidence_on"]["status"]
            statuses["evidence_on"][st] += 1
            preds_ev[rn_p] = r_prev["evidence_on"].get("gsf_v2s", "") if st == "non-empty-valid" else ""

    done_rns = set(preds_dn.keys())
    if not done_rns:
        meta_path.unlink(missing_ok=True)
        rec_mode = "w"
    else:
        print(f"  [{tag} resuming from {len(done_rns)}/{len(rows)} cached windows]", flush=True)
        rec_mode = "a"
    t0 = time.time()

    with open(rec_path, rec_mode) as rf:
        if not done_rns:
            rf.flush()
            _write_json_atomic(meta_path, mt_meta)
        for idx, row in enumerate(rows):
            rn = int(row["rn"])
            if rn in done_rns:
                continue
            L = len(row["sequence"])
            rec = {"rn": rn, "locus_id": row["locus_id"], "species": row["species"], "window_len": L, "stratum": stratum_of(row)}
            modes = ("de_novo", "evidence_on") if ev_npz is not None else ("de_novo",)
            for mode in modes:
                is_dn = (mode == "de_novo")
                out_r = _infer_window_gsf(model, row["sequence"], rn, ev_npz, decode_cfg, runtime_ctx, max_length, is_denovo=is_dn)
                statuses[mode][out_r["status"]] += 1
                gsf_use = out_r["gsf_v2s"] if out_r["status"] == "non-empty-valid" else ""
                (preds_dn if is_dn else preds_ev)[rn] = gsf_use
                rec[mode] = {
                    "status": out_r["status"],
                    "raw_status": out_r["raw_status"],
                    "canon_rescued": out_r["canon_rescued"],
                    "reason": out_r["reason"],
                    "gsf_v2s": gsf_use,
                }
            rf.write(json.dumps(rec) + "\n")
            rf.flush()
            if (idx + 1) % 25 == 0 or idx + 1 == len(rows):
                torch.cuda.empty_cache()
                print(f"  [{tag} {idx+1}/{len(rows)} L={L} t={time.time()-t0:.0f}s]", flush=True)

    # Aggregate overall & per tier (30720 / 61440 / 129024) & gffcompare
    subsets = {"all": rows}
    for L_t in sorted({len(r["sequence"]) for r in rows}):
        subsets[f"tier_{L_t}"] = [r for r in rows if len(r["sequence"]) == L_t]
    for st in ("with_chains", "tracks_only", "no_evidence"):
        sub_st = [r for r in rows if stratum_of(r) == st]
        if sub_st:
            subsets[st] = sub_st

    scores = {}
    for sname, srows in subsets.items():
        scores[sname] = {"de_novo_v2s": score_window_list(srows, preds_dn, rb, runtime_ctx["er"])}
        if preds_ev:
            scores[sname]["evidence_v2s"] = score_window_list(srows, preds_ev, rb, runtime_ctx["er"])

    # Export GFF3 + run gffcompare against reference (and optional Helixer GFF3)
    ref_gff = out_dir / f"{tag}.ref.cds.gff3"
    with open(ref_gff, "w") as rf:
        rf.write("##gff-version 3\n")
        for r in rows:
            for l in S4.gsf_to_gff3_lines(r["gff"], r["locus_id"], "ref", rb, cds_only=True):
                rf.write(l + "\n")

    gffcompare_out = {}
    gff_bin = runtime_ctx["gffcompare_bin"]
    for mlabel, pmap in (("de_novo_v2s", preds_dn), ("evidence_v2s", preds_ev)):
        if not pmap:
            continue
        pg = out_dir / f"{tag}.{mlabel}.cds.gff3"
        with open(pg, "w") as pf:
            pf.write("##gff-version 3\n")
            for r in rows:
                for l in S4.gsf_to_gff3_lines(pmap.get(int(r["rn"]), ""), r["locus_id"], mlabel, rb, cds_only=True):
                    pf.write(l + "\n")
        gffcompare_out[mlabel] = S4.run_gffcompare(ref_gff, pg, out_dir / f"cmp_{tag}_{mlabel}", gff_bin)

    if helixer_gff3 is not None and helixer_gff3.is_file():
        loci = [r["locus_id"] for r in rows]
        scores["all"]["helixer"] = S4.score_whole_genome_cds(ref_gff, helixer_gff3, chroms=loci)
        for L_t in sorted({len(r["sequence"]) for r in rows}):
            sub_loci = [r["locus_id"] for r in rows if len(r["sequence"]) == L_t]
            scores[f"tier_{L_t}"]["helixer"] = S4.score_whole_genome_cds(ref_gff, helixer_gff3, chroms=sub_loci)
        h_filt = out_dir / f"{tag}.helixer.cds.gff3"
        S4.filter_and_normalize_ref_gff3(helixer_gff3, h_filt, chroms=loci, cds_only=True)
        gffcompare_out["helixer"] = S4.run_gffcompare(ref_gff, h_filt, out_dir / f"cmp_{tag}_helixer", gff_bin)

    summary = {
        "schema": "step4_multitier_eval_v1",
        "tag": tag,
        "decode_config": decode_cfg.__dict__,
        "status_counts": {k: dict(v) for k, v in statuses.items()},
        "scores": scores,
        "gffcompare": gffcompare_out,
    }
    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def maybe_run_helixer_singularity(
    sif_path: Path,
    fasta_path: Path,
    out_gff3: Path,
    model_path_in_sif: str = "/usr/local/src/Helixer/models/land_plant.h5",
) -> Path:
    """Invoke Helixer Singularity container cleanly on a FASTA if requested."""
    out_gff3.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.setdefault("SINGULARITYENV_TF_XLA_FLAGS", "--tf_xla_auto_jit=0")
    if Path("/home/wyim/.local/lib/python3.10/site-packages/nvidia/cuda_nvcc").is_dir():
        env.setdefault("SINGULARITYENV_XLA_FLAGS", "--xla_gpu_cuda_data_dir=/home/wyim/.local/lib/python3.10/site-packages/nvidia/cuda_nvcc")
        env.setdefault("SINGULARITYENV_PREPEND_PATH", "/home/wyim/.local/lib/python3.10/site-packages/nvidia/cuda_nvcc/bin")
    env.setdefault("SINGULARITYENV_OMP_NUM_THREADS", "4")

    cmd = [
        shutil.which("singularity") or "singularity",
        "exec", "--nv",
        "--bind", f"{fasta_path.parent.resolve()}:/in_fa:ro",
        "--bind", f"{out_gff3.parent.resolve()}:/out_gff",
    ]
    if Path("/home/wyim/.local").is_dir():
        cmd += ["--bind", "/home/wyim/.local:/home/wyim/.local"]
    cmd += [
        str(sif_path),
        "/opt/envs/helixer/bin/Helixer.py",
        "--fasta-path", f"/in_fa/{fasta_path.name}",
        "--model-filepath", model_path_in_sif,
        "--subsequence-length", "64152",
        "--batch-size", "8",
        "--no-multiprocess",
        "--gff-output-path", f"/out_gff/{out_gff3.name}",
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0 or not out_gff3.is_file():
        raise RuntimeError(f"Helixer failed (rc={proc.returncode}): {proc.stderr[-600:]}")
    return out_gff3


def _clip_gff_max_bp(src_p: Path, dst_p: Path, max_bp: int) -> Path:
    """Clip a GFF3 to genes/transcripts whose end coordinate <= max_bp."""
    lines = [l for l in src_p.read_text().splitlines() if l.strip() and not l.startswith("#")]
    bad_ids = set()
    for l in lines:
        c = l.split("\t")
        if c[2] == "gene" and int(c[4]) > max_bp:
            gid = dict(x.split("=", 1) for x in c[8].split(";") if "=" in x).get("ID")
            if gid:
                bad_ids.add(gid)
    kept_tx = set()
    for l in lines:
        c = l.split("\t")
        if c[2] in ("mRNA", "transcript") and int(c[4]) <= max_bp:
            a = dict(x.split("=", 1) for x in c[8].split(";") if "=" in x)
            if a.get("Parent") not in bad_ids and a.get("ID"):
                kept_tx.add(a["ID"])
    with open(dst_p, "w") as out:
        out.write("##gff-version 3\n")
        for l in lines:
            c = l.split("\t")
            if int(c[4]) > max_bp:
                continue
            a = dict(x.split("=", 1) for x in c[8].split(";") if "=" in x)
            if c[2] == "gene" and a.get("ID") not in bad_ids:
                out.write(l + "\n")
            elif c[2] in ("mRNA", "transcript") and a.get("ID") in kept_tx:
                out.write(l + "\n")
            elif c[2] not in ("gene", "mRNA", "transcript") and any(p in kept_tx for p in a.get("Parent", "").split(",")):
                out.write(l + "\n")
    return dst_p


def eval_whole_genome(
    model,
    fasta_path: Path,
    decode_cfg: S4.DecodeConfig,
    runtime_ctx: Dict[str, Any],
    max_length: int,
    out_dir: Path,
    chroms: Optional[List[str]] = None,
    max_bp: Optional[int] = None,
    tile_len: int = 61440,
    stride: int = 30720,
    edge_margin: int = 1000,
    ref_gff3: Optional[Path] = None,
    helixer_gff3: Optional[Path] = None,
    run_helixer_sif: Optional[Path] = None,
    run_busco_lineage: Optional[str] = None,
    busco_download_path: Optional[Path] = None,
    run_omark_db: Optional[str] = None,
    omark_taxid: Optional[int] = None,
    ete_ncbi_db: Optional[Path] = None,
    proteome_sif: Optional[Path] = None,
    proteome_cpus: int = 4,
    genome_ev_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run sliding-tile Step25BiPtrModelV2 whole-genome inference (De Novo + optional Evidence-ON) -> GFF3/GFFCompare/BUSCO+OMArk."""
    out_dir.mkdir(parents=True, exist_ok=True)
    seqs = S4.read_fasta(fasta_path, chroms=chroms)
    if not seqs:
        raise ValueError(f"No matching sequences found in {fasta_path} (chroms={chroms})")
    if max_bp is not None and max_bp > 0:
        seqs = {c: s[:max_bp] for c, s in seqs.items()}

    # Save exact evaluated subset FASTA so Helixer (if invoked) scores identical bp range
    eval_fa = out_dir / "evaluated_genome.fa"
    with open(eval_fa, "w") as ff:
        for c, s in seqs.items():
            ff.write(f">{c}\n{s}\n")

    chrom_lengths = {c: len(s) for c, s in seqs.items()}
    tiles = S4.plan_tiles(chrom_lengths, tile_len=tile_len, stride=stride)
    if genome_ev_path is not None and not genome_ev_path.is_file():
        raise FileNotFoundError(f"Missing genome evidence NPZ: {genome_ev_path}")
    wg_ev = S4.EvidenceLookup(genome_ev_path) if genome_ev_path is not None else None
    print(
        f"[Stage3 WholeGenome] chroms={list(chrom_lengths.items())} tiles={len(tiles)} tile_len={tile_len} "
        f"stride={stride} genome_ev={str(genome_ev_path) if wg_ev is not None else 'none'}",
        flush=True,
    )

    rb = runtime_ctx["rb"]
    tile_stats = collections.Counter()
    tile_stats_ev = collections.Counter()
    all_cands: List[S4.GeneCandidate] = []
    all_cands_ev: List[S4.GeneCandidate] = []
    tile_prog_path = out_dir / "tiles_progress.jsonl"
    tile_meta_path = out_dir / "tiles_meta.json"
    wg_meta: Dict[str, Any] = {
        "decode_config": decode_cfg.__dict__,
        "max_length": int(max_length),
        "chrom_lengths": chrom_lengths,
        "fasta_sha256": _file_sha256(fasta_path),
        "max_bp": max_bp,
        "tile_len": int(tile_len),
        "stride": int(stride),
        "genome_ev_sha256": _file_sha256(genome_ev_path) if wg_ev is not None else None,
        "model_provenance": runtime_ctx.get("provenance", {}),
    }
    if wg_ev is not None:
        wg_meta["has_genome_ev"] = True
    done_tiles = _load_jsonl_resume(tile_meta_path, tile_prog_path, wg_meta, "tile_idx")

    if not done_tiles:
        tile_meta_path.unlink(missing_ok=True)
        tp_mode = "w"
    else:
        print(f"[Stage3 WholeGenome] Resuming from {len(done_tiles)}/{len(tiles)} completed tiles", flush=True)
        tp_mode = "a"

    t0 = time.time()
    try:
        with open(tile_prog_path, tp_mode) as tpf:
            if not done_tiles:
                tpf.flush()
                _write_json_atomic(tile_meta_path, wg_meta)
            for idx_t, tinfo in enumerate(tiles):
                ch = tinfo["chrom"]
                ws, we, ml = tinfo["start0"], tinfo["end0"], tinfo["model_len"]
                if idx_t in done_tiles:
                    res = done_tiles[idx_t]
                else:
                    seq_slice = seqs[ch][ws:we]
                    res = _infer_window_gsf(model, seq_slice, -(idx_t + 1), None, decode_cfg, runtime_ctx, max_length, is_denovo=True, model_len=ml)
                    row_out: Dict[str, Any] = {"tile_idx": idx_t, "status": res["status"], "gsf_v2s": res["gsf_v2s"]}
                    if wg_ev is not None:
                        ev_rn = wg_ev.resolve_tile_rn(idx_t, ch, ws, we)
                        use_rn = ev_rn if ev_rn is not None else -(idx_t + 1)
                        res_ev = _infer_window_gsf(
                            model, seq_slice, use_rn, wg_ev, decode_cfg, runtime_ctx, max_length, is_denovo=False, model_len=ml
                        )
                        row_out["evidence_on"] = {"status": res_ev["status"], "gsf_v2s": res_ev["gsf_v2s"]}
                    res = row_out
                    tpf.write(json.dumps(res) + "\n")
                    tpf.flush()
                for mode_rec, st_cnt, c_list in (
                    ((res, tile_stats, all_cands),)
                    + (((res["evidence_on"], tile_stats_ev, all_cands_ev),) if (wg_ev is not None and "evidence_on" in res) else ())
                ):
                    st_cnt[mode_rec["status"]] += 1
                    if mode_rec["status"] == "non-empty-valid":
                        c_list.extend(
                            S4.extract_tile_gene_candidates(
                                mode_rec["gsf_v2s"], ch, ws, we, chrom_lengths[ch], rb,
                                is_leftmost=tinfo["is_leftmost"], is_rightmost=tinfo["is_rightmost"], edge_margin=edge_margin,
                                source_tile=idx_t,
                            )
                        )
                if (idx_t + 1) % 20 == 0 or idx_t + 1 == len(tiles):
                    torch.cuda.empty_cache()
                    print(f"  [tile {idx_t+1}/{len(tiles)} {ch}:{ws}-{we} t={time.time()-t0:.0f}s cands={len(all_cands)} ev_cands={len(all_cands_ev)}]", flush=True)
    finally:
        if wg_ev is not None:
            wg_ev.close()

    reconciled = S4.reconcile_whole_genome_candidates(all_cands, prune_edge_fragments=True)
    pred_full = out_dir / "transgenic_v2.full.gff3"
    pred_cds = out_dir / "transgenic_v2.cds_only.gff3"
    n_genes = S4.write_candidates_gff3(reconciled, pred_full, source="transgenic_v2", cds_only=False)
    S4.write_candidates_gff3(reconciled, pred_cds, source="transgenic_v2", cds_only=True)

    wg_arms: List[Tuple[str, Path, Path]] = [("transgenic_v2", pred_full, pred_cds)]
    report: Dict[str, Any] = {
        "schema": "step4_whole_genome_v1",
        "decode_config": decode_cfg.__dict__,
        "chrom_lengths": chrom_lengths,
        "tile_len": tile_len,
        "stride": stride,
        "n_tiles": len(tiles),
        "tile_status_counts": dict(tile_stats),
        "raw_tile_gene_candidates": len(all_cands),
        "reconciled_genes": n_genes,
        "pred_full_gff3": str(pred_full),
        "pred_cds_gff3": str(pred_cds),
        "elapsed_sec": round(time.time() - t0, 1),
    }

    pred_ev_full: Optional[Path] = None
    n_genes_ev = 0
    if wg_ev is not None:
        reconciled_ev = S4.reconcile_whole_genome_candidates(all_cands_ev, prune_edge_fragments=True)
        pred_ev_full = out_dir / "transgenic_v2_ev.full.gff3"
        pred_ev_cds = out_dir / "transgenic_v2_ev.cds_only.gff3"
        n_genes_ev = S4.write_candidates_gff3(reconciled_ev, pred_ev_full, source="transgenic_v2_ev", cds_only=False)
        S4.write_candidates_gff3(reconciled_ev, pred_ev_cds, source="transgenic_v2_ev", cds_only=True)
        wg_arms.append(("transgenic_v2_ev", pred_ev_full, pred_ev_cds))
        report["tile_status_counts_ev"] = dict(tile_stats_ev)
        report["raw_tile_gene_candidates_ev"] = len(all_cands_ev)
        report["reconciled_genes_ev"] = n_genes_ev
        report["pred_ev_full_gff3"] = str(pred_ev_full)
        report["pred_ev_cds_gff3"] = str(pred_ev_cds)

    if run_helixer_sif is not None and helixer_gff3 is None:
        helixer_gff3 = out_dir / "helixer_whole_genome.gff3"
        try:
            maybe_run_helixer_singularity(run_helixer_sif, eval_fa, helixer_gff3)
        except Exception as exc:
            report["helixer_error"] = str(exc)
            helixer_gff3 = None

    ev_chroms = list(chrom_lengths.keys())
    ref_full_filt: Optional[Path] = None
    h_full_filt: Optional[Path] = None
    if helixer_gff3 is not None and helixer_gff3.is_file():
        h_full_filt = S4.filter_and_normalize_ref_gff3(helixer_gff3, out_dir / "helixer_subset.full.gff3", chroms=ev_chroms, cds_only=False)
        if max_bp is not None and max_bp > 0:
            h_full_filt = _clip_gff_max_bp(h_full_filt, out_dir / "helixer_clipped.full.gff3", max_bp)

    if ref_gff3 is not None and ref_gff3.is_file():
        ref_full_filt = S4.filter_and_normalize_ref_gff3(ref_gff3, out_dir / "ref_subset.full.gff3", chroms=ev_chroms, cds_only=False)
        ref_cds_filt = S4.filter_and_normalize_ref_gff3(ref_gff3, out_dir / "ref_subset.cds_only.gff3", chroms=ev_chroms, cds_only=True)
        if max_bp is not None and max_bp > 0:
            ref_full_filt = _clip_gff_max_bp(ref_full_filt, out_dir / "ref_clipped.full.gff3", max_bp)
            ref_cds_filt = _clip_gff_max_bp(ref_cds_filt, out_dir / "ref_clipped.cds_only.gff3", max_bp)

        gff_bin = runtime_ctx["gffcompare_bin"]
        report["scores"] = {
            arm_name: S4.score_whole_genome_cds(ref_cds_filt, arm_cds, chroms=ev_chroms)
            for arm_name, _, arm_cds in wg_arms
        }
        report["gffcompare"] = {}
        for arm_name, arm_full, arm_cds in wg_arms:
            pfx = "tg" if arm_name == "transgenic_v2" else "tg_ev"
            report["gffcompare"][f"{arm_name}_cds"] = S4.run_gffcompare(ref_cds_filt, arm_cds, out_dir / f"cmp_wg_{pfx}_cds", gff_bin)
            report["gffcompare"][f"{arm_name}_full"] = S4.run_gffcompare(ref_full_filt, arm_full, out_dir / f"cmp_wg_{pfx}_full", gff_bin)
        if helixer_gff3 is not None and helixer_gff3.is_file():
            h_cds_filt = S4.filter_and_normalize_ref_gff3(helixer_gff3, out_dir / "helixer_subset.cds_only.gff3", chroms=ev_chroms, cds_only=True)
            if max_bp is not None and max_bp > 0:
                h_cds_filt = _clip_gff_max_bp(h_cds_filt, out_dir / "helixer_clipped.cds_only.gff3", max_bp)
            report["scores"]["helixer"] = S4.score_whole_genome_cds(ref_cds_filt, h_cds_filt, chroms=ev_chroms)
            report["gffcompare"]["helixer_cds"] = S4.run_gffcompare(ref_cds_filt, h_cds_filt, out_dir / "cmp_wg_helixer_cds", gff_bin)
            if h_full_filt is not None:
                report["gffcompare"]["helixer_full"] = S4.run_gffcompare(ref_full_filt, h_full_filt, out_dir / "cmp_wg_helixer_full", gff_bin)

    # BUSCO + OMArk proteome comparison across Reference, Transgenic V2, and Helixer
    busco_lin = None if (not run_busco_lineage or str(run_busco_lineage).lower() == "none") else str(run_busco_lineage)
    det_prot = P4P.auto_detect_proteome_tools(
        sif_path=str(proteome_sif or run_helixer_sif) if (proteome_sif or run_helixer_sif) else None,
        busco_dl=str(busco_download_path) if busco_download_path else None,
        omark_db=None,
        ete_db=str(ete_ncbi_db) if ete_ncbi_db else None,
    )
    if run_omark_db is None or str(run_omark_db).lower() == "none":
        omark_p = None
    elif str(run_omark_db).lower() == "auto":
        omark_p = det_prot["omark_db"]
    else:
        omark_p = Path(run_omark_db)

    if busco_lin or omark_p is not None:
        prot_arms: Dict[str, Optional[Path]] = {
            "ref": ref_full_filt,
            "transgenic_v2": pred_full if n_genes > 0 else None,
        }
        if pred_ev_full is not None:
            prot_arms["transgenic_v2_ev"] = pred_ev_full if n_genes_ev > 0 else None
        prot_arms["helixer"] = h_full_filt
        comp = P4P.evaluate_proteomes_comparison(
            eval_fa,
            prot_arms,
            out_dir / "proteome_benchmark",
            busco_lineage=busco_lin,
            busco_download_path=busco_download_path or det_prot["busco_dl"],
            omark_db=omark_p,
            omark_taxid=omark_taxid,
            ete_db=ete_ncbi_db or det_prot["ete_db"],
            sif_path=proteome_sif or run_helixer_sif or det_prot["sif"],
            cpus=proteome_cpus,
        )
        report["proteome_benchmark"] = comp
        tg_arm = comp.get("arms", {}).get("transgenic_v2", {})
        if "busco" in tg_arm:
            report["busco"] = tg_arm["busco"]

    _write_json_atomic(out_dir / "whole_genome_summary.json", report)
    return report


def format_markdown_report(report: Dict[str, Any]) -> str:
    lines = [
        "# Stage 4 Unified Pipeline Report",
        "",
        f"- **Checkpoint:** `{report.get('ckpt')}` (`update={report.get('ckpt_update')}`)",
        f"- **Selected Decode Config (`2a`):** `{report.get('selected_decode_label')}` (`{json.dumps(report.get('selected_decode_config'))}`)",
        "",
    ]
    if "stage1_tuning" in report and report["stage1_tuning"]:
        t = report["stage1_tuning"]
        lines.append("## Stage 1 — Inference-Time Decoding Sweep (`dev_valid_48` + `empty_12`)")
        lines.append(f"- Best config: `{t['selected_label']}` (`objective={t['best_objective']:.4f}`)")
        lines.append("")
    if "stage2_cohort180" in report and report["stage2_cohort180"]:
        s = report["stage2_cohort180"]["scores"].get("all", {})
        lines.append("## Stage 2A — `STEP1_COHORT_180` (`N=180`)")
        for arm, m in s.items():
            lines.append(
                f"- `{arm}`: cds_bp_f1=`{m.get('cds_bp_f1')}` boundary_f1=`{m.get('boundary_f1')}` "
                f"interval_f1=`{m.get('interval_f1')}` cds_tx_exact=`{m.get('cds_tx_exact')}` ic=`{m.get('intron_chain_exact')}`"
            )
        lines.append("")
    if "stage2_multitier" in report and report["stage2_multitier"]:
        lines.append("## Stage 2B — Multi-Tier `T1`-Clean Holdout (`30k / 61k / 129k`)")
        for tag, sub in report["stage2_multitier"].items():
            lines.append(f"### `{tag}`")
            for k, arm_dict in sub.get("scores", {}).items():
                for arm, m in arm_dict.items():
                    lines.append(
                        f"- `{k}` / `{arm}` (`n={m.get('n_windows', m.get('n_ref_tx'))}`): bp=`{m.get('cds_bp_f1')}` "
                        f"bf1=`{m.get('boundary_f1')}` iv=`{m.get('interval_f1')}` tx=`{m.get('cds_tx_exact')}` ic=`{m.get('intron_chain_exact')}`"
                    )
        lines.append("")
    if "stage3_whole_genome" in report and report["stage3_whole_genome"]:
        wg = report["stage3_whole_genome"]
        lines.append("## Stage 3 — Whole-Genome Sliding-Tile Evaluation")
        ev_g_s = f", reconciled genes (EV): `{wg['reconciled_genes_ev']}`" if "reconciled_genes_ev" in wg else ""
        lines.append(f"- Chromosomes: `{wg['chrom_lengths']}`, tiles: `{wg['n_tiles']}`, reconciled genes: `{wg['reconciled_genes']}`{ev_g_s}")
        for arm, m in wg.get("scores", {}).items():
            lines.append(
                f"- `{arm}`: bp=`{m.get('cds_bp_f1')}` bf1=`{m.get('boundary_f1')}` "
                f"iv=`{m.get('interval_f1')}` tx=`{m.get('cds_tx_exact')}` ic=`{m.get('intron_chain_exact')}`"
            )
        lines.append("")
        if wg.get("proteome_benchmark"):
            lines.append(P4P.format_proteome_markdown(wg["proteome_benchmark"]).rstrip())
            lines.append("")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--base-v2-ckpt", default=None)
    ap.add_argument("--e22-safetensors", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--repo-dir", default=None)
    ap.add_argument("--v2s-dir", default=None)
    ap.add_argument("--step25-scripts-dir", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-length", type=int, default=8193)

    # Stage 1 (Inference-time tuning on dev_valid_48 + COHORT_E12)
    ap.add_argument("--tune-dev48", action="store_true")
    ap.add_argument("--dev48-jsonl", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step25_gate_20261202/data/dev_valid_48.jsonl")
    ap.add_argument("--dev48-ev-npz", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step25_gate_20261202/data/evidence_dev48_sparse.npz")
    ap.add_argument("--empty12-jsonl", default=None)
    ap.add_argument("--cohort-e12-json", default="/home/pgl/scratch1/wyim/wp5_decode/a2/run_e12_20261107/audit/COHORT_E12.json")
    ap.add_argument("--tune-configs", default=None, help="Optional explicit comma-separated beams:tau:poe[:lam] list")
    ap.add_argument("--tune-beams", default="2,4")
    ap.add_argument("--tune-tau-empty", default="none,0.85,0.92")
    ap.add_argument("--tune-poe-scale", default="1.0,1.3")
    ap.add_argument("--tune-v2s-lam", default="0.05")
    ap.add_argument("--tune-max-dev", type=int, default=0, help="Optional cap on dev_valid_48 windows for fast smoke (0 = all 48)")
    ap.add_argument("--v2s-k", type=int, default=50)
    ap.add_argument("--default-beams", type=int, default=2)
    ap.add_argument("--default-tau-empty", type=float, default=0.85)
    ap.add_argument("--default-poe-scale", type=float, default=1.0)
    ap.add_argument("--default-v2s-lam", type=float, default=0.05)

    # Stage 2 (Cohort180 + Multi-Tier 30k/61k/129k)
    ap.add_argument("--eval-180", action="store_true")
    ap.add_argument("--cohort180-jsonl", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step1_bench_20261201/cohort180.jsonl")
    ap.add_argument("--cohort180-ev-npz", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step1_bench_20261201/evidence180.npz")
    ap.add_argument("--cohort180-helixer-gff3", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step1_bench_20261201/helixer_180.gff3")
    ap.add_argument("--eval-multitier", action="append", default=[], help="Path to multi-tier JSONL (repeatable)")
    ap.add_argument("--multitier-ev", action="append", default=[], help="Matching evidence NPZ path (or 'none')")
    ap.add_argument("--multitier-helixer-gff3", action="append", default=[], help="Matching Helixer GFF3 path (or 'none')")

    # Stage 3 (Whole-genome FASTA)
    ap.add_argument("--eval-genome-fasta", default=None)
    ap.add_argument("--genome-ref-gff3", default=None)
    ap.add_argument("--genome-chroms", default=None, help="Comma-separated chromosome IDs")
    ap.add_argument("--genome-max-bp", type=int, default=None)
    ap.add_argument("--genome-ev", default=None, help="Optional CSR/per-tile NPZ evidence store for whole-genome tiles")
    ap.add_argument("--tile-len", type=int, default=61440)
    ap.add_argument("--stride", type=int, default=30720)
    ap.add_argument("--edge-margin", type=int, default=1000)
    ap.add_argument("--genome-helixer-gff3", default=None)
    ap.add_argument("--run-helixer-sif", default=None)
    ap.add_argument("--run-busco-lineage", default=None)
    ap.add_argument("--busco-download-path", default=None)
    ap.add_argument("--run-omark-db", default=None, help="Path to OMAmer LUCA.h5, 'auto', or 'none'")
    ap.add_argument("--omark-taxid", type=int, default=None)
    ap.add_argument("--ete-ncbi-db", default=None)
    ap.add_argument("--proteome-sif", default=None)
    ap.add_argument("--proteome-cpus", type=int, default=4)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = S4.auto_detect_paths(args.repo_dir, args.v2s_dir, args.step25_scripts_dir)
    rb, er, v2, _, hooks = S4.load_v2s_toolkit(paths["v2s"])

    dev = torch.device(args.device)
    model, ck, cfg = S4.load_step25_v2_model(
        Path(args.ckpt),
        paths["repo"],
        paths["step25_scripts"],
        dev,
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
    last_err = None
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
            except Exception as exc:
                last_err = exc
        if enc_tok is not None:
            break
    if enc_tok is None:
        raise RuntimeError(f"Failed to load HyenaDNA tokenizer offline (HF_HOME={hf_home}): {last_err}")
    gff_tok = GFFTokenizer(vocab_version=cfg.get("gff_vocab_version", "v3"))

    class StartAwareTxnumProc(cd_tx.GSFGrammarTxnumLogitsProcessor):
        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
            if input_ids.shape[1] > 1:
                return super().__call__(input_ids[:, 1:], scores)
            mask = torch.full_like(scores, float("-inf"))
            mask[:, [self.tok2id["<s>"]]] = 0.0
            return scores + mask

    runtime_ctx = {
        "device": dev,
        "b6_dataset": b6_dataset,
        "rt": rt,
        "enc_tok": enc_tok,
        "gff_tok": gff_tok,
        "proc_cls": StartAwareTxnumProc,
        "norm_mod": norm_mod,
        "gc": gc,
        "gg": gg,
        "rb": rb,
        "er": er,
        "v2": v2,
        "hooks": hooks,
        "canonicalize_fn": M1.canonicalize_gsf_v1,
        "gffcompare_bin": S4.find_gffcompare(),
        "provenance": _resolve_model_provenance(
            Path(args.ckpt),
            paths["repo"],
            Path(args.config) if args.config else None,
            Path(args.e22_safetensors) if args.e22_safetensors else None,
            Path(args.base_v2_ckpt) if args.base_v2_ckpt else None,
        ),
    }

    selected_cfg = S4.DecodeConfig(
        num_beams=args.default_beams,
        empty_prob_threshold=args.default_tau_empty,
        poe_scale=args.default_poe_scale,
        v2s_k=args.v2s_k,
        v2s_lam=args.default_v2s_lam,
    )
    master: Dict[str, Any] = {
        "schema": "step4_unified_report_v1",
        "ckpt": str(args.ckpt),
        "ckpt_update": ck.get("update"),
    }

    # Stage 1: Inference-time Tuning Sweep
    if args.tune_dev48:
        dev48_rows = [json.loads(l) for l in open(args.dev48_jsonl) if l.strip()]
        if args.tune_max_dev and args.tune_max_dev > 0:
            dev48_rows = dev48_rows[: args.tune_max_dev]
        dev_ev = S4.EvidenceLookup(Path(args.dev48_ev_npz)) if (args.dev48_ev_npz and Path(args.dev48_ev_npz).is_file()) else None
        empty_rows: List[Dict[str, Any]] = []
        if args.empty12_jsonl and Path(args.empty12_jsonl).is_file():
            empty_rows = [json.loads(l) for l in open(args.empty12_jsonl) if l.strip()]
        else:
            # Load the 12 empty control windows directly from COHORT_E12 if diag_empty_rows is available
            diag_emp = Path(os.path.expanduser("~/wp5/diag_20261024/diag_empty_rows.jsonl"))
            if Path(args.cohort_e12_json).is_file() and diag_emp.is_file():
                want_rns = {int(w["rn"]) for w in json.loads(Path(args.cohort_e12_json).read_text())["windows"] if w["set"] == "empty" and w.get("rn") is not None}
                for l in open(diag_emp):
                    r = json.loads(l)
                    if int(r["rn"]) in want_rns:
                        empty_rows.append(r)
        cands = build_tuning_candidates(args)
        selected_cfg, sweep_out = tune_decoding_on_dev48(
            model, dev48_rows, empty_rows, dev_ev, cands, runtime_ctx, args.max_length, out_dir
        )
        master["stage1_tuning"] = sweep_out
        if dev_ev is not None:
            dev_ev.close()

    master["selected_decode_config"] = selected_cfg.__dict__
    master["selected_decode_label"] = selected_cfg.label()

    # Stage 2A: STEP1_COHORT_180
    if args.eval_180 and Path(args.cohort180_jsonl).is_file():
        c180_rows = [json.loads(l) for l in open(args.cohort180_jsonl) if l.strip()]
        c180_ev = S4.EvidenceLookup(Path(args.cohort180_ev_npz)) if Path(args.cohort180_ev_npz).is_file() else None
        h180 = Path(args.cohort180_helixer_gff3) if (args.cohort180_helixer_gff3 and Path(args.cohort180_helixer_gff3).is_file()) else None
        master["stage2_cohort180"] = eval_multitier_dataset(
            model, c180_rows, c180_ev, selected_cfg, runtime_ctx, args.max_length,
            out_dir / "cohort180", "cohort180", helixer_gff3=h180,
        )
        if c180_ev is not None:
            c180_ev.close()

    # Stage 2B: Multi-Tier 30k / 61k / 129k Holdout Sets
    if args.eval_multitier:
        master["stage2_multitier"] = {}
        for idx_m, mt_path_s in enumerate(args.eval_multitier):
            mt_path = Path(mt_path_s)
            mt_rows = [json.loads(l) for l in open(mt_path) if l.strip()]
            ev_s = args.multitier_ev[idx_m] if idx_m < len(args.multitier_ev) else "none"
            mt_ev = S4.EvidenceLookup(Path(ev_s)) if (ev_s and ev_s.lower() != "none" and Path(ev_s).is_file()) else None
            hx_s = args.multitier_helixer_gff3[idx_m] if idx_m < len(args.multitier_helixer_gff3) else "none"
            mt_hx = Path(hx_s) if (hx_s and hx_s.lower() != "none" and Path(hx_s).is_file()) else None
            tag = mt_path.stem
            master["stage2_multitier"][tag] = eval_multitier_dataset(
                model, mt_rows, mt_ev, selected_cfg, runtime_ctx, args.max_length,
                out_dir / f"multitier_{tag}", tag, helixer_gff3=mt_hx,
            )
            if mt_ev is not None:
                mt_ev.close()

    # Stage 3: Whole-Genome FASTA Evaluation
    if args.eval_genome_fasta:
        ch_list = [c.strip() for c in args.genome_chroms.split(",") if c.strip()] if args.genome_chroms else None
        master["stage3_whole_genome"] = eval_whole_genome(
            model,
            Path(args.eval_genome_fasta),
            selected_cfg,
            runtime_ctx,
            args.max_length,
            out_dir / "whole_genome",
            chroms=ch_list,
            max_bp=args.genome_max_bp,
            tile_len=args.tile_len,
            stride=args.stride,
            edge_margin=args.edge_margin,
            ref_gff3=Path(args.genome_ref_gff3) if args.genome_ref_gff3 else None,
            helixer_gff3=Path(args.genome_helixer_gff3) if args.genome_helixer_gff3 else None,
            run_helixer_sif=Path(args.run_helixer_sif) if args.run_helixer_sif else None,
            run_busco_lineage=args.run_busco_lineage,
            busco_download_path=Path(args.busco_download_path) if args.busco_download_path else None,
            run_omark_db=args.run_omark_db,
            omark_taxid=args.omark_taxid,
            ete_ncbi_db=Path(args.ete_ncbi_db) if args.ete_ncbi_db else None,
            proteome_sif=Path(args.proteome_sif) if args.proteome_sif else None,
            proteome_cpus=args.proteome_cpus,
            genome_ev_path=Path(args.genome_ev) if (args.genome_ev and args.genome_ev.lower() != "none") else None,
        )

    (out_dir / "UNIFIED_EVAL_REPORT.json").write_text(json.dumps(master, indent=1) + "\n")
    (out_dir / "UNIFIED_EVAL_REPORT.md").write_text(format_markdown_report(master))
    print("STEP4_UNIFIED_PIPELINE_DONE", json.dumps({"selected": selected_cfg.label(), "out_dir": str(out_dir)}), flush=True)


if __name__ == "__main__":
    main()
