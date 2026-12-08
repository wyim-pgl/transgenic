#!/usr/bin/env python3
"""Bidirectional (FWD + RC) Dense Logit Ensemble & Step 2 Semi-Markov DAG Verification on Clean Dev (N=102).

Encodes reverse-complement dev windows (dev_multitier_t1clean_rc_ev), maps RC 11-class seg_logits and
11-class bnd_logits back to forward coordinates via exact label permutations verified against
step25_biptr_model ground-truth target extraction, and compares FWD vs RC vs FWD+RC on:
  1. Dense boundary recall (+/- strand and overall at 200/400/800/1500 per Mb, exact 0-bp).
  2. Step 2 Semi-Markov DAG metrics (bp_f1, bnd_f1, iv_f1, tx_f1, ic_f1 across 30k/61k/129k).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
NOTES_ROOT = HERE.parent
S4_DIR = Path(
    os.environ.get(
        "S4_DIR",
        str(NOTES_ROOT / "step4_unified_20261202")
        if (NOTES_ROOT / "step4_unified_20261202").is_dir()
        else "/home/pgl/scratch1/wyim/wp5_decode/a2/step4_unified_20261202",
    )
)
V2S_DIR = Path(
    os.environ.get(
        "V2S_DIR",
        str(NOTES_ROOT / "a2_boundary_refine_20261107" / "v2s")
        if (NOTES_ROOT / "a2_boundary_refine_20261107" / "v2s").is_dir()
        else "/home/pgl/scratch1/wyim/wp5_decode/a2/boundary_refine_20261107/frozen_v2",
    )
)
STEP25_DIR = Path(
    os.environ.get(
        "STEP25_DIR",
        str(NOTES_ROOT / "step25_gate_20261202" / "scripts")
        if (NOTES_ROOT / "step25_gate_20261202" / "scripts").is_dir()
        else "/home/pgl/scratch1/wyim/wp5_decode/a2/step25_gate_20261202/scripts",
    )
)
os.environ.setdefault("S4_DIR", str(S4_DIR))
os.environ.setdefault("V2S_DIR", str(V2S_DIR))
for _p in (HERE, S4_DIR, V2S_DIR, STEP25_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _dag_cache_utils as CU  # noqa: E402
import analyze_dev_rc_seggate as AN  # noqa: E402
import diag_dev_boundaries_and_chr4_bridges as DG  # noqa: E402
import eval_dev_rc_seggate as ED  # noqa: E402
import eval_step2_dag_oof as EO  # noqa: E402
import step2_dag_decoder as SD  # noqa: E402
with CU.temporary_torch_stub_if_missing():
    import step4_core as S4  # noqa: E402
    import step4_proteome_eval as P4P  # noqa: E402

# Class permutations mapping RC predictions back to Forward frame:
# seg_logits [0..10]: 0=IG, 1=+UTR, 2=-UTR, 3=+Intron, 4=-Intron, 5..7=+CDS0..2, 8..10=-CDS0..2
REV_SEG_PERM = np.array([0, 2, 1, 4, 3, 8, 9, 10, 5, 6, 7], dtype=np.int64)
# bnd_logits [0..10]: 0=bg, 1..4=+(start,stop,donor,acc), 5..8=-(start,stop,donor,acc), 9=+utr, 10=-utr
REV_BND_PERM = np.array([0, 5, 6, 7, 8, 1, 2, 3, 4, 10, 9], dtype=np.int64)


def rc_logits_to_fwd(seg_rc: np.ndarray, bnd_rc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Map reverse-complement dense [L, 11] seg_logits and [L+1, 11] bnd_logits back to Forward orientation."""
    seg_mapped = seg_rc[::-1][:, REV_SEG_PERM].astype(np.float32, copy=False)
    bnd_mapped = bnd_rc[::-1][:, REV_BND_PERM].astype(np.float32, copy=False)
    return seg_mapped, bnd_mapped


def ensemble_fwd_rc_logits(
    seg_fwd: np.ndarray,
    bnd_fwd: np.ndarray,
    seg_rc: np.ndarray,
    bnd_rc: np.ndarray,
    w_rc: float = 0.25,
    max_bnd_boost: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray]:
    """Blend Forward and RC-mapped dense logits with optional non-shrinkage max boost on boundaries."""
    sm, bm = rc_logits_to_fwd(seg_rc, bnd_rc)
    wf = 1.0 - float(w_rc)
    wr = float(w_rc)
    sf = seg_fwd.astype(np.float32)
    bf = bnd_fwd.astype(np.float32)
    sl_out = wf * sf + wr * sm
    bl_lin = wf * bf + wr * bm
    mb = float(max_bnd_boost)
    bl_out = (1.0 - mb) * bl_lin + mb * np.maximum(bf, bm) if mb > 0.0 else bl_lin
    return sl_out, bl_out


def load_b6_track_spec(repo_dir: Optional[str] = None):
    """Load frozen b6_track_spec module (exact rc_tracks / rc_chain contracts)."""
    import importlib.util

    candidates = [
        NOTES_ROOT.parent.parent / "src" / "transgenic" / "evidence" / "b6_track_spec.py",
        Path("/home/wyim/wp5/src_40c96b8/src/transgenic/evidence/b6_track_spec.py"),
    ]
    if repo_dir:
        candidates.insert(0, Path(repo_dir) / "src" / "transgenic" / "evidence" / "b6_track_spec.py")
    for p in candidates:
        if p.is_file():
            spec = importlib.util.spec_from_file_location("b6_track_spec", str(p))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError(f"Could not locate b6_track_spec.py in {candidates}")


def build_rc_window_batch(
    seq_dna: str,
    rn: int,
    ev_npz: Any,
    b6_dataset,
    rt_mod,
    enc_tok,
    ts_mod,
    is_denovo: bool,
    model_len: Optional[int] = None,
):
    """Construct exact reverse-complement model batch from forward sequence and forward EvidenceLookup."""
    L_eff = model_len if model_len is not None else len(seq_dna)
    seq_padded = (seq_dna + ("N" * (L_eff - len(seq_dna)))) if len(seq_dna) < L_eff else seq_dna[:L_eff]
    seq_rc = P4P._revcomp(seq_padded)
    enc_out = enc_tok(seq_rc)
    ids = np.asarray(enc_out[0] if isinstance(enc_out, tuple) else enc_out["input_ids"][:-1], dtype=np.int64)
    if len(ids) != L_eff:
        raise ValueError(f"Encoded RC DNA length {len(ids)} != expected {L_eff} (rn={rn})")

    if is_denovo or ev_npz is None or not ev_npz.has_rn(rn):
        ev_tracks = np.zeros((L_eff, 31), dtype=np.float16)
        cpos = np.zeros((512, 2), dtype=np.int64)
        cfeat = np.zeros((512, 6), dtype=np.int16)
        cmask = np.zeros((512,), dtype=bool)
    else:
        t_f, p_f, f_f, m_f = ev_npz.get(rn, L_eff)
        ev_tracks = ts_mod.rc_tracks(t_f)
        cpos, cfeat, cmask = ts_mod.rc_chain(p_f, f_f, m_f, L_eff)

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
    return collated, seq_rc


def encode_fwd_rc_logits(
    model,
    ctx: Dict[str, Any],
    seq_dna: str,
    use_rn: int,
    ev_lk: Any,
    ts_mod,
    is_denovo: bool,
    model_len: Optional[int] = None,
    w_rc: float = 0.25,
    max_bnd_boost: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode Forward + RC passes on-the-fly and return blended float16 (seg_logits, bnd_logits)."""
    import step4_pipeline as P4  # noqa: E402

    L_tile = len(seq_dna)
    L_eff = model_len if model_len is not None else L_tile
    col_f, _ = P4.build_window_batch(
        seq_dna, use_rn, ev_lk, ctx["b6_dataset"], ctx["rt"], ctx["enc_tok"], is_denovo=is_denovo, model_len=L_eff
    )
    feats_f = P4.encode_window_features(model, col_f, is_denovo, ctx["device"])
    sl_f = feats_f["seg_logits"][0, :L_tile].float().cpu().numpy()
    bl_f = feats_f["bnd_logits"][0, : L_tile + 1].float().cpu().numpy()
    del feats_f

    col_r, _ = build_rc_window_batch(
        seq_dna, use_rn, ev_lk, ctx["b6_dataset"], ctx["rt"], ctx["enc_tok"], ts_mod, is_denovo=is_denovo, model_len=L_eff
    )
    feats_r = P4.encode_window_features(model, col_r, is_denovo, ctx["device"])
    sl_r_full = feats_r["seg_logits"][0, :L_eff].float().cpu().numpy()
    bl_r_full = feats_r["bnd_logits"][0, : L_eff + 1].float().cpu().numpy()
    del feats_r

    # Map full [0..L_eff) RC slice back first so right-padded tiles still align valid [0..L_tile) cleanly!
    sm_full, bm_full = rc_logits_to_fwd(sl_r_full, bl_r_full)
    sm = sm_full[:L_tile]
    bm = bm_full[: L_tile + 1]
    wf = 1.0 - float(w_rc)
    wr = float(w_rc)
    mb = float(max_bnd_boost)
    sl_ens = (wf * sl_f + wr * sm).astype(np.float16)
    bl_lin = wf * bl_f + wr * bm
    bl_ens = ((1.0 - mb) * bl_lin + mb * np.maximum(bl_f, bm) if mb > 0.0 else bl_lin).astype(np.float16)
    return sl_ens, bl_ens


def encode_dev_rc_cache(args) -> None:
    """Encode float16 dense seg_logits and bnd_logits on dev_multitier_t1clean_rc_ev (DN + EV)."""
    ev_p = getattr(args, "dev_rc_ev_npz", None)
    if not ev_p or not Path(ev_p).is_file():
        raise FileNotFoundError(f"Missing dev RC evidence NPZ required for evidence_on: {ev_p}")

    import torch
    import step4_pipeline as P4  # noqa: E402

    cache_dir = Path(args.rc_cache_dir)
    with open(args.dev_rc_jsonl, encoding="utf-8") as fh:
        rc_rows = [json.loads(ln) for ln in fh if ln.strip()]

    CU.configure_offline_hf()
    model = ctx = ev_lk = None

    def _ensure():
        nonlocal model, ctx, ev_lk
        if model is None:
            model, ctx = ED.setup_model_and_ctx(args)
            ev_lk = S4.EvidenceLookup(Path(args.dev_rc_ev_npz))

    def _encode_one(r: Dict[str, Any], is_dn: bool) -> Tuple[Any, Any]:
        _ensure()
        rn = int(r["rn"])
        L = len(r["sequence"])
        col, _ = P4.build_window_batch(
            r["sequence"], rn, ev_lk, ctx["b6_dataset"], ctx["rt"], ctx["enc_tok"], is_denovo=is_dn
        )
        feats = P4.encode_window_features(model, col, is_dn, ctx["device"])
        sl = feats["seg_logits"][0, :L].float().cpu().numpy().astype(np.float16)
        bl = feats["bnd_logits"][0, : L + 1].float().cpu().numpy().astype(np.float16)
        del feats
        return sl, bl

    expected_meta = {
        **CU.build_model_provenance_meta(args),
        "bundle_jsonl_sha256": CU.file_sha256(args.dev_rc_jsonl),
        "ev_npz_sha256": CU.file_sha256(args.dev_rc_ev_npz),
        "n_rows": len(rc_rows),
        "is_rc_bundle": True,
    }
    try:
        CU.encode_dense_window_cache(
            cache_dir,
            rc_rows,
            expected_meta,
            _encode_one,
            modes=("de_novo", "evidence_on"),
            ev_npz_path=args.dev_rc_ev_npz,
            overwrite=bool(getattr(args, "overwrite_cache", False)),
            tag="dev_rc cache",
            progress_every=25,
            empty_cache_fn=torch.cuda.empty_cache,
        )
    finally:
        if ev_lk is not None:
            ev_lk.close()
        if model is not None:
            del model
            torch.cuda.empty_cache()


def score_bnd_recall_by_strand(
    rows: List[Dict[str, Any]],
    logits_list: List[np.ndarray],
    budgets_per_mb: Tuple[int, ...] = (400, 800, 1500),
) -> Dict[str, Any]:
    """Compute exact 0-bp debiased bnd_logits recall overall and split by + vs - strand."""
    total_mb = sum(len(r["sequence"]) for r in rows) / 1e6
    log_w_bnd = SD.LOG_W_BND[None, :]
    ref_by_win = [DG.extract_role_boundaries_from_gsf(r["gff"]) for r in rows]

    out: Dict[str, Any] = {}
    for k_mb in budgets_per_mb:
        k_tot = max(1, int(round(k_mb * total_mb)))
        cap = max(50, int(np.ceil(k_mb * 2.0 * max(len(r["sequence"]) for r in rows) / 1e6)))
        pools: Dict[str, List[Tuple[float, int, int, str]]] = {rl: [] for rl in DG.ROLES}
        for wi, bl_raw in enumerate(logits_list):
            bl = bl_raw.astype(np.float32) - log_w_bnd
            bl -= SD._logsumexp_1d(bl, axis=1)[:, None]
            for rl in DG.ROLES:
                cand_all = []
                for st in ("+", "-"):
                    col_s = bl[:, DG.ROLE_TO_IDX[(st, rl)]]
                    mask = DG.extract_local_maxima_1d(col_s, 3)
                    idxs = np.flatnonzero(mask)
                    if len(idxs) > cap:
                        idxs = idxs[np.argpartition(col_s[idxs], -cap)[-cap:]]
                    for pi in idxs:
                        cand_all.append((float(col_s[pi]), wi, int(pi), st))
                cand_all.sort(reverse=True)
                pools[rl].extend(cand_all[:cap])
        rm: Dict[str, Any] = {}
        for rl in DG.ROLES:
            top_k = sorted(pools[rl], reverse=True)[:k_tot]
            pred_pos = {(wi, pos) for _, wi, pos, st in top_k if st == "+"}
            pred_neg = {(wi, pos) for _, wi, pos, st in top_k if st == "-"}
            # DG.extract_role_boundaries_from_gsf returns (pos, strand) tuples!
            ref_pos = {(wi, pos) for wi, rf in enumerate(ref_by_win) for pos, st in rf[rl] if st == "+"}
            ref_neg = {(wi, pos) for wi, rf in enumerate(ref_by_win) for pos, st in rf[rl] if st == "-"}
            tp_pos = len(ref_pos & pred_pos) if ref_pos else 0
            tp_neg = len(ref_neg & pred_neg) if ref_neg else 0
            tp_all = tp_pos + tp_neg
            tot_all = len(ref_pos) + len(ref_neg)
            rm[rl] = {
                "all": round(tp_all / max(1, tot_all), 4),
                "pos": round(tp_pos / max(1, len(ref_pos)), 4),
                "neg": round(tp_neg / max(1, len(ref_neg)), 4),
            }
        out[f"{k_mb}_per_mb"] = rm
    return out


def eval_variants(args) -> Dict[str, Any]:
    with open(args.dev_jsonl, encoding="utf-8") as fh:
        rows = [json.loads(ln) for ln in fh if ln.strip()]
    fwd_dir = Path(args.fwd_cache_dir)
    rc_dir = Path(args.rc_cache_dir)
    cfg_map = SD.resolve_mode_configs(SD.DagConfig() if getattr(args, "shared_cfg", False) else None)
    tiers = [("all", list(range(len(rows))))] + [
        (f"tier_{L}", [i for i, r in enumerate(rows) if int(r["window_len"]) == L])
        for L in sorted({int(r["window_len"]) for r in rows})
    ]

    report: Dict[str, Any] = {"n_windows": len(rows), "configs": {m: dataclasses.asdict(c) for m, c in cfg_map.items()}, "modes": {}}
    md = ["# Bidirectional (`FWD + RC`) Dense Ensemble Benchmark on Clean Dev (`N=102`, `0` Retraining)", ""]
    for mode in ("de_novo", "evidence_on"):
        mode_cfg = cfg_map[mode]
        pairs = []
        for r in rows:
            rn = int(r["rn"])
            with np.load(fwd_dir / mode / f"rn_{rn}.npz") as fn, np.load(rc_dir / mode / f"rn_{rn}.npz") as rcn:
                pairs.append((r, fn["seg_logits"].copy(), fn["bnd_logits"].copy(), rcn["seg_logits"].copy(), rcn["bnd_logits"].copy()))

        variants = {}
        for vname, fn_pair in (
            ("fwd_only", lambda slf, blf, slr, blr: (slf, blf)),
            ("rc_only", lambda slf, blf, slr, blr: rc_logits_to_fwd(slr, blr)),
            ("ens_w25_mb15", lambda slf, blf, slr, blr: ensemble_fwd_rc_logits(slf, blf, slr, blr, 0.25, 0.15)),
            ("ens_50_50", lambda slf, blf, slr, blr: ensemble_fwd_rc_logits(slf, blf, slr, blr, 0.50, 0.0)),
        ):
            t0 = time.time()
            bl_list = []
            drows = []
            orf_tot = {"n_tx": 0, "n_int_stop": 0, "n_fused": 0}
            for r, slf, blf, slr, blr in pairs:
                sl, bl = fn_pair(slf, blf, slr, blr)
                bl_list.append(bl)
                gsf, _ = SD.decode_window_dag(r["sequence"], sl, bl, mode_cfg)
                oa = DG.count_window_orf_and_fusions(r["sequence"], r["gff"], gsf)
                for k in orf_tot:
                    orf_tot[k] += oa[k]
                drows.append({"rn": r["rn"], "locus_id": r["locus_id"], "gff": r["gff"], "gsf": gsf})
            dt = time.time() - t0
            bnd_rec = score_bnd_recall_by_strand(rows, bl_list, budgets_per_mb=(400, 800, 1500))
            tier_scores = {
                tn: AN.score_rows_detailed([drows[i] for i in idxs], AN._gsf_pred_fn(lambda x: x["gsf"]))
                for tn, idxs in tiers
            }
            variants[vname] = {"elapsed_sec": round(dt, 2), "orf_and_fusions": orf_tot, "bnd_recall": bnd_rec, "tiers": tier_scores}

        report["modes"][mode] = variants
        md.append(f"## Mode: `{mode}`")
        md.append("| Variant | Tier | `bp_f1` (`P/R`) | `bnd_f1` | `iv_f1` | `tx_f1` | `ic_f1` | Hits (`Pred`) | `*` / `Fused` | `800/Mb` `start/stop/don/acc` (`+/-`) |")
        md.append("|---|---|---:|---:|---:|---:|---:|---:|---|---|")
        for vname, vd in variants.items():
            b8 = vd["bnd_recall"]["800_per_mb"]
            b8_str = f"`{b8['start']['all']:.3f}({b8['start']['pos']:.2f}/{b8['start']['neg']:.2f})` / `{b8['stop']['all']:.3f}` / `{b8['donor']['all']:.3f}({b8['donor']['pos']:.2f}/{b8['donor']['neg']:.2f})` / `{b8['acceptor']['all']:.3f}({b8['acceptor']['pos']:.2f}/{b8['acceptor']['neg']:.2f})`"
            oa = vd["orf_and_fusions"]
            for tn, sc in vd["tiers"].items():
                md.append(
                    f"| `{vname}` | `{tn}` | `{sc['bp_f1']:.4f}` (`{sc['bp_p']:.3f}/{sc['bp_r']:.3f}`) | "
                    f"`{sc['bnd_f1']:.4f}` | `{sc['iv_f1']:.4f}` | **`{sc['tx_f1']:.4f}`** | **`{sc['ic_f1']:.4f}`** | "
                    f"`{sc['ref_hits']}/{sc['ref_genes']}` (`{sc['pred_genes']}`) | `{oa['n_int_stop']}/{oa['n_fused']}` | {b8_str if tn == 'all' else '—'} |"
                )
        md.append("")

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=1) + "\n")
    md_txt = "\n".join(md) + "\n"
    out_json.with_suffix(".md").write_text(md_txt)
    print(md_txt, flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step3_biptr_v2_20261202/best_valid.pt")
    ap.add_argument("--base-v2-ckpt", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step25_gate_20261202/runs_v2/step25v2_best_dev.pt")
    ap.add_argument("--e22-safetensors", default="/home/pgl/scratch1/wyim/wp5_decode/a2/ckpt_e22/B6/epoch_22/model.safetensors")
    ap.add_argument("--config", default="/home/wyim/wp5/src_40c96b8/configs/b6_400m_win_v3.json")
    ap.add_argument("--repo-dir", default="/home/wyim/wp5/src_40c96b8")
    ap.add_argument("--v2s-dir", default=str(V2S_DIR))
    ap.add_argument("--step25-scripts-dir", default=str(STEP25_DIR))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dev-jsonl", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step4_eval_bundles/clean_eval_20261205/dev_multitier_t1clean_ev.jsonl")
    ap.add_argument("--dev-rc-jsonl", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step4_eval_bundles/clean_eval_20261205/dev_multitier_t1clean_rc_ev.jsonl")
    ap.add_argument("--dev-rc-ev-npz", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step4_eval_bundles/clean_eval_20261205/dev_multitier_t1clean_rc_ev.npz")
    ap.add_argument("--fwd-cache-dir", default="/home/pgl/scratch1/wyim/wp5_decode/a2/dev_rc_seggate_20261205/out/diag_20261207/dev_audit/dev_dense_cache")
    ap.add_argument("--rc-cache-dir", default="/home/pgl/scratch1/wyim/wp5_decode/a2/dev_rc_seggate_20261205/out/diag_20261207/dev_audit/dev_rc_dense_cache")
    ap.add_argument("--overwrite-cache", action="store_true")
    ap.add_argument("--out-json", default="/home/pgl/scratch1/wyim/wp5_decode/a2/dev_rc_seggate_20261205/out/diag_20261207/step2_dag_dev_rc_ensemble.json")
    args = ap.parse_args()

    encode_dev_rc_cache(args)
    eval_variants(args)
    print("STEP2_DAG_RC_ENSEMBLE_DONE", args.out_json, flush=True)


if __name__ == "__main__":
    main()
