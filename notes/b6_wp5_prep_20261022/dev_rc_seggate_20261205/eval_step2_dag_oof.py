#!/usr/bin/env python3
"""Single-shot out-of-sample evaluation of the dev-locked Step 2 Semi-Markov DAG decoder.

Evaluates the fixed DagConfig() calibrated solely on clean dev (N=102) without any tuning on:
  1. Unseen Holdout (`holdout_multitier_t1clean_fresh_ev`, N=102, 0-bp overlap with dev) for both
     `de_novo` and `evidence_on`, across all three window tiers (`30k/61k/129k`), vs `Helixer`.
  2. Whole-genome A. thaliana `Chr4` (`604` 61,440-bp tiles at 30,720-bp stride) for both `de_novo`
     and `evidence_on`, reconciled with frozen `step4_core.reconcile_whole_genome_candidates` +
     `gffcompare`, plus exact unseen 1.03-Mb `test` block (`12,386,304..13,418,496`) and ORF/fusion
     diagnostics (`0` retraining).
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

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

import analyze_dev_rc_seggate as AN  # noqa: E402
import diag_dev_boundaries_and_chr4_bridges as DG  # noqa: E402
import eval_chr4_seggate as EC  # noqa: E402
import eval_dev_rc_seggate as ED  # noqa: E402
import refine_boundaries as rb  # noqa: E402
import step2_dag_decoder as SD  # noqa: E402
import step2_dag_rc_ensemble as RE  # noqa: E402
import step4_core as S4  # noqa: E402

CHR4_TEST_LO = 12386304
CHR4_TEST_HI = 13418496


def parse_gff3_txs(gff_path: Path, chrom: str) -> Tuple[Dict[str, List[Tuple[int, int, str]]], Dict[str, str]]:
    """Parse 0-based CDS intervals [(a0, b0, strand)] per mRNA ID and mRNA->gene mapping."""
    tx_cds: Dict[str, List[Tuple[int, int, str]]] = collections.defaultdict(list)
    mrna2gene: Dict[str, str] = {}
    with open(gff_path) as fh:
        for ln in fh:
            if not ln.strip() or ln.startswith("#"):
                continue
            cols = ln.rstrip("\n").split("\t")
            if len(cols) != 9 or cols[0] != chrom:
                continue
            attrs = dict(p.split("=", 1) for p in cols[8].split(";") if "=" in p)
            if cols[2] in ("mRNA", "transcript") and "ID" in attrs:
                mrna2gene[attrs["ID"]] = attrs.get("Parent", attrs["ID"]).split(",")[0]
            elif cols[2] == "CDS":
                a0, b0, st = int(cols[3]) - 1, int(cols[4]), cols[6]
                for pid in attrs.get("Parent", "").split(","):
                    if pid:
                        tx_cds[pid].append((a0, b0, st))
    return dict(tx_cds), mrna2gene


def subset_gff3_by_span(gff_path: Path, out_path: Path, chrom: str, lo0: int, hi0: int) -> int:
    """Write GFF3 subset containing genes/mRNAs/CDS whose mRNA CDS span lies inside [lo0, hi0)."""
    tx_cds, mrna2g = parse_gff3_txs(gff_path, chrom)
    kept_mrnas = {
        tid
        for tid, ivs in tx_cds.items()
        if min(a for a, _, _ in ivs) >= lo0 and max(b for _, b, _ in ivs) <= hi0
    }
    kept_genes = {mrna2g.get(tid, tid) for tid in kept_mrnas}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(gff_path) as src, open(out_path, "w") as dst:
        dst.write("##gff-version 3\n")
        for ln in src:
            if not ln.strip() or ln.startswith("#"):
                continue
            cols = ln.rstrip("\n").split("\t")
            if len(cols) != 9 or cols[0] != chrom:
                continue
            attrs = dict(p.split("=", 1) for p in cols[8].split(";") if "=" in p)
            ft = cols[2]
            if ft == "gene" and attrs.get("ID") in kept_genes:
                dst.write(ln if ln.endswith("\n") else ln + "\n")
            elif ft in ("mRNA", "transcript") and attrs.get("ID") in kept_mrnas:
                dst.write(ln if ln.endswith("\n") else ln + "\n")
            elif ft in ("CDS", "exon") and any(pid in kept_mrnas for pid in attrs.get("Parent", "").split(",")):
                dst.write(ln if ln.endswith("\n") else ln + "\n")
    return len(kept_mrnas)


def audit_gff_orf_fusions_and_exact(
    seq: str, ref_gff: Path, pred_gff: Path, chrom: str
) -> Dict[str, Any]:
    """Count exact Ref genes matched, internal-stop transcripts, and multi-gene fused transcripts."""
    ref_tx, mrna2g_r = parse_gff3_txs(ref_gff, chrom)
    pred_tx, _ = parse_gff3_txs(pred_gff, chrom)

    g_to_ivs: Dict[str, Tuple[str, List[Tuple[int, int]]]] = {}
    ref_gene_tx_sets: Dict[str, set] = collections.defaultdict(set)
    for tid, ivs in ref_tx.items():
        st = ivs[0][2]
        cds_s = tuple(sorted((a, b) for a, b, _ in ivs))
        gid = mrna2g_r.get(tid, tid)
        ref_gene_tx_sets[gid].add((st, cds_s))
        if gid not in g_to_ivs:
            g_to_ivs[gid] = (st, [])
        g_to_ivs[gid][1].extend(cds_s)
    ref_spans = [
        (st, min(a for a, _ in ivs), max(b for _, b in ivs), sorted(set(ivs)))
        for st, ivs in g_to_ivs.values()
    ]

    n_int_stop = 0
    n_fused = 0
    fused_ref_spans = set()
    pred_tx_set = set()
    for tid, ivs in pred_tx.items():
        st = ivs[0][2]
        cds_s = sorted((a, b) for a, b, _ in ivs)
        pred_tx_set.add((st, tuple(cds_s)))
        if DG.check_tx_internal_stop(seq, st, cds_s):
            n_int_stop += 1
        pa, pb = cds_s[0][0], cds_s[-1][1]
        hits = sorted(
            (r0, r1)
            for rst, r0, r1, rivs in ref_spans
            if rst == st and r1 > pa and r0 < pb and any(b > ra and a < rb_ for a, b in cds_s for ra, rb_ in rivs)
        )
        chain: List[Tuple[int, int]] = []
        for h in hits:
            if not chain or h[0] >= chain[-1][1]:
                chain.append(h)
        if len(chain) >= 2:
            n_fused += 1
            for h in chain:
                fused_ref_spans.add((st, h[0], h[1]))

    exact_ref_genes = sum(1 for txset in ref_gene_tx_sets.values() if txset & pred_tx_set)
    return {
        "n_tx": len(pred_tx),
        "n_int_stop_tx": n_int_stop,
        "n_fused_tx": n_fused,
        "n_fused_ref_genes": len(fused_ref_spans),
        "exact_ref_genes": exact_ref_genes,
        "n_ref_genes": len(ref_gene_tx_sets),
    }


def _configure_offline_hf() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    if not os.environ.get("HF_HOME") and Path("/home/wyim/lsativa_rerun/HFmodels").is_dir():
        os.environ["HF_HOME"] = "/home/wyim/lsativa_rerun/HFmodels"


def file_sha256(path: Optional[Union[str, Path]]) -> Optional[str]:
    """Return lowercase hex SHA-256 of a file, or None if missing."""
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


def _check_cache_meta(
    meta_path: Path, expected: Dict[str, Any], overwrite: bool = False
) -> Tuple[bool, str]:
    """Validate cached artifact provenance against expected hashes and config."""
    if overwrite:
        return False, "overwrite_requested"
    if not meta_path.is_file():
        return True, "legacy_no_meta"
    try:
        stored = json.loads(meta_path.read_text())
    except (OSError, json.JSONDecodeError):
        return False, "corrupt_meta"
    for key, val in expected.items():
        if stored.get(key) != val:
            return False, f"stale:{key}"
    return True, "ok"


def _write_cache_meta(meta_path: Path, payload: Dict[str, Any]) -> None:
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def score_bundle_subgroups(
    cache_root: Path,
    bundle_jsonl: Path,
    helixer_gff: Path,
    cfg: Optional[Union[SD.DagConfig, Dict[str, SD.DagConfig]]] = None,
    benchmark_label: str = "Benchmark",
) -> Dict[str, Any]:
    """Compute evidence-tier (with_chains/tracks_only/no_evidence) and per-species DAG vs Helixer scores."""
    cfg_by_mode = SD.resolve_mode_configs(cfg)
    rows = [json.loads(ln) for ln in open(bundle_jsonl) if ln.strip()]
    hel_map = AN.load_helixer_cds_structures(helixer_gff) if helixer_gff and helixer_gff.is_file() else None
    decoded_by_mode: Dict[str, List[Dict[str, Any]]] = {}
    for mode in ("de_novo", "evidence_on"):
        mode_cfg = cfg_by_mode[mode]
        mdir = cache_root / mode
        dec = []
        for r in rows:
            rn = int(r["rn"])
            with np.load(mdir / f"rn_{rn}.npz") as npz:
                gsf, _ = SD.decode_window_dag(r["sequence"], npz["seg_logits"], npz["bnd_logits"], mode_cfg)
            dec.append({"rn": rn, "locus_id": r["locus_id"], "gff": r["gff"], "gsf": gsf})
        decoded_by_mode[mode] = dec

    groups: List[Tuple[str, List[int]]] = []
    if any("n_chains" in r or "tracks_nonzero_bp" in r for r in rows):
        for name, pred_fn in (
            ("with_chains", lambda r: int(r.get("n_chains", 0)) > 0),
            ("tracks_only", lambda r: int(r.get("n_chains", 0)) == 0 and int(r.get("tracks_nonzero_bp", 0)) > 0),
            ("no_evidence", lambda r: int(r.get("n_chains", 0)) == 0 and int(r.get("tracks_nonzero_bp", 0)) == 0),
        ):
            idxs = [i for i, r in enumerate(rows) if pred_fn(r)]
            if idxs:
                groups.append((f"ev:{name}", idxs))
    for sp in sorted({str(r["species"]) for r in rows if r.get("species")}):
        idxs = [i for i, r in enumerate(rows) if str(r.get("species", "")) == sp]
        if idxs:
            groups.append((f"sp:{sp}", idxs))

    out_groups: Dict[str, Any] = {}
    md = [
        f"# Subgroup Breakdown — {benchmark_label} (`N={len(rows)}`)",
        "",
        "| Subgroup | N | Mode | `bp_f1` (`P/R`) | `bnd_f1` | `iv_f1` | `tx_f1` | `ic_f1` | Hits (`Pred`) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for gname, idxs in groups:
        g_res: Dict[str, Any] = {"n": len(idxs)}
        for mode in ("de_novo", "evidence_on"):
            sub = [decoded_by_mode[mode][i] for i in idxs]
            sc = AN.score_rows_detailed(sub, AN._gsf_pred_fn(lambda x: x["gsf"]))
            g_res[mode] = sc
            md.append(
                f"| `{gname}` | `{len(idxs)}` | `{mode}` | `{sc['bp_f1']:.4f}` (`{sc['bp_p']:.3f}/{sc['bp_r']:.3f}`) | "
                f"`{sc['bnd_f1']:.4f}` | `{sc['iv_f1']:.4f}` | **`{sc['tx_f1']:.4f}`** | **`{sc['ic_f1']:.4f}`** | "
                f"`{sc['ref_hits']}/{sc['ref_genes']}` (`{sc['pred_genes']}`) |"
            )
        if hel_map is not None:
            sub_r = [rows[i] for i in idxs]
            hsc = AN.score_rows_detailed(
                sub_r,
                lambda r: (hel_map[r["locus_id"]][0], hel_map[r["locus_id"]][1], hel_map[r["locus_id"]][2], hel_map[r["locus_id"]][3], bool(hel_map[r["locus_id"]][3]))
                if r["locus_id"] in hel_map else (set(), set(), set(), [], False),
            )
            g_res["helixer"] = hsc
            md.append(
                f"| `{gname}` | `{len(idxs)}` | `helixer` | `{hsc['bp_f1']:.4f}` (`{hsc['bp_p']:.3f}/{hsc['bp_r']:.3f}`) | "
                f"`{hsc['bnd_f1']:.4f}` | `{hsc['iv_f1']:.4f}` | **`{hsc['tx_f1']:.4f}`** | **`{hsc['ic_f1']:.4f}`** | "
                f"`{hsc['ref_hits']}/{hsc['ref_genes']}` (`{hsc['pred_genes']}`) |"
            )
        out_groups[gname] = g_res
    return {"groups": out_groups, "markdown": "\n".join(md) + "\n"}


def run_holdout_oof(
    args,
    cfg: Optional[Union[SD.DagConfig, Dict[str, SD.DagConfig]]],
    out_dir: Path,
) -> Dict[str, Any]:
    """Encode dense logits (or reuse cache) on unseen bundle and run locked Step 2 DAG."""
    import torch
    import step4_pipeline as P4  # noqa: E402

    cfg_map = SD.resolve_mode_configs(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.holdout_cache_dir)
    rows = [json.loads(ln) for ln in open(args.holdout_jsonl) if ln.strip()]
    overwrite = bool(getattr(args, "overwrite_cache", False))
    base_cache_meta = {
        "ckpt": str(args.ckpt),
        "ckpt_sha256": file_sha256(args.ckpt),
        "base_v2_ckpt": str(args.base_v2_ckpt),
        "base_v2_sha256": file_sha256(args.base_v2_ckpt),
        "bundle_jsonl_sha256": file_sha256(args.holdout_jsonl),
        "ev_npz_sha256": file_sha256(args.holdout_ev_npz),
        "n_rows": len(rows),
    }

    _configure_offline_hf()
    model = ctx = ev_lk = ts_mod = None

    def _ensure():
        nonlocal model, ctx, ev_lk, ts_mod
        if model is None:
            model, ctx = ED.setup_model_and_ctx(args)
            ev_lk = S4.EvidenceLookup(Path(args.holdout_ev_npz)) if Path(args.holdout_ev_npz).is_file() else None
        if args.use_rc_ensemble and ts_mod is None:
            ts_mod = RE.load_b6_track_spec(args.repo_dir)

    def _encode_holdout_cache(target_dir: Path, is_rc: bool) -> None:
        tag = "holdout rc cache" if is_rc else "holdout cache"
        expected_meta = {**base_cache_meta, "is_rc": bool(is_rc)}
        meta_path = target_dir / "meta.json"
        meta_ok, meta_reason = _check_cache_meta(meta_path, expected_meta, overwrite=overwrite)
        if meta_reason == "legacy_no_meta" and (target_dir / "de_novo").is_dir():
            print(
                f"  [WARN {tag}: legacy cache lacks meta.json ({target_dir}); pass --overwrite-cache if checkpoint changed]",
                flush=True,
            )
        elif not meta_ok:
            print(f"  [{tag}: rebuilding due to {meta_reason}]", flush=True)
        encoded_any = False
        for mode in ("de_novo", "evidence_on"):
            is_dn = (mode == "de_novo")
            mdir = target_dir / mode
            mdir.mkdir(parents=True, exist_ok=True)
            missing = list(rows) if not meta_ok else [r for r in rows if not (mdir / f"rn_{int(r['rn'])}.npz").is_file()]
            if not missing:
                continue
            encoded_any = True
            _ensure()
            t0 = time.time()
            for idx, r in enumerate(missing):
                rn = int(r["rn"])
                L = len(r["sequence"])
                if is_rc:
                    col, _ = RE.build_rc_window_batch(
                        r["sequence"], rn, ev_lk, ctx["b6_dataset"], ctx["rt"], ctx["enc_tok"], ts_mod, is_denovo=is_dn
                    )
                else:
                    col, _ = P4.build_window_batch(
                        r["sequence"], rn, ev_lk, ctx["b6_dataset"], ctx["rt"], ctx["enc_tok"], is_denovo=is_dn
                    )
                feats = P4.encode_window_features(model, col, is_dn, ctx["device"])
                sl = feats["seg_logits"][0, :L].float().cpu().numpy().astype(np.float16)
                bl = feats["bnd_logits"][0, : L + 1].float().cpu().numpy().astype(np.float16)
                del feats
                np.savez(mdir / f"rn_{rn}.npz", seg_logits=sl, bnd_logits=bl)
                if (idx + 1) % 25 == 0 or idx + 1 == len(missing):
                    torch.cuda.empty_cache()
                    print(f"  [{tag} {mode}: {idx+1}/{len(missing)} t={time.time()-t0:.1f}s]", flush=True)
        if encoded_any or not meta_path.is_file():
            _write_cache_meta(meta_path, expected_meta)

    _encode_holdout_cache(cache_dir, is_rc=False)
    eval_cache_dir = cache_dir
    bname = args.bench_name
    blabel = args.bench_label or ("Unseen Holdout" if bname == "holdout" else bname)
    suffix = "_rc" if args.use_rc_ensemble else ""
    out_json = out_dir / f"step2_dag_{bname}{suffix}.json"
    bench_lbl = f"{blabel} (FWD+RC w={args.w_rc:.2f}, mb={args.max_bnd_boost:.2f})" if args.use_rc_ensemble else blabel
    if args.use_rc_ensemble:
        rc_cache_dir = Path(args.holdout_rc_cache_dir)
        _encode_holdout_cache(rc_cache_dir, is_rc=True)
        ens_dir_str = args.holdout_ens_cache_dir or str(
            cache_dir.parent / f"{bname}_ens_w{int(round(args.w_rc * 100)):02d}_mb{int(round(args.max_bnd_boost * 100)):02d}_cache"
        )
        ens_dir = Path(ens_dir_str)
        ens_expected = {
            **base_cache_meta,
            "w_rc": float(args.w_rc),
            "max_bnd_boost": float(args.max_bnd_boost),
            "fwd_cache_meta_sha256": file_sha256(cache_dir / "meta.json"),
            "rc_cache_meta_sha256": file_sha256(rc_cache_dir / "meta.json"),
        }
        ens_meta_path = ens_dir / "meta.json"
        ens_ok, ens_reason = _check_cache_meta(ens_meta_path, ens_expected, overwrite=overwrite)
        if not ens_ok:
            print(f"  [ens cache: rebuilding due to {ens_reason}]", flush=True)
        built_ens = False
        for mode in ("de_novo", "evidence_on"):
            emdir = ens_dir / mode
            emdir.mkdir(parents=True, exist_ok=True)
            for r in rows:
                rn = int(r["rn"])
                out_p = emdir / f"rn_{rn}.npz"
                if ens_ok and out_p.is_file():
                    continue
                built_ens = True
                with np.load(cache_dir / mode / f"rn_{rn}.npz") as fz, np.load(rc_cache_dir / mode / f"rn_{rn}.npz") as rz:
                    sl_e, bl_e = RE.ensemble_fwd_rc_logits(
                        fz["seg_logits"], fz["bnd_logits"], rz["seg_logits"], rz["bnd_logits"],
                        w_rc=args.w_rc, max_bnd_boost=args.max_bnd_boost,
                    )
                np.savez(out_p, seg_logits=sl_e.astype(np.float16), bnd_logits=bl_e.astype(np.float16))
        if built_ens or not ens_meta_path.is_file():
            _write_cache_meta(ens_meta_path, ens_expected)
        eval_cache_dir = ens_dir

    if ev_lk is not None:
        ev_lk.close()
    if model is not None:
        del model
        torch.cuda.empty_cache()

    rep = SD.eval_dag_on_dev(
        eval_cache_dir, Path(args.holdout_jsonl), Path(args.helixer_holdout_gff),
        out_json, cfg_map, benchmark_label=bench_lbl,
    )
    if args.score_subgroups:
        sub_rep = score_bundle_subgroups(
            eval_cache_dir, Path(args.holdout_jsonl), Path(args.helixer_holdout_gff), cfg_map, benchmark_label=bench_lbl
        )
        rep["subgroups"] = sub_rep["groups"]
        out_json.write_text(json.dumps(rep, indent=1) + "\n")
        (out_dir / f"step2_dag_{bname}{suffix}_subgroups.md").write_text(sub_rep["markdown"])
    return rep


def run_chr4_oof(
    args,
    cfg: Optional[Union[SD.DagConfig, Dict[str, SD.DagConfig]]],
    out_dir: Path,
) -> Dict[str, Any]:
    """Encode dense logits on Chr4 61,440-bp tiles, decode via locked Step 2 DAG, and reconcile."""
    import torch
    import step4_pipeline as P4  # noqa: E402

    cfg_map = SD.resolve_mode_configs(cfg)
    overwrite = bool(getattr(args, "overwrite_cache", False))
    out_dir.mkdir(parents=True, exist_ok=True)
    seq = S4.read_fasta(Path(args.fasta), chroms=[args.chrom])[args.chrom]
    clen = len(seq)
    tiles = S4.plan_tiles({args.chrom: clen}, tile_len=args.tile_len, stride=args.stride)
    ref_cds = S4.filter_and_normalize_ref_gff3(
        Path(args.ref_gff3), out_dir / "ref.cds_only.gff3", chroms=[args.chrom], cds_only=True
    )
    ref_test_cds = out_dir / "ref_test_block.cds_only.gff3"
    n_test_ref_mrna = subset_gff3_by_span(ref_cds, ref_test_cds, args.chrom, CHR4_TEST_LO, CHR4_TEST_HI)
    hel_p = Path(args.helixer_chr4_gff3) if args.helixer_chr4_gff3 and Path(args.helixer_chr4_gff3).is_file() else None
    gffcmp_bin = S4.find_gffcompare()

    modes = [m.strip() for m in args.chr4_modes.split(",") if m.strip()]
    _configure_offline_hf()
    model = ctx = ev_lk = ts_mod = None

    def _ensure():
        nonlocal model, ctx, ev_lk, ts_mod
        if model is None:
            model, ctx = ED.setup_model_and_ctx(args)
            ev_lk = S4.EvidenceLookup(Path(args.genome_ev)) if Path(args.genome_ev).is_file() else None
        if args.use_rc_ensemble and ts_mod is None:
            ts_mod = RE.load_b6_track_spec(args.repo_dir)

    results: Dict[str, Any] = {
        "chrom": args.chrom,
        "clen": clen,
        "tile_len": args.tile_len,
        "stride": args.stride,
        "n_tiles": len(tiles),
        "use_rc_ensemble": bool(args.use_rc_ensemble),
        "w_rc": float(args.w_rc) if args.use_rc_ensemble else 0.0,
        "max_bnd_boost": float(args.max_bnd_boost) if args.use_rc_ensemble else 0.0,
        "configs": {m: dataclasses.asdict(c) for m, c in cfg_map.items()},
        "n_test_ref_mrna": n_test_ref_mrna,
        "modes": {},
    }

    base_tile_meta = {
        "ckpt": str(args.ckpt),
        "ckpt_sha256": file_sha256(args.ckpt),
        "base_v2_ckpt": str(args.base_v2_ckpt),
        "base_v2_sha256": file_sha256(args.base_v2_ckpt),
        "chrom": args.chrom,
        "tile_len": int(args.tile_len),
        "stride": int(args.stride),
        "n_tiles": len(tiles),
        "use_rc_ensemble": bool(args.use_rc_ensemble),
        "w_rc": float(args.w_rc) if args.use_rc_ensemble else 0.0,
        "max_bnd_boost": float(args.max_bnd_boost) if args.use_rc_ensemble else 0.0,
    }

    for mode in modes:
        is_dn = (mode == "de_novo")
        mode_cfg = cfg_map[mode]
        arm_key = f"dag_{mode}"
        tiles_jsonl = out_dir / f"tiles_{arm_key}.jsonl"
        tiles_meta_path = out_dir / f"tiles_{arm_key}.meta.json"
        expected_tile_meta = {
            **base_tile_meta,
            "mode": mode,
            "genome_ev_sha256": None if is_dn else file_sha256(args.genome_ev),
            "config": dataclasses.asdict(mode_cfg),
        }
        tile_meta_ok, tile_meta_reason = _check_cache_meta(tiles_meta_path, expected_tile_meta, overwrite=overwrite)
        scored_rows: List[Dict[str, Any]] = []
        if tile_meta_ok and tiles_jsonl.is_file() and sum(1 for _ in open(tiles_jsonl)) == len(tiles):
            scored_rows = [json.loads(ln) for ln in open(tiles_jsonl) if ln.strip()]
            scored_rows.sort(key=lambda r: int(r["tile_idx"]))
            print(f"  [reusing existing {tiles_jsonl} ({len(scored_rows)} tiles, {tile_meta_reason})]", flush=True)
            if not tiles_meta_path.is_file():
                _write_cache_meta(tiles_meta_path, expected_tile_meta)
        else:
            if not tile_meta_ok:
                print(f"  [Chr4 {mode}: rebuilding {tiles_jsonl} ({tile_meta_reason})]", flush=True)
            _ensure()
            t0 = time.time()
            tmp_rows: List[Dict[str, Any]] = []
            for tidx, tinfo in enumerate(tiles):
                ws, we, ml = int(tinfo["start0"]), int(tinfo["end0"]), int(tinfo["model_len"])
                L_tile = we - ws
                if not is_dn and ev_lk is not None:
                    ev_rn = ev_lk.resolve_tile_rn(tidx, args.chrom, ws, we)
                    use_rn = ev_rn if ev_rn is not None else -(tidx + 1)
                else:
                    use_rn = -(tidx + 1)
                if args.use_rc_ensemble:
                    sl, bl = RE.encode_fwd_rc_logits(
                        model, ctx, seq[ws:we], use_rn, ev_lk, ts_mod,
                        is_denovo=is_dn, model_len=ml, w_rc=args.w_rc, max_bnd_boost=args.max_bnd_boost,
                    )
                else:
                    col, _ = P4.build_window_batch(
                        seq[ws:we], use_rn, ev_lk, ctx["b6_dataset"], ctx["rt"], ctx["enc_tok"],
                        is_denovo=is_dn, model_len=ml,
                    )
                    feats = P4.encode_window_features(model, col, is_dn, ctx["device"])
                    sl = feats["seg_logits"][0, :L_tile].float().cpu().numpy().astype(np.float16)
                    bl = feats["bnd_logits"][0, : L_tile + 1].float().cpu().numpy().astype(np.float16)
                    del feats

                gsf, gf = SD.decode_window_dag(seq[ws:we], sl, bl, mode_cfg)
                st_str = "non-empty-valid" if (gsf and gsf != rb.EMPTY) else "empty"
                tmp_rows.append({
                    "tile_idx": tidx,
                    "ws": ws,
                    "we": we,
                    arm_key: {"status": st_str, "gsf_v2s": gsf, "gene_feats": gf},
                })
                if (tidx + 1) % 100 == 0 or tidx + 1 == len(tiles):
                    torch.cuda.empty_cache()
                    print(f"  [Chr4 {mode}: {tidx+1}/{len(tiles)} t={time.time()-t0:.1f}s]", flush=True)
            with open(tiles_jsonl, "w") as fh:
                for row in tmp_rows:
                    fh.write(json.dumps(row) + "\n")
            _write_cache_meta(tiles_meta_path, expected_tile_meta)
            scored_rows = tmp_rows

        arm_dir = out_dir / arm_key
        summ, _ = EC.filter_and_reconcile_arm(
            scored_rows=scored_rows,
            tiles=tiles,
            chrom=args.chrom,
            clen=clen,
            arm_key=arm_key,
            min_p_cds_same=mode_cfg.min_p_cds_same,
            edge_margin=args.edge_margin,
            ref_cds=ref_cds,
            helixer_gff=hel_p,
            gffcompare_bin=gffcmp_bin,
            out_dir=arm_dir,
            source_label=f"transgenic_{arm_key}",
        )
        pred_cds = arm_dir / "pred.cds_only.gff3"
        pred_test = arm_dir / "pred_test_block.cds_only.gff3"
        subset_gff3_by_span(pred_cds, pred_test, args.chrom, CHR4_TEST_LO, CHR4_TEST_HI)
        summ["test_block_scores"] = S4.score_whole_genome_cds(ref_test_cds, pred_test, chroms=[args.chrom])
        summ["orf_and_fusions"] = audit_gff_orf_fusions_and_exact(seq, ref_cds, pred_cds, args.chrom)
        results["modes"][mode] = summ
        (out_dir / "step2_dag_chr4.json").write_text(json.dumps(results, indent=1) + "\n")

    if ev_lk is not None:
        ev_lk.close()
    if model is not None:
        del model
        torch.cuda.empty_cache()

    # Format concise Markdown summary
    ens_suffix = (
        f" · `FWD+RC` (`w_rc={args.w_rc:.2f}`, `max_bnd_boost={args.max_bnd_boost:.2f}`)"
        if args.use_rc_ensemble
        else ""
    )
    md = [
        f"# Step 2 Semi-Markov DAG (`dev`-Locked{ens_suffix}) on Whole `A. thaliana Chr4` (`0` Retraining)",
        "",
        "| Mode | Genes | `cds_bp_f1` | `bf1` | `iv_f1` | `tx_f1` | `ic_f1` | Base `Sn/Sp` | Exact Ref (`4,128`) | Hits (`4,128`) | `Int * tx` | Fused tx (Ref) | Unseen `1-Mb` `tx / ic / bp` |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for mode, summ in results["modes"].items():
        sc = summ["scores"]
        ts = summ["test_block_scores"]
        oa = summ["orf_and_fusions"]
        bs = summ.get("gffcompare", {}).get("levels", {}).get("base", {})
        rc = summ["recovery"]
        md.append(
            f"| `dag_{mode}` | `{summ['n_pred_genes']:,}` | `{sc['cds_bp_f1']:.4f}` | `{sc['boundary_f1']:.4f}` | "
            f"`{sc['interval_f1']:.4f}` | **`{sc['cds_tx_exact']:.4f}`** | **`{sc['intron_chain_exact']:.4f}`** | "
            f"`{bs.get('sn', 0):.1f} / {bs.get('sp', 0):.1f}` | **`{oa['exact_ref_genes']:,}`** | "
            f"`{rc['ref_genes_cds_ov1bp_hit']:,}` | `{oa['n_int_stop_tx']:,}` (`{oa['n_tx']:,}`) | "
            f"`{oa['n_fused_tx']}` (`{oa['n_fused_ref_genes']}`) | "
            f"`{ts['cds_tx_exact']:.4f} / {ts['intron_chain_exact']:.4f} / {ts['cds_bp_f1']:.4f}` |"
        )
    md_txt = "\n".join(md) + "\n"
    (out_dir / "step2_dag_chr4.md").write_text(md_txt)
    (out_dir / "step2_dag_chr4.json").write_text(json.dumps(results, indent=1) + "\n")
    print(md_txt, flush=True)
    return results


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
    ap.add_argument("--run-holdout", action="store_true")
    ap.add_argument("--run-chr4", action="store_true")
    ap.add_argument("--holdout-jsonl", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step4_eval_bundles/clean_eval_20261205/holdout_multitier_t1clean_fresh_ev.jsonl")
    ap.add_argument("--holdout-ev-npz", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step4_eval_bundles/clean_eval_20261205/holdout_multitier_t1clean_fresh_ev.npz")
    ap.add_argument("--helixer-holdout-gff", default="/home/pgl/scratch1/wyim/wp5_decode/a2/dev_rc_seggate_20261205/out/helixer_holdout.gff3")
    ap.add_argument("--holdout-cache-dir", default="/home/pgl/scratch1/wyim/wp5_decode/a2/dev_rc_seggate_20261205/out/diag_20261207/holdout_dense_cache")
    ap.add_argument("--holdout-rc-cache-dir", default="/home/pgl/scratch1/wyim/wp5_decode/a2/dev_rc_seggate_20261205/out/diag_20261207/holdout_rc_dense_cache")
    ap.add_argument("--holdout-ens-cache-dir", default="")
    ap.add_argument("--bench-name", default="holdout")
    ap.add_argument("--bench-label", default="")
    ap.add_argument("--score-subgroups", action="store_true")
    ap.add_argument("--use-rc-ensemble", action="store_true")
    ap.add_argument("--w-rc", type=float, default=0.25)
    ap.add_argument("--max-bnd-boost", type=float, default=0.15)
    ap.add_argument("--fasta", default="/home/pgl/scratch1/wyim/transgenic_data/genomes_src/genomes/Athaliana_167_TAIR10.fa")
    ap.add_argument("--ref-gff3", default="/home/pgl/scratch1/wyim/transgenic_data/genomes_src/genomes/Athaliana_167_TAIR10.gene.clean.gff3")
    ap.add_argument("--genome-ev", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step4_eval_bundles/ath_chr4_ev.npz")
    ap.add_argument("--helixer-chr4-gff3", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step4_step3_v2_20261204/whole_genome/helixer_subset.cds_only.gff3")
    ap.add_argument("--chrom", default="Chr4")
    ap.add_argument("--tile-len", type=int, default=61440)
    ap.add_argument("--stride", type=int, default=30720)
    ap.add_argument("--edge-margin", type=int, default=1000)
    ap.add_argument("--chr4-modes", default="de_novo,evidence_on")
    ap.add_argument("--dag-config-json", default="", help="Optional JSON overriding per-mode or shared DagConfig fields")
    ap.add_argument("--shared-cfg", action="store_true", help="Use identical de_novo DagConfig for both modes")
    ap.add_argument("--overwrite-cache", action="store_true", help="Ignore existing caches/tiles_jsonl even without meta mismatch")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    cfg_map = SD.resolve_mode_configs(SD.default_dag_config("de_novo") if args.shared_cfg else None)
    if args.dag_config_json:
        raw_cfg = json.loads(Path(args.dag_config_json).read_text())
        if any(k in raw_cfg for k in ("de_novo", "evidence_on")):
            for m, sub in raw_cfg.items():
                if m in cfg_map and isinstance(sub, dict):
                    cfg_map[m] = dataclasses.replace(cfg_map[m], **sub)
        else:
            cfg_map = {m: dataclasses.replace(c, **raw_cfg) for m, c in cfg_map.items()}

    out_dir = Path(args.out_dir)
    bname = args.bench_name
    holdout_sub = f"{bname}_oof_rc" if args.use_rc_ensemble else f"{bname}_oof"
    chr4_sub = "chr4_oof_rc" if args.use_rc_ensemble else "chr4_oof"
    if args.run_holdout:
        run_holdout_oof(args, cfg_map, out_dir / holdout_sub)
    if args.run_chr4:
        run_chr4_oof(args, cfg_map, out_dir / chr4_sub)
    print("OOF_DAG_ALL_DONE", str(out_dir), flush=True)


if __name__ == "__main__":
    main()
