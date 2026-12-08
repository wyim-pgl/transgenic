#!/usr/bin/env python3
"""Apply holdout-frozen Track A-2 seg_logits >= 0.50 gene confidence filter to Chr4 whole-genome EV tiles.

Runs one GPU encoder-only pass over fixed 61,440 bp / 30,720 bp Chr4 tiles (reusing cached encoder
features when scored_tiles.jsonl exists), scores already-decoded genes for ev_b2 (and optionally ev_base),
verifies unfiltered (thr=0.0) parity against existing Chr4 summaries, applies min_p_cds_same=0.50 BEFORE
cross-tile candidate extraction/reconciliation, and audits removed vs retained predictions.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
os.environ.setdefault("S4_DIR", str(S4_DIR))
os.environ.setdefault("V2S_DIR", str(V2S_DIR))
for _p in (HERE, S4_DIR, V2S_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _dag_cache_utils as CU  # noqa: E402
import analyze_dev_rc_seggate as AN  # noqa: E402
import eval_chr4_ev_b2 as EVB2  # noqa: E402
import eval_dev_rc_seggate as ED  # noqa: E402
import refine_boundaries as rb  # noqa: E402
with CU.temporary_torch_stub_if_missing():
    import step4_core as S4  # noqa: E402


def load_tile_arms(b2_tiles_jsonl: Optional[Path], base_tiles_jsonl: Optional[Path]) -> Dict[str, List[Dict[str, Any]]]:
    """Load decoded EV tile status/gsf_v2s lists keyed by arm name ('ev_b2', 'ev_base')."""
    arms: Dict[str, List[Dict[str, Any]]] = {}
    if b2_tiles_jsonl and b2_tiles_jsonl.is_file():
        with open(b2_tiles_jsonl) as fh:
            rows = [json.loads(ln) for ln in fh if ln.strip()]
        rows.sort(key=lambda r: int(r["tile_idx"]))
        arms["ev_b2"] = [
            {"tile_idx": int(r["tile_idx"]), "status": r["status"], "gsf_v2s": r.get("gsf_v2s", "")}
            for r in rows
        ]
    if base_tiles_jsonl and base_tiles_jsonl.is_file():
        with open(base_tiles_jsonl) as fh:
            rows = [json.loads(ln) for ln in fh if ln.strip()]
        rows.sort(key=lambda r: int(r["tile_idx"]))
        if rows and "evidence_on" in rows[0]:
            arms["ev_base"] = [
                {
                    "tile_idx": int(r["tile_idx"]),
                    "status": r["evidence_on"]["status"],
                    "gsf_v2s": r["evidence_on"].get("gsf_v2s", ""),
                }
                for r in rows
            ]
    return arms


def load_denovo_arms(
    chrom: str,
    clen: int,
    tile_len: int,
    fixed_tiles: Sequence[Dict[str, Any]],
    dn_base_tiles: Optional[Path],
    dn_b2_tiles: Optional[Path],
    dn_d2_tiles: Optional[Path],
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]]]:
    """Load Chr4 de novo arms ('dn_base', 'dn_b2', 'dn_d2') with per-arm fixed or adaptive tile geometries."""
    arms: Dict[str, List[Dict[str, Any]]] = {}
    tiles_by_arm: Dict[str, List[Dict[str, Any]]] = {}

    if dn_base_tiles and dn_base_tiles.is_file():
        with open(dn_base_tiles) as fh:
            rows = [json.loads(ln) for ln in fh if ln.strip()]
        rows.sort(key=lambda r: int(r["tile_idx"]))
        if len(rows) != len(fixed_tiles):
            raise ValueError(f"dn_base tile count {len(rows)} != fixed {len(fixed_tiles)}")
        arms["dn_base"] = [
            {"tile_idx": int(r["tile_idx"]), "status": r["status"], "gsf_v2s": r.get("gsf_v2s", "")}
            for r in rows
        ]
        tiles_by_arm["dn_base"] = list(fixed_tiles)

    for arm_name, path in (("dn_b2", dn_b2_tiles), ("dn_d2", dn_d2_tiles)):
        if not path or not path.is_file():
            continue
        with open(path) as fh:
            rows = [json.loads(ln) for ln in fh if ln.strip()]
        rows.sort(key=lambda r: int(r["tile_idx"]))
        arms[arm_name] = [
            {"tile_idx": int(r["tile_idx"]), "status": r["status"], "gsf_v2s": r.get("gsf_v2s", "")}
            for r in rows
        ]
        t_list: List[Dict[str, Any]] = []
        for r in rows:
            ws = int(r["ws"])
            we = min(clen, ws + tile_len)
            t_list.append({
                "chrom": chrom,
                "chrom_len": clen,
                "start0": ws,
                "end0": we,
                "model_len": we - ws,
                "is_leftmost": (ws == 0),
                "is_rightmost": (we >= clen),
            })
        tiles_by_arm[arm_name] = t_list
    return arms, tiles_by_arm


def score_arms_encoder_only(
    args,
    seq: str,
    arms_tiles: Dict[str, List[Dict[str, Any]]],
    tiles_by_arm: Dict[str, Sequence[Dict[str, Any]]],
    is_denovo: bool,
    out_dir: Path,
) -> Dict[str, List[Dict[str, Any]]]:
    """Run deduplicated encoder-only GPU passes across arm tile geometries and cache scored JSONLs."""
    import numpy as np

    arm_names = sorted(arms_tiles)
    done_by_arm: Dict[str, Dict[int, Dict[str, Any]]] = {name: {} for name in arm_names}

    if not is_denovo:
        ev_path_val = getattr(args, "genome_ev", None)
        if not ev_path_val or not Path(ev_path_val).is_file():
            raise FileNotFoundError(f"Missing genome evidence NPZ for encoder scoring: {ev_path_val}")

    expected_meta = {
        **CU.build_model_provenance_meta(args),
        "fasta": str(getattr(args, "fasta", "") or ""),
        "fasta_sha256": CU.file_sha256(getattr(args, "fasta", None)),
        "chrom": str(getattr(args, "chrom", "")),
        "is_denovo": bool(is_denovo),
        "genome_ev_sha256": None if is_denovo else CU.file_sha256(getattr(args, "genome_ev", None)),
        "arms_payload_sha256": CU.json_sha256({
            "arms": {k: arms_tiles[k] for k in arm_names},
            "tiles": {k: list(tiles_by_arm[k]) for k in arm_names},
        }),
    }
    meta_path = out_dir / f"scored_{'denovo' if is_denovo else 'ev'}.meta.json"
    meta_ok, meta_reason = CU.check_cache_meta(
        meta_path, expected_meta, overwrite=bool(getattr(args, "overwrite_cache", False))
    )

    if meta_ok:
        # Only reuse legacy/arm caches when provenance meta.json matches cleanly.
        legacy_p = out_dir / "scored_tiles.jsonl"
        if not is_denovo and legacy_p.is_file():
            with open(legacy_p, encoding="utf-8") as fh:
                for ln in fh:
                    if not ln.strip():
                        continue
                    try:
                        r = json.loads(ln)
                        tid = int(r["tile_idx"])
                        for name in arm_names:
                            if name in r:
                                done_by_arm[name][tid] = {
                                    "tile_idx": tid, "ws": r["ws"], "we": r["we"], "ev_rn": r.get("ev_rn"),
                                    "win_max_cds_p": r.get("win_max_cds_p"), name: r[name],
                                }
                    except json.JSONDecodeError:
                        break

        for name in arm_names:
            arm_cache = out_dir / f"scored_{name}.jsonl"
            if arm_cache.is_file():
                with open(arm_cache, encoding="utf-8") as fh:
                    for ln in fh:
                        if not ln.strip():
                            continue
                        try:
                            r = json.loads(ln)
                            if name in r:
                                done_by_arm[name][int(r["tile_idx"])] = r
                        except json.JSONDecodeError:
                            break
    else:
        print(f"Rebuilding Chr4 encoder cache ({'denovo' if is_denovo else 'ev'}): {meta_reason}", flush=True)

    pending_groups: Dict[Tuple[int, int, int], List[Tuple[str, int]]] = collections.defaultdict(list)
    for name in arm_names:
        tiles = tiles_by_arm[name]
        if len(arms_tiles[name]) != len(tiles):
            raise ValueError(f"Arm {name} tile count {len(arms_tiles[name])} != expected {len(tiles)}")
        for idx_t, tinfo in enumerate(tiles):
            if idx_t not in done_by_arm[name]:
                key = (int(tinfo["start0"]), int(tinfo["end0"]), int(tinfo["model_len"]))
                pending_groups[key].append((name, idx_t))

    if not pending_groups:
        if not meta_ok:
            CU.write_cache_meta(meta_path, expected_meta)
        print(f"Reusing complete verified encoder features for {arm_names}", flush=True)
        return {name: [done_by_arm[name][i] for i in range(len(tiles_by_arm[name]))] for name in arm_names}

    if not meta_ok:
        meta_path.unlink(missing_ok=True)

    import torch
    import step4_pipeline as P4  # noqa: E402

    CU.configure_offline_hf()

    model, ctx = ED.setup_model_and_ctx(args)
    ev_lk = None if is_denovo else S4.EvidenceLookup(Path(args.genome_ev))
    sig_cols = [c for c in range(31) if c not in (7, 15, 23)]
    out_dir.mkdir(parents=True, exist_ok=True)
    handles = {
        name: open(out_dir / f"scored_{name}.jsonl", "a" if (meta_ok and done_by_arm[name]) else "w", encoding="utf-8")
        for name in arm_names
    }
    sorted_keys = sorted(pending_groups)
    t0 = time.time()
    completed = False
    try:
        for gi, (ws, we, ml) in enumerate(sorted_keys):
            L_tile = we - ws
            rep_idx = pending_groups[(ws, we, ml)][0][1]
            ev_rn = ev_lk.resolve_tile_rn(rep_idx, args.chrom, ws, we) if ev_lk is not None else None
            use_rn = ev_rn if ev_rn is not None else -(rep_idx + 1)

            col, _ = P4.build_window_batch(
                seq[ws:we], use_rn, ev_lk, ctx["b6_dataset"], ctx["rt"], ctx["enc_tok"],
                is_denovo=is_denovo, model_len=ml,
            )
            feats = P4.encode_window_features(model, col, is_denovo, ctx["device"])
            seg_probs = torch.softmax(feats["seg_logits"][0, :L_tile].float(), dim=-1).cpu().numpy()
            bnd_probs = torch.softmax(feats["bnd_logits"][0, :L_tile].float(), dim=-1).cpu().numpy()
            del feats

            tr_sig_mask = None
            if ev_lk is not None and ev_lk.has_rn(use_rn):
                tr_arr = ev_lk.get(use_rn, ml)[0][:L_tile]
                tr_sig_mask = np.any(np.asarray(tr_arr)[:, sig_cols] != 0, axis=1)

            win_max_p = round(float(seg_probs[:, 5:11].sum(axis=1).max()), 5)
            for name, idx_t in pending_groups[(ws, we, ml)]:
                trec = arms_tiles[name][idx_t]
                gsf = trec["gsf_v2s"] if trec["status"] == "non-empty-valid" else ""
                g_feats = ED.compute_gene_seg_features(gsf, seg_probs, bnd_probs, ctx["rb"], tr_sig_mask)
                row_out: Dict[str, Any] = {
                    "tile_idx": idx_t, "ws": ws, "we": we, "ev_rn": None if is_denovo else use_rn,
                    "win_max_cds_p": win_max_p,
                    name: {
                        "status": trec["status"],
                        "gsf_v2s": trec["gsf_v2s"],
                        "gene_feats": g_feats,
                    },
                }
                done_by_arm[name][idx_t] = row_out
                handles[name].write(json.dumps(row_out) + "\n")
                handles[name].flush()

            if (gi + 1) % 50 == 0 or gi + 1 == len(sorted_keys):
                torch.cuda.empty_cache()
                print(f"  [encode {gi+1}/{len(sorted_keys)} unique tiles t={time.time()-t0:.1f}s]", flush=True)
        completed = True
    finally:
        for fh in handles.values():
            fh.close()
        if ev_lk is not None:
            ev_lk.close()
    if completed:
        CU.write_cache_meta(meta_path, expected_meta)

    return {name: [done_by_arm[name][i] for i in range(len(tiles_by_arm[name]))] for name in arm_names}


def check_gff3_integrity(gff_path: Path) -> Dict[str, int]:
    """Verify strict GFF3 hierarchy/coordinate/strand/phase integrity."""
    g_ids: set = set()
    m_ids: set = set()
    counts = {"n_genes": 0, "n_mrnas": 0, "n_cds": 0, "dup_g": 0, "dup_m": 0, "bad_coords": 0, "bad_strand": 0, "bad_phase": 0}
    with open(gff_path) as fh:
        for ln in fh:
            if not ln.strip() or ln.startswith("#"):
                continue
            c = ln.rstrip("\n").split("\t")
            if len(c) != 9:
                continue
            ft, s_i, e_i, st, ph = c[2], int(c[3]), int(c[4]), c[6], c[7]
            at = dict(p.split("=", 1) for p in c[8].split(";") if "=" in p)
            if s_i < 1 or e_i < s_i:
                counts["bad_coords"] += 1
            if st not in ("+", "-"):
                counts["bad_strand"] += 1
            if ft == "gene":
                counts["n_genes"] += 1
                gid = at.get("ID", "")
                if gid in g_ids:
                    counts["dup_g"] += 1
                g_ids.add(gid)
            elif ft == "mRNA":
                counts["n_mrnas"] += 1
                mid = at.get("ID", "")
                if mid in m_ids:
                    counts["dup_m"] += 1
                m_ids.add(mid)
            elif ft == "CDS":
                counts["n_cds"] += 1
                if ph not in ("0", "1", "2"):
                    counts["bad_phase"] += 1
    return counts


def parse_gffcompare_loci_counts(stats_path: Path) -> Dict[str, int]:
    """Parse Missed loci and Novel loci numerator/denominator from gffcompare .stats."""
    if not stats_path.is_file():
        return {}
    txt = stats_path.read_text()
    out: Dict[str, int] = {}
    for key, label in (("missed_loci", "Missed loci"), ("novel_loci", "Novel loci")):
        m = re.search(rf"{re.escape(label)}:\s+(\d+)/(\d+)", txt)
        if m:
            out[key] = int(m.group(1))
            out[f"{key}_total"] = int(m.group(2))
    return out


def filter_and_reconcile_arm(
    scored_rows: Sequence[Dict[str, Any]],
    tiles: Sequence[Dict[str, Any]],
    chrom: str,
    clen: int,
    arm_key: str,
    min_p_cds_same: float,
    edge_margin: int,
    ref_cds: Path,
    helixer_gff: Optional[Path],
    gffcompare_bin: Optional[str],
    out_dir: Path,
    source_label: str,
) -> Tuple[Dict[str, Any], List[S4.GeneCandidate]]:
    """Filter per-tile gene predictions by seg_logits threshold and run full Chr4 reconciliation + eval."""
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)
    all_cands: List[S4.GeneCandidate] = []
    status_n: collections.Counter = collections.Counter()
    tile_cov = np.zeros(clen, dtype=bool)
    max_ends_valid: List[int] = []

    raw_valid_tiles = 0
    raw_gene_blocks = 0
    kept_gene_blocks = 0
    dropped_gene_blocks = 0
    all_filtered_tiles = 0

    for idx_t, (row, tinfo) in enumerate(zip(scored_rows, tiles)):
        ws, we = int(tinfo["start0"]), int(tinfo["end0"])
        arm_rec = row[arm_key]
        status = arm_rec["status"]
        if status != "non-empty-valid":
            status_n[status] += 1
            continue

        raw_valid_tiles += 1
        raw_gsf = arm_rec.get("gsf_v2s", "")
        raw_blocks = [b for b in raw_gsf.split("<gene>") if b] if raw_gsf and raw_gsf != rb.EMPTY else []
        raw_gene_blocks += len(raw_blocks)

        kept_gsf = AN.filter_gsf_by_gene_feats(
            raw_gsf, arm_rec.get("gene_feats", []), min_p_cds_same=min_p_cds_same
        )
        if not kept_gsf or kept_gsf == rb.EMPTY:
            all_filtered_tiles += 1
            dropped_gene_blocks += len(raw_blocks)
            status_n["filtered_empty"] += 1
            continue

        kept_blocks = [b for b in kept_gsf.split("<gene>") if b]
        kept_gene_blocks += len(kept_blocks)
        dropped_gene_blocks += max(0, len(raw_blocks) - len(kept_blocks))
        status_n["non-empty-valid"] += 1

        ends = [int(b) for _, b in EVB2.ANY_FEAT_RE.findall(kept_gsf)]
        max_end = max(ends) if ends else 0
        if max_end > 0:
            tile_cov[ws : min(clen, ws + max_end)] = True
            max_ends_valid.append(max_end)

        all_cands.extend(
            S4.extract_tile_gene_candidates(
                kept_gsf, chrom, ws, we, clen, rb,
                is_leftmost=tinfo["is_leftmost"], is_rightmost=tinfo["is_rightmost"],
                edge_margin=edge_margin, source_tile=idx_t,
            )
        )

    rec = S4.reconcile_whole_genome_candidates(all_cands, prune_edge_fragments=True)
    pred_full = out_dir / "pred.full.gff3"
    pred_cds = out_dir / "pred.cds_only.gff3"
    n_genes = S4.write_candidates_gff3(rec, pred_full, source=source_label, cds_only=False)
    S4.write_candidates_gff3(rec, pred_cds, source=source_label, cds_only=True)

    integrity = check_gff3_integrity(pred_full)
    scores = S4.score_whole_genome_cds(ref_cds, pred_cds, chroms=[chrom])
    gffcmp = S4.run_gffcompare(ref_cds, pred_cds, out_dir / "cmp", gffcompare_bin) if gffcompare_bin else {}
    loci_extra = parse_gffcompare_loci_counts(out_dir / "cmp.stats")
    recovery = EVB2.compute_same_strand_recovery(ref_cds, pred_cds, chrom, clen, tile_cov=tile_cov, helixer_gff=helixer_gff)

    summ: Dict[str, Any] = {
        "arm_key": arm_key,
        "min_p_cds_same": min_p_cds_same,
        "n_tiles": len(tiles),
        "tile_status": dict(status_n),
        "tile_filter_stats": {
            "raw_valid_tiles": raw_valid_tiles,
            "all_filtered_tiles": all_filtered_tiles,
            "raw_gene_blocks": raw_gene_blocks,
            "kept_gene_blocks": kept_gene_blocks,
            "dropped_gene_blocks": dropped_gene_blocks,
            "valid_max_end_median": statistics.median(max_ends_valid) if max_ends_valid else 0,
        },
        "raw_candidates": len(all_cands),
        "n_pred_genes": n_genes,
        "gff3_integrity": integrity,
        "scores": scores,
        "gffcompare": gffcmp,
        "loci_counts": loci_extra,
        "recovery": recovery,
        "pred_cds_sha256": hashlib.sha256(pred_cds.read_bytes()).hexdigest(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    return summ, rec


def audit_filtered_removed_genes(
    base_cands: Sequence[S4.GeneCandidate],
    filt_cands: Sequence[S4.GeneCandidate],
    ref_cds_gff: Path,
    chrom: str,
    clen: int,
) -> Dict[str, Any]:
    """Classify reconciled genes removed or introduced by seg_logits filtering vs Ref same-strand CDS overlap."""
    ref_masks, _ = EVB2.load_cds_intervals_and_masks(ref_cds_gff, chrom, clen)
    base_map = {(c.chrom, c.strand, c.cds_sig): c for c in base_cands}
    filt_map = {(c.chrom, c.strand, c.cds_sig): c for c in filt_cands}

    removed_keys = [k for k in base_map if k not in filt_map]
    added_keys = [k for k in filt_map if k not in base_map]
    shared_keys = [k for k in base_map if k in filt_map]

    def _hits_ref(key: Tuple[str, str, Tuple[Tuple[int, int], ...]]) -> bool:
        _, st, cds_sig = key
        m = ref_masks.get(st)
        if m is None:
            return False
        return any(m[a:b].any() for a, b in cds_sig)

    rem_hit = sum(1 for k in removed_keys if _hits_ref(k))
    rem_non = len(removed_keys) - rem_hit
    add_hit = sum(1 for k in added_keys if _hits_ref(k))
    add_non = len(added_keys) - add_hit

    return {
        "n_base_genes": len(base_map),
        "n_filt_genes": len(filt_map),
        "n_identical_cds_sig": len(shared_keys),
        "n_removed": len(removed_keys),
        "removed_ref_overlap_tp": rem_hit,
        "removed_nonref_fp": rem_non,
        "n_added_or_modified": len(added_keys),
        "added_ref_overlap_tp": add_hit,
        "added_nonref_fp": add_non,
    }


def extract_expected_metrics(summary_path: Path, arm_key: str) -> Tuple[int, Dict[str, Any]]:
    """Read expected gene count and metric dict from Chr4 arm summary.json or whole_genome_summary.json."""
    obj = json.loads(summary_path.read_text())
    if "n_pred_genes" in obj and "scores" in obj and "cds_bp_f1" in obj["scores"]:
        return int(obj["n_pred_genes"]), obj["scores"]
    if arm_key == "ev_base" and "reconciled_genes_ev" in obj and "transgenic_v2_ev" in obj.get("scores", {}):
        return int(obj["reconciled_genes_ev"]), obj["scores"]["transgenic_v2_ev"]
    if arm_key == "dn_base" and "reconciled_genes" in obj and "transgenic_v2" in obj.get("scores", {}):
        return int(obj["reconciled_genes"]), obj["scores"]["transgenic_v2"]
    raise ValueError(f"Unrecognized expected summary schema at {summary_path} for arm={arm_key}")


def verify_unfiltered_parity(arm_key: str, summ_zero: Dict[str, Any], expected_summary: Path, tol: float = 1e-12) -> None:
    """Fail fast if min_p_cds_same=0.0 does not reproduce the existing Chr4 summary exactly."""
    exp_genes, exp_scores = extract_expected_metrics(expected_summary, arm_key)
    got_genes = int(summ_zero["n_pred_genes"])
    if got_genes != exp_genes:
        raise RuntimeError(f"Parity mismatch for {arm_key}: n_pred_genes={got_genes} vs expected={exp_genes}")
    for mk in ("cds_bp_f1", "boundary_f1", "interval_f1", "cds_tx_exact", "intron_chain_exact"):
        gv_raw, ev_raw = summ_zero["scores"].get(mk), exp_scores.get(mk)
        if gv_raw is None or ev_raw is None:
            raise RuntimeError(f"Parity mismatch for {arm_key} {mk}: non-numeric metric got={gv_raw} vs expected={ev_raw}")
        gv, ev = float(gv_raw), float(ev_raw)
        if not (math.isfinite(gv) and math.isfinite(ev)) or abs(gv - ev) > tol:
            raise RuntimeError(f"Parity mismatch for {arm_key} {mk}: got={gv!r} vs expected={ev!r}")
    print(
        f"PARITY_OK {arm_key}: n_genes={got_genes} cds_bp_f1={summ_zero['scores']['cds_bp_f1']:.6f} vs {expected_summary.name}",
        flush=True,
    )


def format_comparison_markdown(results: Dict[str, Dict[str, Any]], audits: Dict[str, Dict[str, Any]], mode_label: str = "Evidence-ON") -> str:
    """Render concise Markdown comparison table across baseline and seg_logits>=0.50 Chr4 runs."""
    lines = [
        f"# Chr4 Whole-Genome {mode_label} + Holdout-Frozen `seg_logits >= 0.50` Filter Results",
        "",
        "Frozen threshold applied BEFORE cross-tile `reconcile_whole_genome_candidates`: `min_p_cds_same = 0.50`.",
        "",
        "| Arm | Threshold | Genes | `cds_bp_f1` | `bf1` | `iv_f1` | `tx_f1` | `ic_f1` | Base `Sn / Sp` | Exon `Sn / Sp` | Missed (`4,122`) | Novel (`gffcmp`) | Ref Hits (`4,128`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|",
    ]
    for label, summ in results.items():
        sc = summ["scores"]
        lv = summ.get("gffcompare", {}).get("levels", {})
        bs = lv.get("base", {})
        ex = lv.get("exon", {})
        lc = summ.get("loci_counts", {})
        rc = summ["recovery"]
        base_str = f"{bs.get('sn', 0):.1f} / {bs.get('sp', 0):.1f}" if bs else "—"
        exon_str = f"{ex.get('sn', 0):.1f} / {ex.get('sp', 0):.1f}" if ex else "—"
        miss_str = f"{lc['missed_loci']}" if "missed_loci" in lc else "—"
        nov_str = f"{lc['novel_loci']}/{lc['novel_loci_total']}" if "novel_loci" in lc else "—"
        lines.append(
            f"| `{label}` | `{summ['min_p_cds_same']:.2f}` | `{summ['n_pred_genes']:,}` | "
            f"`{sc['cds_bp_f1']:.4f}` | `{sc['boundary_f1']:.4f}` | `{sc['interval_f1']:.4f}` | "
            f"`{sc['cds_tx_exact']:.4f}` | `{sc['intron_chain_exact']:.4f}` | "
            f"`{base_str}` | `{exon_str}` | `{miss_str}` | `{nov_str}` | "
            f"`{rc['ref_genes_cds_ov1bp_hit']:,}` (`{100.0 * rc['ref_gene_recovery_rate']:.2f}%`) |"
        )
    if audits:
        lines.extend(["", "## Filtered Gene Audit (`0.00 -> 0.50`)", ""])
        for arm_key, au in audits.items():
            lines.append(
                f"- **`{arm_key}`:** `{au['n_base_genes']} -> {au['n_filt_genes']}` reconciled genes "
                f"(identical `{au['n_identical_cds_sig']}`, removed `{au['n_removed']}` = "
                f"**`{au['removed_nonref_fp']}` non-Ref FP** + `{au['removed_ref_overlap_tp']}` Ref-overlapping; "
                f"unmasked/modified `{au['n_added_or_modified']}` = `{au['added_ref_overlap_tp']}` Ref-hit + `{au['added_nonref_fp']}` non-Ref)"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step3_biptr_v2_20261202/best_valid.pt")
    ap.add_argument("--base-v2-ckpt", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step25_gate_20261202/runs_v2/step25v2_best_dev.pt")
    ap.add_argument("--e22-safetensors", default="/home/pgl/scratch1/wyim/wp5_decode/a2/ckpt_e22/B6/epoch_22/model.safetensors")
    ap.add_argument("--config", default="/home/wyim/wp5/src_40c96b8/configs/b6_400m_win_v3.json")
    ap.add_argument("--repo-dir", default="/home/wyim/wp5/src_40c96b8")
    ap.add_argument("--v2s-dir", default=str(V2S_DIR))
    ap.add_argument("--step25-scripts-dir", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step25_gate_20261202/scripts")
    ap.add_argument("--fasta", default="/home/pgl/scratch1/wyim/transgenic_data/genomes_src/genomes/Athaliana_167_TAIR10.fa")
    ap.add_argument("--ref-gff3", default="/home/pgl/scratch1/wyim/transgenic_data/genomes_src/genomes/Athaliana_167_TAIR10.gene.clean.gff3")
    ap.add_argument("--genome-ev", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step4_eval_bundles/ath_chr4_ev.npz")
    ap.add_argument("--helixer-gff3", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step4_step3_v2_20261204/whole_genome/helixer_subset.cds_only.gff3")
    ap.add_argument("--mode", choices=("ev", "denovo"), default="ev")
    ap.add_argument("--b2-tiles", default="/home/pgl/scratch1/wyim/wp5_decode/a2/dev_rc_seggate_20261205/out/chr4_ev_b2/tiles.jsonl")
    ap.add_argument("--b2-expected-summary", default="/home/pgl/scratch1/wyim/wp5_decode/a2/dev_rc_seggate_20261205/out/chr4_ev_b2/summary.json")
    ap.add_argument("--base-tiles", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step4_step3_v2_20261204/whole_genome/tiles_progress.jsonl")
    ap.add_argument("--base-expected-summary", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step4_step3_v2_20261204/whole_genome/whole_genome_summary.json")
    ap.add_argument("--dn-b2-tiles", default="/home/pgl/scratch1/wyim/wp5_decode/a2/wg_recall_fix_20261205/arms/C4_B2_fixed_eos05_fb/whole_genome/tiles.jsonl")
    ap.add_argument("--dn-b2-expected-summary", default="/home/pgl/scratch1/wyim/wp5_decode/a2/wg_recall_fix_20261205/arms/C4_B2_fixed_eos05_fb/whole_genome/summary.json")
    ap.add_argument("--dn-d2-tiles", default="/home/pgl/scratch1/wyim/wp5_decode/a2/wg_recall_fix_20261205/arms/C4_D2_adapt_eos05_fb/whole_genome/tiles.jsonl")
    ap.add_argument("--dn-d2-expected-summary", default="/home/pgl/scratch1/wyim/wp5_decode/a2/wg_recall_fix_20261205/arms/C4_D2_adapt_eos05_fb/whole_genome/summary.json")
    ap.add_argument("--chrom", default="Chr4")
    ap.add_argument("--tile-len", type=int, default=61440)
    ap.add_argument("--stride", type=int, default=30720)
    ap.add_argument("--edge-margin", type=int, default=1000)
    ap.add_argument("--frozen-thr", type=float, default=0.50)
    ap.add_argument("--overwrite-cache", action="store_true")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seq = S4.read_fasta(Path(args.fasta), chroms=[args.chrom])[args.chrom]
    clen = len(seq)
    fixed_tiles = S4.plan_tiles({args.chrom: clen}, tile_len=args.tile_len, stride=args.stride)
    is_denovo = (args.mode == "denovo")
    if not is_denovo:
        arms_tiles = load_tile_arms(
            Path(args.b2_tiles) if args.b2_tiles else None,
            Path(args.base_tiles) if args.base_tiles else None,
        )
        tiles_by_arm = {k: fixed_tiles for k in arms_tiles}
        expected_map = {
            "ev_b2": Path(args.b2_expected_summary) if args.b2_expected_summary else None,
            "ev_base": Path(args.base_expected_summary) if args.base_expected_summary else None,
        }
        mode_label = "Evidence-ON"
    else:
        arms_tiles, tiles_by_arm = load_denovo_arms(
            args.chrom, clen, args.tile_len, fixed_tiles,
            Path(args.base_tiles) if args.base_tiles else None,
            Path(args.dn_b2_tiles) if args.dn_b2_tiles else None,
            Path(args.dn_d2_tiles) if args.dn_d2_tiles else None,
        )
        expected_map = {
            "dn_base": Path(args.base_expected_summary) if args.base_expected_summary else None,
            "dn_b2": Path(args.dn_b2_expected_summary) if args.dn_b2_expected_summary else None,
            "dn_d2": Path(args.dn_d2_expected_summary) if args.dn_d2_expected_summary else None,
        }
        mode_label = "De Novo"

    if not arms_tiles:
        raise RuntimeError("No input tile JSONLs found.")

    scored_by_arm = score_arms_encoder_only(args, seq, arms_tiles, tiles_by_arm, is_denovo, out_dir)
    ref_cds = S4.filter_and_normalize_ref_gff3(Path(args.ref_gff3), out_dir / "ref.cds_only.gff3", chroms=[args.chrom], cds_only=True)
    ref_sha = hashlib.sha256(ref_cds.read_bytes()).hexdigest()
    hel_p = Path(args.helixer_gff3) if args.helixer_gff3 and Path(args.helixer_gff3).is_file() else None
    gffcmp_bin = S4.find_gffcompare()

    results: Dict[str, Dict[str, Any]] = {}
    audits: Dict[str, Dict[str, Any]] = {}

    for arm_key in sorted(arms_tiles):
        arm_tiles = tiles_by_arm[arm_key]
        arm_scored = scored_by_arm[arm_key]
        summ0, cands0 = filter_and_reconcile_arm(
            arm_scored, arm_tiles, args.chrom, clen, arm_key, 0.0, args.edge_margin,
            ref_cds, hel_p, gffcmp_bin, out_dir / f"{arm_key}_thr000", f"tg_{arm_key}",
        )
        exp_p = expected_map.get(arm_key)
        if exp_p and exp_p.is_file():
            verify_unfiltered_parity(arm_key, summ0, exp_p)
        results[f"{arm_key}_raw"] = summ0

        summ_f, cands_f = filter_and_reconcile_arm(
            arm_scored, arm_tiles, args.chrom, clen, arm_key, args.frozen_thr, args.edge_margin,
            ref_cds, hel_p, gffcmp_bin, out_dir / f"{arm_key}_seg050", f"tg_{arm_key}_seg050",
        )
        for tag, sm in ((f"{arm_key}_raw", summ0), (f"{arm_key}_seg050", summ_f)):
            bad_int = {k: v for k, v in sm["gff3_integrity"].items() if k.startswith(("dup_", "bad_")) and v != 0}
            if bad_int:
                raise RuntimeError(f"GFF3 integrity failure on {tag}: {bad_int}")
        results[f"{arm_key}_seg050"] = summ_f
        audits[arm_key] = audit_filtered_removed_genes(cands0, cands_f, ref_cds, args.chrom, clen)

    summary_bundle = {"mode": args.mode, "ref_cds_sha256": ref_sha, "frozen_thr": args.frozen_thr, "results": results, "audits": audits}
    (out_dir / "chr4_seggate_summary.json").write_text(json.dumps(summary_bundle, indent=1) + "\n")
    md = format_comparison_markdown(results, audits, mode_label=mode_label)
    (out_dir / "chr4_seggate_summary.md").write_text(md)
    print(md, flush=True)
    print("CHR4_SEGGATE_DONE", json.dumps({"mode": args.mode, "ref_cds_sha256": ref_sha, "arms": list(results.keys())}), flush=True)


if __name__ == "__main__":
    main()
