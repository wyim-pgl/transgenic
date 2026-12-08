"""Evaluate Evidence-ON fixed-tile Chr4 whole-genome decoding with optional EOS>=0.5 gate + fallback.

Validates ungated EV parity on initial tiles against an existing reference tiles_progress.jsonl
before running the full chromosome with EOS gating enabled. Does not mutate wg_recall_fix_20261205
or frozen step4_* modules.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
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

ANY_FEAT_RE = re.compile(r"(\d+)\|\w+?\|(\d+)\|[+-]")


def load_cds_intervals_and_masks(gff_path: Path, chrom: str, clen: int):
    masks = {"+": np.zeros(clen, dtype=bool), "-": np.zeros(clen, dtype=bool)}
    mrna2gene: Dict[str, str] = {}
    gene_cds: Dict[Tuple[str, str], List[Tuple[int, int]]] = collections.defaultdict(list)
    with open(gff_path) as fh:
        for ln in fh:
            if not ln or ln.startswith("#"):
                continue
            c = ln.rstrip("\n").split("\t")
            if len(c) != 9 or c[0] != chrom:
                continue
            at = dict(p.split("=", 1) for p in c[8].split(";") if "=" in p)
            if c[2] == "mRNA" and "ID" in at and "Parent" in at:
                mrna2gene[at["ID"]] = at["Parent"]
            elif c[2] == "CDS" and c[6] in masks:
                a, b = int(c[3]) - 1, int(c[4])
                masks[c[6]][a:b] = True
                gid = mrna2gene.get(at.get("Parent", ""), at.get("Parent", f"{a}:{b}"))
                gene_cds[(c[6], gid)].append((a, b))
    merged = {}
    for k, ivs in gene_cds.items():
        ivs.sort()
        mg: List[List[int]] = []
        for a, b in ivs:
            if not mg or a > mg[-1][1]:
                mg.append([a, b])
            else:
                mg[-1][1] = max(mg[-1][1], b)
        merged[k] = [(a, b) for a, b in mg]
    return masks, merged


def compute_same_strand_recovery(
    ref_gff: Path,
    pred_gff: Path,
    chrom: str,
    clen: int,
    tile_cov: Optional[np.ndarray] = None,
    helixer_gff: Optional[Path] = None,
) -> Dict[str, Any]:
    ref_m, ref_g = load_cds_intervals_and_masks(ref_gff, chrom, clen)
    pred_m, _ = load_cds_intervals_and_masks(pred_gff, chrom, clen)

    hit = 0
    for (st, _gid), ivs in ref_g.items():
        if any(pred_m[st][a:b].any() for a, b in ivs):
            hit += 1
    out: Dict[str, Any] = {
        "n_ref_genes_with_cds": len(ref_g),
        "ref_genes_cds_ov1bp_hit": hit,
        "ref_genes_cds_ov1bp_miss": len(ref_g) - hit,
        "ref_gene_recovery_rate": round(hit / max(1, len(ref_g)), 4),
    }
    if tile_cov is not None and tile_cov.any():
        ref_cov_bp = sum(int((ref_m[s] & tile_cov).sum()) for s in ("+", "-"))
        pred_cov_tp = sum(int((ref_m[s] & pred_m[s] & tile_cov).sum()) for s in ("+", "-"))
        out["covered_prefix_frac"] = round(float(tile_cov.sum()) / float(clen), 4)
        out["covered_prefix_ref_cds_bp"] = ref_cov_bp
        out["covered_prefix_same_strand_cds_recall"] = round(pred_cov_tp / max(1, ref_cov_bp), 4)
        if helixer_gff is not None and helixer_gff.is_file():
            hel_m, _ = load_cds_intervals_and_masks(helixer_gff, chrom, clen)
            hel_cov_tp = sum(int((ref_m[s] & hel_m[s] & tile_cov).sum()) for s in ("+", "-"))
            out["covered_prefix_helixer_same_strand_cds_recall"] = round(hel_cov_tp / max(1, ref_cov_bp), 4)
    return out


def verify_ungated_ev_parity(
    model,
    seq: str,
    chrom: str,
    ev_lk: S4.EvidenceLookup,
    tiles: List[Dict[str, Any]],
    decode_cfg: S4.DecodeConfig,
    ctx: Dict[str, Any],
    max_length: int,
    ref_tiles_jsonl: Path,
    parity_n: int,
) -> None:
    if parity_n <= 0:
        return
    import step4_pipeline as P4  # noqa: E402

    orig_bd = S4.beam_decode_from_feats
    orig_val = S4.validate_and_refine_ids
    ungated_bd, passthrough_val, _ = EGF.make_gated_decode_hooks(orig_val, S4._inv_softplus, eos_min_prob=None)
    S4.beam_decode_from_feats = ungated_bd
    S4.validate_and_refine_ids = passthrough_val
    try:
        ref_rows = {}
        with open(ref_tiles_jsonl) as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                ref_rows[int(r["tile_idx"])] = r
                if len(ref_rows) >= parity_n:
                    break
        for idx_t in range(min(parity_n, len(tiles))):
            t = tiles[idx_t]
            ws, we, ml = t["start0"], t["end0"], t["model_len"]
            ev_rn = ev_lk.resolve_tile_rn(idx_t, chrom, ws, we)
            use_rn = ev_rn if ev_rn is not None else -(idx_t + 1)
            res_ev = P4._infer_window_gsf(model, seq[ws:we], use_rn, ev_lk, decode_cfg, ctx, max_length, is_denovo=False, model_len=ml)
            exp = ref_rows[idx_t]["evidence_on"]
            if res_ev["status"] != exp["status"] or res_ev["gsf_v2s"] != exp["gsf_v2s"]:
                raise RuntimeError(
                    f"EV ungated parity mismatch on tile {idx_t}: "
                    f"got ({res_ev['status']}, len={len(res_ev['gsf_v2s'])}) vs exp ({exp['status']}, len={len(exp['gsf_v2s'])})"
                )
        print(f"EV_UNGATED_PARITY_PASS {min(parity_n, len(tiles))}/{min(parity_n, len(tiles))} tiles exact match", flush=True)
    finally:
        S4.beam_decode_from_feats = orig_bd
        S4.validate_and_refine_ids = orig_val


def main() -> None:
    import torch
    import step4_pipeline as P4  # noqa: E402

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step3_biptr_v2_20261202/best_valid.pt")
    ap.add_argument("--base-v2-ckpt", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step25_gate_20261202/runs_v2/step25v2_best_dev.pt")
    ap.add_argument("--e22-safetensors", default="/home/pgl/scratch1/wyim/wp5_decode/a2/ckpt_e22/B6/epoch_22/model.safetensors")
    ap.add_argument("--config", default="/home/wyim/wp5/src_40c96b8/configs/b6_400m_win_v3.json")
    ap.add_argument("--repo-dir", default="/home/wyim/wp5/src_40c96b8")
    ap.add_argument("--v2s-dir", default="/home/pgl/scratch1/wyim/wp5_decode/a2/boundary_refine_20261107/frozen_v2")
    ap.add_argument("--step25-scripts-dir", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step25_gate_20261202/scripts")
    ap.add_argument("--fasta", default="/home/pgl/scratch1/wyim/transgenic_data/genomes_src/genomes/Athaliana_167_TAIR10.fa")
    ap.add_argument("--ref-gff3", default="/home/pgl/scratch1/wyim/transgenic_data/genomes_src/genomes/Athaliana_167_TAIR10.gene.clean.gff3")
    ap.add_argument("--genome-ev", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step4_eval_bundles/ath_chr4_ev.npz")
    ap.add_argument("--helixer-gff3", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step4_step3_v2_20261204/whole_genome/helixer_subset.cds_only.gff3")
    ap.add_argument("--parity-ref-tiles", default="/home/pgl/scratch1/wyim/wp5_decode/a2/step4_step3_v2_20261204/whole_genome/tiles_progress.jsonl")
    ap.add_argument("--parity-n", type=int, default=3)
    ap.add_argument("--chrom", default="Chr4")
    ap.add_argument("--tile-len", type=int, default=61440)
    ap.add_argument("--stride", type=int, default=30720)
    ap.add_argument("--edge-margin", type=int, default=1000)
    ap.add_argument("--eos-min-prob", type=float, default=0.5)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-length", type=int, default=8193)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = S4.auto_detect_paths(args.repo_dir, args.v2s_dir, args.step25_scripts_dir)
    rb, er, v2, _, hooks = S4.load_v2s_toolkit(paths["v2s"])
    dev = torch.device(args.device)
    model, _, cfg = S4.load_step25_v2_model(
        Path(args.ckpt), paths["repo"], paths["step25_scripts"], dev,
        config_path=Path(args.config), e22_safetensors=Path(args.e22_safetensors), base_v2_ckpt=Path(args.base_v2_ckpt),
    )

    from transformers import AutoTokenizer
    from transgenic.datasets import b6_dataset
    from transgenic.model import constrained_decoding_txnum as cd_tx
    from transgenic.model.tokenization_transgenic import GFFTokenizer
    from transgenic.training import b6_runtime as rt
    from transgenic.utils import gsf_contract as gc, gsf_grammar_txnum as gg, gsf_txnum_normalize as norm_mod
    import step25_biptr_model as M1

    hf_home = os.environ.get("HF_HOME", "/home/wyim/lsativa_rerun/HFmodels")
    enc_tok = AutoTokenizer.from_pretrained(
        cfg["encoder_model"], cache_dir=hf_home, revision=os.environ.get("HYENA_REVISION", "0a629abf9c7f85b4ec9aa6a1aefa3adcf1907446"),
        trust_remote_code=True, local_files_only=True,
    )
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
        "gffcompare_bin": S4.find_gffcompare(),
    }

    dcfg = S4.DecodeConfig(num_beams=2, empty_prob_threshold=0.85, poe_scale=1.0, v2s_k=50, v2s_lam=0.05)
    seq = S4.read_fasta(Path(args.fasta), chroms=[args.chrom])[args.chrom]
    clen = len(seq)
    tiles = S4.plan_tiles({args.chrom: clen}, tile_len=args.tile_len, stride=args.stride)
    ev_lk = S4.EvidenceLookup(Path(args.genome_ev))

    try:
        if args.parity_n > 0 and Path(args.parity_ref_tiles).is_file():
            verify_ungated_ev_parity(
                model, seq, args.chrom, ev_lk, tiles, dcfg, ctx, args.max_length, Path(args.parity_ref_tiles), args.parity_n
            )

        eos_min = args.eos_min_prob if args.eos_min_prob > 0.0 else None
        orig_bd, orig_val = S4.beam_decode_from_feats, S4.validate_and_refine_ids
        gated_bd, val_fb, trace = EGF.make_gated_decode_hooks(orig_val, S4._inv_softplus, eos_min_prob=eos_min)
        S4.beam_decode_from_feats = gated_bd
        S4.validate_and_refine_ids = val_fb

        tiles_p = out_dir / "tiles.jsonl"
        meta_p = out_dir / "meta.json"
        meta = {
            "mode": "fixed_ev", "chrom": args.chrom, "tile_len": args.tile_len, "stride": args.stride,
            "edge_margin": args.edge_margin, "eos_min_prob": eos_min, "genome_ev": args.genome_ev,
            "decode_config": dcfg.__dict__,
        }
        done: Dict[int, Dict[str, Any]] = {}
        if meta_p.is_file() and tiles_p.is_file() and json.loads(meta_p.read_text()) == meta:
            for ln in open(tiles_p):
                if ln.strip():
                    try:
                        r = json.loads(ln)
                        done[int(r["tile_idx"])] = r
                    except json.JSONDecodeError:
                        break
        if not done:
            meta_p.write_text(json.dumps(meta, indent=1) + "\n")
            open_mode = "w"
        else:
            print(f"Resuming Chr4 EV from {len(done)}/{len(tiles)} tiles", flush=True)
            open_mode = "a"

        all_cands: List[S4.GeneCandidate] = []
        status_n: collections.Counter = collections.Counter()
        tile_cov = np.zeros(clen, dtype=bool)
        t0 = time.time()

        with open(tiles_p, open_mode) as tf:
            for idx_t, tinfo in enumerate(tiles):
                ws, we, ml = tinfo["start0"], tinfo["end0"], tinfo["model_len"]
                if idx_t in done:
                    row = done[idx_t]
                else:
                    t1 = time.time()
                    ev_rn = ev_lk.resolve_tile_rn(idx_t, args.chrom, ws, we)
                    use_rn = ev_rn if ev_rn is not None else -(idx_t + 1)
                    res = P4._infer_window_gsf(
                        model, seq[ws:we], use_rn, ev_lk, dcfg, ctx, args.max_length, is_denovo=False, model_len=ml
                    )
                    gsf = res["gsf_v2s"] if res["status"] == "non-empty-valid" else ""
                    ends = [int(b) for _, b in ANY_FEAT_RE.findall(gsf)]
                    row = {
                        "tile_idx": idx_t, "ws": ws, "we": we, "ev_rn": use_rn, "status": res["status"],
                        "max_end": max(ends) if ends else 0, "sec": round(time.time() - t1, 1),
                        "dec": trace.to_dict(), "gsf_v2s": res["gsf_v2s"],
                    }
                    tf.write(json.dumps(row) + "\n")
                    tf.flush()

                status_n[row["status"]] += 1
                if row["max_end"] > 0:
                    tile_cov[ws : ws + int(row["max_end"])] = True
                if row["status"] == "non-empty-valid":
                    all_cands.extend(
                        S4.extract_tile_gene_candidates(
                            row["gsf_v2s"], args.chrom, ws, we, clen, rb,
                            is_leftmost=tinfo["is_leftmost"], is_rightmost=tinfo["is_rightmost"],
                            edge_margin=args.edge_margin, source_tile=idx_t,
                        )
                    )
                if (idx_t + 1) % 20 == 0 or idx_t + 1 == len(tiles):
                    torch.cuda.empty_cache()
                    print(f"  [tile {idx_t+1}/{len(tiles)} ws={ws} t={time.time()-t0:.0f}s cands={len(all_cands)}]", flush=True)
        S4.beam_decode_from_feats = orig_bd
        S4.validate_and_refine_ids = orig_val
    finally:
        ev_lk.close()

    rec = S4.reconcile_whole_genome_candidates(all_cands, prune_edge_fragments=True)
    pred_full = out_dir / "pred.full.gff3"
    pred_cds = out_dir / "pred.cds_only.gff3"
    n_genes = S4.write_candidates_gff3(rec, pred_full, source="tg_ev_b2", cds_only=False)
    S4.write_candidates_gff3(rec, pred_cds, source="tg_ev_b2", cds_only=True)
    ref_cds = S4.filter_and_normalize_ref_gff3(Path(args.ref_gff3), out_dir / "ref.cds_only.gff3", chroms=[args.chrom], cds_only=True)
    scores = S4.score_whole_genome_cds(ref_cds, pred_cds, chroms=[args.chrom])
    gffcmp = S4.run_gffcompare(ref_cds, pred_cds, out_dir / "cmp", ctx["gffcompare_bin"]) if ctx["gffcompare_bin"] else {}
    h_p = Path(args.helixer_gff3) if args.helixer_gff3 else None
    recovery = compute_same_strand_recovery(ref_cds, pred_cds, args.chrom, clen, tile_cov=tile_cov, helixer_gff=h_p)
    summ = {
        "meta": meta, "n_tiles": len(tiles), "status": dict(status_n),
        "elapsed_sec": round(time.time() - t0, 1), "n_pred_genes": n_genes,
        "raw_candidates": len(all_cands), "scores": scores, "gffcompare": gffcmp, "recovery": recovery,
    }
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print("CHR4_EV_B2_DONE", json.dumps({"n_pred_genes": n_genes, "scores": scores, "recovery": recovery}), flush=True)


if __name__ == "__main__":
    main()
