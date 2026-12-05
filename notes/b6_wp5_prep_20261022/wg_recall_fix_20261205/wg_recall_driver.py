#!/usr/bin/env python3
"""Whole-genome tiling experiments for the Chr4 recall problem (2026-12-05). No training, de novo only.

Reuses step4_pipeline.main() for model/runtime setup and replaces its whole-genome stage. step4_* files are not
modified. Environment:
  S4_DIR            directory holding step4_core.py / step4_pipeline.py
  WG_REGION         "start0:end0" on the single chromosome given by --genome-chroms
  WG_MODE           fixed | adaptive   (adaptive: after an early stop, the next tile starts at the last predicted gene)
  WG_EOS_MIN_PROB   optional float; </s> is accepted only when its renormalised probability is at least this
  WG_BACK, WG_MIN_STEP   adaptive parameters (default 1500, 3072)
Tile length, stride and edge margin come from the step4_pipeline command line.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.environ["S4_DIR"])
import step4_core as S4  # noqa: E402
import step4_pipeline as P  # noqa: E402

EOS_MIN = float(os.environ["WG_EOS_MIN_PROB"]) if os.environ.get("WG_EOS_MIN_PROB") else None
LAST = {}
ALL_FIN = []  # </s> candidates rejected by the gate in the current decode: (normalised score, ids, p_eos)
ALT_IDS = []  # shorter gate-rejected endings, longest first, tried when the gated result does not validate
OK_STATUS = ("non-empty-valid", "empty")


def validate_with_fallback(orig):
    """Gate can push the decoder past its last sound gene into a grammar dead end. Then fall back to the longest
    gate-rejected ending that validates (the ungated decoder would have taken one of these)."""
    def wrapped(seq_ids, *a, **k):
        res = orig(seq_ids, *a, **k)
        if res["status"] in OK_STATUS or not ALT_IDS:
            return res
        for i, ids in enumerate(list(ALT_IDS)):
            alt = orig(ids, *a, **k)
            if alt["status"] in OK_STATUS:
                LAST.update(fallback=i + 1, fallback_len=len(ids), first_status=res["status"])
                return alt
        LAST.update(fallback=0, first_status=res["status"])
        return res
    return wrapped


@torch.no_grad()
def beam_decode(model, feats, logits_processor, num_beams=2, max_length=8193, eos_token_id=2, empty_token_id=3,
                use_cache=True, empty_prob_threshold=None, poe_scale=1.0):
    """step4_core.beam_decode_from_feats with two additions: optional </s> gate (EOS_MIN) and termination statistics.
    With EOS_MIN unset the returned ids are the same as the original."""
    LAST.clear()
    ALL_FIN.clear()
    ALT_IDS.clear()
    first_t = next(iter(feats.values()))
    dev = first_t.device
    orig_beta = model.beta_poe.data.clone()
    try:
        if poe_scale != 1.0:
            model.beta_poe.data.copy_(S4._inv_softplus(model.w_poe.data * float(poe_scale)))
        feats_beam = {k: v.expand(num_beams, *v.shape[1:]) for k, v in feats.items()}
        sequences = torch.full((num_beams, 1), eos_token_id, dtype=torch.long, device=dev)
        beam_scores = torch.zeros((num_beams,), dtype=torch.float32, device=dev)
        if num_beams > 1:
            beam_scores[1:] = -1e9
        past_kv = None
        V = model.vocab_size
        finished = []  # (normalised score, hyp, p_eos)
        n_gated = 0
        for _ in range(max_length - 1):
            feats_cur = {k: v[: sequences.shape[0]] for k, v in feats_beam.items()}
            next_logits, past_kv = model.forward_decode_step(
                sequences, feats_cur, past_key_values=past_kv if use_cache else None, use_cache=use_cache)
            next_scores = F.log_softmax(next_logits, dim=-1)
            next_scores = logits_processor(sequences, next_scores)
            if empty_prob_threshold is not None and sequences.shape[1] == 2:
                p_emp = float(torch.softmax(next_scores[0].float(), dim=-1)[empty_token_id].item())
                if p_emp >= empty_prob_threshold:
                    LAST.update(empty=True)
                    return sequences[0].tolist() + [empty_token_id, eos_token_id]
                next_scores = next_scores.clone()
                next_scores[:, empty_token_id] = float("-inf")
            p_eos_beam = torch.softmax(next_scores.float(), dim=-1)[:, eos_token_id].tolist()
            cand_scores = (next_scores + beam_scores[:, None]).view(-1)
            topk_scores, topk_idx = torch.topk(cand_scores, k=2 * num_beams, dim=-1)
            next_seqs, next_b_scores, reorder_idx = [], [], []
            for sc, flat_id in zip(topk_scores.tolist(), topk_idx.tolist()):
                if not math.isfinite(sc):
                    break
                b_i, tok_id = flat_id // V, flat_id % V
                if tok_id == eos_token_id:
                    pe = p_eos_beam[b_i]
                    hyp = sequences[b_i].tolist() + [eos_token_id]
                    if EOS_MIN is not None and pe < EOS_MIN:
                        n_gated += 1
                        ALL_FIN.append((sc / float(len(hyp)), hyp, pe))
                        continue
                    finished.append((sc / float(len(hyp)), hyp, pe))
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
            if len(finished) >= num_beams:
                worst_fin = sorted((f[0] for f in finished), reverse=True)[:num_beams][-1]
                if float(beam_scores[0]) / float(max_length) <= worst_fin:
                    break
        if finished:
            best = max(finished, key=lambda x: x[0])
            alts = sorted((f[1] for f in ALL_FIN if len(f[1]) < len(best[1])), key=len, reverse=True)
            ALT_IDS[:] = alts[:6]
            LAST.update(n_fin=len(finished), len=len(best[1]), p_eos=round(best[2], 4),
                        max_fin_len=max(len(f[1]) for f in finished), n_gated=n_gated,
                        min_p_eos=round(min(f[2] for f in finished), 4))
            return best[1]
        ALT_IDS[:] = sorted((f[1] for f in ALL_FIN), key=len, reverse=True)[:6]
        LAST.update(n_fin=0, len=int(sequences.shape[1]), n_gated=n_gated)
        return sequences[0].tolist() + [eos_token_id]
    finally:
        model.beta_poe.data.copy_(orig_beta)


def next_advance(mode, status, cands, ws, stride, edge_margin, back, min_step):
    """Bases to move the tile start. fixed: always stride. adaptive: after an early stop restart at the last gene."""
    if mode != "adaptive":
        return stride
    if status == "non-empty-valid" and cands:
        last = max(cands, key=lambda c: c.end0)
        me, ls = last.end0 - ws, last.start0 - ws
        if me >= stride + edge_margin:
            return stride
        adv = ls - back if ls - back >= min_step else max(min_step, me)
        return min(adv, stride)
    if status in ("empty",):
        return stride
    return max(min_step, stride // 2)  # grammar dead end, truncation, error: overlap the neighbours more


def region_ref_gff(ref_gff3, out, chrom, rs, re_):
    """Keep reference genes lying fully inside [rs, re_) with their children."""
    root, keep = {}, set()
    lines = []
    for ln in open(ref_gff3):
        c = ln.rstrip("\n").split("\t")
        if len(c) != 9 or c[0] != chrom:
            continue
        at = dict(p.split("=", 1) for p in c[8].split(";") if "=" in p)
        lines.append((c, at, ln))
        if c[2] == "gene" and "ID" in at:
            root[at["ID"]] = at["ID"]
            if int(c[3]) - 1 >= rs and int(c[4]) <= re_:
                keep.add(at["ID"])
    for c, at, _ in lines:
        if c[2] != "gene" and "ID" in at and at.get("Parent", "").split(",")[0] in root:
            root[at["ID"]] = root[at["Parent"].split(",")[0]]
    with open(out, "w") as fo:
        fo.write("##gff-version 3\n")
        for c, at, ln in lines:
            rid = root.get(at.get("ID", ""), None) if c[2] == "gene" else root.get(at.get("Parent", "").split(",")[0])
            if rid in keep:
                fo.write(ln)
    return len(keep)


def cds_mask(path, chrom, clen):
    m = np.zeros(clen, bool)
    for ln in open(path):
        c = ln.split("\t")
        if len(c) == 9 and c[0] == chrom and c[2] == "CDS":
            m[int(c[3]) - 1:int(c[4])] = True
    return m


def eval_wg(model, fasta_path, decode_cfg, runtime_ctx, max_length, out_dir, chroms=None, tile_len=61440,
            stride=30720, edge_margin=1000, ref_gff3=None, **_unused):
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = os.environ.get("WG_MODE", "fixed")
    back, min_step = int(os.environ.get("WG_BACK", 1500)), int(os.environ.get("WG_MIN_STEP", 3072))
    ch = chroms[0]
    seq = S4.read_fasta(fasta_path, chroms=[ch])[ch]
    clen = len(seq)
    rs, re_ = (int(x) for x in os.environ["WG_REGION"].split(":"))
    re_ = min(re_, clen)
    rb = runtime_ctx["rb"]
    meta = dict(mode=mode, eos_min_prob=EOS_MIN, back=back, min_step=min_step, tile_len=tile_len, stride=stride,
                edge_margin=edge_margin, region=[rs, re_], chrom=ch, decode_config=decode_cfg.__dict__)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    all_c, status_n, t0, pos, idx = [], {}, time.time(), rs, 0
    with open(out_dir / "tiles.jsonl", "w") as tf:
        while True:
            ws = min(pos, re_ - tile_len)
            we = ws + tile_len
            t1 = time.time()
            res = P._infer_window_gsf(model, seq[ws:we], -(idx + 1), None, decode_cfg, runtime_ctx, max_length,
                                      is_denovo=True, model_len=tile_len)
            st = res["status"]
            status_n[st] = status_n.get(st, 0) + 1
            tc = []
            if st == "non-empty-valid":
                tc = S4.extract_tile_gene_candidates(res["gsf_v2s"], ch, ws, we, clen, rb, is_leftmost=(ws == rs),
                                                     is_rightmost=(we >= re_), edge_margin=edge_margin, source_tile=idx)
            all_c.extend(tc)
            adv = next_advance(mode, st, tc, ws, stride, edge_margin, back, min_step)
            tf.write(json.dumps(dict(tile_idx=idx, ws=ws, status=st, n_genes=len(tc),
                                     max_end=(max(c.end0 for c in tc) - ws) if tc else 0, adv=adv,
                                     sec=round(time.time() - t1, 1), dec=dict(LAST), gsf_v2s=res["gsf_v2s"])) + "\n")
            tf.flush()
            if (idx + 1) % 10 == 0:
                torch.cuda.empty_cache()
                print(f"  [tile {idx+1} ws={ws} t={time.time()-t0:.0f}s cands={len(all_c)}]", flush=True)
            if we >= re_:
                break
            pos, idx = ws + adv, idx + 1
    rec = S4.reconcile_whole_genome_candidates(all_c, prune_edge_fragments=True)
    rec = [g for g in rec if g.start0 >= rs and g.end0 <= re_]
    pred = out_dir / "pred.cds_only.gff3"
    n_genes = S4.write_candidates_gff3(rec, pred, source="tg", cds_only=True)
    refp = out_dir / "ref_region.gff3"
    n_ref = region_ref_gff(ref_gff3, refp, ch, rs, re_)
    refc = S4.filter_and_normalize_ref_gff3(refp, out_dir / "ref_region.cds_only.gff3", chroms=[ch], cds_only=True)
    sc = S4.score_whole_genome_cds(refc, pred, chroms=[ch])
    rm, pm = cds_mask(refc, ch, clen), cds_mask(pred, ch, clen)
    tp = int((rm & pm).sum())
    summ = dict(meta=meta, n_tiles=idx + 1, status=status_n, elapsed_sec=round(time.time() - t0, 1), n_ref_genes=n_ref,
                n_pred_genes=n_genes, raw_candidates=len(all_c), scores=sc,
                cds_bp_sn=round(tp / max(1, int(rm.sum())), 4), cds_bp_sp=round(tp / max(1, int(pm.sum())), 4))
    gb = runtime_ctx.get("gffcompare_bin")
    if gb:
        summ["gffcompare"] = S4.run_gffcompare(refc, pred, out_dir / "cmp", gb)
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print("WG_RECALL_ARM_DONE", json.dumps({k: summ[k] for k in ("n_tiles", "status", "cds_bp_sn", "cds_bp_sp", "scores")}), flush=True)
    return summ


if __name__ == "__main__":
    S4.beam_decode_from_feats = beam_decode
    S4.validate_and_refine_ids = validate_with_fallback(S4.validate_and_refine_ids)
    P.eval_whole_genome = eval_wg
    P.format_markdown_report = lambda m: "see whole_genome/summary.json\n"
    P.main()
