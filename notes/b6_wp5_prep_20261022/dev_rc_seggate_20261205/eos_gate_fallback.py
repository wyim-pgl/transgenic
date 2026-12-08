"""Reusable early-EOS probability gate and longest-valid fallback for Step 4 / B6 decoding.

Keeps per-decode telemetry (initial_p_eos vs accepted_p_eos) encapsulated in a per-call
DecodeTrace object so fallback statistics never attribute a dead-end p_eos=1.0 to an
accepted fallback sequence.
"""
from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    import torch

OK_STATUSES = ("non-empty-valid", "empty")


@dataclasses.dataclass
class DecodeTrace:
    """Per-call telemetry captured across beam search and GSF validation."""

    n_fin: int = 0
    length: int = 0
    initial_p_eos: Optional[float] = None
    accepted_p_eos: Optional[float] = None
    max_fin_len: int = 0
    n_gated: int = 0
    min_p_eos: Optional[float] = None
    empty: bool = False
    fallback: int = 0
    fallback_len: Optional[int] = None
    first_status: Optional[str] = None

    def reset(self) -> None:
        self.n_fin = 0
        self.length = 0
        self.initial_p_eos = None
        self.accepted_p_eos = None
        self.max_fin_len = 0
        self.n_gated = 0
        self.min_p_eos = None
        self.empty = False
        self.fallback = 0
        self.fallback_len = None
        self.first_status = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            k: v
            for k, v in dataclasses.asdict(self).items()
            if v is not None and v is not False and (k != "fallback" or v > 0 or self.first_status is not None)
        }


def make_gated_decode_hooks(
    orig_validate: Callable[..., Dict[str, Any]],
    inv_softplus_fn: Callable[[torch.Tensor], torch.Tensor],
    eos_min_prob: Optional[float] = None,
    max_alts: int = 6,
) -> Tuple[Callable[..., List[int]], Callable[..., Dict[str, Any]], DecodeTrace]:
    """Build paired (beam_decode_fn, validate_fn, trace) with optional EOS gate + fallback."""
    import torch
    import torch.nn.functional as F

    trace = DecodeTrace()
    alt_entries: List[Tuple[List[int], float]] = []
    gate = float(eos_min_prob) if (eos_min_prob is not None and float(eos_min_prob) > 0.0) else None

    @torch.no_grad()
    def gated_beam_decode(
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
        trace.reset()
        alt_entries.clear()
        first_t = next(iter(feats.values()))
        dev = first_t.device
        orig_beta = model.beta_poe.data.clone()
        try:
            if poe_scale != 1.0:
                model.beta_poe.data.copy_(inv_softplus_fn(model.w_poe.data * float(poe_scale)))
            feats_beam = {k: v.expand(num_beams, *v.shape[1:]) for k, v in feats.items()}
            sequences = torch.full((num_beams, 1), eos_token_id, dtype=torch.long, device=dev)
            beam_scores = torch.zeros((num_beams,), dtype=torch.float32, device=dev)
            if num_beams > 1:
                beam_scores[1:] = -1e9
            past_kv = None
            vocab_sz = model.vocab_size
            finished: List[Tuple[float, List[int], float]] = []
            rejected: List[Tuple[float, List[int], float]] = []
            n_gated = 0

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
                        trace.empty = True
                        trace.length = 3
                        trace.initial_p_eos = 1.0
                        trace.accepted_p_eos = 1.0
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
                    b_i, tok_id = flat_id // vocab_sz, flat_id % vocab_sz
                    if tok_id == eos_token_id:
                        pe = float(p_eos_beam[b_i])
                        hyp = sequences[b_i].tolist() + [eos_token_id]
                        if gate is not None and pe < gate:
                            n_gated += 1
                            rejected.append((sc / float(len(hyp)), hyp, pe))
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

            trace.n_gated = n_gated
            if finished:
                best = max(finished, key=lambda x: x[0])
                shorter_alts = sorted((f for f in rejected if len(f[1]) < len(best[1])), key=lambda x: len(x[1]), reverse=True)
                alt_entries[:] = [(f[1], f[2]) for f in shorter_alts[:max_alts]]
                trace.n_fin = len(finished)
                trace.length = len(best[1])
                trace.initial_p_eos = round(best[2], 4)
                trace.accepted_p_eos = trace.initial_p_eos
                trace.max_fin_len = max(len(f[1]) for f in finished)
                trace.min_p_eos = round(min(f[2] for f in finished), 4)
                return best[1]

            alt_entries[:] = [(f[1], f[2]) for f in sorted(rejected, key=lambda x: len(x[1]), reverse=True)[:max_alts]]
            trace.n_fin = 0
            trace.length = int(sequences.shape[1])
            trace.initial_p_eos = None
            trace.accepted_p_eos = None
            return sequences[0].tolist() + [eos_token_id]
        finally:
            model.beta_poe.data.copy_(orig_beta)

    def validate_with_fallback(seq_ids, *args, **kwargs) -> Dict[str, Any]:
        res = orig_validate(seq_ids, *args, **kwargs)
        if res["status"] in OK_STATUSES or not alt_entries:
            if res["status"] not in OK_STATUSES:
                trace.accepted_p_eos = None
                trace.first_status = res["status"]
            return res
        trace.first_status = res["status"]
        for i, (ids, pe) in enumerate(list(alt_entries)):
            alt = orig_validate(ids, *args, **kwargs)
            if alt["status"] in OK_STATUSES:
                trace.fallback = i + 1
                trace.fallback_len = len(ids)
                trace.accepted_p_eos = round(float(pe), 4)
                return alt
        trace.fallback = 0
        trace.accepted_p_eos = None
        return res

    return gated_beam_decode, validate_with_fallback, trace
