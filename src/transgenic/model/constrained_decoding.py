"""HuggingFace LogitsProcessor that enforces the GSF grammar during generation (protocol A24).

Usage:
    from transgenic.model.constrained_decoding import GSFGrammarLogitsProcessor
    lp = GSFGrammarLogitsProcessor(gff_tokenizer, window_lens=[6144, 12288, ...])   # one window length per batch row
    model.generate(..., logits_processor=LogitsProcessorList([lp]), num_beams=k)

Every step, each beam prefix looks up the longest cached grammar state (O(1) hit for 1-token extensions) and
steps only the newly appended tokens via ``gsf_grammar.advance_tokens``, masking disallowed tokens with -inf.
Because cached states are keyed by immutable token-ID prefix and cloned before stepping, beam reordering,
branching, sampling, and resumption remain exact while avoiding O(N^2) prefix replay.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Optional, Sequence, Set, Tuple

import torch
from transformers import LogitsProcessor

from ..utils import gsf_grammar


class GSFGrammarLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        tokenizer,
        window_lens: Sequence[int],
        num_beams: int = 1,
        v2: bool = True,
        v3: bool = False,
        max_cache_entries: Optional[int] = None,
    ):
        self.tok = tokenizer
        self.id2tok = {i: t for t, i in tokenizer.get_vocab().items()}
        self.tok2id = {t: i for i, t in self.id2tok.items()}
        self.window_lens = list(window_lens)
        self.num_beams = num_beams
        self.v2 = v2
        self.v3 = v3
        self.stats = {"steps": 0, "masked_positions": 0}
        self.cache_stats = {"hits": 0, "misses": 0, "tokens_stepped": 0}
        default_cap = max(256, 8 * max(1, len(self.window_lens)) * max(1, self.num_beams))
        self._max_cache_entries = max_cache_entries if max_cache_entries is not None else default_cap
        self._prefix_cache: OrderedDict[Tuple[int, ...], gsf_grammar.State] = OrderedDict()
        self._base_leading_special_ids = frozenset(
            self.tok2id[t] for t in ("</s>", "<s>", "<pad>") if t in self.tok2id
        )

    def _leading_special_ids(self) -> Set[int]:
        """Return token IDs treated as leading decoder-start/BOS/pad markers before content."""
        ids = set(self._base_leading_special_ids)
        dec_start = getattr(self.tok, "decoder_start_token_id", None)
        if dec_start is not None and not isinstance(dec_start, bool):
            try:
                ids.add(int(dec_start))
            except (TypeError, ValueError):
                pass
        return ids

    def _row_window(self, row: int) -> int:
        # rows are ordered batch-major: beam b of sample i is row i*num_beams + b
        return self.window_lens[min(row // max(1, self.num_beams), len(self.window_lens) - 1)]

    def _state_for_sequence(self, seq: Tuple[int, ...], cache_limit: int) -> gsf_grammar.State:
        """Return the grammar State for `seq`, cloning and extending the longest cached prefix."""
        cached = self._prefix_cache.get(seq)
        if cached is not None:
            self._prefix_cache.move_to_end(seq)
            self.cache_stats["hits"] += 1
            return cached

        n = len(seq)
        base_state: Optional[gsf_grammar.State] = None
        matched = 0
        if n > 1:
            parent = seq[:-1]
            cached_parent = self._prefix_cache.get(parent)
            if cached_parent is not None:
                self._prefix_cache.move_to_end(parent)
                base_state = gsf_grammar.clone_state(cached_parent)
                matched = n - 1
            elif self._prefix_cache:
                for k in sorted({len(p) for p in self._prefix_cache if len(p) < n}, reverse=True):
                    prefix = seq[:k]
                    cached_prefix = self._prefix_cache.get(prefix)
                    if cached_prefix is not None:
                        self._prefix_cache.move_to_end(prefix)
                        base_state = gsf_grammar.clone_state(cached_prefix)
                        matched = k
                        break

        if base_state is None:
            base_state = gsf_grammar.State()
            self.cache_stats["misses"] += 1
        else:
            self.cache_stats["hits"] += 1

        # Skip leading decoder-start/BOS/pad tokens (e.g. HF decoder_start_token_id=2 '</s>')
        # ONLY before the first non-special token so closing '</s>' still advances to 'done'.
        leading_ids = self._leading_special_ids()
        lead_len = 0
        while lead_len < n and seq[lead_len] in leading_ids:
            lead_len += 1

        if matched < n:
            self.cache_stats["tokens_stepped"] += n - matched
            step_start = max(matched, lead_len)
            if step_start < n:
                new_tokens = [self.id2tok.get(i, "<unk>") for i in seq[step_start:]]
                gsf_grammar.advance_tokens(base_state, new_tokens)

        self._prefix_cache[seq] = base_state
        while len(self._prefix_cache) > cache_limit:
            self._prefix_cache.popitem(last=False)
        return base_state

    def _allowed_from_state(self, st: gsf_grammar.State, window_len: int) -> Set[str]:
        """Compute allowed next token strings from an already-advanced grammar State."""
        return gsf_grammar.allowed_next_from_state(st, window_len, v2=self.v2, v3=self.v3)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        mask = torch.full_like(scores, float("-inf"))
        batch_seqs = input_ids.tolist()
        cache_limit = max(self._max_cache_entries, 8 * len(batch_seqs))
        for row, raw_seq in enumerate(batch_seqs):
            st = self._state_for_sequence(tuple(raw_seq), cache_limit)
            allowed = self._allowed_from_state(st, self._row_window(row))
            if not allowed:                      # should not happen; fall back to closing the sequence
                allowed = {"</s>"}
            ids = [self.tok2id[t] for t in allowed if t in self.tok2id]
            mask[row, ids] = 0.0
            self.stats["masked_positions"] += scores.shape[1] - len(ids)
        self.stats["steps"] += 1
        return scores + mask
