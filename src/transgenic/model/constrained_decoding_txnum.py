"""HuggingFace LogitsProcessor for the transcription-order GSF grammar (``gsf-grammar-txnum-v1``).

Same interface and masking as ``constrained_decoding.GSFGrammarLogitsProcessor`` (which stays frozen), but every
step calls ``gsf_grammar_txnum.allowed_next``, so feature names numbered in transcription order (as in the corpus
labels) are admissible.  Nothing selects this processor by default.

Usage:
    from transgenic.model.constrained_decoding_txnum import GSFGrammarTxnumLogitsProcessor
    lp = GSFGrammarTxnumLogitsProcessor(gff_tokenizer, window_lens=[30720, ...], num_beams=k, v3=True)
    model.generate(..., logits_processor=LogitsProcessorList([lp]), num_beams=k)
"""
from __future__ import annotations

import torch

from ..utils import gsf_grammar_txnum
from .constrained_decoding import GSFGrammarLogitsProcessor

GRAMMAR_VERSION = gsf_grammar_txnum.GRAMMAR_VERSION


class GSFGrammarTxnumLogitsProcessor(GSFGrammarLogitsProcessor):
    grammar_version = GRAMMAR_VERSION

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        mask = torch.full_like(scores, float("-inf"))
        for row in range(input_ids.shape[0]):
            tokens = [self.id2tok.get(int(i), "<unk>") for i in input_ids[row].tolist()]
            allowed = gsf_grammar_txnum.allowed_next(tokens, self._row_window(row), v2=self.v2, v3=self.v3)
            if not allowed:                      # should not happen; fall back to closing the sequence
                allowed = {"</s>"}
            ids = [self.tok2id[t] for t in allowed if t in self.tok2id]
            mask[row, ids] = 0.0
            self.stats["masked_positions"] += scores.shape[1] - len(ids)
        self.stats["steps"] += 1
        return scores + mask
