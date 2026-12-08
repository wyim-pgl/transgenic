"""HuggingFace LogitsProcessor for the transcription-order GSF grammar (``gsf-grammar-txnum-v1``).

Same interface, prefix-state caching, and masking as ``constrained_decoding.GSFGrammarLogitsProcessor``, but every
step applies ``gsf_grammar_txnum`` rules, so feature names numbered in transcription order (as in the corpus
labels) are admissible.  Nothing selects this processor by default.

Usage:
    from transgenic.model.constrained_decoding_txnum import GSFGrammarTxnumLogitsProcessor
    lp = GSFGrammarTxnumLogitsProcessor(gff_tokenizer, window_lens=[30720, ...], num_beams=k, v3=True)
    model.generate(..., logits_processor=LogitsProcessorList([lp]), num_beams=k)
"""
from __future__ import annotations

from typing import Set

from ..utils import gsf_grammar, gsf_grammar_txnum
from .constrained_decoding import GSFGrammarLogitsProcessor

GRAMMAR_VERSION = gsf_grammar_txnum.GRAMMAR_VERSION


class GSFGrammarTxnumLogitsProcessor(GSFGrammarLogitsProcessor):
    grammar_version = GRAMMAR_VERSION

    def _allowed_from_state(self, st: gsf_grammar.State, window_len: int) -> Set[str]:
        """Compute txnum-admissible next token strings from an already-advanced grammar State."""
        out = super()._allowed_from_state(st, window_len)
        if st.stage == "sep" and out & gsf_grammar_txnum.TX_PLANS:
            return out | gsf_grammar_txnum.TX_PLANS
        if not gsf_grammar_txnum.is_name_position(st):
            return out
        frozen_names = {tok for tok in out if gsf_grammar_txnum.feature_type(tok) is not None}
        if not frozen_names:
            return out
        types = {gsf_grammar_txnum.feature_type(tok) for tok in frozen_names}
        return (out - frozen_names) | gsf_grammar_txnum._unused_names(st, types)
