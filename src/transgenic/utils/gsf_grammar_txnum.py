"""GSF grammar, transcription-order numbering (grammar version ``gsf-grammar-txnum-v1``).

The frozen grammar (``gsf_grammar``, protocol A24) only admits the feature name ``{type}{counts[type] + 1}`` at a
name position, i.e. names numbered in emission (coordinate) order.  The corpus labels are built differently
(``gsf_contract._serialize``): names are assigned on first use while walking the canonically ordered transcripts in
transcription order, and only then is the feature list coordinate-sorted.  Valid labels therefore contain, e.g.,
``1650|three_prime_UTR1|1776|-|.;1776|CDS11|3534|-|A;3619|CDS10|...`` (minus strand) or
``1522|five_prime_UTR5|1615|+|.;1561|five_prime_UTR2|...``, and the frozen grammar rejects them.

This version differs from the frozen grammar in exactly two places:

1. feature-name positions: for every feature type the frozen grammar allows there (same cap logic), it admits every
   ``{type}{k}`` with ``1 <= k <= CAPS[type]`` that is not yet used in the current gene block (numbering resets at
   ``<gene>`` exactly as before);
2. transcript planning (v2/v3 only): wherever the frozen grammar offers ``<txN>`` it offers every ``<tx1>`` ..
   ``<tx{MAX_TX}>``.  The frozen bound ``N <= #features`` is wrong: distinct transcripts can outnumber features
   (``{a}, {b}, {a, b}`` is three transcripts over two features, and ``gsf_contract._serialize`` emits such labels).
   Any plan can be fulfilled: the transcript section admits a repeat of a transcript, so the decoder is never
   stranded; distinctness is checked after decoding (``gsf_txnum_normalize``).

Everything else -- coordinates, strand, phase, transcript membership and order, ``<empty>``/``<gene>`` -- is
delegated to the frozen module unchanged.  Nothing else in the frozen grammar depends on sequential names: the
replayed state keys features by name and counts them per type, the cap / ``;`` rules use those counts and the
transcript section draws on the names actually defined.

The new grammar does not force canonical numbering (the canonical name of a feature depends on transcripts that are
emitted later); a decoded label may therefore be grammatical here yet noncanonical under ``gsf_contract``.
"""
from __future__ import annotations

from typing import Sequence, Set

from . import gsf_grammar as _frozen
from .gsf_grammar import CAPS, FEATURE_TYPES, MAX_TX, State, feature_type, replay, validate_gsf  # noqa: F401  (re-exported)

GRAMMAR_VERSION = "gsf-grammar-txnum-v1"
TX_PLANS = frozenset(f"<tx{i}>" for i in range(1, MAX_TX + 1))


def is_name_position(st: State) -> bool:
    """True when the next token may be a feature name: a start coordinate has been (partly) emitted."""
    return st.stage == "start" and st.num != ""


def _unused_names(st: State, types: Set[str]) -> Set[str]:
    return {f"{t}{k}" for t in types for k in range(1, CAPS[t] + 1) if f"{t}{k}" not in st.features}


def allowed_next(tokens: Sequence[str], window_len: int, v2: bool = True, v3: bool = False) -> Set[str]:
    """Token strings allowed after `tokens` (which start with <s>); see the module docstring."""
    out = _frozen.allowed_next(tokens, window_len, v2=v2, v3=v3)
    st = replay(tokens)
    if st.stage == "sep" and out & TX_PLANS:
        return out | TX_PLANS
    if not is_name_position(st):
        return out
    frozen_names = {tok for tok in out if feature_type(tok) is not None}
    if not frozen_names:
        return out
    # the frozen grammar offers at most one name per type, and only for types under their cap
    types = {feature_type(tok) for tok in frozen_names}
    return (out - frozen_names) | _unused_names(st, types)
