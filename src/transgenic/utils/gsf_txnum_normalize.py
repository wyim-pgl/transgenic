"""Validation and content-preserving name normalisation for decodes under ``gsf-grammar-txnum-v1``.

The txnum grammar admits any unused feature number, so a grammatical decode can carry names (and, at equal starts,
a feature or transcript order) that differ from the canonical ``gsf_contract._serialize`` form.  Canonicalising such
a decode blindly is unsafe: ``_serialize`` silently merges duplicate isoforms and identical features and drops
features that no transcript references.  ``normalize_v3`` therefore first REJECTS every decode where
canonicalisation could change the annotation content:

* a feature name defined twice in one gene block, or a transcript naming an undefined feature;
* an unused feature (defined in the feature list, referenced by no transcript);
* two features with identical content (type, start, end, phase) under different names;
* a transcript listing the same feature twice, or two transcripts with the same feature set (duplicate isoforms);

and only then renumbers each gene block to the first-use convention of ``gsf_contract._serialize`` (canonical
transcript order, coordinate-sorted feature list).  The result is re-parsed and its content (strand, feature set,
transcript set) compared with the input; any difference raises.  Gene-block order is left as decoded: the downstream
``check_caps_v3`` / ``canonicalize_v3`` checks still judge it exactly as for the frozen grammar.
"""
from __future__ import annotations

from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

from . import gsf_contract as _gc
from . import gsf_grammar_txnum as _txnum

GRAMMAR_VERSION = _txnum.GRAMMAR_VERSION
NORMALIZER_VERSION = "gsf-txnum-normalize-v1"

Feature = Tuple[str, int, int, str]


class NormalizationError(ValueError):
    """The decode cannot be renumbered without changing its annotation content (or is malformed)."""


def first_violation(tokens: Sequence[str], window_len: int, v2: bool = True, v3: bool = True) -> Optional[int]:
    """Index of the first token the txnum grammar does not allow after its prefix (tokens start with <s>), or None."""
    for i in range(1, len(tokens)):
        if tokens[i] not in _txnum.allowed_next(tokens[:i], window_len, v2=v2, v3=v3):
            return i
    return None


def _content(block: str) -> Tuple[str, FrozenSet[Feature], FrozenSet[FrozenSet[Feature]]]:
    feats, txs, strand = _gc._parse(block)
    return strand, frozenset(feats.values()), frozenset(frozenset(tx) for tx in txs)


def normalize_block(block: str) -> str:
    """One gene block (no <gene>) -> its canonical form; raises NormalizationError instead of changing content."""
    feats_str, sep, tx_str = block.partition(">")
    if not sep:
        raise NormalizationError("gene block without a transcript section")
    names: List[str] = [item.split("|")[1] if item.count("|") == 4 else "" for item in feats_str.split(";")]
    if "" in names:
        raise NormalizationError("malformed feature entry")
    dup_names = sorted({n for n in names if names.count(n) > 1})
    if dup_names:
        raise NormalizationError(f"feature name defined twice: {', '.join(dup_names)}")
    txs = [t.split("|") for t in tx_str.split(";")]
    if not tx_str or any(not t or "" in t for t in txs):
        raise NormalizationError("empty transcript")
    undefined = sorted({n for t in txs for n in t} - set(names))
    if undefined:
        raise NormalizationError(f"transcript names undefined feature(s): {', '.join(undefined)}")
    unused = [n for n in names if not any(n in t for t in txs)]
    if unused:
        raise NormalizationError(f"unused feature(s) referenced by no transcript: {', '.join(unused)}")
    try:
        feats, _, strand = _gc._parse(block)
    except (ValueError, KeyError, IndexError, AttributeError) as error:
        raise NormalizationError(f"unparsable gene block: {type(error).__name__}: {error}") from error
    by_content: Dict[Feature, str] = {}
    for name in names:
        other = by_content.setdefault(feats[name], name)
        if other != name:
            raise NormalizationError(f"duplicate feature content: {other} and {name}")
    seen: Dict[FrozenSet[str], int] = {}
    for i, t in enumerate(txs, 1):
        if len(set(t)) != len(t):
            raise NormalizationError(f"transcript {i} lists a feature twice")
        j = seen.setdefault(frozenset(t), i)
        if j != i:
            raise NormalizationError(f"duplicate isoforms: transcripts {j} and {i} have the same features")
    out = _gc.canonicalize(block)
    if _content(out) != _content(block):                 # defensive: never change annotation content
        raise NormalizationError("normalisation would change annotation content")
    return out


def normalize_v3(gsf: str) -> str:
    """A whole window label (gene blocks joined by <gene>, or <empty>) with every block renumbered canonically."""
    blocks = _gc.split_v3(gsf)
    if not blocks:
        return gsf
    return _gc.GENE_SEP.join(normalize_block(b) for b in blocks)
