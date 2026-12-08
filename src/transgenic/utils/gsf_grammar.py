"""Grammar-constrained decoding for GSF (protocol A24). Pure Python: given the tokens generated so far it
returns the set of token strings the decoder may emit next, so that a beam can never produce
coordinate reversals, out-of-window coordinates, feature-list disorder, mixed strands, wrong phase
letters, undefined or duplicated transcript members, out-of-order transcript members, or a transcript
count that disagrees with the <txN> plan. Frame consistency (CDS length % 3) cannot be forced token by
token without deadlocks; it is reported by validate_gsf() and handled by the frozen structural filter.

Token stream (GFFTokenizer): <s> d+ NAME d+ STRAND PHASE (';' | <txN>) ... '>' NAME ('|' is not a token)
NAME* (<iso> NAME*)* </s>     -- v2 vocabulary; v1 uses ';' instead of <iso> and has no <txN>.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

DIGITS = tuple(str(i) for i in range(10))
PHASES_CDS = ("A", "B", "C")
FEATURE_TYPES = ("CDS", "five_prime_UTR", "three_prime_UTR")
CAPS = {"CDS": 150, "five_prime_UTR": 50, "three_prime_UTR": 50}
MAX_TX = 15
MAX_GENES_V3 = 96
VIOLATION_CLASSES = ("malformed", "empty", "txnum", "boundary", "frame")


def feature_type(name: str) -> Optional[str]:
    for t in FEATURE_TYPES:
        if name.startswith(t) and name[len(t):].isdigit():
            return t
    return None


@dataclass
class State:
    stage: str = "start"                 # start | name | end | strand | phase | sep | after_tx | tx
    num: str = ""                        # digits of the number being emitted
    cur: Dict[str, object] = field(default_factory=dict)
    features: Dict[str, Tuple[int, int, str]] = field(default_factory=dict)   # name -> (start, end, type)
    counts: Dict[str, int] = field(default_factory=lambda: {t: 0 for t in FEATURE_TYPES})
    strand: Optional[str] = None
    last_start: int = -1
    planned_tx: Optional[int] = None
    transcripts: List[List[str]] = field(default_factory=list)
    violations: List[str] = field(default_factory=list)
    v1: bool = False
    gene_index: int = 0
    prev_gene_end: int = 0               # v3: end of the previous gene block (reported, no longer a lower bound)
    prev_gene_start: int = 0             # v3/A33: the next block may overlap but must not start before this
    empty: bool = False


def _new_gene(st: State) -> State:
    """v3 <gene>: close the current block and start a fresh one (feature numbering and strand reset).
    A33.1: gene blocks may overlap, so the next block's lower bound is the previous block's *start*, not its end.
    Enforcing the full key (start, end, canonical) while decoding would create states with no legal closing token
    (equal start, shorter end already emitted); the decoded label is canonicalised instead."""
    st.prev_gene_end = max([e for (_s, e, _t) in st.features.values()] + [st.prev_gene_end])
    if st.features:
        st.prev_gene_start = min(s for (s, _e, _t) in st.features.values())
    st.features, st.counts = {}, {t: 0 for t in FEATURE_TYPES}
    st.strand, st.last_start, st.planned_tx, st.transcripts = None, st.prev_gene_start, None, []
    st.gene_index += 1
    st.stage, st.num, st.cur = "start", "", {}
    return st


def _advance(st: State, tok: str) -> State:
    """Apply one emitted token (assumed allowed) to the state."""
    if tok == "<empty>":
        st.empty = True
        st.stage = "empty"
        return st
    if st.stage == "empty":
        st.stage = "done"
        return st
    if tok == "<gene>":
        return _new_gene(st)
    if st.stage == "start":
        if tok in DIGITS:
            st.num += tok
            return st
        # a NAME ends the start number
        st.cur = {"start": int(st.num), "name": tok, "type": feature_type(tok)}
        st.num = ""
        st.stage = "end"
        return st
    if st.stage == "end":
        if tok in DIGITS:
            st.num += tok
            return st
        st.cur["end"] = int(st.num)
        st.num = ""
        st.cur["strand"] = tok
        st.strand = st.strand or tok
        st.stage = "phase"
        return st
    if st.stage == "phase":
        name = st.cur["name"]
        st.features[name] = (st.cur["start"], st.cur["end"], st.cur["type"])
        st.counts[st.cur["type"]] += 1
        st.last_start = st.cur["start"]
        st.stage = "sep"
        return st
    if st.stage == "sep":
        if tok == ";":
            st.stage = "start"
        elif tok.startswith("<tx"):
            st.planned_tx = int(tok[3:-1])
            st.stage = "after_tx"
        elif tok == ">":              # v1 vocabulary: no planning token
            st.v1 = True
            st.stage = "tx"
            st.transcripts.append([])
        return st
    if st.stage == "after_tx":
        st.stage = "tx"
        st.transcripts.append([])
        return st
    if st.stage == "tx":
        if tok in ("<iso>", ";"):
            st.transcripts.append([])
        elif tok == "</s>":
            st.stage = "done"
        else:
            st.transcripts[-1].append(tok)
        return st
    return st


def clone_state(st: State) -> State:
    """Return an isolated copy of `st` so branching beams never share mutable containers."""
    return State(
        stage=st.stage,
        num=st.num,
        cur=dict(st.cur),
        features=dict(st.features),
        counts=dict(st.counts),
        strand=st.strand,
        last_start=st.last_start,
        planned_tx=st.planned_tx,
        transcripts=[list(tx) for tx in st.transcripts],
        violations=list(st.violations),
        v1=st.v1,
        gene_index=st.gene_index,
        prev_gene_end=st.prev_gene_end,
        prev_gene_start=st.prev_gene_start,
        empty=st.empty,
    )


def advance_tokens(st: State, tokens: Sequence[str]) -> State:
    """Advance `st` in place across `tokens` (skipping leading/padding special tokens)."""
    for tok in tokens:
        if tok in ("<s>", "<pad>"):
            continue
        st = _advance(st, tok)
    return st


def replay(tokens: Sequence[str]) -> State:
    return advance_tokens(State(), tokens)


def _next_names(st: State) -> Set[str]:
    return {f"{t}{st.counts[t] + 1}" for t in FEATURE_TYPES if st.counts[t] < CAPS[t]}


def allowed_next_from_state(st: State, window_len: int, v2: bool = True, v3: bool = False) -> Set[str]:
    """Token strings allowed after `st` (pure read-only query over a pre-computed State)."""
    if st.stage == "done":
        return {"<pad>"}
    if st.stage == "empty":
        return {"</s>"}
    if v3 and st.gene_index == 0 and st.stage == "start" and st.num == "" and not st.features:
        base = allowed_next_block(st, window_len, v2, v3)
        return base | {"<empty>"}
    return allowed_next_block(st, window_len, v2, v3)


def allowed_next(tokens: Sequence[str], window_len: int, v2: bool = True, v3: bool = False) -> Set[str]:
    """Token strings allowed after `tokens` (which start with <s>). v3 adds <gene>/<empty> (protocol A26)."""
    return allowed_next_from_state(replay(tokens), window_len, v2=v2, v3=v3)


def allowed_next_block(st: State, window_len: int, v2: bool = True, v3: bool = False) -> Set[str]:
    max_digits = len(str(window_len))
    if st.stage == "start":
        out: Set[str] = set()
        cand = st.num
        if len(cand) < max_digits:
            for d in DIGITS:
                if cand == "" and d == "0" and max_digits > 1:
                    # a leading zero is only valid as the single digit 0
                    if st.last_start <= 0:
                        out.add(d)
                    continue
                v = int(cand + d)
                if v < window_len - 1 and v >= st.last_start:
                    out.add(d)
                elif v < window_len - 1 and len(cand + d) < max_digits and int((cand + d) + "9" * (max_digits - len(cand + d) - 0)) >= st.last_start:
                    out.add(d)  # may still reach a value >= last_start with more digits
        if cand != "" and st.last_start <= int(cand) < window_len - 1:
            out |= _next_names(st)
        return out
    if st.stage == "end":
        out = set()
        cand = st.num
        start = st.cur["start"]
        if len(cand) < max_digits:
            for d in DIGITS:
                if cand == "" and d == "0":
                    continue
                v = int(cand + d)
                if v <= window_len and (v > start or len(cand + d) < max_digits):
                    out.add(d)
        if cand != "" and start < int(cand) <= window_len:
            out |= {st.strand} if st.strand else {"+", "-"}
        return out
    if st.stage == "phase":
        return set(PHASES_CDS) if st.cur["type"] == "CDS" else {"."}
    if st.stage == "sep":
        out = {";"} if any(st.counts[t] < CAPS[t] for t in FEATURE_TYPES) else set()
        if st.counts["CDS"] >= 1:
            out |= {f"<tx{i}>" for i in range(1, min(MAX_TX, len(st.features)) + 1)} if v2 else {">"}
        return out
    if st.stage == "after_tx":
        return {">"}
    if st.stage == "tx":
        cur = st.transcripts[-1]
        used = set(cur)
        out = set()
        for name, (s, e, t) in st.features.items():
            if name in used:
                continue
            if cur:
                ls, le, _ = st.features[cur[-1]]
                if st.strand == "+" and s < le:
                    continue
                if st.strand == "-" and e > ls:
                    continue
            out.add(name)
        has_cds = any(st.features[n][2] == "CDS" for n in cur)
        n_tx = len(st.transcripts)
        target = st.planned_tx if st.planned_tx else None
        if cur and (has_cds or not any(f[2] == "CDS" for f in st.features.values())):
            if target is None or n_tx < target:
                if v2 and target is not None and n_tx < target:
                    out.add("<iso>")
                if not v2 or target is None:
                    out.add(";")
                    out.add("</s>")
            if target is None or n_tx == target:
                out.add("</s>")
                if v3 and st.gene_index + 1 < MAX_GENES_V3:
                    out.add("<gene>")
        return out
    return set()


def _validate_block(block: str, window_len: int) -> Tuple[List[str], Optional[int]]:
    """Validate one single-gene GSF block and return `(violations, min_feature_start)`."""
    v: List[str] = []
    if ">" not in block:
        v.append("missing '>' separator")
    elif block.count(">") > 1:
        v.append("multiple '>' separators")
    feats_str, _, tx_str = block.partition(">")
    feats: Dict[str, Tuple[int, int, str, str, str]] = {}
    strands = set()
    prev_start = -1
    min_start: Optional[int] = None
    if not feats_str:
        v.append("no features")
    else:
        raw_items = feats_str.split(";")
        if any(item == "" for item in raw_items):
            v.append("empty feature entry")
        for item in [x for x in raw_items if x]:
            try:
                s, name, e, strand, ph = item.split("|")
                s, e = int(s), int(e)
            except ValueError:
                v.append(f"malformed feature {item!r}")
                continue
            t = feature_type(name)
            if t is None:
                v.append(f"unknown feature name {name}")
            else:
                idx = int(name[len(t):])
                if not (1 <= idx <= CAPS[t]):
                    v.append(f"{name}: feature index {idx} outside [1,{CAPS[t]}]")
            if not (0 <= s < e <= window_len):
                v.append(f"{name}: coordinates {s}-{e} outside [0,{window_len}] or reversed")
            if s < prev_start:
                v.append(f"{name}: feature list not coordinate-sorted")
            prev_start = s
            min_start = s if min_start is None else min(min_start, s)
            if strand not in ("+", "-"):
                v.append(f"{name}: invalid strand {strand!r}")
            if t == "CDS" and ph not in PHASES_CDS:
                v.append(f"{name}: CDS phase {ph!r}")
            if t and t != "CDS" and ph != ".":
                v.append(f"{name}: UTR phase {ph!r}")
            if name in feats:
                v.append(f"{name}: duplicate feature name")
            feats[name] = (s, e, t or "", strand, ph)
            strands.add(strand)
    if len(strands) > 1:
        v.append("mixed strands")
    strand = next((s for s in strands if s in ("+", "-")), next(iter(strands), "+"))
    if tx_str:
        raw_txs = tx_str.split(";")
        if any(t == "" for t in raw_txs):
            v.append("empty transcript entry")
        txs = [t.split("|") for t in raw_txs if t]
    else:
        txs = []
    if not txs:
        v.append("no transcripts")
    elif len(txs) > MAX_TX:
        v.append(f"too many transcripts {len(txs)} > {MAX_TX}")
    for i, tx in enumerate(txs, 1):
        seen = set()
        last = None
        cds_len = 0
        for name in tx:
            if not name:
                v.append(f"transcript {i}: empty feature token")
                continue
            if name not in feats:
                v.append(f"transcript {i}: undefined feature {name}")
                continue
            if name in seen:
                v.append(f"transcript {i}: repeated feature {name}")
            seen.add(name)
            s, e, t, _, ph = feats[name]
            if last is not None:
                ls, le = feats[last][0], feats[last][1]
                if (strand == "+" and s < le) or (strand == "-" and e > ls):
                    v.append(f"transcript {i}: {name} out of transcription order / overlapping")
            last = name
            if t == "CDS":
                cds_len += e - s
        if not any(feats.get(n, ("", "", ""))[2] == "CDS" for n in tx):
            v.append(f"transcript {i}: no CDS")
        elif cds_len % 3:
            v.append(f"transcript {i}: CDS length {cds_len} not a multiple of 3")
    return v, min_start


def validate_gsf(gsf: str, window_len: int, v3: Optional[bool] = None) -> List[str]:
    """Post-hoc grammar audit of a complete GSF string (v1/v2 single-gene or v3 <empty>/<gene> window)."""
    if not isinstance(gsf, str) or not gsf.strip():
        return ["empty GSF string"]
    stripped = gsf.strip()
    if stripped == "<empty>":
        return ["<empty> is only valid in v3"] if v3 is False else []
    if "<empty>" in gsf:
        return [f"malformed v3 <empty> label {gsf!r}"]
    has_gene_sep = "<gene>" in gsf
    if has_gene_sep and v3 is False:
        return ["<gene> separator is only valid in v3"]
    if has_gene_sep or v3:
        blocks = gsf.split("<gene>")
        v: List[str] = []
        if len(blocks) > MAX_GENES_V3:
            v.append(f"too many gene blocks {len(blocks)} > {MAX_GENES_V3}")
        prev_gene_start = -1
        for gi, block in enumerate(blocks, 1):
            if not block.strip():
                v.append(f"gene {gi}: empty gene block")
                continue
            bv, block_start = _validate_block(block, window_len)
            if has_gene_sep or len(blocks) > 1:
                v.extend(f"gene {gi}: {msg}" for msg in bv)
            else:
                v.extend(bv)
            if block_start is not None:
                if block_start < prev_gene_start:
                    v.append(
                        f"gene {gi}: gene block not coordinate-sorted "
                        f"(start {block_start} < previous start {prev_gene_start})"
                    )
                prev_gene_start = block_start
        return v
    bv, _ = _validate_block(gsf, window_len)
    return bv


def classify_gsf_violation(violation: str) -> str:
    """Classify one `validate_gsf` message into `(malformed, empty, txnum, boundary, frame)`."""
    msg = violation
    if msg.startswith("gene ") and ": " in msg:
        msg = msg.split(": ", 1)[1]
    if "not a multiple of 3" in msg:
        return "frame"
    if "empty" in msg or "<empty>" in msg:
        return "empty"
    if "no transcripts" in msg or "too many transcripts" in msg or "no CDS" in msg or "<tx" in msg or "txnum" in msg:
        return "txnum"
    if (
        "outside [0," in msg
        or "reversed" in msg
        or "not coordinate-sorted" in msg
        or "out of transcription order" in msg
        or "too many gene blocks" in msg
    ):
        return "boundary"
    return "malformed"


def classify_gsf_violations(violations: Sequence[str]) -> Dict[str, int]:
    """Aggregate `validate_gsf` messages by violation class (`malformed`, `empty`, `txnum`, `boundary`, `frame`)."""
    items = [violations] if isinstance(violations, str) else list(violations)
    counts: Dict[str, int] = {cls: 0 for cls in VIOLATION_CLASSES}
    for msg in items:
        counts[classify_gsf_violation(msg)] += 1
    counts["grammar_violations"] = (
        counts["malformed"] + counts["empty"] + counts["txnum"] + counts["boundary"]
    )
    counts["total"] = counts["grammar_violations"] + counts["frame"]
    return counts


def summarize_gsf_violations(
    records: Sequence[Tuple[str, int]],
    v3: Optional[bool] = None,
) -> Dict[str, object]:
    """Audit `(gsf, window_len)` predictions and summarize per-class and per-record violation counts."""
    counts: Dict[str, int] = {cls: 0 for cls in VIOLATION_CLASSES}
    records_with_class: Dict[str, int] = {cls: 0 for cls in VIOLATION_CLASSES}
    valid_records = 0
    grammar_valid_records = 0
    for gsf, window_len in records:
        viols = validate_gsf(gsf, window_len, v3=v3)
        if not viols:
            valid_records += 1
        rec_cls = {classify_gsf_violation(m) for m in viols}
        if not (rec_cls - {"frame"}):
            grammar_valid_records += 1
        for m in viols:
            counts[classify_gsf_violation(m)] += 1
        for cls in rec_cls:
            records_with_class[cls] += 1
    grammar_total = counts["malformed"] + counts["empty"] + counts["txnum"] + counts["boundary"]
    return {
        "total_records": len(records),
        "valid_records": valid_records,
        "grammar_valid_records": grammar_valid_records,
        "counts": {**counts, "grammar_violations": grammar_total, "total": grammar_total + counts["frame"]},
        "records_with_class": records_with_class,
    }
