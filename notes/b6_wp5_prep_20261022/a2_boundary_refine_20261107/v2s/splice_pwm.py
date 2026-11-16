"""Splice-site PWM scorer for boundary refinement rule family v2s (exploratory, NON-SCORING).

Specification: DESIGN_BOUNDARY_REFINE_V2_20261116.md (sha256 3e736d83...), section "v2s rule / Model".
  donor    = 9 positions: 3 exonic + 6 intronic;   boundary pos = first intronic base (v1 donor b, "+" frame)
  acceptor = 23 positions: 20 intronic + 3 exonic; boundary pos = first exonic base  (v1 acceptor a, "+" frame)
Contexts are read in transcript orientation (- strand sites from the reverse complement). Log2 odds against a
background base distribution; pseudocount 1 per base and position. Start and stop boundaries score 0.
Missing bases: a position outside the sequence or holding a non-ACGT base is omitted from the training counts of that
matrix position and contributes 0 to a score. Bases are compared after upper-casing.
Pure Python (no numpy). CLI: python splice_pwm.py fit --junctions J.tsv --summary S.json --scope cds|all --out P.json
"""
import argparse, hashlib, json, math, sys

BASES = "ACGT"
GEOMETRY = {"donor": {"length": 9, "exonic": 3, "intronic": 6, "offset": 3},       # window = [pos-3, pos+6)
            "acceptor": {"length": 23, "exonic": 3, "intronic": 20, "offset": 20}}  # window = [pos-20, pos+3)
ZERO_ROLES = ("start", "stop")
PSEUDOCOUNT = 1
COMP = str.maketrans("ACGTacgt", "TGCAtgca")


def _matrix(contexts, length, bg):
    counts = [{b: 0 for b in BASES} for _ in range(length)]
    for c in contexts:
        if len(c) != length:
            raise ValueError(f"context length {len(c)} != {length}: {c!r}")
        for j, ch in enumerate(c.upper()):
            if ch in counts[j]:
                counts[j][ch] += 1
    n = [sum(cj.values()) for cj in counts]
    prob = [{b: (cj[b] + PSEUDOCOUNT) / (nj + 4 * PSEUDOCOUNT) for b in BASES} for cj, nj in zip(counts, n)]
    logodds = [{b: math.log2(pj[b] / bg[b]) for b in BASES} for pj in prob]
    info = [sum(pj[b] * math.log2(pj[b] / bg[b]) for b in BASES) for pj in prob]     # relative entropy, bits
    return {"counts": counts, "n": n, "logodds": logodds, "info_bits": info}


def fit(donor_contexts, acceptor_contexts, background, meta=None):
    """-> parameter dict. background = {A, C, G, T: frequency} (normalised here)."""
    tot = sum(background[b] for b in BASES)
    bg = {b: background[b] / tot for b in BASES}
    out = {"schema": "v2s_splice_pwm_v1", "pseudocount": PSEUDOCOUNT, "background": bg, "meta": meta or {}}
    for role, ctxs in (("donor", donor_contexts), ("acceptor", acceptor_contexts)):
        g = GEOMETRY[role]
        out[role] = dict(g, **_matrix(list(ctxs), g["length"], bg))
    return out


def score(params, seq, pos, role):
    """PWM log2-odds score of boundary ``pos`` with ``role`` on a transcript-oriented (+) sequence.
    start/stop -> 0.0; missing positions (outside seq, non-ACGT) contribute 0."""
    if role in ZERO_ROLES:
        return 0.0
    if role not in GEOMETRY:
        raise ValueError(f"unknown role {role!r}")
    m = params[role]
    lo = pos - m["offset"]
    lod = m["logodds"]
    s = 0.0
    for j in range(m["length"]):
        i = lo + j
        if 0 <= i < len(seq):
            b = seq[i].upper()
            if b in BASES:
                s += lod[j][b]
    return s


def score_window(params, seq, x, strand, role):
    """Score a boundary given in the window frame (v1 convention): '+' as score(); '-' on the reverse complement at
    L - x (the same site in transcript orientation)."""
    if strand == "+":
        return score(params, seq, x, role)
    if strand != "-":
        raise ValueError(f"strand {strand!r}")
    return score(params, seq.translate(COMP)[::-1], len(seq) - x, role)


def dumps(params):
    return json.dumps(params, sort_keys=True, indent=1) + "\n"


def save_params(params, path):
    data = dumps(params).encode()
    with open(path, "wb") as fh:
        fh.write(data)
    return hashlib.sha256(data).hexdigest()


def load_params(path, expected_sha256=None):
    data = open(path, "rb").read()
    h = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and h != expected_sha256:
        raise ValueError(f"{path}: sha256 {h} != expected {expected_sha256}")
    p = json.loads(data)
    if not isinstance(p, dict) or p.get("schema") != "v2s_splice_pwm_v1":
        raise ValueError(f"{path}: unexpected schema {p.get('schema') if isinstance(p, dict) else p!r}")
    validate_params(p, path)
    return p


def _finite_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_params(p, where="params"):
    """ValueError unless the background is four finite positive frequencies over A, C, G, T and each matrix has the
    design geometry (donor 9 = 3 exonic + 6 intronic, offset 3; acceptor 23 = 20 intronic + 3 exonic, offset 20) with
    exactly A, C, G, T finite log-odds at every position."""
    bg = p.get("background")
    if not isinstance(bg, dict) or set(bg) != set(BASES) or not all(_finite_number(bg[b]) and bg[b] > 0 for b in BASES):
        raise ValueError(f"{where}: background must be four finite positive frequencies over ACGT: {bg!r}")
    for role, g in GEOMETRY.items():
        m = p.get(role)
        if not isinstance(m, dict) or any(m.get(k) != v or isinstance(m.get(k), bool) for k, v in g.items()):
            raise ValueError(f"{where}: {role} geometry != {g}")
        lod = m.get("logodds")
        if not isinstance(lod, list) or len(lod) != g["length"]:
            raise ValueError(f"{where}: {role} logodds must have {g['length']} positions")
        for j, col in enumerate(lod):
            if not isinstance(col, dict) or set(col) != set(BASES) or not all(_finite_number(col[b]) for b in BASES):
                raise ValueError(f"{where}: {role} logodds position {j} must hold finite A, C, G, T values: {col!r}")


# ------------------------------------------------------------------ v2s hooks for refine_v2 (design "v2s rule")
FALLBACK_K = 15
LAMBDAS = (0, 0.05, 0.1, 0.2, 0.5)
FALLBACKS = ("v1", "pwm")
_rb = None


def _refine_boundaries():
    """The registered r5 module, loaded from this file's directory (a byte-identical copy sits next to refine_v2.py)."""
    global _rb
    if _rb is None:
        import importlib.util, pathlib
        spec = importlib.util.spec_from_file_location("rb_v2s", pathlib.Path(__file__).with_name("refine_boundaries.py"))
        _rb = importlib.util.module_from_spec(spec); spec.loader.exec_module(_rb)
    return _rb


def make_score(params):
    """-> score(seq_oriented, pos, role), the refine_v2 boundary-score hook."""
    return lambda seq, pos, role: score(params, seq, pos, role)


def pwm_snap(params, seq, rc, x, strand, role, k, lam):
    """r5 snap with the ranking replaced: candidates = window-frame motif positions (r5 MOTIF) within +-k of x, or {x}
    if none; maximise score - lam*|p - x| (score read in transcript orientation: '-' sites on rc at L - p);
    ties -> smaller |p - x| -> lower window-frame coordinate."""
    rb = _refine_boundaries()
    ok = rb.MOTIF[(strand, role)]
    L = len(seq)
    cands = [p for p in range(max(0, x - k), min(L, x + k) + 1) if ok(seq, p)] or [x]
    def key(p):
        sc = score(params, seq, p, role) if strand == "+" else score(params, rc, L - p, role)
        return (-(sc - lam * abs(p - x)), abs(p - x), p)
    return min(cands, key=key)


def refine_gene_pwm(gene, seq, params, lam, k=FALLBACK_K):
    """The v2s `pwm` fallback: r5 refine_gene (roles from the first plan listing the CDS, chain_ok / contained revert,
    mixed-strand rule, UTRs and phase untouched) with snap replaced by pwm_snap. seq upper-case. -> (text, info)."""
    rb = _refine_boundaries()
    info = {"reverted": 0, "mixed_strand": 0}
    if gene == rb.EMPTY:
        return gene, info
    items, feats, plans = rb.parse_gene(gene)
    if ">" not in gene:
        return gene, info
    ptxt = gene.split(">", 1)[1]
    rl = rb.roles(feats, plans)
    if rb.mixed_strand(feats, plans):
        info["mixed_strand"] = 1
        return gene, info
    if not rl:
        return gene, info
    rc = None
    new = dict(feats)
    for n, r in rl.items():
        a, b, st = feats[n]
        if st == "-" and rc is None:
            rc = seq.translate(COMP)[::-1]
        new[n] = (pwm_snap(params, seq, rc, a, st, r["a"], k, lam), pwm_snap(params, seq, rc, b, st, r["b"], k, lam), st)
    if not rb.chain_ok(new, plans) or not rb.contained(new, rb.plan_roles(feats, plans)):
        info["reverted"] = 1 if new != feats else 0
        return gene, info
    out = []
    for q in items:
        if q[1] in rl:
            q = [str(new[q[1]][0]), q[1], str(new[q[1]][1])] + q[3:]
        out.append("|".join(q))
    return ";".join(out) + ">" + ptxt, info


def make_fallback(params, lam):
    """-> fallback(gene_text, seq_upper) -> gene_text, the refine_v2 fallback hook (`pwm`)."""
    return lambda gene, seq: refine_gene_pwm(gene, seq, params, lam)[0]


def hooks(params, lam, fallback):
    """Keyword arguments for refine_v2.refine_info_v2 at one grid point."""
    if fallback not in FALLBACKS:
        raise ValueError(f"fallback {fallback!r}")
    h = {"score": make_score(params), "lam": lam}
    if fallback == "pwm":
        h["fallback"] = make_fallback(params, lam)
    return h


def load_hooks(params_json_path):
    """The frozen v2s rule from its parameter file -> {} when the selection was unsuccessful (v2 unchanged), else
    {"score", "lam"} (+ "fallback" for the pwm fallback); pass as refine_v2.refine_info_v2(gsf, seq, 50, **hooks)."""
    p = load_params(params_json_path)
    sel = p.get("selection")
    if not isinstance(sel, dict) or sel.get("status") not in ("selected", "unsuccessful"):
        raise ValueError(f"{params_json_path}: no valid selection block")
    if sel["status"] == "unsuccessful":
        return {}
    lam, fb = sel.get("lam"), sel.get("fallback")
    if not _finite_number(lam) or lam not in LAMBDAS:
        raise ValueError(f"{params_json_path}: lambda {lam!r} is not a design grid value {LAMBDAS}")
    if not isinstance(fb, str) or fb not in FALLBACKS:
        raise ValueError(f"{params_json_path}: fallback {fb!r} is not one of {FALLBACKS}")
    return hooks(p, lam, fb)


def read_junctions(path, scope):
    """-> (donor contexts, acceptor contexts) from extract_junctions.py output. scope 'cds' = cds_flanked == 1 only,
    'all' = every junction."""
    if scope not in ("cds", "all"):
        raise ValueError(f"scope {scope!r}")
    d, a = [], []
    with open(path) as fh:
        head = fh.readline().rstrip("\n").split("\t")
        ix = {k: i for i, k in enumerate(head)}
        for line in fh:
            r = line.rstrip("\n").split("\t")
            if scope == "cds" and r[ix["cds_flanked"]] != "1":
                continue
            (d if r[ix["type"]] == "donor" else a).append(r[ix["context"]])
    return d, a


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--junctions", required=True)
    f.add_argument("--summary", required=True, help="extract_summary.json (background_freq)")
    f.add_argument("--scope", required=True, choices=("cds", "all"))
    f.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    summ = json.load(open(args.summary))
    d, a = read_junctions(args.junctions, args.scope)
    meta = {"junctions_sha256": sha(args.junctions), "summary_sha256": sha(args.summary), "scope": args.scope,
            "n_donor": len(d), "n_acceptor": len(a),
            "design": "DESIGN_BOUNDARY_REFINE_V2_20261116.md 3e736d83cac7e7e452fa5a2914b26f50930529e293f5ba4423b95f2d13ac92da"}
    p = fit(d, a, summ["background_freq"], meta)
    h = save_params(p, args.out)
    print(args.out, h)
    for role in ("donor", "acceptor"):
        m = p[role]
        print(role, "n", min(m["n"]), max(m["n"]), "IC bits", " ".join(f"{x:.2f}" for x in m["info_bits"]),
              "total", round(sum(m["info_bits"]), 2))


if __name__ == "__main__":
    sys.exit(main())
