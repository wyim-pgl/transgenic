"""Post-hoc CDS boundary refinement to DNA motifs (rule family v1; exploratory, NON-SCORING).
Window frame: 0-based half-open [a, b) on the stored window sequence; CDS includes the stop codon
(verified on references by ref_motif_check.py). Each CDS boundary moves to the nearest position within +-k bp where its
motif holds; tie -> the lower coordinate; no candidate -> unchanged. Roles come from the first transcript plan listing
the feature (transcript order: + ascending, - descending); terminal-codon containment is checked against the roles of
every plan listing the feature (r5):
  +  start a: seq[a:a+3]=ATG   stop b: seq[b-3:b] in TAA/TAG/TGA   acceptor a: seq[a-2:a]=AG   donor b: seq[b:b+2] in GT/GC
  -  start b: seq[b-3:b]=CAT   stop a: seq[a:a+3] in TTA/CTA/TCA   acceptor b: seq[b:b+2]=CT   donor a: seq[a-2:a] in AC/GC
If any transcript plan of a gene would then have an empty, reversed or overlapping CDS chain, or a terminal codon that
does not lie wholly inside its CDS (start or stop feature >= 3 bp; a feature that is both >= 6 bp), all CDS features of
that gene revert to the original. A gene with a plan whose CDS features are not all on one strand is left unchanged and
counted (mixed_strand_genes; r5). UTRs and phase fields are unchanged; refine_info also reports genes whose returned
CDS (refined, or original after a revert) overlaps a UTR of the same gene, CDS features with conflicting roles across plans (first plan wins), and reverts.
Malformed GSF raises GSFError (r5): every feature item (";"-separated, before ">") needs >= 4 "|" fields, ASCII-digit start and end,
strand "+" or "-", and a feature name unique within its gene; the "<empty>" sentinel is no gene and passes through. parse_gene is the single GSF feature parser.
"""


EMPTY = "<empty>"


class GSFError(ValueError):
    """Malformed GSF text."""


def _coord(x):
    if not (x.isascii() and x.isdigit()):
        raise GSFError(f"coordinate not an ASCII integer: {x[:40]!r}")
    try:
        return int(x)
    except ValueError as e:          # e.g. longer than sys.get_int_max_str_digits()
        raise GSFError(f"coordinate not convertible: {e}") from None


def parse_gene(gene):
    """-> (items, feats, plans): items = feature field lists in input order, feats = {name: (a, b, strand)},
    plans = [[name, ...], ...] (empty if the gene has no ">" part). Raises GSFError on malformed features."""
    ftxt, _, ptxt = gene.partition(">")
    items, feats = [], {}
    for f in (ftxt.split(";") if ftxt else []):
        q = f.split("|")
        if len(q) < 4:
            raise GSFError(f"feature with fewer than 4 fields: {f!r}")
        if q[3] not in ("+", "-"):
            raise GSFError(f"strand not + or -: {f!r}")
        if q[1] in feats:
            raise GSFError(f"duplicate feature name in gene: {q[1]!r}")
        feats[q[1]] = (_coord(q[0]), _coord(q[2]), q[3])
        items.append(q)
    plans = [pl.split("|") for pl in ptxt.split(";")] if ">" in gene else []
    return items, feats, plans


def parse_gsf(gsf):
    """-> list of parse_gene results over the "<gene>"-separated genes of gsf ("" and the "<empty>" sentinel -> no
    genes)."""
    return [parse_gene(g) for g in (gsf or "").split("<gene>") if g and g != EMPTY]


def in_window(gsf, length):
    """True when gsf parses and every feature coordinate lies in [0, length] (the window frame)."""
    try:
        genes = parse_gsf(gsf)
    except GSFError:
        return False
    return all(0 <= a <= length and 0 <= b <= length for _, feats, _ in genes for a, b, _ in feats.values())


def check_gsf(gsf):
    """True when every gene of gsf parses."""
    try:
        parse_gsf(gsf)
        return True
    except GSFError:
        return False

MOTIF = {
    ("+", "start"): (lambda s, x: s[x:x + 3] == "ATG"),
    ("+", "stop"): (lambda s, x: x >= 3 and s[x - 3:x] in ("TAA", "TAG", "TGA")),
    ("+", "acceptor"): (lambda s, x: x >= 2 and s[x - 2:x] == "AG"),
    ("+", "donor"): (lambda s, x: s[x:x + 2] in ("GT", "GC")),
    ("-", "start"): (lambda s, x: x >= 3 and s[x - 3:x] == "CAT"),
    ("-", "stop"): (lambda s, x: s[x:x + 3] in ("TTA", "CTA", "TCA")),
    ("-", "acceptor"): (lambda s, x: s[x:x + 2] == "CT"),
    ("-", "donor"): (lambda s, x: x >= 2 and s[x - 2:x] in ("AC", "GC")),
}


def snap(seq, x, strand, role, k):
    ok = MOTIF[(strand, role)]
    best = None
    for p in range(max(0, x - k), min(len(seq), x + k) + 1):
        if ok(seq, p) and (best is None or (abs(p - x), p) < (abs(best - x), best)):
            best = p
    return x if best is None else best


def roles(feats, plans):
    """-> {cds_name: {"a": role, "b": role}} from the first plan listing each CDS."""
    out = {}
    for pl in plans:
        cds = [n for n in pl if n in feats and n.startswith("CDS")]
        if not cds:
            continue
        strand = feats[cds[0]][2]
        order = sorted(cds, key=lambda n: feats[n][0], reverse=(strand == "-"))
        for i, n in enumerate(order):
            if n in out:
                continue
            first, last = i == 0, i == len(order) - 1
            if strand == "+":
                out[n] = {"a": "start" if first else "acceptor", "b": "stop" if last else "donor"}
            else:
                out[n] = {"b": "start" if first else "acceptor", "a": "stop" if last else "donor"}
    return out


def plan_roles(feats, plans):
    """-> {cds_name: [role dict per plan listing it]} (all plans; used to report conflicts)."""
    out = {}
    for pl in plans:
        r = roles(feats, [pl])
        for n, v in r.items():
            out.setdefault(n, []).append(v)
    return out


def contained(feats, prl):
    """prl = plan_roles(): every plan's roles for each CDS must leave room for its terminal codon(s)."""
    for n, rs in prl.items():
        a, b, _ = feats[n]
        need = max(3 * sum(v in ("start", "stop") for v in r.values()) for r in rs)
        if b - a < need:
            return False
    return True


def mixed_strand(feats, plans):
    return any(len({feats[n][2] for n in pl if n in feats and n.startswith("CDS")}) > 1 for pl in plans)


def chain_ok(feats, plans):
    for pl in plans:
        iv = sorted(feats[n][:2] for n in pl if n in feats and n.startswith("CDS"))
        if any(a >= b for a, b in iv) or any(iv[i][1] > iv[i + 1][0] for i in range(len(iv) - 1)):
            return False
    return True


def refine_gene(gene, seq, k):
    """-> (gene_text, info) with info = {reverted, role_conflicts, utr_overlap, mixed_strand}."""
    info = {"reverted": 0, "role_conflicts": 0, "utr_overlap": 0, "mixed_strand": 0}
    if gene == EMPTY:                # the empty-output sentinel passes through, as in r4
        return gene, info
    items, feats, plans = parse_gene(gene)
    if ">" not in gene:
        return gene, info
    ptxt = gene.split(">", 1)[1]
    rl = roles(feats, plans)
    utr = [v for n, v in feats.items() if "UTR" in n]
    overlap = lambda f: int(any(a < ub and ua < b for n, (a, b, _) in f.items() if n in rl for ua, ub, _ in utr))
    prl = plan_roles(feats, plans)
    info["role_conflicts"] = sum(len({tuple(sorted(v.items())) for v in vs}) > 1 for vs in prl.values())
    if mixed_strand(feats, plans):
        info["mixed_strand"] = 1
        info["utr_overlap"] = overlap(feats)   # unchanged gene: overlap of the returned (original) coordinates
        return gene, info
    if not rl:
        return gene, info
    new = dict(feats)
    for n, r in rl.items():
        a, b, st = feats[n]
        new[n] = (snap(seq, a, st, r["a"], k), snap(seq, b, st, r["b"], k), st)
    if not chain_ok(new, plans) or not contained(new, prl):
        info["reverted"] = 1 if new != feats else 0
        info["utr_overlap"] = overlap(feats)   # coordinates actually returned (original)
        return gene, info
    info["utr_overlap"] = overlap(new)
    out = []
    for q in items:
        if q[1] in rl:
            q = [str(new[q[1]][0]), q[1], str(new[q[1]][1])] + q[3:]
        out.append("|".join(q))
    return ";".join(out) + ">" + ptxt, info


def refine_info(gsf, seq, k):
    tot = {"gsf": gsf, "genes": 0, "reverted_genes": 0, "role_conflicts": 0, "utr_overlap_genes": 0,
           "mixed_strand_genes": 0}
    if not gsf:
        return tot
    seq = seq.upper()
    parts = []
    for g in gsf.split("<gene>"):
        t, i = refine_gene(g, seq, k)
        parts.append(t)
        tot["genes"] += ">" in g
        tot["reverted_genes"] += i["reverted"]; tot["role_conflicts"] += i["role_conflicts"]
        tot["utr_overlap_genes"] += i["utr_overlap"]; tot["mixed_strand_genes"] += i["mixed_strand"]
    tot["gsf"] = "<gene>".join(parts)
    return tot


def refine(gsf, seq, k):
    return refine_info(gsf, seq, k)["gsf"]
