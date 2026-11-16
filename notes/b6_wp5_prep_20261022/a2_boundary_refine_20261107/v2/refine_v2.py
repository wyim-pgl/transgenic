"""Post-hoc CDS boundary refinement, rule family v2 (exploratory, NON-SCORING).
Specification: DESIGN_BOUNDARY_REFINE_V2_20261116.md draft 3 (sha256 3e736d83...), section "v2 rule".
Per gene, per transcript plan (5'->3' CDS chain): every CDS boundary gets the v1 motif positions within +-K of its
predicted coordinate (none -> the predicted coordinate); the chain chosen is an ORF (ATG first codon, stop only as last
codon, length % 3 == 0, start/stop codons inside the first/last CDS) with the best objective: by default minimal total
displacement, tie -> smallest genomic coordinate tuple. Plans are processed in listed order with earlier-fixed features
locked. If a plan has no ORF chain the gene takes the registered v1 output (refine_boundaries r5, k = 15). UTR ends that
abutted a same-strand CDS end in the same plan follow it; an ambiguous, empty or newly overlapping UTR reverts the gene to its
original text. A plan listing no CDS is non-coding and exempt from the ORF requirement (amendment 2); a plan
listing a CDS twice has no chain. Phase fields are never rewritten. - strand plans are searched on the reverse complement.
The optional score(seq_oriented, pos, role) and lam turn the objective into sum(score) - lam * displacement (v2s).
"""
import importlib.util, pathlib

_spec = importlib.util.spec_from_file_location("rb", pathlib.Path(__file__).with_name("refine_boundaries.py"))
rb = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(rb)

K_DEFAULT = 50
V1_K = 15
STOPS = ("TAA", "TAG", "TGA")
_COMP = str.maketrans("ACGTN", "TGCAN")
PHASE = {"A": 0, "B": 1, "C": 2}


def revcomp(seq):
    return seq.translate(_COMP)[::-1]


def candidates(seq, x, role, K):
    """Motif positions of `role` on the + oriented seq within [x - K, x + K] (clipped to [0, len]); none -> [x]."""
    ok = rb.MOTIF[("+", role)]
    c = [p for p in range(max(0, x - K), min(len(seq), x + K) + 1) if ok(seq, p)]
    return c or [x]


def best_chain(seq, ex, cand, score=None, lam=1.0, gkey=None):
    """ex = original [(a, b)] of the plan's CDS on the + oriented seq, in transcript order; cand = [(A, B)] candidate
    lists per CDS. -> the ORF chain [(a, b)] minimising (-(sum score - lam * displacement), displacement, gkey(chain)),
    or None. gkey maps a chain prefix to its genomic coordinate tuple (default: the oriented coordinates)."""
    n = len(ex)
    gkey = gkey or (lambda ch: tuple(x for ab in ch for x in ab))
    sc = score or (lambda s, p, r: 0.0)
    layer = {(None, ""): ((0.0, 0, ()), 0.0, [])}          # (prev_b, carry) -> (key, score_sum, chain)
    for i, (a0, b0) in enumerate(ex):
        ra, rb_ = ("start" if i == 0 else "acceptor"), ("stop" if i == n - 1 else "donor")
        need = 6 if n == 1 else (3 if i in (0, n - 1) else 1)
        nxt = {}
        for (pb, carry), (key, ssum, chain) in layer.items():
            for a in cand[i][0]:
                if pb is not None and a < pb:
                    continue
                for b in cand[i][1]:
                    if b - a < need:
                        continue
                    full = carry + seq[a:b]
                    m = len(full) // 3 * 3
                    cod = [full[j:j + 3] for j in range(0, m, 3)]
                    if i == 0 and full[:3] != "ATG":
                        continue
                    if i == n - 1:
                        if len(full) % 3 or not cod or cod[-1] not in STOPS or any(c in STOPS for c in cod[:-1]):
                            continue
                    elif any(c in STOPS for c in cod):
                        continue
                    s2 = ssum + sc(seq, a, ra) + sc(seq, b, rb_)
                    disp = key[1] + abs(a - a0) + abs(b - b0)
                    ch = chain + [(a, b)]
                    val = ((-(s2 - lam * disp), disp, gkey(ch)), s2, ch)
                    st = (b, full[m:])
                    if st not in nxt or val[0] < nxt[st][0]:
                        nxt[st] = val
        layer = nxt
        if not layer:
            return None
    return min(layer.values(), key=lambda v: v[0])[2]


def apply_utr(feats, new, plans, cds):
    """UTR rule. feats/new = {name: (a, b, strand)} before/after CDS refinement; cds = CDS feature names; every other
    feature is a UTR. -> (features with linked UTR ends moved, "ok") or (None, "utr_ambiguous" | "utr_revert")."""
    links = {}
    pairs = set()
    for pl in plans:
        us = [n for n in pl if n in feats and n not in cds]
        cs = [n for n in pl if n in cds]
        for u in us:
            for c in cs:
                pairs.add((u, c))                 # the overlap check covers every within-plan pair
                if feats[u][2] != feats[c][2]:    # links need the same strand
                    continue
                if feats[u][1] == feats[c][0]:
                    links.setdefault((u, 1), set()).add(new[c][0])
                if feats[u][0] == feats[c][1]:
                    links.setdefault((u, 0), set()).add(new[c][1])
    if any(len(t) > 1 for t in links.values()):
        return None, "utr_ambiguous"
    out = dict(new)
    for (u, end), t in links.items():
        v = list(out[u]); v[end] = next(iter(t)); out[u] = tuple(v)
    ov = lambda f, u, c: f[u][0] < f[c][1] and f[c][0] < f[u][1]
    if any(out[n][0] >= out[n][1] for n in out if n not in cds):
        return None, "utr_revert"
    if any(ov(out, u, c) and not ov(feats, u, c) for u, c in pairs):
        return None, "utr_revert"
    return out, "ok"


def _overlaps(feats, plans, cds):
    """-> (within, cross): 1 if some UTR overlaps a CDS listed in the same plan / only in different plans."""
    ov = lambda u, c: feats[u][0] < feats[c][1] and feats[c][0] < feats[u][1]
    same = {(u, c) for pl in plans for u in pl for c in pl if u in feats and u not in cds and c in cds}
    allp = {(u, c) for u in feats if u not in cds for c in cds}
    return int(any(ov(u, c) for u, c in same)), int(any(ov(u, c) for u, c in allp - same))


def _phase_mismatch(items, feats, plans):
    """1 if a CDS's stored phase letter differs from the phase implied by its first listing plan's chain."""
    letter = {q[1]: q[4] for q in items if len(q) > 4}
    seen = set()
    for pl in plans:
        cds = [n for n in pl if n in feats and n.startswith("CDS")]
        if not cds:
            continue
        cum = 0
        for n in sorted(cds, key=lambda n: feats[n][0], reverse=(feats[cds[0]][2] == "-")):
            if n not in seen:
                seen.add(n)
                if letter.get(n) in PHASE and PHASE[letter[n]] != (3 - cum % 3) % 3:
                    return 1
            cum += feats[n][1] - feats[n][0]
    return 0


def _search(feats, plans, seq, K, score, lam):
    """-> ({cds: (a, b, strand)} for every plan-listed CDS, lock_fail) ; (None, lock_fail) if a plan has no ORF chain."""
    L = len(seq)
    rc = None
    new = {}
    for pl in plans:
        cds = [n for n in pl if n in feats and n.startswith("CDS")]
        if not cds:                               # a plan listing no CDS is non-coding: exempt (design amendment 2)
            continue
        if len(set(cds)) != len(cds):             # a CDS listed twice cannot form a chain
            return None, int(any(n in new for n in cds))
        minus = feats[cds[0]][2] == "-"
        if minus and rc is None:
            rc = revcomp(seq)
        s = rc if minus else seq
        ori = (lambda ab: (L - ab[1], L - ab[0])) if minus else (lambda ab: tuple(ab))
        order = sorted(cds, key=lambda n: feats[n][0], reverse=minus)
        n = len(order)
        ex, cand, locked = [], [], False
        for i, name in enumerate(order):
            a0, b0 = ori(feats[name][:2])
            A = candidates(s, a0, "start" if i == 0 else "acceptor", K)
            B = candidates(s, b0, "stop" if i == n - 1 else "donor", K)
            if name in new:                       # fixed by an earlier plan: must be a candidate for this plan's role
                locked = True
                fa, fb = ori(new[name][:2])
                A, B = ([fa] if fa in A else []), ([fb] if fb in B else [])
            ex.append((a0, b0)); cand.append((A, B))
        gkey = (lambda ch: tuple(x for a, b in reversed(ch) for x in (L - b, L - a))) if minus else None
        ch = best_chain(s, ex, cand, score, lam, gkey) if all(A and B for A, B in cand) else None
        if ch is None:
            return None, int(locked)
        for name, ab in zip(order, ch):
            new[name] = ori(ab) + (feats[name][2],)
    return new, 0


def refine_gene_v2(gene, seq, K=K_DEFAULT, score=None, lam=1.0, fallback=None):
    """-> (gene_text, info). seq must be upper-case. fallback(gene, seq) -> gene text replaces the v1 fallback (v2s)."""
    info = {"status": "unchanged", "lock_fail": 0, "mixed_strand": 0, "utr_ambiguous": 0, "utr_revert": 0,
            "role_conflicts": 0, "utr_overlap_within_original": 0, "utr_overlap_cross_original": 0,
            "utr_overlap_within_returned": 0, "utr_overlap_cross_returned": 0,
            "phase_mismatch_original": 0, "phase_mismatch_returned": 0}
    if gene == rb.EMPTY:
        info["status"] = "empty"
        return gene, info
    items, feats, plans = rb.parse_gene(gene)
    if ">" not in gene:
        return gene, info
    ptxt = gene.split(">", 1)[1]
    cds = {n for n in feats if n.startswith("CDS")}
    w, c = _overlaps(feats, plans, cds)
    pm = _phase_mismatch(items, feats, plans)
    info.update(utr_overlap_within_original=w, utr_overlap_cross_original=c, utr_overlap_within_returned=w,
                utr_overlap_cross_returned=c, phase_mismatch_original=pm, phase_mismatch_returned=pm)
    prl = rb.plan_roles(feats, plans)
    info["role_conflicts"] = sum(len({tuple(sorted(v.items())) for v in vs}) > 1 for vs in prl.values())
    if rb.mixed_strand(feats, plans):
        info["mixed_strand"] = 1
        return gene, info
    if not rb.roles(feats, plans):
        return gene, info
    found, lock_fail = _search(feats, plans, seq, K, score, lam)
    if found is None:
        info["status"], info["lock_fail"] = "v1_fallback", lock_fail
        text = fallback(gene, seq) if fallback else rb.refine_gene(gene, seq, V1_K)[0]
        new = rb.parse_gene(text)[1]
    else:
        info["status"] = "orf"
        new = dict(feats); new.update(found)
    out, st = apply_utr(feats, new, plans, cds)
    if out is None:
        info[st] = 1
        return gene, info
    w, c = _overlaps(out, plans, cds)
    info.update(utr_overlap_within_returned=w, utr_overlap_cross_returned=c,
                phase_mismatch_returned=_phase_mismatch(items, out, plans))
    txt = ";".join("|".join([str(out[q[1]][0]), q[1], str(out[q[1]][1])] + q[3:]) for q in items)
    return txt + ">" + ptxt, info


COUNTERS = ("lock_fail", "utr_ambiguous", "utr_revert", "role_conflicts", "utr_overlap_within_original",
            "utr_overlap_cross_original", "utr_overlap_within_returned", "utr_overlap_cross_returned",
            "phase_mismatch_original", "phase_mismatch_returned")


def refine_info_v2(gsf, seq, K=K_DEFAULT, score=None, lam=1.0, fallback=None):
    tot = dict({"gsf": gsf, "genes": 0, "orf": 0, "v1_fallback": 0, "unchanged": 0, "mixed_strand_genes": 0},
               **{k: 0 for k in COUNTERS})
    if not gsf:
        return tot
    seq = seq.upper()
    parts = []
    for g in gsf.split("<gene>"):
        t, i = refine_gene_v2(g, seq, K, score, lam, fallback)
        parts.append(t)
        if i["status"] != "empty":                # the <empty> sentinel is no gene; a gene without a plan is one
            tot["genes"] += 1
            tot[i["status"]] += 1
        tot["mixed_strand_genes"] += i["mixed_strand"]
        for k in COUNTERS:
            tot[k] += i[k]
    tot["gsf"] = "<gene>".join(parts)
    return tot


def refine_v2(gsf, seq, K=K_DEFAULT):
    return refine_info_v2(gsf, seq, K)["gsf"]
