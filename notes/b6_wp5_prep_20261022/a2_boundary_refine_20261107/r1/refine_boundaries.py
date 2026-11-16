"""Post-hoc CDS boundary refinement to DNA motifs (rule family v1; exploratory, NON-SCORING).
Window frame: 0-based half-open [a, b) on the stored window sequence; CDS includes the stop codon
(verified on references by ref_motif_check.py). Each CDS boundary moves to the nearest position within +-k bp where its
motif holds; tie -> the lower coordinate; no candidate -> unchanged. Roles come from the first transcript plan listing
the feature (transcript order: + ascending, - descending):
  +  start a: seq[a:a+3]=ATG   stop b: seq[b-3:b] in TAA/TAG/TGA   acceptor a: seq[a-2:a]=AG   donor b: seq[b:b+2] in GT/GC
  -  start b: seq[b-3:b]=CAT   stop a: seq[a:a+3] in TTA/CTA/TCA   acceptor b: seq[b:b+2]=CT   donor a: seq[a-2:a] in AC/GC
If any transcript plan of a gene would then have an empty, reversed or overlapping CDS chain, all CDS features of that
gene revert to the original. UTRs and phase fields are unchanged.
"""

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


def chain_ok(feats, plans):
    for pl in plans:
        iv = sorted(feats[n][:2] for n in pl if n in feats and n.startswith("CDS"))
        if any(a >= b for a, b in iv) or any(iv[i][1] > iv[i + 1][0] for i in range(len(iv) - 1)):
            return False
    return True


def refine_gene(gene, seq, k):
    if ">" not in gene:
        return gene
    ftxt, ptxt = gene.split(">", 1)
    items = [f.split("|") for f in ftxt.split(";")]
    feats = {q[1]: (int(q[0]), int(q[2]), q[3]) for q in items if len(q) >= 4 and q[0].isdigit()}
    plans = [pl.split("|") for pl in ptxt.split(";")]
    new = dict(feats)
    for n, r in roles(feats, plans).items():
        a, b, st = feats[n]
        new[n] = (snap(seq, a, st, r["a"], k), snap(seq, b, st, r["b"], k), st)
    if not chain_ok(new, plans):
        return gene
    out = []
    for q in items:
        if len(q) >= 4 and q[0].isdigit() and q[1] in roles(feats, plans):
            q = [str(new[q[1]][0]), q[1], str(new[q[1]][1])] + q[3:]
        out.append("|".join(q))
    return ";".join(out) + ">" + ptxt


def refine(gsf, seq, k):
    if not gsf:
        return gsf
    seq = seq.upper()
    return "<gene>".join(refine_gene(g, seq, k) for g in gsf.split("<gene>"))
