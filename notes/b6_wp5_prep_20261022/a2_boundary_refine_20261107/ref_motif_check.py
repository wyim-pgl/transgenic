"""Step 1 (references only, no predictions): do reference CDS boundaries in diag_rows show canonical motifs in the
window frame (0-based half-open [a, b), sequence as stored)? Counts per boundary kind and strand.
usage: python3 -I ref_motif_check.py DIAG_ROWS_JSONL"""
import json, sys, collections
RC = str.maketrans("ACGTN", "TGCAN")
rc = lambda s: s.translate(RC)[::-1]
def cds_by_tx(gff):
    """-> list of (strand, [CDS (a, b)] sorted by a) per transcript plan."""
    out = []
    for gene in gff.split("<gene>"):
        if ">" not in gene: continue
        feats, plans = gene.split(">", 1)
        F = {}
        for p in feats.split(";"):
            q = p.split("|")
            if len(q) >= 4 and q[0].isdigit(): F[q[1]] = (int(q[0]), int(q[2]), q[3])
        for pl in plans.split(";"):
            c = sorted(F[n][:2] for n in pl.split("|") if n.startswith("CDS") and n in F)
            st = {F[n][2] for n in pl.split("|") if n in F}
            if c and len(st) == 1: out.append((st.pop(), c))
    return out
C = collections.Counter(); seen = set()
for l in open(sys.argv[1]):
    r = json.loads(l); s = r["sequence"].upper()
    for strand, c in cds_by_tx(r["gff"]):
        for i, (a, b) in enumerate(c):
            first, last = i == 0, i == len(c) - 1
            key = (r["rn"], strand, a, b, first, last)
            if key in seen: continue
            seen.add(key)
            if strand == "+":
                if not first: C[("+", "acceptor seq[a-2:a]", s[a-2:a])] += 1
                if not last: C[("+", "donor seq[b:b+2]", s[b:b+2])] += 1
                if first: C[("+", "start seq[a:a+3]", s[a:a+3])] += 1
                if last: C[("+", "stop seq[b-3:b]", s[b-3:b])] += 1; C[("+", "stop seq[b:b+3]", s[b:b+3])] += 1
            else:  # transcript runs high -> low; report motifs in transcript sense
                if not last: C[("-", "acceptor rc(seq[b:b+2])", rc(s[b:b+2]))] += 1
                if not first: C[("-", "donor rc(seq[a-2:a])", rc(s[a-2:a]))] += 1
                if last: C[("-", "start rc(seq[b-3:b])", rc(s[b-3:b]))] += 1
                if first: C[("-", "stop rc(seq[a:a+3])", rc(s[a:a+3]))] += 1; C[("-", "stop rc(seq[a-3:a])", rc(s[a-3:a]))] += 1
kinds = sorted({k[:2] for k in C})
for k in kinds:
    tot = sum(v for kk, v in C.items() if kk[:2] == k)
    top = sorted(((v, kk[2]) for kk, v in C.items() if kk[:2] == k), reverse=True)[:4]
    print(f"{k[0]} {k[1]:28s} n={tot:4d} top: " + ", ".join(f"{m}:{v}" for v, m in top))
