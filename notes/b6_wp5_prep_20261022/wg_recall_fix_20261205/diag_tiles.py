import json, re, sys, numpy as np
D = sys.argv[1]; L = 18585056; TL = 61440; ST = 30720
ref = np.zeros(L, bool)
for ln in open(f"{D}/ref_subset.cds_only.gff3"):
    f = ln.split("\t")
    if len(f) > 4 and f[2] == "CDS": ref[int(f[3]) - 1:int(f[4])] = True
def merged(p):
    a = np.zeros(L, bool)
    for ln in open(p):
        f = ln.split("\t")
        if len(f) > 4 and f[2] == "CDS": a[int(f[3]) - 1:int(f[4])] = True
    return a
pat = re.compile(r"(\d+)\|(CDS)\d*\|(\d+)\|[+-]")
anyp = re.compile(r"(\d+)\|\w+?\|(\d+)\|[+-]")
rows = [json.loads(l) for l in open(f"{D}/tiles_progress.jsonl")]
for mode in ("dn", "ev"):
    bins = np.zeros((8, 2)); maxends = []; ngenes = []; cov = np.zeros(L, bool); st = {}
    for r in rows:
        m = r if mode == "dn" else r["evidence_on"]
        st[m["status"]] = st.get(m["status"], 0) + 1
        ws = r["tile_idx"] * ST; we = min(ws + TL, L)
        if we - ws < TL: continue
        g = m["gsf_v2s"] if m["status"] == "non-empty-valid" else ""
        pr = np.zeros(TL, bool)
        for a, _, b in pat.findall(g): pr[int(a):int(b)] = True
        ends = [int(b) for _, b in anyp.findall(g)]
        me = max(ends) if ends else 0
        maxends.append(me); ngenes.append(g.count("<gene>") + (1 if g else 0))
        cov[ws:ws + me] = True
        rf = ref[ws:we]
        for i in range(8):
            s = slice(i * 7680, (i + 1) * 7680)
            bins[i, 0] += rf[s].sum(); bins[i, 1] += (rf[s] & pr[s]).sum()
    me = np.array(maxends)
    print(mode, "status", st)
    print(" max_end quantiles 10/25/50/75/90:", np.percentile(me, [10, 25, 50, 75, 90]).astype(int), " frac<30720:", round(float((me < ST).mean()), 3), " mean genes:", round(float(np.mean(ngenes)), 2))
    print(" per-tile CDS bp recall by tile-relative 7.68k bin:", np.round(bins[:, 1] / bins[:, 0], 3))
    mg = merged(f"{D}/transgenic_v2{'_ev' if mode=='ev' else ''}.cds_only.gff3")
    print(" ref CDS bp total", int(ref.sum()), " in uncovered (beyond every tile's max_end):", int((ref & ~cov).sum()), round(float((ref & ~cov).sum() / ref.sum()), 3))
    print(" merged recall covered:", round(float((ref & mg & cov).sum() / (ref & cov).sum()), 3), " uncovered:", round(float((ref & mg & ~cov).sum() / max(1, (ref & ~cov).sum())), 3), " overall:", round(float((ref & mg).sum() / ref.sum()), 3), " prec:", round(float((ref & mg).sum() / mg.sum()), 3))
