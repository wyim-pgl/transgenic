import json, sys, statistics as S, random
recs = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
key = sys.argv[2] if len(sys.argv) > 2 else "arm"
def auc(pos, neg):   # P(score_pos > score_neg); scores = p_empty, pos = empty tiles
    n = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg); return n / (len(pos) * len(neg))
def boot_lb(d, B=2000, seed=20261024):
    rng = random.Random(seed); m = []
    for _ in range(B):
        x = [d[rng.randrange(len(d))] for _ in d]; m.append(sum(x) / len(x))
    m.sort(); return m[int(0.025 * B)], m[int(0.975 * B)]
for a in sorted({r[key] for r in recs}, key=str):
    G = [r for r in recs if r[key] == a and "real" in r]
    E = [r for r in recs if r[key] == a and r.get("set") == "empty_control"]
    gap = [r["real"]["lp_ref_mean"] - r["shuffled"]["lp_ref_mean"] for r in G]
    lo, hi = boot_lb(gap)
    pe_gene = [r["real"]["p_empty"] for r in G]
    pe_shuf = [r["shuffled"]["p_empty"] for r in G]
    out = {"ckpt": a, "n_gene": len(G), "gap_mean_nats_tok": round(S.mean(gap), 4), "gap_95ci": (round(lo, 4), round(hi, 4)),
           "real_better": f"{sum(g > 0 for g in gap)}/{len(gap)}", "lp_ref_real": round(S.mean(r['real']['lp_ref_mean'] for r in G), 4),
           "p_empty_gene_med": round(S.median(pe_gene), 3), "p_empty_gene_range": (round(min(pe_gene), 2), round(max(pe_gene), 2)),
           "corr_p_empty_real_vs_shuffled_same_tile": None}
    if E:
        pe_emp = [r["p_empty"] for r in E]
        out.update({"n_empty": len(E), "p_empty_emptytile_med": round(S.median(pe_emp), 3), "AUC_empty_vs_gene": round(auc(pe_emp, pe_gene), 3)})
    print(json.dumps(out))
