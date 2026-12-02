"""PLAN.md D1 analysis. usage: analyze_dna_dep.py OUT_DIR"""
import collections, json, math, sys
import numpy as np
assert json.load(open(sys.argv[1] + "/CHECK.json"))["ok"] is True, "capture did not reproduce the epoch-22 records"
recs = [json.loads(l) for l in open(sys.argv[1] + "/records.jsonl")]
by = collections.defaultdict(dict)
for r in recs:
    if r["novel"]:
        by[(r["set"], r["locus"], r["ord"])][r["cond"]] = r
rs = np.random.RandomState(20261201)


def boot(vals_by_locus):
    loci = sorted(l for l in vals_by_locus if vals_by_locus[l])
    if not loci:
        return None
    est = float(np.mean([v for l in loci for v in vals_by_locus[l]]))
    bs = []
    for _ in range(2000):
        pick = [loci[i] for i in rs.randint(0, len(loci), len(loci))]
        bs.append(np.mean([x for l in pick for x in vals_by_locus[l]]))
    return {"mean": est, "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "n": sum(len(vals_by_locus[l]) for l in loci), "loci": len(loci)}


def directional(d, s):
    """PLAN D1 primary: [p_{+s}(d+s) - p_{+s}(d-s)] - [p_{-s}(d+s) - p_{-s}(d-s)], halved. 0 for any response that does
    not depend on the direction of the shift; +1 for perfect tracking in both directions."""
    last = d["orig"]["digits"][-1]
    if not (0 <= last - s and last + s <= 9):
        return None
    pp = d[f"shift+{s}"]["p_last3"][-1]; pm = d[f"shift-{s}"]["p_last3"][-1]
    return 0.5 * ((pp[last + s] - pp[last - s]) - (pm[last + s] - pm[last - s]))


res = {}
for st in ("train", "valid"):
    R = {}
    for name, keep in (("all", lambda o: True), ("first_coordinate_clean_prefix", lambda o: o == 0),
                       ("later_coordinates_conflicting_context", lambda o: o > 0)):
        pooled = collections.defaultdict(list); per = {}
        for s in (1, 2, 3):
            v = collections.defaultdict(list)
            for (a, locus, o), d in by.items():
                if a != st or not keep(o):
                    continue
                x = directional(d, s)
                if x is not None:
                    v[locus].append(x); pooled[locus].append(x)
            per[f"s{s}"] = boot(v)
        R[f"directional_{name}"] = {"pooled_s1to3": boot(pooled), **per}
    for s in (1, 2, 3, 4, 5, -1, -2, -3):
        c = f"shift{s:+d}"; T = collections.defaultdict(list); TV = collections.defaultdict(list); drop = collections.defaultdict(list)
        for (a, locus, _), d in by.items():
            if a != st:
                continue
            o, sh = d["orig"], d[c]
            last = o["digits"][-1]; po = np.array(o["p_last3"][-1]); ps = np.array(sh["p_last3"][-1])
            TV[locus].append(0.5 * float(np.abs(po - ps).sum())); drop[locus].append(float(po[last] - ps[last]))
            if 0 <= last + s <= 9:
                T[locus].append(float(ps[last + s] - po[last + s]))
        R[c] = {"one_sided_tracking_descriptive": boot(T), "tv": boot(TV), "p_true_drop": boot(drop)}
    for fe in (1, 2, 3):
        for c in ("orig", "shuffle"):
            v = collections.defaultdict(list); acc = collections.defaultdict(list)
            for (a, locus, _), d in by.items():
                if a != st or len(d[c]["p_last3"]) < fe:
                    continue
                p = d[c]["p_last3"][-fe]; t = d[c]["digits"][-fe]
                v[locus].append(math.log(max(p[t], 1e-300))); acc[locus].append(float(int(np.argmax(p)) == t))
            R[f"lnp_true_fromend{fe}_{c}"] = boot(v); R[f"acc_fromend{fe}_{c}"] = boot(acc)
    res[st] = R
ci = [res[s]["directional_all"]["pooled_s1to3"]["ci95"] for s in ("train", "valid")]
res["reading"] = ("directional response to base-level shifts" if all(c[0] > 0 for c in ci) else
                  "negligible (upper bounds below 0.02)" if all(c[1] < 0.02 for c in ci) else
                  "not detected, not shown negligible" if all(c[0] <= 0 for c in ci) else "mixed")
print(json.dumps(res, indent=1))
