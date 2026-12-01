"""Exploratory (NON-SCORING): novel-number last-digit accuracy per split with an exact Clopper-Pearson two-sided 95 %
interval, from e22.records.jsonl (same novel/copy split as copy_split_e22.py). usage: last_digit_ci_e22.py RECORDS"""
import collections, json, math, sys


def binom_cdf(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def bisect(f, lo=0.0, hi=1.0):
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) else (lo, mid)
    return (lo + hi) / 2


def clopper_pearson(k, n, alpha=0.05):
    lower = 0.0 if k == 0 else bisect(lambda p: 1 - binom_cdf(k - 1, n, p) < alpha / 2)
    upper = 1.0 if k == n else bisect(lambda p: binom_cdf(k, n, p) >= alpha / 2)
    return lower, upper


hits = collections.defaultdict(lambda: [0, 0]); seen = collections.defaultdict(set); cur = []
for line in open(sys.argv[1]):
    r = json.loads(line)
    if "from_end" not in r:
        continue
    cur.append(r)
    if r["from_end"] == 1:
        num = "".join(str(x["true"]) for x in cur)
        if num not in seen[r["locus"]]:
            hits[r["set"]][0] += r["dig_hit"]; hits[r["set"]][1] += 1
        seen[r["locus"]].add(num)
        cur = []
out = {}
for st in ("train", "valid"):
    k, n = hits[st]
    if n == 0:
        raise SystemExit(f"no novel numbers in split {st}")
    lo, hi = clopper_pearson(k, n)
    out[st] = {"k": k, "n": n, "acc": k / n, "ci95": [lo, hi],
               "reading": "above chance" if lo > 0.10 else ("at chance" if hi >= 0.10 else "below chance")}
out["above_chance_both"] = all(out[s]["reading"] == "above chance" for s in ("train", "valid"))
print(json.dumps(out, indent=1))
