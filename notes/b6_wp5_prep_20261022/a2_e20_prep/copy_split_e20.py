import json, collections
for e in ("e20",):
    recs = [json.loads(l) for l in open(e + ".records.jsonl")]
    agg = collections.defaultdict(lambda: [0, 0])
    seen = collections.defaultdict(set); cur = []
    for r in recs:
        if "from_end" not in r:
            continue
        cur.append(r)
        if r["from_end"] == 1:
            num = "".join(str(x["true"]) for x in cur)
            kind = "copy" if num in seen[r["locus"]] else "novel"
            seen[r["locus"]].add(num)
            for x in cur:
                if x["from_end"] <= 3:
                    a = agg[(r["set"], kind, x["from_end"])]; a[0] += x["dig_hit"]; a[1] += 1
            cur = []
    for st in ("train", "valid"):
        print(e, st, " | ".join("%s fe%d %.3f (n %d)" % (k, f, agg[(st, k, f)][0] / max(1, agg[(st, k, f)][1]), agg[(st, k, f)][1])
                                for k in ("novel", "copy") for f in (1, 2, 3)))
