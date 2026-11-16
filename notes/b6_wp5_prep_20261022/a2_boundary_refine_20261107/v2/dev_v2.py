"""Dev run (exploratory): v2 vs v1 (frozen r5, k 15) vs identity on TRAIN-split P records only.
usage: dev_v2.py RECORDS ROWS [K ...]"""
import collections, json, sys, importlib.util, pathlib
spec = importlib.util.spec_from_file_location("refine_v2", pathlib.Path(__file__).with_name("refine_v2.py"))
v2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v2); rb = v2.rb
cds = lambda g: {v for _, f, _ in rb.parse_gsf(g) for n, v in f.items() if n.startswith("CDS")}
bnd = lambda c: {("a", a, s) for a, b, s in c} | {("b", b, s) for a, b, s in c}
rows = {json.loads(l)["rn"]: json.loads(l) for l in open(sys.argv[2])}
recs = [r for r in map(json.loads, open(sys.argv[1])) if r["set"] == "train"]
assert len(recs) == 24
for K in [int(x) for x in sys.argv[3:]] or [50]:
    T = collections.Counter(); info = collections.Counter()
    for r in recs:
        row = rows[r["rn"]]; ref = cds(row["gff"]); T["ref_b"] += len(bnd(ref)); T["ref_bp"] += sum(b - a for a, b, _ in ref)
        if r["parity"]["status"] != "non-empty-valid":
            continue
        g = r["parity"]["gsf_normalized"]; ri = v2.refine_info_v2(g, row["sequence"], K)
        info.update({k: v for k, v in ri.items() if k != "gsf"})
        for lab, t in (("id", g), ("v1", rb.refine(g, row["sequence"], 15)), ("v2", ri["gsf"])):
            c = cds(t); T[lab + "_b"] += len(bnd(c)); T[lab + "_bm"] += len(bnd(c) & bnd(ref))
            T[lab + "_iv"] += len(c); T[lab + "_ivm"] += len(c & ref)
            P = {s: set() for s in "+-"}; R = {s: set() for s in "+-"}
            for a, b, s in c: P[s].update(range(a, b))
            for a, b, s in ref: R[s].update(range(a, b))
            T[lab + "_tp"] += sum(len(P[s] & R[s]) for s in "+-"); T[lab + "_pbp"] += sum(len(P[s]) for s in "+-")
    out = {"K": K, "info": dict(info)}
    for lab in ("id", "v1", "v2"):
        out[lab] = {"b_prec": round(T[lab + "_bm"] / max(1, T[lab + "_b"]), 4), "b_rec": round(T[lab + "_bm"] / T["ref_b"], 4),
                    "iv_prec": round(T[lab + "_ivm"] / max(1, T[lab + "_iv"]), 4),
                    "bp_prec": round(T[lab + "_tp"] / max(1, T[lab + "_pbp"]), 4), "bp_rec": round(T[lab + "_tp"] / T["ref_bp"], 4)}
    print(json.dumps(out))
