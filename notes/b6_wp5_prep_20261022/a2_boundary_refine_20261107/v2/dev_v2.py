"""Dev run (exploratory): v2 vs v1 (frozen r5, k 15) vs identity on TRAIN-split P records only.
usage: dev_v2.py RECORDS ROWS [K ...]
Metrics use the registered r5 evaluator; undefined ratios are JSON null."""
import collections, json, sys, importlib.util, pathlib
spec = importlib.util.spec_from_file_location("refine_v2", pathlib.Path(__file__).with_name("refine_v2.py"))
v2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v2); rb = v2.rb
spec = importlib.util.spec_from_file_location("eval_refine", pathlib.Path(__file__).with_name("eval_refine.py"))
er = importlib.util.module_from_spec(spec); spec.loader.exec_module(er)
rows = {json.loads(l)["rn"]: json.loads(l) for l in open(sys.argv[2])}
recs = [r for r in map(json.loads, open(sys.argv[1])) if r["set"] == "train"]
assert len(recs) == 24
for K in [int(x) for x in sys.argv[3:]] or [50]:
    pairs = {lab: [] for lab in ("id", "v1", "v2")}; info = collections.Counter()
    for r in recs:
        row = rows[r["rn"]]; ref = er.cds(row["gff"])
        texts = dict.fromkeys(pairs, "")
        if r["parity"]["status"] == "non-empty-valid":
            g = r["parity"]["gsf_normalized"]; ri = v2.refine_info_v2(g, row["sequence"], K)
            info.update({k: v for k, v in ri.items() if k != "gsf"})
            texts.update(id=g, v1=rb.refine(g, row["sequence"], 15), v2=ri["gsf"])
        for lab, text in texts.items():
            pairs[lab].append((er.cds(text), ref))
    out = {"K": K, "info": dict(info)}
    keys = {"b_prec": "boundary_precision", "b_rec": "boundary_recall", "iv_prec": "interval_precision",
            "bp_prec": "cds_bp_precision", "bp_rec": "cds_bp_recall"}
    for lab in ("id", "v1", "v2"):
        m = er.metrics(pairs[lab])
        out[lab] = {key: round(m[name], 4) if m[name] is not None else None for key, name in keys.items()}
    print(json.dumps(out))
