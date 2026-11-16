"""Evaluate refine_boundaries.refine on P (parity) outputs of a decision_audit records.jsonl (train and valid
separately). Metrics vs reference CDS (window frame, same strand):
  boundary exact: CDS starts (a) and ends (b) as (kind, pos, strand) sets; recall = matched / reference,
                  precision = matched / predicted
  interval exact: CDS (a, b, strand) sets
  dist_median:    median over predicted boundaries of |pos - nearest same-kind same-strand reference boundary|
  cds_bp:         strand-aware CDS base precision / recall over all windows of the split (empty/invalid -> 0 bp)
usage: python3 -I eval_refine.py RECORDS_JSONL DIAG_ROWS_JSONL K [K ...]   (K = 0 is the unrefined output)
"""
import importlib.util, json, pathlib, statistics, sys
spec = importlib.util.spec_from_file_location("rb", pathlib.Path(__file__).with_name("refine_boundaries.py"))
rb = importlib.util.module_from_spec(spec); spec.loader.exec_module(rb)


def cds(g):
    out = set()
    for gene in (g or "").split("<gene>"):
        for q in (x.split("|") for x in gene.split(">")[0].split(";")):
            if len(q) >= 4 and q[0].isdigit() and q[1].startswith("CDS"):
                out.add((int(q[0]), int(q[2]), q[3]))
    return out


def metrics(pairs):
    t = dict(bm=0, bp=0, br=0, im=0, ip=0, ir=0, tp=0, pb=0, rb=0); d = []
    for pc, rc in pairs:
        pb = {("a", a, s) for a, b, s in pc} | {("b", b, s) for a, b, s in pc}
        rbd = {("a", a, s) for a, b, s in rc} | {("b", b, s) for a, b, s in rc}
        t["bm"] += len(pb & rbd); t["bp"] += len(pb); t["br"] += len(rbd)
        t["im"] += len(pc & rc); t["ip"] += len(pc); t["ir"] += len(rc)
        for kind, x, s in pb:
            c = [y for k2, y, s2 in rbd if k2 == kind and s2 == s]
            if c:
                d.append(min(abs(x - y) for y in c))
        P = {s: set() for s in "+-"}; R = {s: set() for s in "+-"}
        for a, b, s in pc: P[s].update(range(a, b))
        for a, b, s in rc: R[s].update(range(a, b))
        t["tp"] += sum(len(P[s] & R[s]) for s in "+-"); t["pb"] += sum(len(P[s]) for s in "+-")
        t["rb"] += sum(len(R[s]) for s in "+-")
    f = lambda x, y: round(x / y, 4) if y else None
    return {"boundary_recall": f(t["bm"], t["br"]), "boundary_precision": f(t["bm"], t["bp"]),
            "boundary_matched": t["bm"], "interval_recall": f(t["im"], t["ir"]),
            "interval_precision": f(t["im"], t["ip"]), "interval_matched": t["im"],
            "dist_median": statistics.median(d) if d else None,
            "cds_bp_precision": f(t["tp"], t["pb"]), "cds_bp_recall": f(t["tp"], t["rb"])}


def main():
    recs = [json.loads(l) for l in open(sys.argv[1])]
    rows = {json.loads(l)["rn"]: json.loads(l) for l in open(sys.argv[2])}
    out = {}
    for k in map(int, sys.argv[3:]):
        for st in ("train", "valid"):
            pairs = []
            for r in recs:
                if r["set"] != st:
                    continue
                row = rows[r["rn"]]
                o = r["parity"]
                g = rb.refine(o["gsf_normalized"], row["sequence"], k) if o["status"] == "non-empty-valid" else ""
                pairs.append((cds(g), cds(row["gff"])))
            out[f"k{k}/{st}"] = metrics(pairs)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
