"""Evaluate refine_boundaries.refine on the P (parity) outputs of a completed decision_audit output dir (r5).
usage: python3 -I eval_refine.py OUT_DIR DIAG_ROWS_JSONL --rows-sha256 SHA --k K [K ...]
Exits 3 with an INCOMPLETE verdict unless VERDICT.json (an object) and records.jsonl are readable and PARITY_OK, every
record has str locus_id / set / species, int rn (null allowed for the pilot and empty sets only), parity.status in empty / non-empty-valid / invalid and parity.gsf_normalized
str (for non-empty-valid a non-empty GSF that refine_boundaries.parse_gsf accepts; str or null otherwise), every row has
int rn, str split / species, a non-empty str sequence and a str gff that parse_gsf accepts with every coordinate in
[0, len(sequence)], every train/valid non-empty-valid prediction has every coordinate in [0, len(its row's
sequence)] (else schema), locus_ids are unique, the set counts are exactly
the registered cohort (train 24, valid 12, pilot 12, empty 12; no other set) with len == VERDICT.n, the rows file is
readable with the given sha256 and unique rn, the train/valid record rn sets equal the rows' rn sets of each split
(one-to-one coverage, which also fixes each record's split), and each train/valid record's row matches its species.
Every K must be >= 0 (argparse error, exit 2, otherwise). Per split (train, valid) and per K (K = 0 is the unrefined
output) it reports integer counts and unrounded ratios vs reference CDS (window frame, same strand):
  boundary: CDS starts (a) and ends (b) as (kind, pos, strand) sets; interval: (a, b, strand) sets;
  dist_median over predicted boundaries with a same-kind same-strand reference boundary (dist_n used, dist_omitted not);
  cds bp: strand-aware base TP / predicted / reference over all windows of the split (empty/invalid -> 0 bp);
  refine_info totals (genes, reverted, role conflicts, refined CDS overlapping a UTR, mixed-strand genes left unchanged).
'helpful' for K vs 0 in a split: boundary recall strictly increases AND CDS bp precision and recall each drop by at most
0.01 absolute (exact fractions); any undefined required value -> False. helpful_both = train and valid helpful.
"""
import argparse, collections, hashlib, importlib.util, json, pathlib, statistics, sys
from fractions import Fraction

spec = importlib.util.spec_from_file_location("rb", pathlib.Path(__file__).with_name("refine_boundaries.py"))
rb = importlib.util.module_from_spec(spec); spec.loader.exec_module(rb)
EXPECT = {"train": 24, "valid": 12}
COHORT = {"train": 24, "valid": 12, "pilot": 12, "empty": 12}


def cds(g):
    return {v for _, feats, _ in rb.parse_gsf(g) for n, v in feats.items() if n.startswith("CDS")}


def ratio(x, y):
    return x / y if y else None


def metrics(pairs):
    t = collections.Counter(); d = []; omitted = 0
    for pc, rc in pairs:
        pb = {("a", a, s) for a, b, s in pc} | {("b", b, s) for a, b, s in pc}
        rbd = {("a", a, s) for a, b, s in rc} | {("b", b, s) for a, b, s in rc}
        t["boundary_matched"] += len(pb & rbd); t["boundary_pred"] += len(pb); t["boundary_ref"] += len(rbd)
        t["interval_matched"] += len(pc & rc); t["interval_pred"] += len(pc); t["interval_ref"] += len(rc)
        for kind, x, s in pb:
            c = [y for k2, y, s2 in rbd if k2 == kind and s2 == s]
            if c:
                d.append(min(abs(x - y) for y in c))
            else:
                omitted += 1
        P = {s: set() for s in "+-"}; R = {s: set() for s in "+-"}
        for a, b, s in pc: P[s].update(range(a, b))
        for a, b, s in rc: R[s].update(range(a, b))
        t["tp_bp"] += sum(len(P[s] & R[s]) for s in "+-"); t["pred_bp"] += sum(len(P[s]) for s in "+-")
        t["ref_bp"] += sum(len(R[s]) for s in "+-")
    m = {k: t[k] for k in ("boundary_matched", "boundary_pred", "boundary_ref", "interval_matched", "interval_pred",
                           "interval_ref", "tp_bp", "pred_bp", "ref_bp")}
    m.update(boundary_recall=ratio(t["boundary_matched"], t["boundary_ref"]),
             boundary_precision=ratio(t["boundary_matched"], t["boundary_pred"]),
             interval_recall=ratio(t["interval_matched"], t["interval_ref"]),
             interval_precision=ratio(t["interval_matched"], t["interval_pred"]),
             cds_bp_precision=ratio(t["tp_bp"], t["pred_bp"]), cds_bp_recall=ratio(t["tp_bp"], t["ref_bp"]),
             dist_median=statistics.median(d) if d else None, dist_n=len(d), dist_omitted=omitted)
    return m


def split_helpful(base, new):
    fr = lambda x, y: Fraction(x, y) if y else None
    v = {"br0": fr(base["boundary_matched"], base["boundary_ref"]), "br1": fr(new["boundary_matched"], new["boundary_ref"]),
         "p0": fr(base["tp_bp"], base["pred_bp"]), "p1": fr(new["tp_bp"], new["pred_bp"]),
         "r0": fr(base["tp_bp"], base["ref_bp"]), "r1": fr(new["tp_bp"], new["ref_bp"])}
    if any(x is None for x in v.values()):
        return {"helpful": False, "undefined": sorted(k for k, x in v.items() if x is None)}
    tol = Fraction(1, 100)
    crit = {"boundary_recall_up": v["br1"] > v["br0"], "bp_precision_drop_le_0.01": v["p0"] - v["p1"] <= tol,
            "bp_recall_drop_le_0.01": v["r0"] - v["r1"] <= tol}
    return {"helpful": all(crit.values()), "criteria": crit}


STATUSES = ("empty", "non-empty-valid", "invalid")
is_int = lambda v: isinstance(v, int) and not isinstance(v, bool)
NULL_RN_SETS = ("pilot", "empty")


def k_arg(x):
    k = int(x)
    if k < 0:
        raise argparse.ArgumentTypeError(f"k must be >= 0, got {k}")
    return k


def record_ok(r):
    """Field types consumed below; a non-empty-valid prediction must be a non-empty normalized GSF string."""
    if not (isinstance(r, dict) and isinstance(r.get("locus_id"), str) and isinstance(r.get("set"), str)
            and isinstance(r.get("species"), str) and isinstance(r.get("parity"), dict)):
        return False
    # train/valid need a reference row id; pilot windows have none in the audit contract (rn null)
    if not (is_int(r.get("rn")) or (r["set"] in NULL_RN_SETS and r.get("rn") is None)):
        return False
    st, g = r["parity"].get("status"), r["parity"].get("gsf_normalized")
    if st not in STATUSES:
        return False
    if st == "non-empty-valid":
        return isinstance(g, str) and g not in ("", "<empty>") and rb.check_gsf(g)
    return g is None or isinstance(g, str)


def row_ok(x):
    return (isinstance(x, dict) and is_int(x.get("rn")) and isinstance(x.get("split"), str)
            and isinstance(x.get("species"), str) and isinstance(x.get("sequence"), str) and x["sequence"] != ""
            and isinstance(x.get("gff"), str) and rb.in_window(x["gff"], len(x["sequence"])))


def incomplete(**kw):
    print(json.dumps(dict(verdict="INCOMPLETE", **kw)))
    sys.exit(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("rows")
    ap.add_argument("--rows-sha256", required=True); ap.add_argument("--k", type=k_arg, nargs="+", required=True)
    a = ap.parse_args(); out = pathlib.Path(a.out)
    try:
        verdict = json.loads((out / "VERDICT.json").read_text())
        recs = [json.loads(l) for l in open(out / "records.jsonl") if l.strip()]
    except (OSError, ValueError, RecursionError) as e:
        incomplete(reason="artifact", error=f"{type(e).__name__}: {str(e)[:200]}")
    if not isinstance(verdict, dict):
        incomplete(reason="schema", file="VERDICT.json", error="not an object")
    if verdict.get("verdict") != "PARITY_OK":
        incomplete(reason="verdict", audit_verdict=verdict.get("verdict"))
    bad_schema = [i for i, r in enumerate(recs) if not record_ok(r)]
    if bad_schema:
        incomplete(reason="schema", record_index=bad_schema)
    ids = [r["locus_id"] for r in recs]
    cnt = collections.Counter(r["set"] for r in recs)
    if len(ids) != len(set(ids)) or dict(cnt) != COHORT or len(recs) != verdict.get("n"):
        incomplete(reason="records", counts=dict(cnt), n=len(recs), verdict_n=verdict.get("n"))
    try:
        raw = open(a.rows, "rb").read()
        if hashlib.sha256(raw).hexdigest() != a.rows_sha256:
            incomplete(reason="rows_sha256", got=hashlib.sha256(raw).hexdigest())
        rl = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
        if not all(row_ok(x) for x in rl):
            raise ValueError("rows schema")
    except (OSError, ValueError, UnicodeDecodeError, RecursionError) as e:
        incomplete(reason="artifact", file=a.rows, error=f"{type(e).__name__}: {str(e)[:200]}")
    rows = {x["rn"]: x for x in rl}
    if len(rows) != len(rl):
        incomplete(reason="rows_duplicate")
    sel = [r for r in recs if r["set"] in EXPECT]
    cover = {st: (sorted(r["rn"] for r in sel if r["set"] == st), sorted(x["rn"] for x in rl if x["split"] == st))
             for st in EXPECT}
    if any(len(set(a_)) != len(a_) or a_ != b_ for a_, b_ in cover.values()):
        incomplete(reason="rows_coverage")
    bad = [r["locus_id"] for r in sel if rows[r["rn"]]["species"] != r["species"]]
    if bad:
        incomplete(reason="rows_association", loci=bad)
    outside = [r["locus_id"] for r in sel if r["parity"]["status"] == "non-empty-valid"
               and not rb.in_window(r["parity"]["gsf_normalized"], len(rows[r["rn"]]["sequence"]))]
    if outside:
        incomplete(reason="schema", outside_window=outside)
    res = {"verdict": "COMPLETE", "k": a.k,
           "status_counts": {st: dict(collections.Counter(r["parity"]["status"] for r in sel if r["set"] == st))
                             for st in EXPECT}, "splits": {}}
    for st in EXPECT:
        per = {}
        for k in sorted(set([0] + a.k)):
            pairs = []; info = collections.Counter()
            for r in sel:
                if r["set"] != st:
                    continue
                row = rows[r["rn"]]; o = r["parity"]
                g = ""
                if o["status"] == "non-empty-valid":
                    ri = rb.refine_info(o["gsf_normalized"], row["sequence"], k); g = ri["gsf"]
                    info.update({x: ri[x] for x in ("genes", "reverted_genes", "role_conflicts", "utr_overlap_genes",
                                                    "mixed_strand_genes")})
                pairs.append((cds(g), cds(row["gff"])))
            per[f"k{k}"] = dict(metrics(pairs), refine_info=dict(info))
        for k in a.k:
            if k:
                per[f"helpful_k{k}"] = split_helpful(per["k0"], per[f"k{k}"])
        res["splits"][st] = per
    res["helpful_both"] = {f"k{k}": all(res["splits"][st][f"helpful_k{k}"]["helpful"] for st in EXPECT)
                           for k in a.k if k}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
