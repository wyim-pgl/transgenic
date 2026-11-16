"""Analysis of decision_audit_ckpt.py output (A2_DECODE_MODES_PREREG_E12_20261102.md; exploratory, NON-SCORING).
usage: analyze_modes.py OUT_DIR ROWS_JSONL --rows-sha256 SHA [--prev-summary SUMMARY_JSON] > summary.json
Exits 3 with an INCOMPLETE verdict unless VERDICT.json and records.jsonl are readable, the verdict is PARITY_OK, every
record has parity_ok and no error, the p_empty_txnum is finite in [0, 1], status "empty" holds exactly when the decode is
the exact tokens </s> <s> <empty> </s> (is_empty), the records are exactly train 24 / valid 12 / pilot 12 / empty 12,
unique, and ROWS_JSONL has the registered sha256 with each train/valid record's row matching its split and species.
Without --prev-summary the summary is COMPLETE for the records but report_complete is false (P vs previous P missing).
Modes on the unrounded p = p_empty_txnum (threshold 0.5 inclusive); the selected output keeps its own status (an invalid
output is a failure, no fallback):
  P  = parity (production) decode;  R_prime = FORCED if p <= 0.5 else P;  R2 = FORCED if P is empty and p <= 0.5 else P.
Per mode: status by set, endpoint (>= 16/48 non-empty valid, >= 2 signatures, <= 4/12 control positives; a control is
positive when its status != empty, invalid included), strand-aware CDS bases (train and valid separately, all reference
windows; NA on a zero denominator). Transitions R_prime / R2 vs P per window; descriptive screen vs P.
Optional --prev-summary: P here vs P of a previous summary (this script's, or analyze_decision_e08.py's "production").
"""
import argparse, collections, hashlib, json, math, sys
from pathlib import Path

THRESHOLD = 0.5
EXPECT = {"train": 24, "valid": 12, "pilot": 12, "empty": 12}
GENE = ("train", "valid", "pilot")
MODES = ("P", "R_prime", "R2")

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("rows")
ap.add_argument("--rows-sha256", required=True)
ap.add_argument("--prev-summary")
a = ap.parse_args()
out = Path(a.out)


def incomplete(**kw):
    print(json.dumps(dict(verdict="INCOMPLETE", **kw)))
    sys.exit(3)


try:
    verdict = json.loads((out / "VERDICT.json").read_text())
except (OSError, ValueError) as e:
    incomplete(reason="artifact", file="VERDICT.json", error=f"{type(e).__name__}: {e}")
if verdict.get("verdict") != "PARITY_OK":
    incomplete(reason="verdict", audit_verdict=verdict.get("verdict"), failures=verdict.get("failures"))
try:
    recs = [json.loads(l) for l in open(out / "records.jsonl") if l.strip()]
except (OSError, ValueError) as e:
    incomplete(reason="artifact", file="records.jsonl", error=f"{type(e).__name__}: {e}")
loci = [r["locus_id"] for r in recs]
counts = collections.Counter(r["set"] for r in recs)
if len(loci) != len(set(loci)) or dict(counts) != EXPECT or len(recs) != verdict.get("n"):
    incomplete(reason="records", counts=dict(counts), n_records=len(recs), verdict_n=verdict.get("n"),
               duplicates=len(loci) - len(set(loci)))


def bad_p(p):
    return not isinstance(p, (int, float)) or isinstance(p, bool) or not math.isfinite(p) or not 0.0 <= p <= 1.0


errs = [r["locus_id"] for r in recs if r.get("error") or not all(k in r for k in ("parity", "forced", "first_decision"))
        or bad_p(r["first_decision"].get("p_empty_txnum"))]
if errs:
    incomplete(reason="inference_error", loci=errs)
if not all(r.get("parity_ok") is True for r in recs):
    incomplete(reason="parity", loci=[r["locus_id"] for r in recs if r.get("parity_ok") is not True])
bad_e = [r["locus_id"] for r in recs for k in ("parity", "forced")
         if (r[k].get("status") == "empty") != (r[k].get("is_empty") is True)]
if bad_e:
    incomplete(reason="empty_predicate", loci=sorted(set(bad_e)))
with open(a.rows, "rb") as f_:
    rows_bytes = f_.read()
if hashlib.sha256(rows_bytes).hexdigest() != a.rows_sha256:
    incomplete(reason="rows_sha256", got=hashlib.sha256(rows_bytes).hexdigest(), want=a.rows_sha256)
rows = {}
for l in rows_bytes.decode().splitlines():
    if l.strip():
        x = json.loads(l)
        rows[x["rn"]] = x
bad_r = [r["locus_id"] for r in recs if r["set"] in ("train", "valid") and (
    r["rn"] not in rows or rows[r["rn"]].get("split") != r["set"] or rows[r["rn"]].get("species") != r.get("species"))]
if bad_r:
    incomplete(reason="rows_association", loci=bad_r)


def parse(gsf):
    out_ = []
    for g in (gsf or "").split("<gene>"):
        f = [(int(p[0]), p[1], int(p[2]), p[3]) for p in (x.split("|") for x in g.split(">")[0].split(";"))
             if len(p) >= 4 and p[0].isdigit()]
        if f:
            out_.append(f)
    return out_


def cds_sets(genes):
    m = {"+": set(), "-": set()}
    for f in genes:
        for a_, t, b, s in f:
            if t.startswith("CDS"):
                m[s].update(range(a_, b))
    return m


def overlap(pairs):
    """pairs: [(pred_gsf or None, ref_gsf)] -> strand-aware bp TP / predicted / reference."""
    tp = pred = ref = 0
    for pg, rg in pairs:
        P, R = cds_sets(parse(pg)), cds_sets(parse(rg))
        tp += sum(len(P[s] & R[s]) for s in "+-")
        pred += sum(len(P[s]) for s in "+-")
        ref += sum(len(R[s]) for s in "+-")
    return {"tp_bp": tp, "pred_bp": pred, "ref_bp": ref, "precision": tp / pred if pred else None,
            "recall": tp / ref if ref else None}


def pick(r, mode):
    """-> ("P" | "FORCED", selected output). Unrounded p, threshold inclusive."""
    p = r["first_decision"]["p_empty_txnum"]
    if mode == "R_prime" and p <= THRESHOLD:
        return "FORCED", r["forced"]
    if mode == "R2" and r["parity"]["status"] == "empty" and p <= THRESHOLD:
        return "FORCED", r["forced"]
    return "P", r["parity"]


def mode_summary(mode):
    sel = {r["locus_id"]: pick(r, mode)[1] for r in recs}
    by = {st: dict(collections.Counter(sel[r["locus_id"]]["status"] for r in recs if r["set"] == st)) for st in EXPECT}
    gene = [r for r in recs if r["set"] in GENE]
    ctrl = [r for r in recs if r["set"] == "empty"]
    nev = [r for r in gene if sel[r["locus_id"]]["status"] == "non-empty-valid"]
    sigs = collections.Counter(sel[r["locus_id"]]["signature"] for r in nev)
    dom = sigs.most_common(1)[0] if sigs else (None, 0)
    nv = {st: sum(r["set"] == st for r in nev) for st in GENE}
    nv["total"] = len(nev)
    ep = {"non_empty_valid": nv, "n_gene": len(gene), "distinct_signatures": len(sigs), "dominant_signature": dom[0],
          "dominant_signature_share": dom[1] / len(nev) if nev else None,
          "control_positives": sum(sel[r["locus_id"]]["status"] != "empty" for r in ctrl),
          "invalid_controls": sum(sel[r["locus_id"]]["status"] == "invalid" for r in ctrl), "n_controls": len(ctrl)}
    ep["all_pass"] = nv["total"] >= 16 and ep["distinct_signatures"] >= 2 and ep["control_positives"] <= 4
    cds = {st: overlap([(sel[r["locus_id"]]["gsf_normalized"] if sel[r["locus_id"]]["status"] == "non-empty-valid"
                         else None, rows[r["rn"]]["gff"]) for r in recs if r["set"] == st]) for st in ("train", "valid")}
    return {"status_by_set": by, "endpoint": ep, "cds": cds}


def transitions(mode):
    ws = []
    for r in recs:
        src, o = pick(r, mode)
        ws.append({"locus_id": r["locus_id"], "set": r["set"], "p_empty_txnum": r["first_decision"]["p_empty_txnum"],
                   "selected": src, "P_status": r["parity"]["status"], "mode_status": o["status"]})
    return {"counts": dict(collections.Counter(f'{w["set"]}:{w["P_status"]}->{w["mode_status"]}' for w in ws)),
            "windows": ws}


def screen(m, p):
    vals = {"nev": (m["endpoint"]["non_empty_valid"]["total"], p["endpoint"]["non_empty_valid"]["total"]),
            "valid_precision": (m["cds"]["valid"]["precision"], p["cds"]["valid"]["precision"]),
            "valid_recall": (m["cds"]["valid"]["recall"], p["cds"]["valid"]["recall"]),
            "control_positives": (m["endpoint"]["control_positives"], p["endpoint"]["control_positives"])}
    na = sorted(k for k, v in vals.items() if v[0] is None or v[1] is None)
    crit = None if na else {
        "more_non_empty_valid": vals["nev"][0] > vals["nev"][1],
        "endpoint_all_pass": m["endpoint"]["all_pass"],
        "valid_precision_not_lower": vals["valid_precision"][0] >= vals["valid_precision"][1],
        "valid_recall_not_lower": vals["valid_recall"][0] >= vals["valid_recall"][1],
        "control_positives_not_higher": vals["control_positives"][0] <= vals["control_positives"][1]}
    return {"favourable": bool(crit) and all(crit.values()), "criteria": crit, "na_metrics": na,
            "values_mode_vs_P": vals}


def p_view(s):
    """P block of a previous summary: this script's ("modes"/"P") or analyze_decision_e08.py's ("production")."""
    if "modes" in s:
        b = s["modes"]["P"]
        return {"status_by_set": b["status_by_set"], "endpoint": b["endpoint"], "cds": b["cds"]}
    b = s["production"]
    cds = {st: {("tp_bp" if k == "hit_bp" else k): v for k, v in c.items()} for st, c in b["cds_strand_aware"].items()}
    return {"status_by_set": b["status_by_set"], "endpoint": b["endpoint"], "cds": cds}


summary = {"verdict": "COMPLETE", "audit_verdict": verdict["verdict"], "n_records": len(recs), "threshold": THRESHOLD,
           "modes": {m: mode_summary(m) for m in MODES}}
summary["transitions"] = {m: transitions(m) for m in ("R_prime", "R2")}
summary["screen"] = {m: screen(summary["modes"][m], summary["modes"]["P"]) for m in ("R_prime", "R2")}
summary["registered_components_missing"] = [] if a.prev_summary else ["p_vs_prev"]
summary["report_complete"] = not summary["registered_components_missing"]
if a.prev_summary:
    summary["p_vs_prev"] = {"this": p_view(summary), "prev": p_view(json.loads(Path(a.prev_summary).read_text())),
                            "prev_path": a.prev_summary}
print(json.dumps(summary, indent=1))
