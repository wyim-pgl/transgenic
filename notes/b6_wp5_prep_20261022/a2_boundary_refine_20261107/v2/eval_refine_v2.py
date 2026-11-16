"""Four-arm evaluation of boundary refinement on the P outputs of a completed decision_audit output dir
(DESIGN_BOUNDARY_REFINE_V2_20261116.md draft 3, section "Evaluation"; exploratory, NON-SCORING).
usage: python3 -I eval_refine_v2.py OUT_DIR DIAG_ROWS_JSONL --rows-sha256 SHA [--v2s PARAMS_JSON] [--arms A,B,...]
Arms, each computed from the same raw P records:
  identity  the unrefined output, computed here directly;
  v1        the registered rule: the k15 block printed by the unchanged r5 eval_refine.py (run as a subprocess, which
            also performs every r5 input check; its INCOMPLETE verdict and exit code 3 are passed through);
  v2        refine_v2.refine_info_v2 at K = 50;
  v2s       v2 with the hooks of splice_pwm.load_hooks(PARAMS_JSON) (only with --v2s).
VERDICT.json, records.jsonl and the rows file are read once; the r5 run is given a private copy of exactly those bytes
and identity, v2 and v2s are computed from the same bytes, so every arm sees one snapshot. Their sha256 are reported
by role (verdict, records, rows).
The identity arm must equal r5's k0 block (else INCOMPLETE, reason identity_mismatch). Metrics are r5's
(eval_refine.metrics), train and valid separately. "better_than_v1" for v2 / v2s in a split = eval_refine.split_helpful
with v1 as the base: boundary recall strictly higher AND CDS bp precision and recall each lower by at most 0.01
absolute (exact fractions); undefined -> False. better_than_v1_both = train and valid.
"""
import argparse, collections, hashlib, importlib.util, json, pathlib, subprocess, sys, tempfile

HERE = pathlib.Path(__file__).parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


er = _load("eval_refine")
v2 = _load("refine_v2")
K_V2 = 50
ARMS = ("identity", "v1", "v2", "v2s")
METRIC_KEYS = ("boundary_matched", "boundary_pred", "boundary_ref", "interval_matched", "interval_pred", "interval_ref",
               "tp_bp", "pred_bp", "ref_bp", "boundary_recall", "boundary_precision", "interval_recall",
               "interval_precision", "cds_bp_precision", "cds_bp_recall", "dist_median", "dist_n", "dist_omitted")


def arm_split(recs, rows, st, fn):
    """fn(gsf, sequence) -> (gsf, info dict). -> metrics dict with refine_info counters."""
    pairs = []; info = collections.Counter()
    for r in recs:
        if r["set"] != st:
            continue
        row = rows[r["rn"]]; g = ""
        if r["parity"]["status"] == "non-empty-valid":
            g, i = fn(r["parity"]["gsf_normalized"], row["sequence"])
            info.update(i)
        pairs.append((er.cds(g), er.cds(row["gff"])))
    return dict(er.metrics(pairs), refine_info=dict(info))


def snapshot(out, rows):
    """-> {role: bytes} for verdict / records / rows: the bytes every arm is computed from."""
    out = pathlib.Path(out)
    return {"verdict": (out / "VERDICT.json").read_bytes(), "records": (out / "records.jsonl").read_bytes(),
            "rows": pathlib.Path(rows).read_bytes()}


def run_r5(data, rows_sha256):
    """Run the unchanged r5 evaluator at k = 15 on a private copy of the snapshot bytes."""
    with tempfile.TemporaryDirectory() as tmp:
        t = pathlib.Path(tmp); (t / "out").mkdir()
        (t / "out" / "VERDICT.json").write_bytes(data["verdict"])
        (t / "out" / "records.jsonl").write_bytes(data["records"])
        (t / "rows.jsonl").write_bytes(data["rows"])
        return subprocess.run([sys.executable, "-I", str(HERE / "eval_refine.py"), str(t / "out"), str(t / "rows.jsonl"),
                               "--rows-sha256", rows_sha256, "--k", "15"], capture_output=True, text=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("rows"); ap.add_argument("--rows-sha256", required=True)
    ap.add_argument("--v2s"); ap.add_argument("--arms")
    a = ap.parse_args()
    arms = a.arms.split(",") if a.arms else [x for x in ARMS if x != "v2s" or a.v2s]
    if not arms or any(x not in ARMS for x in arms) or len(set(arms)) != len(arms) or ("v2s" in arms) != bool(a.v2s):
        ap.error(f"--arms must be distinct names from {ARMS}; v2s exactly when --v2s is given")
    for x in ("identity", "v1"):
        if x not in arms:
            ap.error("identity and v1 are always required")
    try:
        data = snapshot(a.out, a.rows)
    except OSError as e:
        er.incomplete(reason="artifact", error=f"{type(e).__name__}: {str(e)[:200]}")
    gate = run_r5(data, a.rows_sha256)
    if gate.returncode != 0:                             # r5's own verdict (INCOMPLETE = 3, argparse = 2)
        sys.stdout.write(gate.stdout); sys.stderr.write(gate.stderr); sys.exit(gate.returncode)
    r5 = json.loads(gate.stdout)
    rows = {x["rn"]: x for x in (json.loads(l) for l in data["rows"].decode().splitlines() if l.strip())}
    recs = [json.loads(l) for l in data["records"].decode().splitlines() if l.strip()]
    fns = {"identity": lambda g, s: (g, {})}
    info_keys = [k for k in v2.refine_info_v2("", "", K_V2) if k != "gsf"]
    def v2_arm(**hooks):
        def f(g, s):
            ri = v2.refine_info_v2(g, s, K_V2, **hooks)
            return ri["gsf"], {k: ri[k] for k in info_keys}
        return f
    fns["v2"] = v2_arm()
    res = {"verdict": "COMPLETE", "arms": arms, "K_v2": K_V2, "status_counts": r5["status_counts"],
           "input_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in data.items()},
           "code_sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()
                           for f in ("eval_refine_v2.py", "eval_refine.py", "refine_v2.py", "refine_boundaries.py")}}
    if a.v2s:
        sp = _load("splice_pwm")
        fns["v2s"] = v2_arm(**sp.load_hooks(a.v2s))
        res["v2s_params_sha256"] = hashlib.sha256(open(a.v2s, "rb").read()).hexdigest()
        res["code_sha256"]["splice_pwm.py"] = hashlib.sha256((HERE / "splice_pwm.py").read_bytes()).hexdigest()
    res["splits"] = {}
    for st in er.EXPECT:
        per = {"v1": r5["splits"][st]["k15"]}
        for arm in arms:
            if arm != "v1":
                per[arm] = arm_split(recs, rows, st, fns[arm])
        if {k: per["identity"][k] for k in METRIC_KEYS} != {k: r5["splits"][st]["k0"][k] for k in METRIC_KEYS}:
            er.incomplete(reason="identity_mismatch", split=st)
        per["better_than_v1"] = {arm: er.split_helpful(per["v1"], per[arm]) for arm in arms if arm in ("v2", "v2s")}
        res["splits"][st] = per
    res["better_than_v1_both"] = {arm: all(res["splits"][st]["better_than_v1"][arm]["helpful"] for st in er.EXPECT)
                                  for arm in arms if arm in ("v2", "v2s")}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
