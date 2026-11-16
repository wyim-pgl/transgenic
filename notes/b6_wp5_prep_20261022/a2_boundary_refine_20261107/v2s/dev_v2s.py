"""v2s grid on DEV data only (exploratory, NON-SCORING): P outputs of epochs 12 and 8, TRAIN-split records only.
Design DESIGN_BOUNDARY_REFINE_V2_20261116.md, "v2s rule" (grid, selection) + amendments 1-2.
Grid: lambda in {0, 0.05, 0.1, 0.2, 0.5} x fallback in {v1, pwm}; K = 50. Reference arms: identity, v1 (r5 k15), v2.
Metrics: r5 eval_refine.metrics over (prediction CDS, reference CDS) pairs, exactly as v2/eval_refine_v2.arm_split.
Eligible: on e12 train boundary recall, CDS bp precision and bp recall defined, and bp precision and bp recall each not
lower than v2's (e12 train) by more than 0.01 (exact fractions). Select: max e12 boundary recall -> max e8 boundary
recall -> larger lambda -> fallback v1. None eligible -> "unsuccessful" (v2s = v2).
usage: python dev_v2s.py   (writes grid_table.json, grid_table.tsv, v2s_rule.json)
"""
import collections, hashlib, importlib.util, json, pathlib, sys
from fractions import Fraction

HERE = pathlib.Path(__file__).parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


er, v2, sp = _load("eval_refine"), _load("refine_v2"), _load("splice_pwm")
rb = v2.rb
ROWS = pathlib.Path.home() / "wp5/diag_20261024/diag_rows.jsonl"
ROWS_SHA = "e6841e7617cc68f90b6fce4c0d7f12891c6c83a1ca08689b033ef9239f9a6952"
RECORDS = {"e12": "/home/pgl/scratch1/wyim/wp5_decode/a2/run_e12_20261107/audit/e12/out/records.jsonl",
           "e08": "/home/pgl/scratch1/wyim/wp5_decode/a2/audit_modes_v2_20261102/check_e08/out/records.jsonl"}
PARAMS = HERE / "pwm_params_cds.json"
PARAMS_SHA = "fda0394dfe6dcbe4b66fb42341eef0339648ab2026672c9e6fb1b88b4714069c"
K = 50
TOL = Fraction(1, 100)
EXPECTED_CODE = {"refine_v2.py": "594912d0543476afe09b604d11cf138cb000b568c7b0074d4cb480cb4da22cde",
                 "refine_boundaries.py": "f70d52c20423b29a83dcf373e279c5e4beaf31c623615904a57cdf77d0501f90",
                 "eval_refine.py": "c1edfd5c3b8d4aa4997dbe06045788f5be9ebdb9d7fcce40f450e7fbce2daae8"}


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def fr(x, y):
    return Fraction(x, y) if y else None


def fstr(f):
    return None if f is None else f"{f.numerator}/{f.denominator}"


def run_arm(recs, rows, fn):
    pairs, info = [], collections.Counter()
    for r in recs:
        row = rows[r["rn"]]
        g = ""
        if r["parity"]["status"] == "non-empty-valid":
            g, i = fn(r["parity"]["gsf_normalized"], row["sequence"])
            info.update(i)
        pairs.append((er.cds(g), er.cds(row["gff"])))
    m = er.metrics(pairs)
    m["refine_info"] = dict(info)
    m["br"] = fr(m["boundary_matched"], m["boundary_ref"])
    m["bpp"] = fr(m["tp_bp"], m["pred_bp"])
    m["bpr"] = fr(m["tp_bp"], m["ref_bp"])
    return m


def v2_fn(**h):
    def f(g, s):
        ri = v2.refine_info_v2(g, s, K, **h)
        return ri["gsf"], {k: v for k, v in ri.items() if k != "gsf"}
    return f


def main():
    for f, h in EXPECTED_CODE.items():
        assert sha(HERE / f) == h, f"{f} sha256 != the lead's v2 copy"
    raw = ROWS.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == ROWS_SHA
    rows = {x["rn"]: x for x in map(json.loads, raw.decode().splitlines()) if x["split"] == "train"}
    params = sp.load_params(PARAMS, expected_sha256=PARAMS_SHA)
    assert params["meta"]["scope"] == "cds"
    arms = {"identity": lambda g, s: (g, {}), "v1": lambda g, s: (rb.refine(g, s, 15), {}), "v2": v2_fn()}
    grid = [(lam, fb) for lam in sp.LAMBDAS for fb in sp.FALLBACKS]
    for lam, fb in grid:
        arms[f"v2s_lam{lam}_{fb}"] = v2_fn(**sp.hooks(params, lam, fb))
    res = {}
    for ep, path in RECORDS.items():
        recs = [r for r in map(json.loads, open(path)) if r["set"] == "train"]      # TRAIN only; nothing else is used
        assert len(recs) == 24 and all(r["rn"] in rows for r in recs), ep
        res[ep] = {name: run_arm(recs, rows, fn) for name, fn in arms.items()}
        print(ep, "done", file=sys.stderr, flush=True)
    base = res["e12"]["v2"]
    table = []
    for lam, fb in grid:
        name = f"v2s_lam{lam}_{fb}"
        m12, m8 = res["e12"][name], res["e08"][name]
        defined = all(x is not None for x in (m12["br"], m12["bpp"], m12["bpr"], base["bpp"], base["bpr"]))
        elig = defined and base["bpp"] - m12["bpp"] <= TOL and base["bpr"] - m12["bpr"] <= TOL
        table.append({"lam": lam, "fallback": fb, "eligible": elig,
                      **{f"{ep}_{k}": fstr(res[ep][name][k]) for ep in ("e12", "e08") for k in ("br", "bpp", "bpr")},
                      **{f"{ep}_{k}_float": (None if res[ep][name][k] is None else float(res[ep][name][k]))
                         for ep in ("e12", "e08") for k in ("br", "bpp", "bpr")},
                      "e12_boundary_precision": res["e12"][name]["boundary_precision"],
                      "e12_info": res["e12"][name]["refine_info"], "e08_info": res["e08"][name]["refine_info"]})
    elig = [t for t in table if t["eligible"]]
    key = lambda t: (Fraction(t["e12_br"]), Fraction(t["e08_br"]) if t["e08_br"] else Fraction(-1), t["lam"],
                     t["fallback"] == "v1")
    sel = max(elig, key=key) if elig else None
    refs = {ep: {a: {k: fstr(res[ep][a][k]) for k in ("br", "bpp", "bpr")} |
                 {"boundary_precision": res[ep][a]["boundary_precision"], "info": res[ep][a]["refine_info"]}
                 for a in ("identity", "v1", "v2")} for ep in res}
    out = {"design": "DESIGN_BOUNDARY_REFINE_V2_20261116.md (draft 3 + amendments 1-2, sha256 6fb8b233...)",
           "data": "DEV ONLY: epochs 12 and 8, P records with set == train (24 each); no epoch-16, no valid record",
           "records": {ep: {"path": p, "sha256": sha(p)} for ep, p in RECORDS.items()},
           "rows": {"path": str(ROWS), "sha256": ROWS_SHA}, "K": K, "params_sha256": PARAMS_SHA,
           "code_sha256": {f: sha(HERE / f) for f in ("dev_v2s.py", "splice_pwm.py", *EXPECTED_CODE)},
           "keys": "br = boundary recall, bpp/bpr = CDS bp precision/recall (r5 eval_refine.metrics), exact fractions",
           "reference_arms": refs, "grid": table,
           "selection": ({"status": "selected", "lam": sel["lam"], "fallback": sel["fallback"]} if sel
                         else {"status": "unsuccessful", "lam": None, "fallback": None})}
    pathlib.Path("grid_table.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    cols = ["lam", "fallback", "eligible", "e12_br", "e12_bpp", "e12_bpr", "e08_br", "e08_bpp", "e08_bpr"]
    with open("grid_table.tsv", "w") as fh:
        fh.write("\t".join(cols + ["e12_br_float", "e12_bpp_float", "e12_bpr_float", "e08_br_float"]) + "\n")
        for name, m in (("v2", res["e12"]["v2"]), ("v1", res["e12"]["v1"]), ("identity", res["e12"]["identity"])):
            e8 = res["e08"][name]
            fh.write("\t".join(map(str, ["-", name, "-", fstr(m["br"]), fstr(m["bpp"]), fstr(m["bpr"]), fstr(e8["br"]),
                                         fstr(e8["bpp"]), fstr(e8["bpr"]), *(round(float(x), 6) if x is not None else None
                                         for x in (m["br"], m["bpp"], m["bpr"], e8["br"]))])) + "\n")
        for t in table:
            fh.write("\t".join(map(str, [t[c] for c in cols] + [round(t[c + "_float"], 6) if t[c + "_float"] is not None
                                                               else None for c in ("e12_br", "e12_bpp", "e12_bpr", "e08_br")])) + "\n")
    rule = dict(params)
    rule["selection"] = dict(out["selection"], grid_table_json_sha256=sha("grid_table.json"),
                             rule="v2s: refine_v2 K=50 with score = PWM (scope B) and the selected lambda/fallback; "
                                  "status 'unsuccessful' -> v2 unchanged")
    print("v2s_rule.json", sp.save_params(rule, "v2s_rule.json"))
    print(json.dumps(out["selection"]))


if __name__ == "__main__":
    main()
