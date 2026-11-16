"""Confirmation (dev only): v2s_rule.json loaded through splice_pwm.load_hooks reproduces the selected grid row of
grid_table.json on epoch-12 and epoch-8 TRAIN records. Writes confirm_rule.json; changes no other file."""
import hashlib, json, pathlib, sys
HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
import dev_v2s as d                                   # reuses its loaders, metrics and record paths (main() not run)
RULE_SHA = "60eaf5fbb975308663aed2733457b0696a33595f799c8df78a6ba5a85ba16ece"
assert d.sha(HERE / "v2s_rule.json") == RULE_SHA
for f, h in d.EXPECTED_CODE.items():
    assert d.sha(HERE / f) == h, f
h = d.sp.load_hooks(HERE / "v2s_rule.json")
grid = json.load(open(HERE / "grid_table.json"))
sel = grid["selection"]
row = next(t for t in grid["grid"] if t["lam"] == sel["lam"] and t["fallback"] == sel["fallback"])
raw = d.ROWS.read_bytes(); assert hashlib.sha256(raw).hexdigest() == d.ROWS_SHA
rows = {x["rn"]: x for x in map(json.loads, raw.decode().splitlines()) if x["split"] == "train"}
out = {"rule_sha256": RULE_SHA, "splice_pwm_sha256": d.sha(HERE / "splice_pwm.py"), "hooks": sorted(h), "lam": h["lam"]}
ok = True
for ep, path in d.RECORDS.items():
    recs = [r for r in map(json.loads, open(path)) if r["set"] == "train"]
    assert len(recs) == 24
    m = d.run_arm(recs, rows, d.v2_fn(**h))
    got = {k: d.fstr(m[k]) for k in ("br", "bpp", "bpr")}
    want = {k: row[f"{ep}_{k}"] for k in ("br", "bpp", "bpr")}
    info_eq = m["refine_info"] == row[f"{ep}_info"] if f"{ep}_info" in row else None
    out[ep] = {"got": got, "grid_table": want, "equal": got == want, "info_equal": info_eq}
    ok &= got == want and info_eq is not False
out["identical"] = ok
pathlib.Path(HERE / "confirm_rule.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
print(json.dumps(out))
