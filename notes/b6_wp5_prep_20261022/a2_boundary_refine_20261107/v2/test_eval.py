"""Hand-counted tests for eval_refine.py (r2; r5 adds rule and input-hardening tests). Run: python -m pytest -q test_eval.py"""
import hashlib, importlib.util, json, pathlib, subprocess, sys
HERE = pathlib.Path(__file__).parent
spec = importlib.util.spec_from_file_location("ev", HERE / "eval_refine.py")
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)

def test_counts_hand_counted():
    # one window: pred CDS [10,20)+ and [30,40)+ ; ref [10,20)+ and [32,40)+
    pc = {(10, 20, "+"), (30, 40, "+")}; rc = {(10, 20, "+"), (32, 40, "+")}
    m = ev.metrics([(pc, rc)])
    assert (m["boundary_matched"], m["boundary_pred"], m["boundary_ref"]) == (3, 4, 4)
    assert (m["interval_matched"], m["interval_pred"], m["interval_ref"]) == (1, 2, 2)
    assert (m["tp_bp"], m["pred_bp"], m["ref_bp"]) == (18, 20, 18)
    assert m["dist_median"] == 0 and m["dist_n"] == 4 and m["dist_omitted"] == 0

def test_distance_omitted_when_no_same_kind_strand_reference():
    m = ev.metrics([({(10, 20, "-")}, {(10, 20, "+")})])
    assert m["dist_n"] == 0 and m["dist_omitted"] == 2 and m["dist_median"] is None

def test_undefined_metrics_are_none():
    m = ev.metrics([(set(), set())])
    assert m["boundary_recall"] is None and m["cds_bp_precision"] is None

def _cmp(br0, br1, bp0p, bp1p, bp0r, bp1r):
    mk = lambda br, p, r: {"boundary_matched": br[0], "boundary_ref": br[1], "tp_bp": p[0], "pred_bp": p[1],
                           "ref_bp": r}
    return mk(br0, bp0p, bp0r), mk(br1, bp1p, bp1r)

def test_helpful_uses_unrounded_values_and_strict_tolerance():
    # precision 0.5 -> 0.48999 (drop 0.01001 > 0.01) -> not helpful even though rounding to 4 dp gives 0.4900
    base = {"boundary_matched": 1, "boundary_ref": 100, "tp_bp": 50000, "pred_bp": 100000, "ref_bp": 100000}
    ref_ = {"boundary_matched": 5, "boundary_ref": 100, "tp_bp": 48999, "pred_bp": 100000, "ref_bp": 100000}
    assert ev.split_helpful(base, ref_)["helpful"] is False
    ok = dict(ref_, tp_bp=49000)
    assert ev.split_helpful(base, ok)["helpful"] is True

def test_helpful_false_on_undefined():
    base = {"boundary_matched": 0, "boundary_ref": 0, "tp_bp": 0, "pred_bp": 0, "ref_bp": 10}
    assert ev.split_helpful(base, dict(base))["helpful"] is False

def _write(tmp, recs, rows, verdict="PARITY_OK"):
    out = tmp / "out"; out.mkdir()
    (out / "VERDICT.json").write_text(json.dumps({"verdict": verdict, "n": len(recs)}))
    (out / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    rp = tmp / "rows.jsonl"; rp.write_bytes("".join(json.dumps(r) + "\n" for r in rows).encode())
    return out, rp, hashlib.sha256(rp.read_bytes()).hexdigest()

def _rec(i, st):
    return {"locus_id": f"{st}_{i}", "set": st, "rn": i, "species": "X",
            "parity": {"status": "empty", "gsf_normalized": "<empty>"}}

def _ok_inputs():
    tv = [_rec(i, "train") for i in range(24)] + [_rec(100 + i, "valid") for i in range(12)]
    rows = [{"rn": r["rn"], "split": r["set"], "species": "X", "sequence": "C" * 50, "gff": ""} for r in tv]
    other = [_rec(200 + i, "pilot") for i in range(12)] + [_rec(300 + i, "empty") for i in range(12)]
    return tv + other, rows

def _run(out, rp, sha):
    return subprocess.run([sys.executable, "-I", str(HERE / "eval_refine.py"), str(out), str(rp), "--rows-sha256", sha,
                           "--k", "15"], capture_output=True, text=True)

def test_cli_complete_on_valid_inputs(tmp_path):
    recs, rows = _ok_inputs(); out, rp, sha = _write(tmp_path, recs, rows)
    p = _run(out, rp, sha); assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout)["verdict"] == "COMPLETE"

def test_cli_incomplete_on_missing_record(tmp_path):
    recs, rows = _ok_inputs(); out, rp, sha = _write(tmp_path, recs[:-1], rows)
    p = _run(out, rp, sha); assert p.returncode == 3 and json.loads(p.stdout)["reason"] == "records"

def test_cli_incomplete_on_duplicate_record(tmp_path):
    recs, rows = _ok_inputs(); out, rp, sha = _write(tmp_path, recs[:-1] + [recs[0]], rows)
    p = _run(out, rp, sha); assert p.returncode == 3 and json.loads(p.stdout)["reason"] == "records"

def test_cli_incomplete_on_rows_sha_mismatch(tmp_path):
    recs, rows = _ok_inputs(); out, rp, sha = _write(tmp_path, recs, rows)
    p = _run(out, rp, "0" * 64); assert p.returncode == 3 and json.loads(p.stdout)["reason"] == "rows_sha256"

def test_cli_incomplete_on_split_mismatch(tmp_path):
    # a row relabelled to another split breaks one-to-one coverage first
    recs, rows = _ok_inputs(); rows[0]["split"] = "valid"; out, rp, sha = _write(tmp_path, recs, rows)
    p = _run(out, rp, sha); assert p.returncode == 3 and json.loads(p.stdout)["reason"] == "rows_coverage"

def test_cli_incomplete_on_species_mismatch(tmp_path):
    recs, rows = _ok_inputs(); rows[0]["species"] = "Y"; out, rp, sha = _write(tmp_path, recs, rows)
    p = _run(out, rp, sha); assert p.returncode == 3 and json.loads(p.stdout)["reason"] == "rows_association"

def test_cli_incomplete_on_duplicate_rn_in_rows(tmp_path):
    recs, rows = _ok_inputs(); rows.append(dict(rows[0])); out, rp, sha = _write(tmp_path, recs, rows)
    p = _run(out, rp, sha); assert p.returncode == 3 and json.loads(p.stdout)["reason"] == "rows_duplicate"

def test_cli_incomplete_when_audit_not_parity_ok(tmp_path):
    recs, rows = _ok_inputs(); out, rp, sha = _write(tmp_path, recs, rows, verdict="PARITY_FAIL")
    p = _run(out, rp, sha); assert p.returncode == 3 and json.loads(p.stdout)["reason"] == "verdict"


# ---- r3 (Codex round 16 findings) ----
def test_cli_incomplete_on_duplicate_record_rn(tmp_path):
    recs, rows = _ok_inputs(); recs[1]["rn"] = recs[0]["rn"]; out, rp, sha = _write(tmp_path, recs, rows)
    p = _run(out, rp, sha); assert p.returncode == 3 and json.loads(p.stdout)["reason"] == "rows_coverage"

def test_cli_incomplete_on_unregistered_split(tmp_path):
    recs, rows = _ok_inputs(); recs.append(_rec(999, "test")); out, rp, sha = _write(tmp_path, recs, rows)
    p = _run(out, rp, sha); assert p.returncode == 3 and json.loads(p.stdout)["reason"] == "records"

def test_cli_incomplete_on_missing_rows_file(tmp_path):
    recs, rows = _ok_inputs(); out, rp, sha = _write(tmp_path, recs, rows); rp.unlink()
    p = _run(out, rp, sha); assert p.returncode == 3 and json.loads(p.stdout)["reason"] == "artifact"

def test_cli_incomplete_on_malformed_rows_json(tmp_path):
    recs, rows = _ok_inputs(); out, rp, sha = _write(tmp_path, recs, rows)
    rp.write_bytes(b"{not json\n"); sha = hashlib.sha256(rp.read_bytes()).hexdigest()
    p = _run(out, rp, sha); assert p.returncode == 3 and json.loads(p.stdout)["reason"] == "artifact"

def test_cli_incomplete_on_missing_record_key(tmp_path):
    recs, rows = _ok_inputs(); del recs[0]["parity"]; out, rp, sha = _write(tmp_path, recs, rows)
    p = _run(out, rp, sha); assert p.returncode == 3 and json.loads(p.stdout)["reason"] == "schema"


# ---- r4 (Codex round 17 findings) ----
def test_cli_incomplete_on_non_object_verdict(tmp_path):
    recs, rows = _ok_inputs(); out, rp, sha = _write(tmp_path, recs, rows)
    (out / "VERDICT.json").write_text("null")
    p = _run(out, rp, sha); assert p.returncode == 3 and json.loads(p.stdout)["reason"] == "schema"

def test_cli_incomplete_on_unhashable_locus_id(tmp_path):
    recs, rows = _ok_inputs(); recs[0]["locus_id"] = ["a"]; out, rp, sha = _write(tmp_path, recs, rows)
    p = _run(out, rp, sha); assert p.returncode == 3 and json.loads(p.stdout)["reason"] == "schema"

def test_cli_incomplete_on_non_empty_valid_with_null_prediction(tmp_path):
    recs, rows = _ok_inputs(); recs[0]["parity"] = {"status": "non-empty-valid", "gsf_normalized": None}
    out, rp, sha = _write(tmp_path, recs, rows)
    p = _run(out, rp, sha); assert p.returncode == 3 and json.loads(p.stdout)["reason"] == "schema"

def test_cli_incomplete_on_bad_row_field_type(tmp_path):
    recs, rows = _ok_inputs(); rows[0]["sequence"] = None; out, rp, sha = _write(tmp_path, recs, rows)
    p = _run(out, rp, sha); assert p.returncode == 3 and json.loads(p.stdout)["reason"] == "artifact"

def test_cli_complete_with_real_prediction(tmp_path):
    recs, rows = _ok_inputs()
    recs[0]["parity"] = {"status": "non-empty-valid", "gsf_normalized": "10|CDS1|20|+|A>CDS1"}
    rows[0]["gff"] = "10|CDS1|20|+|A>CDS1"
    out, rp, sha = _write(tmp_path, recs, rows)
    p = _run(out, rp, sha); assert p.returncode == 0, p.stdout + p.stderr
    m = json.loads(p.stdout)["splits"]["train"]["k0"]
    assert (m["interval_matched"], m["interval_pred"], m["interval_ref"]) == (1, 1, 1)


def test_cli_accepts_null_rn_for_pilot_but_not_train(tmp_path):
    recs, rows = _ok_inputs(); recs[40]["rn"] = None          # a pilot record (index 36..47)
    out, rp, sha = _write(tmp_path, recs, rows)
    assert _run(out, rp, sha).returncode == 0
    recs, rows = _ok_inputs(); recs[0]["rn"] = None
    out2 = tmp_path / "b"; out2.mkdir(); o, rp2, sha2 = _write(out2, recs, rows)
    p = _run(o, rp2, sha2); assert p.returncode == 3 and json.loads(p.stdout)["reason"] == "schema"


# ---- r5 (code review 2026-11-10: findings 5, 6, 8) ----
import pytest


@pytest.mark.parametrize("g", ["10|CDS1|x|+|A>CDS1", "10|CDS1|20|.|A>CDS1", "1²|CDS1|20|+|A>CDS1",
                               "10|CDS1|20|+|A;40|CDS1|60|+|B>CDS1"])
def test_cli_incomplete_on_malformed_prediction_grammar(tmp_path, g):
    recs, rows = _ok_inputs(); recs[0]["parity"] = {"status": "non-empty-valid", "gsf_normalized": g}
    out, rp, sha = _write(tmp_path, recs, rows)
    p = _run(out, rp, sha); assert p.returncode == 3, p.stdout + p.stderr
    assert json.loads(p.stdout)["reason"] == "schema"


def test_cli_incomplete_on_malformed_reference_gff(tmp_path):
    recs, rows = _ok_inputs(); rows[0]["gff"] = "x|CDS1|20|+|A>CDS1"
    out, rp, sha = _write(tmp_path, recs, rows)
    p = _run(out, rp, sha); assert p.returncode == 3, p.stdout + p.stderr
    assert json.loads(p.stdout)["reason"] == "artifact"


def test_cli_rejects_negative_k(tmp_path):
    recs, rows = _ok_inputs(); out, rp, sha = _write(tmp_path, recs, rows)
    p = subprocess.run([sys.executable, "-I", str(HERE / "eval_refine.py"), str(out), str(rp), "--rows-sha256", sha,
                        "--k", "-15"], capture_output=True, text=True)
    assert p.returncode == 2 and "COMPLETE" not in p.stdout


def test_null_rn_rejected_outside_pilot_and_empty():
    r = {"locus_id": "t_1", "set": "test", "rn": None, "species": "X",
         "parity": {"status": "empty", "gsf_normalized": "<empty>"}}
    assert ev.record_ok(r) is False
    assert ev.record_ok(dict(r, set="pilot")) is True and ev.record_ok(dict(r, set="empty")) is True


# ---- r5 round 2 (Codex 2026-11-12 REVISE) ----
@pytest.mark.skipif(not hasattr(sys, "get_int_max_str_digits"), reason="no int string-length limit in this Python")
def test_cli_incomplete_on_overlong_coordinate(tmp_path):
    recs, rows = _ok_inputs()
    g = "0" * (sys.get_int_max_str_digits() + 10) + "|CDS1|9|+|A>CDS1"
    recs[0]["parity"] = {"status": "non-empty-valid", "gsf_normalized": g}
    out, rp, sha = _write(tmp_path, recs, rows)
    p = _run(out, rp, sha); assert p.returncode == 3, p.stdout + p.stderr
    assert json.loads(p.stdout)["reason"] == "schema"


def test_cli_empty_sentinel_reference_is_an_empty_reference(tmp_path):
    recs, rows = _ok_inputs(); rows[0]["gff"] = "<empty>"
    out, rp, sha = _write(tmp_path, recs, rows)
    p = _run(out, rp, sha); assert p.returncode == 0, p.stdout + p.stderr
    assert json.loads(p.stdout)["verdict"] == "COMPLETE"


# ---- r5 round 3 (Codex 2026-11-12 round 2 REVISE) ----
@pytest.mark.parametrize("g", [f"{10**400}|CDS1|{10**400 + 6}|+|A>CDS1",   # r5 round 2: OverflowError traceback
                               "10|CDS1|60|+|A>CDS1"])                      # end beyond the 50 bp window
def test_cli_incomplete_on_prediction_outside_window(tmp_path, g):
    recs, rows = _ok_inputs(); rows[0]["gff"] = "0|CDS1|6|+|A>CDS1"
    recs[0]["parity"] = {"status": "non-empty-valid", "gsf_normalized": g}
    out, rp, sha = _write(tmp_path, recs, rows)
    p = _run(out, rp, sha); assert p.returncode == 3, p.stdout + p.stderr
    assert json.loads(p.stdout)["reason"] == "schema"


def test_cli_incomplete_on_reference_outside_window(tmp_path):
    recs, rows = _ok_inputs(); rows[0]["gff"] = "10|CDS1|60|+|A>CDS1"
    out, rp, sha = _write(tmp_path, recs, rows)
    p = _run(out, rp, sha); assert p.returncode == 3, p.stdout + p.stderr
    assert json.loads(p.stdout)["reason"] == "artifact"


def test_cli_complete_with_coordinates_at_window_edges(tmp_path):
    recs, rows = _ok_inputs(); rows[0]["gff"] = "0|CDS1|50|+|A>CDS1"
    recs[0]["parity"] = {"status": "non-empty-valid", "gsf_normalized": "0|CDS1|50|+|A>CDS1"}
    out, rp, sha = _write(tmp_path, recs, rows)
    p = _run(out, rp, sha); assert p.returncode == 0, p.stdout + p.stderr


# ---- r5 round 4 (Codex 2026-11-12 round 3 REVISE) ----
DEEP = "[" * 100000 + "0" + "]" * 100000


def test_cli_incomplete_on_deeply_nested_record_json(tmp_path):
    recs, rows = _ok_inputs(); out, rp, sha = _write(tmp_path, recs, rows)
    lines = (out / "records.jsonl").read_text().splitlines(); lines[0] = DEEP
    (out / "records.jsonl").write_text("\n".join(lines) + "\n")
    p = _run(out, rp, sha); assert p.returncode == 3, p.stderr[-300:]
    assert json.loads(p.stdout)["reason"] == "artifact"


def test_cli_incomplete_on_deeply_nested_rows_json(tmp_path):
    recs, rows = _ok_inputs(); out, rp, sha = _write(tmp_path, recs, rows)
    lines = rp.read_text().splitlines(); lines[0] = DEEP
    rp.write_text("\n".join(lines) + "\n"); sha = hashlib.sha256(rp.read_bytes()).hexdigest()
    p = _run(out, rp, sha); assert p.returncode == 3, p.stderr[-300:]
    assert json.loads(p.stdout)["reason"] == "artifact"
