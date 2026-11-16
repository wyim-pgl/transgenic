"""Tests for analyze_modes.py (synthetic records) and the pure helpers of decision_audit_ckpt.py (fakes, no torch)."""
import hashlib, json, math, subprocess, sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decision_audit_ckpt as DA  # noqa: E402

ANALYZE = HERE / "analyze_modes.py"
SETS = [("train", 24, 0), ("valid", 12, 100), ("pilot", 12, 200), ("empty", 12, 300)]
ALLOWED = [str(d) for d in range(10)] + ["<empty>"]
EMPTY_OUT = {"status": "empty", "gsf_normalized": "<empty>", "signature": None, "is_empty": True}


def gsf(a, b, strand="+"):
    return f"<gene>{a}|CDS1|{b}|{strand}"


def nev(a, b, sig="A", strand="+"):
    return {"status": "non-empty-valid", "gsf_normalized": gsf(a, b, strand), "signature": sig, "is_empty": False}


INVALID = {"status": "invalid", "invalid_kind": "invalid_gff", "gsf_normalized": None, "signature": None,
           "is_empty": False}


def cohort_windows():
    return [{"locus_id": f"{s}_{i}", "set": s, "rn": rn0 + i} for s, n, rn0 in SETS for i in range(n)]


def base_records():
    """All P empty with p = 0.9 (P kept); forced non-empty valid. References: train/valid CDS [1000, 2000) on +."""
    recs = []
    for w in cohort_windows():
        recs.append({"locus_id": w["locus_id"], "set": w["set"], "rn": w["rn"], "species": "X",
                     "input_batch_sha256": "d" + w["locus_id"],
                     "first_decision": {"p_empty_txnum": 0.9, "p_empty_raw": 0.8, "n_allowed": 11,
                                        "allowed_set": sorted(ALLOWED)},
                     "parity": dict(EMPTY_OUT), "forced": nev(1000, 2000, "F"), "parity_ok": True, "error": None})
    return recs


def rows():
    return [{"rn": w["rn"], "gff": gsf(1000, 2000), "split": w["set"], "species": "X"} for w in cohort_windows() if w["set"] in ("train", "valid")]


def by_id(recs):
    return {r["locus_id"]: r for r in recs}


def run(tmp_path, recs, verdict="PARITY_OK", n=None, rows_=None, extra=(), rows_sha=None, write_recs=True,
        write_verdict=True):
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    if write_recs:
        (out / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    if write_verdict:
        (out / "VERDICT.json").write_text(json.dumps({"verdict": verdict, "failures": [],
                                                      "n": len(recs) if n is None else n}))
    rp = tmp_path / "rows.jsonl"
    rp.write_text("".join(json.dumps(r) + "\n" for r in (rows() if rows_ is None else rows_)))
    sha = hashlib.sha256(rp.read_bytes()).hexdigest() if rows_sha is None else rows_sha
    p = subprocess.run([sys.executable, str(ANALYZE), str(out), str(rp), "--rows-sha256", sha, *extra],
                       capture_output=True, text=True)
    try:
        js = json.loads(p.stdout)
    except json.JSONDecodeError:
        js = None
    return p.returncode, js, p


def tr(summary, mode, locus):
    return {t["locus_id"]: t for t in summary["transitions"][mode]["windows"]}[locus]


# ---------------- analyze_modes.py ----------------

def test_tie_p_half_selects_forced_under_both_modes_when_p_empty(tmp_path):
    recs = base_records()
    by_id(recs)["train_0"]["first_decision"]["p_empty_txnum"] = 0.5
    rc, s, p = run(tmp_path, recs)
    assert rc == 0, p.stderr
    for mode in ("R_prime", "R2"):
        t = tr(s, mode, "train_0")
        assert t["selected"] == "FORCED" and t["P_status"] == "empty" and t["mode_status"] == "non-empty-valid"
    assert s["modes"]["R_prime"]["endpoint"]["non_empty_valid"]["train"] == 1
    assert s["modes"]["P"]["endpoint"]["non_empty_valid"]["train"] == 0


def test_r_prime_differs_from_r2_on_production_non_empty_window_with_low_p(tmp_path):
    recs = base_records()
    r = by_id(recs)["train_1"]
    r["parity"] = nev(1000, 2000, "A")
    r["forced"] = nev(1000, 1500, "B")
    r["first_decision"]["p_empty_txnum"] = 0.3
    rc, s, p = run(tmp_path, recs)
    assert rc == 0, p.stderr
    assert tr(s, "R_prime", "train_1")["selected"] == "FORCED"
    assert tr(s, "R2", "train_1")["selected"] == "P"
    assert s["modes"]["R_prime"]["cds"]["train"]["tp_bp"] == 500
    assert s["modes"]["R2"]["cds"]["train"]["tp_bp"] == 1000


def test_p_above_half_keeps_p_under_both_modes(tmp_path):
    recs = base_records()
    by_id(recs)["train_2"]["first_decision"]["p_empty_txnum"] = 0.5000000001
    rc, s, p = run(tmp_path, recs)
    assert rc == 0, p.stderr
    for mode in ("R_prime", "R2"):
        t = tr(s, mode, "train_2")
        assert t["selected"] == "P" and t["mode_status"] == "empty"


def test_invalid_forced_stays_invalid_and_counts_as_failure(tmp_path):
    recs = base_records()
    r = by_id(recs)["valid_0"]
    r["forced"] = dict(INVALID)
    r["first_decision"]["p_empty_txnum"] = 0.2
    rc, s, p = run(tmp_path, recs)
    assert rc == 0, p.stderr
    t = tr(s, "R_prime", "valid_0")
    assert t["selected"] == "FORCED" and t["mode_status"] == "invalid"
    m = s["modes"]["R_prime"]
    assert m["endpoint"]["non_empty_valid"]["valid"] == 0
    assert m["status_by_set"]["valid"].get("invalid") == 1
    assert m["cds"]["valid"]["pred_bp"] == 0 and m["cds"]["valid"]["ref_bp"] == 12 * 1000


def test_invalid_control_is_positive_and_reported_separately(tmp_path):
    recs = base_records()
    r = by_id(recs)["empty_0"]
    r["forced"] = dict(INVALID)
    r["first_decision"]["p_empty_txnum"] = 0.1
    rc, s, p = run(tmp_path, recs)
    assert rc == 0, p.stderr
    for mode in ("R_prime", "R2"):
        e = s["modes"][mode]["endpoint"]
        assert e["control_positives"] == 1 and e["invalid_controls"] == 1 and e["n_controls"] == 12
    assert s["modes"]["P"]["endpoint"]["control_positives"] == 0


def test_zero_denominator_gives_none_and_screen_false(tmp_path):
    recs = base_records()
    for i in range(16):                                   # R' and R2 gain 16 train windows; valid predicts nothing
        by_id(recs)[f"train_{i}"]["first_decision"]["p_empty_txnum"] = 0.1
        by_id(recs)[f"train_{i}"]["forced"]["signature"] = "A" if i % 2 else "B"
    rc, s, p = run(tmp_path, recs)
    assert rc == 0, p.stderr
    assert s["modes"]["P"]["cds"]["valid"]["precision"] is None
    assert s["modes"]["R_prime"]["cds"]["valid"]["precision"] is None
    assert s["modes"]["R_prime"]["endpoint"]["all_pass"] is True
    assert s["screen"]["R_prime"]["favourable"] is False
    assert s["screen"]["R2"]["favourable"] is False


def test_zero_reference_gives_none_recall(tmp_path):
    rc, s, p = run(tmp_path, base_records(), rows_=[{"rn": w["rn"], "gff": "<empty>", "split": w["set"], "species": "X"} for w in cohort_windows()
                                                    if w["set"] in ("train", "valid")])
    assert rc == 0, p.stderr
    assert s["modes"]["P"]["cds"]["valid"]["recall"] is None


def favourable_records(n_ref=30000):
    """P: train_0..13 + valid_0 non-empty valid (15 < 16; valid_0 exact match). Modes add train_15 via FORCED."""
    recs = base_records()
    for i in range(14):
        by_id(recs)[f"train_{i}"]["parity"] = nev(1000, 2000, "A" if i % 2 else "B")
    by_id(recs)["train_15"]["first_decision"]["p_empty_txnum"] = 0.4
    v = by_id(recs)["valid_0"]
    v["parity"] = nev(1000, 1000 + n_ref, "A")
    v["forced"] = nev(1000, 1000 + n_ref - 1, "A")       # recall lower by 1 / n_ref, precision equal (1.0)
    rws = [r if r["rn"] != 100 else {"rn": 100, "gff": gsf(1000, 1000 + n_ref), "split": "valid", "species": "X"} for r in rows()]
    return recs, rws


def test_screen_passes_on_favourable_case(tmp_path):
    recs, rws = favourable_records()
    rc, s, p = run(tmp_path, recs, rows_=rws)
    assert rc == 0, p.stderr
    assert s["modes"]["P"]["endpoint"]["all_pass"] is False
    for mode in ("R_prime", "R2"):
        assert s["modes"][mode]["endpoint"]["non_empty_valid"]["total"] == 16
        assert s["screen"][mode]["favourable"] is True, s["screen"][mode]


def test_screen_fails_when_valid_recall_drops_by_tiny_unrounded_amount(tmp_path):
    recs, rws = favourable_records()
    by_id(recs)["valid_0"]["first_decision"]["p_empty_txnum"] = 0.4   # R' switches valid_0 to FORCED; R2 does not
    rc, s, p = run(tmp_path, recs, rows_=rws)
    assert rc == 0, p.stderr
    rp, pp = s["modes"]["R_prime"]["cds"]["valid"], s["modes"]["P"]["cds"]["valid"]
    assert rp["recall"] < pp["recall"] and round(rp["recall"], 3) == round(pp["recall"], 3)
    assert rp["precision"] == pp["precision"] == 1.0
    assert s["screen"]["R_prime"]["favourable"] is False
    assert s["screen"]["R2"]["favourable"] is True


def test_screen_fails_when_control_positives_increase(tmp_path):
    recs, rws = favourable_records()
    by_id(recs)["empty_0"]["first_decision"]["p_empty_txnum"] = 0.3
    rc, s, p = run(tmp_path, recs, rows_=rws)
    assert rc == 0, p.stderr
    for mode in ("R_prime", "R2"):                       # control P is empty, so R2 also selects FORCED
        assert s["modes"][mode]["endpoint"]["control_positives"] == 1
        assert s["screen"][mode]["favourable"] is False
        assert s["screen"][mode]["criteria"]["control_positives_not_higher"] is False


def test_dominant_signature_share(tmp_path):
    recs, rws = favourable_records()
    rc, s, p = run(tmp_path, recs, rows_=rws)
    e = s["modes"]["P"]["endpoint"]
    assert e["distinct_signatures"] == 2 and e["dominant_signature"] == "A"
    assert math.isclose(e["dominant_signature_share"], 8 / 15)       # P: 7 A + 7 B (train) + 1 A (valid) = 15
    assert e["non_empty_valid"]["total"] == 15 and e["non_empty_valid"]["train"] == 14


def test_parity_fail_exits_3(tmp_path):
    rc, s, p = run(tmp_path, base_records(), verdict="PARITY_FAIL")
    assert rc == 3 and s["verdict"].startswith("INCOMPLETE")


def test_record_parity_not_ok_exits_3(tmp_path):
    recs = base_records()
    recs[5]["parity_ok"] = False
    rc, s, p = run(tmp_path, recs)
    assert rc == 3 and s["verdict"].startswith("INCOMPLETE")


def test_missing_record_exits_3(tmp_path):
    recs = base_records()[1:]
    rc, s, p = run(tmp_path, recs, n=60)
    assert rc == 3 and s["verdict"].startswith("INCOMPLETE")


def test_duplicate_record_exits_3(tmp_path):
    recs = base_records()
    recs[1] = dict(recs[0])
    rc, s, p = run(tmp_path, recs)
    assert rc == 3 and s["verdict"].startswith("INCOMPLETE")


def test_wrong_counts_exit_3(tmp_path):
    recs = base_records()
    by_id(recs)["train_0"]["set"] = "pilot"
    rc, s, p = run(tmp_path, recs)
    assert rc == 3 and s["verdict"].startswith("INCOMPLETE")


def test_inference_error_exits_3(tmp_path):
    recs = base_records()
    recs[3]["error"] = "RuntimeError('CUDA out of memory')"
    rc, s, p = run(tmp_path, recs)
    assert rc == 3 and s["verdict"].startswith("INCOMPLETE")


@pytest.mark.parametrize("bad", [float("nan"), 1.5, -0.1, None])
def test_bad_p_empty_exits_3(tmp_path, bad):
    recs = base_records()
    recs[0]["first_decision"]["p_empty_txnum"] = bad
    rc, s, p = run(tmp_path, recs)
    assert rc == 3 and s["verdict"].startswith("INCOMPLETE")


def test_prev_summary_compares_p_counts_and_cds(tmp_path):
    rc, s1, p = run(tmp_path, base_records())
    prev = tmp_path / "prev.json"
    prev.write_text(json.dumps(s1))
    recs = base_records()
    by_id(recs)["valid_0"]["parity"] = nev(1000, 2000, "A")
    rc, s2, p = run(tmp_path, recs, extra=("--prev-summary", str(prev)))
    assert rc == 0, p.stderr
    c = s2["p_vs_prev"]
    assert c["this"]["endpoint"]["non_empty_valid"]["valid"] == 1
    assert c["prev"]["endpoint"]["non_empty_valid"]["valid"] == 0
    assert c["this"]["cds"]["valid"]["tp_bp"] == 1000 and c["prev"]["cds"]["valid"]["tp_bp"] == 0


def test_prev_summary_accepts_epoch8_analyze_format(tmp_path):
    prev = tmp_path / "prev.json"
    prev.write_text(json.dumps({"production": {
        "status_by_set": {"train": {"empty": 24}}, "endpoint": {"non_empty_valid": 3, "distinct_signatures": 1,
                                                                "control_positives": 0, "all_pass": False},
        "cds_strand_aware": {"train": {"hit_bp": 5, "pred_bp": 6, "ref_bp": 7, "precision": 5 / 6, "recall": 5 / 7},
                             "valid": {"hit_bp": 0, "pred_bp": 0, "ref_bp": 7, "precision": None, "recall": 0.0}}}}))
    rc, s, p = run(tmp_path, base_records(), extra=("--prev-summary", str(prev)))
    assert rc == 0, p.stderr
    assert s["p_vs_prev"]["prev"]["cds"]["train"]["tp_bp"] == 5
    assert s["p_vs_prev"]["prev"]["endpoint"]["non_empty_valid"] == 3


# ---------------- decision_audit_ckpt.py pure helpers ----------------

def cohort_doc():
    return {"first_token_allowed_set": sorted(ALLOWED),
            "windows": [dict(w, input_batch_sha256="h" + w["locus_id"]) for w in cohort_windows()]}


def test_allowed_set_equal_passes():
    assert DA.check_allowed(list(reversed(ALLOWED)), cohort_doc()) == sorted(ALLOWED)


@pytest.mark.parametrize("bad", [ALLOWED + ["<gene>"], ALLOWED[:-1], ALLOWED[1:], ALLOWED + ["0"]])
def test_unexpected_allowed_set_raises(bad):
    with pytest.raises(DA.AuditError):
        DA.check_allowed(bad, cohort_doc())


def test_allowed_tokens_from_mask():
    inv = {0: "<s>", 1: "0", 2: "<empty>", 3: "1"}
    assert DA.allowed_tokens([False, True, True, True], inv) == ["0", "1", "<empty>"]


def test_p_empty_txnum_matches_manual_float64():
    lg = np.array([2.0, 0.5, -1.0, 3.0, 9.0])
    mask = np.array([True, True, False, True, False])
    p = DA.p_empty_txnum(lg, mask, 3)
    want = math.exp(3.0) / (math.exp(2.0) + math.exp(0.5) + math.exp(3.0))
    assert math.isclose(p, want, rel_tol=1e-12)


def test_p_empty_txnum_rejects_nonfinite_and_banned_empty():
    with pytest.raises(DA.AuditError):
        DA.p_empty_txnum(np.array([np.nan, 0.0, 1.0]), np.array([True, True, True]), 2)
    with pytest.raises(DA.AuditError):
        DA.p_empty_txnum(np.array([0.0, 1.0, 2.0]), np.array([True, True, False]), 2)


def test_cohort_check_passes_on_same_windows_any_order():
    w = [(x["locus_id"], x["set"]) for x in cohort_windows()][::-1]
    DA.check_cohort_windows(cohort_doc(), w)


@pytest.mark.parametrize("edit", ["drop", "set", "extra", "dup"])
def test_cohort_check_raises_on_mismatch(edit):
    w = [(x["locus_id"], x["set"]) for x in cohort_windows()]
    if edit == "drop":
        w = w[1:]
    elif edit == "set":
        w[0] = (w[0][0], "valid")
    elif edit == "extra":
        w.append(("new", "train"))
    else:
        w.append(w[0])
    with pytest.raises(DA.AuditError):
        DA.check_cohort_windows(cohort_doc(), w)


def test_digest_mismatches():
    c = cohort_doc()
    d = {w["locus_id"]: w["input_batch_sha256"] for w in c["windows"]}
    assert DA.digest_mismatches(c, d) == []
    d["train_3"] = "zz"
    del d["valid_1"]
    assert sorted(x["locus_id"] for x in DA.digest_mismatches(c, d)) == ["train_3", "valid_1"]


def test_parity_compare():
    base = {"L": {"raw_token_ids": [2, 0, 5, 2], "input_batch_sha256": "h", "probe_status": "empty"}}
    ok = DA.parity_compare("L", [2, 0, 5, 2], "h", base)
    assert ok["parity_ok"] and ok["production_status"] == "empty"
    assert not DA.parity_compare("L", [2, 0, 6, 2], "h", base)["parity_ok"]
    assert not DA.parity_compare("L", [2, 0, 5, 2], "g", base)["parity_ok"]
    assert not DA.parity_compare("L", [2, 0, 5], "h", base)["parity_ok"]
    m = DA.parity_compare("M", [2, 0, 5, 2], "h", base)
    assert not m["parity_ok"] and m["production_status"] is None


def test_verdict_ok_fail_error_missing():
    loci = ["a", "b", "c"]
    good = [{"locus_id": x, "parity_ok": True, "error": None} for x in loci]
    assert DA.verdict(good, loci)["verdict"] == "PARITY_OK"
    bad = [dict(good[0], parity_ok=False), dict(good[1], error="boom", parity_ok=None)]
    v = DA.verdict(bad, loci)
    assert v["verdict"] == "PARITY_FAIL"
    assert {f["locus_id"]: f["reason"] for f in v["failures"]} == {"a": "parity_mismatch", "b": "error",
                                                                   "c": "missing"}


def test_load_cohort_checks_sha(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps(cohort_doc()))
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    assert DA.load_cohort(p, h)["windows"][0]["locus_id"] == "train_0"
    with pytest.raises(DA.AuditError):
        DA.load_cohort(p, "0" * 64)


def test_new_out_dir_must_not_exist(tmp_path):
    DA.new_out_dir(tmp_path / "o")
    with pytest.raises(FileExistsError):
        DA.new_out_dir(tmp_path / "o")


def test_real_cohort_allowed_set_is_digits_and_empty():
    c = json.loads((Path("/mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/"
                         "a2_decode_modes_prereg_e12_20261102/COHORT_E12.json")).read_text())
    assert DA.check_allowed(ALLOWED, c) == sorted(ALLOWED)
    DA.check_cohort_windows(c, [(w["locus_id"], w["set"]) for w in c["windows"]])


# ---------------- Codex round 13 findings + epoch-8 check failure ----------------

def test_rows_sha_mismatch_exits_3(tmp_path):
    rc, js, _ = run(tmp_path, base_records(), rows_sha="0" * 64)
    assert rc == 3 and js["verdict"] == "INCOMPLETE" and js["reason"] == "rows_sha256"


def test_rows_split_or_species_mismatch_exits_3(tmp_path):
    rs = rows()
    rs[0]["split"] = "valid"
    rc, js, _ = run(tmp_path, base_records(), rows_=rs)
    assert rc == 3 and js["reason"] == "rows_association"
    rs = rows()
    rs[-1]["species"] = "Y"
    rc, js, _ = run(tmp_path, base_records(), rows_=rs)
    assert rc == 3 and js["reason"] == "rows_association"


def test_digest_fail_without_records_file_exits_3(tmp_path):
    rc, js, _ = run(tmp_path, [], verdict="COHORT_DIGEST_FAIL", n=0, write_recs=False)
    assert rc == 3 and js["verdict"] == "INCOMPLETE"


def test_missing_verdict_file_exits_3(tmp_path):
    rc, js, _ = run(tmp_path, base_records(), write_verdict=False)
    assert rc == 3 and js["verdict"] == "INCOMPLETE" and js["reason"] == "artifact"


def test_missing_records_file_with_parity_ok_exits_3(tmp_path):
    rc, js, _ = run(tmp_path, [], n=60, write_recs=False)
    assert rc == 3 and js["reason"] == "artifact"


@pytest.mark.parametrize("which", ["parity", "forced"])
def test_status_empty_but_not_exact_empty_tokens_exits_3(tmp_path, which):
    recs = base_records()
    recs[0][which] = dict(EMPTY_OUT, is_empty=False)
    rc, js, _ = run(tmp_path, recs)
    assert rc == 3 and js["reason"] == "empty_predicate"
    recs = base_records()
    recs[1][which] = dict(nev(1, 9), is_empty=True)
    rc, js, _ = run(tmp_path, recs)
    assert rc == 3 and js["reason"] == "empty_predicate"


def test_without_prev_summary_report_lists_missing_component(tmp_path):
    rc, js, _ = run(tmp_path, base_records())
    assert rc == 0 and js["verdict"] == "COMPLETE"
    assert js["report_complete"] is False and js["registered_components_missing"] == ["p_vs_prev"]


def test_registered_windows_drop_pilot_reported_and_reject_unknown_sets():
    w = [(x["locus_id"], x["set"]) for x in cohort_windows()]
    extra = [(f"Ath{i}", "pilot_reported") for i in range(12)]
    assert DA.registered_windows(w + extra) == w
    with pytest.raises(DA.AuditError):
        DA.registered_windows(w + [("x", "holdout")])
