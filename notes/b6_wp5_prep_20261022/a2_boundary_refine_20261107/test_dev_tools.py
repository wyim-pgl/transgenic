"""Regression tests for development metrics and the archived v2s dependencies."""
import hashlib
import importlib.util
import json
from pathlib import Path
import runpy
import sys

import pytest

HERE = Path(__file__).parent


def run_dev(tmp_path, monkeypatch, capsys, gsf, invalid=0):
    rows = [{"rn": i, "sequence": "ATGAAATAATAA", "gff": gsf} for i in range(24)]
    records = [{"rn": i, "set": "train", "parity": {
        "status": "invalid" if i < invalid else "non-empty-valid",
        "gsf_normalized": None if i < invalid else gsf,
    }} for i in range(24)]
    rp, op = tmp_path / "rows.jsonl", tmp_path / "records.jsonl"
    rp.write_text("".join(json.dumps(x) + "\n" for x in rows))
    op.write_text("".join(json.dumps(x) + "\n" for x in records))
    script = HERE / "v2" / "dev_v2.py"
    monkeypatch.setattr(sys, "argv", [str(script), str(op), str(rp)])
    runpy.run_path(str(script), run_name="__main__")
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("strands", [("+", "+"), ("-", "-"), ("+", "-")])
def test_identical_overlapping_cds_have_perfect_recall(tmp_path, monkeypatch, capsys, strands):
    a, b = strands
    gsf = f"0|CDS0|9|{a}|A;3|CDS1|12|{b}|A>CDS0;CDS1"
    result = run_dev(tmp_path, monkeypatch, capsys, gsf)
    assert result["id"] == {"b_prec": 1.0, "b_rec": 1.0, "iv_prec": 1.0,
                            "bp_prec": 1.0, "bp_rec": 1.0}


def test_invalid_predictions_still_contribute_reference_bases(tmp_path, monkeypatch, capsys):
    gsf = "0|CDS0|9|+|A;3|CDS1|12|+|A>CDS0;CDS1"
    result = run_dev(tmp_path, monkeypatch, capsys, gsf, invalid=12)
    assert result["id"]["bp_rec"] == 0.5
    assert result["id"]["bp_prec"] == 1.0
    assert result["id"]["b_rec"] == 0.5


def test_empty_references_and_predictions_have_undefined_metrics(tmp_path, monkeypatch, capsys):
    result = run_dev(tmp_path, monkeypatch, capsys, "", invalid=24)
    for arm in ("id", "v1", "v2"):
        assert all(value is None for value in result[arm].values())


def test_v2s_dev_dependencies_match_manifest_and_run_fallback():
    directory = HERE / "v2s"
    spec = importlib.util.spec_from_file_location("dev_v2s_review_test", directory / "dev_v2s.py")
    dev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dev)
    manifest = {name: digest for digest, name in
                (line.split() for line in (directory / "SHA256SUMS").read_text().splitlines())}
    optional_discarded = {"byproduct_A_pwm_params_all.NOT_USED_amendment1.json"}
    missing = {name for name in manifest if not (directory / name).is_file()}
    assert missing <= optional_discarded, f"Missing required v2s manifest files: {sorted(missing - optional_discarded)}"
    for name, digest in manifest.items():
        if name in optional_discarded and not (directory / name).is_file():
            continue
        assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest, name
    for name, digest in dev.EXPECTED_CODE.items():
        assert manifest[name] == digest
    # No start motif: the selected PWM fallback must load the restored r5 module too.
    hooks = dev.sp.load_hooks(directory / "v2s_rule.json")
    gsf = "0|CDS1|9|+|A>CDS1"
    text, info = dev.v2_fn(**hooks)(gsf, "C" * 12)
    assert text == gsf
    assert info["v1_fallback"] == 1
