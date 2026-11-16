"""Tests for eval_refine_v2.py. Run: python -m pytest -q test_eval_v2.py"""
import importlib.util, json, pathlib, subprocess, sys
HERE = pathlib.Path(__file__).parent
spec = importlib.util.spec_from_file_location("te", HERE / "test_eval.py")
te = importlib.util.module_from_spec(spec); spec.loader.exec_module(te)

#           0123456789012345678901234567890123456789
TWO_EXON = "CCCCATGAAACCCGTAAGTTTTTCAGGGGAAATAACCCC"
TRUE = "4|CDS1|13|+|A;26|CDS2|35|+|A>CDS1|CDS2"
PRED = "5|CDS1|16|+|A;24|CDS2|36|+|A>CDS1|CDS2"      # v1 snaps the donor to the decoy GT@17; v2 finds the ORF


def _inputs():
    recs, rows = te._ok_inputs()
    for i in (0, 24):                                  # one train and one valid window with a gene
        recs[i]["parity"] = {"status": "non-empty-valid", "gsf_normalized": PRED}
        rows[i].update(sequence=TWO_EXON, gff=TRUE)
    return recs, rows


def _run(out, rp, sha, *extra):
    return subprocess.run([sys.executable, "-I", str(HERE / "eval_refine_v2.py"), str(out), str(rp), "--rows-sha256",
                           sha, *extra], capture_output=True, text=True)


def test_three_arms_and_v2_better_than_v1(tmp_path):
    out, rp, sha = te._write(tmp_path, *_inputs())
    p = _run(out, rp, sha); assert p.returncode == 0, p.stderr
    d = json.loads(p.stdout)
    assert d["verdict"] == "COMPLETE" and d["arms"] == ["identity", "v1", "v2"]
    for st in ("train", "valid"):
        s = d["splits"][st]
        assert s["identity"]["boundary_matched"] == 0
        assert s["v1"]["boundary_matched"] == 3 and s["v2"]["boundary_matched"] == 4 and s["v2"]["boundary_ref"] == 4
        assert s["v2"]["refine_info"]["orf"] == 1
        assert s["better_than_v1"]["v2"]["helpful"] is True
    assert d["better_than_v1_both"] == {"v2": True}


def test_v1_arm_is_the_r5_k15_block_and_identity_matches_r5_k0(tmp_path):
    out, rp, sha = te._write(tmp_path, *_inputs())
    d = json.loads(_run(out, rp, sha).stdout)
    r5 = json.loads(te._run(out, rp, sha).stdout)
    for st in ("train", "valid"):
        assert d["splits"][st]["v1"] == r5["splits"][st]["k15"]
        k0 = r5["splits"][st]["k0"]
        assert all(d["splits"][st]["identity"][k] == k0[k] for k in k0 if k != "refine_info")


def test_better_false_when_v2_equals_v1(tmp_path):
    recs, rows = _inputs()
    recs[24]["parity"]["gsf_normalized"] = "5|CDS1|12|+|A;24|CDS2|36|+|A>CDS1|CDS2"   # v1 already reaches the truth
    out, rp, sha = te._write(tmp_path, recs, rows)
    d = json.loads(_run(out, rp, sha).stdout)
    assert d["splits"]["valid"]["better_than_v1"]["v2"]["helpful"] is False
    assert d["better_than_v1_both"] == {"v2": False}


def test_r5_incomplete_verdict_is_passed_through(tmp_path):
    recs, rows = _inputs(); out, rp, sha = te._write(tmp_path, recs[:-1], rows)
    p = _run(out, rp, sha)
    assert p.returncode == 3 and json.loads(p.stdout)["verdict"] == "INCOMPLETE"


def test_arms_argument_is_validated(tmp_path):
    out, rp, sha = te._write(tmp_path, *_inputs())
    assert _run(out, rp, sha, "--arms", "identity,v2").returncode == 2      # v1 is always required
    assert _run(out, rp, sha, "--arms", "identity,v1,v2s").returncode == 2  # v2s needs --v2s
    p = _run(out, rp, sha, "--arms", "identity,v1"); assert p.returncode == 0
    assert "v2" not in json.loads(p.stdout)["splits"]["train"]


def test_every_arm_uses_one_snapshot_even_if_the_files_change_during_the_r5_run(tmp_path, monkeypatch, capsys):
    import importlib.util
    spec = importlib.util.spec_from_file_location("ev2", HERE / "eval_refine_v2.py")
    ev2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev2)
    recs, rows = _inputs(); out, rp, sha = te._write(tmp_path, recs, rows)
    original = (out / "records.jsonl").read_bytes()
    real = subprocess.run
    def tamper_run_restore(*a, **k):
        bad = [dict(x) for x in recs]
        for i in (0, 24):                               # drop the plans: CDS coordinates (identity arm) stay the same
            bad[i] = dict(bad[i], parity=dict(bad[i]["parity"], gsf_normalized=PRED.split(">")[0]))
        (out / "records.jsonl").write_text("".join(json.dumps(x) + "\n" for x in bad))
        r = real(*a, **k)
        (out / "records.jsonl").write_bytes(original)
        return r
    monkeypatch.setattr(ev2.subprocess, "run", tamper_run_restore)
    monkeypatch.setattr(sys, "argv", ["eval_refine_v2.py", str(out), str(rp), "--rows-sha256", sha])
    ev2.main()
    d = json.loads(capsys.readouterr().out)
    assert d["verdict"] == "COMPLETE"
    for st in ("train", "valid"):                       # v1 comes from the snapshot, not from the tampered file
        assert d["splits"][st]["v1"]["boundary_matched"] == 3 and d["splits"][st]["v2"]["boundary_matched"] == 4


def test_output_records_the_input_hashes_by_role(tmp_path):
    import hashlib
    recs, rows = _inputs(); out, _, _ = te._write(tmp_path, recs, rows)
    other = tmp_path / "other"; other.mkdir()
    rp = other / "records.jsonl"                        # a rows file whose basename collides with the audit records
    rp.write_bytes("".join(json.dumps(r) + "\n" for r in rows).encode()); sha = hashlib.sha256(rp.read_bytes()).hexdigest()
    d = json.loads(_run(out, rp, sha).stdout)
    assert d["input_sha256"] == {"verdict": hashlib.sha256((out / "VERDICT.json").read_bytes()).hexdigest(),
                                 "records": hashlib.sha256((out / "records.jsonl").read_bytes()).hexdigest(), "rows": sha}
