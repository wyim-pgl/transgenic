"""Unit tests for the per-species B5 merge (issue #50): rn uniqueness, every table, one gene_split, refusals."""
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
duckdb = pytest.importorskip("duckdb")
SCRIPT = ROOT / "scripts" / "merge_b5_databases.py"


def _load(path, name):
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    sys.modules[name] = mod
    exec(compile(path.read_text(), str(path), "exec"), mod.__dict__)
    return mod


@pytest.fixture(scope="module")
def b5():
    return _load(ROOT / "src" / "transgenic" / "datasets" / "build_b5.py", "build_b5")


@pytest.fixture(scope="module")
def merge_mod():
    return _load(SCRIPT, "merge_b5_databases_mod")


MANIFEST = ("split_file_sha256", "rc_mode", "build_version", "ordering_version", "window_policy", "duckdb_version")


def _species_db(path, b5, species, n_rows, *, git_commit="abc1234", split_sha="904c6265", window_policy="tile6144-v3", seq_len=30720):
    """A minimal stand-in for one per-species build: rn restarts at 1, gene_split holds the whole frozen table."""
    con = duckdb.connect(str(path))
    b5.ensure_schema(con)
    # Model the pre-#57 frozen source schema; merge must accept missing diagnostics.
    con.sql("ALTER TABLE build_manifest DROP COLUMN tier_margin_unguaranteed")
    con.sql("CREATE TABLE IF NOT EXISTS window_genes (species_id VARCHAR, window_id VARCHAR, gene_id VARCHAR, is_rc BOOLEAN)")
    con.sql("CREATE TABLE IF NOT EXISTS tile_blocks (species_id VARCHAR, chromosome VARCHAR, start0 INT, end0 INT, split VARCHAR)")
    con.sql("CREATE TABLE IF NOT EXISTS rejected_records (species_id VARCHAR, gene_id VARCHAR, reason VARCHAR)")
    for i in range(n_rows):
        wid = f"{species}:Chr1:{i * 30720}-{(i + 1) * 30720}"
        con.execute(
            "INSERT INTO geneList (rn, geneModel, start, fin, strand, chromosome, sequence, gff, species_id, gene_id, split, "
            "is_rc, strict_holdout, ordering_version, build_version, split_file_sha256, window_policy, train_weight, gene_id_original) "
            "VALUES (nextval('row_id'), ?, ?, ?, '+', 'Chr1', ?, ?, ?, ?, 'train', false, false, 'gsf-order-v1', 'gsf-contract-v1', ?, ?, 1.0, ?)",
            [wid, i * 30720, (i + 1) * 30720, "A" * seq_len, "0|CDS1|300|+|A>CDS1", species, wid, split_sha, window_policy, wid])
    con.executemany("INSERT INTO window_genes VALUES (?,?,?,?)", [[species, f"{species}:Chr1:0-30720", f"{species}_g{i}", False] for i in range(3)])
    con.execute("INSERT INTO tile_blocks VALUES (?,?,?,?,?)", [species, "Chr1", 0, 100000, "train"])
    con.execute("INSERT INTO rejected_records VALUES (?,?,?)", [species, "gx", "masked fraction 0.7 > 0.6"])
    con.execute("INSERT INTO gene_key_map VALUES (?,?,?,?,?,?,?)", [species, "g1", "G1", "G1", "Chr1", 0, 100])
    # the frozen split table is loaded into every per-species build, identically
    con.executemany("INSERT INTO gene_split VALUES (?,?,?,?,?,?,?)",
                    [[sp, f"{sp}_g{i}", f"OG{i}", "train", False, 123, "v1"] for sp in ("Athaliana", "Gmax") for i in range(5)])
    con.execute("INSERT INTO build_manifest VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [species, "g.fa", "fa" * 32, "g.gff", "gf" * 32, split_sha, "isoform-only", n_rows, 0, 1, "{}",
                 "gsf-contract-v1", "gsf-order-v1", window_policy, git_commit, "2026-09-03T00:00:00", duckdb.__version__])
    con.close()


def _run(src, out, manifest, expect=2, extra_args=("--allow-done-markers", "--allow-legacy-manifest")):
    cmd = [sys.executable, str(SCRIPT), "--src-dir", str(src), "--out", str(out), "--expect-species", str(expect)]
    if manifest is not None:
        cmd.extend(["--manifest", str(manifest)])
    cmd.extend(extra_args)
    return subprocess.run(cmd, capture_output=True, text=True)


@pytest.fixture(scope="module")
def _two_species_template(tmp_path_factory, b5):
    src = tmp_path_factory.mktemp("two_species_template") / "full"
    src.mkdir()
    _species_db(src / "Athaliana.db", b5, "Athaliana", 4)
    _species_db(src / "Gmax.db", b5, "Gmax", 6)
    for s in ("Athaliana", "Gmax"):
        (src / f"{s}.DONE").write_text("2026-09-03T00:00:00")
    return src


@pytest.fixture
def two_species(tmp_path, _two_species_template):
    src = tmp_path / "full"
    shutil.copytree(_two_species_template, src)
    return src


def test_merge_renumbers_rn_and_keeps_every_row(two_species, tmp_path):
    out, man = tmp_path / "b5.db", tmp_path / "freeze.json"
    r = _run(two_species, out, man)
    assert r.returncode == 0, r.stderr
    con = duckdb.connect(str(out), read_only=True)
    assert con.sql("SELECT count(*), count(DISTINCT rn) FROM geneList").fetchone() == (10, 10)
    assert con.sql("SELECT min(rn), max(rn) FROM geneList").fetchone() == (1, 10)
    # species order is the sorted file order, and each species keeps a contiguous rn block
    assert con.sql("SELECT min(rn), max(rn) FROM geneList WHERE species_id = 'Athaliana'").fetchone() == (1, 4)
    assert con.sql("SELECT min(rn), max(rn) FROM geneList WHERE species_id = 'Gmax'").fetchone() == (5, 10)
    con.close()


def test_merge_copies_gene_split_once_and_other_tables_per_species(two_species, tmp_path):
    out, man = tmp_path / "b5.db", tmp_path / "freeze.json"
    assert _run(two_species, out, man).returncode == 0
    con = duckdb.connect(str(out), read_only=True)
    assert con.sql("SELECT count(*) FROM gene_split").fetchone()[0] == 10          # not 20: copied once
    assert con.sql("SELECT count(*) FROM build_manifest").fetchone()[0] == 2       # one row per species
    assert con.sql("SELECT count(*) FROM window_genes").fetchone()[0] == 6
    assert con.sql("SELECT count(*) FROM tile_blocks").fetchone()[0] == 2
    assert con.sql("SELECT count(*) FROM rejected_records").fetchone()[0] == 2
    assert con.sql("SELECT count(*) FROM gene_key_map").fetchone()[0] == 2
    con.close()


def test_freeze_manifest_records_content_hash_and_commits(two_species, tmp_path):
    out, man = tmp_path / "b5.db", tmp_path / "freeze.json"
    assert _run(two_species, out, man).returncode == 0
    m = json.loads(man.read_text())
    assert m["geneList_rows"] == 10
    assert len(m["geneList_content_sha256"]) == 64
    assert m["rows_by_species"] == {"Athaliana": 4, "Gmax": 6}
    assert m["git_commits"] == {"abc1234": ["Athaliana", "Gmax"]}
    assert len(m["file_md5"]) == 32
    assert m["frozen_inputs"]["window_policy"] == "tile6144-v3"
    assert m["completion_evidence"] == {"mode": "legacy_done_markers", "allow_done_markers": True, "verified": False}


def test_content_hash_is_independent_of_the_duckdb_file(two_species, tmp_path):
    """Two merges of the same inputs agree on the content hash even if the file bytes differ."""
    a, b = tmp_path / "a.db", tmp_path / "b.db"
    ma, mb = tmp_path / "a.json", tmp_path / "b.json"
    assert _run(two_species, a, ma).returncode == 0
    assert _run(two_species, b, mb).returncode == 0
    ja, jb = json.loads(ma.read_text()), json.loads(mb.read_text())
    assert ja["geneList_content_sha256"] == jb["geneList_content_sha256"]
    assert ja["table_content_sha256"] == jb["table_content_sha256"]


def test_merge_refuses_a_frozen_input_mismatch(tmp_path, b5):
    src = tmp_path / "full"
    src.mkdir()
    _species_db(src / "Athaliana.db", b5, "Athaliana", 3)
    _species_db(src / "Gmax.db", b5, "Gmax", 3, window_policy="tier6144-v2")   # different recipe
    for s in ("Athaliana", "Gmax"):
        (src / f"{s}.DONE").write_text("x")
    r = _run(src, tmp_path / "b5.db", tmp_path / "f.json")
    assert r.returncode != 0 and "disagree on a frozen input" in r.stdout + r.stderr
    assert not (tmp_path / "b5.db").exists()


def test_merge_refuses_a_missing_done_marker_and_an_existing_output(two_species, tmp_path):
    (two_species / "Gmax.DONE").unlink()
    r = _run(two_species, tmp_path / "b5.db", tmp_path / "f.json")
    assert r.returncode != 0 and "DONE" in r.stdout + r.stderr
    (two_species / "Gmax.DONE").write_text("x")
    out = tmp_path / "b5.db"
    assert _run(two_species, out, tmp_path / "f.json").returncode == 0
    r = _run(two_species, out, tmp_path / "f2.json")
    assert r.returncode != 0 and "refusing to overwrite" in r.stdout + r.stderr


def test_merge_refuses_a_wrong_species_count(two_species, tmp_path):
    r = _run(two_species, tmp_path / "b5.db", tmp_path / "f.json", expect=9)
    assert r.returncode != 0 and "expected 9" in r.stdout + r.stderr


def _big_species_db(path, b5, species, n_rows):
    """A wide-but-trivial source built entirely in SQL: 300k rows through executemany would dominate the suite."""
    con = duckdb.connect(str(path))
    b5.ensure_schema(con)
    # Model the pre-#57 frozen source schema; merge must accept missing diagnostics.
    con.sql("ALTER TABLE build_manifest DROP COLUMN tier_margin_unguaranteed")
    for ddl in ("window_genes (species_id VARCHAR, window_id VARCHAR, gene_id VARCHAR, is_rc BOOLEAN)",
                "tile_blocks (species_id VARCHAR, chromosome VARCHAR, start0 INT, end0 INT, split VARCHAR)",
                "rejected_records (species_id VARCHAR, gene_id VARCHAR, reason VARCHAR)"):
        con.sql(f"CREATE TABLE IF NOT EXISTS {ddl}")
    con.sql(f"""INSERT INTO geneList (rn, geneModel, start, fin, strand, chromosome, sequence, gff, species_id, gene_id,
                                      split, is_rc, strict_holdout, ordering_version, build_version, split_file_sha256,
                                      window_policy, train_weight, gene_id_original)
                SELECT i + 1, '{species}:Chr1:' || i, i * 100, (i + 1) * 100, '+', 'Chr1', 'A',
                       '0|CDS1|300|+|A>CDS1', '{species}', '{species}:Chr1:' || i, 'train', false, false,
                       'gsf-order-v1', 'gsf-contract-v1', '904c6265', 'tile6144-v3', 1.0, '{species}:Chr1:' || i
                FROM range({n_rows}) t(i)""")
    con.sql("DROP SEQUENCE IF EXISTS row_id")
    con.sql(f"CREATE SEQUENCE row_id START {n_rows + 1}")
    con.execute("INSERT INTO build_manifest VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [species, "g.fa", "fa" * 32, "g.gff", "gf" * 32, "904c6265", "isoform-only", n_rows, 0, 0, "{}",
                 "gsf-contract-v1", "gsf-order-v1", "tile6144-v3", "abc1234", "2026-09-03T00:00:00", duckdb.__version__])
    con.close()


def test_merged_rn_follows_the_source_rn_order(tmp_path, b5):
    """A sequence in the SELECT list is evaluated during the scan, not in ORDER BY order.

    The scramble appears once the sort exceeds one sort block: measured with duckdb 1.5.5, an
    `INSERT ... SELECT nextval(...) ... ORDER BY rn` is exact at 100,000 rows and wrong for 262,144 of
    300,000 (2 threads) and for 300,000 of 300,000 (16 threads). So the source here has to be larger than
    that boundary for the test to be able to fail at all; at 30,000 rows nextval looks perfectly correct.
    """
    src = tmp_path / "full"
    src.mkdir()
    n = 300000
    _big_species_db(src / "Athaliana.db", b5, "Athaliana", n)
    _big_species_db(src / "Gmax.db", b5, "Gmax", 1000)
    for s in ("Athaliana", "Gmax"):
        (src / f"{s}.DONE").write_text("x")
    out, man = tmp_path / "b5.db", tmp_path / "f.json"
    assert _run(src, out, man).returncode == 0
    con = duckdb.connect(str(out), read_only=True)
    con.sql(f"ATTACH '{src / 'Athaliana.db'}' AS a (READ_ONLY)")
    wrong = con.sql("SELECT count(*) FROM geneList m JOIN a.geneList s ON s.geneModel = m.geneModel "
                    "WHERE m.species_id = 'Athaliana' AND m.rn <> s.rn").fetchone()[0]
    assert wrong == 0, f"{wrong} of {n} Athaliana rows are not in source rn order"
    con.sql(f"ATTACH '{src / 'Gmax.db'}' AS g (READ_ONLY)")
    wrong_g = con.sql("SELECT count(*) FROM geneList m JOIN g.geneList s ON s.geneModel = m.geneModel "
                      "WHERE m.species_id = 'Gmax' AND m.rn <> s.rn + ?", params=[n]).fetchone()[0]
    assert wrong_g == 0
    con.close()


def test_merge_leaves_the_sequence_past_the_last_row(two_species, tmp_path):
    out = tmp_path / "b5.db"
    assert _run(two_species, out, tmp_path / "f.json").returncode == 0
    con = duckdb.connect(str(out))
    assert con.sql("SELECT nextval('row_id')").fetchone()[0] == 11   # 10 rows merged
    con.close()


def test_merge_refuses_an_excluded_species(tmp_path, b5):
    """--src-dir is globbed: a stray Zmays.db must not be merged in (docs/gsf_spec_v1.md 7-8)."""
    src = tmp_path / "full"
    src.mkdir()
    _species_db(src / "Athaliana.db", b5, "Athaliana", 3)
    _species_db(src / "Zmays.db", b5, "Zmays", 3)
    for s in ("Athaliana", "Zmays"):
        (src / f"{s}.DONE").write_text("x")
    r = _run(src, tmp_path / "b5.db", tmp_path / "f.json")
    assert r.returncode != 0 and "excluded species" in r.stdout + r.stderr
    assert not (tmp_path / "b5.db").exists()



def test_merge_preserves_new_margin_metadata_and_accepts_legacy_sources(two_species):
    src = two_species
    con = duckdb.connect(str(src / "Athaliana.db"))
    con.sql("ALTER TABLE build_manifest ADD COLUMN tier_margin_unguaranteed VARCHAR")
    value = json.dumps({"not_covered_with_margin": {"30720": 1}})
    con.execute("UPDATE build_manifest SET tier_margin_unguaranteed = ?", [value])
    con.close()
    out = src.parent / "with_margin.db"
    run = _run(src, out, src.parent / "with_margin.json")
    assert run.returncode == 0, run.stderr
    con = duckdb.connect(str(out), read_only=True)
    recorded = dict(con.sql("SELECT species_id, tier_margin_unguaranteed FROM build_manifest").fetchall())
    assert recorded == {"Athaliana": value, "Gmax": None}
    con.close()


def _status_fixture(src, mod):
    records = []
    for path in sorted(src.glob('*.db')):
        con = duckdb.connect(str(path), read_only=True)
        cur = con.execute('SELECT * FROM build_manifest')
        manifest = dict(zip([c[0] for c in cur.description], cur.fetchone()))
        con.close()
        mp = path.with_suffix('.build_manifest.json')
        mp.write_text(json.dumps(manifest))
        rp = Path(str(path) + '.rejected.json')
        rp.write_text('[]')
        records.append(dict(species=path.stem, exit_status=0, completion_ok=True,
                            command=['builder', '--db', str(path)], manifest=str(mp),
                            rejection_json=str(rp), rejection_sha256=mod.sha256(str(rp))))
    status = src / 'build-status.json'
    status.write_text(json.dumps(dict(status='SUCCESS', exit_status=0, species=records)))
    return status


# every fault but 'invalid' has its own guard, so validation is left passing for those: a validator
# that failed for all of them would let a deleted guard keep passing this test at the validation step.
FAULT_GUARDS = {
    'missing': ('build status species set is missing, duplicated, or unexpected', 0),
    'duplicate': ('build status species set is missing, duplicated, or unexpected', 0),
    'failed': ('build is not clean and complete', 0),
    'incomplete': ('build is not clean and complete', 0),
    'wrong_db': ('status names a different database', 0),
    'stale_rejection': ('rejection evidence changed', 0),
    'stale_manifest': ('build manifest evidence differs from database', 0),
    'invalid': ('fresh species validation failed', 1),
}


@pytest.mark.parametrize('fault', sorted(FAULT_GUARDS))
def test_status_completion_fails_closed(two_species, merge_mod, monkeypatch, fault):
    status = _status_fixture(two_species, merge_mod)
    value = json.loads(status.read_text())
    row = value['species'][0]
    if fault == 'missing': value['species'].pop()
    if fault == 'duplicate': value['species'][1] = row
    if fault == 'failed': row['exit_status'] = 1
    if fault == 'incomplete': row['completion_ok'] = False
    if fault == 'wrong_db': row['command'][-1] += '.other'
    if fault == 'stale_rejection': Path(row['rejection_json']).write_text('[1]')
    if fault == 'stale_manifest': Path(row['manifest']).write_text('{}')
    status.write_text(json.dumps(value))
    expected, expected_calls = FAULT_GUARDS[fault]
    calls = []
    def validate(path):
        calls.append(path)
        ok = fault != 'invalid'
        return {'ok': ok, 'violations': [] if ok else ['bad'], 'rows_by_species': {Path(path).stem: 1}}
    monkeypatch.setattr(merge_mod._b5, 'validate_b5_database', validate)
    with pytest.raises(SystemExit) as raised:
        merge_mod.completion_from_status([str(p) for p in sorted(two_species.glob('*.db'))], str(status))
    assert expected in str(raised.value)
    assert len(calls) == expected_calls


def test_status_completion_records_current_evidence(two_species, merge_mod, monkeypatch):
    status = _status_fixture(two_species, merge_mod)
    calls = []
    def validate(path):
        calls.append(path)
        return {'ok': True, 'violations': [], 'rows_by_species': {Path(path).stem: 1}}
    monkeypatch.setattr(merge_mod._b5, 'validate_b5_database', validate)
    sources = [str(p) for p in sorted(two_species.glob('*.db'))]
    result = merge_mod.completion_from_status(sources, str(status))
    assert calls == sources
    assert result['sha256'] == merge_mod.sha256(str(status))
    for p in sources:
        sp = Path(p).stem
        rec = result['species'][sp]
        assert rec['database_sha256'] == merge_mod.sha256(p)
        assert rec['manifest_sha256'] == merge_mod.sha256(str(two_species / f'{sp}.build_manifest.json'))
        assert rec['rejection_sha256'] == merge_mod.sha256(str(p) + '.rejected.json')


def test_merge_requires_build_status_by_default(two_species, tmp_path):
    out, man = tmp_path / "b5.db", tmp_path / "freeze.json"
    r = _run(two_species, out, man, extra_args=())
    assert r.returncode != 0
    assert "--build-status" in r.stdout + r.stderr
    assert not out.exists() and not man.exists()


def test_merge_refuses_build_status_with_allow_done_markers(two_species, merge_mod, tmp_path):
    status = _status_fixture(two_species, merge_mod)
    out, man = tmp_path / "b5.db", tmp_path / "freeze.json"
    r = _run(two_species, out, man, extra_args=("--build-status", str(status), "--allow-done-markers"))
    assert r.returncode != 0
    assert "both --build-status and --allow-done-markers" in r.stdout + r.stderr
    assert not out.exists() and not man.exists()


def test_merge_allow_done_markers_refuses_manifest_without_allow_legacy_manifest(two_species, tmp_path):
    out, man = tmp_path / "b5.db", tmp_path / "freeze.json"
    r = _run(two_species, out, man, extra_args=("--allow-done-markers",))
    assert r.returncode != 0
    assert "--allow-legacy-manifest" in r.stdout + r.stderr
    assert not out.exists() and not man.exists()


def test_merge_allow_done_markers_without_manifest_succeeds(two_species, tmp_path):
    out = tmp_path / "b5.db"
    r = _run(two_species, out, None, extra_args=("--allow-done-markers",))
    assert r.returncode == 0, r.stderr
    assert out.exists()


def test_merge_allow_legacy_manifest_requires_allow_done_markers(two_species, merge_mod, tmp_path):
    status = _status_fixture(two_species, merge_mod)
    out, man = tmp_path / "b5.db", tmp_path / "freeze.json"
    r = _run(two_species, out, man, extra_args=("--build-status", str(status), "--allow-legacy-manifest"))
    assert r.returncode != 0
    assert "--allow-done-markers" in r.stdout + r.stderr
    assert not out.exists() and not man.exists()


def test_merge_with_build_status_requires_manifest(two_species, merge_mod, tmp_path):
    status = _status_fixture(two_species, merge_mod)
    out = tmp_path / "b5.db"
    r = _run(two_species, out, None, extra_args=("--build-status", str(status)))
    assert r.returncode != 0
    assert "--manifest is required" in r.stdout + r.stderr
    assert not out.exists()


def test_merge_with_build_status_records_completion_evidence(two_species, merge_mod, tmp_path, monkeypatch):
    status = _status_fixture(two_species, merge_mod)
    monkeypatch.setattr(
        merge_mod._b5,
        "validate_b5_database",
        lambda p: {"ok": True, "violations": [], "rows_by_species": {Path(p).stem: 1}},
    )
    out, man = tmp_path / "b5.db", tmp_path / "freeze.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "--src-dir", str(two_species),
            "--build-status", str(status),
            "--out", str(out),
            "--manifest", str(man),
            "--expect-species", "2",
        ],
    )
    merge_mod.main()
    assert out.exists() and man.exists()
    m = json.loads(man.read_text())
    assert m["completion_evidence"]["sha256"] == merge_mod.sha256(str(status))
    assert set(m["completion_evidence"]["species"]) == {"Athaliana", "Gmax"}


MALFORMED_RECEIPT_CASES = [
    ("missing_status_file", "failed to read/parse", 0),
    ("bad_status_json", "failed to read/parse", 0),
    ("bad_status_utf8", "failed to read/parse", 0),
    ("non_dict_root", "root must be an object", 0),
    ("missing_species_key", "missing required 'species'", 0),
    ("non_list_species_dict", "'species' must be a list", 0),
    ("non_list_species_str", "'species' must be a list", 0),
    ("non_dict_record", "species[0] must be an object", 0),
    ("string_command", "'command' must be a list of strings", 0),
    ("non_str_command_arg", "'command' must be a list of strings", 0),
    ("non_str_manifest", "'manifest' must be a non-empty string", 0),
    ("non_str_rejection_json", "'rejection_json' must be a non-empty string", 0),
    ("non_str_rejection_sha256", "'rejection_sha256' must be a non-empty string", 0),
    ("missing_manifest_file", "manifest: failed to read/parse", 0),
    ("bad_manifest_json", "manifest: failed to read/parse", 0),
    ("non_dict_manifest_json", "must be an object", 0),
    ("missing_rejection_json", "rejection_json: failed to read/parse", 0),
    ("bad_rejection_json", "rejection_json: failed to read/parse", 0),
    ("non_dict_validator", "expected dict", 1),
    ("malformed_rows_by_species", "fresh species validation failed", 1),
]


@pytest.mark.parametrize(("case", "expected", "expected_calls"), MALFORMED_RECEIPT_CASES)
def test_status_completion_malformed_receipt_contextual_system_exit(two_species, merge_mod, monkeypatch, case, expected, expected_calls):
    status = _status_fixture(two_species, merge_mod)
    value = json.loads(status.read_text())
    row = value["species"][0]
    if case == "missing_status_file":
        status.unlink()
    elif case == "bad_status_json":
        status.write_text("{not-json")
    elif case == "bad_status_utf8":
        status.write_bytes(b"\xff\xfe\xfd")
    elif case == "non_dict_root":
        status.write_text("[]")
    elif case == "missing_species_key":
        del value["species"]
        status.write_text(json.dumps(value))
    elif case == "non_list_species_dict":
        value["species"] = {}
        status.write_text(json.dumps(value))
    elif case == "non_list_species_str":
        value["species"] = "Athaliana"
        status.write_text(json.dumps(value))
    elif case == "non_dict_record":
        value["species"][0] = "not-a-dict"
        status.write_text(json.dumps(value))
    elif case == "string_command":
        row["command"] = f"builder --db {two_species / 'Athaliana.db'}"
        status.write_text(json.dumps(value))
    elif case == "non_str_command_arg":
        row["command"] = ["builder", "--db", 123]
        status.write_text(json.dumps(value))
    elif case == "non_str_manifest":
        row["manifest"] = 123
        status.write_text(json.dumps(value))
    elif case == "non_str_rejection_json":
        row["rejection_json"] = None
        status.write_text(json.dumps(value))
    elif case == "non_str_rejection_sha256":
        row["rejection_sha256"] = 123
        status.write_text(json.dumps(value))
    elif case == "missing_manifest_file":
        Path(row["manifest"]).unlink()
    elif case == "bad_manifest_json":
        Path(row["manifest"]).write_text("{bad")
    elif case == "non_dict_manifest_json":
        Path(row["manifest"]).write_text("[]")
    elif case == "missing_rejection_json":
        Path(row["rejection_json"]).unlink()
    elif case == "bad_rejection_json":
        Path(row["rejection_json"]).write_text("{bad")

    calls = []
    def validate(path):
        calls.append(path)
        if case == "non_dict_validator":
            return ["ok"]
        if case == "malformed_rows_by_species":
            return {"ok": True, "violations": [], "rows_by_species": None}
        return {"ok": True, "violations": [], "rows_by_species": {Path(path).stem: 1}}

    monkeypatch.setattr(merge_mod._b5, "validate_b5_database", validate)
    sources = [str(p) for p in sorted(two_species.glob("*.db"))]
    with pytest.raises(SystemExit) as raised:
        merge_mod.completion_from_status(sources, str(status))
    assert expected in str(raised.value)
    assert len(calls) == expected_calls


@pytest.mark.parametrize(
    "missing_key",
    ["species", "exit_status", "completion_ok", "command", "manifest", "rejection_json", "rejection_sha256"],
)
def test_status_completion_missing_required_record_key(two_species, merge_mod, monkeypatch, missing_key):
    status = _status_fixture(two_species, merge_mod)
    value = json.loads(status.read_text())
    del value["species"][0][missing_key]
    status.write_text(json.dumps(value))
    calls = []
    monkeypatch.setattr(
        merge_mod._b5,
        "validate_b5_database",
        lambda p: calls.append(p) or {"ok": True, "violations": [], "rows_by_species": {Path(p).stem: 1}},
    )
    sources = [str(p) for p in sorted(two_species.glob("*.db"))]
    with pytest.raises(SystemExit) as raised:
        merge_mod.completion_from_status(sources, str(status))
    assert missing_key in str(raised.value)
    assert len(calls) == 0


@pytest.mark.parametrize(
    ("mutation", "expected", "expected_calls"),
    [
        ("rejection_json", "rejection evidence changed during validation", 1),
        ("manifest", "manifest changed during validation", 1),
        ("rejection_deleted", "failed to hash", 1),
        ("manifest_deleted", "failed to hash", 1),
        ("database", "database changed during validation", 1),
        ("status", "build status changed during validation", 2),
    ],
)
def test_status_completion_fails_on_toctou_during_validation(two_species, merge_mod, monkeypatch, mutation, expected, expected_calls):
    status = _status_fixture(two_species, merge_mod)
    value = json.loads(status.read_text())
    row = value["species"][0]
    calls = []

    def validate(path):
        calls.append(path)
        if len(calls) == 1:
            if mutation == "rejection_json":
                Path(row["rejection_json"]).write_text("[1]")
            elif mutation == "manifest":
                Path(row["manifest"]).write_text("{}")
            elif mutation == "rejection_deleted":
                Path(row["rejection_json"]).unlink()
            elif mutation == "manifest_deleted":
                Path(row["manifest"]).unlink()
            elif mutation == "database":
                with open(path, "ab") as fh:
                    fh.write(b"\x00")
            elif mutation == "status":
                status.write_text(json.dumps(value) + " ")
        return {"ok": True, "violations": [], "rows_by_species": {Path(path).stem: 1}}

    monkeypatch.setattr(merge_mod._b5, "validate_b5_database", validate)
    sources = [str(p) for p in sorted(two_species.glob("*.db"))]
    with pytest.raises(SystemExit) as raised:
        merge_mod.completion_from_status(sources, str(status))
    assert expected in str(raised.value)
    assert len(calls) == expected_calls


@pytest.mark.parametrize("sidecar", ["manifest", "rejection_json"])
def test_status_completion_single_read_sidecars_detect_post_read_mutation(two_species, merge_mod, monkeypatch, sidecar):
    status = _status_fixture(two_species, merge_mod)
    value = json.loads(status.read_text())
    target = Path(value["species"][0][sidecar]).resolve()
    read_counts = {target: 0}
    orig_read_bytes = Path.read_bytes

    def wrapped_read_bytes(self):
        data = orig_read_bytes(self)
        if self.resolve() == target:
            read_counts[target] += 1
            self.write_text("{}" if sidecar == "manifest" else "[1]")
        return data

    monkeypatch.setattr(Path, "read_bytes", wrapped_read_bytes)
    monkeypatch.setattr(
        merge_mod._b5,
        "validate_b5_database",
        lambda p: {"ok": True, "violations": [], "rows_by_species": {Path(p).stem: 1}},
    )
    sources = [str(p) for p in sorted(two_species.glob("*.db"))]
    with pytest.raises(SystemExit) as raised:
        merge_mod.completion_from_status(sources, str(status))
    assert "changed during validation" in str(raised.value)
    assert read_counts[target] == 1


@pytest.fixture(scope="module")
def _matching_split_template(tmp_path_factory, b5):
    root = tmp_path_factory.mktemp("matching_split_template")
    src = root / "src"
    src.mkdir()
    split_file = root / "split.tsv"
    split_file.write_text("species_id\tgene_id\torthogroup_id\tsplit\tstrict_holdout\nAthaliana\tAthaliana_g0\tOG0\ttrain\tfalse\n")
    split_sha = b5.sha256(str(split_file))
    _species_db(src / "Athaliana.db", b5, "Athaliana", 2, split_sha=split_sha)
    _species_db(src / "Gmax.db", b5, "Gmax", 3, split_sha=split_sha)
    for s in ("Athaliana", "Gmax"):
        (src / f"{s}.DONE").write_text("2026-09-03T00:00:00")
    sp_manifest = root / "species.tsv"
    sp_manifest.write_text("species_id\tfasta\tgff\n")
    qc_flag = root / "qc_flags.tsv"
    qc_flag.write_text("species_id\tgene_id\tflag\n")
    return root, split_sha


@pytest.fixture
def matching_split_env(tmp_path, _matching_split_template):
    tpl_root, split_sha = _matching_split_template
    work = tmp_path / "work"
    shutil.copytree(tpl_root, work)
    return work / "src", work / "split.tsv", split_sha, work / "species.tsv", work / "qc_flags.tsv"


@pytest.mark.parametrize(
    ("target_role", "collision_kind", "link_mode"),
    [
        ("manifest", "out", "same_path"),
        ("manifest", "out", "symlink"),
        ("manifest", "out", "hardlink"),
        ("manifest", "source_db", "same_path"),
        ("manifest", "source_db", "symlink"),
        ("manifest", "source_db", "hardlink"),
        ("manifest", "split_table", "same_path"),
        ("manifest", "split_table", "symlink"),
        ("manifest", "split_table", "hardlink"),
        ("manifest", "species_manifest", "same_path"),
        ("manifest", "species_manifest", "hardlink"),
        ("manifest", "qc_flags", "same_path"),
        ("manifest", "qc_flags", "symlink"),
        ("manifest", "qc_flags", "hardlink"),
        ("out", "source_db", "same_path"),
        ("out", "source_db", "symlink"),
        ("out", "source_db", "hardlink"),
        ("out", "split_table", "same_path"),
        ("out", "split_table", "symlink"),
        ("out", "split_table", "hardlink"),
        ("out", "species_manifest", "same_path"),
        ("out", "species_manifest", "hardlink"),
        ("out", "qc_flags", "same_path"),
        ("out", "qc_flags", "symlink"),
        ("out", "qc_flags", "hardlink"),
    ],
)
def test_merge_rejects_output_path_collisions_without_clobbering_inputs(
    tmp_path, matching_split_env, merge_mod, monkeypatch, target_role, collision_kind, link_mode
):
    src, split_file, _, sp_manifest, qc_flag = matching_split_env

    input_bytes = {
        "source_db": (src / "Athaliana.db").read_bytes(),
        "split_table": split_file.read_bytes(),
        "species_manifest": sp_manifest.read_bytes(),
        "qc_flags": qc_flag.read_bytes(),
    }
    paths = {
        "source_db": src / "Athaliana.db",
        "split_table": split_file,
        "species_manifest": sp_manifest,
        "qc_flags": qc_flag,
    }

    out = tmp_path / "b5.db"
    man = tmp_path / "freeze.json"
    if collision_kind == "out":
        if link_mode == "same_path":
            man = out
        elif link_mode == "symlink":
            man.symlink_to(out)
        elif link_mode == "hardlink":
            out.write_bytes(b"preexisting-out")
            man.hardlink_to(out)
    else:
        target = paths[collision_kind]
        alias = tmp_path / f"alias_{target_role}_{link_mode}"
        if link_mode == "same_path":
            alias = target
        elif link_mode == "symlink":
            alias.symlink_to(target)
        elif link_mode == "hardlink":
            alias.hardlink_to(target)
        if target_role == "manifest":
            man = alias
        else:
            out = alias

    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "--src-dir", str(src),
            "--out", str(out),
            "--manifest", str(man),
            "--expect-species", "2",
            "--allow-done-markers",
            "--allow-legacy-manifest",
            "--split-table", str(split_file),
            "--species-manifest", str(sp_manifest),
            "--qc-flags", str(qc_flag),
        ],
    )
    with pytest.raises(SystemExit) as raised:
        merge_mod.main()
    assert "path collision" in str(raised.value)
    assert (src / "Athaliana.db").read_bytes() == input_bytes["source_db"]
    assert split_file.read_bytes() == input_bytes["split_table"]
    assert sp_manifest.read_bytes() == input_bytes["species_manifest"]
    assert qc_flag.read_bytes() == input_bytes["qc_flags"]
    if collision_kind != "out":
        assert not (tmp_path / "b5.db").exists()


def test_merge_cli_rejects_manifest_source_collision(tmp_path, matching_split_env):
    src, split_file, _, _, _ = matching_split_env
    orig = (src / "Athaliana.db").read_bytes()
    out = tmp_path / "b5.db"
    r = _run(
        src,
        out,
        src / "Athaliana.db",
        extra_args=("--allow-done-markers", "--allow-legacy-manifest", "--split-table", str(split_file)),
    )
    assert r.returncode != 0
    assert "path collision" in r.stdout + r.stderr
    assert (src / "Athaliana.db").read_bytes() == orig
    assert not out.exists()


def test_merge_verifies_split_table_sha256_before_creating_out(tmp_path, matching_split_env):
    src, split_file, split_sha, _, _ = matching_split_env
    out = tmp_path / "b5.db"
    man = tmp_path / "freeze.json"

    bad_split = tmp_path / "tampered_split.tsv"
    bad_split.write_text("species_id\tgene_id\torthogroup_id\tsplit\tstrict_holdout\nAthaliana\tg\tOG\tvalid\tfalse\n")
    r_bad = _run(
        src,
        out,
        man,
        extra_args=("--allow-done-markers", "--allow-legacy-manifest", "--split-table", str(bad_split)),
    )
    assert r_bad.returncode != 0
    assert "does not match frozen split_file_sha256" in r_bad.stdout + r_bad.stderr
    assert not out.exists() and not man.exists()
    assert list(tmp_path.glob("*.tmp.*")) == []

    r_ok = _run(
        src,
        out,
        man,
        extra_args=("--allow-done-markers", "--allow-legacy-manifest", "--split-table", str(split_file)),
    )
    assert r_ok.returncode == 0, r_ok.stderr
    saved = json.loads(man.read_text())
    assert saved["split_table"] == {"path": str(split_file), "sha256": split_sha}


@pytest.mark.parametrize("flag", ["--split-table", "--species-manifest", "--qc-flags"])
def test_merge_rejects_missing_or_directory_input_files(tmp_path, matching_split_env, merge_mod, monkeypatch, flag):
    src, _, _, _, _ = matching_split_env
    missing = tmp_path / "does_not_exist.tsv"
    directory = tmp_path / "a_dir"
    directory.mkdir()
    for bad_path in (missing, directory):
        out = tmp_path / "b5.db"
        man = tmp_path / "freeze.json"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                str(SCRIPT),
                "--src-dir", str(src),
                "--out", str(out),
                "--manifest", str(man),
                "--expect-species", "2",
                "--allow-done-markers",
                "--allow-legacy-manifest",
                flag, str(bad_path),
            ],
        )
        with pytest.raises(SystemExit):
            merge_mod.main()
        assert not out.exists() and not man.exists()


def test_merge_rejects_unreadable_input_file(tmp_path, matching_split_env, merge_mod, monkeypatch):
    if os.geteuid() == 0:
        pytest.skip("root bypasses chmod 000 read checks")
    src, split_file, _, _, _ = matching_split_env
    qc_flag = tmp_path / "unreadable.tsv"
    qc_flag.write_text("x\n")
    qc_flag.chmod(0o000)
    try:
        out = tmp_path / "b5.db"
        man = tmp_path / "freeze.json"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                str(SCRIPT),
                "--src-dir", str(src),
                "--out", str(out),
                "--manifest", str(man),
                "--expect-species", "2",
                "--allow-done-markers",
                "--allow-legacy-manifest",
                "--split-table", str(split_file),
                "--qc-flags", str(qc_flag),
            ],
        )
        with pytest.raises(SystemExit) as raised:
            merge_mod.main()
        assert "cannot read" in str(raised.value)
        assert not out.exists() and not man.exists()
    finally:
        qc_flag.chmod(0o644)


def test_merge_cleans_up_temp_db_on_partial_failure_and_allows_retry(tmp_path, matching_split_env, merge_mod, monkeypatch):
    src, split_file, _, _, _ = matching_split_env
    out = tmp_path / "b5.db"
    man = tmp_path / "freeze.json"
    sources = [str(p) for p in sorted(src.glob("*.db"))]
    frozen, commits, split_hash = merge_mod.preflight(sources, set())

    # 1) Failure publishing the manifest after the database is visible.
    link = os.link

    def fail_manifest_link(staged, target):
        if Path(target) == man:
            assert out.is_file()
            raise SystemExit("simulated manifest failure")
        return link(staged, target)

    monkeypatch.setattr(os, "link", fail_manifest_link)
    with pytest.raises(SystemExit, match="simulated manifest failure"):
        merge_mod.merge(
            str(out), sources, frozen, commits, split_hash, str(split_file), [], None,
            manifest_path=str(man), completion_evidence={"mode": "legacy_done_markers"},
        )
    assert not out.exists()
    assert not man.exists()
    assert list(tmp_path.glob(".merge-b5-*")) == []

    # 2) Failure mid-merge (stream_hash failure)
    monkeypatch.undo()
    orig_stream_hash = merge_mod.stream_hash
    calls = {"n": 0}

    def fail_late(con, table, columns):
        calls["n"] += 1
        if calls["n"] >= 1:
            raise RuntimeError("simulated mid-merge failure")
        return orig_stream_hash(con, table, columns)

    monkeypatch.setattr(merge_mod, "stream_hash", fail_late)
    with pytest.raises(RuntimeError, match="simulated mid-merge failure"):
        merge_mod.merge(
            str(out), sources, frozen, commits, split_hash, str(split_file), [], None,
            manifest_path=str(man), completion_evidence={"mode": "legacy_done_markers"},
        )
    assert not out.exists()
    assert not man.exists()
    assert list(tmp_path.glob(".merge-b5-*")) == []

    # 3) Clean retry at the exact same output path succeeds without being blocked by leftover temp/out
    monkeypatch.undo()
    r = _run(
        src,
        out,
        man,
        extra_args=("--allow-done-markers", "--allow-legacy-manifest", "--split-table", str(split_file)),
    )
    assert r.returncode == 0, r.stderr
    assert out.exists() and man.exists()
    assert list(tmp_path.glob(".merge-b5-*")) == []
    saved = json.loads(man.read_text())
    assert saved["database"] == os.path.abspath(str(out))
    assert saved["file_md5"] == merge_mod.md5(str(out))
    assert saved["file_bytes"] == out.stat().st_size


@pytest.mark.parametrize("shared_target", ["database", "manifest"])
def test_merge_preserves_winner_of_concurrent_publication(two_species, tmp_path, merge_mod, monkeypatch, shared_target):
    out, man = tmp_path / "b5.db", tmp_path / "freeze.json"
    winner_out = out if shared_target == "database" else tmp_path / "winner.db"
    winner_man = man if shared_target == "manifest" else tmp_path / "winner.json"
    shared_path = winner_out if shared_target == "database" else winner_man
    sources = [str(p) for p in sorted(two_species.glob("*.db"))]
    frozen, commits, split_hash = merge_mod.preflight(sources, set())
    winner_inodes = {}

    def publish_after_competitor(publish):
        def publish_to(staged, target, *args, **kwargs):
            if Path(target) == shared_path:
                result = _run(two_species, winner_out, winner_man)
                assert result.returncode == 0, result.stderr
                winner_inodes.update({p: p.stat().st_ino for p in (winner_out, winner_man)})
            return publish(staged, target, *args, **kwargs)
        return publish_to

    for operation in ("link", "replace"):
        monkeypatch.setattr(os, operation, publish_after_competitor(getattr(os, operation)))

    with pytest.raises(SystemExit, match="refusing to overwrite"):
        merge_mod.merge(str(out), sources, frozen, commits, split_hash, None, [], manifest_path=str(man))

    saved = json.loads(winner_man.read_text())
    assert saved["database"] == str(winner_out)
    assert saved["file_md5"] == merge_mod.md5(winner_out)
    assert saved["file_bytes"] == winner_out.stat().st_size
    assert {p: p.stat().st_ino for p in (winner_out, winner_man)} == winner_inodes
    assert not (man if shared_target == "database" else out).exists()
    assert set(tmp_path.iterdir()) == {two_species, winner_out, winner_man}


@pytest.mark.parametrize("interrupt_after_database_link", [False, True])
def test_merge_cleans_up_failed_database_publication(
    two_species, tmp_path, merge_mod, monkeypatch, interrupt_after_database_link
):
    out, man = tmp_path / "b5.db", tmp_path / "freeze.json"
    sources = [str(p) for p in sorted(two_species.glob("*.db"))]
    frozen, commits, split_hash = merge_mod.preflight(sources, set())
    fault = KeyboardInterrupt if interrupt_after_database_link else OSError

    def fail_database_publication(publish):
        def publish_to(staged, target, *args, **kwargs):
            if Path(target) != out:
                return publish(staged, target, *args, **kwargs)
            if interrupt_after_database_link:
                publish(staged, target, *args, **kwargs)
                with duckdb.connect(str(out), read_only=True) as con:
                    assert con.execute("SELECT count(*) FROM geneList").fetchone() == (10,)
                assert not man.exists()
            raise fault("simulated database publication failure")
        return publish_to

    for operation in ("link", "replace"):
        monkeypatch.setattr(os, operation, fail_database_publication(getattr(os, operation)))

    with pytest.raises(fault, match="simulated database publication failure"):
        merge_mod.merge(str(out), sources, frozen, commits, split_hash, None, [], manifest_path=str(man))

    assert set(tmp_path.iterdir()) == {two_species}
    result = _run(two_species, out, man)
    assert result.returncode == 0, result.stderr
    assert json.loads(man.read_text())["file_md5"] == merge_mod.md5(out)


def test_merge_handles_apostrophes_and_quotes_in_source_paths(tmp_path, matching_split_env, merge_mod):
    src_orig, _, _, _, _ = matching_split_env
    tricky_dir = tmp_path / "O'Brien's \"data\" dir"
    tricky_dir.mkdir()
    src = tricky_dir / "species'db"
    shutil.copytree(src_orig, src)

    out = tricky_dir / "O'Brien_b5.db"
    man = tricky_dir / "O'Brien_freeze.json"
    r = _run(src, out, man)
    assert r.returncode == 0, r.stderr
    con = duckdb.connect(str(out), read_only=True)
    try:
        assert con.sql("SELECT count(*) FROM geneList").fetchone()[0] == 5
        assert con.sql("SELECT count(*) FROM build_manifest").fetchone()[0] == 2
        con2 = duckdb.connect(":memory:")
        try:
            con2.sql('CREATE TABLE "col""tbl" ("a""b" INT)')
            con2.sql('INSERT INTO "col""tbl" VALUES (10), (20)')
            assert merge_mod.table_columns(con2, 'col"tbl') == ['a"b']
            digest, nrows = merge_mod.stream_hash(con2, 'col"tbl', ['a"b'])
            assert nrows == 2 and len(digest) == 64
        finally:
            con2.close()
    finally:
        con.close()


def test_merge_with_build_status_and_verified_split_table(tmp_path, b5, matching_split_env, merge_mod, monkeypatch):
    src, split_file, split_sha, sp_manifest, qc_flag = matching_split_env
    status = _status_fixture(src, merge_mod)
    monkeypatch.setattr(
        merge_mod._b5,
        "validate_b5_database",
        lambda p: {"ok": True, "violations": [], "rows_by_species": {Path(p).stem: 1}},
    )
    out, man = tmp_path / "b5.db", tmp_path / "freeze.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "--src-dir", str(src),
            "--build-status", str(status),
            "--out", str(out),
            "--manifest", str(man),
            "--split-table", str(split_file),
            "--species-manifest", str(sp_manifest),
            "--qc-flags", str(qc_flag),
            "--expect-species", "2",
        ],
    )
    merge_mod.main()
    saved = json.loads(man.read_text())
    assert saved["split_table"]["sha256"] == split_sha
    assert saved["species_manifest"]["sha256"] == b5.sha256(str(sp_manifest))
    assert saved["qc_flag_files"] == {"qc_flags.tsv": merge_mod.md5(str(qc_flag))}
    assert saved["completion_evidence"]["sha256"] == merge_mod.sha256(str(status))
