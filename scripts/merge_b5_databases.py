#!/usr/bin/env python3
"""Merge the per-species B5 tile databases into the single frozen B5 database (issue #50).

One DuckDB file cannot take parallel writers, so the nine species were built into separate files.
This merges them back preserving `rn` uniqueness and every table, verifies that the nine builds agree
on the frozen inputs, and writes a freeze manifest with a *content* hash that does not depend on the
DuckDB file layout (the file md5 is recorded too, but it is not reproducible across rebuilds).
"""
import argparse
import csv
import glob
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import types

import duckdb

# loaded by path, the way tests/conftest.py does: importing the transgenic package pulls in torch.
_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "transgenic", "datasets", "build_b5.py")
_b5 = types.ModuleType("build_b5")
_b5.__file__ = _PATH
sys.modules["build_b5"] = _b5
with open(_PATH) as _fh:
    exec(compile(_fh.read(), _PATH, "exec"), _b5.__dict__)
ensure_schema, sha256 = _b5.ensure_schema, _b5.sha256

# Copied verbatim, no rewriting: the per-species tables carry species_id already.
VERBATIM_TABLES = ("gene_key_map", "build_manifest", "rejected_records", "window_genes", "tile_blocks")
# Identical in all nine builds (the frozen split table loaded into each): copied once.
ONCE_TABLES = ("gene_split",)
# build_manifest fields that must agree across the nine builds or the merge is refused.
FROZEN_FIELDS = ("split_file_sha256", "rc_mode", "build_version", "ordering_version", "window_policy", "duckdb_version")


def _quote_ident(name):
    """Quote a SQL identifier by escaping embedded double quotes."""
    return '"' + str(name).replace('"', '""') + '"'


def _quote_literal(value):
    """Quote a SQL string literal by escaping embedded single quotes."""
    return "'" + str(value).replace("'", "''") + "'"


def table_columns(con, table, schema="main"):
    """information_schema does not see an ATTACHed catalog, so ask DESCRIBE (works for both)."""
    return [r[0] for r in con.sql(f"DESCRIBE {_quote_ident(schema)}.{_quote_ident(table)}").fetchall()]


def stream_hash(con, table, columns):
    """A content sha256 that does not depend on the DuckDB file layout, on `rn`, or on row order.

    Each row is reduced to an md5 inside DuckDB (one streaming pass; the 16 GB `sequence` column never
    reaches Python), the digests are sorted (272k x 32 B, trivial) and folded into one sha256. Sorting the
    digests rather than the rows is what keeps this affordable: `ORDER BY <cols> LIMIT/OFFSET` would re-sort
    the whole table, sequence column included, once per chunk.
    """
    q_table = _quote_ident(table)
    parts = ", ".join(f"coalesce({_quote_ident(c)}::VARCHAR, '\\N')" for c in columns)
    n = con.sql(f"SELECT count(*) FROM {q_table}").fetchone()[0]
    h = hashlib.sha256()
    cur = con.execute(f"SELECT md5(concat_ws(chr(1), {parts})) AS d FROM {q_table} ORDER BY d")
    while True:
        batch = cur.fetchmany(50000)
        if not batch:
            break
        h.update("".join(r[0] for r in batch).encode())
    return h.hexdigest(), n


def read_excluded(path):
    """species_id column of data/manifests/b5_excluded_species_v1.tsv."""
    with open(path) as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    return {r["species_id"] for r in rows}


def preflight(sources, excluded):
    """Refuse to merge builds that disagree on a frozen input, and report the git commits used."""
    # --src-dir is globbed, so an excluded species dropped into the directory would otherwise be merged in
    # (Zmays is the whole point of the split: docs/gsf_spec_v1.md §7-8).
    for path in sources:
        sp = os.path.basename(path)[:-3]
        if sp in excluded:
            raise SystemExit(f"{path}: {sp} is an excluded species and must never enter the B5 database")
    frozen, commits, split_hashes = {}, {}, {}
    frozen_cols = ", ".join(_quote_ident(f) for f in FROZEN_FIELDS)
    for path in sources:
        sp = os.path.basename(path)[:-3]
        con = duckdb.connect(path, read_only=True)
        try:
            rows = con.sql(f"SELECT species_id, {frozen_cols}, git_commit FROM build_manifest").fetchall()
            if len(rows) != 1:
                raise SystemExit(f"{sp}: build_manifest has {len(rows)} rows, expected 1")
            if rows[0][0] != sp:
                raise SystemExit(f"{sp}: build_manifest species_id is {rows[0][0]}")
            frozen.setdefault(tuple(rows[0][1:-1]), []).append(sp)
            commits.setdefault(rows[0][-1], []).append(sp)
            for bad in sorted(excluded):
                n = con.sql("SELECT count(*) FROM geneList WHERE species_id = ?", params=[bad]).fetchone()[0]
                if n:
                    raise SystemExit(f"{sp}: {n} rows of excluded species {bad} inside the database")
            gs_cols = table_columns(con, "gene_split")
            split_hashes[sp] = stream_hash(con, "gene_split", gs_cols)
        finally:
            con.close()
    if len(frozen) != 1:
        raise SystemExit("the nine builds disagree on a frozen input:\n" +
                         "\n".join(f"  {dict(zip(FROZEN_FIELDS, k))} -> {v}" for k, v in frozen.items()))
    if len(set(split_hashes.values())) != 1:
        raise SystemExit("gene_split differs between builds:\n" +
                         "\n".join(f"  {k}: {v}" for k, v in sorted(split_hashes.items())))
    return dict(zip(FROZEN_FIELDS, next(iter(frozen)))), commits, next(iter(split_hashes.values()))


def _validate_readable_file(path, label):
    """Ensure an input path exists, is a regular file, and can be opened for reading."""
    if not os.path.exists(path):
        raise SystemExit(f"{label}: file does not exist: {path}")
    if os.path.isdir(path):
        raise SystemExit(f"{label}: expected a file, got directory: {path}")
    try:
        with open(path, "rb") as fh:
            fh.read(1)
    except OSError as exc:
        raise SystemExit(f"{label}: cannot read {path}: {exc}") from exc


def _paths_collide(path_a, path_b):
    """Return True if two paths resolve to the same realpath or share an existing inode."""
    if os.path.realpath(path_a) == os.path.realpath(path_b):
        return True
    if os.path.exists(path_a) and os.path.exists(path_b):
        try:
            return os.path.samefile(path_a, path_b)
        except OSError:
            return False
    return False


def _collect_input_entries(sources, split_table=None, species_manifest=None, qc_flags=(),
                           build_status=None, excluded_manifest=None):
    """Build (label, path) pairs for every input file and existing sidecar."""
    entries = []
    for p in sources:
        entries.append((f"source database ({p})", p))
        rej = p + ".rejected.json"
        if os.path.exists(rej):
            entries.append((f"source rejection json ({rej})", rej))
        done = p[:-3] + ".DONE"
        if os.path.exists(done):
            entries.append((f"DONE marker ({done})", done))
    if split_table is not None:
        entries.append(("--split-table", split_table))
    if species_manifest is not None:
        entries.append(("--species-manifest", species_manifest))
    for p in qc_flags:
        entries.append((f"--qc-flags ({p})", p))
    if build_status is not None:
        entries.append(("--build-status", build_status))
    if excluded_manifest is not None:
        entries.append(("--excluded-manifest", excluded_manifest))
    return entries


def _validate_output_collisions(out, manifest_path, input_entries):
    """Reject collisions between output targets (--out, --manifest, temp siblings) and inputs."""
    if os.path.isdir(out):
        raise SystemExit(f"path collision: --out ({out}) is a directory")
    if manifest_path is not None and os.path.isdir(manifest_path):
        raise SystemExit(f"path collision: --manifest ({manifest_path}) is a directory")
    tmp_out = f"{out}.tmp.{os.getpid()}"
    if manifest_path is not None:
        tmp_manifest = f"{manifest_path}.tmp.{os.getpid()}"
        if _paths_collide(manifest_path, out):
            raise SystemExit(f"path collision: --manifest ({manifest_path}) resolves to the same path/file as --out ({out})")
        if _paths_collide(manifest_path, tmp_out):
            raise SystemExit(f"path collision: --manifest ({manifest_path}) collides with temporary output ({tmp_out})")
        if _paths_collide(out, tmp_manifest):
            raise SystemExit(f"path collision: --out ({out}) collides with temporary manifest ({tmp_manifest})")
        for label, inp in input_entries:
            if _paths_collide(manifest_path, inp):
                raise SystemExit(f"path collision: --manifest ({manifest_path}) collides with {label}")
            if _paths_collide(tmp_manifest, inp):
                raise SystemExit(f"path collision: temporary manifest ({tmp_manifest}) collides with {label}")
    for label, inp in input_entries:
        if _paths_collide(out, inp):
            raise SystemExit(f"path collision: --out ({out}) collides with {label}")
        if _paths_collide(tmp_out, inp):
            raise SystemExit(f"path collision: temporary output ({tmp_out}) collides with {label}")


def _verify_split_table(split_table, frozen):
    """Compute and verify --split-table sha256 against frozen['split_file_sha256']."""
    if split_table is None:
        return None
    split_sha = _safe_sha256(split_table, "--split-table")
    if "split_file_sha256" in frozen and split_sha != frozen["split_file_sha256"]:
        raise SystemExit(
            f"--split-table ({split_table}) sha256 {split_sha} "
            f"does not match frozen split_file_sha256 {frozen['split_file_sha256']}"
        )
    return split_sha


def _remove_db_artifacts(db_path):
    """Best-effort cleanup of a temporary DuckDB file and any WAL/tmp sidecar."""
    for candidate in (db_path, f"{db_path}.wal", f"{db_path}.tmp"):
        if os.path.lexists(candidate) and not os.path.isdir(candidate):
            try:
                os.unlink(candidate)
            except OSError:
                pass


def _atomic_write_json(path, payload):
    """Atomically write JSON via a sibling temp file, fsync, and os.replace."""
    tmp_path = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=1, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException as exc:
        if os.path.lexists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        if isinstance(exc, OSError):
            raise SystemExit(f"failed to write manifest {path}: {exc}") from exc
        raise


def merge(out, sources, frozen, commits, split_hash, split_table, qc_flags, species_manifest=None,
          *, manifest_path=None, completion_evidence=None):
    input_entries = _collect_input_entries(sources, split_table, species_manifest, qc_flags)
    _validate_output_collisions(out, manifest_path, input_entries)
    if split_table is not None:
        _validate_readable_file(split_table, "--split-table")
    if species_manifest is not None:
        _validate_readable_file(species_manifest, "--species-manifest")
    for p in qc_flags:
        _validate_readable_file(p, "--qc-flags")
    split_sha = _verify_split_table(split_table, frozen)
    if os.path.exists(out) or os.path.lexists(out):
        raise SystemExit(f"{out} exists; refusing to overwrite a frozen artifact")

    tmp_out = f"{out}.tmp.{os.getpid()}"
    if os.path.isdir(tmp_out):
        raise SystemExit(f"temporary database path is a directory: {tmp_out}")
    _remove_db_artifacts(tmp_out)
    con = None
    try:
        con = duckdb.connect(tmp_out)
        ensure_schema(con)
        per_species, rn_ranges = {}, {}
        q_genelist = _quote_ident("geneList")
        src_genelist = f"src.{q_genelist}"
        for i, path in enumerate(sources):
            sp = os.path.basename(path)[:-3]
            con.sql(f"ATTACH {_quote_literal(path)} AS src (READ_ONLY)")
            gl_cols = [c for c in table_columns(con, "geneList", "src") if c != "rn"]
            quoted = ", ".join(_quote_ident(c) for c in gl_cols)
            before = con.sql(f"SELECT count(*) FROM {q_genelist}").fetchone()[0]
            # NOT nextval(): a sequence in the SELECT list is evaluated during the (parallel) scan, before the
            # sort, so `INSERT ... SELECT nextval(...) ... ORDER BY rn` assigns row numbers in thread arrival
            # order. Measured on this box with duckdb 1.5.5 at 16 threads: 300,000 of 300,000 rows landed in the
            # wrong position even with the source physically stored in rn order. row_number() OVER (ORDER BY rn)
            # is defined to follow its own ORDER BY, and measured 0 of 300,000 wrong.
            con.sql(f"INSERT INTO {q_genelist} (rn, {quoted}) "
                    f"SELECT row_number() OVER (ORDER BY rn) + {int(before)}, {quoted} FROM {src_genelist}")
            after = con.sql(f"SELECT count(*) FROM {q_genelist}").fetchone()[0]
            src_n = con.sql(f"SELECT count(*) FROM {src_genelist}").fetchone()[0]
            if after - before != src_n:
                raise SystemExit(f"{sp}: inserted {after - before} geneList rows, source has {src_n}")
            per_species[sp] = src_n
            rn_ranges[sp] = con.sql("SELECT min(rn), max(rn) FROM geneList WHERE species_id = ?", params=[sp]).fetchone()
            for t in VERBATIM_TABLES:
                # window_genes / tile_blocks / rejected_records are created by the tile builder, not ensure_schema:
                # inherit their exact schema from the first source instead of restating the DDL here.
                qt = _quote_ident(t)
                con.sql(f"CREATE TABLE IF NOT EXISTS {qt} AS SELECT * FROM src.{qt} LIMIT 0")
                q = ", ".join(_quote_ident(c) for c in table_columns(con, t, "src"))
                con.sql(f"INSERT INTO {qt} ({q}) SELECT {q} FROM src.{qt}")
            if i == 0:
                for t in ONCE_TABLES:
                    qt = _quote_ident(t)
                    cols = ", ".join(_quote_ident(c) for c in table_columns(con, t, "src"))
                    con.sql(f"INSERT INTO {qt} ({cols}) SELECT {cols} FROM src.{qt}")
            con.sql("DETACH src")
            print(f"[{sp}] {src_n} rows, rn {rn_ranges[sp][0]}..{rn_ranges[sp][1]}", flush=True)
        # the frozen artifact keeps a usable sequence: leaving row_id at 1 would collide on any later append
        n_rows_total = con.sql(f"SELECT max(rn) FROM {q_genelist}").fetchone()[0] or 0
        con.sql("DROP SEQUENCE IF EXISTS row_id")
        con.sql(f"CREATE SEQUENCE row_id START {int(n_rows_total) + 1}")
        con.sql("CHECKPOINT")
        gl_cols = table_columns(con, "geneList")
        content_hash, n_rows = stream_hash(con, "geneList", [c for c in gl_cols if c != "rn"])
        table_hashes = {t: stream_hash(con, t, table_columns(con, t))
                        for t in ("gene_key_map", "gene_split", "window_genes", "tile_blocks", "rejected_records", "build_manifest")}
        con.close()
        con = None

        manifest = {
            "database": os.path.abspath(out),
            "merged_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "sources": [os.path.abspath(p) for p in sources],
            "source_md5": {os.path.basename(p)[:-3]: md5(p) for p in sources},
            "frozen_inputs": frozen,
            "git_commits": commits,
            "split_table": {"path": split_table, "sha256": split_sha} if split_table is not None else None,
            "qc_flag_files": {os.path.basename(p): md5(p) for p in qc_flags},
            "species_manifest": ({"path": species_manifest, "sha256": _safe_sha256(species_manifest, "--species-manifest")}
                                 if species_manifest is not None else None),
            # the only place the per-tile rejection reasons survive with their mask-fraction values; not merged in
            "source_rejected_json_md5": {os.path.basename(p)[:-3]: md5(p + ".rejected.json")
                                         for p in sources if os.path.exists(p + ".rejected.json")},
            "rows_by_species": per_species,
            "rn_ranges": {k: list(v) for k, v in rn_ranges.items()},
            "geneList_rows": n_rows,
            "geneList_content_sha256": content_hash,
            "table_content_sha256": {k: {"sha256": v[0], "rows": v[1]} for k, v in table_hashes.items()},
            "gene_split_content_sha256": split_hash[0],
            "file_md5": md5(tmp_out),
            "file_bytes": os.path.getsize(tmp_out),
        }
        if completion_evidence is not None:
            manifest["completion_evidence"] = completion_evidence
        if os.path.exists(out) or os.path.lexists(out):
            raise SystemExit(f"{out} exists; refusing to overwrite a frozen artifact")
        if manifest_path is not None:
            _atomic_write_json(manifest_path, manifest)
        os.replace(tmp_out, out)
        return manifest
    except BaseException:
        if con is not None:
            try:
                con.close()
            except Exception:
                pass
        _remove_db_artifacts(tmp_out)
        raise


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


REQUIRED_STATUS_RECORD_FIELDS = (
    "species",
    "exit_status",
    "completion_ok",
    "command",
    "manifest",
    "rejection_json",
    "rejection_sha256",
)


def _safe_sha256(path, label):
    """Compute file sha256 or raise a contextual SystemExit on read error."""
    try:
        return sha256(path)
    except OSError as exc:
        raise SystemExit(f"{label}: failed to hash {path}: {exc}") from exc


def _load_json_evidence(path, label):
    """Read sidecar bytes once, compute sha256, and decode/parse JSON with contextual SystemExit."""
    try:
        raw = Path(path).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        data = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"{label}: failed to read/parse {path}: {exc}") from exc
    return data, digest


def _validate_status_records(records, expected):
    """Validate build-status species list schema and return a species-keyed mapping."""
    if not isinstance(records, list):
        raise SystemExit(f"build status 'species' must be a list, got {type(records).__name__}")
    for idx, r in enumerate(records):
        if not isinstance(r, dict):
            raise SystemExit(f"build status species[{idx}] must be an object, got {type(r).__name__}")
        sp_label = r.get("species") if isinstance(r.get("species"), str) and r.get("species") else f"species[{idx}]"
        missing = [k for k in REQUIRED_STATUS_RECORD_FIELDS if k not in r]
        if missing:
            raise SystemExit(f"{sp_label}: build status record missing required field(s): {', '.join(missing)}")
        if not isinstance(r["species"], str) or not r["species"]:
            raise SystemExit(f"build status species[{idx}]: 'species' must be a non-empty string")
    if len(records) != len(expected) or {r["species"] for r in records} != expected:
        raise SystemExit("build status species set is missing, duplicated, or unexpected")
    by_species = {r["species"]: r for r in records}
    for sp, r in by_species.items():
        cmd = r["command"]
        if not isinstance(cmd, list) or not all(isinstance(arg, str) for arg in cmd):
            raise SystemExit(f"{sp}: build status 'command' must be a list of strings")
        for field in ("manifest", "rejection_json", "rejection_sha256"):
            if not isinstance(r[field], str) or not r[field]:
                raise SystemExit(f"{sp}: build status '{field}' must be a non-empty string")
    return by_species


def completion_from_status(sources, status_path):
    """Use build evidence and fresh validation; never infer completion from existence."""
    status, status_sha = _load_json_evidence(status_path, "build status")
    if not isinstance(status, dict):
        raise SystemExit(f"build status root must be an object, got {type(status).__name__}")
    if status.get("status") != "SUCCESS" or type(status.get("exit_status")) is not int or status["exit_status"] != 0:
        raise SystemExit("build status is not clean")
    if "species" not in status:
        raise SystemExit("build status missing required 'species' list")
    expected = {os.path.basename(p)[:-3] for p in sources}
    by_species = _validate_status_records(status["species"], expected)
    evidence = {"path": os.path.abspath(status_path), "sha256": status_sha, "species": {}}
    for path in sources:
        sp = os.path.basename(path)[:-3]
        r = by_species[sp]
        if type(r["exit_status"]) is not int or r["exit_status"] != 0 or r["completion_ok"] is not True:
            raise SystemExit(f"{sp}: build is not clean and complete")
        cmd = r["command"]
        if cmd.count("--db") != 1 or cmd.index("--db") + 1 >= len(cmd) or os.path.realpath(cmd[cmd.index("--db") + 1]) != os.path.realpath(path):
            raise SystemExit(f"{sp}: status names a different database")
        rejection = path + ".rejected.json"
        if os.path.realpath(r["rejection_json"]) != os.path.realpath(rejection):
            raise SystemExit(f"{sp}: rejection evidence changed (unexpected path {r['rejection_json']})")
        _, rej_sha = _load_json_evidence(r["rejection_json"], f"{sp}: rejection_json")
        if rej_sha != r["rejection_sha256"]:
            raise SystemExit(f"{sp}: rejection evidence changed (sha256 {rej_sha} != {r['rejection_sha256']})")
        recorded_manifest, man_sha = _load_json_evidence(r["manifest"], f"{sp}: manifest")
        if not isinstance(recorded_manifest, dict):
            raise SystemExit(f"{sp}: manifest {r['manifest']} must be an object, got {type(recorded_manifest).__name__}")
        try:
            con = duckdb.connect(path, read_only=True)
            try:
                cur = con.execute("SELECT * FROM build_manifest")
                cols = [c[0] for c in cur.description]
                manifests = [dict(zip(cols, row)) for row in cur.fetchall()]
            finally:
                con.close()
        except (duckdb.Error, OSError) as exc:
            raise SystemExit(f"{sp}: failed to inspect build_manifest in {path}: {exc}") from exc
        if manifests != [recorded_manifest] or recorded_manifest.get("species_id") != sp:
            raise SystemExit(f"{sp}: build manifest evidence differs from database")
        before = _safe_sha256(path, f"{sp}: database")
        validation = _b5.validate_b5_database(path)
        if not isinstance(validation, dict):
            raise SystemExit(f"{sp}: fresh species validation returned {type(validation).__name__}, expected dict")
        rows_by_sp = validation.get("rows_by_species")
        if validation.get("ok") is not True or validation.get("violations") != [] or not isinstance(rows_by_sp, dict) or set(rows_by_sp) != {sp}:
            raise SystemExit(f"{sp}: fresh species validation failed: {validation}")
        if _safe_sha256(path, f"{sp}: database") != before:
            raise SystemExit(f"{sp}: database changed during validation")
        if _safe_sha256(r["manifest"], f"{sp}: manifest") != man_sha:
            raise SystemExit(f"{sp}: manifest changed during validation")
        if os.path.realpath(r["rejection_json"]) != os.path.realpath(rejection) or _safe_sha256(r["rejection_json"], f"{sp}: rejection_json") != rej_sha:
            raise SystemExit(f"{sp}: rejection evidence changed during validation")
        evidence["species"][sp] = {
            "database_sha256": before,
            "exit_status": r["exit_status"],
            "completion_ok": r["completion_ok"],
            "validation": validation,
            "manifest_sha256": man_sha,
            "rejection_sha256": rej_sha,
        }
        print(f"[{sp}] completion evidence and fresh validation PASS", flush=True)
    if _safe_sha256(status_path, "build status") != status_sha:
        raise SystemExit("build status changed during validation")
    return evidence


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src-dir", required=True, help="directory holding <species>.db and <species>.DONE")
    ap.add_argument("--build-status", help="A40 completion JSON; required unless --allow-done-markers is explicitly passed")
    ap.add_argument("--allow-done-markers", action="store_true",
                    help="legacy opt-out: accept <species>.DONE markers instead of --build-status evidence")
    ap.add_argument("--allow-legacy-manifest", action="store_true",
                    help="with --allow-done-markers, permit writing --manifest tagged as unverified legacy completion")
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default=None,
                    help="freeze manifest JSON (required with --build-status; requires --allow-legacy-manifest with --allow-done-markers)")
    ap.add_argument("--split-table", default=None, help="data/splits/b5_orthogroup_split_v1.tsv, hashed into the manifest")
    ap.add_argument("--qc-flags", nargs="*", default=[],
                    help="every flag TSV the builds consumed — GeenuFF (A22) AND Swiss-Prot (A30) — md5'd into the manifest")
    ap.add_argument("--species-manifest", default=None, help="b5_species_v1.tsv used by the builds, sha256'd into the manifest")
    ap.add_argument("--expect-species", type=int, default=9)
    ap.add_argument("--excluded-manifest", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                                                "data", "manifests", "b5_excluded_species_v1.tsv"))
    a = ap.parse_args()
    if a.build_status is not None and a.allow_done_markers:
        raise SystemExit("cannot pass both --build-status and --allow-done-markers")
    if not a.build_status and not a.allow_done_markers:
        raise SystemExit("--build-status is required unless --allow-done-markers is explicitly passed")
    if a.allow_legacy_manifest and not a.allow_done_markers:
        raise SystemExit("--allow-legacy-manifest requires --allow-done-markers")
    if a.allow_done_markers and a.manifest is not None and not a.allow_legacy_manifest:
        raise SystemExit("--allow-done-markers refuses to write --manifest without --allow-legacy-manifest")
    if not a.allow_done_markers and not a.manifest:
        raise SystemExit("--manifest is required unless --allow-done-markers is explicitly passed")
    sources = sorted(glob.glob(os.path.join(a.src_dir, "*.db")))
    if len(sources) != a.expect_species:
        raise SystemExit(f"found {len(sources)} databases in {a.src_dir}, expected {a.expect_species}")
    _validate_readable_file(a.excluded_manifest, "--excluded-manifest")
    if a.build_status is not None:
        _validate_readable_file(a.build_status, "--build-status")
    if a.split_table is not None:
        _validate_readable_file(a.split_table, "--split-table")
    if a.species_manifest is not None:
        _validate_readable_file(a.species_manifest, "--species-manifest")
    for p in a.qc_flags:
        _validate_readable_file(p, "--qc-flags")
    for p in sources:
        _validate_readable_file(p, f"source database ({p})")
    input_entries = _collect_input_entries(
        sources, a.split_table, a.species_manifest, a.qc_flags, a.build_status, a.excluded_manifest
    )
    _validate_output_collisions(a.out, a.manifest, input_entries)
    if not a.build_status:
        for p in sources:
            done = p[:-3] + ".DONE"
            if not os.path.exists(done):
                raise SystemExit(f"{p} has no .DONE marker")
    if os.path.exists(a.out) or os.path.lexists(a.out):
        raise SystemExit(f"{a.out} exists; refusing to overwrite a frozen artifact")
    completion = completion_from_status(sources, a.build_status) if a.build_status else None
    frozen, commits, split_hash = preflight(sources, read_excluded(a.excluded_manifest))
    print(json.dumps({"frozen_inputs": frozen, "git_commits": commits}, indent=1), flush=True)
    _verify_split_table(a.split_table, frozen)
    if completion:
        for p in sources:
            sp = os.path.basename(p)[:-3]
            if _safe_sha256(p, f"{sp}: database") != completion["species"][sp]["database_sha256"]:
                raise SystemExit(f"{p}: database changed after completion validation")
    completion_evidence = (
        completion
        if completion is not None
        else {"mode": "legacy_done_markers", "allow_done_markers": True, "verified": False}
    )
    manifest = merge(
        a.out, sources, frozen, commits, split_hash, a.split_table, a.qc_flags, a.species_manifest,
        manifest_path=a.manifest, completion_evidence=completion_evidence,
    )
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("sources", "source_md5")}, indent=1))


if __name__ == "__main__":
    main()
