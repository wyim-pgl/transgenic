"""Offline driver tests: saved ENA metadata plus tiny controlled FASTQ payloads."""
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'revision/scripts/evidence'
DRIVER = SCRIPTS / 'longread_fetch_v2.sh'
FIXTURES = Path(__file__).parent / 'fixtures/longread_fetch'
_PRONGHORN_SEQKIT = Path('/data/gpfs/assoc/pgl/bin/conda/conda_envs/GPCR/bin/seqkit')
SEQKIT = _PRONGHORN_SEQKIT if _PRONGHORN_SEQKIT.exists() else Path(shutil.which('seqkit') or _PRONGHORN_SEQKIT)


def rows(name):
    with (FIXTURES / name).open() as f:
        return list(csv.DictReader(f, delimiter='\t'))


@pytest.fixture
def harness(tmp_path):
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    curl = bindir / 'curl'
    curl.write_text('''#!/usr/bin/env python3
import os, pathlib, sys
args=sys.argv[1:]
with open(os.environ['CALLS'], 'a') as f: f.write(repr(args)+'\\n')
out=pathlib.Path(args[args.index('-o')+1])
url=args[args.index('-o')-1]
src=pathlib.Path(os.environ['PAYLOADS']) / url.rsplit('/',1)[-1]
if not src.exists(): sys.exit(22)
data=src.read_bytes()
if os.environ.get('INTERRUPT') and not out.exists():
    out.write_bytes(data[:len(data)//2]); sys.exit(18)
start=out.stat().st_size if out.exists() else 0
with out.open('ab') as f: f.write(data[start:])
''')
    curl.chmod(0o755)
    payloads = tmp_path / 'payloads'
    payloads.mkdir()
    env = {k: v for k, v in os.environ.items() if k not in (
        'RUN_RE', 'PLATFORM_RE', 'SUBMITTED_RE', 'MODEL_RE', 'STRAT_ALLOW',
        'MAX_READS', 'FILT', 'LONGREAD_FILEREPORT', 'LONGREAD_ROOT')}
    env.update(PATH=f'{bindir}:'+env['PATH'], LONGREAD_ROOT=str(tmp_path / 'output'),
               LONGREAD_RETRY_DELAY='0', PAYLOADS=str(payloads), CALLS=str(tmp_path / 'calls'),
               SEQKIT=str(SEQKIT))

    def run(data=None, filters=None, arg=None, driver=DRIVER):
        report = tmp_path / 'report.tsv'
        if isinstance(data, str):
            report.write_bytes((FIXTURES / data).read_bytes())
        else:
            with report.open('w') as f:
                writer = csv.DictWriter(f, fieldnames=list(data[0]), delimiter='\t', lineterminator='\n')
                writer.writeheader()
                writer.writerows(data)
        callenv = dict(env, LONGREAD_FILEREPORT=str(report), **(filters or {}))
        result = subprocess.run(['bash', str(driver), 'ont', 'test', 'PRJNA594286'] +
                                ([] if arg is None else [arg]), env=callenv,
                                text=True, capture_output=True, timeout=30)
        return result, Path(env['LONGREAD_ROOT']) / 'ont/test'

    def controlled(submitted=False):
        row = rows('PRJNA594286.tsv')[1].copy()
        row['read_count'] = '2'
        urls, sums = [], []
        for i in range(2):
            name = f'file{i}.fastq.gz'
            data = gzip.compress(f'@read{i} description\nACGT\n+\nIIII\n'.encode(), mtime=0)
            (payloads / name).write_bytes(data)
            urls.append('ftp.example/' + name)
            sums.append(hashlib.md5(data).hexdigest())
        row['fastq_ftp'] = ';'.join(urls)
        row['fastq_md5'] = ';'.join(sums)
        row['submitted_ftp'] = ''
        row['submitted_format'] = ''
        if submitted:
            row['submitted_ftp'] = row['fastq_ftp']
            row['submitted_format'] = 'FASTQ;FASTQ'
            row['submitted_md5'] = row['fastq_md5']
            row['fastq_md5'] = ';'.join(['0'*32]*2)  # deliberately WRONG for submitted bytes
        return row

    return run, controlled, env, payloads


@pytest.mark.parametrize('arg', ['OXFORD_NANOPORE', 'PACBIO', 'SRR10611195[[:space:]]'])
def test_legacy_guard_before_any_write(harness, arg):
    run, _, env, _ = harness
    result, out = run('PRJNA594286.tsv', arg=arg)
    assert result.returncode == 6, result.stderr
    assert 'legacy whole-row' in result.stderr
    assert not out.exists()
    assert not Path(env['CALLS']).exists()


@pytest.mark.parametrize('arg', ['maize', '^NONEXISTENT$', 'SRR10611195[ \\t]'])
def test_unrecognized_stale_expression_is_loud(harness, arg):
    run, _, env, _ = harness
    result, out = run('PRJEB22122.tsv', arg=arg)
    assert result.returncode == 6, result.stderr
    assert 'empty selection' in result.stderr
    assert not list(out.glob('*.DONE'))
    assert not Path(env['CALLS']).exists()


@pytest.mark.parametrize('name,filters,count', [
    ('PRJNA594286.tsv', {'PLATFORM_RE': 'OXFORD_NANOPORE'}, 3),
    ('PRJEB22122.tsv', {'SUBMITTED_RE': 'maize'}, 5),
    ('PRJNA953663.tsv', {'PLATFORM_RE': 'OXFORD_NANOPORE'}, 1),
    ('PRJDB38182.tsv', {'RUN_RE': '^DRR807190$'}, 1),
])
def test_saved_report_selection(harness, name, filters, count):
    run, _, env, _ = harness
    # Deliberately don't fetch real ENA data: sentinel DONEs isolate selection.
    out = Path(env['LONGREAD_ROOT']) / 'ont/test'
    out.mkdir(parents=True)
    for row in rows(name):
        (out / (row['run_accession'] + '.DONE')).touch()
    result, _ = run(name, filters)
    assert result.returncode == 0, result.stderr
    assert f'{count} selected, {count} runs DONE' in result.stderr
    assert not Path(env['CALLS']).exists()


@pytest.mark.parametrize('filter_name,column', [
    ('PLATFORM_RE', 'instrument_platform'), ('SUBMITTED_RE', 'submitted_ftp'),
    ('MODEL_RE', 'instrument_model'), ('STRAT_ALLOW', 'library_strategy'),
])
@pytest.mark.parametrize('regex', ['.', ''])
def test_missing_filter_target_unresolved_even_empty_regex(harness, filter_name, column, regex):
    run, controlled, env, _ = harness
    row = controlled()
    row[column] = ''
    result, out = run([row], {filter_name: regex})
    assert result.returncode == 4, result.stderr
    assert list(out.glob('*.UNRESOLVED'))
    assert not list(out.glob('*.DONE'))
    assert not Path(env['CALLS']).exists()


def test_empty_tabs_keep_read_count_and_model_aligned(harness):
    run, controlled, _, _ = harness
    row = controlled()
    result, out = run([row], {'MODEL_RE': '^PromethION$'})
    assert result.returncode == 0, result.stderr
    assert 'reads=2' in next(out.glob('*.DONE')).read_text()


@pytest.mark.parametrize('submitted', [False, True])
def test_every_file_checksum_count_ids_and_atomic_completion(harness, submitted):
    run, controlled, env, _ = harness
    row = controlled(submitted)
    result, out = run([row])
    assert result.returncode == 0, result.stderr
    assert gzip.decompress(next(out.glob('*.fa.gz')).read_bytes()) == (
        b'>read0 description\nACGT\n>read1 description\nACGT\n')
    assert len(next(out.glob('*.source.md5')).read_text().splitlines()) == 2
    assert 'script_sha256=' in next(out.glob('*.DONE')).read_text()
    assert not list(out.glob('*.raw.gz'))
    assert not list(out.glob('*.part'))
    assert len(Path(env['CALLS']).read_text().splitlines()) == 2


@pytest.mark.parametrize('problem', ['count', 'second_missing', 'second_md5', 'conversion'])
def test_failures_keep_sources_and_never_publish(harness, problem):
    run, controlled, env, payloads = harness
    row = controlled()
    filters = {}
    if problem == 'count': row['read_count'] = '3'
    elif problem == 'second_missing': (payloads / 'file1.fastq.gz').unlink()
    elif problem == 'second_md5': row['fastq_md5'] = row['fastq_md5'].split(';')[0] + ';' + '0'*32
    else: filters['SEQKIT'] = '/bin/false'
    result, out = run([row], filters)
    assert result.returncode == 5, result.stderr
    assert list(out.glob('*.FAILED'))
    assert list(out.glob('*.raw.gz'))
    assert not list(out.glob('*.DONE'))
    assert not list(out.glob('*.fa.gz'))
    assert not list(out.glob('*.part'))
    if problem == 'count': assert 'converted=2 ENA=3' in result.stderr


def test_resume_and_recovery_clear_markers(harness):
    run, controlled, env, _ = harness
    row = controlled()
    row['read_count'] = '3'
    result, out = run([row], {'INTERRUPT': '1'})
    assert result.returncode == 5, result.stderr
    calls = Path(env['CALLS']).read_text()
    assert len(calls.splitlines()) == 4  # each partial resumed, not restarted
    assert all("'-C', '-'" in line and "'--http1.1'" in line for line in calls.splitlines())
    (out / (row['run_accession'] + '.UNRESOLVED')).touch()
    row['read_count'] = '2'
    result, _ = run([row])
    assert result.returncode == 0, result.stderr
    assert Path(env['CALLS']).read_text() == calls  # validated raws reused
    assert not list(out.glob('*.FAILED')) and not list(out.glob('*.UNRESOLVED'))


@pytest.mark.parametrize('problem', ['missing_submitted_md5', 'unpaired', 'missing_count', 'mixed_formats'])
def test_unverifiable_metadata_is_unresolved(harness, problem):
    run, controlled, env, _ = harness
    row = controlled(submitted=True)
    if problem == 'missing_submitted_md5': del row['submitted_md5']
    elif problem == 'unpaired': row['submitted_md5'] = row['submitted_md5'].split(';')[0]
    elif problem == 'missing_count': row['read_count'] = ''
    else: row['submitted_format'] = 'FASTQ;BAM'
    result, out = run([row])
    assert result.returncode == 4, result.stderr
    assert list(out.glob('*.UNRESOLVED')) and not list(out.glob('*.DONE'))
    assert not Path(env['CALLS']).exists()


def test_saved_submitted_md5_absent_is_not_fastq_md5(harness):
    run, _, env, _ = harness
    result, out = run('PRJEB22122.tsv', {'SUBMITTED_RE': 'maize'})
    assert result.returncode == 4, result.stderr
    assert len(list(out.glob('*.UNRESOLVED'))) == 5
    assert not Path(env['CALLS']).exists()


def test_invalid_regex_and_missing_run_are_loud(harness):
    run, controlled, _, _ = harness
    result, _ = run([controlled()], {'RUN_RE': '['})
    assert result.returncode == 6
    row = controlled(); row['run_accession'] = ''
    result, _ = run([row])
    assert result.returncode == 4


def test_subreads_still_excluded(harness):
    run, _, env, _ = harness
    result, _ = run('PRJNA594286.tsv', {'PLATFORM_RE': 'PACBIO'})
    assert result.returncode == 0, result.stderr
    assert 'skipped: subreads' in result.stderr
    assert not Path(env['CALLS']).exists()


@pytest.mark.parametrize('name', ['longread_run_all', 'training_run_all', 'training_run_ont_missing',
                                  'queue_fetch', 'ont_parallel'])
def test_all_callers_propagate_failure_without_finished(harness, name):
    _, _, env, _ = harness
    out = Path(env['LONGREAD_ROOT'])
    out.mkdir()
    stub = out / 'longread_fetch.sh'
    stub.write_text('#!/bin/bash\nprintf "%s\\n" "$@" >> args\nexit 6\n')
    stub.chmod(0o755)
    queue = out / 'ont_parallel.tsv'
    queue.write_text('ont\ttest\tPRJNA594286\tSRR10611195\n')
    args = [str(queue)] if name == 'queue_fetch' else []
    result = subprocess.run(['bash', str(SCRIPTS / (name + '.sh')), *args], env=env,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 6, result.stderr
    assert not (out / 'longread.log').exists()
    if name in ('queue_fetch', 'ont_parallel'):
        assert (out / 'args').read_text().splitlines()[-1] == '^SRR10611195$'


def test_all_literal_caller_filters_have_migrated():
    import shlex
    calls = 0
    for name in ('longread_run_all', 'training_run_all', 'training_run_ont_missing'):
        for line in (SCRIPTS / (name + '.sh')).read_text().splitlines():
            if "$S " not in line:
                continue
            words = shlex.split(line, comments=True)
            if '$S' not in words:
                continue
            idx = words.index('$S')
            args = words[idx + 1:]
            assert len(args) in (3, 4)
            if len(args) == 4:
                assert args[3].startswith(('SRR', 'ERR', 'DRR'))
            else:
                assert any(w.startswith(('PLATFORM_RE=', 'SUBMITTED_RE=')) for w in words[:idx])
            calls += 1
    assert calls == 35


def test_failed_validation_keeps_previous_final(harness):
    run, controlled, env, _ = harness
    row = controlled(); row['read_count'] = '3'
    out = Path(env['LONGREAD_ROOT']) / 'ont/test'
    out.mkdir(parents=True)
    final = out / (row['run_accession'] + '.fa.gz')
    final.write_bytes(b'previous output')
    result, _ = run([row])
    assert result.returncode == 5
    assert final.read_bytes() == b'previous output'


def test_saved_b73_run_regex(harness):
    run, _, env, _ = harness
    out = Path(env['LONGREAD_ROOT']) / 'ont/test'; out.mkdir(parents=True)
    for row in rows('PRJNA1470126.tsv'):
        (out / (row['run_accession'] + '.DONE')).touch()
    result, _ = run('PRJNA1470126.tsv', {'RUN_RE': '^SRR388187(69|70|71)$'})
    assert result.returncode == 0, result.stderr
    assert '3 selected, 3 runs DONE' in result.stderr


def test_header_column_order_is_parsed(harness):
    run, controlled, _, _ = harness
    row = dict(reversed(list(controlled().items())))
    result, _ = run([row])
    assert result.returncode == 0, result.stderr


def test_stale_done_does_not_hide_empty_selection(harness):
    run, controlled, env, _ = harness
    out = Path(env['LONGREAD_ROOT']) / 'ont/test'; out.mkdir(parents=True)
    (out / 'SRR1.DONE').touch()
    result, _ = run([controlled()], arg='maize')
    assert result.returncode == 6
    assert 'empty selection' in result.stderr


def test_swapped_entrypoint_and_symlink_keep_guard(harness):
    run, _, env, _ = harness
    alias = Path(env['LONGREAD_ROOT']).parent / 'fetch-link.sh'
    alias.symlink_to(SCRIPTS / 'longread_fetch.sh')
    result, out = run('PRJEB22122.tsv', arg='maize', driver=alias)
    assert result.returncode == 6, result.stderr
    assert 'empty selection' in result.stderr
    assert not list(out.glob('*.DONE'))


def _parse_done(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        if '=' in line:
            k, v = line.split('=', 1)
            out[k] = v
    return out


def _setup_run_all_harness(tmp_path: Path):
    root = tmp_path / 'evidence'
    root.mkdir()
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    payloads = tmp_path / 'zenodo_payloads'
    payloads.mkdir()

    # Stub ./longread_fetch.sh so only SRA + Zenodo paths run
    fetch_stub = root / 'longread_fetch.sh'
    fetch_stub.write_text('#!/usr/bin/env bash\nexit 0\n')
    fetch_stub.chmod(0o755)

    # Tiny roles manifest so manifest_sha256 is exercised
    manifest = tmp_path / 'DATASET_ROLES.longread_v1.tsv'
    manifest.write_text('dataset\trun\n')

    # Controlled Zenodo payloads
    fq_bytes = gzip.compress(b'@flnc1\nACGTACGT\n+\nIIIIIIII\n@flnc2\nTGCATGCA\n+\nIIIIIIII\n', mtime=0)
    gff_bytes = b'1\tPacBio\ttranscript\t1\t8\t.\t+\t.\tgene_id "PB.1"; transcript_id "PB.1.1";\n'
    demux_bytes = b'id,B73_root,Mo17_root\nPB.1.1,2,0\n'
    files_data = {
        'F1maize.INTERMEDIATE.flnc.fastq.gz': fq_bytes,
        'F1maize.FINAL.gff': gff_bytes,
        'F1maize.FINAL.demux_FL_count.txt': demux_bytes,
    }
    meta_files = []
    for name, data in files_data.items():
        (payloads / name).write_bytes(data)
        meta_files.append({
            'key': name,
            'size': len(data),
            'checksum': f'md5:{hashlib.md5(data).hexdigest()}',
            'sha256': hashlib.sha256(data).hexdigest(),
        })
    record_json = tmp_path / 'zenodo_record.json'
    record_json.write_text(json.dumps({'files': meta_files}))

    # Stub SRA tools (prefetch fails once per run if SRA_TRANSIENT_FAIL=1 to test retry)
    prefetch = bindir / 'prefetch'
    prefetch.write_text(f'''#!{sys.executable}
import os, pathlib, sys
r = sys.argv[-1]
state = pathlib.Path(os.environ['STATE_DIR']) / f'pf_{{r}}.tries'
n = int(state.read_text()) if state.exists() else 0
state.write_text(str(n + 1))
if os.environ.get('SRA_TRANSIENT_FAIL') == '1' and n == 0:
    sys.exit(1)
pathlib.Path(r).mkdir(exist_ok=True)
(pathlib.Path(r) / f'{{r}}.sra').write_bytes(b'sra')
''')
    prefetch.chmod(0o755)

    vdb_validate = bindir / 'vdb-validate'
    vdb_validate.write_text('#!/usr/bin/env bash\nexit 0\n')
    vdb_validate.chmod(0o755)

    fasterq = bindir / 'fasterq-dump'
    fasterq.write_text(f'''#!{sys.executable}
import os, pathlib, sys
args = sys.argv[1:]
outdir = pathlib.Path(args[args.index('-O') + 1])
r = args[-1]
if os.environ.get('SRA_EMPTY_FASTA') == '1':
    (outdir / f'{{r}}.fasta').write_text('')
else:
    (outdir / f'{{r}}.fasta').write_text(f'>{{r}}.1\\nACGTACGT\\n')
''')
    fasterq.chmod(0o755)

    # Stub curl: enforces -o <out> and records invocations; supports INTERRUPT_ZENODO=1 once
    curl = bindir / 'curl'
    curl.write_text(f'''#!{sys.executable}
import os, pathlib, sys
args = sys.argv[1:]
with open(os.environ['CURL_CALLS'], 'a') as f:
    f.write(repr(args) + '\\n')
if os.environ.get('CURL_HTTP_FAIL') == '1':
    sys.exit(22)
out = pathlib.Path(args[args.index('-o') + 1])
url = args[args.index('-o') - 1]
key = url.rstrip('/').rsplit('/', 2)[-2]
src = pathlib.Path(os.environ['PAYLOADS']) / key
if not src.exists():
    sys.exit(22)
data = src.read_bytes()
if os.environ.get('INTERRUPT_ZENODO') == '1' and not out.exists():
    out.write_bytes(data[:len(data) // 2])
    sys.exit(18)
start = out.stat().st_size if ('-C' in args and out.exists()) else 0
with out.open('ab') as f:
    f.write(data[start:])
''')
    curl.chmod(0o755)

    state_dir = tmp_path / 'state'
    state_dir.mkdir()

    env = {k: v for k, v in os.environ.items() if k not in (
        'RUN_RE', 'PLATFORM_RE', 'SUBMITTED_RE', 'MODEL_RE', 'STRAT_ALLOW',
        'MAX_READS', 'FILT', 'LONGREAD_FILEREPORT', 'LONGREAD_ROOT',
        'ZENODO_RECORD_JSON', 'SRA_TRANSIENT_FAIL', 'SRA_EMPTY_FASTA',
        'CURL_HTTP_FAIL', 'INTERRUPT_ZENODO',
    )}
    env.update(
        PATH=f'{bindir}:' + env['PATH'],
        LONGREAD_ROOT=str(root),
        LONGREAD_RETRY_DELAY='0',
        LONGREAD_ROLES_MANIFEST=str(manifest),
        PYTHON_BIN=sys.executable,
        SEQKIT=str(SEQKIT),
        SRA_BIN=str(bindir),
        PREFETCH=str(prefetch),
        FASTERQ_DUMP=str(fasterq),
        VDB_VALIDATE=str(vdb_validate),
        PAYLOADS=str(payloads),
        STATE_DIR=str(state_dir),
        CURL_CALLS=str(tmp_path / 'curl_calls'),
        ZENODO_RECORD_JSON=str(record_json),
        ZENODO_FILES_BASE_URL='https://zenodo.example/api/records/2611319/files',
    )
    return root, env, files_data, record_json, manifest


def test_longread_run_all_sra_and_zenodo_hardened_success(tmp_path):
    root, env, files_data, record_json, manifest = _setup_run_all_harness(tmp_path)
    env['SRA_TRANSIENT_FAIL'] = '1'
    env['INTERRUPT_ZENODO'] = '1'
    result = subprocess.run(['bash', str(SCRIPTS / 'longread_run_all.sh')], env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert 'LONGREAD ALL FINISHED' in (root / 'longread.log').read_text()

    expected_script_sha = hashlib.sha256((SCRIPTS / 'longread_run_all.sh').read_bytes()).hexdigest()
    expected_manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    expected_meta_sha = hashlib.sha256(record_json.read_bytes()).hexdigest()

    # Check SRA runs
    sra_dir = root / 'pacbio/Zmays_kinnex_hybrid_PRJNA1290227'
    for r in ('SRR34503567', 'SRR34503568', 'SRR34503569', 'SRR34503570'):
        fa_gz = sra_dir / f'{r}.fa.gz'
        assert fa_gz.is_file()
        assert gzip.decompress(fa_gz.read_bytes()) == f'>{r}.1\nACGTACGT\n'.encode()
        md5_line = (sra_dir / f'{r}.md5').read_text().strip()
        assert md5_line == f'{hashlib.md5(fa_gz.read_bytes()).hexdigest()}  {r}.fa.gz'
        done = _parse_done(sra_dir / f'{r}.DONE')
        assert done['source'] == 'SRA'
        assert done['reads'] == '1'
        assert done['script_sha256'] == expected_script_sha
        assert done['manifest_sha256'] == expected_manifest_sha
        assert done['sha256'] == hashlib.sha256(fa_gz.read_bytes()).hexdigest()
        assert not (sra_dir / r).exists()
        assert not (sra_dir / f'{r}.FAILED').exists()
    assert not list(sra_dir.glob('*.part'))

    # Check Zenodo outputs + curl --retry 5
    zen_dir = root / 'pacbio/Zmays_wang2020_zenodo2611319'
    curl_calls = Path(env['CURL_CALLS']).read_text().splitlines()
    assert len(curl_calls) == 6  # 3 files x (1 partial + 1 resumed)
    for line in curl_calls:
        assert "'--retry', '5'" in line and "'--fail'" in line

    flnc_fa = zen_dir / 'F1maize.flnc.fa.gz'
    assert gzip.decompress(flnc_fa.read_bytes()) == b'>flnc1\nACGTACGT\n>flnc2\nTGCATGCA\n'
    assert (zen_dir / 'F1maize.flnc.md5').read_text().strip() == (
        f'{hashlib.md5(flnc_fa.read_bytes()).hexdigest()}  F1maize.flnc.fa.gz'
    )
    flnc_done = _parse_done(zen_dir / 'flnc.DONE')
    assert flnc_done['source'] == 'Zenodo'
    assert flnc_done['reads'] == '2'
    assert flnc_done['script_sha256'] == expected_script_sha
    assert flnc_done['manifest_sha256'] == expected_manifest_sha
    assert flnc_done['metadata_sha256'] == expected_meta_sha
    assert flnc_done['output_sha256'] == hashlib.sha256(flnc_fa.read_bytes()).hexdigest()
    assert flnc_done['source_sha256'] == hashlib.sha256(files_data['F1maize.INTERMEDIATE.flnc.fastq.gz']).hexdigest()
    assert not (zen_dir / 'F1maize.INTERMEDIATE.flnc.fastq.gz').exists()

    gff_done = _parse_done(zen_dir / 'gff.DONE')
    assert gff_done['script_sha256'] == expected_script_sha
    assert gff_done['manifest_sha256'] == expected_manifest_sha
    assert gff_done['metadata_sha256'] == expected_meta_sha
    assert gff_done['gff_sha256'] == hashlib.sha256(files_data['F1maize.FINAL.gff']).hexdigest()
    assert gff_done['demux_sha256'] == hashlib.sha256(files_data['F1maize.FINAL.demux_FL_count.txt']).hexdigest()
    assert (zen_dir / 'F1maize.FINAL.gff').read_bytes() == files_data['F1maize.FINAL.gff']
    assert (zen_dir / 'F1maize.demux_FL_count.txt').read_bytes() == files_data['F1maize.FINAL.demux_FL_count.txt']
    assert not list(zen_dir.glob('*.part'))


def test_longread_run_all_sra_empty_fasta_fails_without_publishing(tmp_path):
    root, env, _, _, _ = _setup_run_all_harness(tmp_path)
    env['SRA_EMPTY_FASTA'] = '1'
    sra_dir = root / 'pacbio/Zmays_kinnex_hybrid_PRJNA1290227'
    sra_dir.mkdir(parents=True)
    prev = sra_dir / 'SRR34503567.fa.gz'
    prev.write_bytes(b'previous-sra')

    result = subprocess.run(['bash', str(SCRIPTS / 'longread_run_all.sh')], env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 5
    assert prev.read_bytes() == b'previous-sra'
    assert (sra_dir / 'SRR34503567.FAILED').is_file()
    assert not (sra_dir / 'SRR34503567.DONE').exists()
    assert not list(sra_dir.glob('*.part'))
    assert not (root / 'longread.log').exists()


@pytest.mark.parametrize('problem', ['bad_md5', 'bad_size', 'bad_sha256', 'http_error', 'seqkit_fail'])
def test_longread_run_all_zenodo_failures_preserve_previous_and_block_done(tmp_path, problem):
    root, env, files_data, record_json, _ = _setup_run_all_harness(tmp_path)
    # Mark SRA runs done with valid payloads so only Zenodo executes
    sra_dir = root / 'pacbio/Zmays_kinnex_hybrid_PRJNA1290227'
    sra_dir.mkdir(parents=True)
    for r in ('SRR34503567', 'SRR34503568', 'SRR34503569', 'SRR34503570'):
        fa_bytes = gzip.compress(f'>{r}.1\nACGTACGT\n'.encode(), mtime=0)
        (sra_dir / f'{r}.fa.gz').write_bytes(fa_bytes)
        (sra_dir / f'{r}.DONE').write_text(
            f'version=2\nsource=SRA\nrun={r}\nreads=1\n'
            f'size={len(fa_bytes)}\n'
            f'md5={hashlib.md5(fa_bytes).hexdigest()}\n'
            f'sha256={hashlib.sha256(fa_bytes).hexdigest()}\n'
        )

    zen_dir = root / 'pacbio/Zmays_wang2020_zenodo2611319'
    zen_dir.mkdir(parents=True)
    prev_flnc = zen_dir / 'F1maize.flnc.fa.gz'
    prev_flnc.write_bytes(b'previous-flnc')
    prev_gff = zen_dir / 'F1maize.FINAL.gff'
    prev_gff.write_bytes(b'previous-gff')

    meta = json.loads(record_json.read_text())
    if problem == 'bad_md5':
        meta['files'][0]['checksum'] = 'md5:' + '0' * 32
        record_json.write_text(json.dumps(meta))
    elif problem == 'bad_size':
        meta['files'][0]['size'] = len(files_data['F1maize.INTERMEDIATE.flnc.fastq.gz']) + 10
        record_json.write_text(json.dumps(meta))
    elif problem == 'bad_sha256':
        meta['files'][0]['sha256'] = '0' * 64
        record_json.write_text(json.dumps(meta))
    elif problem == 'http_error':
        env['CURL_HTTP_FAIL'] = '1'
    elif problem == 'seqkit_fail':
        env['SEQKIT'] = '/bin/false'

    result = subprocess.run(['bash', str(SCRIPTS / 'longread_run_all.sh')], env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 5
    assert prev_flnc.read_bytes() == b'previous-flnc'
    assert prev_gff.read_bytes() == b'previous-gff'
    assert (zen_dir / 'flnc.FAILED').is_file()
    assert not (zen_dir / 'flnc.DONE').exists()
    assert not (zen_dir / 'gff.DONE').exists()
    assert not list(zen_dir.glob('*.part'))
    assert not (root / 'longread.log').exists()
    if problem == 'seqkit_fail':
        # Verified raw source retained on conversion failure for resume
        assert (zen_dir / 'F1maize.INTERMEDIATE.flnc.fastq.gz').is_file()


def _mark_sra_done(root: Path) -> Path:
    sra_dir = root / 'pacbio/Zmays_kinnex_hybrid_PRJNA1290227'
    sra_dir.mkdir(parents=True, exist_ok=True)
    for r in ('SRR34503567', 'SRR34503568', 'SRR34503569', 'SRR34503570'):
        fa_bytes = gzip.compress(f'>{r}.1\nACGTACGT\n'.encode(), mtime=0)
        (sra_dir / f'{r}.fa.gz').write_bytes(fa_bytes)
        (sra_dir / f'{r}.DONE').write_text(
            f'version=2\nsource=SRA\nrun={r}\nreads=1\n'
            f'size={len(fa_bytes)}\n'
            f'md5={hashlib.md5(fa_bytes).hexdigest()}\n'
            f'sha256={hashlib.sha256(fa_bytes).hexdigest()}\n'
        )
    return sra_dir


def test_longread_run_all_missing_roles_manifest_fails_closed(tmp_path):
    root, env, _, _, _ = _setup_run_all_harness(tmp_path)
    env['LONGREAD_ROLES_MANIFEST'] = str(tmp_path / 'missing_roles.tsv')
    result = subprocess.run(['bash', str(SCRIPTS / 'longread_run_all.sh')], env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 5
    assert 'roles manifest not found' in result.stderr
    assert not (root / 'longread.log').exists()


def test_longread_run_all_zenodo_empty_checksum_with_sha256_only(tmp_path):
    root, env, files_data, record_json, _ = _setup_run_all_harness(tmp_path)
    _mark_sra_done(root)
    meta = json.loads(record_json.read_text())
    # Empty checksum field + sha256-only must NOT collapse tabs and skip sha256 verification.
    meta['files'][1]['checksum'] = ''
    meta['files'][1]['sha256'] = '0' * 64
    record_json.write_text(json.dumps(meta))
    result = subprocess.run(['bash', str(SCRIPTS / 'longread_run_all.sh')], env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 5
    zen_dir = root / 'pacbio/Zmays_wang2020_zenodo2611319'
    assert (zen_dir / 'gff.FAILED').is_file()
    assert not (zen_dir / 'gff.DONE').exists()

    # With matching sha256 and empty checksum, verification passes.
    meta['files'][1]['sha256'] = hashlib.sha256(files_data['F1maize.FINAL.gff']).hexdigest()
    record_json.write_text(json.dumps(meta))
    result_ok = subprocess.run(['bash', str(SCRIPTS / 'longread_run_all.sh')], env=env,
                               capture_output=True, text=True, timeout=30)
    assert result_ok.returncode == 0, result_ok.stderr
    assert (zen_dir / 'gff.DONE').is_file()

    # verify_file_against_expected must also reject size-only checks when digests are absent/none.
    probe = tmp_path / 'probe.bin'
    probe.write_bytes(b'abc')
    script_lines = (SCRIPTS / 'longread_run_all.sh').read_text().splitlines()
    fn_start = next(i for i, ln in enumerate(script_lines) if ln.startswith('verify_file_against_expected()'))
    fn_end = next(i for i, ln in enumerate(script_lines[fn_start:], fn_start) if ln.strip() == '}')
    fn_code = '\n'.join(script_lines[fn_start:fn_end + 1])
    res_size_only = subprocess.run(
        ['bash', '-c', f"{fn_code}\nverify_file_against_expected '{probe}' 3 '' '' ''"],
        capture_output=True, text=True, timeout=10,
    )
    assert res_size_only.returncode != 0


def test_longread_run_all_zenodo_corrupt_truncated_part_recovers_on_retry(tmp_path):
    root, env, files_data, _, _ = _setup_run_all_harness(tmp_path)
    _mark_sra_done(root)
    zen_dir = root / 'pacbio/Zmays_wang2020_zenodo2611319'
    zen_dir.mkdir(parents=True)
    corrupt_part = zen_dir / 'F1maize.INTERMEDIATE.flnc.fastq.gz.part'
    corrupt_part.write_bytes(b'BAD!')

    # Replace curl stub: refuse -C - when corrupt prefix is present so only dropping -C - on try 3 recovers.
    curl = Path(env['PREFETCH']).parent / 'curl'
    curl.write_text(f'''#!{sys.executable}
import os, pathlib, sys
args = sys.argv[1:]
with open(os.environ['CURL_CALLS'], 'a') as f:
    f.write(repr(args) + '\\n')
out = pathlib.Path(args[args.index('-o') + 1])
url = args[args.index('-o') - 1]
key = url.rstrip('/').rsplit('/', 2)[-2]
data = (pathlib.Path(os.environ['PAYLOADS']) / key).read_bytes()
if '-C' in args and out.exists():
    sys.exit(33)
out.write_bytes(data)
''')
    curl.chmod(0o755)

    result = subprocess.run(['bash', str(SCRIPTS / 'longread_run_all.sh')], env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert (zen_dir / 'flnc.DONE').is_file()
    assert list(zen_dir.glob('F1maize.INTERMEDIATE.flnc.fastq.gz.bad.*'))
    flnc_calls = [ln for ln in Path(env['CURL_CALLS']).read_text().splitlines()
                  if 'F1maize.INTERMEDIATE.flnc.fastq.gz' in ln]
    assert len(flnc_calls) == 3
    assert "'-C'" in flnc_calls[0] and "'-C'" in flnc_calls[1] and "'-C'" not in flnc_calls[2]


def test_longread_run_all_resume_verifies_payloads_and_quarantines(tmp_path):
    root, env, files_data, _, _ = _setup_run_all_harness(tmp_path)
    result = subprocess.run(['bash', str(SCRIPTS / 'longread_run_all.sh')], env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr

    # Record prefetch calls so we see which runs get skipped vs refetched.
    pf_calls = tmp_path / 'pf_calls'
    prefetch = Path(env['PREFETCH'])
    orig_pf = prefetch.read_text()
    prefetch.write_text(orig_pf.replace(
        'r = sys.argv[-1]',
        f'r = sys.argv[-1]\nopen({str(pf_calls)!r}, "a").write(r + "\\n")',
    ))

    # 1) Clean resume skips both SRA and Zenodo without network calls.
    Path(env['CURL_CALLS']).write_text('')
    result_clean = subprocess.run(['bash', str(SCRIPTS / 'longread_run_all.sh')], env=env,
                                  capture_output=True, text=True, timeout=30)
    assert result_clean.returncode == 0, result_clean.stderr
    assert not pf_calls.exists()
    assert Path(env['CURL_CALLS']).read_text() == ''

    # 2) Invalidate 3 SRA runs (missing payload, corrupt payload, truncated DONE) and keep 4th valid.
    sra_dir = root / 'pacbio/Zmays_kinnex_hybrid_PRJNA1290227'
    (sra_dir / 'SRR34503567.fa.gz').unlink()
    (sra_dir / 'SRR34503568.fa.gz').write_bytes(b'corrupted')
    (sra_dir / 'SRR34503569.DONE').write_text('version=2\nsource=SRA\n')

    # Also corrupt Zenodo flnc payload while leaving gff valid.
    zen_dir = root / 'pacbio/Zmays_wang2020_zenodo2611319'
    (zen_dir / 'F1maize.flnc.fa.gz').write_bytes(b'corrupted-flnc')

    result_repair = subprocess.run(['bash', str(SCRIPTS / 'longread_run_all.sh')], env=env,
                                   capture_output=True, text=True, timeout=30)
    assert result_repair.returncode == 0, result_repair.stderr
    assert pf_calls.read_text().splitlines() == ['SRR34503567', 'SRR34503568', 'SRR34503569']
    for r in ('SRR34503567', 'SRR34503568', 'SRR34503569'):
        assert list(sra_dir.glob(f'{r}.DONE.bad.*'))
        assert gzip.decompress((sra_dir / f'{r}.fa.gz').read_bytes()) == f'>{r}.1\nACGTACGT\n'.encode()
    assert list(sra_dir.glob('SRR34503568.fa.gz.bad.*'))
    assert not list(sra_dir.glob('SRR34503570.DONE.bad.*'))

    curl_lines = Path(env['CURL_CALLS']).read_text().splitlines()
    assert len(curl_lines) == 1 and 'F1maize.INTERMEDIATE.flnc.fastq.gz' in curl_lines[0]
    assert list(zen_dir.glob('flnc.DONE.bad.*'))
    assert list(zen_dir.glob('F1maize.flnc.fa.gz.bad.*'))
    assert gzip.decompress((zen_dir / 'F1maize.flnc.fa.gz').read_bytes()) == b'>flnc1\nACGTACGT\n>flnc2\nTGCATGCA\n'

    # 3) Missing/corrupt GFF/demux quarantines gff.DONE and refetches only gff/demux.
    pf_calls.unlink()
    Path(env['CURL_CALLS']).write_text('')
    (zen_dir / 'F1maize.FINAL.gff').unlink()
    (zen_dir / 'F1maize.demux_FL_count.txt').write_bytes(b'bad-demux')
    result_gff = subprocess.run(['bash', str(SCRIPTS / 'longread_run_all.sh')], env=env,
                                capture_output=True, text=True, timeout=30)
    assert result_gff.returncode == 0, result_gff.stderr
    assert not pf_calls.exists()
    gff_curls = Path(env['CURL_CALLS']).read_text().splitlines()
    assert len(gff_curls) == 2
    assert all('F1maize.INTERMEDIATE.flnc.fastq.gz' not in ln for ln in gff_curls)
    assert list(zen_dir.glob('gff.DONE.bad.*'))
    assert (zen_dir / 'F1maize.FINAL.gff').read_bytes() == files_data['F1maize.FINAL.gff']
    assert (zen_dir / 'F1maize.demux_FL_count.txt').read_bytes() == files_data['F1maize.FINAL.demux_FL_count.txt']
