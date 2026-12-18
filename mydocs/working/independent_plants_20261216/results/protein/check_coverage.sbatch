#!/bin/bash
# Run once after all listed BUSCO and OMArk jobs pass the Slurm and log checks.
set -euo pipefail
umask 077
cd "${J:?}"
tag=proteins32
image=/data/gpfs/assoc/pgl/data/Deschampsia/sylvan/singularity/Sylvan_20260930_helixer.sif
roster=qtools/3037130383418406efed076f17271ce1d87042efbca1e4d130cce1538624ead5.tsv
input=logs/qa_${tag}.checked.tsv
check=script/e4f8a5550c76862acf8245fd44f151e841c35d5e/plant_omamer_coverage.py
mkdir -p "$J/protein_audit"
out="$J/protein_audit/$SLURM_JOB_ID"
mkdir "$out"
echo "be38cf023592bd356f3a4efb2b1780a863a832af01cc1343a5cab4a2207c9621  $image" | sha256sum -c -
echo "be6c99e2d1b9a97e35f33a852694e1dc94501e182714dcbee856fe4d33966adb  $check" | sha256sum -c -
echo "3037130383418406efed076f17271ce1d87042efbca1e4d130cce1538624ead5  $roster" | sha256sum -c -
echo "${CHECKED_SHA:?}  $input" | sha256sum -c -
singularity exec --cleanenv -B "$J:/base:ro" -B "$out:/out" "$image" /opt/envs/omark/bin/python -B - \
    "$roster" "$input" "$check" <<'PY'
from collections import Counter
import csv
import hashlib
from pathlib import Path
import re
import sys

root = Path("/base")
sys.path.insert(0, str((root / sys.argv[3]).parent))
from plant_omamer_coverage import unsearched


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    with (root / path).open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def busco_table(full, summary):
    groups = {}
    with full.open() as stream:
        for row in csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE):
            if not row or row[0].startswith("#"):
                continue
            gene, status = row[:2]
            assert groups.setdefault(gene, status) == status
    counts = Counter(groups.values())
    assert len(groups) == sum(counts.values()) == 1614
    assert set(counts) <= {"Complete", "Duplicated", "Fragmented", "Missing"}
    n = [counts[k] for k in ("Complete", "Duplicated", "Fragmented", "Missing")]
    raw = summary.read_text()
    for label, count in zip(("S", "D", "F", "M"), n):
        rows = re.findall(r"^\s*(\d+)\s+[^\n]+?\("+label+r"\)\s*$", raw, re.M)
        assert rows == [str(count)], (label, rows, count)
    return n


registry, finished = map(load, sys.argv[1:3])
assert len(registry) == len(finished) == 101
emitted = 0
with Path("/out/coverage.tsv").open("x") as table, Path("/out/unsearched.tsv").open("x") as skipped:
    report = csv.writer(table, delimiter="\t", lineterminator="\n")
    short_ids = csv.writer(skipped, delimiter="\t", lineterminator="\n")
    report.writerow(("idx", "species", "arm", "proteins", "assessed", "below_k", "single",
                     "duplicated", "fragments", "missing", "full_table_sha256", "omamer_sha256"))
    short_ids.writerow(("idx", "species", "arm", "protein_id", "length_aa"))
    for i, (a, b) in enumerate(zip(registry, finished, strict=True)):
        assert str(i) == a["idx"] == b["idx"]
        assert (a["species"], a["method"], a["count"]) == (b["species"], b["arm"], b["proteins"])
        assert re.fullmatch(r"[0-9]+_"+str(i), b["job"])
        src = root / "protein_qc" / b["job"]
        pep = root / "qtools" / a["file"]
        assert digest(pep) == a["hash"] == b["protein_sha256"]
        total = int(a["count"])
        short = unsearched(pep, src / "query.omamer", total)
        assert len(short) == int(b["omark_below_k"]) == total - int(b["omark_assessed"])
        full = src / "result/run_embryophyta_odb10/full_table.tsv"
        summary = full.with_name("short_summary.txt")
        assert digest(summary) == b["busco_sha"] and digest(src / "omark/query.sum") == b["omark_sha"]
        stats = busco_table(full, summary)
        for k, value in short.items():
            short_ids.writerow((i, b["species"], b["arm"], k, value))
        report.writerow((i, b["species"], b["arm"], total, total-len(short), len(short),
                         *stats, digest(full), digest(src / "query.omamer")))
        emitted += len(short)
        print("RECONCILED", i, total, len(short), flush=True)
assert emitted == 12
PY
cd "$out"
test "$(wc -l < coverage.tsv)" -eq 102
echo "64a9a669635c83c5d3b5b3051e35ec81caed1e06159bb30c7bafe0b8e67dc6c7  unsearched.tsv"|sha256sum -c -
sha256sum coverage.tsv unsearched.tsv
echo "ALL_INPUTS_RECONCILED $SLURM_JOB_ID"
