"""Check BUSCO on all input peptides and OMArk against all searchable peptides."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

from independent_inputs import digest
from plant_panel import read_tsv, write

TAXA = {"Vpi": 228411, "Pse": 190712, "Zjp": 309978, "Cro": 512623}
IMAGE = "be38cf023592bd356f3a4efb2b1780a863a832af01cc1343a5cab4a2207c9621"
LINEAGE = Path("/home/pgl/scratch1/wyim/bin/Sylvan/busco_downloads/lineages/embryophyta_odb10")


def validate(bus, om, n):
    if (
        not bus
        or not om
        or n <= 0
        or om["n_proteins"] != n
        or bus["n_total"] != 1614
        or sum(bus[k + "_cnt"] for k in ["complete", "fragmented", "missing"]) != 1614
        or bus["single_cnt"] + bus["duplicated_cnt"] != bus["complete_cnt"]
        or sum(om[k + "_cnt"] for k in ["consistent", "inconsistent", "unknown", "contamination"]) != n
        or sum(om["hog_" + k + "_cnt"] for k in ["single", "dup", "missing"]) != om["n_hogs"]
    ):
        raise ValueError("Incomplete quality report")


def rate(value, total):
    return value / total if total else None


def read_result(busco, omark, n):
    import plant_ep4_dna
    import step4_proteome_eval as qc

    if digest(Path(qc.__file__)) != "48ece738f325c03258225ea9c68dd986d00dc0e3e71b166d5f5f15590059fa7d":
        raise ValueError("Proteome parser changed")
    bus = qc.parse_busco_summary(busco.read_text())
    om = qc.parse_omark_sum(omark.read_text())
    validate(bus, om, n)
    return dict(
        n_proteins=n,
        complete=bus["complete_cnt"],
        single=bus["single_cnt"],
        duplicated=bus["duplicated_cnt"],
        fragments=bus["fragmented_cnt"],
        missing=bus["missing_cnt"],
        busco_complete=rate(bus["complete_cnt"], bus["n_total"]),
        omark_clade=om["clade"],
        conserved_hogs=om["n_hogs"],
        omark_complete=rate(om["n_hogs"] - om["hog_missing_cnt"], om["n_hogs"]),
        consistent=om["consistent_cnt"],
        inconsistent=om["inconsistent_cnt"],
        unknown=om["unknown_cnt"],
        contamination=om["contamination_cnt"],
        omark_consistency=rate(om["consistent_cnt"], n),
        busco_sha=digest(busco),
        omark_sha=digest(omark),
    )


def preflight(image, db):
    if digest(image) != IMAGE:
        raise ValueError("Wrong scoring container")
    checks = db / "embryophyta_odb10.sha256"
    if digest(checks) != "a7d2ffcea91fedfe083993360178c1ec77eeedd522c0dc696940ee5df54b37f8":
        raise ValueError("Lineage register changed")
    subprocess.run(["sha256sum", "--quiet", "-c", str(checks)], check=True, cwd=LINEAGE)
    for name, sha in [
        ("LUCA.h5", "53adf8307e244c3901e8e432e015f16f895efb777ea1f693e739169e0defb242"),
        ("taxa.sqlite", "f29bb38d82489cda30852ce273627bc3260cb75eea7a0b182a666d05221156d5"),
    ]:
        if digest(db / name) != sha:
            raise ValueError(f"Database mismatch: {name}")


INNER = r"""
set -euo pipefail
cd /out
export HOME=/out/home TMPDIR=/out/tmp
mkdir "$HOME" "$TMPDIR"
export OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS="$2"
export PATH="/opt/envs/filter/bin:$PATH"
busco --version
busco -i /query.pep -m proteins --offline --opt-out-run-stats -l /embryophyta_odb10 --out_path /out -o result -c "$2" >busco.stdout 2>busco.stderr
test -s result/run_embryophyta_odb10/full_table.tsv
export PATH="/opt/envs/omark/bin:$PATH"
omamer --version
omark --version
omamer search -d /db/LUCA.h5 -q /query.pep -t "$2" -o query.omamer >omamer.log 2>&1
test -s query.omamer
omark -f query.omamer -d /db/LUCA.h5 -t "$1" -e /db/taxa.sqlite -of /query.pep -o /out/omark >omark.log 2>&1
test -s omark/query.sum
echo PIPELINE_DONE
"""


def measure(image, db, taxon, pep, sha, n, folder, cpus):
    if digest(pep) != sha:
        raise ValueError(f"Peptide source changed: {pep}")
    with pep.open() as fh:
        if sum(line.startswith(">") for line in fh) != n:
            raise ValueError("Peptide count mismatch")
    if n == 0:
        return None
    marker = folder / "complete.json"
    bus = folder / "result/run_embryophyta_odb10/short_summary.txt"
    om = folder / "omark/query.sum"
    contract = dict(taxon=taxon, pep=sha, code=digest(Path(__file__)), image=IMAGE)
    fresh = not marker.exists()
    if fresh:
        folder.mkdir(parents=True, exist_ok=False)
        cmd = [
            "singularity",
            "exec",
            "--cleanenv",
            "-B",
            f"{folder}:/out",
            "-B",
            f"{db}:/db:ro",
            "-B",
            f"{LINEAGE}:/embryophyta_odb10:ro",
            "-B",
            f"{pep}:/query.pep:ro",
            str(image),
            "bash",
            "-s",
            "--",
            str(taxon),
            str(cpus),
        ]
        with (folder / "tool.log").open("x") as log:
            subprocess.run(cmd, input=INNER, stdout=log, stderr=subprocess.STDOUT, text=True, check=True)
    log = folder / "tool.log"
    full = bus.with_name("full_table.tsv")
    if not log.is_file() or log.read_text().splitlines()[-1:] != ["PIPELINE_DONE"]:
        raise ValueError("No pipeline completion marker")
    if not full.is_file() or not full.stat().st_size:
        raise ValueError("Missing BUSCO full table")
    contract["full_table_sha"] = digest(full)
    from plant_omamer_coverage import unsearched

    short = unsearched(pep, folder / "query.omamer", n)
    r = read_result(bus, om, n - len(short))
    r.update(n_proteins=n, omark_assessed=n - len(short), omark_below_k=len(short))
    if fresh:
        marker.write_text(json.dumps(dict(**contract, **r), sort_keys=True) + "\n")
        return r
    if json.loads(marker.read_text()) != dict(**contract, **r):
        raise ValueError("Different proteome run in output directory")
    return r


def run(panel, image, db, output, cpus, workers):
    meta = json.loads((panel / "COMPLETE.json").read_text())
    if meta["arms"] != 97 or digest(panel / "diagnostics.tsv") != meta["regional_tables"]["diagnostics.tsv"]:
        raise ValueError("Structural evaluation has not passed")
    preflight(image, db)
    entries = read_tsv(panel / "diagnostics.tsv")
    for sp in TAXA:
        (row,) = read_tsv(panel / sp / "reference.tsv")
        entries.append(dict(species=sp, arm="reference", **row))
    if len({(r["species"], r["arm"]) for r in entries}) != 101:
        raise ValueError("Incomplete roster")
    measured = []
    skipped = []

    def item(row):
        sp, arm = row["species"], row["arm"]
        start = time.monotonic()
        r = measure(
            image,
            db,
            TAXA[sp],
            panel / sp / (arm + ".pep"),
            row["protein_sha256"],
            int(row["representative_proteins"]),
            output / sp / arm,
            cpus,
        )
        print("QC", sp, arm, round(time.monotonic() - start, 1), flush=True)
        return sp, arm, r

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for sp, arm, r in pool.map(item, entries):
            if r is None:
                skipped.append(dict(species=sp, arm=arm, reason="no_translatable_models"))
            else:
                measured.append(dict(species=sp, arm=arm, **r))
    if skipped:
        write(output / "missing.tsv", skipped)
    write(output / "proteomes.tsv", measured)
    print("QUALITY_VERIFIED", len(measured), len(skipped), digest(output / "proteomes.tsv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("panel", "image", "db", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--cpus", type=int, default=3)
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
