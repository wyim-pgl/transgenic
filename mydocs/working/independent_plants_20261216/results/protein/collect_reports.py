"""Recreate the scored protein rows from the two original summaries per certified job."""
from pathlib import Path
import sys
from plant_quality import read_result, digest
from plant_panel import read_tsv, write

root, receipt, dest = map(Path, sys.argv[1:])
if digest(receipt) != "460b2fbc8b65375b957e67e5685b0a2e77fbd27b2c2ad78aca9428952cb1d355":
    raise ValueError("Not the certified 101-job list")
jobs = read_tsv(receipt)
entries = []
for row in jobs:
    folder = root / row["job"]
    busco = folder / "result/run_embryophyta_odb10/short_summary.txt"
    omark = folder / "omark/query.sum"
    total, n, short = (int(row[k]) for k in ("proteins", "omark_assessed", "omark_below_k"))
    r = read_result(busco, omark, n)
    assert r["busco_sha"] == row["busco_sha"] and r["omark_sha"] == row["omark_sha"]
    assert total == n + short
    r.update(n_proteins=total, omark_assessed=n, omark_below_k=short)
    entries.append(dict(species=row["species"], arm=row["arm"], **r))
assert len(entries) == len({(r["species"], r["arm"]) for r in entries}) == 101
if dest.exists():
    raise FileExistsError(dest)
write(dest, entries)
if digest(dest) != "a1c8ad220090ede91ed559728cd625b85fad7d85cc05585a1d9ee0d9396dd505":
    raise ValueError("The result table does not match its original SHA-256")
print("PROTEIN_TABLE_REPRODUCED", len(entries), digest(dest))
