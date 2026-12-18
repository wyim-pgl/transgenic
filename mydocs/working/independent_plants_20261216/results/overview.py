"""Rebuild the arm overview from the locked files. Each species gets one vote."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent


def read(path):
    with (root / path).open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def check(path, expected):
    if hashlib.sha256((root / path).read_bytes()).hexdigest() != expected:
        raise ValueError(f"Changed input: {path}")


meta = json.loads((root / "COMPLETE.json").read_text())
for name, sha in meta["regional_tables"].items():
    check(name, sha)
check("../execution/predictions.tsv", meta["inventory"])
check("../manifest/locked.sha256", meta["lock"])
for line in (root / "../manifest/locked.sha256").read_text().splitlines():
    sha, file = line.split(None, 1)
    check("../manifest/" + file, sha)

runs = read("../manifest/runs.tsv")
metrics = {(r["species"], r["arm"], r["unit"]): r for r in read("structural.tsv")}
diagnostics = {(r["species"], r["arm"]): r for r in read("diagnostics.tsv")}
species = list(dict.fromkeys(r["species"] for r in runs))
assert len(runs) == len(diagnostics) == 97 and len(metrics) == 970
rows = []
for arm in dict.fromkeys(r["arm"] for r in runs):
    subset = [r for r in runs if r["arm"] == arm]
    ids = [r["species"] for r in subset]
    assert ids == (["Zjp"] if arm == "TG_LR" else species)
    tx = {s: metrics[s, arm, "tx"] for s in ids}
    row = dict(mode=subset[0]["mode"], arm=arm, n_species=len(ids))
    for s in species:
        row[s + "_tx_f1"] = tx[s]["f1"] if s in tx else "NA"
    for term in ("precision", "recall", "f1"):
        row["mean_tx_" + term] = mean(float(r[term]) for r in tx.values())
    for unit in ("ic", "cds_bp", "single", "multi", "cds_lt1kb", "cds_ge1kb", "longest_tx"):
        row["mean_" + unit + "_f1"] = mean(float(metrics[s, arm, unit]["f1"]) for s in ids)
    for term in ("tp", "pred", "ref"):
        row["sum_tx_" + term] = sum(int(r[term]) for r in tx.values())
    for term in ("exact_genes", "ref_genes"):
        row["sum_" + term] = sum(int(diagnostics[s, arm][term]) for s in ids)
    rows.append(row)

by_arm = {r["arm"]: r for r in rows}
assert len(rows) == 25
for r in read("macro.tsv"):
    effect = by_arm[r["arm"]]["mean_tx_f1"] - by_arm[r["baseline"]]["mean_tx_f1"]
    assert abs(float(r["delta"]) - effect) < 1e-10 and r["joint_decision"] == "NA"
for r in read("paired.tsv"):
    a, b = (diagnostics[r["species"], r[k]] for k in ("arm", "baseline"))
    assert int(r["repaired"]) - int(r["damaged"]) == int(a["exact_genes"]) - int(b["exact_genes"])
with (root / "overview.tsv").open("w") as stream:
    out = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
print("Overview verified", len(rows))

# Count the structural parts of the refinement criterion. RNA support is separate.
pairs = read("paired.tsv")
summary = []
for donor in ("HEL", "TIB", "ANN", "GAL", "BR3"):
    for method in ("A1", "B_lr_ont", "Hybrid"):
        arm = method + "_" + donor
        group = [r for r in pairs if r["arm"] == arm and r["baseline"] == donor]
        assert len(group) == 4 and {r["species"] for r in group} == set(species)
        positive = {r["species"] for r in group if float(r["low"]) > 0}
        gain = {r["species"] for r in group if int(r["repaired"]) > int(r["damaged"])}
        both = positive & gain
        summary.append(dict(arm=arm, baseline=donor, n_species=len(group),
                            f1_lower_above_zero=len(positive), net_gene_gain=len(gain),
                            both=len(both), species_meeting_both=",".join(s for s in species if s in both) or "none",
                            repaired=sum(int(r["repaired"]) for r in group),
                            damaged=sum(int(r["damaged"]) for r in group)))
with (root / "refinement.tsv").open("w") as stream:
    out = csv.DictWriter(stream, fieldnames=list(summary[0]), delimiter="\t", lineterminator="\n")
    out.writeheader()
    out.writerows(summary)
