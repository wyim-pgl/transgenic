"""Summarize all certified assays, with OMArk's native count as denominator."""
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent


def rows(name):
    with (root / name).open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def unique(table, cols):
    data = {tuple(r[k] for k in cols): r for r in table}
    assert len(data) == len(table) == 101
    return data


assert hashlib.sha256((root/"registry.tsv").read_bytes()).hexdigest() == "3037130383418406efed076f17271ce1d87042efbca1e4d130cce1538624ead5"
accepted = unique(rows("verified_jobs.tsv"), ["species", "arm"])
reports = unique(rows("proteomes.tsv"), ["species", "arm"])
evidence = unique(rows("coverage.tsv"), ["species", "arm"])
registry = unique(rows("registry.tsv"), ["species", "method"])
assert reports.keys() == evidence.keys() == accepted.keys() == registry.keys()
short = Counter((r["species"],r["arm"]) for r in rows("below_index_k.tsv"))
assert sum(short.values()) == 12 and len(short) == 5
species = defaultdict(set)
groups = defaultdict(list)
for key, r in reports.items():
    z = registry[key]
    ok, audit = accepted[key], evidence[key]
    assert z["idx"] == ok["idx"] == audit["idx"]
    assert z["hash"] == ok["protein_sha256"]
    assert z["count"] == ok["proteins"] == audit["proteins"] == r["n_proteins"]
    assert ok["busco_sha"] == r["busco_sha"] and ok["omark_sha"] == r["omark_sha"]
    for k in ("single", "duplicated", "fragments", "missing"):
        assert r[k] == audit[k]
    complete = int(r["single"]) + int(r["duplicated"])
    assert complete == int(r["complete"]) == 1614 - int(r["fragments"]) - int(r["missing"])
    assert abs(complete/1614 - float(r["busco_complete"])) < 1e-12
    assert ok["omark_assessed"] == audit["assessed"] == r["omark_assessed"]
    assert ok["omark_below_k"] == audit["below_k"] == r["omark_below_k"]
    n = int(r["omark_assessed"])
    assert short[key] == int(r["omark_below_k"]) == int(z["count"]) - n
    assert sum(int(r[k]) for k in ("consistent", "inconsistent", "unknown", "contamination")) == n
    assert abs(int(r["consistent"])/n - float(r["omark_consistency"])) < 1e-12
    species[key[0]].add((r["omark_clade"],r["conserved_hogs"]))
    groups[key[1]].append(r)
assert all(len(values)==1 for values in species.values())
assert sum(int(r["n_proteins"]) for r in reports.values()) == 12959534
assert sum(int(r["omark_assessed"]) for r in reports.values()) == 12959522

order = ["reference"] + [r["arm"] for r in rows("../overview.tsv")]
assert len(order) == len(groups) == 26
summary = []
for name in order:
    subset = groups[name]
    assert {r["species"] for r in subset} == ({"Zjp"} if name == "TG_LR" else {"Vpi","Pse","Zjp","Cro"})
    row = dict(arm=name, species=len(subset))
    for k in ("n_proteins","omark_assessed","omark_below_k","consistent","inconsistent","unknown","contamination"):
        row["sum_"+k] = sum(int(r[k]) for r in subset)
    for k in ("complete","single","duplicated","fragments","missing"):
        row["busco_"+k+"_pct"] = 100*mean(int(r[k])/1614 for r in subset)
    for k in ("omark_complete","omark_consistency"):
        row[k+"_pct"] = 100*mean(float(r[k]) for r in subset)
    summary.append(row)
with (root / "protein_means.tsv").open("w") as f:
    writer = csv.DictWriter(f,fieldnames=list(summary[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(summary)
print("VERIFIED_PROTEOMES", len(reports), len(summary), sum(short.values()))
