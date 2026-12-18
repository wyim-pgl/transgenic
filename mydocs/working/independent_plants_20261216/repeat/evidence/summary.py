"""Readable cross-tabulations of the unchanged predictions and virtual filters."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
meta = json.loads((root / "CHECKED.json").read_text())
meta["results"]["membership.tsv"] = "3e624ce28900137408cf8257a20748dee89009a6b2e183ae5558427c2950529e"
for file, sha in meta["results"].items():
    if hashlib.sha256((root / file).read_bytes()).hexdigest() != sha:
        raise ValueError(f"Different audit input: {file}")
bands = ("50_to_lt80", "80_to_lt100", "full")


def read(name):
    with (root / (name + ".tsv")).open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def save(name, rows):
    with (root / (name + ".tsv")).open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(items):
    counts = Counter()
    for r in items:
        n = int(r["n"])
        counts["pred"] += n
        counts["exact"] += n * (r["reference"] == "exact")
        if r["repeat"] not in bands:
            continue
        counts["repeat_ge50"] += n
        counts["exact_ge50"] += n * (r["reference"] == "exact")
        counts["unmatched_ge50"] += n * (r["reference"] != "exact")
        empty = r["rna"] == r["protein"] == "none"
        counts["unobserved_ge50"] += n * empty
        counts["exact_unobserved_ge50"] += n * (empty and r["reference"] == "exact")
        outside = r["reference"] == "outside"
        counts["outside_ge50"] += n * outside
        counts["outside_unobserved_ge50"] += n * (outside and empty)
        counts["outside_unobserved_short_ge50"] += n * (outside and empty and r["stratum"].endswith("_short"))
    return {k: counts[k] for k in ("pred", "exact", "repeat_ge50", "exact_ge50", "unmatched_ge50",
            "unobserved_ge50", "exact_unobserved_ge50", "outside_ge50",
            "outside_unobserved_ge50", "outside_unobserved_short_ge50")}


support = defaultdict(list)
policies = defaultdict(list)
for r in read("support"):
    support[r["arm"], r["species"]].append(r)
for r in read("filters"):
    policies[r["arm"], r["filter"], r["cut"]].append(r)
assert len(support) == 97 and len(policies) == 275
models, totals = [], []
for (arm, sp), records in sorted(support.items()):
    d = summarize(records)
    raw, = [r for r in policies[arm, "repeat", "ge50"] if r["species"] == sp]
    assert d["exact_ge50"] == int(raw["removed_tp"]) and d["unmatched_ge50"] == int(raw["removed_fp"])
    assert d["pred"] == int(raw["pred"]) + d["repeat_ge50"]
    protected, = [r for r in policies[arm, "repeat_without_evidence", "ge50"] if r["species"] == sp]
    assert d["unobserved_ge50"] == int(protected["removed_tp"]) + int(protected["removed_fp"])
    assert d["exact_unobserved_ge50"] == int(protected["removed_tp"])
    models.append(dict(arm=arm, species=sp, source_reuse=raw["source_reuse"], **d))
for (arm, policy, cut), group in policies.items():
    d = dict(arm=arm, source_reuse=group[0]["source_reuse"], filter=policy, cut=cut, n_species=len(group))
    for k in ("removed_tp", "removed_fp", "lost_genes", "tp", "pred", "ref"):
        d["sum_" + k] = sum(int(r[k]) for r in group)
    for k in ("precision", "recall", "f1", "delta_f1"):
        d["mean_" + k] = mean(float(r[k]) for r in group) if all(r[k] != "NA" for r in group) else "NA"
    totals.append(d)
save("repeat_detail", models)
save("filter_means", totals)

joint = read("membership")
partitions = []
for sp in ("Vpi", "Pse", "Zjp", "Cro", "All"):
    pool = [r for r in joint if sp in ("All", r["species"])]
    for first, second in (("HEL", "TG_DN"), ("TG_DN", "HEL")):
        diff = [r for r in pool if r[first] == "1" and r[second] == "0"]
        alone = [r for r in diff if r["ANN"] == r["TIB"] == "0"]
        partitions.append(dict(species=sp, group=first+"_without_"+second, **summarize(diff)))
        partitions.append(dict(species=sp, group=first+"_alone_of_four", **summarize(alone)))
    for first, second in (("ANN", "TIB"), ("TIB", "ANN")):
        alone = [r for r in pool if r[first] == "1" and r[second] == r["HEL"] == r["TG_DN"] == "0"]
        partitions.append(dict(species=sp, group=first+"_alone_of_four", **summarize(alone)))
    partitions.append(dict(species=sp, group="HEL_and_TG_DN",
                           **summarize(r for r in pool if r["HEL"] == r["TG_DN"] == "1")))
for r in read("../count_gap"):
    if r["tool"] == "HEL" and r["cut"] == "ge50":
        d = {x["group"]: x for x in partitions if x["species"] == r["species"]}
        assert d["HEL_and_TG_DN"]["pred"] == int(r["shared"])
        for k, key in [("HEL_without_TG_DN", "only_tool"), ("TG_DN_without_HEL", "only_tg")]:
            assert d[k]["pred"] == int(r[key]) and d[k]["repeat_ge50"] == int(r[key+"_repeat"])
save("dna_overlap", partitions)
print("Checked", len(models), len(totals), len(partitions))
