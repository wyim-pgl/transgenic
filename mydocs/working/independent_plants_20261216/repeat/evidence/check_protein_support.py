"""Unit checks for category exclusivity, skipped proteins and BUSCO copy accounting."""
from collections import Counter
import csv
from pathlib import Path

import pytest

from protein_support import read_ump, origins


def test_unassessed_is_not_unknown(tmp_path):
    f = tmp_path / "query.ump"
    f.write_text(">Unknown\np2\n>Consistent_Full\np1\n")
    ids = {"p1", "p2", "p3"}
    assert read_ump(f, ids, {"p3"}) == {"p1": "Consistent_Full", "p2": "Unknown", "p3": "below_k"}
    for extra in ("p3", "p4", "p2", ">Undefined"):
        f.write_text(">Unknown\np1\np2\n" + extra + "\n")
        with pytest.raises(ValueError):
            read_ump(f, ids, {"p3"})
    f.write_text(">Unknown\np1\n")
    with pytest.raises(ValueError):
        read_ump(f, ids, {"p3"})


def test_count_groups_once():
    bands = {"a": 0, "b": 1, "c": 3, "d": 5}
    hits = {"1": {"a"}, "2": {"a", "b"}, "3": {"b", "c"}, "4": {"c", "d"}, "5": {"c"}}
    stats = origins(hits, bands, {"c", "d"}, {"c"})
    assert stats == dict(complete_groups=5, all_zero=1, some_repeat_below50=1,
                         mixed_ge50=1, all_ge50=2, all_outside_unobserved_ge50=2, all_unique_outside_unobserved_ge50=1)
    assert origins({}, bands, set(), None)["all_unique_outside_unobserved_ge50"] == "NA"


def test_archived_summaries():
    root = Path(__file__).resolve().parent

    def read(name):
        with (root / (name + ".tsv")).open() as f:
            return list(csv.DictReader(f, delimiter="\t"))

    def indexed(name):
        return {(r["species"], r["arm"]): r for r in read(name)}

    detail = indexed("repeat_detail")
    prior = indexed("../../results/protein/proteomes")
    exclusive = {(r["species"], r["group"]): r for r in read("dna_overlap")}
    marginal = Counter()
    for r in read("support"):
        k = r["species"], r["arm"]
        n = int(r["n"])
        if r["reference"] == "outside":
            marginal[k + ("outside",)] += n
        if r["rna"] == r["protein"] == "none":
            marginal[k + ("unobserved",)] += n
        if r["repeat"] == "zero":
            marginal[k + ("zero",)] += n
        if r["repeat"] in ("lt25", "25_to_lt50"):
            marginal[k + ("positive_lt50",)] += n
    for r in read("membership"):
        arms = [a for a in ("HEL", "TG_DN", "ANN", "TIB") if r[a]=="1"]
        if len(arms)!=1:
            continue
        k = r["species"], arms[0]
        marginal[k + ("unique_of_four",)] += int(r["n"])
        if r["reference"]=="outside" and r["rna"]==r["protein"]=="none":
            band = {"zero":"zero", "lt25":"positive_lt50", "25_to_lt50":"positive_lt50"}.get(r["repeat"],"ge50")
            marginal[k + ("unique_outside_unobserved_"+band,)] += int(r["n"])
    data = read("protein_support")
    assert len(data) == len({(r["species"], r["arm"], r["group"], r["cds_length"]) for r in data}) == 1064
    totals = {}
    for r in data:
        key = r["species"], r["arm"], r["group"]
        counts = {k: int(v) for k, v in list(r.items())[4:]}
        assert min(counts.values()) >= 0
        assert counts["assessed"] + counts["below_k"] == counts["proteins"]
        assert counts["consistent"] == sum(counts["consistent_"+k] for k in ("full","partial","fragment"))
        assert counts["assessed"] == sum(counts[k] for k in ("consistent","inconsistent","contamination","unknown"))
        totals.setdefault(key, Counter()).update(counts)
    assert len(totals) == 532
    for (sp, a, g), t in totals.items():
        expected = int(detail[sp,a][g]) if g in detail[sp,a] else marginal[sp,a,g]
        assert t["proteins"] == expected
        if g=="unique_outside_unobserved_ge50":
            assert expected == int(exclusive[sp, a+"_alone_of_four"]["outside_unobserved_ge50"])
        if g=="pred":
            for col in ("consistent", "inconsistent", "unknown", "contamination"):
                assert t[col] == int(prior[sp,a][col])
            assert t["assessed"] == int(prior[sp,a]["omark_assessed"])

    table = read("busco_sources")
    groups = {(r["species"], r["arm"], r["not_complete_in"]): int(r["complete_groups"]) for r in table}
    assert len(groups) == len(table) == 184
    for r in table:
        sp, a, b = r["species"], r["arm"], r["not_complete_in"]
        n = groups[sp,a,b]
        assert n == sum(int(r[k]) for k in ("all_zero","some_repeat_below50","mixed_ge50","all_ge50"))
        assert int(r["all_outside_unobserved_ge50"]) <= int(r["all_ge50"])
        if b=="NA":
            assert n == int(prior[sp,a]["complete"])
        elif (sp,b,a) in groups:
            assert n - groups[sp,b,a] == groups[sp,a,"NA"] - groups[sp,b,"NA"]



def test_joint_protein_and_retention_counts():
    def read(name):
        with Path(__file__).with_name(name+".tsv").open() as f:
            return list(csv.DictReader(f, delimiter="\t"))

    group = "unique_outside_unobserved_ge50"
    flows = {(r["species"], r["source"], r["arm"]): r for r in read("refinement_overlap") if r["group"]==group}
    prior = [r for r in read("protein_support") if r["group"]==group]
    rows = read("candidate_retention")
    assert len(rows) == 144 and len(flows) == 36
    for (sp, src, method), counts in flows.items():
        fixed = [r for r in rows if (r["species"], r["source"], r["arm"])==(sp,src,method)]
        previous = [r for r in prior if (r["species"], r["arm"])==(sp,src)]
        assert len(fixed) == 4 and len(previous) == 2
        assert {r["overlap"] for r in fixed} == {"identical","different_same","opposite_only","no_overlap"}
        for r in fixed:
            assert r["proteins"] == counts[r["overlap"]]
        for field in list(previous[0])[4:]:
            assert sum(int(r[field]) for r in fixed) == sum(int(r[field]) for r in previous)



def test_candidate_registry():
    def load(name):
        with Path(__file__).parent.joinpath(name + ".tsv").open() as f:
            return list(csv.DictReader(f, delimiter="\t"))

    rows = load("candidate_registry")
    assert len(rows) == len({(r["species"],r["arm"],r["protein_id"]) for r in rows}) == 5095
    assert Counter(r["arm"] for r in rows) == {"HEL":1937,"TG_DN":556,"ANN":600,"TIB":2002}
    for r in rows:
        assert 1 <= int(r["start1"]) <= int(r["end1"])
        assert int(r["cds_bp"]) <= 2*int(r["repeat_bp"]) <= 2*int(r["cds_bp"])
        assert r["strand"] in {"+","-"} and int(r["cds_intervals"]) >= 1
        if r["species"]!="Vpi":
            assert r["leaf_overlap"] == r["leaf_chain_reads"] == "NA"
        if r["arm"]=="TG_DN":
            assert all(r[f]=="NA" for f in ("A1","B_lr_ont","Hybrid"))

    def by_arm(sp, arm):
        return [r for r in rows if r["species"]==sp and r["arm"]==arm]

    def compare(part, ref):
        calls = Counter(r["omark"] for r in part)
        assert len(part)==int(ref["proteins"])
        assert calls["Unknown"] == int(ref["unknown"]) and calls["below_k"]==int(ref["below_k"])
        for k in ("Full","Partial","Fragment"):
            assert calls["Consistent_"+k] == int(ref["consistent_"+k.lower()])
        assert sum(r["complete_busco"]!="NA" for r in part)==int(ref["complete_hit_proteins"])

    for rec in load("protein_support"):
        if rec["group"]=="unique_outside_unobserved_ge50":
            compare([r for r in by_arm(rec["species"],rec["arm"])
                     if (int(r["cds_bp"]) < 1000)==(rec["cds_length"]=="lt1kb")],rec)
    for rec in load("candidate_retention"):
        method = rec["arm"].rsplit("_",1)[0]
        compare([r for r in by_arm(rec["species"],rec["source"]) if r[method]==rec["overlap"]],rec)
    for rec in load("leaf/leaf_counts"):
        if rec["group"]!="alone_outside_unobserved_ge50":
            continue
        part = by_arm("Vpi",rec["arm"])
        assert all((r["leaf_chain_reads"]!="NA")==(int(r["cds_intervals"])>1) for r in part)
        assert len(part)==int(rec["n"])
        assert sum(r["leaf_overlap"]!="none" for r in part)==int(rec["any_overlap"])
        assert sum(r["leaf_overlap"].startswith("same_") for r in part)==int(rec["same_strand"])
        assert sum(r["leaf_overlap"]=="same_ge50" for r in part)==int(rec["same_ge50"])
        for n,col in [(1,"chain_one_or_more"),(2,"chain_two_or_more")]:
            assert sum(int(r["leaf_chain_reads"])>=n for r in part if r["leaf_chain_reads"]!="NA")==int(rec[col])
