"""Check CDS identity separately from overlap and validate the archived flows."""
import csv
from pathlib import Path

from refinement_overlap import flow


def test_overlap_categories():
    same = ("a", "+", ((1, 5), (9, 12)))
    original = {same, ("a", "+", ((1, 5), (8, 12))), ("a", "-", ((2, 3),)),
                ("a", "+", ((5, 9),)), ("b", "+", ((1, 4),))}
    extra = ("a", "-", ((20, 22),))
    assert flow({"pred": original}, {"pred": {same, extra}}, {"a": range(25), "b": range(20)}) == [
        dict(group="pred", before=5, identical=1, different_same=1, opposite_only=1, no_overlap=2,
             after=2, gained=1, lost=4)
    ]


def test_archived_counts():
    def rows(name):
        with Path(__file__).with_name(name + ".tsv").open() as f:
            return list(csv.DictReader(f, delimiter="\t"))

    counts = {(r["species"], r["arm"]): r for r in rows("repeat_detail")}
    unique = {(r["species"], r["group"]): r for r in rows("dna_overlap")}
    results = rows("refinement_overlap")
    assert len(results) == len({(r["species"], r["arm"], r["group"]) for r in results}) == 4*3*3*6
    for row in results:
        sp, src, arm, group = (row[k] for k in ("species", "source", "arm", "group"))
        keep, lost = int(row["identical"]), int(row["lost"])
        assert int(row["before"]) == keep + lost
        assert lost == sum(int(row[k]) for k in ("different_same", "opposite_only", "no_overlap"))
        if group == "unique_outside_unobserved_ge50":
            assert row["before"] == unique[sp, src+"_alone_of_four"]["outside_unobserved_ge50"]
            assert row["after"] == row["gained"] == "NA"
        else:
            assert row["before"] == counts[sp, src][group]
            assert row["after"] == counts[sp, arm][group]
            assert int(row["after"]) == keep + int(row["gained"])
