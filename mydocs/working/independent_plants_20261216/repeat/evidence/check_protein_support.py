"""Unit checks for category exclusivity, skipped proteins and BUSCO copy accounting."""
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
                         mixed_ge50=1, all_ge50=2, all_outside_unobserved=2, all_source_only=1)
    assert origins({}, bands, set(), None)["all_source_only"] == "NA"
