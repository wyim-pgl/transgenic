import pytest


def test_two_runs_from_one_sample_and_pooled_junctions():
    from combine import summarize
    item=dict(arm="HEL", protein_id="p1", group="candidate", n_junctions="2",
              covered_bp="7", unique_covered_bp="4", fragments="2", unique_fragments="1",
              junction_fragments="1", unique_junction_fragments="1", junctions="1", unique_junctions="1")
    other=dict(item,junctions="2",unique_junctions="2")
    ans=summarize([("s1",item),("s1",other)])
    assert (ans["unique_runs"],ans["unique_samples"],ans["unique_junctions"])==(2,1,2)
    assert ans["all_junctions_pooled"]==1 and ans["runs_with_all_junctions"]==0
    assert ans["unique_fragments"]==2 and ans["peak_unique_bp"]==4


def test_unspliced_target_and_missing_or_conflicting_libraries():
    from combine import summarize, parse_hits
    item=dict(arm="HEL", protein_id="p1", group="candidate", n_junctions="0",
              covered_bp="3", unique_covered_bp="0", fragments="1", unique_fragments="0",
              junction_fragments="0", unique_junction_fragments="0", junctions="NA", unique_junctions="NA")
    ans=summarize([("s1",item)])
    assert ans["all_junctions_pooled"]=="NA" and ans["unique_runs"]==0 and ans["runs"]==1
    for v in ("3","1,1","0","2,3"):
        with pytest.raises(ValueError):
            parse_hits(v,2)
    for bad in (dict(unique_fragments="2"),dict(covered_bp="0"),dict(n_junctions="1"),dict(unique_junctions="1")):
        with pytest.raises(ValueError):
            summarize([("s1",item),("s2",dict(item,**bad))])


def test_unchanged_ids_cannot_hide_replaced_libraries(tmp_path):
    from combine import checked
    from hashlib import sha256
    f=tmp_path/"observations.tsv"
    f.write_text("protein_id\tsupport\np1\t4\n")
    known=sha256(f.read_bytes()).hexdigest()
    assert checked(f,known)==[{"protein_id":"p1","support":"4"}]
    f.write_text("protein_id\tsupport\np1\t5\n")
    with pytest.raises(ValueError):
        checked(f,known)
