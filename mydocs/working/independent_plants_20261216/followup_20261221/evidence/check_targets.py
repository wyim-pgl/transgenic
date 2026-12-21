import pytest


def test_split_chain_requires_full_coding_span():
    from leaf.leaf_reads import index_read
    from target_sets import read_summary
    index = {}
    key = ("a","+",((5,10),(25,30)))
    single = ("a","+",((50,80),))
    other = ("a","+",((6,10),(26,30)))
    for strand, left, right in [("+",1,30),("+",4,32),("+",6,32),("+",0,28),("-",0,40)]:
        index_read(index, "a", strand, ((left,10),(25,right)), ((10,25),))
    row=read_summary("HEL",{key,single,other},index)
    assert (row["multi"],row["zero"],row["one"],row["two_plus"]) == (2,1,0,1)
    assert row["independent_molecules"] == "NA"


def test_keep_exact_controls_separate():
    from target_sets import choose
    a = ("a","+",((10,20),))
    b = ("b","-",((1,3),))
    c = ("a","-",((1,2),))
    result=choose({a,b,c},{a,b},{a},{c})
    assert result == {a:"exact_unobserved",b:"exact_observed",c:"candidate"}
    with pytest.raises(ValueError):
        choose({a,b,c},{a,b},set(),{a})
    with pytest.raises(ValueError):
        choose({a,b},{a,b},set(),{c})
