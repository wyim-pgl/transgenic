def test_kept_gene_can_have_multiple_exact_structures():
    from filter_set import evaluate
    exact_sets=({1,2},{2},{3},{5})
    # ID 4 is unmatched. A surviving isoform preserves a gene.
    row=evaluate({1,2,3,5},exact_sets,{1,4},4,6,7)
    assert (row["removed_tp"],row["removed_fp"],row["lost_genes"])==(1,1,0)
    row=evaluate({1,2,3,5},exact_sets,{1,2,4},4,6,7)
    assert (row["lost_genes"],row["tp"],row["pred"],row["f1"])==(2,2,3,0.4)


def test_separate_evidence_cannot_change_the_original_removals():
    from filter_set import removed_after_support
    import pytest
    assert removed_after_support({1,2,3,4},{1,3},{2})=={4}
    with pytest.raises(ValueError):
        removed_after_support({1,2,3},{3,5},set())


def test_gene_hits_preserve_alternative_and_shared_structures():
    from filter_set import gene_hits
    ids={1:"p1", 2:"p2", 3:"p3"}
    assert gene_hits([{1,3,4},{2,3},{4,5},set()],ids) == [["p1","p3"],["p2","p3"]]
