import pytest


def test_protection_uses_alignments_and_not_reference_labels():
    from protect import policies
    records = {str(i):dict(old_fragments=x,old_unique=y,runs=u,unique_runs=v)
               for i,(x,y,u,v) in enumerate([(0,0,0,0),(2,0,1,1),(2,2,0,0),(0,0,1,0)])}
    cases=policies(records)
    assert cases=={"unfiltered":set(),"assembly_only":{"0","1","2","3"},
                   "original_unique":{"0","1","3"},"both_unique":{"0","3"},
                   "original_any":{"0","3"},"both_any":{"0"}}


def test_separate_loss_of_structure_and_gene():
    from protect import changes
    import numpy as np
    # First and third structures match, but the third remains.
    base=np.array([[1,2,1],[1,2,2]])
    positions={"p1":0,"p2":1,"p3":1}
    shifted=changes(base,{"p1","p3"},{"p1","p2"},positions)
    assert shifted.tolist()==[[0,1,1],[1,1,2]]
    assert base.tolist()==[[1,2,1],[1,2,2]]
    with pytest.raises(ValueError):
        changes(base,{"p1","p3"},{"p1","p3","p2","p4"},{**positions,"p4":1})
