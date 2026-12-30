"""Controls for DNA-only chromosome selection."""
import numpy as np
import pytest

from plant_dna_rank import extra, choose, upper_bound


def test_frame_and_intron_on_reverse():
    seq = "ATGAAA" + "GTCCAG" + "AAATAA"
    blocks = ((0,6),(12,18))
    probs = np.zeros((18,11))
    for i in range(18):
        probs[i, 3 if 6<=i<12 else 5+i%3] = 1
    pos = extra(seq, probs, "+", blocks)
    neg = probs[::-1, [0,2,1,4,3,8,9,10,5,6,7]]
    assert pos == extra("TTATTTCTGGACTTTCAT", neg, "-", blocks)
    assert pos[:3] == (1, 1, 1)
    probs[6:12] = 0
    probs[6:12,0] = 1
    assert extra(seq, probs, "+", blocks)[1] == 0


def test_agreement_and_fusion_compete_by_strand():
    a = ("+", ((0,9),))
    b = ("+", ((9,18),))
    bridge = ("+", ((0,18),))
    low = ("+", ((19,29),))
    opposite = ("-", ((0,9),))
    votes = {a:[.6,.7], b:[.6], bridge:[.86], low:[.1], opposite:[.1]}
    assert choose(votes, .15) == {a,b}
    with pytest.raises(ValueError):
        choose({a:[float("nan")]}, .15)


def test_oracle_removes_all_false_calls_and_counts_once():
    assert upper_bound({"a","b","c"}, {"b","c","x"}) == (2, .8)
