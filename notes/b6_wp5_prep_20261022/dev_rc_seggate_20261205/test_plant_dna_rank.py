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


def test_pairing_rejects_partial_subset_and_links_gains():
    from plant_dna_eval import compare
    a = ("c", "+", ((0,9),))
    b = ("c", "+", ((9,21),))
    gold = {"a":{a},"b":{b}}
    models = {"HEL":{"a":{a}}, "WG_15":gold}
    scores, pairs, _ = compare("demo", {"c":"N"*30}, gold, models)
    assert [s["tp"] for s in scores] == [1,2]
    assert pairs[0]["repaired"] == 1 and pairs[0]["damaged"] == 0
    assert pairs[0]["low"] == pytest.approx(1/3)
    with pytest.raises(ValueError):
        compare("demo", {"c":"N"*30}, gold, {"HEL":{"a":{a}}, "WG_15":{}})


def test_consensus_requires_both_scores_and_protects_two_loci():
    from plant_dna_rank import consensus
    left = ("c","+",((0,60),))
    right = ("c","+",((90,150),))
    bridge = ("c","+",((0,60),(90,150)))
    extra = ("c","+",((200,260),))
    original = {left,right}
    assert consensus(original,{bridge,extra},{bridge}) == (original,original)
    assert consensus(original,{extra},{extra}) == (original|{extra},original)


def test_disjoint_evaluation_and_fully_empty_windows():
    from dna_windows import check_windows, summarize
    row = dict(rn=1,species="s",chromosome="c",start=0,fin=9,sequence="ATGAAATAA",locus_id="x")
    check_windows([row], [dict(row,rn=2,start=9,fin=18)])
    with pytest.raises(ValueError):
        check_windows([row], [dict(row,rn=2,start=8,fin=17)])
    e = summarize([set()],[{("+",((0,9),))}])
    assert e["false_windows"]==1 and e["empty"]==1 and e["tp"]==0


def test_prediction_register_cannot_mix_species_or_drop_arm(tmp_path):
    from plant_dna_eval import registered
    from plant_dna_rank import PILOT
    import plant_panel as panel
    from independent_inputs import digest
    rows = []
    for sp in PILOT:
        for name in ("Ep4","WG"):
            for cost in ("05","15","25"):
                arm = name+"_"+cost
                path = tmp_path/f"{sp}.{arm}.gff3"
                path.write_text(arm+" "+sp)
                rows.append(dict(species=sp, arm=arm, sha256=digest(path)))
    file = tmp_path/"predictions.tsv"
    panel.write(file, rows)
    assert len(registered(tmp_path, "Vpi")) == 6
    (tmp_path/"Vpi.WG_15.gff3").write_text("other")
    with pytest.raises(ValueError):
        registered(tmp_path, "Vpi")
    file.write_text("\n".join(file.read_text().splitlines()[:-1]))
    with pytest.raises(ValueError):
        registered(tmp_path, "Cro")


def test_window_pairing_resamples_disjoint_species_separately():
    from dna_windows import paired
    rows = [dict(species=s,chromosome="c",start=0,fin=9) for s in ("sp1","sp2")]
    result = paired(rows, [{"a"},{"b"}], [{"a"},{"b"}], [{"a"},set()])
    assert result["delta"] == pytest.approx(1/3)
    assert result["low"] == result["high"] == result["delta"]
    assert result["gained"] == 1 and result["lost"] == 0


def test_transitive_overlap_is_one_bootstrap_unit():
    from dna_windows import groups
    rows = [dict(species="s",chromosome="c",window_len=b-a,start=a,fin=b)
            for a,b in [(18,29),(0,10),(9,19),(29,50)]]
    assert groups(rows) == [[1,2,0],[3]]


def test_manifest_rejects_changed_scores(tmp_path):
    from plant_dna_rank import training_files
    (tmp_path/"de_novo").mkdir()
    (tmp_path/"de_novo/rn_2.npz").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="training"):
        training_files(tmp_path,[{"rn":2}])


def test_recovery_requires_another_prediction():
    from plant_dna_eval import recovery_sets
    existing = {"original"}
    pool = dict(WG_15=existing, WG_previous={"weak","shared","unsupported"},
                WG_05={"weak","other"}, Ep4_15={"shared"})
    result = recovery_sets(pool)
    assert result["corroborated"] == {"original","weak","shared"}
    assert result["union_WG"] == {"original","weak","shared","unsupported"}
    assert existing == {"original"}


def test_error_categories_are_disjoint():
    from plant_dna_eval import missed_by_type
    a = ("c","+",((0,6),(12,21)))
    b = ("c","+",((30,39),))
    c = ("c","-",((40,50),(60,68)))
    d = ("c","+",((70,79),))
    calls = {("c","+",((3,6),(12,21))),("c","+",((30,42),)),
             ("c","-",((40,53),(60,68))),("c","-",((70,79),))}
    assert missed_by_type({a,b,c,d}, calls, {"c":"A"*90}) == {
        "multi_ends":1,"multi_chain":1,"single_overlap":1,"single_absent":1,"multi_absent":0}
