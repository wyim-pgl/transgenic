import pytest


def group(target, donor, role, folder="run"):
    return [dict(species=target, donor=donor, role=role, n=str(i),
                 folder=f"{folder}/{target}_{donor}_{i}") for i in range(1,5)]


def test_no_silent_donor_swap_or_partial_panel():
    from score_gmap import validate_panel
    rows = (group("Vpi","Vvi","main")+group("Pse","Crosea","main")+group("Zjp","ZmaW","main")
          +group("Cro","Cros","main")+group("Pse","Nol","extra")+group("Cro","Ces","extra"))
    validate_panel(rows)
    for broken in (rows[1:], rows[:-1]+[dict(rows[-1],role="main")],
                   rows[:-1]+[dict(rows[-1],folder=rows[0]["folder"])],rows[:-1]+[rows[0]],
                   rows[:-1]+[dict(rows[-1],species="Vpi")]):
        with pytest.raises(ValueError):
            validate_panel(broken)


def test_candidate_match_requires_full_chain_not_just_outer_shape():
    from score_gmap import overlaps
    genome={"c":"T"*120}
    query=("c","+",((10,20),(30,50)))
    other=("c","+",((10,18),(30,50)))
    reverse=("c","-",query[2])
    outside=("c","+",((70,74),))
    answer=overlaps([query,other,reverse,outside],{query},genome)
    assert answer==["identical","same_strand","opposite_only","none"]


def test_native_gene_counts_keep_nonlongest_matches_and_path_multiplicity():
    from score_gmap import genes_and_longest
    short=("c","+",((0,6),))
    long=("c","+",((0,6),(10,20)))
    other=("c","-",((0,6),))
    stats=genes_and_longest({"a":{short,long},"b":{other}}, {"p1":{short},"p2":{short}})
    assert (stats["ref_genes"],stats["exact_genes"],stats["missed_genes"])==(2,1,1)
    assert (stats["longest_tp"],stats["longest_pred"],stats["longest_ref"])==(0,1,2)
    assert stats["longest_f1"]==0
