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
