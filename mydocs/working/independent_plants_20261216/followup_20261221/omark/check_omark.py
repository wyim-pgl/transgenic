import pytest


def test_same_totals_do_not_hide_swapped_protein_ids(tmp_path):
    from compare_omark import classify
    p=tmp_path/"query.ump"
    p.write_text(">Consistent_Full\np2\np1\n>Unknown\np3\n")
    labels=("Consistent_Full","Unknown")
    assert classify(p,labels,3,protein=True) == bytes([1,1,2])
    p.write_text(">Unknown\np2\n>Consistent_Full\np1\np3\n")
    assert classify(p,labels,3,protein=True) == bytes([1,2,1])
    for bad in ["p3","p4","p0","p03","",">Unknown","bad"]:
        p.write_text(">Consistent_Full\np3\np1\n>Unknown\n"+bad+"\n")
        with pytest.raises(ValueError):
            classify(p,labels,3,protein=True)


def test_hog_group_and_id_are_both_required(tmp_path):
    from compare_omark import classify
    p=tmp_path/"query.omq"
    labels=("Single","Lost")
    p.write_text(">Single\nHOG:E9.7\nHOG:E1\n>Lost\nHOG:E2\n")
    expected = b"HOG:E1\tSingle\nHOG:E2\tLost\nHOG:E9.7\tSingle\n"
    assert classify(p,labels,3)==expected
    p.write_text(">Lost\nHOG:E2\n>Single\nHOG:E1\nHOG:E9.7\n")
    assert classify(p,labels,3)==expected
    for invalid in [">Single\nHOG:E1\n>Lost\nHOG:E1\n",">Single\nHOG:E1\nHOG:E2\n",
                    ">Lost\nHOG:E1\n>Single\np2\n",">Lost\nHOG:E1\n>Other\nHOG:E2\n"]:
        p.write_text(invalid)
        with pytest.raises(ValueError):
            classify(p,labels,2)


def test_per_class_agreement_requires_matching_identifiers_and_labels(tmp_path):
    from compare_classes import matched_counts
    a,b=tmp_path/"indexed",tmp_path/"native"
    labels=("Consistent_Full","Unknown")
    a.write_text(">Consistent_Full\np1\np2\n>Unknown\np3\n")
    b.write_text(">Unknown\np3\n>Consistent_Full\np2\np1\n")
    raw,items=matched_counts(a,b,labels,3,True)
    assert raw==bytes([1,1,2]) and items==[("Consistent_Full",2,2),("Unknown",1,1)]
    b.write_text(">Unknown\np1\n>Consistent_Full\np2\np3\n")
    with pytest.raises(ValueError):
        matched_counts(a,b,labels,3,True)
    a.write_text(">Single\nHOG:E9.7\n>Lost\nHOG:E1\n")
    b.write_text(">Lost\nHOG:E1\n>Single\nHOG:E9.7\n")
    assert matched_counts(a,b,("Single","Lost"),2,False)[1]==[("Single",1,1),("Lost",1,1)]
    b.write_text(">Lost\nHOG:E2\n>Single\nHOG:E9.7\n")
    with pytest.raises(ValueError):
        matched_counts(a,b,("Single","Lost"),2,False)
