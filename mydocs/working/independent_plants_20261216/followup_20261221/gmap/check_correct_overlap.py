def test_shared_gene_can_have_different_correct_isoforms():
    from correct_overlap import compare
    genes={"g1":{"a","b"},"g2":{"c"},"g3":{"d"},"g4":{"e"}}
    a={"a","c","shared_extra","only_a"}
    b={"b","d","shared_extra","only_b"}
    x=compare(genes,set("abcde"),a,b)
    assert (x["correct_both"],x["correct_gmap_only"],x["correct_dna_only"])==(0,2,2)
    assert (x["unmatched_both"],x["unmatched_gmap_only"],x["unmatched_dna_only"])==(1,1,1)
    assert (x["genes_both"],x["genes_gmap_only"],x["genes_dna_only"],x["genes_neither"])==(1,1,1,1)
