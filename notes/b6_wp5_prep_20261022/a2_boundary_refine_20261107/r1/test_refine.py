"""Tests for refine_boundaries.py (rule family v1). Run: python3 -m pytest -q test_refine.py"""
import importlib.util, pathlib
spec = importlib.util.spec_from_file_location("rb", pathlib.Path(__file__).with_name("refine_boundaries.py"))
rb = importlib.util.module_from_spec(spec); spec.loader.exec_module(rb)

def seq_with(n, marks):
    s = ["C"] * n
    for pos, motif in marks:
        s[pos:pos + len(motif)] = list(motif)
    return "".join(s)

def test_plus_two_exon_snaps_all_four_boundaries():
    # true: CDS1 [10,30) start ATG@10, donor GT@30; CDS2 [50,70) acceptor AG@48, stop TAA@67
    s = seq_with(100, [(10, "ATG"), (30, "GT"), (48, "AG"), (67, "TAA")])
    g = "12|CDS1|28|+|A;52|CDS2|68|+|A>CDS1|CDS2"
    assert rb.refine(g, s, 5) == "10|CDS1|30|+|A;50|CDS2|70|+|A>CDS1|CDS2"

def test_minus_two_exon_snaps_in_transcript_sense():
    # minus gene, transcript high->low: first CDS (start) is the high one [50,70): rc(seq[67:70])=ATG -> seq "CAT"@67
    # donor of first CDS at its low end a=50: rc(seq[48:50])=GT -> "AC"@48
    # last CDS [10,30): acceptor at high end b=30: rc(seq[30:32])=AG -> "CT"@30; stop rc(seq[10:13]) TAA -> "TTA"@10
    s = seq_with(100, [(67, "CAT"), (48, "AC"), (30, "CT"), (10, "TTA")])
    g = "53|CDS1|68|-|A;12|CDS2|27|-|A>CDS1|CDS2"
    assert rb.refine(g, s, 5) == "50|CDS1|70|-|A;10|CDS2|30|-|A>CDS1|CDS2"

def test_no_candidate_keeps_boundary():
    s = seq_with(100, [(10, "ATG")])
    g = "12|CDS1|40|+|A>CDS1"           # end has no stop codon within 3 bp
    assert rb.refine(g, s, 3) == "10|CDS1|40|+|A>CDS1"

def test_tie_prefers_lower_coordinate():
    s = seq_with(100, [(8, "ATG"), (12, "ATG"), (37, "TAA")])
    assert rb.refine("10|CDS1|40|+|A>CDS1", s, 5) == "8|CDS1|40|+|A>CDS1"

def test_donor_accepts_gc():
    s = seq_with(100, [(10, "ATG"), (31, "GC"), (48, "AG"), (67, "TAA")])
    g = "10|CDS1|30|+|A;50|CDS2|70|+|A>CDS1|CDS2"
    assert rb.refine(g, s, 3).startswith("10|CDS1|31|+|A;")

def test_overlap_after_refinement_reverts_transcript():
    # donor of CDS1 would move to 46, acceptor of CDS2 to 42 -> overlap -> revert to original
    s = seq_with(100, [(10, "ATG"), (46, "GT"), (40, "AGA"), (67, "TAA")])
    g = "10|CDS1|41|+|A;47|CDS2|70|+|A>CDS1|CDS2"
    assert rb.refine(g, s, 6) == g

def test_utr_and_other_genes_untouched_and_multigene():
    s = seq_with(200, [(10, "ATG"), (37, "TAA"), (110, "ATG"), (137, "TAG")])
    g = ("5|five_prime_UTR1|12|+|.;12|CDS1|38|+|A>five_prime_UTR1|CDS1<gene>"
         "111|CDS1|139|+|A>CDS1")
    assert rb.refine(g, s, 3) == ("5|five_prime_UTR1|12|+|.;10|CDS1|40|+|A>five_prime_UTR1|CDS1<gene>"
                                  "110|CDS1|140|+|A>CDS1")

def test_k_zero_is_identity():
    s = seq_with(100, [(10, "ATG"), (37, "TAA")])
    g = "11|CDS1|39|+|A>CDS1"
    assert rb.refine(g, s, 0) == g

def test_empty_output_passthrough():
    assert rb.refine("", "ACGT", 5) == ""
