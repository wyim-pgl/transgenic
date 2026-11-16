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


# ---- r2 (Codex round 15 findings) ----
def test_plus_terminal_codons_must_be_contained_or_gene_reverts():
    # Codex counterexample: TAA [8,11), ATG [10,13): snapping 7..13 with k=3 gives [10,11) -> must revert
    s = seq_with(20, [(8, "TAA"), (10, "ATG")])
    assert rb.refine("7|CDS1|13|+|A>CDS1", s, 3) == "7|CDS1|13|+|A>CDS1"

def test_minus_terminal_codons_must_be_contained_or_gene_reverts():
    # minus single CDS: start b needs seq[b-3:b]=CAT, stop a needs seq[a:a+3] in TTA/CTA/TCA
    s = seq_with(20, [(10, "TCAT")])   # stop TCA [10,13) -> a=10 ; start CAT [11,14) -> b=14 ; [10,14) < 6 bp
    assert rb.refine("8|CDS1|14|-|A>CDS1", s, 3) == "8|CDS1|14|-|A>CDS1"

def test_terminal_containment_two_exons_start_exon_too_short():
    s = seq_with(100, [(28, "ATG"), (30, "GT"), (48, "AG"), (67, "TAA")])
    g = "26|CDS1|31|+|A;50|CDS2|70|+|A>CDS1|CDS2"   # start -> 28, donor -> 30: [28,30) cannot hold ATG
    assert rb.refine(g, s, 3) == g

def test_shared_feature_role_from_first_plan():
    # CDS2 is internal (acceptor) in plan 1 but first (start) in plan 2 -> first plan wins: acceptor AG
    s = seq_with(100, [(10, "ATG"), (30, "GT"), (48, "AG"), (52, "ATG"), (67, "TAA")])
    g = "10|CDS1|30|+|A;51|CDS2|70|+|A>CDS1|CDS2;CDS2"
    assert rb.refine(g, s, 3) == "10|CDS1|30|+|A;50|CDS2|70|+|A>CDS1|CDS2;CDS2"
    assert rb.refine_info(g, s, 3)["role_conflicts"] == 1

def test_failure_in_one_plan_reverts_every_cds_of_gene():
    # plan 1 fine; plan 2 (CDS1|CDS3) becomes overlapping -> all CDS of the gene revert, incl. CDS2
    # CDS1 donor 31 -> 34 (GT@34); CDS3 acceptor 36 -> 32 (AG@30) -> plan 2 overlaps
    s = seq_with(120, [(10, "ATG"), (30, "AGA"), (34, "GT"), (48, "AG"), (67, "TAA"), (97, "TAA")])
    g = "10|CDS1|31|+|A;50|CDS2|70|+|A;36|CDS3|100|+|A>CDS1|CDS2;CDS1|CDS3"
    assert rb.refine(g, s, 6) == g
    assert rb.refine_info(g, s, 6)["reverted_genes"] == 1

def test_sequence_edges_do_not_wrap():
    s = "ATG" + "C" * 20 + "TAA"
    assert rb.refine("1|CDS1|25|+|A>CDS1", s, 5) == "0|CDS1|26|+|A>CDS1"
    assert rb.refine("2|CDS1|24|+|A>CDS1", "CC" + "C" * 22, 5) == "2|CDS1|24|+|A>CDS1"

def test_minus_tie_prefers_lower_coordinate_and_gc_donor():
    # minus donor at low end a: seq[a-2:a] in AC/GC; candidates a=48 (AC@46) and a=52 (GC@50) around 50 -> 48
    s = seq_with(100, [(67, "CAT"), (46, "AC"), (50, "GC"), (30, "CT"), (10, "TTA")])
    g = "50|CDS1|70|-|A;10|CDS2|30|-|A>CDS1|CDS2"
    assert rb.refine(g, s, 2).startswith("48|CDS1|70|-|A;")

def test_utr_overlap_is_reported_not_changed():
    s = seq_with(200, [(10, "ATG"), (37, "TAA")])
    g = "5|five_prime_UTR1|12|+|.;12|CDS1|38|+|A>five_prime_UTR1|CDS1"
    info = rb.refine_info(g, s, 3)
    assert info["gsf"] == "5|five_prime_UTR1|12|+|.;10|CDS1|40|+|A>five_prime_UTR1|CDS1"
    assert info["utr_overlap_genes"] == 1


def test_utr_overlap_counted_on_reverted_original():
    # original CDS [10,31) already overlaps UTR [28,40)? use 5'UTR [5,12) overlapping CDS1 [10,31);
    # refinement reverts (start exon too short as in the containment test) -> overlap of the original is counted
    s = seq_with(100, [(28, "ATG"), (30, "GT"), (48, "AG"), (67, "TAA")])
    g = "5|five_prime_UTR1|27|+|.;26|CDS1|31|+|A;50|CDS2|70|+|A>five_prime_UTR1|CDS1|CDS2"
    info = rb.refine_info(g, s, 3)
    assert info["gsf"] == g and info["reverted_genes"] == 1 and info["utr_overlap_genes"] == 1


# ---- r5 (code review 2026-11-10: findings 1-4) ----
import pytest


@pytest.mark.parametrize("g", [
    "10|CDS1|20|.|A>CDS1",                    # strand not + or -  (r4: KeyError)
    "x|CDS1|20|+|A>CDS1",                     # non-integer start  (r4: feature silently dropped)
    "1²|CDS1|20|+|A>CDS1",               # non-ASCII digit    (r4: ValueError from int, untyped)
    "10|CDS1|20|+|A;40|CDS1|60|+|B>CDS1",     # duplicate feature name (r4: second one overwrites the first)
    "10|CDS1|20>CDS1",                        # fewer than 4 fields (r4: feature silently dropped)
])
def test_malformed_gsf_raises_gsf_error(g):
    with pytest.raises(rb.GSFError):
        rb.refine(g, "C" * 100, 5)


def test_mixed_strand_plan_leaves_gene_unchanged_and_is_counted():
    # CDS1 + and CDS2 - in one plan; motifs nearby would otherwise move both boundaries
    s = seq_with(100, [(8, "ATG"), (30, "GT"), (46, "CT"), (66, "TTA")])
    g = "10|CDS1|31|+|A;48|CDS2|68|-|A>CDS1|CDS2"
    info = rb.refine_info(g, s, 5)
    assert info["gsf"] == g and info["mixed_strand_genes"] == 1 and info["reverted_genes"] == 0


def test_terminal_containment_checked_in_every_plan():
    # CDS2 is internal in plan 1 (acceptor/donor, needs 0 bp) but last in plan 2 (holds the stop, needs >= 3 bp).
    # Snapping with plan-1 roles gives [52,54) = 2 bp -> plan 2's stop cannot fit -> the whole gene reverts.
    s = seq_with(120, [(10, "ATG"), (30, "GT"), (50, "AG"), (54, "GT"), (76, "AG"), (97, "TAA")])
    g = "10|CDS1|30|+|A;50|CDS2|60|+|A;80|CDS3|100|+|A>CDS1|CDS2|CDS3;CDS1|CDS2"
    info = rb.refine_info(g, s, 10)
    assert info["gsf"] == g and info["reverted_genes"] == 1 and info["role_conflicts"] == 1


def test_refine_info_reports_zero_mixed_strand_on_ordinary_gene():
    s = seq_with(100, [(10, "ATG"), (37, "TAA")])
    assert rb.refine_info("11|CDS1|39|+|A>CDS1", s, 3)["mixed_strand_genes"] == 0


# ---- r5 round 2 (Codex 2026-11-12 REVISE) ----
import sys


@pytest.mark.skipif(not hasattr(sys, "get_int_max_str_digits"), reason="no int string-length limit in this Python")
def test_overlong_coordinate_raises_gsf_error():
    g = "0" * (sys.get_int_max_str_digits() + 10) + "|CDS1|9|+|A>CDS1"
    with pytest.raises(rb.GSFError):
        rb.refine(g, "C" * 20, 3)


def test_empty_sentinel_passes_through_as_in_r4():
    assert rb.refine("<empty>", "ACGT", 5) == "<empty>"
    assert rb.parse_gsf("<empty>") == [] and rb.check_gsf("<empty>")


# ---- r5 round 3 (Codex 2026-11-12 round 2 REVISE) ----
def test_mixed_strand_gene_still_reports_utr_overlap():
    g = "0|CDS1|10|+|A;20|CDS2|30|-|A;0|UTR1|5|+|A>CDS1|CDS2"
    info = rb.refine_info(g, "A" * 40, 0)
    assert info["gsf"] == g and info["mixed_strand_genes"] == 1 and info["utr_overlap_genes"] == 1


# ---- r5 round 4 (Codex 2026-11-12 round 3 REVISE) ----
def test_mixed_strand_gene_still_reports_role_conflicts():
    info = rb.refine_info("0|CDS1|10|+|A;20|CDS2|30|-|A>CDS1|CDS2;CDS1", "A" * 40, 0)
    assert info["mixed_strand_genes"] == 1 and info["role_conflicts"] == 1
