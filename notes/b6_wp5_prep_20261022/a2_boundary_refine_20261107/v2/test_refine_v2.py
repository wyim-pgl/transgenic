"""Tests for refine_v2.py (rule family v2, DESIGN_BOUNDARY_REFINE_V2_20261116.md draft 3).
Run: python -m pytest -q test_refine_v2.py"""
import importlib.util, pathlib
import pytest

HERE = pathlib.Path(__file__).parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


v2 = _load("refine_v2")
rb = v2.rb
COMP = str.maketrans("ACGTN", "TGCAN")

#           0123456789012345678901234567890123456789
TWO_EXON = "CCCCATGAAACCCGTAAGTTTTTCAGGGGAAATAACCCC"
# true: CDS1 [4,13) ATGAAACCC, intron GT@13 .. AG@24-25, CDS2 [26,35) GGGAAATAA; decoy donor GT@17
TRUE = "4|CDS1|13|+|A;26|CDS2|35|+|A>CDS1|CDS2"


def rc_gene(g, L):
    """Mirror a single-plan + gene onto the - strand of the reverse-complemented window."""
    ft, pl = g.split(">")
    out = []
    for f in ft.split(";"):
        q = f.split("|")
        out.append("|".join([str(L - int(q[2])), q[1], str(L - int(q[0])), "-"] + q[4:]))
    return ";".join(out) + ">" + pl


def rc(s):
    return s.translate(COMP)[::-1]


def test_orf_chain_prefers_frame_consistent_donor_over_nearer_decoy():
    g = "5|CDS1|16|+|A;24|CDS2|36|+|A>CDS1|CDS2"      # donor 16: decoy GT@17 is nearer than the true GT@13
    assert rb.refine(g, TWO_EXON, 5) == "4|CDS1|17|+|A;26|CDS2|35|+|A>CDS1|CDS2"   # v1: nearest motif, frame broken
    t, info = v2.refine_gene_v2(g, TWO_EXON, K=5)
    assert t == TRUE and info["status"] == "orf"


def test_minus_strand_gene_is_the_mirror_image():
    L = len(TWO_EXON)
    g = rc_gene("5|CDS1|16|+|A;24|CDS2|36|+|A>CDS1|CDS2", L)
    t, info = v2.refine_gene_v2(g, rc(TWO_EXON), K=5)
    assert t == rc_gene(TRUE, L) and info["status"] == "orf"


def test_no_orf_chain_takes_registered_v1_k15_output():
    s = TWO_EXON.replace("GGGAAATAA", "GGGAAATCA")       # no stop codon anywhere near the last CDS end
    g = "12|CDS1|16|+|A;24|CDS2|36|+|A>CDS1|CDS2"         # start is 8 bp off: v1 reaches it at k = 15, not at k = 5
    t, info = v2.refine_gene_v2(g, s, K=5)
    assert rb.refine(g, s, 15) != rb.refine(g, s, 5)
    assert t == rb.refine(g, s, 15) and info["status"] == "v1_fallback" and info["lock_fail"] == 0


def test_chain_without_an_atg_start_is_not_an_orf():
    s = TWO_EXON.replace("ATGAAACCC", "CTGAAACCC")       # no ATG near the start: the no-hit candidate is the prediction
    t, info = v2.refine_gene_v2("4|CDS1|13|+|A;26|CDS2|35|+|A>CDS1|CDS2", s, K=5)
    assert info["status"] == "v1_fallback"


def test_stop_codon_must_lie_inside_the_last_cds():
    s = "ATGAAATA" + "GTCCAG" + "A"                      # ATG AAA TA|A : the stop codon would span the exon join
    assert v2.best_chain(s, [(0, 8), (14, 15)], [([0], [8]), ([14], [15])]) is None


def test_locked_coordinate_outside_the_later_plans_candidates_fails_even_if_it_forms_an_orf():
    #    CDS1 [0,6)  intron (AG@10-11, not at 12-13)  CDS2 [14,20)  intron  CDS3 [28,34)
    s = "ATGAAA" + "GTCCAGTT" + "ATGCCC" + "GTCCCCAG" + "GGGTAA"
    g = "0|CDS1|6|+|A;14|CDS2|20|+|A;28|CDS3|34|+|A>CDS2|CDS3;CDS1|CDS2|CDS3"
    # plan 1 fixes CDS2 at [14,20) (start role). In plan 2 CDS2's start is an acceptor: its only candidate within
    # +-2 of 14 is 12 (after AG@10-11), so the locked 14 is not allowed although CDS1+CDS2+CDS3 is an ORF.
    assert v2.candidates(s, 14, "acceptor", 2) == [12]
    assert v2.best_chain(s, [(0, 6), (14, 20), (28, 34)], [([0], [6]), ([14], [20]), ([28], [34])]) is not None
    t, info = v2.refine_gene_v2(g, s, K=2)
    assert info["status"] == "v1_fallback" and info["lock_fail"] == 1


def test_start_codon_must_lie_inside_the_first_cds():
    # Codex round-1 example: [0,2) + [6,13) concatenates to ATGAAATAA but the genomic ATG leaves the first CDS
    s = "ATGTAGGAAATAA"
    assert v2.best_chain(s, [(0, 2), (6, 13)], [([0], [2]), ([6], [13])]) is None
    assert v2.best_chain(s, [(0, 3), (7, 13)], [([0], [3]), ([7], [13])]) == [(0, 3), (7, 13)]   # ATG + AAATAA


def test_overlapping_cds_are_not_a_chain():
    # [0,6) + [3,9) would read ATG AAA AAA TAA, but the second CDS starts inside the first
    assert v2.best_chain("ATGAAATAA", [(0, 6), (3, 9)], [([0], [6]), ([3], [9])]) is None
    assert v2.best_chain("ATGAAATAA", [(0, 6), (6, 9)], [([0], [6]), ([6], [9])]) == [(0, 6), (6, 9)]   # touching is allowed (as r5)


def test_single_cds_plan_needs_six_bases():
    assert v2.best_chain("ATGTAA", [(0, 6)], [([0], [6])]) == [(0, 6)]
    assert v2.best_chain("ATGA", [(0, 3)], [([0], [3])]) is None


def test_in_frame_stop_across_an_exon_join_is_rejected():
    # CDS1 ATGAAAT + CDS2 AAGGGTAA -> ATG AAA TAA GGG TAA : stop codon spans the join
    s = "ATGAAAT" + "GTCCAG" + "AAGGGTAA"
    assert v2.best_chain(s, [(0, 7), (13, 21)], [([0], [7]), ([13], [21])]) is None


def test_codon_with_non_acgt_base_is_not_a_stop():
    s = "ATGTNAAAATAA"
    assert v2.best_chain(s, [(0, 12)], [([0], [12])]) == [(0, 12)]


#          012345678901234567
TIE_SEQ = "CCCATGAAAATGAAATAACCC"      # ATG@3 and ATG@9, both in frame with TAA ending at 18


def test_tie_takes_smallest_genomic_tuple_plus_strand():
    t, _ = v2.refine_gene_v2("6|CDS1|18|+|A>CDS1", TIE_SEQ, K=3)
    assert t == "3|CDS1|18|+|A>CDS1"                     # both starts are 3 bp away; genomic a = 3 < 9


def test_tie_uses_the_genomic_frame_on_the_minus_strand():
    L = len(TIE_SEQ)
    t, _ = v2.refine_gene_v2(rc_gene("6|CDS1|18|+|A>CDS1", L), rc(TIE_SEQ), K=3)
    # genomic tuples (a, b): (L-18, L-9) < (L-18, L-3) -> the SHORTER ORF, unlike the + strand case
    assert t == f"{L - 18}|CDS1|{L - 9}|-|A>CDS1"


def test_score_hook_overrides_displacement_when_lambda_is_zero():
    score = lambda seq, pos, role: 5.0 if (role, pos) == ("start", 9) else 0.0
    t, _ = v2.refine_gene_v2("5|CDS1|18|+|A>CDS1", TIE_SEQ, K=4, score=score, lam=0.0)
    assert t == "9|CDS1|18|+|A>CDS1"
    t, _ = v2.refine_gene_v2("5|CDS1|18|+|A>CDS1", TIE_SEQ, K=4)   # default: minimal displacement
    assert t == "3|CDS1|18|+|A>CDS1"


def test_locked_feature_must_satisfy_the_later_plans_role():
    # plan 2 lists CDS1 alone: its end is a stop there, but plan 1 fixed it at the donor site (no stop codon)
    g = "5|CDS1|16|+|A;24|CDS2|36|+|A>CDS1|CDS2;CDS1"
    t, info = v2.refine_gene_v2(g, TWO_EXON, K=5)
    assert info["status"] == "v1_fallback" and info["lock_fail"] == 1
    assert t == rb.refine(g, TWO_EXON, 15)


def test_candidates_are_clipped_to_the_window_and_fall_back_to_the_prediction():
    assert v2.candidates("ATGCCC", 1, "start", 50) == [0]
    assert v2.candidates("CCCCCC", 2, "start", 50) == [2]


def test_utr_ends_follow_their_cds_boundary():
    g = "0|five_prime_UTR1|5|+|.;5|CDS1|16|+|A;24|CDS2|36|+|A;36|three_prime_UTR1|39|+|.>five_prime_UTR1|CDS1|CDS2|three_prime_UTR1"
    t, info = v2.refine_gene_v2(g, TWO_EXON, K=5)
    assert t == ("0|five_prime_UTR1|4|+|.;4|CDS1|13|+|A;26|CDS2|35|+|A;35|three_prime_UTR1|39|+|."
                 ">five_prime_UTR1|CDS1|CDS2|three_prime_UTR1")
    assert info["utr_overlap_within_returned"] == 0 and info["utr_revert"] == 0


def test_utr_rule_applies_to_v1_fallback_genes_too():
    s = TWO_EXON.replace("GGGAAATAA", "GGGAAATCA")
    g = "0|five_prime_UTR1|5|+|.;5|CDS1|12|+|A;24|CDS2|34|+|A>five_prime_UTR1|CDS1|CDS2"
    t, info = v2.refine_gene_v2(g, s, K=5)
    assert info["status"] == "v1_fallback"
    assert t.startswith("0|five_prime_UTR1|4|+|.;4|CDS1|13|+|A")


def test_utr_end_with_two_different_targets_reverts_the_gene():
    feats = {"U": (0, 10, "+"), "C1": (10, 20, "+"), "C2": (10, 30, "+")}
    new = {"U": (0, 10, "+"), "C1": (8, 20, "+"), "C2": (12, 30, "+")}
    plans = [["U", "C1"], ["U", "C2"]]
    assert v2.apply_utr(feats, new, plans, cds={"C1", "C2"}) == (None, "utr_ambiguous")


def test_utr_made_empty_reverts_the_gene():
    feats = {"U": (4, 6, "+"), "C1": (6, 20, "+")}
    new = {"U": (4, 6, "+"), "C1": (4, 20, "+")}
    assert v2.apply_utr(feats, new, [["U", "C1"]], cds={"C1"}) == (None, "utr_revert")


def test_new_within_plan_overlap_reverts_but_a_preexisting_one_does_not():
    feats = {"U": (0, 8, "+"), "C1": (10, 20, "+")}          # not linked (8 != 10); refinement makes them overlap
    new = {"U": (0, 8, "+"), "C1": (6, 20, "+")}
    assert v2.apply_utr(feats, new, [["U", "C1"]], cds={"C1"}) == (None, "utr_revert")
    feats = {"U": (0, 12, "+"), "C1": (10, 20, "+")}         # overlapped already in the original
    new = {"U": (0, 12, "+"), "C1": (9, 20, "+")}
    out, st = v2.apply_utr(feats, new, [["U", "C1"]], cds={"C1"})
    assert st == "ok" and out == new


def test_unchanged_cases_pass_through():
    assert v2.refine_gene_v2("<empty>", TWO_EXON, K=5)[0] == "<empty>"
    g = "5|CDS1|16|+|A;24|CDS2|36|+|A"                      # no plan
    assert v2.refine_gene_v2(g, TWO_EXON, K=5) [0] == g
    g = "5|CDS1|16|+|A;24|CDS2|36|-|A>CDS1|CDS2"            # mixed strand
    t, info = v2.refine_gene_v2(g, TWO_EXON, K=5)
    assert t == g and info["status"] == "unchanged" and info["mixed_strand"] == 1


def test_malformed_gsf_raises():
    with pytest.raises(rb.GSFError):
        v2.refine_gene_v2("5|CDS1|x|+|A>CDS1", TWO_EXON, K=5)


def test_phase_mismatch_is_reported_for_original_and_returned():
    # original CDS1 is 11 bp -> implied phase of CDS2 is B; returned CDS1 is 9 bp -> implied A. Phases are never rewritten
    g = "5|CDS1|16|+|A;24|CDS2|36|+|B>CDS1|CDS2"
    t, info = v2.refine_gene_v2(g, TWO_EXON, K=5)
    assert t == "4|CDS1|13|+|A;26|CDS2|35|+|B>CDS1|CDS2"
    assert info["phase_mismatch_original"] == 0 and info["phase_mismatch_returned"] == 1
    g = "5|CDS1|16|+|A;24|CDS2|36|+|A>CDS1|CDS2"
    _, info = v2.refine_gene_v2(g, TWO_EXON, K=5)
    assert info["phase_mismatch_original"] == 1 and info["phase_mismatch_returned"] == 0


def test_refine_info_v2_totals_over_genes():
    g = "5|CDS1|16|+|A;24|CDS2|36|+|A>CDS1|CDS2"
    r = v2.refine_info_v2(g + "<gene>" + "5|CDS1|16|+|A;24|CDS2|36|-|A>CDS1|CDS2", TWO_EXON.lower(), K=5)
    assert r["genes"] == 2 and r["orf"] == 1 and r["unchanged"] == 1 and r["mixed_strand_genes"] == 1
    assert r["gsf"].startswith(TRUE + "<gene>")
    assert v2.refine_info_v2("", TWO_EXON, K=5)["gsf"] == ""


# ---- Codex implementation review round 1 ----

def test_cds_listed_twice_in_a_plan_is_not_an_orf():
    g = "0|CDS1|12|+|A>CDS1|CDS1"
    t, info = v2.refine_gene_v2(g, "ATGGTCCAGTAA", K=12)
    assert t == g and info["status"] == "v1_fallback"


def test_new_within_plan_overlap_reverts_even_across_strands():
    g = "0|five_prime_UTR1|5|-|.;6|CDS1|12|+|A>five_prime_UTR1|CDS1"
    t, info = v2.refine_gene_v2(g, "CCCATGAAATAA", K=3)
    assert t == g and info["utr_revert"] == 1 and info["utr_overlap_within_returned"] == 0


def test_plan_without_cds_is_exempt_from_the_orf_requirement():
    g = "1|CDS1|10|+|A;10|three_prime_UTR1|11|+|.>CDS1;three_prime_UTR1"
    t, info = v2.refine_gene_v2(g, "ATGCATGTAAC", K=3)
    assert info["status"] == "orf" and t == "4|CDS1|10|+|A;10|three_prime_UTR1|11|+|.>CDS1;three_prime_UTR1"
    g = "1|CDS1|10|+|A;10|three_prime_UTR1|11|+|.>three_prime_UTR1"     # no plan lists a CDS
    t, info = v2.refine_gene_v2(g, "ATGCATGTAAC", K=3)
    assert t == g and info["status"] == "unchanged"


def test_gene_counters_skip_the_empty_sentinel_and_count_planless_genes():
    assert v2.refine_info_v2("<empty>", "ATGTAA", K=0)["genes"] == 0
    r = v2.refine_info_v2("0|CDS1|6|+|A", "ATGTAA", K=0)
    assert r["genes"] == 1 and r["unchanged"] == 1


def test_shared_cds_with_the_same_role_in_two_plans_stays_locked_and_succeeds():
    g = "5|CDS1|16|+|A;24|CDS2|36|+|A>CDS1|CDS2;CDS1|CDS2"
    t, info = v2.refine_gene_v2(g, TWO_EXON, K=5)
    assert t == TRUE + ";CDS1|CDS2" and info["status"] == "orf" and info["lock_fail"] == 0


def test_plans_on_opposite_strands_are_each_searched_in_their_own_orientation():
    L0 = len(TWO_EXON); s = TWO_EXON + rc(TWO_EXON)
    shift = lambda g: ";".join("|".join([str(int(q[0]) + L0), q[1].replace("CDS1", "CDS3").replace("CDS2", "CDS4"),
                                         str(int(q[2]) + L0)] + q[3:])
                               for q in (f.split("|") for f in g.split(">")[0].split(";")))
    pred_m = shift(rc_gene("5|CDS1|16|+|A;24|CDS2|36|+|A>CDS1|CDS2", L0))
    true_m = shift(rc_gene(TRUE, L0))
    g = "5|CDS1|16|+|A;24|CDS2|36|+|A;" + pred_m + ">CDS1|CDS2;CDS3|CDS4"
    t, info = v2.refine_gene_v2(g, s, K=5)
    assert info["status"] == "orf" and t == TRUE.split(">")[0] + ";" + true_m + ">CDS1|CDS2;CDS3|CDS4"


def test_codon_spanning_an_exon_join_is_read_in_frame():
    s = "ATGAAAC" + "GTCCAG" + "CCTAA"                   # ATG AAA C|CC TAA
    assert v2.best_chain(s, [(0, 7), (13, 18)], [([0], [7]), ([13], [18])]) == [(0, 7), (13, 18)]


def test_gc_donor_is_a_candidate():
    s = "ATGAAA" + "GCCCCCAG" + "GGGTAA"
    g = "0|CDS1|6|+|A;14|CDS2|20|+|A>CDS1|CDS2"
    t, info = v2.refine_gene_v2(g, s, K=2)
    assert t == g and info["status"] == "orf"


def test_utr_ends_follow_on_the_minus_strand():
    L = len(TWO_EXON)
    g = "0|five_prime_UTR1|5|+|.;5|CDS1|16|+|A;24|CDS2|36|+|A;36|three_prime_UTR1|39|+|.>five_prime_UTR1|CDS1|CDS2|three_prime_UTR1"
    want = ("0|five_prime_UTR1|4|+|.;4|CDS1|13|+|A;26|CDS2|35|+|A;35|three_prime_UTR1|39|+|."
            ">five_prime_UTR1|CDS1|CDS2|three_prime_UTR1")
    t, info = v2.refine_gene_v2(rc_gene(g, L), rc(TWO_EXON), K=5)
    assert t == rc_gene(want, L) and info["utr_revert"] == 0


def test_lock_fail_is_counted_when_the_failing_plan_repeats_a_locked_cds():
    g = "0|CDS1|6|+|A>CDS1;CDS1|CDS1"
    t, info = v2.refine_gene_v2(g, "ATGTAA", K=0)
    assert info["status"] == "v1_fallback" and info["lock_fail"] == 1
