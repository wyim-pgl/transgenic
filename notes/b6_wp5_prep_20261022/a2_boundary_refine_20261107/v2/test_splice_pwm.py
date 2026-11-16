"""Tests for splice_pwm.py (rule family v2s scorer). Run: python -m pytest -q test_splice_pwm.py"""
import importlib.util, json, math, pathlib, random
import pytest

HERE = pathlib.Path(__file__).parent
spec = importlib.util.spec_from_file_location("sp", HERE / "splice_pwm.py")
sp = importlib.util.module_from_spec(spec); spec.loader.exec_module(sp)

BG = {"A": 0.3, "C": 0.2, "G": 0.2, "T": 0.3}
COMP = str.maketrans("ACGTN", "TGCAN")


def rc(s):
    return s.translate(COMP)[::-1]


def toy_params():
    return sp.fit(*toy_inputs())       # donor: one context with a missing base ('-'); acceptor: one with 'N'


def test_fit_counts_skip_missing_bases_and_use_pseudocount_one():
    p = toy_params()
    d = p["donor"]
    assert d["length"] == 9 and d["exonic"] == 3
    assert d["n"][3] == 8 and d["n"][0] == 9                    # position 3 has one '-' -> omitted
    assert d["counts"][3]["G"] == 8
    want = math.log2((8 + 1) / (8 + 4) / BG["G"])
    assert d["logodds"][3]["G"] == pytest.approx(want)
    assert d["logodds"][3]["A"] == pytest.approx(math.log2((0 + 1) / (8 + 4) / BG["A"]))
    a = p["acceptor"]
    assert a["length"] == 23 and a["intronic"] == 20 and a["n"][0] == 4    # 'N' omitted


def test_fit_rejects_wrong_context_length():
    with pytest.raises(ValueError):
        sp.fit(["CAGGTAAG"], ["T" * 23], BG)
    with pytest.raises(ValueError):
        sp.fit(["CAGGTAAGT"], ["T" * 22], BG)


def test_donor_score_is_sum_of_logodds_over_window():
    p = toy_params()
    s = "TTTT" + "CAGGTAAGT" + "TTTT"
    pos = 4 + 3                                             # boundary = first intronic base
    want = sum(p["donor"]["logodds"][j]["CAGGTAAGT"[j]] for j in range(9))
    assert sp.score(p, s, pos, "donor") == pytest.approx(want)


def test_acceptor_score_reads_20_intronic_and_3_exonic():
    p = toy_params()
    ctx = "T" * 15 + "TTCAGGTA"
    s = "GG" + ctx + "GG"
    pos = 2 + 20
    want = sum(p["acceptor"]["logodds"][j][ctx[j]] for j in range(23))
    assert sp.score(p, s, pos, "acceptor") == pytest.approx(want)


def test_truncated_context_scores_only_bases_inside_the_sequence():
    p = toy_params()
    s = "GGTAAGTCC"                                          # donor at pos 1: positions -2, -1 fall outside
    want = sum(p["donor"]["logodds"][j][s[1 + j - 3]] for j in range(2, 9))
    assert sp.score(p, s, 1, "donor") == pytest.approx(want)
    s2 = "T" * 10 + "CAGGTA"                                 # right edge: positions beyond len(s2) are missing
    want2 = sum(p["donor"]["logodds"][j][s2[13 + j - 3]] for j in range(0, 6))
    assert sp.score(p, s2, 13, "donor") == pytest.approx(want2)


def test_non_acgt_base_contributes_zero():
    p = toy_params()
    s = "TTTTCAGGTAAGTTTTT"
    full = sp.score(p, s, 7, "donor")
    sN = s[:9] + "N" + s[10:]                                 # position j = 9 - 4 = 5 of the donor window
    assert sp.score(p, sN, 7, "donor") == pytest.approx(full - p["donor"]["logodds"][5][s[9]])
    assert sp.score(p, "NNNNNNNNNNNNNNNN", 7, "donor") == 0.0
    assert sp.score(p, "", 0, "acceptor") == 0.0


def test_start_and_stop_score_zero_and_unknown_role_raises():
    p = toy_params()
    s = "ATGCAGGTAAGT"
    assert sp.score(p, s, 0, "start") == 0.0
    assert sp.score(p, s, 3, "stop") == 0.0
    with pytest.raises(ValueError):
        sp.score(p, s, 3, "exon")


def test_window_frame_minus_strand_equals_oriented_reverse_complement():
    p = toy_params()
    rnd = random.Random(7)
    s = "".join(rnd.choice("ACGT") for _ in range(80))
    L = len(s)
    for x in (0, 1, 5, 30, 79, 80):
        for role in ("donor", "acceptor"):
            assert sp.score_window(p, s, x, "-", role) == pytest.approx(sp.score(p, rc(s), L - x, role))
            assert sp.score_window(p, s, x, "+", role) == pytest.approx(sp.score(p, s, x, role))


def test_param_file_roundtrip_is_deterministic_and_sha_checked(tmp_path):
    p = toy_params()
    f1, f2 = tmp_path / "a.json", tmp_path / "b.json"
    h1 = sp.save_params(p, f1); h2 = sp.save_params(sp.fit(*toy_inputs()), f2)
    assert h1 == h2 and f1.read_bytes() == f2.read_bytes()
    q = sp.load_params(f1, expected_sha256=h1)
    assert q == json.loads(f1.read_text())
    with pytest.raises(ValueError):
        sp.load_params(f1, expected_sha256="0" * 64)


def toy_inputs():
    donors = ["CAGGTAAGT"] * 6 + ["AAGGTGAGT"] * 2 + ["CAG-TAAGT"]
    acceptors = [("T" * 15 + "TTCAGGTA")] * 4 + [("N" + "T" * 14 + "TGCAGGCA")]
    return donors, acceptors, BG


# ---- real parameters fitted from the corpus junction table (skipped only if the fitted file is absent) ----
REAL = [f for f in [HERE / "pwm_params_cds.json"] if f.exists()]      # scope B (design amendment 1)


@pytest.mark.skipif(not REAL, reason="no fitted pwm_params*.json next to the tests")
@pytest.mark.parametrize("path", REAL, ids=[r.name for r in REAL])
def test_real_consensus_beats_random_contexts(path):
    p = sp.load_params(path)
    rnd = random.Random(20261116)
    flank = lambda n: "".join(rnd.choice("ACGT") for _ in range(n))
    cons_d = "CAG" + "GTAAGT"
    cons_a = "TTTTTTTTTTTTTTTTGCAG" + "GTT"              # pyrimidine tract + YAG | exon
    sd = sp.score(p, cons_d, 3, "donor")
    sa = sp.score(p, cons_a, 20, "acceptor")
    rd = [sp.score(p, flank(9), 3, "donor") for _ in range(2000)]
    ra = [sp.score(p, flank(23), 20, "acceptor") for _ in range(2000)]
    assert sd > max(rd) and sa > max(ra)
    assert sd > 0 and sa > 0
    # the canonical dinucleotides carry the information: GT at donor 3-4, AG at acceptor 18-19
    assert max(p["donor"]["logodds"][3], key=p["donor"]["logodds"][3].get) == "G"
    assert max(p["donor"]["logodds"][4], key=p["donor"]["logodds"][4].get) == "T"
    assert max(p["acceptor"]["logodds"][18], key=p["acceptor"]["logodds"][18].get) == "A"
    assert max(p["acceptor"]["logodds"][19], key=p["acceptor"]["logodds"][19].get) == "G"


# ================================ Phase 2: pwm fallback, hooks ================================
spec_rb = importlib.util.spec_from_file_location("rb_t", HERE / "refine_boundaries.py")
rb = importlib.util.module_from_spec(spec_rb); spec_rb.loader.exec_module(rb)
spec_v2 = importlib.util.spec_from_file_location("v2_t", HERE / "refine_v2.py")
v2 = importlib.util.module_from_spec(spec_v2); spec_v2.loader.exec_module(v2)


def seq_with(n, marks, fill="C"):
    s = [fill] * n
    for pos, motif in marks:
        s[pos:pos + len(motif)] = list(motif)
    return "".join(s)


def zero_params():
    p = toy_params()
    for role in ("donor", "acceptor"):
        p[role]["logodds"] = [{b: 0.0 for b in "ACGT"} for _ in p[role]["logodds"]]
    return p


def mirror_gene(g, L):
    """+ gene text -> the same gene on the reverse complement (coordinates [a,b) -> [L-b, L-a), strand '-')."""
    ftxt, _, ptxt = g.partition(">")
    out = []
    for f in ftxt.split(";"):
        q = f.split("|")
        a, b = int(q[0]), int(q[2])
        out.append("|".join([str(L - b), q[1], str(L - a), "-" if q[3] == "+" else "+"] + q[4:]))
    return ";".join(out) + ">" + ptxt


R5_CASES = [
    # (seq marks, gene): both strands, ties, no-candidate, revert by overlap, multi-plan
    ([(10, "ATG"), (30, "GT"), (48, "AG"), (67, "TAA")], "12|CDS1|28|+|A;52|CDS2|68|+|A>CDS1|CDS2"),
    ([(67, "CAT"), (48, "AC"), (30, "CT"), (10, "TTA")], "53|CDS1|68|-|A;12|CDS2|27|-|A>CDS1|CDS2"),
    ([(8, "ATG"), (12, "ATG"), (37, "TAA")], "10|CDS1|40|+|A>CDS1"),
    ([(10, "ATG")], "12|CDS1|40|+|A>CDS1"),
    ([(10, "ATG"), (40, "GT"), (36, "AG"), (67, "TAA")], "10|CDS1|30|+|A;45|CDS2|70|+|A>CDS1|CDS2"),
    ([(10, "ATG"), (30, "GT"), (48, "AG"), (67, "TAA"), (85, "TGA")],
     "5|five_prime_UTR1|12|+|.;12|CDS1|28|+|A;52|CDS2|68|+|A;80|CDS3|88|+|A>five_prime_UTR1|CDS1|CDS2;CDS1|CDS3"),
]


@pytest.mark.parametrize("lam", [0, 0.05, 0.1, 0.2, 0.5])
@pytest.mark.parametrize("case", range(len(R5_CASES)))
def test_pwm_fallback_with_zero_scores_is_r5_at_k15(case, lam):
    marks, g = R5_CASES[case]
    s = seq_with(100, marks)
    assert sp.refine_gene_pwm(g, s, zero_params(), lam)[0] == rb.refine_gene(g, s, 15)[0]


def strong_vs_near_donor():
    """+ gene: CDS1 [10, 33) predicted; donor GT at 34 in a poor context (d = 1), GT at 39 in the consensus CAG|GTAAGT
    (d = 6). Acceptor AG at 60, stop TAA at 77."""
    marks = [(10, "ATG"), (34, "GTCC"), (36, "CAG"), (39, "GTAAGT"), (60 - 20, "T" * 16 + "GCAG"), (77, "TAA")]
    s = seq_with(120, marks, fill="C")
    return s, "10|CDS1|33|+|A;60|CDS2|80|+|A>CDS1|CDS2"


def test_pwm_fallback_prefers_strong_site_when_lambda_small_and_nearest_when_large():
    p = sp.load_params(HERE / "pwm_params_cds.json")
    s, g = strong_vs_near_donor()
    gap = sp.score(p, s, 39, "donor") - sp.score(p, s, 34, "donor")
    assert gap > 0
    small, large = gap / 10, gap                         # displacement difference 6 - 1 = 5
    assert sp.refine_gene_pwm(g, s, p, small)[0].startswith("10|CDS1|39|+|A;")
    assert sp.refine_gene_pwm(g, s, p, large)[0].startswith("10|CDS1|34|+|A;")


def test_pwm_fallback_minus_strand_is_the_mirror_image():
    p = sp.load_params(HERE / "pwm_params_cds.json")
    s, g = strong_vs_near_donor()
    L = len(s)
    for lam in (0.0, 0.05, 0.5, 5.0):
        out = sp.refine_gene_pwm(g, s, p, lam)[0]
        out_m = sp.refine_gene_pwm(mirror_gene(g, L), rc(s), p, lam)[0]
        assert out_m == mirror_gene(out, L)


def test_pwm_fallback_reverts_gene_when_moves_break_the_chain():
    # donor of CDS1 moves to a GT at >= 40; acceptor of CDS2 has no AG within +-15 and stays 36 -> overlap -> revert
    s = seq_with(100, [(10, "ATG"), (37, "CAT"), (40, "GTACGT"), (67, "TAA")])
    assert "AG" not in s
    g = "10|CDS1|30|+|A;36|CDS2|70|+|A>CDS1|CDS2"
    p = sp.load_params(HERE / "pwm_params_cds.json")
    assert sp.refine_gene_pwm(g, s, p, 0.0)[0] == g


def test_pwm_fallback_leaves_mixed_strand_gene_unchanged():
    s = seq_with(100, [(10, "ATG"), (67, "TAA")])
    g = "12|CDS1|30|+|A;50|CDS2|68|-|A>CDS1|CDS2"
    assert sp.refine_gene_pwm(g, s, toy_params(), 0.1)[0] == g


def write_rule(tmp_path, status, lam=None, fallback=None):
    p = toy_params()
    p["selection"] = {"status": status, "lam": lam, "fallback": fallback}
    f = tmp_path / "rule.json"
    sp.save_params(p, f)
    return f


def test_load_hooks_unsuccessful_selection_is_v2_unchanged(tmp_path):
    assert sp.load_hooks(write_rule(tmp_path, "unsuccessful")) == {}


def test_load_hooks_v1_fallback_gives_score_and_lambda_only(tmp_path):
    h = sp.load_hooks(write_rule(tmp_path, "selected", 0.1, "v1"))
    assert set(h) == {"score", "lam"} and h["lam"] == 0.1
    assert h["score"]("ATGCAGGTAAGT", 0, "start") == 0.0
    assert h["score"]("CAGGTAAGT", 3, "donor") == pytest.approx(sp.score(toy_params(), "CAGGTAAGT", 3, "donor"))


def test_load_hooks_pwm_fallback_and_integration_with_refine_v2(tmp_path):
    h = sp.load_hooks(write_rule(tmp_path, "selected", 0.2, "pwm"))
    assert set(h) == {"score", "lam", "fallback"}
    marks, g = R5_CASES[0]
    s = seq_with(100, marks)
    assert h["fallback"](g, s) == sp.refine_gene_pwm(g, s, toy_params(), 0.2)[0]
    out = v2.refine_info_v2(g, s, 50, **h)
    assert out["genes"] == 1 and out["gsf"]


def test_load_hooks_rejects_missing_or_bad_selection(tmp_path):
    f = tmp_path / "nosel.json"
    sp.save_params(toy_params(), f)
    with pytest.raises(ValueError):
        sp.load_hooks(f)
    with pytest.raises(ValueError):
        sp.load_hooks(write_rule(tmp_path, "selected", 0.1, "other"))
    with pytest.raises(ValueError):
        sp.load_hooks(write_rule(tmp_path, "selected", None, "v1"))


# ================================ rule-file validation (Codex review of d2784a1a) ================================
def write_raw(tmp_path, p, name="raw.json"):
    f = tmp_path / name
    f.write_text(json.dumps(p))                 # raw writer: bypasses save_params so invalid values (NaN) are possible
    return f


def rule_dict(lam=0.1, fallback="v1"):
    p = toy_params()
    p["selection"] = {"status": "selected", "lam": lam, "fallback": fallback}
    return p


@pytest.mark.parametrize("lam", [0.3, float("nan"), float("inf"), -0.05, True, False, "0.1", None, [0.1]])
def test_load_hooks_rejects_lambda_outside_the_design_grid(tmp_path, lam):
    with pytest.raises(ValueError):
        sp.load_hooks(write_raw(tmp_path, rule_dict(lam=lam)))


@pytest.mark.parametrize("lam", [0, 0.05, 0.1, 0.2, 0.5, 0.0])
def test_load_hooks_accepts_every_design_grid_lambda(tmp_path, lam):
    assert sp.load_hooks(write_raw(tmp_path, rule_dict(lam=lam)))["lam"] == lam


@pytest.mark.parametrize("fb", ["V1", "pwm ", None, 1, "both"])
def test_load_hooks_rejects_fallback_other_than_v1_or_pwm(tmp_path, fb):
    with pytest.raises(ValueError):
        sp.load_hooks(write_raw(tmp_path, rule_dict(fallback=fb)))


def _broken(mutate):
    p = rule_dict()
    mutate(p)
    return p


GEOMETRY_BREAKS = {
    "donor_length_0": lambda p: p["donor"].update(length=0),
    "donor_length_float": lambda p: p["donor"].update(length=9.0),          # Codex round 2: equal-valued floats
    "donor_offset_float": lambda p: p["donor"].update(offset=3.0),
    "acceptor_length_float": lambda p: p["acceptor"].update(length=23.0),
    "acceptor_offset_float": lambda p: p["acceptor"].update(offset=20.0),
    "donor_exonic_4": lambda p: p["donor"].update(exonic=4),
    "donor_intronic_5": lambda p: p["donor"].update(intronic=5),
    "donor_offset_2": lambda p: p["donor"].update(offset=2),
    "acceptor_length_22": lambda p: p["acceptor"].update(length=22),
    "acceptor_offset_19": lambda p: p["acceptor"].update(offset=19),
    "donor_logodds_short": lambda p: p["donor"].update(logodds=p["donor"]["logodds"][:8]),
    "acceptor_logodds_long": lambda p: p["acceptor"]["logodds"].append(dict(p["acceptor"]["logodds"][0])),
    "logodds_missing_base": lambda p: p["donor"]["logodds"][3].pop("T"),
    "logodds_extra_key": lambda p: p["donor"]["logodds"][3].update(N=0.0),
    "logodds_nan": lambda p: p["donor"]["logodds"][3].update(G=float("nan")),
    "logodds_inf": lambda p: p["acceptor"]["logodds"][18].update(A=float("inf")),
    "logodds_string": lambda p: p["donor"]["logodds"][0].update(A="1.0"),
    "logodds_bool": lambda p: p["donor"]["logodds"][0].update(A=True),
    "missing_acceptor": lambda p: p.pop("acceptor"),
    "background_zero": lambda p: p.update(background={"A": 0.5, "C": 0.0, "G": 0.25, "T": 0.25}),
    "background_negative": lambda p: p.update(background={"A": 0.5, "C": -0.1, "G": 0.3, "T": 0.3}),
    "background_nan": lambda p: p.update(background={"A": float("nan"), "C": 0.2, "G": 0.2, "T": 0.3}),
    "background_missing_base": lambda p: p.update(background={"A": 0.4, "C": 0.3, "G": 0.3}),
    "background_extra_key": lambda p: p.update(background={"A": 0.3, "C": 0.2, "G": 0.2, "T": 0.3, "N": 0.0}),
}


@pytest.mark.parametrize("brk", sorted(GEOMETRY_BREAKS))
def test_load_params_and_load_hooks_reject_bad_pwm_geometry_or_background(tmp_path, brk):
    f = write_raw(tmp_path, _broken(GEOMETRY_BREAKS[brk]))
    with pytest.raises(ValueError):
        sp.load_params(f)
    with pytest.raises(ValueError):
        sp.load_hooks(f)


def test_valid_rule_file_round_trips_and_scores_as_fitted(tmp_path):
    f = write_raw(tmp_path, rule_dict(lam=0.05, fallback="pwm"))
    h = sp.load_hooks(f)
    assert h["score"]("CAGGTAAGT", 3, "donor") == pytest.approx(sp.score(toy_params(), "CAGGTAAGT", 3, "donor"))
