"""Tests for WP2c completeness codes & CAGE tolerance (b6_completeness) and dataset roles (b6_roles)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

duckdb = pytest.importorskip("duckdb")

from transgenic.evidence import b6_completeness as BC
from transgenic.evidence import b6_roles as BR
from transgenic.evidence import c0_schema as CS


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_with_sidecar(path: Path, text: str) -> str:
    path.write_text(text)
    sha = _sha256_bytes(path.read_bytes())
    Path(f"{path}.sha256").write_text(f"{sha}  {path.name}\n")
    return sha


def _base_roles_rows():
    return [
        "dataset\trun\tspecies\troles_file\trole\tset_label\tb6_input\tb6_score\tb6_input_scope\tbasis",
        "ont/Athaliana_cui2020_PRJNA594286\tSRR10611193\tAthaliana\tDATASET_ROLES.longread_v1.tsv\tc2_training_eligible\tA-ONT2\ttrue\tfalse\ttracks+chains\tinput",
        "ont/Athaliana_cui2020_PRJNA594286\tSRR10611194\tAthaliana\tDATASET_ROLES.longread_v1.tsv\tc2_training_eligible\tA-ONT2\ttrue\tfalse\ttracks+chains\tinput",
        "ont/Athaliana_cui2020_PRJNA594286\tSRR10611195\tAthaliana\tDATASET_ROLES.longread_v1.tsv\tc2_training_eligible\tA-ONT2\ttrue\tfalse\ttracks+chains\tinput",
        "est/Athaliana\test.fa.gz\tAthaliana\tDATASET_ROLES.est_v1.tsv\tc2_training_eligible\tA-EST\ttrue\tfalse\ttracks+chains\tinput",
        "ont/Athaliana_FLIC_PRJNA1087576\tSRR28341943\tAthaliana\tDATASET_ROLES.longread_v1.tsv\tb1_validation_only\tA-ONT1\tfalse\ttrue\t-\tscore",
        "pacbio/Athaliana_zhang2023_PRJNA911826\tSRR22719002\tAthaliana\tDATASET_ROLES.longread_v1.tsv\tb1_validation_only\tA-CCS23\tfalse\ttrue\t-\tscore_no3",
        "pacbio/Zmays_wang2018_PRJEB22122\tERR2093901\tZmays\tDATASET_ROLES.longread_v1.tsv\tb1_validation_only\tM-HQ18\ttrue\tfalse\ttracks_only\ttracks_only",
    ]


# ------------------------------------------------------------------------------------------ b6_roles
def test_load_checked_in_dataset_roles_manifest():
    manifest = ROOT / "data" / "manifests" / "DATASET_ROLES.b6_v1.tsv"
    sha = BR.verify_sidecar(manifest)
    roles = BR.load_roles(manifest)
    assert roles.sha256 == sha
    assert roles.is_input("ont/Athaliana_cui2020_PRJNA594286", "SRR10611193") is True
    assert roles.is_score("ont/Athaliana_cui2020_PRJNA594286", "SRR10611193") is False
    assert roles.scope("ont/Athaliana_cui2020_PRJNA594286", "SRR10611193") == "tracks+chains"
    assert roles.is_score("ont/Athaliana_FLIC_PRJNA1087576", "SRR28341943") is True
    assert roles.is_input("ont/Athaliana_FLIC_PRJNA1087576", "SRR28341943") is False
    assert all(r.role != "b1_validation_only" or r.set_label in ("M-HQ18", "M-EST") for r in roles.inputs())
    assert {r.set_label for r in roles.scores("Athaliana")} == {"A-ONT1", "A-CCS23"}
    assert {r.set_label for r in roles.scores("Zmays")} == {"M-ONT", "M-FLNC"}
    with pytest.raises(BR.RolesError, match="dataset/run only"):
        roles.get("unknown_ds", "unknown_run")


def test_verify_sidecar_and_load_roles_fail_closed(tmp_path):
    p = tmp_path / "roles.tsv"
    p.write_text("\n".join(_base_roles_rows()) + "\n")
    with pytest.raises(BR.RolesError, match="sidecar .* missing"):
        BR.verify_sidecar(p)

    Path(f"{p}.sha256").write_text("badhash  roles.tsv\n")
    with pytest.raises(BR.RolesError, match="has no sha256"):
        BR.verify_sidecar(p)

    Path(f"{p}.sha256").write_text(("0" * 64) + "  roles.tsv\n")
    with pytest.raises(BR.RolesError, match="!= sidecar"):
        BR.verify_sidecar(p)

    _write_with_sidecar(p, "\n".join(_base_roles_rows()) + "\n")
    roles = BR.load_roles(p)
    assert len(roles.rows) == 7

    bad_cases = [
        ("bad_header", ["bad\theader"] + _base_roles_rows()[1:], "header"),
        ("bad_width", _base_roles_rows() + ["a\tb"], "2 fields"),
        ("dup_key", _base_roles_rows() + [_base_roles_rows()[-1]], "duplicate"),
        ("bad_bool", _base_roles_rows()[:4] + [
            "est/Athaliana\test.fa.gz\tAthaliana\tf\tc2_training_eligible\tA-EST\tYES\tfalse\ttracks+chains\tb"
        ], "not 'true' or 'false'"),
        ("both_flags", _base_roles_rows()[:4] + [
            "est/Athaliana\test.fa.gz\tAthaliana\tf\tc2_training_eligible\tA-EST\ttrue\ttrue\ttracks+chains\tb"
        ], "both b6_input and b6_score"),
        ("neither_flag", _base_roles_rows()[:4] + [
            "est/Athaliana\test.fa.gz\tAthaliana\tf\tc2_training_eligible\tA-EST\tfalse\tfalse\t-\tb"
        ], "neither b6_input nor b6_score"),
        ("scoring_set_input", _base_roles_rows() + [
            "ont/Athaliana_FLIC_PRJNA1087576\tSRR999\tAthaliana\tf\tb1_validation_only\tA-ONT1\ttrue\tfalse\ttracks+chains\tb"
        ], "scoring set and must be b6_score only"),
        ("bad_input_scope", _base_roles_rows()[:4] + [
            "est/Athaliana\test.fa.gz\tAthaliana\tf\tc2_training_eligible\tA-EST\ttrue\tfalse\t-\tb"
        ], "input scope '-' not in"),
        ("non_input_scope", _base_roles_rows()[:5] + [
            "ont/Athaliana_FLIC_PRJNA1087576\tSRR999\tAthaliana\tf\tb1_validation_only\tA-ONT1\tfalse\ttrue\ttracks+chains\tb"
        ], "non-input row has scope"),
        ("mh18_tracks_chains", _base_roles_rows()[:-1] + [
            "pacbio/Zmays_wang2018_PRJEB22122\tERR2093901\tZmays\tf\tb1_validation_only\tM-HQ18\ttrue\tfalse\ttracks+chains\tb"
        ], "M-HQ18 must be tracks_only"),
        ("missing_aont2", [_base_roles_rows()[0]] + _base_roles_rows()[2:], "A-ONT2 lacks PRJNA594286"),
    ]
    for name, lines, err_pat in bad_cases:
        bp = tmp_path / f"{name}.tsv"
        _write_with_sidecar(bp, "\n".join(lines) + "\n")
        with pytest.raises(BR.RolesError, match=err_pat):
            BR.load_roles(bp)


# ------------------------------------------------------------------------------------------ CAGE & clusters
def test_cage_peak_tolerance_g_rule_and_clusters():
    assert BC.expand_runs("SRR100-SRR102, SRR105") == ["SRR100", "SRR101", "SRR102", "SRR105"]
    assert BC.expand_runs("-") == []
    with pytest.raises(BC.CompletenessError, match="bad run range"):
        BC.expand_runs("SRR1-ERR2")

    params = {
        "recipe_version": "CAGE_RECIPE.b6_v1",
        "filter": {"exclude_flags": 0x904, "mapq_min": 20},
        "g_rule_max": 3,
        "peak": {"max_gap": 10, "min_tags": 3},
    }
    assay = {"g_rule": True, "dedup": "read_name_suffix_umi", "umi_len": 4}
    genome = {"Chr1": "AAACCCGGGTTTAAACCCGGGTTT"}
    # Forward read with 1 unencoded leading G at pos1=4 (0-based idx 3 = 'C' in genome -> shifted to idx 4)
    sam_fwd = "r1_ACGT\t0\tChr1\t4\t60\t5M\t*\t0\t0\tGACCC\t*"
    assert BC.extract_tag(sam_fwd, genome, params, assay) == ("Chr1", "+", 4, "ACGT")
    # Reverse read with 1 unencoded trailing C at end0=10 (idx 9 = 'G' in genome -> shifted left to 8)
    sam_rev = "r2_TTTT\t16\tChr1\t6\t60\t5M\t*\t0\t0\tCCGGC\t*"
    assert BC.extract_tag(sam_rev, genome, params, assay) == ("Chr1", "-", 8, "TTTT")
    # Paired read-2 ignored; low MAPQ ignored
    assert BC.extract_tag("r3_AAAA\t129\tChr1\t1\t60\t5M\t*\t0\t0\tAAACC\t*", genome, params, assay) is None
    assert BC.extract_tag("r4_AAAA\t0\tChr1\t1\t10\t5M\t*\t0\t0\tAAACC\t*", genome, params, assay) is None

    peaks = BC.call_peaks({
        "runA": [("Chr1", "+", 100), ("Chr1", "+", 100), ("Chr1", "+", 105)],
        "runB": [("Chr1", "+", 105)],
    }, params)
    # 4 tags >= min_tags=3, tie at 100 vs 105 (2 tags each) picks lowest coord 100
    assert peaks == [("Chr1", "+", 100, 106, 100, 4, 2)]

    pidx = BC.PeakIndex(peaks)
    assert pidx.near("Chr1", "+", 100) is True
    assert pidx.near("Chr1", "+", 50) is True
    assert pidx.near("Chr1", "+", 150) is True
    assert pidx.near("Chr1", "+", 49) is False
    assert pidx.near("Chr1", "+", 151) is False
    assert pidx.near("Chr1", "-", 100) is False

    # Greedy clusters diameter <= 25 inclusive; medoid ties break to lowest coord
    assert BC.greedy_clusters([100, 125, 126]) == [[100, 125], [126]]
    assert BC.medoid([10, 20]) == 10


# ------------------------------------------------------------------------------------------ 5C/5I, 3C/3I, IC/IP/IM/IX
def _make_end_row(chrom="Chr1", strand="+", tss0=100, tes0=500, polya=0, down20_a=2,
                  down_run_a=1, primer5=False, ssp=False, adapter_enabled=False):
    return {
        "chrom": chrom,
        "transcript_strand": strand,
        "tss0": tss0,
        "tes0": tes0,
        "polyA_untemplated_len": polya,
        "downstream20_A": down20_a,
        "downstream_max_consecutive_A": down_run_a,
        "primer5_hit": primer5,
        "ssp_adapter_hit": ssp,
        "adapter_5c_enabled": adapter_enabled,
    }


def test_5prime_3prime_and_internal_completeness_codes():
    peaks = BC.PeakIndex([("Chr1", "+", 100, 101, 100, 5, 2), ("Chr1", "-", 900, 901, 900, 5, 2)])
    admitted = {("Athaliana", "Chr1", "+"): {((150, 200), (300, 400), (450, 500))},
                ("Athaliana", "Chr1", "-"): {((850, 800), (700, 600))}}

    # Build reads exercising 5C/5I, 3C/3I, IC/IP/IM/IX and tolerances
    rows = [
        # Cluster at tss0 ~ 100..110: 5 units across 2 libs (3 in libA, 2 in libB), >=2 cap_assoc -> 5C!
        ("a1", "ont", "m1", "libA", "ds", "r1", False),
        ("a2", "ont", "m2", "libA", "ds", "r1", False),
        ("a3", "ont", "m3", "libA", "ds", "r1", False),
        ("a4", "ont", "m4", "libB", "ds", "r2", False),
        ("a5", "ont", "m5", "libB", "ds", "r2", False),
        # Single-library pileup at tss0=2000 (5 units in libA only) -> stays 5I!
        ("p1", "ont", "mp1", "libA", "ds", "r1", False),
        ("p2", "ont", "mp2", "libA", "ds", "r1", False),
        ("p3", "ont", "mp3", "libA", "ds", "r1", False),
        ("p4", "ont", "mp4", "libA", "ds", "r1", False),
        ("p5", "ont", "mp5", "libA", "ds", "r1", False),
        # Adapter-5C cases & A-CCS23 no-3' rule + polyA internal priming boundaries
        ("adp_ok", "ont", "ma1", "libC", "ds", "r3", False),      # approved primer5 -> 5C without CAGE near
        ("ssp_cage", "ont", "ma2", "libC", "ds", "r3", False),    # approved ssp + CAGE within 50 -> 5C
        ("ssp_far", "ont", "ma3", "libC", "ds", "r3", False),     # approved ssp + CAGE 51 away -> 5I
        ("adp_unapp", "ont", "ma4", "libC", "ds", "r3", False),   # unapproved primer5 -> 5I
        ("ip_win12", "ont", "mip1", "libC", "ds", "r3", False),   # polyA=12, down20_A=12 -> 3I suspect
        ("ip_run6", "ont", "mip2", "libC", "ds", "r3", False),    # polyA=12, down_run=6 -> 3I suspect
        ("ccs23", "pacbio", "mccs", "libD", "ds", "r4", True),    # A-CCS23: polyA=15 -> still 3I!
        ("minus", "ont", "mneg", "libE", "ds", "r5", False),      # minus strand exact IC + 5C via CAGE ssp
    ]
    ends = {
        "a1": _make_end_row(tss0=100, tes0=500, polya=10, down20_a=11, down_run_a=5),  # polya=10 clean -> 3C
        "a2": _make_end_row(tss0=102, tes0=505, polya=12, down20_a=3, down_run_a=2),   # 2nd tail unit in TES cluster
        "a3": _make_end_row(tss0=104, tes0=510, polya=0),                              # rescued to 3C by TES cluster!
        "a4": _make_end_row(tss0=106, tes0=520, polya=9),                              # polya=9 < 10, within 25 of medoid 505 -> 3C
        "a5": _make_end_row(tss0=110, tes0=540, polya=0),                              # cluster split at 540 (540-500=40>25) -> 3I!
        "p1": _make_end_row(tss0=2000, tes0=2500),
        "p2": _make_end_row(tss0=2000, tes0=2500),
        "p3": _make_end_row(tss0=2000, tes0=2500),
        "p4": _make_end_row(tss0=2000, tes0=2500),
        "p5": _make_end_row(tss0=2000, tes0=2500),
        "adp_ok": _make_end_row(tss0=3000, tes0=3500, primer5=True, adapter_enabled=True),
        "ssp_cage": _make_end_row(tss0=150, tes0=3500, ssp=True, adapter_enabled=True),
        "ssp_far": _make_end_row(tss0=151, tes0=3500, ssp=True, adapter_enabled=True),
        "adp_unapp": _make_end_row(tss0=3000, tes0=3500, primer5=True, adapter_enabled=False),
        "ip_win12": _make_end_row(tss0=4000, tes0=4500, polya=12, down20_a=12, down_run_a=3),
        "ip_run6": _make_end_row(tss0=4100, tes0=4600, polya=12, down20_a=6, down_run_a=6),
        "ccs23": _make_end_row(tss0=5000, tes0=5500, polya=15, down20_a=0, down_run_a=0),
        "minus": _make_end_row(strand="-", tss0=945, tes0=580, ssp=True, adapter_enabled=True, polya=11),
    }
    ch = {
        "a1": ("+", [(150, 200), (300, 400), (450, 500)], True),   # IC (blocks >= 20)
        "a2": ("+", [(150, 200), (300, 400), (450, 500)], True),   # IX (short terminal block 19)
        "a3": ("+", [(150, 200), (300, 400)], True),               # IP (contiguous sub-chain)
        "a4": ("+", [(150, 200), (450, 500)], True),               # IX (non-contiguous / unadmitted)
        "a5": ("+", [(150, 200)], False),                          # IX (unaccepted junction)
        # p1 has no ch entry -> IM (mono-exonic)
        "minus": ("-", [(700, 600), (850, 800)], True),            # minus-strand sorted to (850,800),(700,600) -> IC!
    }
    blocks = {
        "a1": [(100, 150), (201, 299), (401, 449), (501, 521)],    # terminal blocks 50 and 20 -> IC
        "a2": [(100, 150), (201, 299), (401, 449), (501, 520)],    # last block len=19 < 20 -> IX
        "a3": [(100, 150), (201, 299), (401, 440)],
        "a4": [(100, 150), (501, 530)],
        "a5": [(100, 150), (201, 230)],
        "minus": [(570, 600), (701, 799), (851, 900)],             # terminal blocks 30 and 49 -> IC
    }

    codes, tss_cl, tes_cl = BC.codes_for_population("score", rows, ends, peaks, ch, blocks, admitted, "Athaliana")
    by_aid = {c[3]: c for c in codes}
    # 5' assertions
    assert by_aid["a1"][7] == "5C" and by_aid["a1"][10] == "tss_cluster"
    assert by_aid["a4"][7] == "5C"
    assert by_aid["p1"][7] == "5I"   # single-library pileup rejected
    assert by_aid["adp_ok"][7] == "5C" and by_aid["adp_ok"][10] == "adapter"
    assert by_aid["ssp_cage"][7] == "5C"
    assert by_aid["ssp_far"][7] == "5I"
    assert by_aid["adp_unapp"][7] == "5I"
    assert by_aid["minus"][7] == "5C" and by_aid["minus"][8] == "3C"
    # 3' assertions + internal priming
    assert by_aid["a1"][8] == "3C" and by_aid["a1"][11] == "polya" and by_aid["a1"][13] is False
    assert by_aid["a3"][8] == "3C" and by_aid["a3"][11] == "tes_cluster"
    assert by_aid["a4"][8] == "3C" and by_aid["a4"][11] == "tes_cluster"
    assert by_aid["a5"][8] == "3I"
    assert by_aid["ip_win12"][8] == "3I" and by_aid["ip_win12"][13] is True
    assert by_aid["ip_run6"][8] == "3I" and by_aid["ip_run6"][13] is True
    assert by_aid["ccs23"][8] == "3I" and by_aid["ccs23"][11] == "a_ccs23_never_3prime"
    # Internal assertions
    assert by_aid["a1"][9] == "IC" and by_aid["a1"][12] == "exact_admitted"
    assert by_aid["a2"][9] == "IX" and by_aid["a2"][12] == "exact_admitted_short_anchor"
    assert by_aid["a3"][9] == "IP" and by_aid["a3"][12] == "sub_chain"
    assert by_aid["a4"][9] == "IX" and by_aid["a4"][12] == "unadmitted_chain"
    assert by_aid["a5"][9] == "IX" and by_aid["a5"][12] == "unaccepted_junction"
    assert by_aid["p1"][9] == "IM" and by_aid["p1"][12] == "mono_exonic"
    assert by_aid["minus"][9] == "IC"


# ------------------------------------------------------------------------------------------ end-to-end build + populations
def test_build_completeness_end_to_end_and_population_isolation(tmp_path):
    # Minimal reference FASTA
    ref = tmp_path / "ref.fa"
    ref.write_text(">Chr1\n" + ("ACGT" * 250) + "\n")
    ref_sha = _sha256_bytes(ref.read_bytes())

    # Roles TSV with A-ONT2 (required by b6_roles), A-EST (train_track), and A-ONT1 (b6_score)
    roles_p = tmp_path / "roles.tsv"
    _write_with_sidecar(roles_p, "\n".join(_base_roles_rows()) + "\n")
    roles_obj = BR.load_roles(roles_p)

    # CAGE recipe + CAGE inputs + empty-tag SAM
    recipe_p = tmp_path / "CAGE_RECIPE.b6_v1.md"
    recipe_sha = _write_with_sidecar(
        recipe_p,
        "```json\n" + json.dumps({
            "recipe_version": "CAGE_RECIPE.b6_v1",
            "filter": {"exclude_flags": 0x904, "mapq_min": 20},
            "g_rule_max": 3,
            "peak": {"max_gap": 10, "min_tags": 2},
            "assays": {"CAGE": {"g_rule": False, "dedup": "none"}},
        }) + "\n```\n",
    )
    cage_inputs_p = tmp_path / "CAGE_INPUTS.tsv"
    _write_with_sidecar(cage_inputs_p, "species\truns\tstrategy\nAthaliana\tCAGE1\tCAGE\n")
    cage_sam = tmp_path / "CAGE1.sam"
    cage_sam.write_text("c1\t0\tChr1\t50\t60\t20M\t*\t0\t0\t*\t*\nc2\t0\tChr1\t51\t60\t20M\t*\t0\t0\t*\t*\n")

    # Merged C0 DuckDB (minimal tables needed by b6_completeness.build)
    merged_p = tmp_path / "merged.db"
    mcon = duckdb.connect(str(merged_p))
    CS.create_schema(mcon, merged=True, data_primary_keys=True)
    prov_sha = "a" * 64
    # Molecules:
    # - m_train: train_track, training_eligible, tte=False -> train_track & valid_track & eval_input (A-ONT2)
    # - m_valid: train_track, training_eligible, tte=True -> valid_track & eval_input ONLY
    # - m_score: b6_score (A-ONT1) -> score ONLY (never train/valid/eval_input!)
    # - m_mixed: 2 members, one in A-ONT2 and one in A-ONT1 (b6_score) -> excluded from train/valid/eval_input!
    mcon.executemany(
        "INSERT INTO molecule_member VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            ("Athaliana", "ont", "ont/Athaliana_cui2020_PRJNA594286", "SRR10611193", "lib1", "reference",
             "training_eligible", False, prov_sha, "mem1", "m_train", "r_tr", "r_tr", "r_tr", 1, None, None, "bp", "u", False, "train_track", False, None),
            ("Athaliana", "ont", "ont/Athaliana_cui2020_PRJNA594286", "SRR10611193", "lib1", "reference",
             "training_eligible", False, prov_sha, "mem2", "m_valid", "r_va", "r_va", "r_va", 1, None, None, "bp", "u", False, "train_track", True, None),
            ("Athaliana", "ont", "ont/Athaliana_FLIC_PRJNA1087576", "SRR28341943", "libS", "reference",
             "validation_only", True, prov_sha, "mem3", "m_score", "r_sc", "r_sc", "r_sc", 1, None, None, "bp", "u", False, "never", False, None),
            ("Athaliana", "ont", "ont/Athaliana_cui2020_PRJNA594286", "SRR10611193", "lib1", "reference",
             "training_eligible", False, prov_sha, "mem4a", "m_mixed", "r_mx1", "r_mx1", "r_mx1", 1, None, None, "bp", "u", False, "train_track", False, None),
            ("Athaliana", "ont", "ont/Athaliana_FLIC_PRJNA1087576", "SRR28341943", "libS", "reference",
             "validation_only", True, prov_sha, "mem4b", "m_mixed", "r_mx2", "r_mx2", "r_mx2", 1, None, None, "bp", "u", False, "train_track", False, None),
        ],
    )
    mcon.executemany(
        "INSERT INTO evidence_alignment VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            ("Athaliana", "ont", "ont/Athaliana_cui2020_PRJNA594286", "SRR10611193", "lib1", "reference",
             "training_eligible", False, prov_sha, "aln_tr", "mem1", "m_train", "r_tr", 0, "primary", 0, "Chr1",
             49, 400, "+", "+", "+", 60, "50M100N201M", 251, 251, 1.0, 1.0, True, None, False, "primary", None, None, None),
            ("Athaliana", "ont", "ont/Athaliana_cui2020_PRJNA594286", "SRR10611193", "lib1", "reference",
             "training_eligible", False, prov_sha, "aln_va", "mem2", "m_valid", "r_va", 0, "primary", 0, "Chr1",
             49, 400, "+", "+", "+", 60, "351M", 351, 351, 1.0, 1.0, True, None, False, "primary", None, None, None),
            ("Athaliana", "ont", "ont/Athaliana_FLIC_PRJNA1087576", "SRR28341943", "libS", "reference",
             "validation_only", True, prov_sha, "aln_sc", "mem3", "m_score", "r_sc", 0, "primary", 0, "Chr1",
             49, 400, "+", "+", "+", 60, "351M", 351, 351, 1.0, 1.0, True, None, False, "primary", None, None, None),
            ("Athaliana", "ont", "ont/Athaliana_cui2020_PRJNA594286", "SRR10611193", "lib1", "reference",
             "training_eligible", False, prov_sha, "aln_mx", "mem4a", "m_mixed", "r_mx1", 0, "primary", 0, "Chr1",
             49, 400, "+", "+", "+", 60, "351M", 351, 351, 1.0, 1.0, True, None, False, "primary", None, None, None),
        ],
    )
    mcon.executemany(
        "INSERT INTO aligned_block VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            ("Athaliana", "ont", "ont/Athaliana_cui2020_PRJNA594286", "SRR10611193", "lib1", "reference",
             "training_eligible", False, prov_sha, "aln_tr", "m_train", 0, 0, "Chr1", 49, 99, "+"),
            ("Athaliana", "ont", "ont/Athaliana_cui2020_PRJNA594286", "SRR10611193", "lib1", "reference",
             "training_eligible", False, prov_sha, "aln_tr", "m_train", 1, 1, "Chr1", 199, 400, "+"),
        ],
    )
    mcon.execute(
        "INSERT INTO junction_observation VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("Athaliana", "ont", "ont/Athaliana_cui2020_PRJNA594286", "SRR10611193", "lib1", "reference",
         "training_eligible", False, prov_sha, "jo1", "aln_tr", "m_train", 0, "Chr1", "+", 99, 199, 99, 198,
         99, 199, 99, 198, "canonical", 3, True, True, "Chr1:+:99:199"),
    )
    pops = BC.population_members(mcon, "Athaliana", roles_obj)
    assert [r[0] for r in pops["train_track"]] == ["aln_tr"]
    assert [r[0] for r in pops["valid_track"]] == ["aln_tr", "aln_va"]
    assert [r[0] for r in pops["eval_input"]] == ["aln_tr", "aln_va"]
    assert [r[0] for r in pops["score"]] == ["aln_sc"]
    mcon.close()
    merged_sha = _sha256_bytes(merged_p.read_bytes())
    Path(f"{merged_p}.sha256").write_text(f"{merged_sha}  {merged_p.name}\n")

    # Read-end DuckDB bound to merged_sha & ref_sha
    re_p = tmp_path / "read_ends.db"
    rcon = duckdb.connect(str(re_p))
    rcon.execute(
        "CREATE TABLE read_end (alignment_id VARCHAR PRIMARY KEY, chrom VARCHAR, transcript_strand VARCHAR, "
        "tss0 BIGINT, tes0 BIGINT, polyA_untemplated_len INTEGER, downstream20_A INTEGER, "
        "downstream_max_consecutive_A INTEGER, primer5_hit BOOLEAN, ssp_adapter_hit BOOLEAN, adapter_5c_enabled BOOLEAN)"
    )
    rcon.executemany(
        "INSERT INTO read_end VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        [
            ("aln_tr", "Chr1", "+", 49, 399, 12, 2, 1, False, True, True),
            ("aln_va", "Chr1", "+", 49, 399, 0, 2, 1, False, False, False),
            ("aln_sc", "Chr1", "+", 49, 399, 0, 2, 1, False, False, False),
        ],
    )
    rcon.close()
    re_sha = _sha256_bytes(re_p.read_bytes())
    Path(f"{re_p}.sha256").write_text(f"{re_sha}  {re_p.name}\n")
    Path(f"{re_p}.PROVENANCE.json").write_text(json.dumps({
        "version": "read_ends_b6_v1",
        "species": "Athaliana",
        "output_sha256": re_sha,
        "inputs": {"merged": {"sha256": merged_sha}, "reference": {"sha256": ref_sha}},
    }))

    # Four distinct admitted-chain files
    admitted_paths = []
    for pop in BC.POPULATIONS:
        ap = tmp_path / f"admitted_{pop}.tsv"
        rows_txt = f"# population={pop}\npopulation\tspecies\tchrom\tstrand\tintrons\n"
        if pop == "train_track":
            rows_txt += f"{pop}\tAthaliana\tChr1\t+\t99-198\n"
        _write_with_sidecar(ap, rows_txt)
        admitted_paths.append(ap)

    out_db = tmp_path / "completeness_out.db"
    prov = BC.build(
        merged=merged_p, read_ends=re_p, roles=roles_p, admitted_chains=admitted_paths,
        cage_recipe=recipe_p, cage_recipe_sha256=recipe_sha, cage_inputs=cage_inputs_p,
        cage_paths={"CAGE1": cage_sam}, reference=ref, species="Athaliana", out=out_db,
    )
    assert prov["cage_peaks"] == 1
    out_con = duckdb.connect(str(out_db), read_only=True)
    try:
        assert BC.code_of(out_con, population="train_track", species="Athaliana", source="ont", alignment_id="aln_tr") == ("5C", "3C", "IC")
        assert BC.code_of(out_con, population="valid_track", species="Athaliana", source="ont", alignment_id="aln_tr") == ("5C", "3C", "IX")
        assert BC.code_of(out_con, population="valid_track", species="Athaliana", source="ont", alignment_id="aln_va") == ("5I", "3I", "IM")
        assert BC.code_of(out_con, population="score", species="Athaliana", source="ont", alignment_id="aln_sc") == ("5I", "3I", "IM")
        with pytest.raises(BC.CompletenessError, match="no completeness code"):
            BC.code_of(out_con, population="train_track", species="Athaliana", source="ont", alignment_id="aln_sc")
        with pytest.raises(BC.CompletenessError, match="population"):
            BC.code_of(out_con, population="pooled", species="Athaliana", source="ont", alignment_id="aln_tr")
    finally:
        out_con.close()
