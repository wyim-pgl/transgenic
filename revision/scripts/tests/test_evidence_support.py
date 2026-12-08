"""Synthetic B1 controls; no alignment, sequence or manifest from evidence/ is read."""
import json
import sys
import types
from dataclasses import replace
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "59_evidence_support.py"
m = types.ModuleType("evidence_support")
m.__file__ = str(SCRIPT)
sys.modules[m.__name__] = m
exec(compile(SCRIPT.read_text(), str(SCRIPT), "exec"), m.__dict__)


def genome(introns=((101, 200), (251, 350)), strand="+"):
    seq = list("C" * 1000)
    for d, a in introns:
        seq[d-1:d+1] = "GT" if strand == "+" else "CT"
        seq[a-2:a] = "AG" if strand == "+" else "AC"
    return {"chr1": "".join(seq)}


def sam(name="read1", start=51, cigar="50M100N50M100N50M",
        cs=":50~gt100ag:50~gt100ag:50", flag=0, ts="+", mapq=60, extra=""):
    tags = f"cs:Z:{cs}\tAS:i:150" + (f"\tts:A:{ts}" if ts is not None else "")
    return f"{name}\t{flag}\tchr1\t{start}\t{mapq}\t{cigar}\t*\t0\t0\t*\t*\t{tags}{extra}\n"


def addition(**kwargs):
    base = dict(addition_id="add1", locus_id="gene1", species="synthetic", assembly="fixture",
                contig="chr1", strand="+", cds_start=51, cds_end=400, locus_start=1, locus_end=500,
                introns=((101, 200), (251, 350)), novel_introns=((251, 350),),
                novelty="junction-novel", filter_pass=True, exact_cds_match=False)
    base.update(kwargs)
    return m.Addition(**base)


def obs(name="read1", source="ONT", library="lib", run="run1", g=None, **kwargs):
    a = m.parse_sam(sam(name=name, **kwargs))
    strand = m.transcript_strand(a)
    return m.Observation(a, "synthetic", "fixture", source, "dataset", run, library, "project",
                         "reference", "independent", True, strand,
                         m.call_junctions(a, g or genome(), strand, source), metadata={
                             "protocol": "direct_RNA", "umi_status": "absent", "arm": "primary",
                             "source_molecule": name})


def score(a, observations):
    return m.score_addition(a, m.assign_molecules(observations))


def test_positive_complete_chain_control():
    row = score(addition(), [obs(f"r{i}") for i in range(3)])
    assert row["chain_support_single_read"] == "complete"
    assert row["novel_junction_support"] == "all"
    assert row["chain_reading_report"]["chain_support_single_read"]["tier"] == "T1"
    assert row["chain_callable"] and row["junction_callable"]
    assert row["chain_reading_report"]["chain_support_single_read"]["chain_negative"] is False


def test_partial_control_does_not_assemble_a_combination():
    left = [obs(f"l{i}", cigar="50M100N30M", cs=":50~gt100ag:30") for i in range(3)]
    right = [obs(f"r{i}", start=221, cigar="30M100N50M", cs=":30~gt100ag:50") for i in range(3)]
    a = addition(novelty="combination-novel", novel_introns=())
    row = score(a, left + right)
    assert row["chain_support_single_read"] == "partial"
    assert row["constituent_junction_support"] is True
    assert row["chain_witness_reads"] == 0 and not row["chain_callable"]
    assert row["novel_junction_support"] == "N/A" and row["chain_reading_report"]["chain_support_single_read"]["tier"] == "T4"
    assert row["chain_reading_report"]["chain_support_single_read"]["chain_negative"] is None


def test_ambiguous_correction_control():
    g = genome(((101, 200), (103, 200), (251, 350)))
    row = score(addition(), [obs(f"r{i}", g=g) for i in range(3)])
    assert row["chain_support_single_read"] == "partial"
    assert row["chain_reading_report"]["chain_support_single_read"]["chain_negative"] is True
    assert m.call_junctions(m.parse_sam(sam()), g, "+", "ONT")[0].status == "ambiguous_correction"


def test_negative_callable_control_and_uncovered_are_different():
    a = addition()
    unspliced = [obs(cigar="350M", cs=":350")]
    row = score(a, unspliced)
    assert row["chain_reading_report"]["chain_support_single_read"]["tier"] == "T5" and row["chain_reading_report"]["chain_support_single_read"]["chain_negative"] is True
    row = score(a, [])
    assert row["chain_reading_report"]["chain_support_single_read"]["tier"] == "T6" and row["chain_reading_report"]["chain_support_single_read"]["chain_negative"] is None
    assert row["junction_negative"] is None and row["uncovered"]


@pytest.mark.parametrize("flag,ts,expected", [(0,"+","+"),(0,"-","-"),(16,"+","-"),(16,"-","+")])
def test_a39_ts_is_relative_to_original_read(flag, ts, expected):
    assert m.transcript_strand(m.parse_sam(sam(flag=flag, ts=ts))) == expected


def test_uf_fallback_and_unknown_strand():
    a = m.parse_sam(sam(flag=16, ts=None))
    assert m.transcript_strand(a, uf=True) == "-"
    assert m.transcript_strand(a) is None
    with pytest.raises(m.EvidenceError, match="contradicts"):
        m.transcript_strand(m.parse_sam(sam(ts="-")), uf=True)


def test_minus_strand_control():
    a = addition(strand="-")
    row = score(a, [obs(f"r{i}", flag=16, g=genome(strand="-")) for i in range(3)])
    assert row["chain_support_single_read"] == "complete"


def test_primary_later_supplementary_and_cross_contig_rejected():
    primary = m.parse_sam(sam())
    supplementary = m.parse_sam(sam(flag=2048))
    assert m.alignment_rejection([primary, supplementary]) == "supplementary_or_chimeric"
    assert m.alignment_rejection([supplementary, primary]) == "supplementary_or_chimeric"
    assert m.alignment_rejection([primary, replace(primary, contig="chr2")]) == "cross_contig_or_strand"
    assert m.alignment_rejection([replace(primary, mapq=19)]) == "mapq"
    assert m.alignment_rejection([primary, replace(primary, flag=256)]) == "equal_best_placement"


def test_malformed_or_missing_cs_is_not_negative():
    a = m.parse_sam(sam())
    with pytest.raises(m.EvidenceError, match="missing cs"):
        m.parse_cs(replace(a, tags={}))
    with pytest.raises(m.EvidenceError, match="cs/CIGAR"):
        m.parse_cs(replace(a, tags={"cs": ":149"}))


@pytest.mark.parametrize("cs,accepted", [
    (":19*ac~gt100ag:20", True),
    (":17*ac*ac*ac~gt100ag:20", False),
    (":20+a~gt100ag:20", False),
    (":19~gt100ag:20", False),
])
def test_ont_anchor_boundaries(cs, accepted):
    # Build matching CIGAR from cs so tests exercise junction filtering, not malformed input.
    left = cs.split("~")[0]
    qleft = sum(int(x[1:]) if x[0] == ":" else 1 for x in m.CS.findall(left) if x[0] != "+")
    cigar = f"{qleft}M" + ("1I" if "+" in left else "") + "100N20M"
    a = m.parse_sam(sam(start=101-qleft, cigar=cigar, cs=cs))
    assert m.call_junctions(a, genome(), "+", "ONT")[0].accepted is accepted


def test_source_specific_thresholds_never_pool_subthreshold_units():
    row = score(addition(), [obs("ont", cigar="50M100N30M", cs=":50~gt100ag:30"),
                             obs("pb", source="PacBio", cigar="50M100N30M", cs=":50~gt100ag:30")])
    assert row["chain_support_single_read"] == "none" and row["supported_junctions"] == 0
    assert score(addition(), [obs("p1", source="PacBio"), obs("p2", source="PacBio")])["chain_reading_report"]["chain_support_single_read"]["tier"] == "T1"


def test_est_signature_clone_and_library_units():
    observations = [obs("a.1", source="EST"), obs("b.1", source="EST"),
                    obs("c.1", source="EST", library="other")]
    m.assign_molecules(observations)
    assert m.support_counts(observations)["units"] == 2
    observations[0].metadata["clone"] = "CLONE-1-forward"
    observations[1].metadata["clone"] = "clone 1 reverse"
    m.assign_molecules(observations)
    assert observations[0].molecule == observations[1].molecule
    assert m.support_counts(observations)["units"] == 2


def test_est_cap_and_single_record_column():
    observations = [obs(f"r{i}", source="EST") for i in range(12)]
    for i, o in enumerate(observations):
        o.metadata["clone"] = f"clone{i}x"
    m.assign_molecules(observations)
    assert m.support_counts(observations)["units"] == 10
    assert m.support_counts(observations)["raw_reads"] == 12


def test_pcr_units_and_unresolved_nontransitive_group():
    observations = [obs(f"r{i}") for i in range(3)]
    for o in observations:
        o.metadata["protocol"] = "cDNA"
    m.assign_molecules(observations)
    assert m.support_counts(observations)["units"] == 1
    for offset, o in zip((0, 9, 18), observations):
        o.alignment = replace(o.alignment, start=51+offset, end=400+offset)
    with pytest.raises(m.RuleUnresolved, match="non-transitive"):
        m.assign_molecules(observations)


def test_unknown_umi_status_fails_closed():
    o = obs()
    o.metadata.update(protocol="cDNA", umi_status="unknown")
    with pytest.raises(m.EvidenceError, match="UMI"):
        m.assign_molecules([o])


def test_chain_threshold_disagreement_is_paired_and_flagged():
    observations = [obs("whole")]
    observations += [obs(f"l{i}", cigar="50M100N30M", cs=":50~gt100ag:30") for i in range(2)]
    observations += [obs(f"r{i}", start=221, cigar="30M100N50M", cs=":30~gt100ag:50") for i in range(2)]
    row = score(addition(), observations)
    assert row["chain_support_single_read"] == "complete"
    assert row["chain_support_threshold"] == "partial"
    assert row["chain_reading_report"]["chain_support_threshold"]["tier"] == "T3"
    assert row["tier_disagreement"] is True


def test_both_denominators_and_wilson_empty_are_explicit():
    rows = [score(addition(), [obs(f"r{i}") for i in range(3)]),
            score(addition(addition_id="uncovered"), [])]
    for row in rows:
        row.update(arm="primary", genotype="reference", scope="ONT", length_bin="all")
    table = m.table_inputs(rows)
    chain = [r for r in table if r["metric"] == "chain" and not r["filtered"]
             and r["chain_reading"] == "chain_support_single_read"]
    assert [(r["denominator"], r["numerator"], r["n"]) for r in chain] == [("all", 1, 2), ("callable", 1, 1)]
    assert chain[0]["callable_unsupported"] == 0
    assert m.wilson(0, 0) == (None, None, None)


def test_paf_alone_rejected(tmp_path):
    p = tmp_path / "raw.paf"
    p.write_text("")
    with pytest.raises(m.EvidenceError, match="PAF alone"):
        list(m.sam_lines(p))


def test_est_accession_versions_keep_newest():
    old, new = obs("A.1", source="EST"), obs("A.2", source="EST")
    old.alignment = replace(old.alignment, start=50)
    retained = m.assign_molecules([old, new])
    assert len(retained) == 1 and retained[0].alignment.read == "A.2"


def test_indel_outside_exclusion_zone_does_not_reject_anchor():
    a = m.parse_sam(sam(start=71, cigar="20M1I10M100N30M", cs=":20+a:10~gt100ag:30"))
    assert m.call_junctions(a, genome(), "+", "ONT")[0].accepted


def test_unique_shift_and_exact_est_coordinates():
    g = genome(((102, 201),))
    assert m.correct_junction(g, "chr1", (101, 200), "+", "ONT") == ((102, 201), "corrected")
    assert m.correct_junction(g, "chr1", (101, 200), "+", "PacBio") == ((102, 201), "corrected")
    assert m.correct_junction(g, "chr1", (101, 200), "+", "EST") == ((101, 200), "uncorrected")


def test_additional_failed_intron_cannot_be_deleted_to_create_chain():
    o = obs()
    extra = m.Junction((220, 225), None, "anchor_failed", False, False)
    o.junctions = (o.junctions[0], extra, o.junctions[1])
    assert not m.chain_witness(addition(), o)


def synthetic_config(tmp_path):
    def write(name, value):
        p = tmp_path / name
        p.write_text(value)
        return {"path": name, "sha256": m.digest(p)}
    reference = write("ref.fa", ">chr1\n" + genome()["chr1"] + "\n")
    roles = write("roles.tsv", "dataset\trun\tspecies\trole\n"
                  "dataset\trun1\tsynthetic\tb1_validation_only\n")
    alignment = write("run.sam", "".join(sam(name=f"r{i}") for i in range(3)))
    metadata = write("meta.json", json.dumps({f"r{i}": dict(
        library="lib", bioproject="project", genotype_stratum="reference", ingestion_qc_pass=True,
        mapping_ambiguous=False, protocol="direct_RNA", umi_status="absent") for i in range(3)}))
    additions = write("additions.json", json.dumps([m.asdict(addition())]))
    spec = dict(dataset="dataset", run="run1", species="synthetic", assembly="fixture", source="ONT",
                genotype_stratum="reference", uf=False, annotation_independence="independent",
                model_independent=True, status="complete", alignment=alignment, metadata=metadata)
    config = dict(schema="b1-evidence-v1", purpose="synthetic", assembly="fixture", genome=reference,
                  role_manifests=[roles], additions=additions, runs=[spec])
    p = tmp_path / "config.json"
    p.write_text(json.dumps(config))
    return p, config


def test_cli_reproducibility_and_hash_tampering(tmp_path):
    p, config = synthetic_config(tmp_path)
    assert m.main(["--config", str(p), "--out", str(tmp_path / "out1")]) == 0
    assert m.main(["--config", str(p), "--out", str(tmp_path / "out2")]) == 0
    one, two = tmp_path / "out1", tmp_path / "out2"
    assert {f.name: f.read_bytes() for f in one.iterdir()} == {f.name: f.read_bytes() for f in two.iterdir()}
    provenance = json.loads((one / "PROVENANCE.json").read_text())
    assert str(SCRIPT) in provenance["inputs_sha256"]
    (tmp_path / "run.sam").write_text(sam())
    assert m.main(["--config", str(p), "--out", str(tmp_path / "out3")]) == 2
    assert not (tmp_path / "out3").exists()


def test_missing_manifest_role_and_missing_metadata_stop(tmp_path):
    p, config = synthetic_config(tmp_path)
    config["runs"][0]["run"] = "absent"
    p.write_text(json.dumps(config))
    assert m.main(["--config", str(p), "--out", str(tmp_path / "out")]) == 2
    assert not (tmp_path / "out").exists()
    config["runs"][0]["run"] = "run1"
    (tmp_path / "meta.json").write_text("{}")
    config["runs"][0]["metadata"]["sha256"] = m.digest(tmp_path / "meta.json")
    p.write_text(json.dumps(config))
    assert m.main(["--config", str(p), "--out", str(tmp_path / "out")]) == 2
    assert not (tmp_path / "out").exists()


def test_b1_now_reaches_existing_qc_gate(tmp_path):
    p, config = synthetic_config(tmp_path)
    config["purpose"] = "b1"
    p.write_text(json.dumps(config))
    with pytest.raises(m.EvidenceError, match="frozen sha256"):
        m.execute(p, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_corrected_chain_uses_corrected_coordinates_without_rewriting_blocks():
    introns = ((102, 201), (252, 351))
    a = addition(introns=introns, novel_introns=(introns[1],))
    assert score(a, [obs(f"r{i}", g=genome(introns)) for i in range(3)])["chain_support_single_read"] == "complete"


@pytest.mark.parametrize("source,threshold,tier", [("ONT", 3, "T1"), ("PacBio", 2, "T1"),
                                                 ("EST", 2, "T2"), ("FL-cDNA", 2, "T2")])
def test_single_witness_needs_no_constituent_threshold(source, threshold, tier):
    reads = [obs(f"r{i}", source=source) for i in range(threshold)]
    for i, o in enumerate(reads):
        o.metadata["clone"] = f"clone{i}x"
    one = score(addition(), reads[:1])
    assert one["chain_support_single_read"] == "complete"
    assert one["chain_support_threshold"] == "none"
    assert one["chain_reading_report"]["chain_support_single_read"]["tier"] == tier
    assert one["chain_reading_report"]["chain_support_threshold"]["tier"] == "T5"
    assert one["tier_disagreement"]
    assert "tier" not in one and "chain_support" not in one
    enough = score(addition(), reads)
    assert enough["chain_support_threshold"] == "complete"
    assert not enough["tier_disagreement"]


def test_union_does_not_pool_chain_thresholds():
    row = score(addition(), [obs("ont"), obs("pb", source="PacBio")])
    assert row["chain_support_single_read"] == "complete"
    assert row["chain_support_threshold"] == "none"


def test_pcr_diagnostic_counts_candidates_without_mutating_or_raising():
    reads = [obs(f"r{i}", run="run1" if i < 2 else "run2") for i in range(3)]
    for offset, o in zip((0, 9, 18), reads):
        o.metadata["protocol"] = "cDNA"
        o.alignment = replace(o.alignment, start=51+offset, end=400+offset)
    # A separate clique in the same library/chain is another candidate.
    far = obs("far")
    far.metadata["protocol"] = "cDNA"
    far.alignment = replace(far.alignment, start=700, end=900)
    specs = [dict(dataset="dataset", run=r, arm="primary") for r in ("run1", "run2", "empty")]
    additions = [addition(), addition(addition_id="away", locus_start=910, locus_end=990,
                                     cds_start=920, cds_end=980, introns=(), novel_introns=(), novelty="reference-alt")]
    before = [m.asdict(o) for o in reads + [far]]
    d = m.pcr_diagnostics(reads + [far], additions, specs)
    assert (d["candidate_equivalence_groups"], d["non_clique_groups"]) == (2, 1)
    assert [r["non_clique_groups"] for r in d["per_run"]] == [1, 1, 0]
    assert [r["non_clique_groups"] for r in d["per_addition"]] == [1, 0]
    assert before == [m.asdict(o) for o in reads + [far]]
    assert d == m.pcr_diagnostics(list(reversed(reads + [far])), additions, specs)
    with pytest.raises(m.RuleUnresolved):
        m.assign_molecules(reads)


def test_est_arms_crossed_with_both_readings_in_every_rate():
    observations = [obs("primary", source="EST"), obs("sensitivity", source="EST")]
    observations[1].metadata["arm"] = "min121"
    specs = [dict(species="synthetic", source="EST", dataset="dataset", run="run1", arm=arm,
                  genotype_stratum="reference", annotation_independence="independent", model_independent=True)
             for arm in ("primary", "min121")]
    rows = m.score_scopes([addition()], m.assign_molecules(observations), specs)
    assert all(set(r["chain_reading_report"]) == set(m.CHAIN_READINGS) for r in rows)
    tables = m.table_inputs(rows)
    assert {(r["arm"], r["chain_reading"]) for r in tables} == {
        (a, c) for a in ("primary", "min121") for c in m.CHAIN_READINGS}
    for r in tables:
        assert r["chain_reading_label"] == m.CHAIN_READINGS[r["chain_reading"]]
    chain = [r for r in tables if r["metric"] == "chain" and r["scope"] == "EST"]
    assert all(r["numerator"] == (1 if r["chain_reading_label"] == "primary" else 0) for r in chain)


def make_b1_inputs(tmp_path):
    p, config = synthetic_config(tmp_path)
    def write(name, value):
        path = tmp_path / name
        path.write_text(value)
        return dict(path=name, sha256=m.digest(path))
    config["purpose"] = "b1"
    ref_md5 = m.digest(tmp_path / "ref.fa", "md5")
    config["genome"]["md5"] = ref_md5
    config["reference_binding"] = {
        "assembly": "fixture",
        "fasta_md5": ref_md5,
        "expected_contigs": ["chr1"],
    }
    config["qc_gate"] = write("qc.json", json.dumps({
        "per_species": {
            "synthetic": {
                "passed": True,
                "seed": 123,
                "loci": 2000,
                "agreement": 0.99,
                "excludes_addition_loci": True,
            }
        }
    }))
    config["positive_control_seed"] = 123
    controls = [
        addition(
            addition_id=f"p{i}",
            locus_id=f"ref_gene_{i}",
            novelty="reference-alt",
            novel_introns=(),
            control="positive",
        )
        for i in range(500)
    ]
    decoy = addition(
        addition_id="negative",
        control="negative",
        introns=((110, 209), (260, 359)),
        novel_introns=((260, 359),),
    )
    controls += [addition(), decoy]
    config["additions"] = write("additions.json", json.dumps([m.asdict(a) for a in controls]))
    config["completeness"] = write("completeness.json", json.dumps({
        "population": "score",
        "records": [
            {
                "species": "synthetic",
                "source": "ont",
                "dataset": "dataset",
                "run": "run1",
                "alignment_id": f"r{i}",
                "read_name": f"r{i}",
                "complete_5p_code": "5C" if i == 0 else "5I",
                "complete_3p_code": "3C" if i < 2 else "3I",
                "read_internal_code": "IC",
                "five_basis": "adapter" if i == 0 else None,
                "three_basis": "polya" if i < 2 else None,
                "internal_basis": "exact_admitted",
                "internal_priming_suspect": False,
            }
            for i in range(3)
        ],
    }))
    spec = config["runs"][0]
    spec["done"] = write("DONE", "bam_md5=" + m.digest(tmp_path / "run.sam", "md5") +
                         "\nuf=none\naudit_status=FAIL\n")
    spec["provenance"] = write("run.provenance", "fixture\n")
    spec["orientation_audit"] = write("audit.json", json.dumps(dict(status="FAIL")))
    p.write_text(json.dumps(config))
    return p, config


def test_b1_valid_run_produces_scores_and_done(tmp_path):
    p, _config = make_b1_inputs(tmp_path)
    out = tmp_path / "out"
    assert m.main(["--config", str(p), "--out", str(out)]) == 0
    report = json.loads((out / "PROVENANCE.json").read_text())
    assert report["incomplete_work"] == []
    assert report["pcr_diagnostic"]["non_clique_groups"] == 0
    assert report["reference_binding"]["fasta_md5"] == m.digest(tmp_path / "ref.fa", "md5")
    assert report["p4_controls"]["n_positive_controls"] == 500
    assert report["p5_decoys"]["total_decoys"] == 1
    assert (out / "DONE").exists()
    for fname in ("per_addition.csv", "S12_inputs.csv", "S12c_runs.csv", "S12d_completeness.csv",
                  "A37_length_bins.csv", "P2_summary.csv", "A7_sensitivity.csv"):
        assert (out / fname).exists()
    for name, sha in report["outputs_sha256"].items():
        assert m.digest(out / name) == sha


def test_b1_missing_orientation_audit_still_refuses(tmp_path):
    p, config = make_b1_inputs(tmp_path)
    del config["runs"][0]["orientation_audit"]
    p.write_text(json.dumps(config))
    with pytest.raises(m.EvidenceError, match="frozen sha256"):
        m.execute(p, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_nonclique_cli_keeps_diagnostics_but_no_scores(tmp_path):
    p, config = synthetic_config(tmp_path)
    alignment = tmp_path / "run.sam"
    alignment.write_text("".join(sam(name=f"r{i}", start=51+offset,
        cigar=f"{50-offset}M100N50M100N{50+offset}M",
        cs=f":{50-offset}~gt100ag:50~gt100ag:{50+offset}") for i, offset in enumerate((0, 9, 18))))
    config["runs"][0]["alignment"]["sha256"] = m.digest(alignment)
    meta_path = tmp_path / "meta.json"
    metadata = json.loads(meta_path.read_text())
    for v in metadata.values():
        v["protocol"] = "cDNA"
    meta_path.write_text(json.dumps(metadata))
    config["runs"][0]["metadata"]["sha256"] = m.digest(meta_path)
    p.write_text(json.dumps(config))
    out = tmp_path / "out"
    assert m.main(["--config", str(p), "--out", str(out)]) == 2
    report = json.loads((out / "PROVENANCE.json").read_text())
    assert report["pcr_diagnostic"]["non_clique_groups"] == 1
    assert report["pcr_diagnostic"]["per_addition"][0]["non_clique_groups"] == 1
    assert set(f.name for f in out.iterdir()) == {
        "PCR_diagnostic_runs.csv", "PCR_diagnostic_additions.csv", "PROVENANCE.json"}
    for name, sha in report["outputs_sha256"].items():
        assert m.digest(out / name) == sha


def test_tier_disagreement_flag_even_when_both_chains_complete():
    reads = [obs("ont"), obs("est1", source="EST", library="lib1"),
             obs("est2", source="EST", library="lib2")]
    row = score(addition(), reads)
    assert row["chain_support_single_read"] == row["chain_support_threshold"] == "complete"
    assert row["chain_reading_report"]["chain_support_single_read"]["tier"] == "T1"
    assert row["chain_reading_report"]["chain_support_threshold"]["tier"] == "T2"
    assert row["tier_disagreement"]


def test_b1_fail_closed_manifest_reconciliation_and_attestations(tmp_path):
    # Unaccounted b1_validation_only run in role manifest must refuse
    p, config = make_b1_inputs(tmp_path)
    roles_path = tmp_path / "roles.tsv"
    roles_path.write_text(
        "dataset\trun\tspecies\trole\n"
        "dataset\trun1\tsynthetic\tb1_validation_only\n"
        "dataset\trun2\tsynthetic\tb1_validation_only\n"
    )
    config["role_manifests"][0]["sha256"] = m.digest(roles_path)
    p.write_text(json.dumps(config))
    with pytest.raises(m.EvidenceError, match="unaccounted b1_validation_only"):
        m.execute(p, tmp_path / "out_unreconciled")
    assert not (tmp_path / "out_unreconciled").exists()

    # Explicitly accounting for run2 in excluded_runs passes reconciliation
    config["excluded_runs"] = [{"dataset": "dataset", "run": "run2", "reason": "subreads-only excluded per A47"}]
    p.write_text(json.dumps(config))
    m.execute(p, tmp_path / "out_reconciled")
    prov = json.loads((tmp_path / "out_reconciled" / "PROVENANCE.json").read_text())
    assert prov["manifest_reconciliation"]["excluded_runs"][0]["run"] == "run2"

    # Tampered reference MD5 refuses
    bad_ref_dir = tmp_path / "bad_ref"
    bad_ref_dir.mkdir()
    p2, cfg2 = make_b1_inputs(bad_ref_dir)
    cfg2["genome"]["md5"] = "0" * 32
    cfg2["reference_binding"]["fasta_md5"] = "0" * 32
    p2.write_text(json.dumps(cfg2))
    with pytest.raises(m.EvidenceError, match="MD5 mismatch"):
        m.execute(p2, bad_ref_dir / "out_bad_md5")

    # P5 unshifted negative decoy refuses
    bad_p5_dir = tmp_path / "bad_p5"
    bad_p5_dir.mkdir()
    p3, cfg3 = make_b1_inputs(bad_p5_dir)
    adds = json.loads((bad_p5_dir / "additions.json").read_text())
    adds[-1]["introns"] = [[101, 200], [251, 350]]
    adds[-1]["novel_introns"] = [[251, 350]]
    (bad_p5_dir / "additions.json").write_text(json.dumps(adds))
    cfg3["additions"]["sha256"] = m.digest(bad_p5_dir / "additions.json")
    p3.write_text(json.dumps(cfg3))
    with pytest.raises(m.EvidenceError, match="P5 \\+9-nt decoy"):
        m.execute(p3, bad_p5_dir / "out")

    # Missing completeness input refuses in B1 mode
    no_comp_dir = tmp_path / "no_comp"
    no_comp_dir.mkdir()
    p4, cfg4 = make_b1_inputs(no_comp_dir)
    del cfg4["completeness"]
    p4.write_text(json.dumps(cfg4))
    with pytest.raises(m.EvidenceError, match="completeness"):
        m.execute(p4, no_comp_dir / "out")

    # Missing A4 strict-holdout attestation for Athaliana refuses
    with pytest.raises(m.EvidenceError, match="strict held-out"):
        m.verify_a4_attestations(
            {"per_species": {"Athaliana": {"passed": True, "seed": 123, "loci": 2000, "agreement": 0.98,
                                           "excludes_addition_loci": True, "excludes_strict_holdout": False}}},
            [addition(species="Athaliana")],
        )

    # P4 duplicate structures fail closed
    with pytest.raises(m.EvidenceError, match="duplicate locus/intron"):
        m.verify_p4_controls(
            [addition(addition_id=f"p{i}", novelty="reference-alt", novel_introns=(), control="positive") for i in range(500)],
            {"positive_control_seed": 123},
        )


def test_a16_connected_component_pcr_linkage(tmp_path):
    reads = [obs(f"r{i}") for i in range(3)]
    for offset, o in zip((0, 9, 18), reads):
        o.metadata["protocol"] = "cDNA"
        o.alignment = replace(o.alignment, start=51 + offset, end=400 + offset)
    with pytest.raises(m.RuleUnresolved, match="non-transitive"):
        m.assign_molecules(reads, pcr_linkage="strict_clique")
    linked = m.assign_molecules(reads, pcr_linkage="connected_component")
    assert len({o.molecule for o in linked}) == 1
    assert m.support_counts(linked)["units"] == 1
    assert m.support_counts(linked)["raw_reads"] == 3
    assert all(o.metadata["pcr_component_clique"] is False and o.metadata["pcr_component_size"] == 3 for o in linked)

    # CLI run with explicit pcr_linkage="connected_component" completes and records diagnostic
    p, config = synthetic_config(tmp_path)
    alignment = tmp_path / "run.sam"
    alignment.write_text("".join(sam(name=f"r{i}", start=51 + offset,
        cigar=f"{50 - offset}M100N50M100N{50 + offset}M",
        cs=f":{50 - offset}~gt100ag:50~gt100ag:{50 + offset}") for i, offset in enumerate((0, 9, 18))))
    config["runs"][0]["alignment"]["sha256"] = m.digest(alignment)
    meta_path = tmp_path / "meta.json"
    metadata = json.loads(meta_path.read_text())
    for v in metadata.values():
        v["protocol"] = "cDNA"
    meta_path.write_text(json.dumps(metadata))
    config["runs"][0]["metadata"]["sha256"] = m.digest(meta_path)
    config["pcr_linkage"] = "connected_component"
    p.write_text(json.dumps(config))
    out = tmp_path / "out_cc"
    assert m.main(["--config", str(p), "--out", str(out)]) == 0
    prov = json.loads((out / "PROVENANCE.json").read_text())
    assert prov["pcr_linkage"] == "connected_component"
    assert prov["pcr_diagnostic"]["non_clique_groups"] == 1
    assert (out / "DONE").exists()


def test_validation_only_training_refusal(tmp_path):
    with pytest.raises(m.EvidenceError, match="validation_only"):
        m.require_training_eligible({"dataset": "d", "run": "r", "role": "b1_validation_only"})
    with pytest.raises(m.EvidenceError, match="validation_only=true"):
        m.require_training_eligible({"dataset": "d", "run": "r", "role": "c2_training_eligible", "validation_only": "true"})
    with pytest.raises(m.EvidenceError, match="b6_score=true"):
        m.require_training_eligible({"dataset": "d", "run": "r", "role": "c2_training_eligible", "b6_score": "true"})
    with pytest.raises(m.EvidenceError, match="molecule_state='never'"):
        m.require_training_eligible({"dataset": "d", "run": "r", "role": "c2_training_eligible"},
                                    metadata={"molecule_state": "never"})
    with pytest.raises(m.EvidenceError, match="population 'score'"):
        m.require_training_eligible({"dataset": "d", "run": "r", "role": "c2_training_eligible"},
                                    population="score")
    m.require_training_eligible({"dataset": "d", "run": "r", "role": "c2_training_eligible"},
                                metadata={"validation_only": False, "molecule_state": "train_track"},
                                population="train_track")

    # Role manifest consistency check fails closed on validation_only conflict
    bad_roles = tmp_path / "bad_roles.tsv"
    bad_roles.write_text("dataset\trun\tspecies\trole\tvalidation_only\n"
                         "d\tr1\tsynthetic\tb1_validation_only\tfalse\n")
    with pytest.raises(m.EvidenceError, match="cannot have validation_only=false"):
        m.read_roles([bad_roles])

    # CLI purpose="c2_training" refuses b1_validation_only run
    p, config = synthetic_config(tmp_path)
    config["purpose"] = "c2_training"
    p.write_text(json.dumps(config))
    with pytest.raises(m.EvidenceError, match="validation_only"):
        m.execute(p, tmp_path / "out_train_refused")
    assert not (tmp_path / "out_train_refused").exists()


def test_disk_read_index_parity_and_persistence(tmp_path):
    sam_path = tmp_path / "run.sam"
    sam_path.write_text("".join(sam(name=f"r{i}") for i in range(4)))
    meta = {f"r{i}": dict(library="lib", bioproject="project", genotype_stratum="reference",
                          ingestion_qc_pass=True, mapping_ambiguous=False,
                          protocol="direct_RNA", umi_status="absent") for i in range(4)}
    spec = dict(dataset="dataset", run="run1", species="synthetic", assembly="fixture", source="ONT",
                genotype_stratum="reference", uf=False, annotation_independence="independent",
                model_independent=True, arm="primary", alignment=str(sam_path))
    role = dict(dataset="dataset", run="run1", species="synthetic", role="b1_validation_only")
    g = genome()
    mem_obs, mem_stats = m.load_run(spec, meta, g, role)
    db_path = tmp_path / "index.sqlite"
    with m.DiskReadIndex(db_path) as idx:
        disk_obs, disk_stats = m.load_run(spec, meta, g, role, index=idx)
        assert idx.count_sam_records("dataset:run1:primary") == 4
        assert disk_stats == mem_stats
        assert [m.asdict(o) for o in disk_obs] == [m.asdict(o) for o in mem_obs]
        assigned = m.assign_molecules(disk_obs)
        idx.insert_observations(assigned, replace=True)
        add_hit = addition()
        add_far = addition(addition_id="far", locus_start=800, locus_end=990, cds_start=810, cds_end=980,
                           introns=(), novel_introns=(), novelty="reference-alt")
        assert m.score_addition(add_hit, idx) == m.score_addition(add_hit, assigned)
        assert m.score_addition(add_far, idx)["uncovered"] is True
        assert m.score_scopes([add_hit, add_far], idx, [spec]) == m.score_scopes([add_hit, add_far], assigned, [spec])


def test_c0_completeness_mapping_and_s12d(tmp_path):
    duckdb = pytest.importorskip("duckdb")
    db_path = tmp_path / "completeness.db"
    con = duckdb.connect(str(db_path))
    con.execute(
        "CREATE TABLE completeness (population VARCHAR, species VARCHAR, source VARCHAR, alignment_id VARCHAR, "
        "molecule_id VARCHAR, dataset VARCHAR, run VARCHAR, complete_5p_code VARCHAR, complete_3p_code VARCHAR, "
        "read_internal_code VARCHAR, five_basis VARCHAR, three_basis VARCHAR, internal_basis VARCHAR, "
        "internal_priming_suspect BOOLEAN, tss_cluster_id VARCHAR, tes_cluster_id VARCHAR)"
    )
    con.execute("CREATE TABLE tss_cluster (population VARCHAR, species VARCHAR, cluster_id VARCHAR)")
    con.execute("CREATE TABLE tes_cluster (population VARCHAR, species VARCHAR, cluster_id VARCHAR)")
    con.execute("CREATE TABLE completeness_meta (key VARCHAR, value VARCHAR)")
    con.execute("INSERT INTO completeness_meta VALUES ('policy', '\"computed_post_c0_v1\"')")
    con.executemany("INSERT INTO completeness VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", [
        ("score", "synthetic", "ont", "r0", "m0", "dataset", "run1", "5C", "3C", "IC",
         "adapter", "polya", "exact_admitted", False, "tss1", "tes1"),
        ("score", "synthetic", "ont", "r1", "m1", "dataset", "run1", "5I", "3I", "IP",
         None, None, "sub_chain", True, None, None),
        ("score", "synthetic", "pacbio", "r2", "m2", "dataset", "run2", "5I", "3I", "IM",
         None, "a_ccs23_never_3prime", "mono_exonic", False, None, None),
        ("train_track", "synthetic", "ont", "r0", "m0", "dataset", "run1", "5I", "3I", "IX",
         None, None, "unadmitted_chain", False, None, None),
    ])
    con.execute("INSERT INTO tss_cluster VALUES ('score', 'synthetic', 'tss1')")
    con.execute("INSERT INTO tes_cluster VALUES ('score', 'synthetic', 'tes1')")
    con.close()

    comp = m.load_completeness_codes(db_path, population="score")
    o0 = obs("r0")
    o1 = obs("r1")
    o2 = obs("r2", source="PacBio", run="run2")
    o2.metadata["set_label"] = "A-CCS23"
    m.attach_completeness_codes([o0, o1, o2], comp, require_all=True)
    assert (o0.complete_5p_code, o0.complete_3p_code, o0.read_internal_code) == ("5C", "3C", "IC")
    assert (o1.complete_5p_code, o1.complete_3p_code, o1.read_internal_code) == ("5I", "3I", "IP")
    assert (o2.complete_5p_code, o2.complete_3p_code, o2.read_internal_code) == ("5I", "3I", "IM")
    m.assign_molecules([o0, o1, o2])
    s12d = m.s12d_completeness_table([o0, o1, o2], cluster_counts=comp["cluster_counts"])
    assert len(s12d) == 2
    ont_row = next(r for r in s12d if r["source"] == "ONT")
    pb_row = next(r for r in s12d if r["source"] == "PacBio")
    assert (ont_row["count_5C"], ont_row["count_5I"], ont_row["count_3C"], ont_row["count_3I"]) == (1, 1, 1, 1)
    assert (ont_row["count_IC"], ont_row["count_IP"]) == (1, 1)
    assert (ont_row["tss_cluster_count"], ont_row["tes_cluster_count"]) == (1, 1)
    assert pb_row["a_ccs23_tes_excluded"] is True and pb_row["count_IM"] == 1
    assert (pb_row["tss_cluster_count"], pb_row["tes_cluster_count"]) == (0, 0)

    # Refuses assumed_from_reference pooling and A-CCS23 3C
    bad_json = tmp_path / "assumed.json"
    bad_json.write_text(json.dumps([{"species": "synthetic", "source": "ont", "alignment_id": "r0",
                                     "complete_5p_code": "5C", "complete_3p_code": "3C",
                                     "read_internal_code": "IC", "assumed_from_reference": True}]))
    with pytest.raises(m.EvidenceError, match="assumed_from_reference"):
        m.load_completeness_codes(bad_json, population="score")

    ccs_bad = tmp_path / "ccs_bad.json"
    ccs_bad.write_text(json.dumps([{"species": "synthetic", "source": "pacbio", "dataset": "dataset",
                                    "run": "run2", "alignment_id": "r2", "complete_5p_code": "5I",
                                    "complete_3p_code": "3C", "read_internal_code": "IM"}]))
    o_ccs = obs("r2", source="PacBio", run="run2")
    o_ccs.metadata["set_label"] = "A-CCS23"
    with pytest.raises(m.EvidenceError, match="A-CCS23 cannot carry 3C"):
        m.attach_completeness_codes([o_ccs], m.load_completeness_codes(ccs_bad))


def test_c0_accession_aliases_clone_conflicts_and_pacbio_provenance():
    # Accession alias collapses older alias to newer canonical accession
    old = obs("ALIAS.1", source="EST")
    old.metadata["canonical_accession"] = "CANON.1"
    old.metadata["accession_aliases"] = ["ALIAS"]
    new = obs("CANON.2", source="EST")
    retained = m.assign_molecules([old, new])
    assert len(retained) == 1 and retained[0].alignment.read == "CANON.2"

    # Conflicting clone across different libraries fails closed
    c1 = obs("e1", source="EST", library="libA")
    c2 = obs("e2", source="EST", library="libB")
    c1.metadata["clone"] = "CLONE-42-5"
    c2.metadata["clone"] = "clone 42 3"
    with pytest.raises(m.EvidenceError, match="clone/library conflict"):
        m.assign_molecules([c1, c2])

    # PacBio polished-cluster source_molecule fails closed
    pb = obs("pb1", source="PacBio")
    pb.metadata["source_molecule"] = "cluster_001"
    with pytest.raises(m.EvidenceError, match="polished cluster"):
        m.assign_molecules([pb])


def test_a37_length_bins_p2_and_a7_sensitivities(tmp_path):
    a_short = addition(addition_id="short", locus_start=1, locus_end=500, exact_cds_match=True)
    a_med = addition(addition_id="med", locus_id="g2", locus_start=1, locus_end=2000,
                     cds_start=51, cds_end=1900, filter_pass=False, exact_cds_match=True)
    reads = [obs("e1", source="EST"), obs("e2", source="EST", library="lib2")]
    reads[1].metadata["arm"] = "min121"
    specs = [dict(species="synthetic", source="EST", dataset="dataset", run="run1", arm=arm,
                  genotype_stratum="reference", annotation_independence="independent", model_independent=True)
             for arm in ("primary", "min121")]
    rows = m.score_scopes([a_short, a_med], m.assign_molecules(reads), specs)
    bins = m.a37_length_bin_tables(rows)
    assert {r["length_bin"] for r in bins} == {"lt_1kb", "1kb_3kb"}
    short_chain = next(r for r in bins if r["length_bin"] == "lt_1kb" and r["scope"] == "EST"
                       and r["arm"] == "primary" and not r["filtered"] and r["metric"] == "chain"
                       and r["denominator"] == "all" and r["chain_reading"] == "chain_support_single_read")
    assert short_chain["mean_gene_length"] == 500
    assert short_chain["mean_intron_count_supported"] == 2

    p2 = m.p2_summary_table([a_short, a_med], {"p2_reference_alternatives": {"synthetic": 4}})
    assert p2[0]["matches_before_filter"] == 2 and p2[0]["matches_after_filter"] == 1
    assert p2[0]["retained_match_fraction"] == 0.5
    assert p2[0]["recall_before"] == 0.5 and p2[0]["recall_after"] == 0.25

    # A7 MAPQ10 sensitivity recovers MAPQ 15 read without changing primary MAPQ 20
    sam_path = tmp_path / "a7.sam"
    sam_path.write_text(sam(name="r_hi", mapq=60) + sam(name="r_lo", mapq=15))
    meta = {n: dict(library="lib", bioproject="project", genotype_stratum="reference",
                    ingestion_qc_pass=True, mapping_ambiguous=False,
                    protocol="direct_RNA", umi_status="absent") for n in ("r_hi", "r_lo")}
    spec = dict(dataset="dataset", run="run1", species="synthetic", assembly="fixture", source="ONT",
                genotype_stratum="reference", uf=False, annotation_independence="independent",
                model_independent=True, arm="primary", alignment=str(sam_path))
    role = dict(dataset="dataset", run="run1", species="synthetic", role="b1_validation_only")
    g = genome()
    prim_obs, prim_stats = m.load_run(spec, meta, g, role)
    assert prim_stats["accepted_reads"] == 1
    a7 = m.score_a7_sensitivities([a_short], [spec], {("dataset", "run1", "primary"): meta}, g,
                                  {("dataset", "run1"): role})
    mapq10 = next(r for r in a7 if r["sensitivity_arm"] == "mapq10")
    assert mapq10["accepted_reads"] == 2 and mapq10["additions_single_read_complete"] == 1


def test_c0_completeness_indexing_population_fallback_and_s12d_isolation(tmp_path):
    # 1) Conflicting duplicate records under ("run", ds, run, ident) raise EvidenceError.
    dup_run = tmp_path / "dup_run.json"
    dup_run.write_text(json.dumps([
        {"species": "synthetic", "source": "ont", "dataset": "dataset", "run": "run1",
         "alignment_id": "r0", "complete_5p_code": "5C", "complete_3p_code": "3C", "read_internal_code": "IC"},
        {"species": "synthetic", "source": "ont", "dataset": "dataset", "run": "run1",
         "alignment_id": "r0", "complete_5p_code": "5I", "complete_3p_code": "3I", "read_internal_code": "IX"},
    ]))
    with pytest.raises(m.EvidenceError, match="conflicting duplicate"):
        m.load_completeness_codes(dup_run, population="score")

    # 2) Records with (dataset, run) do NOT populate ("sp", ...) keys; other runs cannot silently match.
    run_scoped = tmp_path / "run_scoped.json"
    run_scoped.write_text(json.dumps([
        {"species": "synthetic", "source": "ont", "dataset": "dataset", "run": "run1",
         "alignment_id": "r0", "complete_5p_code": "5C", "complete_3p_code": "3C", "read_internal_code": "IC"},
    ]))
    comp_run = m.load_completeness_codes(run_scoped, population="score")
    assert ("run", "dataset", "run1", "r0") in comp_run["by_key"]
    assert ("sp", "synthetic", "ont", "r0") not in comp_run["by_key"]
    with pytest.raises(m.EvidenceError, match="missing C0 completeness code"):
        m.attach_completeness_codes([obs("r0", run="run2")], comp_run, require_all=True)

    # 3) Conflicting records lacking (dataset, run) mark species-level key ambiguous and fail on attach.
    sp_conflict = tmp_path / "sp_conflict.json"
    sp_conflict.write_text(json.dumps([
        {"species": "synthetic", "source": "ont",
         "alignment_id": "r0", "complete_5p_code": "5C", "complete_3p_code": "3C", "read_internal_code": "IC"},
        {"species": "synthetic", "source": "ont",
         "alignment_id": "r0", "complete_5p_code": "5I", "complete_3p_code": "3I", "read_internal_code": "IX"},
    ]))
    comp_sp = m.load_completeness_codes(sp_conflict, population="score")
    with pytest.raises(m.EvidenceError, match="ambiguous C0 completeness key"):
        m.attach_completeness_codes([obs("r0")], comp_sp, require_all=False)

    # 4) Loaded completeness artifact with zero matching rows must NOT fall back to inline o.metadata.
    empty_comp = tmp_path / "empty_comp.json"
    empty_comp.write_text(json.dumps({
        "population": "score",
        "records": [
            {"species": "synthetic", "source": "ont", "dataset": "dataset", "run": "run1",
             "population": "train_track", "alignment_id": "r0",
             "complete_5p_code": "5I", "complete_3p_code": "3I", "read_internal_code": "IX"},
        ],
    }))
    comp_empty = m.load_completeness_codes(empty_comp, population="score")
    assert comp_empty["by_key"] == {}
    o_inline = obs("r0")
    o_inline.metadata.update(complete_5p_code="5C", complete_3p_code="3C", read_internal_code="IC")
    with pytest.raises(m.EvidenceError, match="missing C0 completeness code"):
        m.attach_completeness_codes([o_inline], comp_empty, require_all=True)

    # 5) purpose="b1" refuses completeness_population != "score".
    b1_dir = tmp_path / "b1_bad_pop"
    b1_dir.mkdir()
    p_b1, cfg_b1 = make_b1_inputs(b1_dir)
    cfg_b1["completeness_population"] = "train_track"
    p_b1.write_text(json.dumps(cfg_b1))
    with pytest.raises(m.EvidenceError, match="completeness_population='score'"):
        m.execute(p_b1, b1_dir / "out")
    assert not (b1_dir / "out").exists()

    # 6) s12d_completeness_table reports 0 for non-A-CCS23 library lacking cluster IDs (no species fallback).
    o_empty_ids = obs("r_empty", library="lib_empty")
    o_empty_ids.complete_5p_code = "5I"
    o_empty_ids.complete_3p_code = "3I"
    o_empty_ids.read_internal_code = "IP"
    o_empty_ids.completeness_meta = {"three_basis": None, "internal_priming_suspect": False,
                                     "tss_cluster_id": None, "tes_cluster_id": None}
    s12d = m.s12d_completeness_table([o_empty_ids], cluster_counts={"synthetic": {"tss": 9, "tes": 11}})
    assert len(s12d) == 1
    assert (s12d[0]["tss_cluster_count"], s12d[0]["tes_cluster_count"]) == (0, 0)
