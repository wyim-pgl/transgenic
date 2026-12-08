"""End-to-end tests for WP2b evlabel (14-class labels, float32 weights, exclusions, A50.2 isolation)."""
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
np = pytest.importorskip("numpy")

from transgenic.evidence import b6_corpus_repair as CR
from transgenic.evidence import b6_evlabel as EL
from transgenic.evidence import b6_protein_placement as PP
from transgenic.evidence import c0_schema as CS
from transgenic.evidence import leakage as LK


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_sidecar(path: Path) -> str:
    sha = _sha256_file(path)
    Path(f"{path}.sha256").write_text(f"{sha}  {path.name}\n")
    return sha


def _revcomp(seq: str) -> str:
    return seq.translate(str.maketrans("ACGTNacgtn", "TGCANtgcan"))[::-1]


def _build_synthetic_suite(tmp_path: Path):
    species = "Athaliana"
    L = 1000
    fwd_seq = list("ACGT" * (L // 4))
    # N-mask [400, 420) for testing cells_dropped_masked_dna in the valid tile
    for i in range(400, 420):
        fwd_seq[i] = "N"
    seq_fwd = "".join(fwd_seq)
    seq_rc = _revcomp(seq_fwd)

    # Synthetic genome FASTA + GFF3 defining the reference CDS/UTR locus
    fasta_p = tmp_path / "genome.fa"
    fasta_p.write_text(f">Chr1\n{seq_fwd}\n")
    gff_p = tmp_path / "genes.gff3"
    gff_p.write_text(
        "Chr1\tsynth\tgene\t61\t290\t.\t+\t.\tID=G1\n"
        "Chr1\tsynth\tmRNA\t61\t290\t.\t+\t.\tID=G1.1;Parent=G1\n"
        "Chr1\tsynth\tfive_prime_UTR\t61\t100\t.\t+\t.\tID=u5;Parent=G1.1\n"
        "Chr1\tsynth\tCDS\t101\t145\t.\t+\t0\tID=c1;Parent=G1.1\n"
        "Chr1\tsynth\tCDS\t200\t245\t.\t+\t0\tID=c2;Parent=G1.1\n"
        "Chr1\tsynth\tthree_prime_UTR\t246\t290\t.\t+\t.\tID=u3;Parent=G1.1\n"
    )
    gc = LK.load_build_b5().gc
    parsed_genes = list(gc.parse_gff3(gff_p.read_text().splitlines()))
    assert len(parsed_genes) == 1
    cds_iv = sorted((f.start1 - 1, f.end1) for f in parsed_genes[0].transcripts["G1.1"] if f.type == "CDS")
    assert cds_iv == [(100, 145), (199, 245)]

    # Roles TSV (A-ONT2 required by b6_roles; plus our synthetic EST/ONT/PacBio/b6_score runs)
    roles_p = tmp_path / "roles.tsv"
    roles_p.write_text(
        "dataset\trun\tspecies\troles_file\trole\tset_label\tb6_input\tb6_score\tb6_input_scope\tbasis\n"
        "ont/Athaliana_cui2020_PRJNA594286\tSRR10611193\tAthaliana\tf\tc2_training_eligible\tA-ONT2\ttrue\tfalse\ttracks+chains\tinput\n"
        "ont/Athaliana_cui2020_PRJNA594286\tSRR10611194\tAthaliana\tf\tc2_training_eligible\tA-ONT2\ttrue\tfalse\ttracks+chains\tinput\n"
        "ont/Athaliana_cui2020_PRJNA594286\tSRR10611195\tAthaliana\tf\tc2_training_eligible\tA-ONT2\ttrue\tfalse\ttracks+chains\tinput\n"
        "est/Athaliana\test.fa.gz\tAthaliana\tf\tc2_training_eligible\tA-EST\ttrue\tfalse\ttracks+chains\tinput\n"
        "pacbio/Athaliana\tpb_run\tAthaliana\tf\tc2_training_eligible\tA-PB\ttrue\tfalse\ttracks+chains\tinput\n"
        "ont/Athaliana_FLIC_PRJNA1087576\tSRR28341943\tAthaliana\tf\tb1_validation_only\tA-ONT1\tfalse\ttrue\t-\tscore\n"
    )
    _write_sidecar(roles_p)

    # Corpus DB (tiles: 1=train fwd, 2=train rc, 3=valid fwd, 4=test fwd)
    corpus_p = tmp_path / "corpus.db"
    ccon = duckdb.connect(str(corpus_p))
    ccon.execute("CREATE TABLE build_manifest (species_id VARCHAR)")
    ccon.execute("INSERT INTO build_manifest VALUES (?)", [species])
    ccon.execute("CREATE TABLE tile_blocks (species_id VARCHAR, chromosome VARCHAR, start0 INTEGER, end0 INTEGER, split VARCHAR)")
    ccon.execute("INSERT INTO tile_blocks VALUES (?, 'Chr1', 0, ?, 'train')", [species, L])
    ccon.execute(
        "CREATE TABLE geneList (rn INTEGER, species_id VARCHAR, chromosome VARCHAR, "
        "start BIGINT, fin BIGINT, is_rc BOOLEAN, split VARCHAR, sequence VARCHAR)"
    )
    ccon.executemany(
        "INSERT INTO geneList VALUES (?,?,?,?,?,?,?,?)",
        [
            (1, species, "Chr1", 0, L, False, "train", seq_fwd),
            (2, species, "Chr1", 0, L, True, "train", seq_rc),
            (3, species, "Chr1", 0, L, False, "valid", seq_fwd),
            (4, species, "Chr1", 0, L, False, "test", seq_fwd),
        ],
    )
    ccon.close()
    corpus_sha = _sha256_file(corpus_p)
    base_sha = "1" * 64
    interval_sha = "2" * 64
    freeze_p = tmp_path / "freeze.json"
    freeze_p.write_text(json.dumps({
        "rule_id": CR.RULE_ID,
        "base_sha256": base_sha,
        "out_sha256": corpus_sha,
        "interval_manifest_sha256": {species: interval_sha},
    }))

    # Merged C0 DB
    merged_p = tmp_path / "merged.db"
    mcon = duckdb.connect(str(merged_p))
    CS.create_schema(mcon, merged=True, data_primary_keys=True)
    prov_sha = "3" * 64
    for src in ("est", "ont", "pacbio", "protein"):
        mcon.execute("INSERT INTO merge_manifest VALUES (?,?,?,?)", [f"/tmp/{src}.db", prov_sha, species, src])
        mcon.executemany(
            "INSERT INTO c0_provenance VALUES (?,?,?,?)",
            [
                (species, src, "inputs", json.dumps({"corpus": {"sha256": base_sha}})),
                (species, src, "leakage_intervals_sha256", json.dumps("4" * 64)),
                (species, src, "interval_manifest_sha256", json.dumps(interval_sha)),
                (species, src, "completeness_codes", json.dumps({"policy": "null_not_computed_at_c0"})),
            ],
        )
        mcon.execute("INSERT INTO c0_qc VALUES (?,?,?,?)", [species, src, "leakage_nonzero", 0.0])
    mcon.execute(
        "INSERT INTO c0_meta VALUES ('exhaustiveness', ?)",
        [json.dumps({species: {"by_source": {
            "est": {"molecules": 100, "below_cap": 100},
            "ont": {"molecules": 100, "below_cap": 100},
            "pacbio": {"molecules": 100, "below_cap": 100},
        }}})],
    )

    # Molecule members:
    # - est1..3: eligible train_track (library L1, reference) -> gives 3 junction units on (145, 199)
    # - est_min121: eligible arm='min121' (must be ignored by evlabel)
    # - est_tte: train_tiles_excluded=True at [380, 440) (valid tile only, masked N at 400..420)
    # - est_held: excluded_heldout (must be ignored everywhere)
    # - ont_nonref: known_nonreference at [500, 540) -> genotype g=0.5
    # - ont_ret: spans intron [145, 199] with 1 spanning molecule (<3) while junction has 3 units -> retained_intron (0.25)
    # - ont_score: b6_score (A-ONT1) even if mislabeled training_eligible/train_track -> dropped (molecules_dropped_b6_score)
    # - ont_val: role='validation_only' at [960, 990) -> excluded from evlabel everywhere
    # - pb1: pacbio eligible at [500, 540) (reference) -> overrides ont_nonref via max() in to_dense
    # - prot_o1, prot_o2: 2 distinct protein organisms on G1 CDS [(100,145),(199,245)]
    # - prot_inc: incomplete ORF protein at [600, 640)
    members = [
        (species, "est", "est/Athaliana", "est.fa.gz", "L1", "reference", "training_eligible", False, prov_sha,
         "me1", "mol_est1", "re1", "re1", "re1", 1, None, None, "bp", "u", False, "train_track", False, None),
        (species, "est", "est/Athaliana", "est.fa.gz", "L1", "reference", "training_eligible", False, prov_sha,
         "me2", "mol_est2", "re2", "re2", "re2", 1, None, None, "bp", "u", False, "train_track", False, None),
        (species, "est", "est/Athaliana", "est.fa.gz", "L1", "reference", "training_eligible", False, prov_sha,
         "me3", "mol_est3", "re3", "re3", "re3", 1, None, None, "bp", "u", False, "train_track", False, None),
        (species, "est", "est/Athaliana", "est.fa.gz", "L1", "reference", "training_eligible", False, prov_sha,
         "me_m121", "mol_est_m121", "re_m", "re_m", "re_m", 1, None, None, "bp", "u", False, "train_track", False, None),
        (species, "est", "est/Athaliana", "est.fa.gz", "L1", "reference", "training_eligible", False, prov_sha,
         "me_tte", "mol_est_tte", "re_t", "re_t", "re_t", 1, None, None, "bp", "u", False, "train_track", True, None),
        (species, "est", "est/Athaliana", "est.fa.gz", "L1", "reference", "training_eligible", False, prov_sha,
         "me_held", "mol_est_held", "re_h", "re_h", "re_h", 1, None, None, "bp", "u", False, "excluded_heldout", False, "heldout"),
        (species, "ont", "ont/Athaliana_cui2020_PRJNA594286", "SRR10611193", "LO1", "known_nonreference", "training_eligible", False, prov_sha,
         "mo_nr", "mol_ont_nr", "ro_nr", "ro_nr", "ro_nr", 1, None, None, "bp", "u", False, "train_track", False, None),
        (species, "ont", "ont/Athaliana_cui2020_PRJNA594286", "SRR10611193", "LO1", "reference", "training_eligible", False, prov_sha,
         "mo_ret", "mol_ont_ret", "ro_ret", "ro_ret", "ro_ret", 1, None, None, "bp", "u", False, "train_track", False, None),
        (species, "ont", "ont/Athaliana_FLIC_PRJNA1087576", "SRR28341943", "LOS", "reference", "training_eligible", False, prov_sha,
         "mo_sc", "mol_ont_sc", "ro_sc", "ro_sc", "ro_sc", 1, None, None, "bp", "u", False, "train_track", False, None),
        (species, "ont", "ont/Athaliana_cui2020_PRJNA594286", "SRR10611194", "LO2", "reference", "validation_only", True, prov_sha,
         "mo_val", "mol_ont_val", "ro_val", "ro_val", "ro_val", 1, None, None, "bp", "u", False, "never", False, None),
        (species, "pacbio", "pacbio/Athaliana", "pb_run", "LP1", "reference", "training_eligible", False, prov_sha,
         "mpb1", "mol_pb1", "rpb1", "rpb1", "rpb1", 1, None, None, "bp", "u", False, "train_track", False, None),
        (species, "protein", "prot/odb", "odb12", "orgA", "not_applicable", "training_eligible", False, prov_sha,
         "mp1", "mol_p1", "orgA:1", "orgA:1", "orgA:1", 1, None, None, "bp", "u", False, "train_track", False, None),
        (species, "protein", "prot/odb", "odb12", "orgB", "not_applicable", "training_eligible", False, prov_sha,
         "mp2", "mol_p2", "orgB:1", "orgB:1", "orgB:1", 1, None, None, "bp", "u", False, "train_track", False, None),
        (species, "protein", "prot/odb", "odb12", "orgC", "not_applicable", "training_eligible", False, prov_sha,
         "mp_inc", "mol_p_inc", "orgC:1", "orgC:1", "orgC:1", 1, None, None, "bp", "u", False, "train_track", False, None),
    ]
    mcon.executemany("INSERT INTO molecule_member VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", members)

    alns = [
        (species, "est", "est/Athaliana", "est.fa.gz", "L1", "reference", "training_eligible", False, prov_sha,
         "ae1", "me1", "mol_est1", "re1", 0, "primary", 0, "Chr1", 60, 290, "+", "+", "+", 60, "85M54N91M", 176, 176, 1.0, 1.0, True, None, False, "primary", None, None, None),
        (species, "est", "est/Athaliana", "est.fa.gz", "L1", "reference", "training_eligible", False, prov_sha,
         "ae2", "me2", "mol_est2", "re2", 0, "primary", 0, "Chr1", 100, 245, "+", "+", "+", 60, "45M54N46M", 91, 91, 1.0, 1.0, True, None, False, "primary", None, None, None),
        (species, "est", "est/Athaliana", "est.fa.gz", "L1", "reference", "training_eligible", False, prov_sha,
         "ae3", "me3", "mol_est3", "re3", 0, "primary", 0, "Chr1", 100, 245, "+", "+", "+", 60, "45M54N46M", 91, 91, 1.0, 1.0, True, None, False, "primary", None, None, None),
        (species, "est", "est/Athaliana", "est.fa.gz", "L1", "reference", "training_eligible", False, prov_sha,
         "ae_m121", "me_m121", "mol_est_m121", "re_m", 0, "primary", 0, "Chr1", 700, 750, "+", "+", "+", 60, "50M", 50, 50, 1.0, 1.0, True, None, False, "min121", None, None, None),
        (species, "est", "est/Athaliana", "est.fa.gz", "L1", "reference", "training_eligible", False, prov_sha,
         "ae_tte", "me_tte", "mol_est_tte", "re_t", 0, "primary", 0, "Chr1", 380, 440, "+", "+", "+", 60, "60M", 60, 60, 1.0, 1.0, True, None, False, "primary", None, None, None),
        (species, "est", "est/Athaliana", "est.fa.gz", "L1", "reference", "training_eligible", False, prov_sha,
         "ae_held", "me_held", "mol_est_held", "re_h", 0, "primary", 0, "Chr1", 800, 860, "+", "+", "+", 60, "60M", 60, 60, 1.0, 1.0, True, None, False, "primary", None, None, None),
        (species, "ont", "ont/Athaliana_cui2020_PRJNA594286", "SRR10611193", "LO1", "known_nonreference", "training_eligible", False, prov_sha,
         "ao_nr", "mo_nr", "mol_ont_nr", "ro_nr", 0, "primary", 0, "Chr1", 500, 540, "+", "+", "+", 60, "40M", 40, 40, 1.0, 1.0, True, None, False, "primary", None, None, None),
        (species, "ont", "ont/Athaliana_cui2020_PRJNA594286", "SRR10611193", "LO1", "reference", "training_eligible", False, prov_sha,
         "ao_ret", "mo_ret", "mol_ont_ret", "ro_ret", 0, "primary", 0, "Chr1", 120, 220, "+", "+", "+", 60, "100M", 100, 100, 1.0, 1.0, True, None, False, "primary", None, None, None),
        (species, "ont", "ont/Athaliana_FLIC_PRJNA1087576", "SRR28341943", "LOS", "reference", "training_eligible", False, prov_sha,
         "ao_sc", "mo_sc", "mol_ont_sc", "ro_sc", 0, "primary", 0, "Chr1", 900, 960, "+", "+", "+", 60, "60M", 60, 60, 1.0, 1.0, True, None, False, "primary", None, None, None),
        (species, "ont", "ont/Athaliana_cui2020_PRJNA594286", "SRR10611194", "LO2", "reference", "validation_only", True, prov_sha,
         "ao_val", "mo_val", "mol_ont_val", "ro_val", 0, "primary", 0, "Chr1", 960, 990, "+", "+", "+", 60, "30M", 30, 30, 1.0, 1.0, True, None, False, "primary", None, None, None),
        (species, "pacbio", "pacbio/Athaliana", "pb_run", "LP1", "reference", "training_eligible", False, prov_sha,
         "apb1", "mpb1", "mol_pb1", "rpb1", 0, "primary", 0, "Chr1", 500, 540, "+", "+", "+", 60, "40M", 40, 40, 1.0, 1.0, True, None, False, "primary", None, None, None),
        (species, "protein", "prot/odb", "odb12", "orgA", "not_applicable", "training_eligible", False, prov_sha,
         "ap1", "mp1", "mol_p1", "orgA:1", 0, "primary", 0, "Chr1", 100, 245, "+", "+", "+", 60, "45M54N46M", 91, 91, 1.0, 1.0, True, None, False, "primary", None, None, None),
        (species, "protein", "prot/odb", "odb12", "orgB", "not_applicable", "training_eligible", False, prov_sha,
         "ap2", "mp2", "mol_p2", "orgB:1", 0, "primary", 0, "Chr1", 100, 245, "+", "+", "+", 60, "45M54N46M", 91, 91, 1.0, 1.0, True, None, False, "primary", None, None, None),
        (species, "protein", "prot/odb", "odb12", "orgC", "not_applicable", "training_eligible", False, prov_sha,
         "ap_inc", "mp_inc", "mol_p_inc", "orgC:1", 0, "primary", 0, "Chr1", 600, 640, "+", "+", "+", 60, "40M", 40, 40, 1.0, 1.0, True, None, False, "primary", None, None, None),
    ]
    mcon.executemany("INSERT INTO evidence_alignment VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", alns)

    blocks = [
        (species, "est", "est/Athaliana", "est.fa.gz", "L1", "reference", "training_eligible", False, prov_sha,
         "ae1", "mol_est1", 0, 0, "Chr1", 60, 145, "+"),
        (species, "est", "est/Athaliana", "est.fa.gz", "L1", "reference", "training_eligible", False, prov_sha,
         "ae1", "mol_est1", 1, 1, "Chr1", 199, 290, "+"),
        (species, "est", "est/Athaliana", "est.fa.gz", "L1", "reference", "training_eligible", False, prov_sha,
         "ae_m121", "mol_est_m121", 0, 0, "Chr1", 700, 750, "+"),
        (species, "est", "est/Athaliana", "est.fa.gz", "L1", "reference", "training_eligible", False, prov_sha,
         "ae_tte", "mol_est_tte", 0, 0, "Chr1", 380, 440, "+"),
        (species, "est", "est/Athaliana", "est.fa.gz", "L1", "reference", "training_eligible", False, prov_sha,
         "ae_held", "mol_est_held", 0, 0, "Chr1", 800, 860, "+"),
        (species, "ont", "ont/Athaliana_cui2020_PRJNA594286", "SRR10611193", "LO1", "known_nonreference", "training_eligible", False, prov_sha,
         "ao_nr", "mol_ont_nr", 0, 0, "Chr1", 500, 540, "+"),
        (species, "ont", "ont/Athaliana_cui2020_PRJNA594286", "SRR10611193", "LO1", "reference", "training_eligible", False, prov_sha,
         "ao_ret", "mol_ont_ret", 0, 0, "Chr1", 120, 220, "+"),
        (species, "ont", "ont/Athaliana_FLIC_PRJNA1087576", "SRR28341943", "LOS", "reference", "training_eligible", False, prov_sha,
         "ao_sc", "mol_ont_sc", 0, 0, "Chr1", 900, 960, "+"),
        (species, "ont", "ont/Athaliana_cui2020_PRJNA594286", "SRR10611194", "LO2", "reference", "validation_only", True, prov_sha,
         "ao_val", "mol_ont_val", 0, 0, "Chr1", 960, 990, "+"),
        (species, "pacbio", "pacbio/Athaliana", "pb_run", "LP1", "reference", "training_eligible", False, prov_sha,
         "apb1", "mol_pb1", 0, 0, "Chr1", 500, 540, "+"),
    ]
    mcon.executemany("INSERT INTO aligned_block VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", blocks)

    # Junction observations & support (3 EST units on 145..199; 2 protein organisms on 145..199)
    j_key = "Chr1:+:145:199"
    j_obs = [
        (species, "est", "est/Athaliana", "est.fa.gz", "L1", "reference", "training_eligible", False, prov_sha,
         "joe1", "ae1", "mol_est1", 0, "Chr1", "+", 145, 199, 145, 198, 145, 199, 145, 198, "canonical", 0, True, True, j_key),
        (species, "est", "est/Athaliana", "est.fa.gz", "L1", "reference", "training_eligible", False, prov_sha,
         "joe2", "ae2", "mol_est2", 0, "Chr1", "+", 145, 199, 145, 198, 145, 199, 145, 198, "canonical", 0, True, True, j_key),
        (species, "est", "est/Athaliana", "est.fa.gz", "L1", "reference", "training_eligible", False, prov_sha,
         "joe3", "ae3", "mol_est3", 0, "Chr1", "+", 145, 199, 145, 198, 145, 199, 145, 198, "canonical", 0, True, True, j_key),
        (species, "protein", "prot/odb", "odb12", "orgA", "not_applicable", "training_eligible", False, prov_sha,
         "jop1", "ap1", "mol_p1", 0, "Chr1", "+", 145, 199, 145, 198, 145, 199, 145, 198, "canonical", 0, True, True, j_key),
        (species, "protein", "prot/odb", "odb12", "orgB", "not_applicable", "training_eligible", False, prov_sha,
         "jop2", "ap2", "mol_p2", 0, "Chr1", "+", 145, 199, 145, 198, 145, 199, 145, 198, "canonical", 0, True, True, j_key),
    ]
    mcon.executemany("INSERT INTO junction_observation VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", j_obs)
    j_sup = [
        (species, "est", "est/Athaliana", "est.fa.gz", "L1", "reference", "training_eligible", False, prov_sha,
         j_key, "mol_est1", 1, "train_track", False),
        (species, "est", "est/Athaliana", "est.fa.gz", "L1", "reference", "training_eligible", False, prov_sha,
         j_key, "mol_est2", 1, "train_track", False),
        (species, "est", "est/Athaliana", "est.fa.gz", "L1", "reference", "training_eligible", False, prov_sha,
         j_key, "mol_est3", 1, "train_track", False),
        (species, "protein", "prot/odb", "odb12", "orgA", "not_applicable", "training_eligible", False, prov_sha,
         j_key, "mol_p1", 1, "train_track", False),
        (species, "protein", "prot/odb", "odb12", "orgB", "not_applicable", "training_eligible", False, prov_sha,
         j_key, "mol_p2", 1, "train_track", False),
    ]
    mcon.executemany("INSERT INTO junction_support VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", j_sup)
    mcon.close()
    merged_sha = _write_sidecar(merged_p)

    # Protein placement supplement DB
    sup_p = tmp_path / "prot_sup.db"
    scon = duckdb.connect(str(sup_p))
    scon.execute("CREATE TABLE protein_placement (" + ", ".join(f"{c} {t}" for c, t in PP.COLUMNS) + ")")
    scon.executemany(
        f"INSERT INTO protein_placement VALUES ({','.join('?' * len(PP.COLUMNS))})",
        [
            (species, "prot/odb", "odb12", "ap1", "mp1", "mol_p1", "orgA:1", "orgA", "Chr1", "+", 100, 245, 100, 30, 0, 30,
             2, json.dumps([[100, 145, 0], [199, 245, 0]]), True, True, "inside_last_block", True, 0, 0,
             "train_track", False, None, "training_eligible", False, False, prov_sha),
            (species, "prot/odb", "odb12", "ap2", "mp2", "mol_p2", "orgB:1", "orgB", "Chr1", "+", 100, 245, 100, 30, 0, 30,
             2, json.dumps([[100, 145, 0], [199, 245, 0]]), True, True, "inside_last_block", True, 0, 0,
             "train_track", False, None, "training_eligible", False, False, prov_sha),
            (species, "prot/odb", "odb12", "ap_inc", "mp_inc", "mol_p_inc", "orgC:1", "orgC", "Chr1", "+", 600, 640, 100, 30, 5, 30,
             1, json.dumps([[600, 640, 0]]), False, True, "inside_last_block", False, 0, 0,
             "train_track", False, None, "training_eligible", False, False, prov_sha),
        ],
    )
    scon.close()
    sup_sha = _write_sidecar(sup_p)
    Path(f"{sup_p}.PROVENANCE.json").write_text(json.dumps({
        "version": PP.VERSION,
        "output_sha256": sup_sha,
        "species": species,
        "stop_convention": "inside_last_block",
        "inputs": {"merged": {"sha256": merged_sha}},
    }))

    return {
        "merged": merged_p, "supplements": [sup_p], "corpus": corpus_p,
        "freeze": freeze_p, "roles": roles_p, "L": L, "species": species,
    }


def test_evlabel_end_to_end_14_classes_weights_exclusions_and_isolation(tmp_path):
    cfg = _build_synthetic_suite(tmp_path)
    out_db = tmp_path / "evlabel_out.db"
    prov = EL.build(
        merged=cfg["merged"], supplements=cfg["supplements"],
        corpus=cfg["corpus"], freeze=cfg["freeze"], roles=cfg["roles"], out=out_db,
    )
    assert prov["consumer_policy"] == EL.CONSUMER_POLICY
    assert prov["boundary_policy"] == EL.BOUNDARY_POLICY
    assert len(prov["classes"]) == 14

    con = duckdb.connect(str(out_db), read_only=True)
    try:
        # Train tile (rn=1) and RC train tile (rn=2) and valid tile (rn=3) exist; test tile (rn=4) is excluded
        tiles = {r[0]: r for r in con.execute("SELECT rn, scope, is_rc FROM evlabel_tile ORDER BY rn").fetchall()}
        assert tiles == {1: (1, "train", False), 2: (2, "train", True), 3: (3, "valid", False)}
        with pytest.raises(EL.EvlabelError, match="test tiles are never labelled"):
            EL.to_dense(con, 4)

        labels, weights = EL.to_dense(con, 1, unit_weight=False)
        assert labels.shape == (cfg["L"], 14) and labels.dtype == np.float32
        assert weights.shape == (cfg["L"], 14) and weights.dtype == np.float32

        idx = {name: EL.class_index(name) for name in ("protein_coding_gene", "exon", "intron", "splice_donor", "splice_acceptor", "5UTR", "3UTR")}
        # 5UTR over [60, 100), 3UTR over [245, 290), stop codon [242, 245) NOT UTR
        assert np.all(labels[60:100, idx["5UTR"]] == 1.0)
        assert np.all(labels[245:290, idx["3UTR"]] == 1.0)
        assert np.all(labels[242:245, idx["3UTR"]] == 0.0)
        # CDS [100, 145) & [199, 245) labelled protein_coding_gene + exon (2 protein organisms)
        assert np.all(labels[100:145, idx["protein_coding_gene"]] == 1.0)
        assert np.all(labels[199:245, idx["protein_coding_gene"]] == 1.0)
        # Junction [145, 199) -> intron [145, 199), donor at 145, acceptor at 198
        assert np.all(labels[145:199, idx["intron"]] == 1.0)
        assert labels[145, idx["splice_donor"]] == 1.0 and labels[198, idx["splice_acceptor"]] == 1.0
        # Retained-intron-like ONT block at [145, 199): wait, at [145, 199) ont_ret is the ONLY exon span inside intron!
        assert labels[160, idx["exon"]] == 1.0
        assert weights[160, idx["exon"]] == pytest.approx(0.25)
        # At [500, 540), PacBio (1.0 * 1.0) outranks ONT nonref (0.8 * 0.5) via max()
        expected_pb_w = 1.0 + 1.0 * np.log1p(1)
        assert weights[510, idx["exon"]] == pytest.approx(expected_pb_w, rel=1e-5)

        # Exclusions verified on train tile rn=1:
        # - min121 EST at [700, 750) absent
        # - excluded_heldout EST at [800, 860) absent
        # - b6_score (A-ONT1) at [900, 960) absent
        # - validation_only at [960, 990) absent
        # - train_tiles_excluded EST at [380, 440) absent on train tile rn=1
        assert np.all(labels[700:750] == 0.0)
        assert np.all(labels[800:860] == 0.0)
        assert np.all(labels[900:990] == 0.0)
        assert np.all(labels[380:440] == 0.0)

        # On valid tile rn=3, train_tiles_excluded [380, 440) IS admitted, EXCEPT N-masked bases [400, 420)!
        v_lab, v_wt = EL.to_dense(con, 3)
        assert np.all(v_lab[380:400, idx["exon"]] == 1.0)
        assert np.all(v_lab[400:420, idx["exon"]] == 0.0)
        assert np.all(v_lab[420:440, idx["exon"]] == 1.0)

        # RC tile rn=2 mirrors [60, 100) 5UTR to [900, 940)
        rc_lab, _ = EL.to_dense(con, 2)
        assert np.all(rc_lab[900:940, idx["5UTR"]] == 1.0)

        # unit_weight=True sets all positive cells to 1.0 and neutral cells to 0.0
        u_lab, u_wt = EL.to_dense(con, 1, unit_weight=True)
        assert np.array_equal(u_lab, labels)
        assert np.all(u_wt[labels == 1.0] == 1.0)
        assert np.all(u_wt[labels == 0.0] == 0.0)

        # QC counters recorded
        qc = {(r[0], r[1], r[2]): r[3] for r in con.execute("SELECT species, source, metric, value FROM evlabel_qc").fetchall()}
        assert qc[(cfg["species"], "ont", "molecules_dropped_b6_score")] == 1.0
        assert qc[(cfg["species"], "est", "cells_dropped_masked_dna")] == 20.0
        assert qc[(cfg["species"], "_all", "tiles_test_unlabelled")] == 1.0
    finally:
        con.close()

    # A50.2 isolation policy: B6 refuses evlabel artifacts, allows regular corpus DBs, and no B6 module imports b6_evlabel
    with pytest.raises(EL.EvlabelError, match="A50.2"):
        EL.refuse_if_evlabel(out_db)
    EL.refuse_if_evlabel(cfg["corpus"])
    EL.refuse_if_evlabel(tmp_path / "nonexistent.db")
    for mod_name in ("b6_tracks.py", "b6_context.py", "b6_obs_cache.py", "b6_bindings.py", "b6_aug.py", "b6_chains.py"):
        src_text = (ROOT / "src" / "transgenic" / "evidence" / mod_name).read_text()
        assert "b6_evlabel" not in src_text


def test_evlabel_refuses_eval_only_snapshot(tmp_path):
    cfg = _build_synthetic_suite(tmp_path)
    mcon = duckdb.connect(str(cfg["merged"]))
    mcon.execute(
        "INSERT INTO c0_provenance VALUES ('Athaliana', 'est', 'policy', '\"eval_only_no_leakage_model\"')"
    )
    mcon.close()
    _write_sidecar(cfg["merged"])
    with pytest.raises(EL.EvlabelError, match="eval_only snapshot refused"):
        EL.build(
            merged=cfg["merged"], supplements=cfg["supplements"],
            corpus=cfg["corpus"], freeze=cfg["freeze"], roles=cfg["roles"],
            out=tmp_path / "evlabel_refused.db",
        )
