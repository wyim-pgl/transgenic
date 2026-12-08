"""Unit and end-to-end synthetic tests for Wang 2020 B73-only FLNC selector (#7)."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "revision/scripts/evidence"
SCRIPT = SCRIPTS_DIR / "select_wang2020_b73_flnc.py"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import select_wang2020_b73_flnc as sel  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_fasta(path: Path) -> list[tuple[str, str]]:
    text = gzip.decompress(path.read_bytes()).decode() if path.suffix == ".gz" else path.read_text()
    records = []
    header = None
    seq = []
    for line in text.splitlines():
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(seq)))
            header = line[1:]
            seq = []
        else:
            seq.append(line)
    if header is not None:
        records.append((header, "".join(seq)))
    return records


@pytest.mark.parametrize(
    "col,expected",
    [
        ("B73", "b73"),
        ("B73_root", "b73"),
        ("B73_embryo", "b73"),
        ("B73_endosperm", "b73"),
        ("B73rep1", "b73"),
        ("Mo17", "non_b73"),
        ("Mo17_root", "non_b73"),
        ("Ki11_embryo", "non_b73"),
        ("B73xMo17", "hybrid"),
        ("Mo17xB73", "hybrid"),
        ("B73xKi11_endosperm", "hybrid"),
        ("Ki11xB73_root", "hybrid"),
        ("F1_embryo", "hybrid"),
        ("BxK_root", "hybrid"),
        ("KxB_endosperm", "hybrid"),
        ("hybrid_pool", "hybrid"),
        ("B73_Mo17", "hybrid"),
        ("B73_unknown", "unknown"),
        ("ambig_sample", "unknown"),
        ("other_line", "unknown"),
    ],
)
def test_classify_sample_column_rules(col, expected):
    assert sel.classify_sample_column(col) == expected


def test_classify_sample_column_explicit_map():
    smap = {"bc01": "b73", "bc02": "Mo17_root", "bc03": "hybrid"}
    assert sel.classify_sample_column("bc01", smap) == "b73"
    assert sel.classify_sample_column("bc02", smap) == "non_b73"
    assert sel.classify_sample_column("bc03", smap) == "hybrid"


def test_parse_demux_counts_csv_and_tsv(tmp_path):
    csv_path = tmp_path / "demux.txt"
    csv_path.write_text(
        "id,B73_root,B73_embryo,Mo17_root,B73xMo17,other_col\n"
        "PB.1.1,3,2,0,0,0\n"
        "PB.1.2,0,0,4,0,0\n"
        "PB.2.1,0,0,0,5,0\n"
        "PB.3.1,2,0,1,0,0\n"
        "PB.4.1,1,0,0,0,1\n"
        "PB.5.1,0,0,0,0,0\n"
    )
    tbl = sel.parse_demux_counts(csv_path)
    assert tbl.rows["PB.1.1"].stratum == sel.STRATUM_B73_ONLY
    assert tbl.rows["PB.1.2"].stratum == sel.STRATUM_NON_B73
    assert tbl.rows["PB.2.1"].stratum == sel.STRATUM_HYBRID
    assert tbl.rows["PB.3.1"].stratum == sel.STRATUM_AMBIGUOUS
    assert tbl.rows["PB.4.1"].stratum == sel.STRATUM_AMBIGUOUS
    assert tbl.rows["PB.5.1"].stratum == sel.STRATUM_ZERO_COUNT
    assert tbl.counts_by_stratum == {
        sel.STRATUM_B73_ONLY: 1,
        sel.STRATUM_NON_B73: 1,
        sel.STRATUM_HYBRID: 1,
        sel.STRATUM_AMBIGUOUS: 2,
        sel.STRATUM_ZERO_COUNT: 1,
    }
    assert tbl.fl_counts_by_group == {"b73": 8, "non_b73": 5, "hybrid": 5, "unknown": 1}

    # TSV equivalent
    tsv_path = tmp_path / "demux.tsv"
    tsv_path.write_text(csv_path.read_text().replace(",", "\t"))
    tbl2 = sel.parse_demux_counts(tsv_path)
    assert tbl2.counts_by_stratum == tbl.counts_by_stratum


@pytest.mark.parametrize(
    "bad_content",
    [
        "",
        "sampleA,B73\nPB.1.1,1\n",
        "id,B73\nPB.1.1,1\nPB.1.1,2\n",
        "id,B73\nPB.1.1,-1\n",
        "id,B73\nPB.1.1,abc\n",
    ],
)
def test_parse_demux_counts_fails_closed(tmp_path, bad_content):
    p = tmp_path / "bad.txt"
    p.write_text(bad_content)
    with pytest.raises(ValueError):
        sel.parse_demux_counts(p)


def test_parse_gff_isoforms_gtf_and_gff3(tmp_path):
    gff = tmp_path / "test.gff"
    gff.write_text(
        "##gff-version 3\n"
        '1\tPacBio\ttranscript\t100\t500\t.\t+\t.\tgene_id "PB.1"; transcript_id "PB.1.1";\n'
        '1\tPacBio\texon\t100\t200\t.\t+\t.\tgene_id "PB.1"; transcript_id "PB.1.1";\n'
        '1\tPacBio\texon\t300\t500\t.\t+\t.\tgene_id "PB.1"; transcript_id "PB.1.1";\n'
        "1\tPacBio\tmRNA\t600\t900\t.\t-\t.\tID=PB.2.1;Parent=PB.2;reads=r_gff1,r_gff2\n"
        "1\tPacBio\texon\t600\t900\t.\t-\t.\tID=ex1;Parent=PB.2.1\n"
    )
    summary = sel.parse_gff_isoforms(gff)
    assert set(summary.transcripts) == {"PB.1.1", "PB.2.1"}
    assert summary.transcripts["PB.1.1"]["exon_count"] == 2
    assert summary.exon_count == 3
    assert summary.read_to_isoforms["r_gff1"] == {"PB.2.1"}
    assert summary.read_to_isoforms["r_gff2"] == {"PB.2.1"}


def test_end_to_end_b73_selection_stratification_and_provenance(tmp_path):
    demux = tmp_path / "F1maize.FINAL.demux_FL_count.txt"
    demux.write_text(
        "id,B73_root,B73_embryo,Mo17_root,Ki11_endosperm,B73xMo17_F1\n"
        "PB.1.1,4,1,0,0,0\n"   # b73_only
        "PB.1.2,0,0,3,0,0\n"   # non_b73 (Mo17)
        "PB.2.1,0,0,0,2,0\n"   # non_b73 (Ki11)
        "PB.3.1,0,0,0,0,5\n"   # hybrid (F1)
        "PB.4.1,2,0,2,0,0\n"   # ambiguous (shared B73 + Mo17)
        "PB.5.1,0,0,0,0,0\n"   # zero_count
        "PB.6.1,1,0,0,0,0\n"   # b73_only (via GFF reads=)
    )

    gff = tmp_path / "F1maize.FINAL.gff"
    gff.write_text(
        "#gff\n"
        '1\tPacBio\ttranscript\t10\t200\t.\t+\t.\tgene_id "PB.1"; transcript_id "PB.1.1";\n'
        '1\tPacBio\texon\t10\t200\t.\t+\t.\tgene_id "PB.1"; transcript_id "PB.1.1";\n'
        '1\tPacBio\ttranscript\t300\t500\t.\t+\t.\tgene_id "PB.1"; transcript_id "PB.1.2";\n'
        '1\tPacBio\ttranscript\t600\t900\t.\t+\t.\tgene_id "PB.6"; transcript_id "PB.6.1"; reads=r_gff_b73\n'
        '1\tPacBio\texon\t600\t900\t.\t+\t.\tgene_id "PB.6"; transcript_id "PB.6.1";\n'
    )

    read_stat = tmp_path / "read_stat.txt"
    read_stat.write_text(
        "id\tpbid\n"
        "r_b73_stat\tPB.1.1\n"
        "r_mo17_stat\tPB.1.2\n"
        "r_ki11_stat\tPB.2.1\n"
        "r_hybrid_stat\tPB.3.1\n"
        "r_shared_stat\tPB.4.1\n"
        "r_zero_stat\tPB.5.1\n"
        "r_multi_conflict\tPB.1.1\n"
        "r_multi_conflict\tPB.1.2\n"
        "r_hdr_conflict\tPB.1.1\n"
    )

    barcode_map = tmp_path / "barcodes.tsv"
    barcode_map.write_text("barcode\tsample\nbc_b73\tB73_endosperm\nbc_mo17\tMo17_leaf\n")

    flnc = tmp_path / "F1maize.INTERMEDIATE.flnc.fastq.gz"
    fastq_records = [
        ("r_b73_stat m54/1/ccs", "ACGTACGT"),                    # KEEP: b73_only via read_stat PB.1.1
        ("r_gff_b73 m54/2/ccs", "GGGGCCCC"),                     # KEEP: b73_only via GFF reads= PB.6.1
        ("r_b73_hdr m54/3/ccs sample=B73_root", "TTTTAAAA"),     # KEEP: b73_only via header sample
        ("r_b73_bc m54/4/ccs primer=bc_b73", "AAAATTTT"),        # KEEP: b73_only via barcode_map
        ("r_mo17_stat m54/5/ccs", "CCCCCCCC"),                   # DROP: non_b73
        ("r_ki11_stat m54/6/ccs", "GGGGGGGG"),                   # DROP: non_b73
        ("r_hybrid_stat m54/7/ccs", "ATATATAT"),                 # DROP: hybrid
        ("r_shared_stat m54/8/ccs", "CGCGCGCG"),                 # DROP: ambiguous (shared demux)
        ("r_zero_stat m54/9/ccs", "ACACACAC"),                   # DROP: zero_count
        ("r_multi_conflict m54/10/ccs", "TGTGTGTG"),             # DROP: ambiguous (2 isoforms)
        ("r_hdr_conflict m54/11/ccs sample=Mo17_root", "AGAGAGAG"),  # DROP: ambiguous (header conflict)
        ("r_mo17_bc m54/12/ccs primer=bc_mo17", "CTCTCTCT"),     # DROP: non_b73 via barcode_map
        ("r_unknown_hdr m54/13/ccs sample=mystery", "GAGAGAGA"), # DROP: ambiguous (unknown sample)
        ("r_unmatched m54/14/ccs", "TCAGTCAG"),                  # DROP: unmatched
    ]
    with gzip.open(flnc, "wt") as fh:
        for hdr, seq in fastq_records:
            fh.write(f"@{hdr}\n{seq}\n+\n{'I' * len(seq)}\n")

    out_b73 = tmp_path / "out" / "F1maize.b73_only.fa.gz"
    out_strat = tmp_path / "out" / "F1maize.all_stratified.tsv"
    out_pooled = tmp_path / "out" / "F1maize.all_stratified.fa.gz"
    out_b73_gff = tmp_path / "out" / "F1maize.b73_only.gff"
    out_prov = tmp_path / "out" / "F1maize.provenance.json"

    prov = sel.select_wang2020_b73_flnc(
        flnc_path=flnc,
        demux_path=demux,
        out_b73_path=out_b73,
        out_stratified_path=out_strat,
        out_provenance_path=out_prov,
        gff_path=gff,
        read_stat_path=read_stat,
        barcode_map_path=barcode_map,
        out_pooled_path=out_pooled,
        out_b73_gff_path=out_b73_gff,
        command=["select_wang2020_b73_flnc.py", "--flnc", str(flnc)],
    )

    # Check primary B73-only FASTA contains strictly the 4 B73-only reads
    kept = _parse_fasta(out_b73)
    assert [h.split()[0] for h, _ in kept] == [
        "r_b73_stat", "r_gff_b73", "r_b73_hdr", "r_b73_bc"
    ]
    assert [s for _, s in kept] == ["ACGTACGT", "GGGGCCCC", "TTTTAAAA", "AAAATTTT"]

    # Check retained all-record stratified artifacts
    pooled = _parse_fasta(out_pooled)
    assert len(pooled) == len(fastq_records)
    with out_strat.open() as fh:
        strat_rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(strat_rows) == len(fastq_records)
    by_id = {r["read_id"]: r for r in strat_rows}
    assert by_id["r_b73_stat"]["stratum"] == "b73_only"
    assert by_id["r_b73_stat"]["selected_b73"] == "true"
    assert by_id["r_mo17_stat"]["stratum"] == "non_b73"
    assert by_id["r_hybrid_stat"]["stratum"] == "hybrid"
    assert by_id["r_shared_stat"]["stratum"] == "ambiguous"
    assert by_id["r_multi_conflict"]["stratum"] == "ambiguous"
    assert by_id["r_hdr_conflict"]["stratum"] == "ambiguous"
    assert by_id["r_zero_stat"]["stratum"] == "zero_count"
    assert by_id["r_unmatched"]["stratum"] == "unmatched"
    for r in strat_rows:
        if r["read_id"] not in {"r_b73_stat", "r_gff_b73", "r_b73_hdr", "r_b73_bc"}:
            assert r["selected_b73"] == "false"

    # Check B73-only GFF excludes PB.1.2
    b73_gff_text = out_b73_gff.read_text()
    assert "PB.1.1" in b73_gff_text
    assert "PB.6.1" in b73_gff_text
    assert "PB.1.2" not in b73_gff_text

    # Check summary & provenance SHA-256 hashes
    summary = prov["selection_summary"]
    assert summary["total_input_reads"] == 14
    assert summary["selected_b73_reads"] == 4
    assert summary["excluded_reads"] == 10
    assert summary["unmatched_records"] == 1
    assert summary["counts_by_stratum"] == {
        "b73_only": 4,
        "non_b73": 3,
        "hybrid": 1,
        "ambiguous": 4,
        "zero_count": 1,
        "unmatched": 1,
    }
    assert prov["invariants"]["all_records_accounted_for"] is True
    assert prov["invariants"]["only_b73_only_admitted"] is True
    assert prov["gff_summary"] == {
        "total_transcripts": 3,
        "total_genes": 2,
        "total_exons": 2,
        "matched_in_demux": 3,
        "gff_only_isoforms": 0,
        "demux_only_isoforms": 4,
        "b73_only_isoforms": 2,
    }
    loaded_prov = json.loads(out_prov.read_text())
    assert loaded_prov["inputs"]["flnc"]["sha256"] == _sha256(flnc)
    assert loaded_prov["inputs"]["demux"]["sha256"] == _sha256(demux)
    assert loaded_prov["inputs"]["gff"]["sha256"] == _sha256(gff)
    assert loaded_prov["outputs"]["b73_fasta"]["sha256"] == _sha256(out_b73)
    assert loaded_prov["outputs"]["stratified_tsv"]["sha256"] == _sha256(out_strat)
    assert loaded_prov["outputs"]["pooled_fasta"]["sha256"] == _sha256(out_pooled)
    assert loaded_prov["outputs"]["b73_gff"]["sha256"] == _sha256(out_b73_gff)

    # Check determinism across repeated runs (byte-identical FASTA and TSV)
    out_b73_2 = tmp_path / "out2" / "F1maize.b73_only.fa.gz"
    out_strat_2 = tmp_path / "out2" / "F1maize.all_stratified.tsv"
    out_prov_2 = tmp_path / "out2" / "F1maize.provenance.json"
    sel.select_wang2020_b73_flnc(
        flnc_path=flnc,
        demux_path=demux,
        out_b73_path=out_b73_2,
        out_stratified_path=out_strat_2,
        out_provenance_path=out_prov_2,
        gff_path=gff,
        read_stat_path=read_stat,
        barcode_map_path=barcode_map,
    )
    assert out_b73.read_bytes() == out_b73_2.read_bytes()
    assert out_strat.read_bytes() == out_strat_2.read_bytes()


def test_duplicate_read_ids_and_malformed_fastq_fail_closed(tmp_path):
    demux = tmp_path / "demux.txt"
    demux.write_text("id,B73_root\nPB.1.1,1\n")

    dup_fa = tmp_path / "dup.fa"
    dup_fa.write_text(">r1 sample=B73_root\nACGT\n>r1 sample=B73_root\nTGCA\n")
    out_b73 = tmp_path / "out.fa"
    with pytest.raises(ValueError, match="duplicate read ID"):
        sel.select_wang2020_b73_flnc(
            flnc_path=dup_fa,
            demux_path=demux,
            out_b73_path=out_b73,
            out_stratified_path=tmp_path / "s.tsv",
            out_provenance_path=tmp_path / "p.json",
        )
    assert not out_b73.exists()
    assert not list(tmp_path.glob("*.tmp"))

    bad_fq = tmp_path / "bad.fq"
    bad_fq.write_text("@r1\nACGT\n+\nII\n")
    with pytest.raises(ValueError, match="malformed FASTQ"):
        list(sel.iter_flnc_records(bad_fq))


def test_cli_subprocess_and_require_nonempty(tmp_path):
    demux = tmp_path / "demux.txt"
    demux.write_text("id,B73_root,Mo17_root\nPB.1.1,0,3\n")
    flnc = tmp_path / "reads.fa"
    flnc.write_text(">r1 pbid=PB.1.1\nACGTACGT\n")
    out_b73 = tmp_path / "b73.fa"

    res_fail = subprocess.run(
        [
            sys.executable, str(SCRIPT),
            "--flnc", str(flnc),
            "--demux", str(demux),
            "--out-b73", str(out_b73),
            "--require-nonempty",
        ],
        capture_output=True, text=True, check=False,
    )
    assert res_fail.returncode == 2
    assert "zero B73-only reads selected" in res_fail.stderr
    assert out_b73.read_text() == ""

    # Now add a B73 read and verify rc=0 and default sidecar paths
    flnc.write_text(">r1 pbid=PB.1.1\nACGTACGT\n>r2 sample=B73_root\nTTTTGGGG\n")
    res_ok = subprocess.run(
        [
            sys.executable, str(SCRIPT),
            "--flnc", str(flnc),
            "--demux", str(demux),
            "--out-b73", str(out_b73),
            "--require-nonempty",
        ],
        capture_output=True, text=True, check=False,
    )
    assert res_ok.returncode == 0, res_ok.stderr
    assert _parse_fasta(out_b73) == [("r2 sample=B73_root", "TTTTGGGG")]
    assert (tmp_path / "b73.stratified.tsv").is_file()
    assert (tmp_path / "b73.provenance.json").is_file()


def test_conflicting_header_genotypes_marked_ambiguous_not_b73(tmp_path):
    demux_path = tmp_path / "demux.txt"
    demux_path.write_text("id,B73_root,Mo17_root\nPB.1.1,2,0\n")
    demux = sel.parse_demux_counts(demux_path)
    barcode_map = {"bc_b73": "B73_root", "bc_mo17": "Mo17_root"}

    for hdr in (
        "r1 sample=B73 genotype=Mo17",
        "r1 sample=B73 sample=Mo17",
        "r1|B73|Mo17",
        "r1|Mo17|B73",
        "r1|B73 sample=Mo17",
        "r1 sample=B73 primer=bc_mo17",
        "r1|B73|Mo17 pbid=PB.1.1",
        "r1 sample=B73 genotype=Mo17 pbid=PB.99.1",
    ):
        meta = sel.extract_header_metadata(hdr, demux, barcode_map=barcode_map)
        assert meta["header_group"] == "conflict", hdr
        dec = sel.classify_flnc_read(hdr.split()[0], hdr, demux, barcode_map=barcode_map)
        assert dec.stratum == sel.STRATUM_AMBIGUOUS, hdr
        assert dec.selected_b73 is False, hdr
        assert dec.reason == "conflicting_header_genotypes", hdr

    # Consistent multi-clue B73 headers still admit B73
    ok_dec = sel.classify_flnc_read("r_ok|B73_root", "r_ok|B73_root sample=B73_embryo", demux)
    assert ok_dec.stratum == sel.STRATUM_B73_ONLY
    assert ok_dec.selected_b73 is True


def test_gff_genotype_conflict_blocks_header_b73_when_isoform_not_in_demux(tmp_path):
    demux_path = tmp_path / "demux.txt"
    demux_path.write_text("id,B73_root,Mo17_root\nPB.1.1,2,0\n")
    demux = sel.parse_demux_counts(demux_path)

    gff_path = tmp_path / "isoforms.gff"
    gff_path.write_text(
        '1\tPacBio\ttranscript\t1\t100\t.\t+\t.\tgene_id "PB.99"; transcript_id "PB.99.1"; genotype "Mo17";\n'
        '1\tPacBio\ttranscript\t200\t300\t.\t+\t.\tgene_id "PB.98"; transcript_id "PB.98.1"; genotype "B73"; sample "Mo17";\n'
    )
    gff = sel.parse_gff_isoforms(gff_path)

    for hdr in ("r_hdr1 pbid=PB.99.1 sample=B73_root", "r_hdr2 pbid=PB.98.1 sample=B73_root"):
        dec = sel.classify_flnc_read(hdr.split()[0], hdr, demux, gff=gff)
        assert dec.stratum == sel.STRATUM_AMBIGUOUS, hdr
        assert dec.selected_b73 is False, hdr
        assert dec.reason == "gff_genotype_conflict", hdr


def test_out_b73_gff_without_gff_fails_before_replacing_outputs(tmp_path):
    demux = tmp_path / "demux.txt"
    demux.write_text("id,B73_root\nPB.1.1,2\n")
    flnc = tmp_path / "reads.fa"
    flnc.write_text(">r1 sample=B73_root\nACGTACGT\n")

    out_b73 = tmp_path / "b73.fa"
    out_strat = tmp_path / "strat.tsv"
    out_pooled = tmp_path / "pooled.fa"
    out_b73.write_text("KEEP_B73\n")
    out_strat.write_text("KEEP_STRAT\n")
    out_pooled.write_text("KEEP_POOLED\n")

    with pytest.raises(ValueError, match="--out-b73-gff requires --gff"):
        sel.select_wang2020_b73_flnc(
            flnc_path=flnc,
            demux_path=demux,
            out_b73_path=out_b73,
            out_stratified_path=out_strat,
            out_provenance_path=tmp_path / "prov.json",
            gff_path=None,
            out_pooled_path=out_pooled,
            out_b73_gff_path=tmp_path / "b73.gff",
        )

    assert out_b73.read_text() == "KEEP_B73\n"
    assert out_strat.read_text() == "KEEP_STRAT\n"
    assert out_pooled.read_text() == "KEEP_POOLED\n"
    assert not list(tmp_path.glob(".*.tmp"))
