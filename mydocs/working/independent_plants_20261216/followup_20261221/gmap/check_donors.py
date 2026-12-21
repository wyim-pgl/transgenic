import pytest


def test_donor_query_matches_reference_and_keeps_longest(tmp_path):
    from donors import prepare
    genome = tmp_path/"donor.fa"
    genome.write_text(">one\nAAACCCGGGTTTAAACCCGGG\n>org\nAAACCC\n")
    gff = tmp_path/"donor.gff"
    gff.write_text("""one	x	gene	1	21	.	-	.	ID=donor;Name=with space
one	x	mRNA	1	21	.	-	.	ID=t;Parent=donor
one	x	CDS	1	3	.	-	0	ID=p;Parent=t;protein_id=X
one	x	CDS	7	9	.	-	0	ID=p;Parent=t;protein_id=X
one	x	mRNA	10	12	.	-	.	ID=u;Parent=donor
one	x	CDS	10	12	.	-	0	ID=q;Parent=u;protein_id=Y
org	x	region	1	6	.	+	.	ID=r;genome=chloroplast
org	x	gene	1	6	.	+	.	ID=org1
org	x	CDS	1	6	.	+	0	ID=s;Parent=org1;protein_id=Z
""")
    cds = tmp_path/"donor.cds"
    cds.write_text(">xx [protein_id=X]\nCCCTTT\n>xy [protein_id=Y]\nAAA\n>oz [protein_id=Z]\nAAACCC\n")
    out = tmp_path/"ok"
    stats = prepare("test", dict(genome=genome,gff=gff,cds=cds), out)
    assert (stats["queries"],stats["nuclear_cds"])==(1,2)
    assert (out/"reference.cds.fasta").read_text().splitlines()==[">D000001","CCCTTT"]
    record = (out/"reference.gff3").read_text().splitlines()[-1].split("\t")
    assert record[:5]==["one","donor","gene","1","21"] and "Name=D000001" in record[8]
    with pytest.raises(FileExistsError):
        prepare("test", dict(genome=genome,gff=gff,cds=cds), out)
    cds.write_text(cds.read_text().replace("CCCTTT","CCCTTA"))
    with pytest.raises(ValueError):
        prepare("test",dict(genome=genome,gff=gff,cds=cds),tmp_path/"wrong")


def test_exons_can_flank_a_shorter_cds(tmp_path):
    from donors import prepare
    (tmp_path/"f").write_text(">seq\nCCAAAGG\n")
    (tmp_path/"c").write_text(">test.g\nAAA\n")
    (tmp_path/"g").write_text("seq\tx\tgene\t1\t7\t.\t+\t.\tID=test.g;Tag=/TE\n"
                            "seq\tx\texon\t1\t7\t.\t+\t.\tParent=test.g\n")
    s=prepare("ZmaW",{"genome":tmp_path/"f","gff":tmp_path/"g","cds":tmp_path/"c"},tmp_path/"out")
    assert s["queries"]==1 and s["inside_exons"]==1


def test_pgdd_gene_coordinates_must_be_aligned_with_id_and_peptide(tmp_path):
    from donors import prepare
    (tmp_path/"b").write_text("ctg3\tone\t1\t9\t+\n")
    (tmp_path/"c").write_text(">one\nATGAAATAA\n")
    (tmp_path/"p").write_text(">one\nMK\n")
    data=dict(bed=tmp_path/"b",cds=tmp_path/"c",pep=tmp_path/"p")
    assert prepare("Ces",data,tmp_path/"out")["queries"]==1
    (tmp_path/"p").write_text(">two\nMK\n")
    with pytest.raises(ValueError):
        prepare("Ces",data,tmp_path/"bad")


@pytest.mark.parametrize("strand,expected", [("+","ACCC"),("-","GTTT")])
def test_first_transcribed_phase_does_not_trim_internal_exons(tmp_path,strand,expected):
    from donors import prepare
    g=tmp_path/"g"
    left_phase, right_phase=(2,1) if strand=="+" else (1,2)
    g.write_text(f"one\ts\tgene\t1\t9\t.\t{strand}\t.\tID=donor\n"
                 f"one\ts\tCDS\t1\t3\t.\t{strand}\t{left_phase}\tParent=donor;protein_id=pid\n"
                 f"one\ts\tCDS\t7\t9\t.\t{strand}\t{right_phase}\tParent=donor;protein_id=pid\n")
    (tmp_path/"fa").write_text(">one\nAAAGGGCCC\n")
    (tmp_path/"cds").write_text(f">xx [frame=3] [protein_id=pid]\n{expected}\n")
    result=prepare("Vvi",dict(genome=tmp_path/"fa",cds=tmp_path/"cds",gff=g),tmp_path/"dest")
    assert result["queries"]==1 and result["first_phase_trimmed"]==1


@pytest.mark.parametrize("row",[
    "ctg\ts\tmRNA\t1\t12\t.\t+\t.\tID=t;Parent=B",
    "ctg\ts\tmRNA\t1\t12\t.\t+\t.\tID=A;Parent=B",
])
def test_reject_reused_parent_names(tmp_path,row):
    from donors import from_gff
    (tmp_path/"fa").write_text(">ctg\nACGTTTAAATTC\n")
    (tmp_path/"seq").write_text(">q [protein_id=X]\nACG\n")
    body=("ctg\ts\tgene\t1\t12\t.\t+\t.\tID=A\nctg\ts\tgene\t1\t12\t.\t+\t.\tID=B\n"
          "ctg\ts\tmRNA\t1\t12\t.\t+\t.\tID=t;Parent=A\n"+row+"\n"
          "ctg\ts\tCDS\t1\t3\t.\t+\t0\tParent=t;protein_id=X\n")
    (tmp_path/"gff").write_text(body)
    with pytest.raises(ValueError):
        from_gff(dict(cds=tmp_path/"seq",genome=tmp_path/"fa",gff=tmp_path/"gff"),False)


def test_cds_must_fit_transcript_not_just_gene(tmp_path):
    from donors import from_gff
    (tmp_path/"fa").write_text(">ctg\nACGTTTAAATTC\n")
    (tmp_path/"seq").write_text(">q [protein_id=X]\nACG\n")
    (tmp_path/"gff").write_text("ctg\ts\tgene\t1\t12\t.\t+\t.\tID=A\n"
         "ctg\ts\tmRNA\t4\t12\t.\t+\t.\tID=t;Parent=A\n"
         "ctg\ts\tCDS\t1\t3\t.\t+\t0\tParent=t;protein_id=X\n")
    with pytest.raises(ValueError):
        from_gff(dict(cds=tmp_path/"seq",genome=tmp_path/"fa",gff=tmp_path/"gff"),False)
