"""Map paths, alignments, and allele tables are different units."""
import pytest


def data(folder):
    (folder/"gmap.log").write_text("GMAP version 2025-07-31 called with args: gmap.sse42 -f 2 -n 2 --ordered /ref/reference.cds.fasta\n"
                                    "No paths found for D000003\nProcessed 3 queries in 0.08 seconds\n")
    model="""a\tDB\tgene\t1\t25\t.\t+\t.\tID={q}.path{n};Name={q}
a\tDB\tmRNA\t1\t25\t.\t+\t.\tID={q}.mrna{n};Name={q};Parent={q}.path{n}
a\tDB\texon\t1\t6\t100\t+\t.\tParent={q}.mrna{n}
a\tDB\texon\t20\t25\t100\t+\t.\tParent={q}.mrna{n}
"""
    cds="a\tDB\tCDS\t2\t4\t100\t+\t0\tParent={q}.mrna{n}\n"
    rows=("#head\n"+(model+cds).format(q="D000001",n=1)+model.format(q="D000001",n=2)
          + (model+cds).format(q="D000002",n=1))
    (folder/"gmap.gff3").write_text(rows)
    (folder/"Allele.ctg.table").write_text("alt\t20\ta\t\nref\t5\ta\t\n")
    return {"D000001":("ref",5),"D000002":("alt",20),"D000003":("ref",30)}


def test_different_queries_can_share_structure_and_contig(tmp_path):
    from mapped import audit
    source=data(tmp_path)
    metrics,called = audit(tmp_path, source, {"a":25},2)
    assert called["cds"]=={("a","+",((1,4),))}
    assert called["mapped_exons"]=={("a","+",((0,6),(19,25)))}
    assert (metrics["queries"],metrics["unmapped"],metrics["mapped_queries"])==(3,1,2)
    assert (metrics["paths"],metrics["paths_without_cds"],metrics["contig_links"])==(3,1,2)
    assert metrics["multi_path"]==1 and metrics["multi_contig"]==0


@pytest.mark.parametrize("file,original,wrong",[
    ("gmap.log","D000003","D000004"),("gmap.log","Processed 3","Processed 2"),
    ("gmap.gff3","Parent=D000001.mrna1","Parent=D000009.mrna1"),
    ("gmap.gff3","Name=D000001","Name=D000002"),("gmap.gff3","CDS\t2\t4","CDS\t2\t24"),
    ("gmap.gff3","exon\t20\t25","exon\t20\t26"),
    ("Allele.ctg.table","alt\t20","alt\t21"),("Allele.ctg.table","alt\t20\ta","alt\t20\ta\ta"),
    ("Allele.ctg.table","ref\t5\ta","ref\t5\tb")
])
def test_alignment_or_origin_damage_fails_closed(tmp_path,file,original,wrong):
    from mapped import audit
    source=data(tmp_path)
    f=tmp_path/file
    f.write_text(f.read_text().replace(original,wrong,1))
    with pytest.raises(ValueError):
        audit(tmp_path,source,{"a":25},2)


def test_terminal_exon_must_cover_the_transcript_end(tmp_path):
    from mapped import audit
    origin=data(tmp_path)
    f=tmp_path/"gmap.gff3"
    f.write_text(f.read_text().replace("a\tDB\texon\t20\t25\t100\t+\t.\tParent=D000001.mrna1\n","",1))
    with pytest.raises(ValueError):
        audit(tmp_path,origin,{"a":25},2)


def test_gene_and_mrna_cannot_have_the_same_id(tmp_path):
    from mapped import audit
    origin=data(tmp_path)
    p=tmp_path/"gmap.gff3"
    p.write_text(p.read_text().replace("D000001.mrna1","D000001.path1"))
    with pytest.raises(ValueError):
        audit(tmp_path,origin,{"a":25},2)


def test_no_duplicate_reference_gene_or_cds_in_crosswalk(tmp_path):
    import hashlib
    from mapped import source_genes
    (tmp_path/"reference.gff3").write_text(
        "a\tref\tgene\t1\t3\t.\t+\t.\tID=d1;Name=d1\na\tref\tgene\t6\t8\t.\t-\t.\tID=d2;Name=d2\n")
    (tmp_path/"reference.cds.fasta").write_text(">d1\nTCC\n>d2\nTCC\n")
    sha=hashlib.sha256(b"TCC").hexdigest()
    cross=tmp_path/"crosswalk.tsv"
    good="query\tgene\tsource_cds\tlength\tsha256\nd1\tG1\tP1\t3\t"+sha+"\nd2\tG2\tP2\t3\t"+sha+"\n"
    cross.write_text(good)
    assert len(source_genes(tmp_path,2))==2
    for a,b in [("G2","G1"),("P2","P1")]:
        cross.write_text(good.replace(a,b))
        with pytest.raises(ValueError):
            source_genes(tmp_path,2)


def test_nonstandard_span_needs_an_identical_second_mapping(tmp_path):
    from mapped import audit
    from replay import verify
    origin=data(tmp_path)
    g=tmp_path/"gmap.gff3"
    g.write_text(g.read_text().replace("a\tDB\texon\t20\t25\t100\t+\t.\tParent=D000001.mrna1\n","",1))
    raw="".join(line for line in g.read_text().splitlines(True) if "D000001" in line)
    replay=tmp_path/"repeat.gff3"
    replay.write_text(raw)
    verified=verify(g,replay)
    fields,calls=audit(tmp_path,origin,{"a":25},2,verified)
    assert fields["span_disagreements"]==1 and fields["replayed_queries"]==1
    assert len(calls["mapped_exons"])==2
    replay.write_text(raw.replace("CDS\t2\t4","CDS\t1\t4"))
    with pytest.raises(ValueError):
        verify(g,replay)


def test_gaps_in_numbered_exons_need_replay(tmp_path):
    from replay import suspects
    p=tmp_path/"x"
    p.write_text("c\ta\tmRNA\t1\t20\t.\t+\t.\tID=D000001.mrna1;Name=D000001\n"
                 "c\ta\texon\t1\t4\t.\t+\t.\tID=D000001.mrna1.exon1;Parent=D000001.mrna1\n"
                 "c\ta\texon\t16\t20\t.\t+\t.\tID=D000001.mrna1.exon3;Parent=D000001.mrna1\n")
    assert suspects(p)=={"D000001"}
