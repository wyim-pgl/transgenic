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
