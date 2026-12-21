import hashlib
import pytest


def test_all_primary_donors_require_individual_fasta_and_taxon(tmp_path):
    from quality_registry import registry
    from score_gmap import SOURCES
    root=tmp_path/"pep"
    root.mkdir()
    rows=[]
    for (sp,d),role in SOURCES.items():
        data=b">p1\nMIEELK\n>p2\nMKL\n"
        (root/(sp+"_"+d+".pep")).write_bytes(data)
        rows.append(dict(species=sp,donor=d,role=role,n="1",representative_proteins="2",
                         protein_sha256=hashlib.sha256(data).hexdigest()))
    records=registry(rows,root)
    assert len(records)==6
    assert {x["taxid"] for x in records}=={228411,190712,309978,512623}
    assert {x["method"] for x in records}=={"GMAP_"+d for _,d in SOURCES}
    for bad in [rows[:-1],rows[1:]+rows[1:2],rows[:-1]+[dict(rows[-1],n="4")]]:
        with pytest.raises(ValueError):
            registry(bad,root)
    (root/"Vpi_Vvi.pep").write_bytes(data[:-2])
    with pytest.raises(ValueError):
        registry(rows,root)
