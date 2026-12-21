import pytest


def test_te_match_is_keyed_by_species_and_caller():
    from evidence_table import load_domains
    hits=[{"#TE":"Vpi_TG_DN_p1","Order":"TIR","Superfamily":"family","Domains":"A|x"},
          {"#TE":"Pse_HEL_p1","Order":"LINE","Superfamily":"family","Domains":"B|y"}]
    domains=[{"#id":"Vpi_TG_DN_p1|a","evalue":"1e-15"},{"#id":"Pse_HEL_p1|b","evalue":"0.1"}]
    mapping=load_domains(hits,domains,{("Vpi","TG_DN"):2,("Pse","HEL"):1})
    assert mapping["Vpi","TG_DN","p1"]["te_order"]=="TIR"
    assert mapping["Pse","HEL","p1"]["te_order"]=="LINE"
    assert ("Vpi","HEL","p1") not in mapping
    for bad in [domains[:1],domains+[{"#id":"Pse_HEL_p2|c","evalue":"1e-10"}]]:
        with pytest.raises(ValueError):
            load_domains(hits,bad,{("Vpi","TG_DN"):2,("Pse","HEL"):1})


def test_other_locations_and_other_strands_do_not_count_as_exact():
    from evidence_table import projections
    base=dict(species="Vpi",arm="HEL",protein_id="p8",role="main",n="1",donor="Vvi")
    data=[dict(base,method="cds",overlap="opposite_only"),dict(base,method="mapped_exons",overlap="same_strand")]
    item=projections(data)["Vpi","HEL","p8"]
    assert item["gm_cds"]=="opposite_only" and item["gm_exons"]=="same_strand"
    with pytest.raises(ValueError):
        projections(data+data[:1])
    with pytest.raises(ValueError):
        projections(data[:1])


def test_pinned_join_preserves_every_candidate_and_exact_control(tmp_path):
    from pathlib import Path
    from shutil import copyfile
    from evidence_table import run

    src=Path(__file__).resolve().parent.parent/"results"
    for table in ("review_support.tsv","screen_support.tsv"):
        copyfile(src/table,tmp_path/table)
    run(tmp_path)
    for name in ("candidates","evidence_totals","observations","review_46","domain_counts"):
        file=name+".tsv"
        assert (tmp_path/file).read_bytes()==(src/file).read_bytes()
    with (tmp_path/"review_support.tsv").open("ab") as f:
        f.write(b"\n")
    with pytest.raises(ValueError,match="Input changed"):
        run(tmp_path)
