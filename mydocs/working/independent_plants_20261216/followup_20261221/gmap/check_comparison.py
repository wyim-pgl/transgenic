from pathlib import Path

import pytest


def test_frozen_baselines_are_reproduced_without_an_extra_donor():
    from compare_methods import original_rows, averages
    raw=original_rows(Path(__file__).resolve().parents[2]/"results")
    assert len(raw)==36
    means=averages(raw)
    assert len(means)==9
    hel=next(x for x in means if x["arm"]=="HEL")
    assert hel["exact_genes"]==37343
    assert hel["tx_f1"]==pytest.approx(.3059499884769846,abs=1e-13)
    assert means==averages([*raw,dict(raw[0],role="extra")])
    with pytest.raises(ValueError):
        averages(raw[1:]+raw[1:2])


@pytest.mark.parametrize("error",[None,"repeated","wrong_role","mixed_quality","wrong_hash","bad_omark","bad_busco"])
def test_six_proteomes_keep_two_alternatives_out_of_mean(tmp_path,error):
    import csv
    from compare_methods import compare,read,original_rows,averages,select
    base=Path(__file__).resolve().parents[2]/"results"
    old=original_rows(base)
    avg=averages(old)
    calls=read(base/"structural.tsv")
    diag=read(base/"diagnostics.tsv")
    proteins=read(base/"protein/proteomes.tsv")
    files={k:[] for k in ("peptides","structural","diagnostics","proteomes","verified_jobs","macro")}
    donors=[("Vpi","Vvi"),("Pse","Crosea"),("Cro","Cros"),("Zjp","ZmaW"),("Pse","Nol"),("Cro","Ces")]
    for i,(s,d) in enumerate(donors):
        key=dict(species=s,donor=d,n="1",role="main" if i<4 else "extra")
        # A distinct value in the two extras exposes accidental pooling.
        a="HEL" if i<4 else "TG_DN"
        t=select(old,species=s,arm=a)
        g=select(diag,species=s,arm=a)
        files["structural"].extend(dict(**key,method="cds",unit=r["unit"],**{x:r[x] for x in ("f1","tp","pred","ref","precision","recall")})
                                   for r in calls if r["species"]==s and r["arm"]==a)
        files["diagnostics"].append({**g,**key,"longest_f1":t["longest_tx_f1"]})
        files["peptides"].append({**g,**key})
        prot={**select(proteins,species=s,arm=a),"arm":"GMAP_"+d}
        files["verified_jobs"].append(dict(species=s,arm=prot["arm"],protein_sha256=g["protein_sha256"],proteins=t["n_proteins"],
            **{k:prot[k] for k in ("omark_assessed","omark_below_k","busco_sha","omark_sha")}))
        files["proteomes"].append(prot)
    h=select(avg,arm="HEL")["tx_f1"]
    for v in avg:
        files["macro"].append(dict(method="cds",n="1",baseline=v["arm"],gmap_f1=h,baseline_f1=v["tx_f1"],delta=h-v["tx_f1"]))
    if error=="repeated":
        files["peptides"][-1]=files["peptides"][-2]
    if error=="wrong_role":
        files["structural"][-1]["role"]="main"
    if error=="mixed_quality":
        files["proteomes"][1]=dict(files["proteomes"][4],arm="GMAP_Crosea")
    if error=="wrong_hash":
        files["proteomes"][0]["busco_sha"]="0"*64
    if error=="bad_omark":
        files["proteomes"][0]["unknown"]=10000000
    if error=="bad_busco":
        files["proteomes"][0]["missing"]=10000
    for name,items in files.items():
        with (tmp_path/(name+".tsv")).open("w") as f:
            w=csv.DictWriter(f,fieldnames=items[0],delimiter="\t")
            w.writeheader()
            w.writerows(items)
    if error:
        with pytest.raises((ValueError,AssertionError)):
            compare(base,tmp_path)
        assert not (tmp_path/"target_comparison.tsv").exists()
        return
    compare(base,tmp_path)
    assert len(read(tmp_path/"target_comparison.tsv"))==42
    assert float(select(read(tmp_path/"four_species.tsv"),arm="GMAP")["tx_f1"])==h
