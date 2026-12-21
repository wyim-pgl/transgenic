"""Post-scoring overlap of exact predictions. No merged annotation is produced."""
from pathlib import Path
import sys


def compare(genes,truth,gmap,dna):
    g,d=(set(r for r,models in genes.items() if not models.isdisjoint(calls)) for calls in (gmap,dna))
    return dict(correct_both=len(gmap&dna&truth),correct_gmap_only=len((gmap-dna)&truth),
                correct_dna_only=len((dna-gmap)&truth),unmatched_both=len((gmap&dna)-truth),
                unmatched_gmap_only=len(gmap-dna-truth),unmatched_dna_only=len(dna-gmap-truth),
                genes_both=len(g&d),genes_gmap_only=len(g-d),genes_dna_only=len(d-g),
                genes_neither=len(genes)-len(g|d))


def run(base,work,output):
    from plant_ep4_dna import S4
    from refinement_overlap import frozen,rs
    from score_gmap import validate_panel,verify
    if not __debug__ or output.exists():
        raise ValueError("Use normal Python and a fresh output")
    root=base/"review_20261221"
    samples=rs.panel.read_tsv(rs.red.checked(root/"scorer57/runs.tsv",
        "6dd8a075a49ad1cceaf0735122a60744c9a0ab834da873ad66d102e09345a1ee"))
    validate_panel(samples)
    paths,scores=frozen(base,work)
    verify(root/"gmap_scored","report.sha256","9181c61ee4a72689d08d0f5c504aaf5754aaf9e8ca62be45254869be61aef063")
    read=rs.panel.read_tsv
    diag=read(work/"panel/diagnostics.tsv")
    gd=read(root/"gmap_scored/diagnostics.tsv")
    gs=read(root/"gmap_scored/structural.tsv")
    rows=[]
    for meta in read(rs.red.checked(work/"manifest/assemblies.tsv",
            "4e3d0532f76277d0bebddd31feb79c98f96761ae88832df1ad90a2133cfef5cd")):
        sp=meta["species"]
        genome=S4.read_fasta(rs.red.checked(base/"prepped"/sp/"nuclear.fa",meta["nuclear_fasta_sha256"]))
        ref=rs.red.checked(base/"ref"/(sp+".nuclear.gff3"),meta["nuclear_gff_sha256"])
        genes,phases,_=rs.sc.read_models(ref,genome)
        truth=set(phases)
        gm={}
        for r in samples:
            if r["species"]!=sp or r["n"]!="1":
                continue
            folder=root/"gmap"/r["folder"]
            verify(folder,"results.sha256",r["results_sha256"])
            gm[r["donor"],r["role"]]=set(rs.sc.read_models(folder/"gmap.gff3",genome)[1])
        for name in ("TG_DN","HEL","ANN","TIB"):
            dna=set(rs.sc.read_models(paths[sp,name],genome)[1])
            target,=(q for q in diag if q["species"]==sp and q["arm"]==name)
            for (donor,role),calls in gm.items():
                qc,=(q for q in gd if q["donor"]==donor and q["n"]=="1")
                score,=(q for q in gs if q["donor"]==donor and q["n"]=="1" and q["method"]=="cds" and q["unit"]=="tx")
                x=compare(genes,truth,calls,dna)
                for tag,k,prior,total in (("gmap",calls,qc,tuple(int(score[j]) for j in ("tp","pred","ref"))),
                                          ("dna",dna,target,scores[sp,name])):
                    tp=x["correct_both"]+x["correct_"+tag+"_only"]
                    assert (tp,len(k),len(truth))==total
                    assert tp+x["unmatched_both"]+x["unmatched_"+tag+"_only"]==len(k)
                    assert len(genes)==int(prior["ref_genes"])
                    assert x["genes_both"]+x["genes_"+tag+"_only"]==int(prior["exact_genes"])
                rows.append(dict(species=sp,donor=donor,role=role,arm=name,**x))
        del genome
        print("OVERLAP_CHECKED",sp,flush=True)
    assert len(rows)==24
    rs.panel.write(output,rows)
    print("DONE",len(rows),rs.digest(output))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
