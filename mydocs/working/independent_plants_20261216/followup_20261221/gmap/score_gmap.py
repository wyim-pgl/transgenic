"""Evaluate a separate, frozen donor-transfer panel with the original block resamples."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np

import mapped
import replay
import plant_repeat_support as rs
from leaf import leaf_reads as leaf

sc, panel = rs.sc, rs.panel
SOURCES = {("Vpi","Vvi"):"main", ("Pse","Crosea"):"main", ("Zjp","ZmaW"):"main",
           ("Cro","Cros"):"main", ("Pse","Nol"):"extra", ("Cro","Ces"):"extra"}
BASES = ("TG_DN","HEL","ANN","TIB","TG_PROT","GAL","MP","TG_EV","BR3")


def validate_panel(rows):
    plan = {(s,d,k,n) for (s,d),k in SOURCES.items() for n in range(1,5)}
    actual = {(r["species"],r["donor"],r["role"],int(r["n"])) for r in rows}
    if actual!=plan or len({r["folder"] for r in rows})!=len(rows) or len(rows)!=len(plan):
        raise ValueError("Mismatched donor, missing case, or repeated path")


def genes_and_longest(ref,pred):
    a,b=sc.longest(ref),sc.longest(pred)
    counts=sc.metric(len(a & b),len(b),len(a))
    return dict(**sc.gene_diagnostics(ref,pred),**{"longest_"+k:v for k,v in counts.items()})


def overlaps(queries,calls,genome):
    mask = rs.mark(genome, calls)
    return ["identical" if k in calls else ("none","opposite_only","same_strand","same_strand")[rs.support(k,mask)]
            for k in queries]


def verify(directory, manifest, expected):
    f=rs.red.checked(directory/manifest,expected)
    for line in f.read_text().splitlines():
        sha, name=line.split()
        rs.red.checked(directory/name,sha)


def read_targets(folder,sp):
    rows=panel.read_tsv(folder/(sp+".tsv"))
    keys=[(r["chrom"],r["strand"],leaf.coordinates(r["cds"])) for r in rows]
    return rows,keys


def original_blocks(folder, sp, order, weights, truth):
    blocks=defaultdict(dict)
    for r in panel.read_tsv(folder/"blocks.tsv"):
        if r["species"]==sp and r["arm"] in BASES:
            k=r["chrom"],int(r["start0"])//sc.MB
            arm=blocks[r["arm"]]
            if k in arm:
                raise ValueError("Duplicated original block")
            arm[k]=[int(r[f]) for f in ("tp","pred","ref")]
    result={}
    for a in BASES:
        assert blocks[a].keys()==order.keys()
        b=np.array([blocks[a][k] for k in order],dtype=np.int64)
        counts=tuple(map(int,b.sum(axis=0)))
        assert counts==truth[sp,a]
        result[a]=sc.metric(*counts)["f1"],sc.replicates(b,weights)
    return result


def main(base,work,manifest,sha,out):
    from plant_ep4_dna import S4
    import step4_proteome_eval as prot

    if not __debug__:
        raise ValueError("Assertions required")
    root=base/"review_20261221"
    samples=panel.read_tsv(rs.red.checked(manifest,sha))
    validate_panel(samples)
    positions={(root/"gmap"/r["folder"]).resolve() for r in samples}
    assert len(positions)==24 and all((root/"gmap").resolve() in p.parents for p in positions)
    _,truth=rs.panel_gate(work/"panel",work/"runtime/runs_final18.tsv",
        "e7a8cd9a9c33738480d7067a1b2eacfd2ce71d1bf46d66483ca619dbdc928c03",
        "fcbf46df5a587f2a03c9b8446eaea53701db28918dd5571d5254d2eba7c38767")
    assemblies=panel.read_tsv(rs.red.checked(work/"manifest/assemblies.tsv",
        "4e3d0532f76277d0bebddd31feb79c98f96761ae88832df1ad90a2133cfef5cd"))
    for r in samples:
        verify(root/"gmap"/r["folder"],"results.sha256",r["results_sha256"])
        verify(root/r["source_dir"]/r["donor"],"file.sha256",r["source_sha256"])
        if rs.digest(root/"gmap"/r["replay"])!=r["replay_sha256"]:
            raise ValueError("Independent check changed")
    totals,stats,paired,macro,overlap_rows,peptides,leaves,blocks=[],[],[],[],[],[],[],[]
    diagnostics=[]
    contrasts=defaultdict(list)
    rng=np.random.default_rng(20261216)
    out.mkdir()
    (out/"pep").mkdir()
    rhash = dict((name.split(".")[0],h) for h,name in [line.split() for line in rs.red.checked(
        manifest.with_name("targets.sha256"),"e89988f433ec51ab8e16070fc0231ff7e529b5cfc1bdcbf1eac48c329a90f928").read_text().splitlines()])
    for row in assemblies:
        sp=row["species"]
        genome=S4.read_fasta(rs.red.checked(base/"prepped"/sp/"nuclear.fa",row["nuclear_fasta_sha256"]))
        ref=rs.red.checked(base/"ref"/(sp+".nuclear.gff3"),row["nuclear_gff_sha256"])
        genes, phases,_ = sc.read_models(ref,genome)
        gold=set(phases)
        order=sc.block_index(genome)
        weights=sc.weights(order,rng=rng)
        baseline=original_blocks(work/"panel",sp,order,weights,truth)
        rs.red.checked(root/"targets"/(sp+".tsv"),rhash[sp])
        query_info, queries = read_targets(root/"targets",sp)
        if sp=="Vpi":
            _, leaf_index=leaf.read_leaf(work/"repeat/vpi_leaf",genome)
        for r in (r for r in samples if r["species"]==sp):
            donor,n,role=r["donor"],int(r["n"]),r["role"]
            task=root/"gmap"/r["folder"]
            origin=mapped.source_genes(root/r["source_dir"]/donor,int(r["queries"]))
            labels=dict(species=sp,donor=donor,role=role,n=n)
            repeated=replay.verify(task/"gmap.gff3",root/"gmap"/r["replay"])
            if len(repeated)!=int(r["replayed_queries"]):
                raise ValueError("Different set of independently repeated queries")
            report,calls=mapped.audit(task,origin,{k:len(s) for k,s in genome.items()},n,repeated)
            if report["mapped_queries"]!=int(r["linked_queries"]):
                raise ValueError("Number of donor-contig links changed")
            totals.append(dict(**labels,**report))
            g,p,counters=sc.read_models(task/"gmap.gff3",genome)
            if set(p)!=calls["cds"] or counters["coding_ids"]!=report["paths"]-report["paths_without_cds"]:
                raise ValueError(f"Independent CDS parser mismatch: {labels}")
            diagnostics.append(dict(**labels,**genes_and_longest(genes,g),coding_ids=counters["coding_ids"],
                                    unique_cds=len(p),extended_stops=counters["extended_stop"],
                                    phase_missing=counters["unknown_first_phase"],
                                    phase_disagreements=counters["conflicting_phase"]))
            if n==1:
                pep=out/"pep"/(sp+"_"+donor+".pep")
                peptides.append(dict(**labels,**panel.proteome(g,p,genome,pep,prot.CODON_TABLE)))
            for mode,keys in calls.items():
                meta=dict(**labels,method=mode)
                metrics=sc.structures(gold,keys)
                for unit,counts in metrics.items():
                    stats.append(dict(**meta,unit=unit,**counts))
                c=sc.block_counts(gold,keys,order)
                assert tuple(c.sum(axis=0))==tuple(metrics["tx"][k] for k in ("tp","pred","ref"))
                draws=sc.replicates(c,weights)
                f1=metrics["tx"]["f1"]
                for (ch,b),j in order.items():
                    blocks.append(dict(**meta,chrom=ch,start0=b*sc.MB,end0=min(len(genome[ch]),(b+1)*sc.MB),
                                       tp=c[j,0],pred=c[j,1],ref=c[j,2]))
                for name,(point,distrib) in baseline.items():
                    lo,hi=panel.interval(draws-distrib)
                    paired.append(dict(**meta,baseline=name,delta=f1-point,low=lo,high=hi))
                    if role=="main":
                        contrasts[n,mode,name].append((f1,point,draws-distrib))
                if n==1:
                    overlap=overlaps(queries,keys,genome)
                    for info,kind in zip(query_info,overlap):
                        overlap_rows.append(dict(**meta,arm=info["arm"],protein_id=info["protein_id"],
                                                 group=info["group"],overlap=kind))
                if sp=="Vpi":
                    hit=[leaf.chain_hits(leaf_index,k) for k in keys]
                    multi=sum(h is not None for h in hit)
                    two=sum((h or 0)>=2 for h in hit)
                    leaves.append(dict(**meta,multi=multi,two_plus=two,
                                       fraction=two/multi if multi else None,independent_molecules="NA"))
            print("PAIR_VERIFIED",sp,donor,n,report["mapped_queries"],flush=True)
        del genome,genes,phases
    for (n,mode,name),values in contrasts.items():
        assert len(values)==4
        fs,bs,ds=zip(*values)
        lo,hi=panel.interval(np.mean(ds,axis=0))
        macro.append(dict(n=n,method=mode,baseline=name,n_species=len(values),gmap_f1=float(np.mean(fs)),
                          baseline_f1=float(np.mean(bs)),delta=float(np.mean(fs)-np.mean(bs)),low=lo,high=hi))
    for filename,rows,count in [("transfer",totals,24),("structural",stats,432),("paired",paired,432),
                               ("macro",macro,72),("cds_overlap",overlap_rows,47868),
                               ("diagnostics",diagnostics,24),("peptides",peptides,6),("leaf",leaves,8),("blocks",blocks,None)]:
        if count is not None and count!=len(rows):
            raise ValueError(f"Missing {filename} rows: {len(rows)}")
        panel.write(out/(filename+".tsv"),rows)
    print("SCORED_ALL_TRANSFERS")


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4],Path(sys.argv[5]))
