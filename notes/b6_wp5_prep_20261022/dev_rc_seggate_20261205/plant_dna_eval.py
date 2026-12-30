"""Score only the frozen six chromosomes. Keep full-panel oracle and Arabidopsis separate."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from independent_inputs import digest
import plant_panel as panel
from plant_dna_rank import COSTS, PILOT, consensus, upper_bound
from plant_repeat import checked
from plant_repeat_support import mark, touches
import plant_score as sc
from plant_trust import inputs, raw_calls, refine, S4, write_models
from plant_trust_eval import chains, splice_errors, support, LIBRARIES


def compare(sp, genome, gold, models, rng=None):
    index = sc.block_index(genome)
    weights = sc.weights(index, rng=rng)
    truth = set().union(*gold.values())
    mask = mark(genome, truth)
    scores, pairs, draws = [], [], {}
    stored = {}
    for arm, genes in models.items():
        calls = set().union(*genes.values())
        if not calls or {k[0] for k in calls} != set(genome):
            raise ValueError(f"Missing chromosome: {sp}/{arm}")
        exact = calls & truth
        tx = sc.metric(len(exact),len(calls),len(truth))
        errors, ends = splice_errors(truth, calls, mask)
        p, r = chains(calls), chains(truth)
        scores.append(dict(species=sp, arm=arm, **tx, ic_f1=sc.metric(len(p&r),len(p),len(r))["f1"],
                           different_chain=errors, ends=ends, **sc.gene_diagnostics(gold,genes)))
        dist = sc.replicates(sc.block_counts(truth,calls,index), weights)
        stored[arm] = dict(f1=tx["f1"], exact=exact, draws=dist)
    for arm, new in stored.items():
        for base in ("HEL","TG_DN","WG_previous"):
            if arm == base or base not in stored:
                continue
            pairs.append(dict(species=sp, arm=arm, baseline=base, **panel.contrast(new,stored[base])))
            draws[arm,base] = new["draws"] - stored[base]["draws"]
    return scores, pairs, draws


def panel_models(root, table, sp):
    row, genome, paths = inputs(root,table,sp,("HEL","TG_DN"))
    ref = checked(root/"ref"/(sp+".nuclear.gff3"), row["nuclear_gff_sha256"])
    gold = sc.read_models(ref,genome)[0]
    models = {a:sc.read_models(path,genome)[0] for a,path in paths.items()}
    return row, genome, gold, models


def oracle(root, table, incoming, dest):
    rows = []
    for sp in PILOT:
        row, genome, gold, models = panel_models(root,table,sp)
        truth = set().union(*gold.values())
        dn, hel = (set().union(*models[k].values()) for k in ("TG_DN","HEL"))
        union = {(c.chrom,c.strand,c.cds_sig) for c in raw_calls(
            sp,genome,row,table/"execution/delta/verified_decoding.tsv",incoming)}
        if not dn <= union:
            raise ValueError("Incomplete tile union")
        n, ceiling = upper_bound(truth,union)
        rows.append(dict(species=sp, ref=len(truth), raw_unique=len(union), baseline_tp=len(dn&truth),
                         oracle_tp=n, oracle_f1=ceiling, hel_tp=len(hel&truth),
                         missing_hel_exact=len((truth&hel)-union), extra_exact=n-len(dn&truth)))
        print("UPPER", rows[-1], flush=True)
    panel.write(dest/"ceiling.tsv", rows)


def transfer(base, table, dest):
    frozen = panel.read_tsv(table.parent/"step0_audit_20261216/track1_blocks.tsv")
    genome = S4.read_fasta(base.parent/"ref/Athaliana_167_TAIR10.fa")
    path = base/"step0_modes_refinement_20261216/out"
    rows, sources = [], []
    for ch in ("Chr4","Chr5"):
        a = path/"track1a_cpu"
        b = path/"track1b_tiles"/ch
        files = {"helixer":a/f"norm_helixer_{ch}_test.cds_only.gff3",
                 "tg_dn":a/f"norm_tg_dn_{ch}_test.cds_only.gff3",
                 "A1_helixer":a/f"A1_helixer_{ch}"/f"A1_helixer_{ch}"/"pred_test_blocks.cds_only.gff3"}
        for arm in ("helixer_B_lr_ont","helixer_Hybrid_B_lr_ont"):
            files[arm] = b/f"dec_{ch}_{arm}"/arm/"pred_test_blocks.cds_only.gff3"
        ref = a/f"ref_{ch}_test.cds_only.gff3"
        calls = {arm:set(sc.read_models(f,genome)[1]) for arm,f in files.items()}
        hel = calls["helixer"]
        proposals = set.intersection(*(calls[k] for k in list(files)[1:]))
        _, selected, counts = refine(hel, proposals, within=True)
        gold = set(sc.read_models(ref,genome)[1])
        for arm, keys in calls.items():
            src, = [r for r in frozen if r["chrom"]==ch and r["arm"]==arm]
            if (len(gold),len(keys),len(keys&gold)) != tuple(int(src[k]) for k in ("ref_tx","pred_tx","tp_tx")):
                raise ValueError(f"Step 0 baseline changed: {ch}/{arm}")
        for arm, f in dict(files,reference=ref).items():
            sources.append(dict(chrom=ch, arm=arm, sha256=digest(f)))
        if len(selected) != len(hel):
            raise ValueError("Changed primary count")
        rows.append(dict(chrom=ch,changes=counts["changes"],before=len(hel&gold),after=len(selected&gold),
                         repaired=len((selected-hel)&gold),damaged=len((hel-selected)&gold),
                         before_f1=sc.metric(len(hel&gold),len(hel),len(gold))["f1"],
                         **sc.metric(len(selected&gold),len(selected),len(gold))))
        print("TRANSFER", rows[-1], flush=True)
    panel.write(dest/"transfer.tsv", rows)
    panel.write(dest/"step0_inputs.tsv", sources)


def registered(predictions, species):
    rows = panel.read_tsv(predictions/"predictions.tsv")
    required = {(sp,f"{a}_{int(cost*100):02d}") for sp in PILOT for a in ("WG","Ep4") for cost in COSTS}
    if len(rows) != len(required) or {(r["species"],r["arm"]) for r in rows} != required:
        raise ValueError("Unregistered or incomplete score panel")
    return {r["arm"]:(checked(predictions/f"{species}.{r['arm']}.gff3",r["sha256"]),r)
            for r in rows if r["species"] == species}


def missed_by_type(missing, calls, genome):
    """Classify reference structures found by one method and missed by the other."""
    mask = mark(genome,calls)
    ic = chains(calls)
    counts = dict(multi_ends=0, multi_chain=0, single_overlap=0, single_absent=0, multi_absent=0)
    for ch, st, blocks in missing:
        gaps = sc.introns(blocks)
        hit = touches(mask.get((ch,st)),blocks)
        if not gaps:
            counts["single_overlap" if hit else "single_absent"] += 1
        elif (ch,st,gaps) in ic:
            counts["multi_ends"] += 1
        else:
            counts["multi_chain" if hit else "multi_absent"] += 1
    return counts


def recovery_sets(pool):
    """Diagnostic transcript unions allow conflicting isoforms. No reference-based selection."""
    prev, current = pool["WG_previous"], pool["WG_15"]
    return dict(corroborated=current | (prev & (pool["WG_05"] | pool["Ep4_15"])),
                union_WG=current | prev, union_all=set().union(*pool.values()))


def evaluate(root, table, archive, predictions, dest):
    rng = np.random.default_rng(20261230)
    scores, contrasts, sources, recovery, misses = [], [], [], [], []
    groups = defaultdict(list)
    for sp, chroms in PILOT.items():
        _, genome, gold, models = panel_models(root,table,sp)
        subset = {ch:genome[ch] for ch in chroms}
        gold = {k:v for k,v in gold.items() if k[0] in chroms}
        models = {a:{k:v for k,v in genes.items() if k[0] in chroms} for a,genes in models.items()}
        cached = archive/f"{sp}_de_novo"
        names = dict(WG_previous="wg_s100_tile", Ep4_previous="ep4_tile_dn", Ep4_graph="ep4_graph_tile")
        for arm, name in names.items():
            path = cached/f"pred.{name}.gff3"
            models[arm] = sc.read_models(path,subset)[0]
            sources.append(dict(species=sp,arm=arm,sha256=digest(path)))
        for arm,(path,row) in registered(predictions,sp).items():
            genes, phases, stats = sc.read_models(path,subset)
            if len(phases)!=int(row["calls"]) or stats["coding_ids"]!=len(phases):
                raise ValueError("Predictions changed")
            for key in phases:
                seq = sc.coding_dna(subset,key)
                if (len(seq)%3 or not seq.startswith("ATG") or seq[-3:] not in sc.STOPS
                        or any(seq[i:i+3] in sc.STOPS for i in range(3,len(seq)-3,3))):
                    raise ValueError(f"Broken ORF: {key}")
            models[arm] = genes
        voted = consensus(*(set().union(*models[a].values()) for a in ("WG_previous", "WG_15", "Ep4_15")))
        for name, keys in zip(("DNA_gate","DNA_patch"), voted, strict=True):
            path = dest/f"{sp}.{name}.gff3"
            write_models(path, {k:0 for k in keys}, subset)
            models[name] = sc.read_models(path,subset)[0]
            sources.append(dict(species=sp,arm=name,sha256=digest(path)))
        metrics, pairs, draws = compare(sp,subset,gold,models,rng)
        published = {r["arm"]:r for r in panel.read_tsv(cached/"comparison.tsv")}
        for r in metrics:
            arm = r["arm"]
            if arm in names or arm in ("HEL","TG_DN"):
                old = published[names.get(arm,arm)]
                if int(old["pred_tx"])!=r["pred"] or abs(float(old["tx_f1"])-r["f1"])>.000051:
                    raise ValueError(f"Previous pilot mismatch: {sp}/{arm}")
        truth = set().union(*gold.values())
        ref_index = sc.span_index(gold)
        pool = {arm:set().union(*groups.values()) for arm,groups in models.items() if arm!="HEL"}
        hel = set().union(*models["HEL"].values())
        for name, found, other in (("HEL",hel,pool["WG_15"]), ("WG_15",pool["WG_15"],hel)):
            unique = (found - other) & truth
            misses.append(dict(species=sp, correct_only_in=name, total=len(unique),
                               **missed_by_type(unique,other,subset)))
        for name, union in recovery_sets(pool).items():
            extra = union - pool["WG_15"]
            new = len(extra & truth)
            fusion = sum(sc.contacts(ref_index,*key)>=2 for key in extra)
            recovery.append(dict(species=sp, arm=name, added=len(extra), added_tp=new, added_fused=fusion,
                                 **sc.metric(len(union & truth),len(union),len(truth))))
        scores.extend(metrics)
        contrasts.extend(pairs)
        for key, values in draws.items():
            groups[key].append(values)
    for (arm,base), values in groups.items():
        rows = [r for r in contrasts if r["arm"]==arm and r["baseline"]==base]
        low, high = panel.interval(np.mean(values,axis=0))
        contrasts.append(dict(species="macro",arm=arm,baseline=base,delta=np.mean([r["delta"] for r in rows]),
            low=low, high=high, repaired=sum(r["repaired"] for r in rows),
            damaged=sum(r["damaged"] for r in rows), independent_chain_support="NA"))
    panel.write(dest/"misses.tsv",misses)
    panel.write(dest/"recovery.tsv",recovery)
    panel.write(dest/"pilot.tsv",scores)
    panel.write(dest/"comparison.tsv",contrasts)
    panel.write(dest/"previous.tsv",sources)


def read_support(sp, root, table, archive, predictions, dest, followup):
    _, genome, paths = inputs(root,table,sp,("HEL","TG_DN"))
    subset = {c:genome[c] for c in PILOT[sp]}
    for a in ("HEL","TG_DN"):
        phases = sc.read_models(paths[a],genome)[1]
        path = dest/f"{sp}.pilot_{a}.gff3"
        write_models(path,{k:v for k,v in phases.items() if k[0] in subset},subset)
        paths["pilot_"+a] = path
    paths.update({a:p for a,(p,_) in registered(predictions,sp).items()})
    for r in panel.read_tsv(dest/"previous.tsv"):
        if r["species"]!=sp or r["arm"] not in ("DNA_gate","DNA_patch","WG_previous"):
            continue
        a = r["arm"]
        path = (archive/f"{sp}_de_novo/pred.wg_s100_tile.gff3" if a=="WG_previous"
                else dest/f"{sp}.{a}.gff3")
        paths[a] = checked(path,r["sha256"])
    support(sp,genome,paths,followup,dest,table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root","table","base","dest"):
        p.add_argument(k,type=Path)
    p.add_argument("--predictions",type=Path)
    p.add_argument("--reads", type=Path)
    p.add_argument("--species", choices=LIBRARIES)
    args = p.parse_args()
    archive = args.base/"whole_chrom_stitch_20261227/independent_eval_20261228"
    if args.reads or args.species:
        if not (args.predictions and args.reads and args.species):
            p.error("read support requires --predictions, --reads, and --species")
        read_support(args.species,args.root,args.table,archive,args.predictions,args.dest,args.reads)
    elif args.predictions:
        evaluate(args.root,args.table,archive,args.predictions,args.dest)
    else:
        transfer(args.base,args.table,args.dest)
        oracle(args.root,args.table,args.base/"independent_20261216/incoming",args.dest)
