"""Re-score frozen donor experiments. Evaluation only, separate from selection."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

import plant_panel as panel
from plant_repeat import checked
from plant_repeat_support import mark, touches
import plant_score as sc
from plant_trust import DONORS, SOURCES, inputs

SPECIES = ("Vpi", "Pse", "Zjp", "Cro")
BASE = ("HEL", "TG_DN", "ANN", "TIB", "BR3", "TG_EV", "TG_PROT", *("Hybrid_"+d for d in DONORS))
MODES = {m+"_"+name: sources[0] for name, sources in SOURCES.items() for m in ("Gate", "Lock")}
MODES.update(Tile_DN="TG_DN", Patch_DN="TG_DN", Patch_HEL="HEL", Patch_DNA="ANN")
LIBRARIES = {"Vpi": ["Vpi_nouf"], "Pse": ["Pse_SRR38033593_p1", "Pse_SRR38033593_p2"],
             "Zjp": ["Zjp_SRR16979014", "Zjp_SRR29758218"]}


def chains(keys):
    return {(ch, st, ic) for ch, st, ivs in keys if (ic := sc.introns(ivs))}


def splice_errors(gold, pred, mask):
    known = chains(gold)
    different = ends = 0
    for ch, st, ivs in pred - gold:
        ic = sc.introns(ivs)
        if ic:
            if (ch, st, ic) in known:
                ends += 1
            elif touches(mask.get((ch, st)), ivs):
                different += 1
    return different, ends


def gains(new, old):
    return len(new - old), len(old - new)


def frozen(root, table, folder, sp):
    row, genome, paths = inputs(root, table, sp, BASE)
    rows = panel.read_tsv(folder / sp / "frozen.tsv")
    if len(rows) != len(MODES) or {r["arm"] for r in rows} != MODES.keys():
        raise ValueError("Missing or duplicate frozen arm")
    for r in rows:
        arm = r["arm"]
        if r["species"] != sp or r["donor"] != MODES[arm]:
            raise ValueError("Incorrect arm or species")
        paths[arm] = checked(folder / sp / (arm+".gff3"), r["sha256"])
    return row, genome, paths


def read_dirs(root, sp, manifest):
    expected = {name:h for h, name in (line.split() for line in manifest.read_text().splitlines())}
    for sample in LIBRARIES[sp]:
        for file in ("supp_reads.txt.gz", "intervals_all.tsv.gz"):
            name = f"{sample}/{file}"
            checked(root / name, expected[name])
    return [root / name for name in LIBRARIES[sp]]


def support(sp, genome, paths, followup, dest, table):
    # Pin the original read-level scorer and verify every baseline against the audit.
    checked(followup / "compute_lr_chain_support.py",
            "4de5cc362746ab67ba2e0ee34034a1dae5783b42ab913800c0d805b60362ed0f")
    checked(followup / "leaf_reads.py",
            "31985db3e7b6b3e7c9445f7ef2248e375e7a8c85ecebbc3ab9dd20c495613d96")
    sys.path.insert(0, str(followup.resolve()))
    from compute_lr_chain_support import stream_regimes_exact
    audit = panel.read_tsv(checked(followup / "lr_support/lr_chain_support_by_arm.tsv",
        "33b9c199054a8bcb6cec11240335056b23353f9174811ee133e11f7e604aa221"))
    manifest = checked(table / "trust_20261230/reads.sha256",
        "ff51314bc617644ce161073ea770f1d9c0e82fcbba526eeca1c00102c53068f8")
    dirs = read_dirs(followup / "lr", sp, manifest)
    regime = "CCS_95_90_30" if sp == "Vpi" else "CLR_85_80_20"
    ident, frac, mq = (.95, .9, 30) if sp == "Vpi" else (.85, .8, 20)
    cfg = dict(min_id=ident, min_frac=frac, min_mapq=mq, no_supp=True)
    ids, calls = {}, {}
    for arm, path in paths.items():
        keys = sc.read_models(path, genome)[1]
        calls[arm] = [ids.setdefault(k, len(ids)) for k in keys if sc.introns(k[2])]
    print("READS", sp, len(ids), flush=True)
    (counts,), (used,) = stream_regimes_exact(dirs, [(regime, dirs, cfg, True)], list(ids))
    old = {r["arm"]:r for r in audit if r["species"] == sp and r["regime"] == regime}
    rows = []
    for arm, indexes in calls.items():
        hits = sum(counts[i] >= 2 for i in indexes)
        if arm in BASE and (used, len(indexes), hits) != tuple(
                int(old[arm][k]) for k in ("reads_indexed", "multi", "two_plus")):
            raise ValueError(f"Read count mismatch: {sp}/{arm}")
        rows.append(dict(species=sp, arm=arm, regime=regime, reads_indexed=used, multi=len(indexes),
                         two_plus=hits, fraction=hits/len(indexes), independent_molecules="NA"))
    panel.write(dest / (sp+".reads.tsv"), rows)
    print("VERIFIED READS", sp, used, len(rows), flush=True)


def score(sp, genome, paths, reference, table, dest):
    checked(Path(sc.__file__), panel.SCORE_CODE)
    genes, phases, _ = sc.read_models(reference, genome)
    gold = set(phases)
    mask = mark(genome, gold)
    order = sc.block_index(genome)
    old = {(r["arm"],r["unit"]):r for r in panel.read_tsv(table/"results/structural.tsv")
           if r["species"] == sp}
    diag = {r["arm"]:r for r in panel.read_tsv(table/"results/diagnostics.tsv") if r["species"] == sp}
    rows, blocks, comparisons = [], [], []
    exact, correct = {}, {}
    for arm, path in paths.items():
        pred_genes, phases, _ = sc.read_models(path, genome)
        calls = set(phases)
        exact[arm] = calls & gold
        correct[arm] = {g for g, keys in genes.items() if not keys.isdisjoint(calls)}
        tx = sc.metric(len(exact[arm]), len(calls), len(gold))
        ic = chains(calls)
        truth = chains(gold)
        chain = sc.metric(len(ic & truth), len(ic), len(truth))
        stats = sc.gene_diagnostics(genes, pred_genes)
        diff, ends = splice_errors(gold, calls, mask)
        if arm in BASE:
            for unit, m in (("tx",tx), ("ic",chain)):
                if any(int(old[arm,unit][k]) != m[k] for k in ("tp","pred","ref")):
                    raise ValueError(f"Frozen {unit} mismatch: {sp}/{arm}")
            if any(int(diag[arm][k]) != v for k,v in stats.items()):
                raise ValueError(f"Diagnostics mismatch: {sp}/{arm}")
        rows.append(dict(species=sp, arm=arm, **tx, ic_f1=chain["f1"],
                         multi_diff_ic_same_strand_cds=diff, same_ic_ends=ends, **stats))
        c = sc.block_counts(gold, calls, order)
        for (ch,b),i in order.items():
            blocks.append(dict(species=sp, arm=arm, chrom=ch, block=b, tp=c[i,0], pred=c[i,1], ref=c[i,2]))
        print("SCORED", sp, arm, round(tx["f1"],5), tx["tp"], diff, stats["fused_tx"], flush=True)
    for arm, donor in MODES.items():
        bases = {"HEL", "TG_DN", donor}
        if donor in DONORS:
            bases.add("Hybrid_"+donor)
        if arm.endswith("_DNA"):
            bases.add("TIB")
        if arm.startswith("Patch_"):
            bases.add("Tile_DN" if arm == "Patch_DN" else "Gate_"+arm[6:])
        if arm.startswith("Gate_"):
            bases.add("Lock_"+arm[5:])
        for base in sorted(bases):
            rep, dmg = gains(exact[arm], exact[base])
            rg, dg = gains(correct[arm], correct[base])
            if arm.startswith("Lock_") and base == donor and (dmg or dg):
                raise ValueError("Primary lock lost a correct structure")
            comparisons.append(dict(species=sp, arm=arm, baseline=base, tx_gain=rep, tx_loss=dmg,
                                    gene_gain=rg, gene_loss=dg))
    panel.write(dest/(sp+".scores.tsv"), rows)
    panel.write(dest/(sp+".blocks.tsv"), blocks)
    panel.write(dest/(sp+".pairs.tsv"), comparisons)


def block_matrix(rows, index, score):
    if [(r["chrom"], int(r["block"])) for r in rows] != list(index):
        raise ValueError("Unpaired or missing blocks")
    columns = ("tp", "pred", "ref")
    counts = np.array([[int(r[k]) for k in columns] for r in rows], dtype=np.int64)
    if counts.sum(axis=0).tolist() != [int(score[k]) for k in columns]:
        raise ValueError("Block totals mismatch")
    return counts


def summarize(table, dest):
    """Replay the panel bootstrap using its exact chromosome order and RNG sequence."""
    rng = np.random.default_rng(20261216)
    original = panel.read_tsv(checked(table/"results/blocks.tsv",
        "6948ed2ff6281d73bc419d764cbaca991af99b8b3a71dbb1484059f79b8d4746"))
    scores = panel.read_tsv(dest/"scores.tsv")
    pairs = panel.read_tsv(dest/"pairs.tsv")
    by_arm = {(r["species"], r["arm"]):r for r in scores}
    if len(scores) != len(by_arm) or set(by_arm) != {(s,a) for s in SPECIES for a in (*BASE,*MODES)}:
        raise ValueError("Incomplete panel")
    blocks = defaultdict(list)
    for r in panel.read_tsv(dest/"blocks.tsv"):
        blocks[r["species"], r["arm"]].append(r)
    frozen = panel.read_tsv(dest/"frozen.tsv")
    if (len(frozen) != len(SPECIES)*len(MODES) or
            {(r["species"],r["arm"]) for r in frozen} != {(s,a) for s in SPECIES for a in MODES}):
        raise ValueError("Incomplete prediction manifest")
    for r in frozen:
        sp, arm = r["species"], r["arm"]
        pred = by_arm[sp,arm]["pred"]
        if pred != r["pred"] or (arm.startswith("Patch_") and pred != by_arm[sp,MODES[arm]]["pred"]):
            raise ValueError("Prediction count changed")
    results, grouped = [], defaultdict(list)
    for sp in SPECIES:
        order = {(r["chrom"],int(r["start0"])//sc.MB): i for i,r in enumerate(
            x for x in original if x["species"]==sp and x["arm"]=="HEL")}
        w = sc.weights(order, rng=rng)
        draws = {}
        for arm in (*BASE,*MODES):
            counts = block_matrix(blocks[sp,arm], order, by_arm[sp,arm])
            if arm in BASE:
                old = [[int(r[k]) for k in ("tp","pred","ref")] for r in original
                       if r["species"]==sp and r["arm"]==arm]
                if not np.array_equal(old, counts):
                    raise ValueError(f"Different original counts: {sp}/{arm}")
            draws[arm] = sc.replicates(counts, w)
        for r in pairs:
            if r["species"] != sp:
                continue
            arm, base = r["arm"], r["baseline"]
            x, y = by_arm[sp,arm], by_arm[sp,base]
            for unit, k in (("tx","tp"), ("gene","exact_genes")):
                if int(x[k])-int(y[k]) != int(r[unit+"_gain"])-int(r[unit+"_loss"]):
                    raise ValueError("Unbalanced gain/loss")
            delta = float(x["f1"]) - float(y["f1"])
            diffs = draws[arm] - draws[base]
            low, high = panel.interval(diffs)
            results.append(dict(**r, delta=delta, low=low, high=high))
            grouped[arm,base].append((sp, delta, diffs))
    for (arm,base), values in grouped.items():
        species, delta, diffs = zip(*values)
        if species != SPECIES:
            raise ValueError("Incomplete contrast")
        low, high = panel.interval(np.mean(diffs, axis=0))
        sums = {k:sum(int(r[k]) for r in pairs if (r["arm"],r["baseline"]) == (arm,base))
                for k in ("tx_gain","tx_loss","gene_gain","gene_loss")}
        results.append(dict(species="macro", arm=arm, baseline=base, **sums,
                            delta=np.mean(delta), low=low, high=high))
    summary = []
    for arm in (*BASE,*MODES):
        rows = [by_arm[sp,arm] for sp in SPECIES]
        summary.append(dict(arm=arm, **{
            k: (np.mean([float(x[k]) for x in rows]) if k in ("precision","recall","f1","ic_f1")
                else sum(int(x[k]) for x in rows)) for k in rows[0] if k not in ("species","arm")}))
    panel.write(dest/"contrasts.tsv", results)
    panel.write(dest/"summary.tsv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("table", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("species", choices=SPECIES)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--reads", type=Path)
    args = parser.parse_args()
    sp = args.species
    row, genome, paths = frozen(args.root, args.table, args.predictions, sp)
    if args.reads:
        support(sp, genome, paths, args.reads, args.dest, args.table)
    else:
        reference = checked(args.root/"ref"/(sp+".nuclear.gff3"), row["nuclear_gff_sha256"])
        score(sp, genome, paths, reference, args.table, args.dest)
