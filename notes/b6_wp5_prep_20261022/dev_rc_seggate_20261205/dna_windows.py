"""Transfer the unchanged predictor to two archived, training-disjoint window panels."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from independent_inputs import digest
import plant_panel as panel
from plant_dna_rank import candidates, choose, train, COSTS, S4, rb, WG, rank
from plant_repeat import checked
import plant_score as sc

SETS = {
    "holdout": ("clean_eval_20261205/holdout_multitier_t1clean_fresh_ev.jsonl",
                "clean_eval_20261205/holdout_multitier_t1clean_fresh.fa",
                "../dev_rc_seggate_20261205/out/helixer_holdout.gff3",
                "0b0f1a151ac322d4fc1fc3dfb64d6b02ec502ba8f01a537e729198b837be3bcb", 102),
    "valid240": ("valid_clean_240.jsonl","valid_clean_240.fa","helixer_valid_clean_240.gff3",
                 "fd9adc804f7080b48b7199f1a9514eaca6a58646431539447dcc7f71ba2e8540", 240),
}


def check_windows(rows, training):
    by_chrom = defaultdict(list)
    for r in training:
        by_chrom[r["species"],r["chromosome"]].append((r["start"],r["fin"]))
    if (len({r["locus_id"] for r in rows}) != len(rows)
            or len({r["rn"] for r in rows}) != len(rows)
            or {r["rn"] for r in training} & {r["rn"] for r in rows}):
        raise ValueError("Overlapping or duplicate window IDs")
    for r in rows:
        a,b = r["start"],r["fin"]
        if b-a != len(r["sequence"]) or any(
                a<y and b>x for x,y in by_chrom[r["species"],r["chromosome"]]):
            raise ValueError("Overlapping or truncated evaluation window")


def summarize(gold, pred):
    n = sum(len(x & y) for x,y in zip(gold,pred,strict=True))
    return dict(windows=len(gold), empty=sum(not x for x in gold),
                false_windows=sum(not x and bool(y) for x,y in zip(gold,pred)),
                **sc.metric(n,sum(map(len,pred)),sum(map(len,gold))))


def groups(rows):
    """Merge transitive overlaps within each species and chromosome."""
    by_chrom = defaultdict(list)
    for i,r in enumerate(rows):
        by_chrom[r["species"],r["chromosome"]].append((r["start"],r["fin"],i))
    result = []
    for intervals in by_chrom.values():
        end = -1
        for a,b,i in sorted(intervals):
            if a >= end:
                result.append([])
            result[-1].append(i)
            end = max(end,b)
    return result


def paired(rows, gold, selected, baseline):
    # Resample connected regions together, stratified by species.
    regions = groups(rows)
    index = {(rows[g[0]]["species"],i):i for i,g in enumerate(regions)}
    weights = sc.weights(index, rng=np.random.default_rng(20261230))
    def draws(calls):
        values = [(len(r & p),len(p),len(r)) for r,p in zip(gold,calls,strict=True)]
        counts = np.asarray(values)
        return sc.replicates(np.array([counts[g].sum(axis=0) for g in regions]),weights)
    low, high = panel.interval(draws(selected)-draws(baseline))
    return dict(regions=len(regions),delta=summarize(gold,selected)["f1"]-summarize(gold,baseline)["f1"],
                low=low,high=high,
                gained=sum(len((s-b)&g) for g,s,b in zip(gold,selected,baseline)),
                lost=sum(len((b-s)&g) for g,s,b in zip(gold,selected,baseline)))


def run(base, dest):
    dest.mkdir(exist_ok=False)
    wg = base/"whole_chrom_stitch_20261227"
    checked(wg/"wg_head_run/epoch_3.pt",WG)
    archive = Path(__file__).resolve().parents[3]/"mydocs/working/independent_plants_20261216/dna_rank_20261230"
    pinned = panel.read_tsv(checked(archive/"window_inputs.tsv",
        "d6f49a3c8573fa9ec2f4375a5908b699128ab4c868d1bfc69e3c5af8ee795dc7"))
    hashes = {(r["panel"],int(r["rn"])):r["sha256"] for r in pinned}
    training = base/"ep4_kbest_20261214"
    table = base/"step4_eval_bundles"
    disjoint = json.loads((training/"input/panel.json").read_text())["disjoint_from"]
    fit_rows = [json.loads(line) for line in (training/"input/train.jsonl").open()]
    scores, inputs, contrasts, counts = [], [], [], []
    with ProcessPoolExecutor(max_workers=4) as pool:
        model = train(training,pool,dest)
        for tag,(bundle,fa,hel,sha,n) in SETS.items():
            cache = base/"whole_chrom_stitch_20261227"/(tag+"_wg_eval_de_novo/cache/epoch_3/s100/de_novo")
            labels = checked(table/bundle,disjoint[Path(bundle).name])
            parent = base/"dev_rc_seggate_20261205/out/ep4_3727029_20261209"/(tag+"_ens_cache")
            meta = json.loads((parent/"meta.json").read_text())
            rank.check_encoders(meta)
            if meta["bundle_jsonl_sha256"] != digest(labels) or meta["n_rows"] != n:
                raise ValueError("Archived Ep4 panel changed")
            rows = [json.loads(line) for line in labels.open()]
            check_windows(rows,fit_rows)
            genome = S4.read_fasta(table/fa)
            if len(rows)!=n or genome!={r["locus_id"]:r["sequence"].upper() for r in rows}:
                raise ValueError("Unmatched benchmark sequences")
            tasks = []
            for r in rows:
                path = cache/f'rn_{r["rn"]}.npz'
                sha_tile = hashes[tag,r["rn"]]
                inputs.append(dict(panel=tag,rn=r["rn"],sha256=sha_tile))
                tasks.append((r["sequence"],path,sha_tile,None))
            pred = defaultdict(list)
            for records in pool.map(candidates,tasks,chunksize=2):
                votes = defaultdict(list)
                if records:
                    keys,x = zip(*records)
                    for key,prob in zip(keys,model.predict_proba(np.asarray(x))[:,1],strict=True):
                        votes[key].append(float(prob))
                for cost in COSTS:
                    pred[f"WG_{int(100*cost):02d}"].append(choose(votes,cost))
            gold = [S4.gsf_cds_structures(r["gff"],rb)[1] for r in rows]
            baseline = defaultdict(set)
            for chrom,st,blocks in sc.read_models(checked(table/hel,sha),genome)[1]:
                baseline[chrom].add((st,blocks))
            pred["HEL"] = [baseline[r["locus_id"]] for r in rows]
            for arm,sets in pred.items():
                if arm != "HEL":
                    contrasts.append(dict(panel=tag,arm=arm,**paired(rows,gold,sets,pred["HEL"])))
                for r,g,s in zip(rows,gold,sets,strict=True):
                    counts.append(dict(panel=tag,arm=arm,rn=r["rn"],species=r["species"],
                                       length=r["window_len"],tp=len(g&s),pred=len(s),ref=len(g)))
            for length in (0,30720,61440,129024):
                ids = [i for i,r in enumerate(rows) if not length or r["window_len"]==length]
                for arm,sets in pred.items():
                    scores.append(dict(panel=tag,length=length or "all",arm=arm,**summarize(
                        [gold[i] for i in ids],[sets[i] for i in ids])))
                    if not length:
                        print(scores[-1],flush=True)
    panel.write(dest/"window_scores.tsv",scores)
    panel.write(dest/"window_inputs.tsv",inputs)
    panel.write(dest/"window_paired.tsv",contrasts)
    panel.write(dest/"window_counts.tsv",counts)


if __name__ == "__main__":
    run(*map(Path,sys.argv[1:]))
