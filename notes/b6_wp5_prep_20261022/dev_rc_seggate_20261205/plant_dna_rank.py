"""Learn a candidate utility on the registered nine-species training panel."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import hashlib
from pathlib import Path

import numpy as np

import dag_rank as rank
from eval_step2_dag_oof import S4, rb
from independent_inputs import digest
import plant_panel as panel
from plant_repeat import checked
import plant_score as sc
from plant_trust import ASSEMBLIES, refine, write_models
from run_ep4_ranking import read_panel

PILOT = {"Vpi": ("CM114629.1",), "Pse": ("CM198424.1",),
         "Zjp": ("Zjn_chr03","Zjn_chr04"), "Cro": ("CM126989.1","CM126990.1")}
WG = "09229861bab56e079b794ac8d56e4ae0a309bfed3488bafe4f92ecfc9c237332"
CFG = replace(rank.dag.default_dag_config(), gene_open_pen=12, min_p_cds_same=.2, max_p_ig=.7)
COSTS = (.15, .05, .25)


def extra(seq, probs, st, blocks):
    """Frame support and the weakest link in transcription order, including intron valleys."""
    plus = st == "+"
    phase, coding, phase_sum = 0, [], 0.
    intron, valley, gc = [], 0., 0
    for a,b in (blocks if plus else reversed(blocks)):
        arr = probs[a:b, 5:8] if plus else probs[a:b, 8:11][::-1]
        coding.append(float(arr.sum() / len(arr)))
        i = np.arange(len(arr))
        phase_sum += float(arr[i, (phase+i)%3].sum())
        phase += len(arr)
    for (_,a),(b,_) in zip(blocks,blocks[1:]):
        intron.append(float(probs[a:b,3 if plus else 4].mean()))
        gc += (seq[a:a+2] if plus else seq[b-2:b]) == "GC"
        bg = probs[a:b,0]
        n = min(120,len(bg))
        prefix = np.cumsum(bg, dtype=float)
        valley = max(valley, float(prefix[n-1]/n),
                     float(np.max(prefix[n:]-prefix[:-n], initial=0.)/n))
    return (min(coding), min(intron, default=1.), phase_sum/phase, valley,
            coding[0], coding[-1], float(np.mean(intron)) if intron else 1., float(gc))


def choose(votes, cost):
    """Maximize sum of estimated exact matches minus cost per call on each strand."""
    pools = defaultdict(list)
    for (st, blocks), values in sorted(votes.items()):
        if not values or not all(0 <= x <= 1 for x in values):
            raise ValueError("Invalid probability")
        gain = sum(values)/len(values) - cost
        if gain > 0:
            gene = (gain, st, blocks, 0., 0., sum(b-a for a,b in blocks))
            pools[st].append(rank.Candidate(gene, 1, True, ()))
    selected = []
    for pool in pools.values():
        selected.extend(rank.best_disjoint(pool, [c.gene[0] for c in pool]))
    return {c.key for c in selected}


def consensus(primary, wg, ep4):
    """Transfer the frozen donor rule using only DNA-based TransGenic inputs."""
    support = wg & ep4
    return (refine(primary, support)[1], refine(primary, support, within=True)[1])


def upper_bound(gold, union):
    n = len(gold & union)
    return n, 2*n/(len(gold)+n)


def candidates(task):
    seq, path, sha, offset = task
    if sha:
        checked(path, sha)
    with np.load(path, allow_pickle=False) as data:
        if offset is None:
            seg, bnd = data["seg_logits"], data["bnd_logits"]
        else:
            if int(data["start"]) != offset or int(data["end"]) != offset + len(seq):
                raise ValueError(f"Tile position changed: {path}")
            seg, bnd = data["seg"], data["bnd"]
    pool = rank.propose(seq, seg, bnd, CFG, 5)
    probs = rank.dag.segment_probabilities(seg)
    return [(c.key, c.features + extra(seq, probs, *c.key)) for c in pool]


def training_files(cache, rows):
    paths = [f'de_novo/rn_{r["rn"]}.npz' for r in rows]
    hashes = {p:digest(cache/p) for p in sorted(paths)}
    manifest = "".join(f"{h}  {p}\n" for p,h in hashes.items())
    if hashlib.sha256(manifest.encode()).hexdigest() != "d0c88b770a4e3216d02a52cbc7b0e5afe4be7b9a0a6b9a6000449243f0976cac":
        raise ValueError("Changed training scores")
    return [(cache/p,hashes[p]) for p in paths]


def train(base, executor, dest):
    from sklearn.ensemble import HistGradientBoostingClassifier
    cache = base/"train_predictions/ensemble"
    rows = read_panel(base/"input/train.jsonl", cache, "train")
    if len({row["species"] for row in rows}) != 9:
        raise ValueError("Wrong species panel")
    jobs = [(r["sequence"],p,h,None) for r,(p,h) in zip(rows,training_files(cache,rows),strict=True)]
    x, y = [], []
    for i,(row,pool) in enumerate(zip(rows, executor.map(candidates, jobs, chunksize=4), strict=True)):
        gold = S4.gsf_cds_structures(row["gff"], rb)[1]
        for key, features in pool:
            x.append(features)
            y.append(int(key in gold))
        if i % 400 == 0:
            print("TRAIN", i, len(x), flush=True)
    model = HistGradientBoostingClassifier(max_leaf_nodes=15, max_iter=120, l2_regularization=2.,
                                           random_state=20261230, early_stopping=False)
    model.fit(np.asarray(x), y)
    panel.write(dest/"training.tsv", [dict(windows=len(rows), candidates=len(x), exact=sum(y),
        train_sha256=rank.PANEL_SHA, feature_count=len(x[0]))])
    print("FITTED", len(x), sum(y), flush=True)
    return model


def chromosome(seq, folder, sp, scale, fasta_sha, executor, model):
    manifest = json.loads((folder/"manifest.json").read_text())
    rank.check_encoders(manifest)
    expected = dict(species=sp, chrom=folder.name, wg_scale=scale, mode="de_novo",
                    wg_ckpt_sha256=WG, batch_mode="fwd_rc", fasta_sha256=fasta_sha)
    if any(manifest.get(k) != v for k,v in expected.items()):
        raise ValueError(f"Wrong score source: {folder}")
    tiles = S4.plan_tiles({folder.name:len(seq)}, tile_len=61440, stride=30720)
    tasks = [(seq[t["start0"]:t["end0"]], folder/f"{i:04d}.npz", sha, t["start0"])
             for i,(t,sha) in enumerate(zip(tiles,manifest["files"],strict=True))]
    keys, x = [], []
    for tile, pool in zip(tiles, executor.map(candidates, tasks, chunksize=3), strict=True):
        start = tile["start0"]
        for (st,blocks), features in pool:
            if ((not tile["is_leftmost"] and blocks[0][0]<1000) or
                    (not tile["is_rightmost"] and blocks[-1][1]>60440)):
                continue
            keys.append((st, tuple((a+start,b+start) for a,b in blocks)))
            x.append(features)
    votes = defaultdict(list)
    for key, prob in zip(keys, model.predict_proba(np.asarray(x))[:,1], strict=True):
        votes[key].append(float(prob))
    print(sp, folder.name, scale, len(tiles), len(votes), flush=True)
    return votes, len(tiles)


def run(root, table, training, cache, dest, workers):
    dest.mkdir(exist_ok=False, parents=True)
    records, sources = [], []
    species = panel.read_tsv(checked(table/"manifest/assemblies.tsv", ASSEMBLIES))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        model = train(training, executor, dest)
        for row in species:
            sp, sha = row["species"], row["nuclear_fasta_sha256"]
            genome = S4.read_fasta(checked(root/"prepped"/sp/"nuclear.fa", sha), PILOT[sp])
            for scale in (1, 0):
                name = "WG" if scale else "Ep4"
                calls = defaultdict(dict)
                for ch in PILOT[sp]:
                    folder = cache/sp/"de_novo"/f"s{scale*100:03d}"/ch
                    votes, n = chromosome(genome[ch], folder, sp, scale, sha, executor, model)
                    sources.append(dict(species=sp, chrom=ch, arm=name, bp=len(genome[ch]), tiles=n,
                                        candidates=len(votes), sha256=digest(folder/"manifest.json")))
                    for cost in COSTS:
                        arm = f"{name}_{int(cost*100):02d}"
                        for st, blocks in choose(votes, cost):
                            calls[arm][ch,st,blocks] = 0
                for arm, models in calls.items():
                    path = dest / f"{sp}.{arm}.gff3"
                    write_models(path, models, genome)
                    records.append(dict(species=sp, arm=arm, calls=len(models), sha256=digest(path)))
    panel.write(dest/"cache.tsv", sources)
    panel.write(dest/"predictions.tsv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root","table","training","cache","dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    run(**vars(parser.parse_args()))
