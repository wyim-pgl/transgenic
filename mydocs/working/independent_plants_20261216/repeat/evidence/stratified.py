"""Descriptive DNA-only check. Partition both reference and calls by CDS repeat fraction."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np

import plant_repeat_support as rs

sc, red, panel = rs.sc, rs.red, rs.panel
GROUPS = ("all", "zero", "positive_lt50", "ge50")


def partition(models, masks):
    groups = {key: set() for key in GROUPS[1:]}
    for model in models:
        length, repeat, _, _ = red.describe(model, masks)
        group = "zero" if not repeat else "ge50" if 2*repeat >= length else "positive_lt50"
        groups[group].add(model)
    assert sum(map(len, groups.values())) == len(models)
    return dict(all=set(models), **groups)


def main(root, manifest, masks_file, frozen, panel_dir, out):
    entries, _ = rs.panel_gate(panel_dir, frozen, "e7a8cd9a9c33738480d7067a1b2eacfd2ce71d1bf46d66483ca619dbdc928c03",
                               "fcbf46df5a587f2a03c9b8446eaea53701db28918dd5571d5254d2eba7c38767")
    sources = red.registers(manifest, masks_file)
    dna = red.selected(entries, [r["species"] for r in sources])
    paths = panel.verify_inputs(root, dna, {(r["species"], r["arm"]) for r in dna})
    expected = defaultdict(list)
    for row in panel.read_tsv(panel_dir / "blocks.tsv"):
        expected[row["species"], row["arm"]].append([int(row[k]) for k in ("tp", "pred", "ref")])
    rng = np.random.default_rng(20261216)
    scores, contrasts = [], []
    effects = defaultdict(list)
    resampled = defaultdict(list)
    for r in sources:
        sp = r["species"]
        genome, masks = red.load_mask(root, r)
        index = sc.block_index(genome)
        weights = sc.weights(index, rng=rng).astype(float)
        gff = red.checked(root / "ref" / (sp + ".nuclear.gff3"), r["nuclear_gff_sha256"])
        gold = partition(sc.read_models(gff, genome)[1], masks)
        points, draws = {}, {}
        for arm in ("TG_DN", "HEL", "ANN", "TIB"):
            calls = partition(sc.read_models(paths[sp, arm], genome)[1], masks)
            blocks = {g: sc.block_counts(gold[g], calls[g], index) for g in GROUPS}
            assert np.array_equal(blocks["all"], expected[sp, arm])
            assert np.array_equal(blocks["all"], sum(blocks[g] for g in GROUPS[1:]))
            for g, counts in blocks.items():
                metric = sc.metric(*map(int, counts.sum(axis=0)))
                scores.append(dict(species=sp, arm=arm, group=g, **metric))
                points[arm, g] = metric["f1"]
                if arm in ("HEL", "TG_DN"):
                    draws[arm, g] = sc.replicates(counts, weights)
        for g in GROUPS:
            delta = points["HEL",g] - points["TG_DN",g]
            diff = draws["HEL",g] - draws["TG_DN",g]
            lo, hi = panel.interval(diff)
            contrasts.append(dict(species=sp, group=g, hel_minus_tg=delta, low=lo, high=hi))
            effects[g].append(delta)
            resampled[g].append(diff)
        del genome, masks
    for group in GROUPS:
        lo, hi = panel.interval(np.mean(resampled[group], axis=0))
        contrasts.append(dict(species="Mean", group=group, hel_minus_tg=np.mean(effects[group]), low=lo, high=hi))
    original, = [r for r in panel.read_tsv(panel_dir / "macro.tsv") if r["arm"]=="TG_DN" and r["baseline"]=="HEL"]
    macro, = [r for r in contrasts if r["species"] == "Mean" and r["group"] == "all"]
    for new, old in (("hel_minus_tg","delta"), ("low","high"), ("high","low")):
        assert abs(macro[new]+float(original[old])) < 1e-10
    assert len(scores)==64 and len(contrasts)==20
    out.mkdir(exist_ok=False)
    panel.write(out / "scores_by_repeat.tsv", scores)
    panel.write(out / "paired_by_repeat.tsv", contrasts)
    print("STRATA_VERIFIED", len(scores), len(contrasts))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
