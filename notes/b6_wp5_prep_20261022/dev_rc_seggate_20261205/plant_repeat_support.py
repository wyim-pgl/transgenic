"""Repeat / reference / evidence overlap and in-memory filter scenarios after scoring."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from independent_inputs import digest
import plant_panel as panel
import plant_repeat as red
import plant_score as sc
from plant_rna_tracks import assembled

MATCH = ("exact", "same_strand_cds", "opposite_cds", "span_only", "outside")
OBS = ("none", "other_or_unknown_only", "same_lt50", "same_ge50")


def exposure(arm):
    """Which of these two sources reached prediction, directly or via a donor?"""
    if arm == "TG_EV" or arm.split("_")[-1] == "BR3":
        return "both"
    if arm in ("TG_PROT", "MP") or arm.split("_")[-1] == "GAL":
        return "protein"
    return "neither"


def mark(genome, keys):
    masks = {}
    for ch, strand, blocks in keys:
        if (ch, strand) not in masks:
            masks[ch, strand] = bytearray(len(genome[ch]))
        track = masks[ch, strand]
        for a, b in blocks:
            if not 0 <= a < b <= len(track):
                raise ValueError("Invalid support interval")
            track[a:b] = b"\x01" * (b-a)
    return masks


def reference_masks(genome, genes):
    spans = {ch: bytearray(len(seq)) for ch, seq in genome.items()}
    for keys in genes.values():
        chrom, strand, _ = next(iter(keys))
        if any((ch, st) != (chrom, strand) for ch, st, _ in keys):
            raise ValueError("Inconsistent gene strands or chromosomes")
        a = min(k[2][0][0] for k in keys)
        b = max(y for _, _, cds in keys for _, y in cds)
        spans[chrom][a:b] = b"\x01" * (b-a)
    return mark(genome, (k for keys in genes.values() for k in keys)), spans


def touches(mask, ivs):
    return mask is not None and any(mask.find(b"\x01", a, b) >= 0 for a, b in ivs)


def relationship(key, gold, ref):
    if key in gold:
        return 0
    cds, spans = ref
    ch, st, ivs = key
    if touches(cds.get((ch, st)), ivs):
        return 1
    if touches(cds.get((ch, "-" if st == "+" else "+")), ivs):
        return 2
    return 3 if spans[ch].find(b"\x01", ivs[0][0], max(b for _, b in ivs)) >= 0 else 4


def support(key, masks):
    ch, st, ivs = key
    mask = masks.get((ch, st))
    if mask is not None:
        parts = sc.union(ivs)
        covered = red.coverage(mask, parts)
        if covered:
            return 3 if 2*covered >= sum(b-a for a,b in parts) else 2
    return int(any(touches(masks.get((ch, s)), ivs) for s in ("?", "-" if st == "+" else "+")))


def scenarios(labels, blocks, ref_by_block, genes, hits, weights):
    # Columns are exact, unmatched, outside with no support, unsupported exact, unsupported unmatched.
    n = blocks.sum(axis=1)
    base = np.column_stack((n[:, 0], n[:, 0]+n[:, 1], ref_by_block))
    raw = sc.metric(*map(int, base.sum(axis=0)))
    draws = sc.replicates(base, weights)
    eligible = [[hits[k] for k in models if k in hits] for models in genes.values()]
    rows = [dict(**labels, filter="none", cut="none", removed_tp=0, removed_fp=0,
                 lost_genes=0, **raw, delta_f1=0.0, low=0.0, high=0.0)]
    for j, policy in enumerate(("repeat", "repeat_without_evidence")):
        # A gene loses all exact hits only if its least removable matching model is removed.
        ranks = Counter(min(x[j] for x in lst) for lst in eligible if lst)
        offset = 3 if j else 0
        for i, cut in enumerate(red.CUTS, 1):
            loss = blocks[:, i:, offset:offset+2].sum(axis=1)
            tp, fp = map(int, loss.sum(axis=0))
            kept = base.copy()
            kept[:, 0] -= loss[:, 0]
            kept[:, 1] -= loss.sum(axis=1)
            new = sc.metric(*map(int, kept.sum(axis=0)))
            low, high = panel.interval(sc.replicates(kept, weights)-draws)
            rows.append(dict(**labels, filter=policy, cut=cut, removed_tp=tp, removed_fp=fp,
                             lost_genes=sum(v for k,v in ranks.items() if k>=i),
                             **new, delta_f1=new["f1"]-raw["f1"], low=low, high=high))
    return rows


def reference_data(genes, masks, order):
    gold = set().union(*genes.values())
    if not gold:
        raise ValueError("Empty coding reference")
    ref = reference_masks(masks, genes)
    den = Counter()
    n = np.zeros(len(order), dtype=np.int64)
    for key in gold:
        _, _, band, group = red.describe(key, masks)
        den[band, group] += 1
        n[order[key[0], key[2][0][0] // sc.MB]] += 1
    return gold, ref, den, n


def audit(sp, arm, calls, masks, genes, rna, protein, order, weights, reference=None):
    gold, ref, denominators, nref = reference or reference_data(genes, masks, order)
    blocks = np.zeros((len(order), len(red.BANDS), 5), dtype=np.int64)
    hits = {}
    observations, nums, tp = Counter(), Counter(), Counter()
    for key in calls:
        _, _, rank, g = red.describe(key, masks)
        u = support(key, rna)
        v = support(key, protein)
        empty = u == v == 0
        relation = relationship(key, gold, ref)
        observations[rank, g, relation, u, v] += 1
        nums[rank, g] += 1
        block = blocks[order[key[0], key[2][0][0]//sc.MB], rank]
        block[int(relation != 0)] += 1
        if empty:
            block[3+int(relation != 0)] += 1
            block[2] += int(relation == 4)
        if relation == 0:
            hits[key] = (rank, rank if empty else 0)
            tp[rank, g] += 1
    labels = dict(species=sp, arm=arm, source_reuse=exposure(arm))
    strata = [dict(**labels, repeat=red.BANDS[r], stratum=g,
                   **sc.metric(tp[r,g], nums[r,g], denominators[r,g]))
              for r in range(len(red.BANDS)) for g in red.GROUPS]
    table = [dict(**labels, repeat=red.BANDS[r], stratum=g, reference=MATCH[m],
                  rna=OBS[u], protein=OBS[v], n=count)
             for (r,g,m,u,v), count in sorted(observations.items())]
    return dict(support=table, strata=strata, blocks=blocks,
                filters=scenarios(labels, blocks, nref, genes, hits, weights))


def paired_gap(sp, hel, tg, weights):
    delta = hel-tg
    total = delta[:, :, :2].sum(axis=(1,2))
    lo, hi = panel.interval(weights @ total)
    out = [dict(species=sp, cut="all", component="unique_total", delta=int(total.sum()), low=lo, high=hi)]
    for i, cut in enumerate(red.CUTS, 1):
        above, below = delta[:, i:].sum(axis=1), delta[:, :i].sum(axis=1)
        parts = dict(repeat_total=above[:,0]+above[:,1], repeat_tp=above[:,0],
                     repeat_fp=above[:,1], repeat_fp_no_evidence=above[:,4],
                     repeat_outside_no_evidence=above[:,2], other_tp=below[:,0],
                     other_fp=below[:,1], other_fp_no_evidence=below[:,4])
        for name, values in parts.items():
            lo, hi = panel.interval(weights @ values)
            out.append(dict(species=sp, cut=cut, component=name, delta=int(values.sum()), low=lo, high=hi))
    return out


def panel_gate(table_dir, inventory, register, complete):
    meta = json.loads(red.checked(table_dir / "COMPLETE.json", complete).read_text())
    if (meta.get("arms") != 97 or meta.get("inventory") != register or meta.get("lock") != panel.LOCK
            or meta.get("scorer") != panel.SCORE_CODE or meta.get("code") != digest(Path(panel.__file__))
            or meta.get("seed") != 20261216 or meta.get("replicates") != 10000):
        raise ValueError("Final structural panel required")
    entries = panel.read_tsv(red.checked(inventory, register))
    if len(entries) != 97 or any(x["state"] != "verified" for x in entries):
        raise ValueError("Prediction inventory is not frozen")
    for name in ("structural", "paired", "diagnostics", "blocks", "macro"):
        file = name + ".tsv"
        red.checked(table_dir / file, meta["regional_tables"][file])
    rows = [r for r in panel.read_tsv(table_dir / "structural.tsv") if r["unit"]=="tx"]
    scores = {(r["species"], r["arm"]): tuple(int(r[k]) for k in ("tp", "pred", "ref"))
              for r in rows}
    if len(rows) != 97 or len(scores) != 97:
        raise ValueError("Missing transcript results")
    return entries, scores


def evaluate_species(sp, genome, masks, row, root, paths, scores, weights, order, tables):
    gff = red.checked(root / "ref" / (sp+".nuclear.gff3"), row["nuclear_gff_sha256"])
    genes, _, _ = sc.read_models(gff, genome)
    reference = reference_data(genes, masks, order)
    gtf = red.checked(root / "prepped" / sp / "rna/assembled.gtf", row["gtf"])
    assembled_rows, _ = assembled(gtf, {ch:len(seq) for ch,seq in genome.items()})
    rna = mark(genome, ((ch, st, cds) for ch, grp in assembled_rows.items() for st, _, cds, _ in grp))
    mp = red.checked(paths[sp,"MP"], row["protein"])
    mp_genes, projection, audit_mp = sc.read_models(mp, genome)
    if audit_mp["coding_ids"] != len(projection) or not projection:
        raise ValueError("Expected nonempty unique protein projections")
    del mp_genes
    protein = mark(genome, projection)
    compare = {}
    for arm in ["MP"] + sorted(m for s,m in paths if s==sp and m!="MP"):
        if arm == "MP":
            calls = projection
            del projection
        else:
            _, calls, _ = sc.read_models(paths[sp,arm], genome)
        result = audit(sp, arm, calls, masks, genes, rna, protein, order, weights, reference)
        original = result["filters"][0]
        if tuple(original[x] for x in ("tp","pred","ref")) != scores[sp,arm]:
            raise ValueError(f"Baseline counts changed for {sp} {arm}")
        for table in ("strata","support","filters"):
            tables[table].extend(result[table])
        if arm in ("HEL","TG_DN"):
            compare[arm] = result["blocks"]
        print("REPEAT_CHECKED", sp, arm, len(calls), flush=True)
        del calls
    tables["gap"].extend(paired_gap(sp, compare["HEL"], compare["TG_DN"], weights))


def run(root, manifest, inputs, inventory, register, table_dir, complete, output):
    entries, scores = panel_gate(table_dir, inventory, register, complete)
    data = red.registers(manifest, inputs)
    for line in (manifest / "locked.sha256").read_text().splitlines():
        h, name = line.split(None, 1)
        red.checked(manifest / name, h)
    wanted = {(r["species"],r["arm"]) for r in panel.read_tsv(manifest / "runs.tsv")}
    if wanted != set(scores):
        raise ValueError("Different arm registry")
    paths = panel.verify_inputs(root, entries, wanted)
    output.mkdir(exist_ok=False, parents=True)
    tables = {t:[] for t in ("strata","support","filters","gap")}
    rng = np.random.default_rng(20261216)
    for row in data:
        genome, masks = red.load_mask(root, row)
        order = sc.block_index(genome)
        weights = sc.weights(order, rng=rng).astype(float)
        evaluate_species(row["species"], genome, masks, row, root, paths, scores, weights, order, tables)
        del genome, masks
    for name, values in tables.items():
        panel.write(output / (name+".tsv"), values)
    report = dict(code=digest(Path(__file__)), composition_code=digest(Path(red.__file__)),
                  inventory=register, panel=complete, inputs=red.INPUTS,
                  results={f.name:digest(f) for f in output.glob("*.tsv")})
    (output/"CHECKED.json").write_text(json.dumps(report, indent=2)+"\n")
    print("REPEAT_AUDIT_COMPLETE", len(tables["filters"]), len(tables["gap"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","manifest","inputs","inventory","register","table_dir","complete","output"):
        parser.add_argument(name, type=str if name in ("register","complete") else Path)
    run(**vars(parser.parse_args()))
