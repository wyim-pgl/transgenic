"""Evaluate a locked run table. Keep the unavailable independent endpoint explicit."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from independent_inputs import digest
import plant_score as sc

LOCK = "2da7c6523bdc977191c2784cf98b3c72d68d533ae048e0efa9109b4b55378f89"
SCORE_CODE = "31d0435231a2e361b755cc2784bdf0a7ca9a367012ca96cc0e8cb00536204452"


def read_tsv(path):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("x") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        for row in rows:
            if set(row) != set(rows[0]):
                raise ValueError("Changed report columns")
            w.writerow({k: ("NA" if v is None else v) for k, v in row.items()})


def prediction_path(sp, arm):
    parent = Path("results") / sp
    if arm in ("ANN", "HEL", "TIB", "GAL", "BR3", "MP"):
        return parent / arm / ("pred.gff3.gz" if arm == "MP" else "pred.gff3")
    # The ANN shard writes a separate unconditional DNA call from the frozen baseline logits.
    batch = "ANN" if arm == "TG_DN" else arm if arm.startswith("TG_") else arm.rsplit("_", 1)[1]
    return parent / "ep4" / batch / arm / "pred.gff3"


def verify_inputs(root, inventory, expected):
    paths = {}
    root = Path(root).resolve()
    reserved = [f for f in (root / "ref").glob("*.nuclear.gff3") if f.is_file()]
    for row in inventory:
        key = (row["species"], row["arm"])
        p = (root / row["path"]).resolve()
        if (
            key in paths
            or key not in expected
            or not p.is_relative_to(root / "results")
            or p != root / prediction_path(*key)
            or p in paths.values()
            or not p.is_file()
            or not p.stat().st_size
            or any(p.samefile(other) for other in reserved)
            or digest(p) != row["sha256"]
        ):
            raise ValueError(f"Duplicate or unverified predictions: {key}")
        paths[key] = p
        reserved.append(p)
    if paths.keys() != set(expected):
        raise ValueError(f"Missing registered results: {set(expected)-paths.keys()}")
    return paths


def bases(arm):
    if arm.startswith(("A1_", "Hybrid_", "B_lr_ont_")):
        return [arm.rsplit("_", 1)[1], "TG_DN"]
    return {
        "TG_DN": ["HEL", "ANN", "TIB"],
        "TG_EV": ["BR3", "TG_DN"],
        "TG_PROT": ["MP", "GAL", "TG_DN"],
        "TG_LR": ["TG_DN"],
    }.get(arm, [])


def interval(draws):
    if not np.all(np.isfinite(draws)):
        return None, None
    return tuple(float(v) for v in np.quantile(draws, [0.025, 0.975]))


def contrast(x, y):
    d = x["draws"] - y["draws"]
    lo, hi = interval(d)
    return dict(
        delta=x["f1"] - y["f1"],
        low=lo,
        high=hi,
        repaired=len(x["exact"] - y["exact"]),
        damaged=len(y["exact"] - x["exact"]),
        independent_chain_support="NA",
    )


def translate(key, phase, genome, table):
    x = sc.coding_dna(genome, key)[phase:]
    return "".join(table.get(x[i : i + 3], "X") for i in range(0, len(x) - 2, 3))


def proteome(genes, phases, genome, path, table):
    chosen = Counter(max(models, key=lambda k: (sc.lengths(k), k)) for models in genes.values())
    primary = stops = partial = 0
    with path.open("x") as fh:
        for key, phase in sorted(phases.items()):
            aa = translate(key, phase, genome, table)
            terminal = aa.endswith("*") and (sc.lengths(key) - phase) % 3 == 0
            protein = aa[:-1] if terminal else aa
            stops += "*" in protein
            partial += not (aa.startswith("M") and terminal)
            if key in chosen:
                seq = protein.replace("*", "X")
                if seq:
                    for _ in range(chosen[key]):
                        primary += 1
                        fh.write(f">p{primary}\n{seq}\n")
    return dict(
        proteome_status="ready" if primary else "no_translatable_models",
        internal_stop_tx=stops,
        incomplete_end_tx=partial,
        representative_proteins=primary,
        protein_sha256=digest(path),
    )


def run(root, manifest, inventory, register, output):
    from plant_ep4_dna import S4
    import step4_proteome_eval as prot

    if (
        digest(manifest / "locked.sha256") != LOCK
        or digest(inventory) != register
        or digest(Path(sc.__file__)) != SCORE_CODE
    ):
        raise ValueError("Source, design or inventory changed")
    for line in (manifest / "locked.sha256").read_text().splitlines():
        h, name = line.split(None, 1)
        if digest(manifest / name) != h:
            raise ValueError(f"Unregistered inputs: {name}")
    runs = read_tsv(manifest / "runs.tsv")
    expected = {(r["species"], r["arm"]) for r in runs}
    assemblies = read_tsv(manifest / "assemblies.tsv")
    if len(expected) != 97 or len(runs) != len(expected):
        raise ValueError("Expected 97 distinct runs")
    paths = verify_inputs(root, read_tsv(inventory), expected)
    output.mkdir(exist_ok=False, parents=True)
    scores = []
    counts = []
    by_block = []
    paired = []
    averages = defaultdict(list)
    rng = np.random.default_rng(20261216)
    for row in assemblies:
        sp = row["species"]
        fa = root / "prepped" / sp / "nuclear.fa"
        ref = root / "ref" / (sp + ".nuclear.gff3")
        if digest(fa) != row["nuclear_fasta_sha256"] or digest(ref) != row["nuclear_gff_sha256"]:
            raise ValueError("Reference changed")
        seqs = S4.read_fasta(fa)
        order = sc.block_index(seqs)
        weights = sc.weights(order, rng=rng)
        ref_genes, ref_ph, ref_stats = sc.read_models(ref, seqs)
        gold = set(ref_ph)
        if not gold:
            raise ValueError("No coding reference")
        dest = output / sp
        dest.mkdir()
        write(
            dest / "reference.tsv",
            [
                dict(
                    **ref_stats,
                    **proteome(ref_genes, ref_ph, seqs, dest / "reference.pep", prot.CODON_TABLE),
                )
            ],
        )
        store = {}
        for name, arm in sorted(expected):
            if name != sp:
                continue
            p = paths[sp, arm]
            genes, phases, audit = sc.read_models(p, seqs)
            calls = set(phases)
            labels = dict(species=sp, arm=arm)
            diag = sc.gene_diagnostics(ref_genes, genes)
            longest_ref, longest_pred = sc.longest(ref_genes), sc.longest(genes)
            all_metrics = sc.structures(gold, calls)
            all_metrics["longest_tx"] = sc.metric(
                len(longest_ref & longest_pred), len(longest_pred), len(longest_ref)
            )
            for unit, values in all_metrics.items():
                scores.append(dict(**labels, unit=unit, **values))
            c = sc.block_counts(gold, calls, order)
            for (ch, pos), j in order.items():
                by_block.append(
                    dict(
                        **labels,
                        chrom=ch,
                        start0=pos * sc.MB,
                        end0=min((pos + 1) * sc.MB, len(seqs[ch])),
                        tp=int(c[j, 0]),
                        pred=int(c[j, 1]),
                        ref=int(c[j, 2]),
                    )
                )
            if tuple(c.sum(axis=0)) != tuple(all_metrics["tx"][k] for k in ("tp", "pred", "ref")):
                raise ValueError("Block counts changed global F1")
            exact = {k for k, v in ref_genes.items() if not v.isdisjoint(calls)}
            store[arm] = dict(f1=all_metrics["tx"]["f1"], draws=sc.replicates(c, weights), exact=exact)
            protein = proteome(genes, phases, seqs, dest / f"{arm}.pep", prot.CODON_TABLE)
            counts.append(
                dict(
                    **labels,
                    **diag,
                    **protein,
                    coding_ids=audit["coding_ids"],
                    unique_cds=len(calls),
                    extended_stops=audit["extended_stop"],
                    phase_missing=audit["unknown_first_phase"],
                    phase_disagreements=audit["conflicting_phase"],
                    independent_chain_support="NA",
                )
            )
            print("SCORED", sp, arm, len(calls))
            del genes, phases, calls, longest_pred
        for arm, x in store.items():
            for base in bases(arm):
                y = store[base]
                pair = contrast(x, y)
                paired.append(dict(species=sp, arm=arm, baseline=base, **pair))
                averages[arm, base].append((pair["delta"], x["draws"] - y["draws"]))
    macro = []
    for (arm, base), items in averages.items():
        if len(items) != 4:
            continue
        values, draws = zip(*items)
        lo, hi = interval(np.mean(draws, axis=0))
        macro.append(
            dict(
                arm=arm,
                baseline=base,
                species=4,
                delta=float(np.mean(values)),
                low=lo,
                high=hi,
                joint_decision="NA",
            )
        )
    if len(counts) != len(expected):
        raise ValueError("Missing results")
    for name, rows in [
        ("structural", scores),
        ("diagnostics", counts),
        ("blocks", by_block),
        ("paired", paired),
        ("macro", macro),
    ]:
        write(output / f"{name}.tsv", rows)
    result = dict(
        lock=LOCK,
        inventory=register,
        code=digest(Path(__file__)),
        scorer=SCORE_CODE,
        seed=20261216,
        replicates=10000,
        arms=len(counts),
        regional_tables={p.name: digest(p) for p in output.glob("*.tsv")},
        independent_molecules="unconfirmed",
        joint_decision=None,
    )
    (output / "COMPLETE.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PANEL_VERIFIED", len(counts), len(paired))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("root", "manifest", "inventory"):
        p.add_argument(key, type=Path)
    p.add_argument("register")
    p.add_argument("output", type=Path)
    run(**vars(p.parse_args()))
