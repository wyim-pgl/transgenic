"""Post hoc repeat composition of frozen DNA predictions, without reading annotation."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np

from independent_inputs import digest
import plant_panel as panel
import plant_score as sc

DNA = ("TG_DN", "HEL", "ANN", "TIB")
CUTS = ("any", "ge25", "ge50", "ge80", "full")
BANDS = ("zero", "lt25", "25_to_lt50", "50_to_lt80", "80_to_lt100", "full")
GROUPS = ("single_short", "single_long", "multi_short", "multi_long")
INPUTS = "02b72a88aafb8603cc7c6e50f1689b64b78555a7f76806f261d9fcb092e85474"
# Public, immutable execution/predictions.tsv at 9124f31 (only the 16 DNA rows are used).
SNAPSHOT = "982c2c055376847f33ff48ae5aabec7cd61860b93c1fa631972929c6159eb26e"


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Changed file: {path}")
    return path


def fasta(path):
    name, seq = None, []
    with path.open() as stream:
        for line in stream:
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(seq)
                name, seq = line[1:].split()[0], []
            else:
                seq.append(line.strip())
    if name is not None:
        yield name, "".join(seq)


def read_mask(directory, expected_bp):
    soft = directory / "soft"
    genome = {}
    for ch, sequence in fasta(directory / "nuclear.fa"):
        if ch in genome or not sequence or sequence != sequence.upper():
            raise ValueError("Non-unique or masked source sequence")
        genome[ch] = sequence
    masks = {ch: bytearray(len(s)) for ch, s in genome.items()}
    prev = defaultdict(int)
    total = 0
    with (soft / "positions.tsv").open() as stream:
        for line in stream:
            ch, start, end = line.split()
            a, b = int(start), int(end)
            if ch not in masks or not prev[ch] <= a < b <= len(masks[ch]):
                raise ValueError("Out-of-range, unsorted or overlapping Red intervals")
            masks[ch][a:b] = b"\x01" * (b-a)
            total += b-a
            prev[ch] = b
    if not genome or total != expected_bp:
        raise ValueError("Red interval total differs from run report")
    # Red can lowercase ambiguous bases too. Verify every position, including n.
    case = bytes(int(97 <= x <= 122) for x in range(256))
    for ch, (name, masked) in zip(genome, fasta(soft / "nuclear.fa"), strict=True):
        if name != ch or masked.upper() != genome[ch] or masked.encode("ascii").translate(case) != masks[ch]:
            raise ValueError(f"Red case or sequence mismatch: {ch}")
    return genome, masks


def registers(manifest, inputs):
    checked(Path(sc.__file__), panel.SCORE_CODE)
    checked(manifest / "locked.sha256", panel.LOCK)
    table = manifest / "assemblies.tsv"
    checked(table, "4e3d0532f76277d0bebddd31feb79c98f96761ae88832df1ad90a2133cfef5cd")
    sources = {r["species"]: r for r in panel.read_tsv(checked(inputs, INPUTS))}
    return [dict(row, **{k: v for k, v in sources[row["species"]].items() if k != "species"})
            for row in panel.read_tsv(table)]


def load_mask(root, row):
    directory = root / "prepped" / row["species"]
    checked(directory / "nuclear.fa", row["nuclear_fasta_sha256"])
    checked(directory / "soft/nuclear.fa", row["soft_fasta"])
    checked(directory / "soft/positions.tsv", row["red_bed"])
    genome, masks = read_mask(directory, int(row["repeat_bp"]))
    if len(genome) != int(row["n_seq"]) or sum(map(len, genome.values())) != int(row["bp"]):
        raise ValueError("Wrong assembly length or sequence count")
    return genome, masks


def band(red, length):
    if not 0 <= red <= length or not length:
        raise ValueError("Invalid repeat coverage")
    if not red:
        return 0
    return 1 + (4*red >= length) + (2*red >= length) + (5*red >= 4*length) + (red == length)


def coverage(mask, blocks):
    return sum(mask.count(1, a, b) for a, b in blocks)


def describe(key, masks):
    chrom, _, cds = key
    blocks = sc.union(cds)
    length = sum(b-a for a, b in blocks)
    red = coverage(masks[chrom], blocks)
    group = ("single" if len(blocks) == 1 else "multi") + ("_short" if length < 1000 else "_long")
    return length, red, band(red, length), group


def composition(sp, arm, keys, masks, raw_count):
    bins = {}
    rows = []
    block = {g: np.zeros(8, dtype=np.int64) for g in GROUPS}
    for key in keys:
        length, red, rank, group = describe(key, masks)
        bins[key] = rank
        block[group][rank] += 1
        block[group][6] += length
        block[group][7] += red
    if not bins or len(bins) > raw_count:
        raise ValueError("Inconsistent CDS counts")
    for name, a in [("all", sum(block.values())), *block.items()]:
        counts = dict(zip(BANDS, map(int, a[:6])))
        counts.update({cut: int(a[i:6].sum()) for i, cut in enumerate(CUTS[:-1], 1)})
        rows.append(dict(species=sp, arm=arm, stratum=name, ids=raw_count if name=="all" else None,
                         unique=int(a[:6].sum()), cds_bp=int(a[6]), red_bp=int(a[7]), **counts))
    return bins, rows


def gap(sp, arm, tool, tg, tool_ids, tg_ids, order, w):
    common = tool.keys() & tg.keys()
    if any(tool[k] != tg[k] for k in common):
        raise ValueError("Same CDS assigned different repeat content")
    exclusive = [tool.keys()-common, tg.keys()-common]
    matrix = np.zeros((len(order), 2, 6), dtype=np.int64)
    for i, models in enumerate((tool, tg)):
        for key in exclusive[i]:
            idx = order[key[0], key[2][0][0]//sc.MB]
            matrix[idx, i, models[key]] += 1
    rows = []
    ids = tool_ids - tg_ids
    unique = len(tool) - len(tg)
    for i, cut in enumerate(CUTS, 1):
        counts = matrix[:, :, i:].sum(axis=2)
        left, right = counts.sum(axis=0)
        delta = int(left - right)
        lo, hi = panel.interval(w @ (counts[:, 0]-counts[:, 1]))
        rows.append(dict(species=sp, tool=arm, baseline="TG_DN", cut=cut, id_gap=ids,
                         duplicate_gap=ids-unique, unique_gap=unique, shared=len(common),
                         only_tool=len(exclusive[0]), only_tg=len(exclusive[1]),
                         only_tool_repeat=int(left), only_tg_repeat=int(right), repeat_gap=delta,
                         other_gap=unique-delta, low=lo, high=hi))
    return rows


def selected(rows, species):
    expected = {(s, m) for s in species for m in DNA}
    chosen = [x for x in rows if x["arm"] in DNA]
    if (len(chosen) != len(expected) or {(x["species"], x["arm"]) for x in chosen} != expected
            or any(x["state"] != "verified" or int(x["transcripts"]) < 1
                   or not re.fullmatch("[a-f0-9]{64}", x["receipt"]) for x in chosen)):
        raise ValueError("Incomplete or unverified DNA predictions")
    return chosen


def run(root, manifest, inputs, snapshot, output):
    assembly = registers(manifest, inputs)
    dna = selected(panel.read_tsv(checked(snapshot, SNAPSHOT)), [r["species"] for r in assembly])
    counts = {(x["species"], x["arm"]): int(x["transcripts"]) for x in dna}
    paths = panel.verify_inputs(root, dna, counts)
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(20261216)
    summary, pairs = [], []
    for row in assembly:
        sp = row["species"]
        genome, masks = load_mask(root, row)
        order = sc.block_index(genome)
        weights = sc.weights(order, rng=rng)
        for arm in DNA:
            genes, models, stats = sc.read_models(paths[sp, arm], genome)
            raw = counts[sp, arm]
            if stats["coding_ids"] != raw:
                raise ValueError(f"Transcript count changed: {sp} {arm}")
            bins, rows = composition(sp, arm, models, masks, raw)
            summary.extend(rows)
            if arm == "TG_DN":
                baseline = bins
            else:
                pairs.extend(gap(sp, arm, bins, baseline, raw, counts[sp, "TG_DN"], order, weights))
            print("MEASURED", sp, arm, raw, len(models), rows[0]["ge50"], flush=True)
            del genes, models
        del genome, masks
    panel.write(output / "composition.tsv", summary)
    panel.write(output / "count_gap.tsv", pairs)
    receipt = dict(snapshot=SNAPSHOT, inputs=INPUTS, code=digest(Path(__file__)), scorer=panel.SCORE_CODE,
                   reference_opened=False, outputs={p.name:digest(p) for p in output.glob("*.tsv")})
    (output / "composition.json").write_text(json.dumps(receipt, indent=2)+"\n")
    print("REPEAT_COMPOSITION_DONE", len(summary), len(pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "manifest", "inputs", "snapshot", "output"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
