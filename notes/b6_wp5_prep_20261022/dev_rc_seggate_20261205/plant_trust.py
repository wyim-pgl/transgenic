"""Select complete CDS models from frozen calls. No reference annotations or reads."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from eval_step2_dag_oof import rb, S4
from independent_inputs import digest
import plant_gff
import plant_merge
import plant_panel as panel
from plant_repeat import checked
import plant_score as sc

INVENTORY = "e7a8cd9a9c33738480d7067a1b2eacfd2ce71d1bf46d66483ca619dbdc928c03"
ASSEMBLIES = "4e3d0532f76277d0bebddd31feb79c98f96761ae88832df1ad90a2133cfef5cd"
TILES = "eb8cc2923d92261f2dd68a3d4b93661b92c28912c704a6233846d1a733f4c4e6"
DONORS = ("HEL", "ANN", "TIB", "BR3")
SOURCES = {d: (d, "TG_DN", "A1_"+d, "B_lr_ont_"+d, "Hybrid_"+d) for d in DONORS}
SOURCES.update(DNA=("ANN", "TG_DN", "TIB"), EV=("TG_EV", "TG_DN", "TG_PROT"))


def bins(key):
    chrom, strand, blocks = key
    for i in range(blocks[0][0]//20000, (blocks[-1][1]-1)//20000+1):
        yield chrom, strand, i


def refine(primary, proposals, centers=None, protected=(), within=False):
    """Keep the donor by default. No partial exon grafts or cross-locus replacements."""
    if not primary:
        raise ValueError("Empty donor")
    index = defaultdict(list)
    for key in primary:
        for b in bins(key):
            index[b].append(key)
    audit = Counter(bridges=0, additions=0, changes=0, splits=0)
    choices = defaultdict(list)
    locked = set(primary)
    for key in proposals - primary:
        a, b = key[2][0][0], key[2][-1][1]
        hits = {p for i in bins(key) for p in index[i]
                if p[2][0][0] < b and p[2][-1][1] > a}
        if not hits:
            if centers is None and not within:
                locked.add(key)
                audit["additions"] += 1
        elif len(hits) > 1:
            audit["bridges"] += 1
        else:
            p, = hits
            choices[p].append(key)

    gated = locked.copy()
    for p, group in choices.items():
        if p in proposals or p in protected:
            continue
        if within and (len(group) != 1 or group[0][2][0][0] < p[2][0][0]
                       or group[0][2][-1][1] > p[2][-1][1]):
            continue
        group.sort()
        if any(x[2][-1][1] > y[2][0][0] for x, y in zip(group, group[1:])):
            continue
        overlap = [S4._cds_overlap_bp(p[2], q[2]) for q in group]
        if 2*sum(overlap) < sc.lengths(p) or any(
                2*n < sc.lengths(q) for n, q in zip(overlap, group)):
            continue
        if len(group) == 1:
            q, = group
            if sc.introns(p[2]) == sc.introns(q[2]):
                continue
            if centers is not None and centers[q] >= centers[p]:
                continue
            audit["changes"] += 1
        else:
            audit["splits"] += 1
        gated.remove(p)
        gated.update(group)
    return locked, gated, audit


def write_models(path, phases, genome, parents=None):
    """CDS-only output, retaining original multi-transcript families and first phases."""
    if path.exists():
        raise FileExistsError(path)
    groups = defaultdict(list)
    for key, phase in sorted(phases.items()):
        chrom, strand, blocks = key
        feats = []
        for a, b in (blocks if strand == "+" else reversed(blocks)):
            feats.append(("CDS", a, b, str(phase)))
            phase = (phase - (b-a)) % 3
        groups[parents.get(key, key) if parents else key].append(
            dict(strand=strand, feats=feats, cds_coords=blocks))
    genes = []
    for (chrom, strand, _), txs in groups.items():
        sig = tuple(sorted({iv for tx in txs for iv in tx["cds_coords"]}))
        genes.append(S4.GeneCandidate(chrom, strand, sig[0][0], max(b for a,b in sig),
                                      sig, 0, True, 0, txs))
    genes.sort(key=lambda g: (g.chrom, g.start0, g.end0, g.strand))
    S4.write_candidates_gff3(genes, path, source="TransGenic_"+path.stem, cds_only=True)
    with path.open() as fh:
        counts = plant_gff.verify(fh, {k:len(v) for k,v in genome.items()})
    if counts["transcripts"] != len(phases) or sc.read_models(path, genome)[1] != phases:
        raise ValueError(f"CDS round trip failed: {path}")


def tile_choices(primary, calls):
    centers, windows, interior = {}, defaultdict(set), set()
    for c in calls:
        k = c.chrom, c.strand, c.cds_sig
        windows[k].add(c.source_tile)
        if c.is_interior:
            interior.add(k)
        dist = c.dist_center if c.is_interior else float("inf")
        centers[k] = min(centers.get(k, dist), dist)
    if not primary <= centers.keys():
        raise ValueError("Missing primary structure in raw windows")
    protected = {k for k in primary if len(windows[k]) > 1}
    return [refine(primary, interior - primary, centers, protected, within)[1:]
            for within in (False, True)]


def raw_calls(sp, genome, row, table, incoming):
    receipts = plant_merge.partition_receipts(panel.read_tsv(checked(table, TILES)), sp, "ANN")
    directory = incoming / (sp+"_ANN_"+receipts[0]["job"].split("_")[0])
    sizes = {k:len(v) for k,v in genome.items()}
    tiles = S4.plan_tiles(sizes, tile_len=61440, stride=30720)
    rows = plant_merge.load_tasks(directory, receipts, sp, "ANN", tiles, row["nuclear_fasta_sha256"])
    for tile, (i, ch, start, stop, modes) in zip(tiles, rows, strict=True):
        # The ANN shard also carries the unconditional DNA-only output.
        gsf = modes["TG_DN"]
        calls = S4.extract_tile_gene_candidates(
            gsf, ch, start, stop, sizes[ch], rb, tile["is_leftmost"], tile["is_rightmost"],
            edge_margin=1000, source_tile=i)
        if len(calls) != sum(x not in ("", rb.EMPTY) for x in gsf.split("<gene>")):
            raise ValueError("Incomplete raw tile")
        yield from calls


def inputs(root, panel_dir, sp, arms):
    assemblies = panel.read_tsv(checked(panel_dir / "manifest/assemblies.tsv", ASSEMBLIES))
    row, = [r for r in assemblies if r["species"] == sp]
    fasta = checked(root / "prepped" / sp / "nuclear.fa", row["nuclear_fasta_sha256"])
    genome = S4.read_fasta(fasta)
    inventory = panel.read_tsv(checked(panel_dir / "execution/predictions.tsv", INVENTORY))
    rows = [r for r in inventory if r["species"] == sp and r["arm"] in arms]
    paths = panel.verify_inputs(root, rows, {(sp, a) for a in arms})
    return row, genome, {arm: path for (_, arm), path in paths.items()}


def predict(root, panel_dir, incoming, sp, dest):
    arms = set().union(*SOURCES.values())
    row, genome, paths = inputs(root, panel_dir, sp, arms)
    dest.mkdir(exist_ok=False, parents=True)
    reports = []
    shared = {}
    for name, (donor, *voters) in SOURCES.items():
        for arm in (donor, *voters):
            if arm not in shared:
                genes, phases, stats = sc.read_models(paths[arm], genome)
                if not phases or stats["conflicting_phase"] or stats["unknown_first_phase"]:
                    raise ValueError(f"Invalid coding calls: {arm}")
                shared[arm] = genes, phases
        genes, original = shared[donor]
        parents = {k:g for g, group in genes.items() for k in group}
        if len(parents) != sum(map(len, genes.values())):
            raise ValueError("Ambiguous parent")
        multi = {k for k,g in parents.items() if len(genes[g]) > 1}
        candidates = set.intersection(*(set(shared[a][1]) for a in voters))
        locked, gated, audit = refine(set(original), candidates, protected=multi)
        modes = [("Lock", locked, dict(audit, changes=0, splits=0)), ("Gate", gated, audit)]
        if name in ("HEL", "DNA"):
            _, patch, counts = refine(set(original), candidates, protected=multi, within=True)
            modes.append(("Patch", patch, counts))
        for mode, selected, counts in modes:
            arm = mode+"_"+name
            out = dest / (arm+".gff3")
            phases = {k: original[k] if k in original else shared[voters[0]][1][k] for k in selected}
            write_models(out, phases, genome, parents)
            reports.append(dict(species=sp, arm=arm, donor=donor, pred=len(selected),
                                sha256=digest(out), **counts))
            print("FROZEN", sp, arm, len(selected), flush=True)
        for a in voters:
            if a.startswith(("Hybrid_", "A1_", "B_lr_ont_")):
                del shared[a]

    dn = shared["TG_DN"][1]
    calls = raw_calls(sp, genome, row, panel_dir / "execution/delta/verified_decoding.tsv", incoming)
    for arm, (selected, audit) in zip(("Tile_DN", "Patch_DN"), tile_choices(set(dn), calls), strict=True):
        out = dest / (arm+".gff3")
        write_models(out, {k:dn.get(k, 0) for k in selected}, genome)
        reports.append(dict(species=sp, arm=arm, donor="TG_DN", pred=len(selected),
                            sha256=digest(out), **audit))
    panel.write(dest / "frozen.tsv", reports)
    print("DONE", sp, len(reports), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("panel_dir", type=Path)
    parser.add_argument("incoming", type=Path)
    parser.add_argument("species")
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    predict(args.root, args.panel_dir, args.incoming, args.species, args.dest)
