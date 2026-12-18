"""Read-level follow-up on one leaf library. No independent molecule claims."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

import plant_repeat_support as rs

sc, red, panel = rs.sc, rs.red, rs.panel
TOOLS = ("HEL", "TG_DN", "ANN", "TIB")


def index_read(index, chrom, strand, blocks, introns):
    if not introns or strand not in ("+", "-") or sc.introns(blocks) != introns:
        raise ValueError("Invalid stranded read chain")
    for j, gap in enumerate(introns):
        index.setdefault((chrom, strand, gap), []).append((j, blocks, introns))


def chain_hits(index, key):
    chrom, strand, blocks = key
    gaps = sc.introns(blocks)
    if not gaps:
        return None
    return sum(chain[j:j+len(gaps)] == gaps and exons[j][0] <= blocks[0][0]
               and exons[j+len(gaps)][1] >= blocks[-1][1]
               for j, exons, chain in index.get((chrom, strand, gaps[0]), ()))


def coordinates(items):
    return tuple(tuple(map(int, item.split("-"))) for item in items.split(",") if item)


def read_leaf(folder, genome):
    meta = json.loads(red.checked(folder / "qc.json",
        "c64572fcbf920b23373889f79b6a493ac8d38464a7fbd209d53d66f1d822e97f").read_text())
    assert meta["role"] == "lr_holdout" and meta["species"] == "Vpi"
    source = red.checked(folder / "intervals.tsv.gz", meta["intervals"])
    ids, reads, index = set(), [], {}
    chains = Counter()
    with gzip.open(source, "rt") as f:
        for line in f:
            chrom, strand, spot, blocks, introns = line.rstrip("\n").split("\t")
            assert spot.startswith(meta["run"] + ".") and spot not in ids
            ids.add(spot)
            blocks, introns = coordinates(blocks), coordinates(introns)
            reads.append((chrom, strand, blocks))
            if introns:
                index_read(index, chrom, strand, blocks, introns)
                chains[chrom,strand,introns] += 1
    assert len(reads) == meta["stats"]["filtered"]
    assert sum(chains.values()) == meta["stats"]["stranded_spliced"]
    assert len(chains) == meta["stats"]["raw_chains"]
    assert sum(n>=2 for n in chains.values()) == meta["stats"]["raw_chains_two_reads"]
    return rs.mark(genome, reads), index


def main(base, work, output):
    folder = work / "repeat/vpi_leaf"
    leaf_meta = folder / "qc.json"
    assert leaf_meta.is_file()
    entries, _ = rs.panel_gate(work / "panel", work / "runtime/runs_final18.tsv",
        "e7a8cd9a9c33738480d7067a1b2eacfd2ce71d1bf46d66483ca619dbdc928c03",
        "fcbf46df5a587f2a03c9b8446eaea53701db28918dd5571d5254d2eba7c38767")
    rows = [r for r in entries if r["species"]=="Vpi" and r["arm"] in (*TOOLS, "MP")]
    paths = panel.verify_inputs(base, rows, {("Vpi", a) for a in (*TOOLS, "MP")})
    source, = [r for r in red.registers(work / "manifest", work / "repeat/inputs.tsv") if r["species"]=="Vpi"]
    genome, masks = red.load_mask(base, source)
    gff = red.checked(base / "ref/Vpi.nuclear.gff3", source["nuclear_gff_sha256"])
    genes = sc.read_models(gff, genome)[0]
    gold, ref, _, _ = rs.reference_data(genes, masks, sc.block_index(genome))
    gtf = red.checked(base / "prepped/Vpi/rna/assembled.gtf", source["gtf"])
    assembled, _ = rs.assembled(gtf, {ch:len(seq) for ch,seq in genome.items()})
    rna = rs.mark(genome, ((ch, st, ex) for ch, group in assembled.items() for st, _, ex, _ in group))
    mp = red.checked(paths["Vpi","MP"], source["protein"])
    protein = rs.mark(genome, sc.read_models(mp, genome)[1])
    leaf, index = read_leaf(folder, genome)
    models = {a: set(sc.read_models(paths["Vpi",a], genome)[1]) for a in TOOLS}
    joint = red.checked(work / "repeat/membership.tsv",
        "3e624ce28900137408cf8257a20748dee89009a6b2e183ae5558427c2950529e")
    membership = [r for r in panel.read_tsv(joint) if r["species"]=="Vpi" and r["reference"]=="outside"
                  and r["repeat"] in red.BANDS[3:] and r["rna"]==r["protein"]=="none"]
    totals = defaultdict(Counter)
    for key in set.union(*models.values()):
        group = [a for a in TOOLS if key in models[a]]
        high = red.describe(key, masks)[2] >= 3
        flag = (high and rs.relationship(key, gold, ref)==4 and not rs.support(key, rna)
                and not rs.support(key, protein))
        labels = ["all"]
        if flag:
            labels.append("outside_unobserved_ge50")
            if len(group) == 1:
                labels.append("alone_outside_unobserved_ge50")
        overlap = rs.support(key, leaf)
        hits = chain_hits(index, key)
        for tool in group:
            for label in labels:
                totals[tool, label].update(n=1, any_overlap=int(overlap>0), same_strand=int(overlap>=2),
                    same_ge50=int(overlap==3), multi=int(hits is not None),
                    chain_one_or_more=int(bool(hits)), chain_two_or_more=int((hits or 0)>=2))
    records = []
    for (tool, label), row in sorted(totals.items()):
        if label != "all":
            check = sum(int(r["n"]) for r in membership if r[tool]=="1"
                        and (not label.startswith("alone") or sum(int(r[k]) for k in TOOLS)==1))
            assert row["n"] == check
        assert row["chain_two_or_more"] <= row["chain_one_or_more"] <= row["same_ge50"] <= row["same_strand"]
        records.append(dict(species="Vpi", arm=tool, group=label, **row, independent_molecules=None))
    assert len(records)==12
    if output.exists():
        raise FileExistsError(output)
    panel.write(output, records)
    print("LEAF_READ_COUNTS_VERIFIED", len(records), rs.digest(output))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
