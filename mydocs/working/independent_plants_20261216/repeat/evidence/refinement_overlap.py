"""Post hoc CDS comparison. Only read frozen inputs and emit aggregate counts."""
from collections import Counter
from pathlib import Path
import sys

import plant_repeat_support as rs

SOURCES = ("HEL", "ANN", "TIB")
METHODS = ("A1", "B_lr_ont", "Hybrid")


def flow(before, after, genome):
    models = after["pred"]
    mask = rs.mark(genome, models)
    rows = []
    for group, keys in before.items():
        retained = keys & models
        changed = Counter(rs.support(k, mask) for k in keys - retained)
        if group == "unique_outside_unobserved_ge50":
            final = gained = "NA"  # Membership is defined only for the four original DNA tools.
        else:
            assert retained == (keys & after[group])
            final = len(after[group])
            gained = final - len(retained)
        rows.append(dict(group=group, before=len(keys), identical=len(retained),
                         different_same=changed[2]+changed[3], opposite_only=changed[1],
                         no_overlap=changed[0], after=final, gained=gained, lost=sum(changed.values())))
    return rows


def inputs(row, root, paths):
    sp = row["species"]
    genome, masks = rs.red.load_mask(root, row)
    gff = rs.red.checked(root/"ref"/(sp+".nuclear.gff3"), row["nuclear_gff_sha256"])
    genes, gold, _ = rs.sc.read_models(gff, genome)
    gold = set(gold)
    ref = rs.reference_masks(genome, genes)
    gtf = rs.red.checked(root/"prepped"/sp/"rna/assembled.gtf", row["gtf"])
    tx, _ = rs.assembled(gtf, {ch: len(seq) for ch, seq in genome.items()})
    rna = rs.mark(genome, ((ch, s, ex) for ch, ts in tx.items() for s, _, ex, _ in ts))
    mp = rs.red.checked(paths[sp, "MP"], row["protein"])
    protein = rs.mark(genome, rs.sc.read_models(mp, genome)[1])

    return genome, masks, gold, ref, rna, protein


def subsets(keys, masks, gold, ref, rna, protein):
    high = {k for k in keys if rs.red.describe(k, masks)[2] >= 3}
    outside = {k for k in high if rs.relationship(k, gold, ref) == rs.MATCH.index("outside")
               and not rs.support(k, rna) and not rs.support(k, protein)}
    return dict(pred=keys, exact=keys & gold, exact_ge50=high & gold,
                unmatched_ge50=high - gold, outside_unobserved_ge50=outside)


def compare(row, root, paths, scores):
    sp = row["species"]
    genome, masks, gold, ref, rna, protein = inputs(row, root, paths)

    def models(arm):
        calls = set(rs.sc.read_models(paths[sp, arm], genome)[1])
        if (len(calls & gold), len(calls), len(gold)) != scores[sp, arm]:
            raise ValueError(f"Unexpected counts: {sp} {arm}")
        return calls

    def groups(keys):
        return subsets(keys, masks, gold, ref, rna, protein)

    dna = {name: models(name) for name in (*SOURCES, "TG_DN")}
    for src in SOURCES:
        raw = groups(dna[src])
        raw["unique_outside_unobserved_ge50"] = raw["outside_unobserved_ge50"].difference(
            *(keys for name, keys in dna.items() if name != src))
        for method in METHODS:
            arm = method + "_" + src
            for item in flow(raw, groups(models(arm)), genome):
                yield dict(species=sp, source=src, arm=arm, **item)


def frozen(base, work):
    entries, scores = rs.panel_gate(work/"panel", work/"runtime/runs_final18.tsv",
        "e7a8cd9a9c33738480d7067a1b2eacfd2ce71d1bf46d66483ca619dbdc928c03",
        "fcbf46df5a587f2a03c9b8446eaea53701db28918dd5571d5254d2eba7c38767")
    return rs.panel.verify_inputs(base, entries, set(scores)), scores


def main(base, work, out):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    paths, scores = frozen(base, work)
    rows = []
    for row in rs.red.registers(work/"manifest", work/"repeat/inputs.tsv"):
        rows.extend(compare(row, base, paths, scores))
        print("COMPARED", row["species"], len(rows), flush=True)
    assert len(rows) == 4 * len(SOURCES) * len(METHODS) * 6
    rs.panel.write(out, rows)
    print("CHECKED", rs.digest(out))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
