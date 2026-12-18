"""Classify each distinct CDS structure once across the four DNA-only tools."""
from collections import Counter
import json
from pathlib import Path
import sys

import plant_repeat_support as rs

TOOLS = ("HEL", "TG_DN", "ANN", "TIB")
FIELDS = ("species", "repeat", "stratum", "reference", "rna", "protein")


def membership(sp, calls, masks, genes, rna, protein):
    gold = set().union(*genes.values())
    ref = rs.reference_masks(masks, genes)
    counts = Counter()
    for key in set().union(*calls.values()):
        _, _, band, group = rs.red.describe(key, masks)
        flags = tuple(int(key in calls[t]) for t in TOOLS)
        relation = rs.MATCH[rs.relationship(key, gold, ref)]
        obs = tuple(rs.OBS[rs.support(key, src)] for src in (rna, protein))
        counts[(sp, rs.red.BANDS[band], group, relation, *obs, *flags)] += 1
    return [dict(zip(FIELDS + TOOLS + ("n",), (*k, n))) for k, n in sorted(counts.items())]


def check_margins(rows, original):
    for tool in TOOLS:
        actual, expected = Counter(), Counter()
        for row in rows:
            if row[tool]:
                actual[tuple(row[k] for k in FIELDS)] += row["n"]
        for row in original:
            if row["arm"] == tool:
                expected[tuple(row[k] for k in FIELDS)] += int(row["n"])
        if not expected or actual != expected:
            raise ValueError(f"Support counts changed for {tool}")


def for_species(row, root, paths):
    sp = row["species"]
    genome, masks = rs.red.load_mask(root, row)
    gff = rs.red.checked(root / "ref" / (sp + ".nuclear.gff3"), row["nuclear_gff_sha256"])
    genes = rs.sc.read_models(gff, genome)[0]
    gtf = rs.red.checked(root / "prepped" / sp / "rna/assembled.gtf", row["gtf"])
    transcripts, _ = rs.assembled(gtf, {ch: len(seq) for ch, seq in genome.items()})
    rna = rs.mark(genome, ((ch, s, ex) for ch, group in transcripts.items() for s, _, ex, _ in group))
    mp = rs.red.checked(paths[sp, "MP"], row["protein"])
    protein = rs.mark(genome, rs.sc.read_models(mp, genome)[1])
    calls = {t: set(rs.sc.read_models(paths[sp, t], genome)[1]) for t in TOOLS}
    return membership(sp, calls, masks, genes, rna, protein)


def run(root, manifest, inputs, inventory, panel, audit, checksum, output):
    meta = json.loads(rs.red.checked(audit / "CHECKED.json", checksum).read_text())
    if (meta["inputs"] != rs.red.INPUTS or meta["code"] != rs.digest(Path(rs.__file__))
            or meta["composition_code"] != rs.digest(Path(rs.red.__file__))):
        raise ValueError("Different evidence audit")
    entries, scores = rs.panel_gate(panel, inventory, meta["inventory"], meta["panel"])
    paths = rs.panel.verify_inputs(root, entries, set(scores))
    original = rs.panel.read_tsv(rs.red.checked(audit / "support.tsv", meta["results"]["support.tsv"]))
    rows = []
    for row in rs.red.registers(manifest, inputs):
        rows.extend(for_species(row, root, paths))
    check_margins(rows, original)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    rs.panel.write(output, rows)
    print("MEMBERSHIP_VERIFIED", len(rows), sum(row["n"] for row in rows), rs.digest(output))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:7]), sys.argv[7], Path(sys.argv[8]))
