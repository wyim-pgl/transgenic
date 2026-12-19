"""Check the frozen chromosome reference against the paired Kazusa files and the original /TE labels."""
from collections import Counter
from pathlib import Path
import gzip
import re
import sys

import plant_repeat_support as rs

red, panel, sc = rs.red, rs.panel, rs.sc
SP = "Zjp"


def records(path):
    data, tags = {}, set()
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as f:
        for row in f:
            if row.startswith(">"):
                name, *rest = row[1:].split()
                assert name not in data
                data[name] = ""
                if "/TE" in rest:
                    tags.add(name)
            else:
                data[name] += row.strip().upper()
    assert data and all(data.values())
    return data, tags


def source_key(name, cds):
    if name in cds:
        return name
    match = re.fullmatch(r"Zjn_sc[23](\d{4}\..+)", name)
    if not match:
        raise ValueError("No matching scaffold identifier")
    return "Zjn_sc0" + match.group(1)


def main(base, work, folder):
    src, = [r for r in red.registers(work / "manifest", work / "repeat/inputs.tsv") if r["species"] == SP]
    genome, masks = red.load_mask(base, src)
    ref_file = red.checked(base / "ref/Zjp.nuclear.gff3", src["nuclear_gff_sha256"])
    genes, phases, _ = sc.read_models(ref_file, genome)
    by_key = {key: parent[-1] for parent, models in genes.items() for key in models}
    tags = set()
    with ref_file.open() as f:
        for row in f:
            columns = row.rstrip().split("\t")
            if len(columns)==9 and columns[2]=="gene" and "Tag=/TE" in columns[8].split(";"):
                tags.add(columns[8].split("ID=")[1].split(";")[0])
    cds, te = records(red.checked(folder/"ZJN_r1.1.cds.gz",
        "44331bb4c994a0cbb0d0d227cc96fbfc912430af8840e853c76d4bce1d9dc52c"))
    pep, te_pep = records(red.checked(folder/"ZJN_r1.1.pep.gz",
        "b1884a21f66046cb1d607f6ca4b4ca9205dd5aedbac064168b0e12db9b4305e4"))
    assert pep.keys()==cds.keys() and te_pep==te and len(pep)==59271
    extracted, _ = records(folder/"gffread.cds")
    translated, _ = records(folder/"gffread.pep")
    scored, _ = records(red.checked(work/"panel/Zjp/reference.pep",
        "dc69fb6848dac60fa4080f7952fa1c352f0187b3c2bf64bac6d09050327965dc"))
    assert len(extracted)==len(scored)==len(by_key)==len(genes)==49103
    assert set(by_key.values())==extracted.keys()==translated.keys()
    counts = Counter()
    included = set()
    for i, key in enumerate(sorted(phases), 1):
        gene = by_key[key]
        original = source_key(gene, cds)
        if original in included or cds[original] != extracted[gene]:
            raise ValueError(f"Ambiguous ID or different CDS {gene}")
        included.add(original)
        assert (gene in tags) == (original in te)
        a, b = pep[original], scored[f"p{i}"]
        counts["direct" if original==gene else "renamed"] += 1
        counts["official_stop"] += "*" in a
        counts["same_length"] += len(a)==len(b)
        counts["exact_raw"] += a==b
        counts["exact_stop_as_x"] += a.replace("*","X")==b
        counts["gffread_stop_as_x"] += translated[gene].replace(".","X").replace("*","X")==b
        if a.replace("*","X")!=b:
            counts["different_length"] += len(a)!=len(b)
            counts["different_ambiguous"] += any(c not in "ACGT" for c in cds[original])
    hist = dict(official=len(pep), official_te=len(te), chromosome=len(by_key), chromosome_te=len(tags),
                matched_cds=len(included), outside=len(pep)-len(included), **counts)
    entries, _ = rs.panel_gate(work/"panel", work/"runtime/runs_final18.tsv",
        "e7a8cd9a9c33738480d7067a1b2eacfd2ce71d1bf46d66483ca619dbdc928c03",
        "fcbf46df5a587f2a03c9b8446eaea53701db28918dd5571d5254d2eba7c38767")
    tools = ("HEL","TG_DN","TIB","ANN","Hybrid_HEL","TG_PROT","TG_EV","BR3","GAL","TG_LR")
    allowed = {(SP, arm) for arm in tools}
    subset = [r for r in entries if (r["species"],r["arm"]) in allowed]
    paths = panel.verify_inputs(base, subset, allowed)
    high = {k for k in by_key if red.describe(k, masks)[2]>=3}
    tagged = {k for k, name in by_key.items() if name in tags}
    gold = set(by_key)
    result = []
    for arm in ("reference",) + tools:
        calls = gold if arm=="reference" else set(sc.read_models(paths[SP,arm],genome)[1])
        matched = calls & gold
        result.append(dict(arm=arm, all_matches=len(matched), te_matches=len(matched & tagged),
                           matches_ge50=len(matched & high), te_matches_ge50=len(matched & tagged & high),
                           unmarked_matches_ge50=len((matched & high) - tagged)))
    for label, ids in (("release", set(pep)), ("placed", included)):
        with (folder/(label+".pep")).open("x") as out:
            for name, sequence in pep.items():
                if name in ids:
                    out.write(f">{name}\n{sequence}\n")
    panel.write(folder/"source_check.tsv", [hist])
    panel.write(folder/"te_matches.tsv", result)
    print("REFERENCE_CDS_VERIFIED", len(included), len(result))


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
