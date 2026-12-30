"""Patch Helixer using four TransGenic calls on the same assembly. Writes CDS-only GFF3 with new IDs."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from independent_inputs import digest
from plant_repeat import fasta
import plant_score as sc
from plant_trust import refine, write_models


def apply(assembly, donor, voters, output):
    if output.suffix.lower() == ".gz":
        raise ValueError("Choose an uncompressed GFF3 output")
    if output.exists():
        raise FileExistsError(output)
    if len(voters) != 4 or len({digest(p) for p in [donor, *voters]}) != 5:
        raise ValueError("Expected Helixer and four distinct prediction files")
    genome = {}
    for name, seq in fasta(assembly):
        if not seq or name in genome:
            raise ValueError(f"Empty or repeated sequence: {name}")
        genome[name] = seq.upper()
    models = []
    for path in [donor, *voters]:
        genes, phases, stats = sc.read_models(path, genome)
        if not phases or stats["conflicting_phase"] or stats["unknown_first_phase"]:
            raise ValueError(f"Missing or inconsistent CDS models: {path}")
        if path == donor and (len(genes) != len(phases) or stats["coding_ids"] != len(phases)
                              or any(len(group) != 1 for group in genes.values())):
            raise ValueError(f"Expected one distinct phased CDS model per Helixer gene: {path}")
        models.append(phases)
    primary, dn, a1, ont, hybrid = models
    agreed = dn.keys() & a1.keys() & ont.keys() & hybrid.keys()
    _, selected, counts = refine(set(primary), agreed, within=True)
    if len(selected) != len(primary):
        raise ValueError("Patch changed the number of transcripts")
    with TemporaryDirectory(dir=output.parent) as folder:
        path = Path(folder) / "Patch_HEL.gff3"
        # A fragmented assembly can include contigs without any Helixer genes.
        annotated = {ch:genome[ch] for ch, _, _ in primary}
        write_models(path, {k:primary[k] if k in primary else dn[k] for k in selected}, annotated)
        output.hardlink_to(path)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fasta", "helixer", "tg_dn", "a1_hel", "b_lr_ont_hel", "hybrid_hel", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(apply(args.fasta, args.helixer, [args.tg_dn, args.a1_hel, args.b_lr_ont_hel, args.hybrid_hel],
                args.output))
