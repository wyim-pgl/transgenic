"""Reproduce planning estimates in USD from the NCBI original BAM sizes."""
import csv
from pathlib import Path

here = Path(__file__).parent
with (here / "ncbi_originals.tsv").open() as f:
    bam = {r["run"]: int(r["bytes"]) for r in csv.DictReader(f, delimiter="\t")
           if r["original"].endswith(".bam")}
core = ["SRR33464596", "SRR38033593", "SRR16991519", "SRR21821661"]
all_five = core + ["SRR29758218"]
assert set(bam) == set(all_five)
assert sum(bam[a] for a in core) == 176066280187
assert sum(bam.values()) == 305867889890
with (here / "transfer_budget.tsv").open("w") as f:
    w = csv.writer(f, delimiter="\t", lineterminator="\n")
    w.writerow(["selection", "count", "bytes", "GB", "GiB", "location", "billed_days",
                "storage_usd", "total_if_100_GiB_free_usd", "total_if_no_allowance_usd"])
    for name, acc in [(k, [k]) for k in all_five] + [("core", core), ("all_bam", all_five)]:
        b = sum(bam[a] for a in acc)
        g = b / 2**30
        for zone, price, outbound in [("AWS_us-east-1", .023, .09), ("GCP_us-east1", .020, .12)]:
            for days in [1, 7, 14, 30]:
                storage = g * price * days / 30
                totals = [storage + max(0, g-free)*outbound for free in (100, 0)]
                w.writerow([name, len(acc), b, f"{b/1e9:.2f}", f"{g:.2f}", zone, days,
                            f"{storage:.4f}", *(f"{t:.2f}" for t in totals)])
