"""Check every held-out run plus the registered duplicate separately."""
import csv
import sys

RUNS = {"SRR33464596","SRR38033593","SRR21821661","SRR16979014","SRR16991519","SRR29758218"}


def validate(rows):
    headers = {r["accession"]:r for r in rows}
    if len(rows)!=len(RUNS) or headers.keys()!=RUNS:
        raise ValueError("The held-out and duplicate-check accessions are incomplete or duplicated")
    if headers["SRR16991519"]["header_sha256"]!=headers["SRR16979014"]["header_sha256"]:
        raise ValueError("Unexpected change in the two Zoysia header checksums")


if __name__=="__main__":
    with open(sys.argv[1]) as f:
        validate(list(csv.DictReader(f,delimiter="\t")))
