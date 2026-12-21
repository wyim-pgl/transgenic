import csv
from pathlib import Path


def test_accessions_and_roles():
    import pytest
    from verify_headers import validate
    root=Path(__file__).resolve().parent
    with (root/"bam_headers.tsv").open() as f:
        records=list(csv.DictReader(f,delimiter="\t"))
    validate(records)
    for broken in (records[:-1],records[:-1]+records[:1],records+[records[1]]):
        with pytest.raises(ValueError):
            validate(broken)
