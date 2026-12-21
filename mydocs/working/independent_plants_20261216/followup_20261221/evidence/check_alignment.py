"""Detect mismatches between the archive, cleaned pair count and mapped records."""
import pytest


def test_pair_and_end_counts():
    from audit_alignment import reconcile
    fields = {"before_filtering": {"total_reads": 26}, "after_filtering": {"total_reads": 20}}
    report = """HISAT2 summary stats:
    Total pairs: 10
        Aligned concordantly or discordantly 0 time: 3 (30.00%)
        Aligned concordantly 1 time: 5 (50.00%)
        Aligned concordantly >1 times: 1 (10.00%)
        Aligned discordantly 1 time: 1 (10.00%)
    Total unpaired reads: 6
        Aligned 0 time: 2 (33.33%)
        Aligned 1 time: 3 (50.00%)
        Aligned >1 times: 1 (16.67%)
    Overall alignment rate: 90.00%"""
    assert reconcile(13,fields,report,18) == 10
    for raw, log, n in [(12,report,18),(13,report,17),(13,report.replace("1 time: 5","1 time: 6"),18),
                        (13,report.replace("reads: 6","reads: 5"),18),(13,report.split("Overall")[0],18)]:
        with pytest.raises(ValueError):
            reconcile(raw, fields, log, n)
