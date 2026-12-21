"""The audit must detect gaps, changed names and truncated records."""
import io

import pytest

from read_ids import summarize


def test_ordered_lines():
    fastq=b"@SRR1.1 1/1\nAC\n+\n!!\n@SRR1.2 2/1\nT\n+\n!\n"
    source=b"1\tAC\n2\tT\n"
    assert summarize(io.BytesIO(fastq),"SRR1",True)==summarize(io.BytesIO(source),"SRR1",False)
    assert summarize(io.BytesIO(source),"SRR1",False)[:2]==(2,3)
    for broken in (fastq.replace(b".2 2/1",b".2 1/1"),fastq[:-2],fastq.replace(b"!!",b"!"),fastq.replace(b"SRR1",b"SRR2")):
        with pytest.raises(ValueError):
            summarize(io.BytesIO(broken),"SRR1",True)
    with pytest.raises(ValueError):
        summarize(io.BytesIO(b"2\tAC\n1\tT\n"),"SRR1",False)
    with pytest.raises(ValueError):
        summarize(io.BytesIO(b""),"SRR1",False)
