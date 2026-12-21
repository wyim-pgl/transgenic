import pytest


def test_reject_partial_fastq_or_partial_mapping_log():
    from finish_alignment import check_logs
    dump = "spots read      : 3,100\nreads read      : 6,200\nreads written   : 6,200\n"
    correct = "Total pairs: 3001\nOverall alignment rate: 93.57%\n"
    assert check_logs(dump, "fastp v1.4.0, time used: 1 seconds\n",correct,3100)==93.57
    for d,f,r in [(dump.replace("reads written","partial"),"fastp v1.4.0, time used: 1 seconds",correct),
                  (dump,"fastp v1.4.0, time used: 1 seconds",correct+"Killed\n"),
                  (dump.replace("6,200","6,198"),"fastp v1.4.0, time used: 1 seconds",correct),
                  (dump,"failed",correct)]:
        with pytest.raises(ValueError):
            check_logs(d,f,r,3100)
