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


def test_filter_rejection_counts_are_normal_but_execution_failure_is_not():
    from finish_alignment import check_logs
    ok = ("reads failed due to adapter dimer: 0\nreads failed due to low quality: 12\n"
          "reads failed due to too many N: 2\nreads failed due to too short: 2\nfastp v1.4.0, time used: 2 seconds\n")
    dump="spots read : 15\nreads read : 30\nreads written : 30\n"
    align="Overall alignment rate: 95.02%\n"
    assert check_logs(dump,ok,align,15)==95.02
    for extra in ["writer failed\n","reads failed due to low quality: 77 error: corrupt\n","merge failed: 1\n"]:
        with pytest.raises(ValueError):
            check_logs(dump,ok+extra,align,15)
