import pytest


def test_coverage_uses_one_library_and_skips_single_exon_denominator():
    from rna_coverage import stats

    def row(covered,junctions=0):
        return dict(cds_bp=11,peak_unique_bp=covered,n_junctions=junctions,
                    runs_with_all_junctions="NA" if not junctions else 0,all_junctions_pooled="NA" if not junctions else 1)

    a=stats([row(0),row(5),row(6),row(11,2)])
    assert a==dict(n=4,any_bp=3,half_or_more=2,full=1,multi=1,all_in_one_library=0,all_across_libraries=1)
    with pytest.raises(ValueError):
        stats([row(12)])
    with pytest.raises(ValueError):
        stats([dict(row(11,1),all_junctions_pooled=0,runs_with_all_junctions=1)])
