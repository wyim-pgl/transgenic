import pysam


def rec(name="frag", cigar="6M10N6M", flag=0, strand="+", q=60, nh=1):
    return pysam.AlignedSegment.fromstring(
        f"{name}\t{flag}\tc\t10\t{q}\t{cigar}\t*\t0\t0\tACGTACGTACGT\t*\tNH:i:{nh}\tXS:A:{strand}",
        pysam.AlignmentHeader.from_references(["c"],[1000]))


def test_fragment_counts_and_strand_are_not_read_counts():
    from short_support import observe
    rows=[rec(flag=65),rec(flag=129),rec("multi",nh=2),rec("low",q=29),rec("unknown",q=255),
          rec("other",strand="-"),rec("deletion",cigar="6M10D6M"),rec("secondary",flag=256),
          rec("supplementary",flag=2048)]
    r=observe(rows,"+",((10,15),(25,30)))
    assert (r["fragments"],r["unique_fragments"]) == (6,3)
    assert (r["junction_fragments"],r["unique_junction_fragments"]) == (4,1)
    assert (r["covered_bp"],r["unique_covered_bp"],r["junctions"],r["unique_junctions"]) == (10,10,"1","1")
    assert observe(rows,"-",((10,15),(25,30)))["junction_fragments"] == 1


def test_skipped_or_deleted_bases_and_endpoints_are_not_coverage():
    from short_support import observe
    for cigar in ("6M10N6M","6M10D6M"):
        r=observe([rec(cigar=cigar)],"+",((15,25),))
        assert r["fragments"]==r["covered_bp"]==0
    r=observe([rec(q=30)],"+",((13,16),(24,28)))
    assert (r["unique_covered_bp"],r["unique_fragments"],r["unique_junction_fragments"]) == (5,1,0)


def test_one_exon_boundary_does_not_validate_a_whole_chain(tmp_path):
    from short_support import observe
    path=tmp_path/"reads.bam"
    with pysam.AlignmentFile(path,"wb",reference_names=["c"],reference_lengths=[1000]) as f:
        f.write(rec())
    pysam.index(str(path))
    with pysam.AlignmentFile(path,"rb",require_index=True) as f:
        r=observe(f.fetch("c",0,40),"+",((6,15),(25,30),(33,40)))
        assert (r["covered_bp"],r["unique_junctions"]) == (11,"1")
        assert observe(f.fetch("c",0,40),"+",((7,12),(15,19),(25,30)))["junction_fragments"]==0
