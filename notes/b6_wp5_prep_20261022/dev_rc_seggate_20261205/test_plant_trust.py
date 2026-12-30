"""Structural controls for the frozen plant refinement experiment."""
import pytest

from plant_trust import refine, write_models


def key(*blocks, strand="+", chrom="a"):
    return chrom, strand, blocks


def test_lock_addition_and_bridge_across_bins():
    a, b = key((19900, 20100)), key((40000, 40200))
    across = key((19900, 20100), (40000, 40200))
    other = key((19900, 20100), strand="-")
    unlinked = key((19900, 20100), chrom="b")
    locked, gated, audit = refine({a, b}, {across, other, unlinked, a})
    assert locked == gated == {a, b, other, unlinked}
    assert audit["bridges"] == 1


def test_chain_change_and_locked_ends():
    old = key((0, 60), (90, 150), strand="-")
    better = key((0, 57), (90, 150), strand="-")
    locked, gated, _ = refine({old}, {better})
    assert locked == {old} and gated == {better}
    for keep in [key((3, 60), (90, 153), strand="-"),
                 key((147, 156), (160, 220), strand="-")]:
        assert refine({old}, {keep})[1] == {old}
    assert refine({old}, {better, old})[1] == {old}


def test_split_requires_disjoint_alternatives():
    left, right = key((1, 61)), key((91, 151))
    fused = key((1, 61), (91, 151))
    assert refine({fused}, {left, right})[:2] == ({fused}, {left, right})
    assert refine({fused}, {left, key((50, 151))})[1] == {fused}
    assert refine({left}, {key((1, 55))})[1] == {left}
    assert refine({left}, {key((1, 30), (65, 86))})[1] == {left}
    with pytest.raises(ValueError):
        refine(set(), {left})


def test_negative_phase_and_roundtrip(tmp_path):
    model = key((0, 5), (10, 15), strand="-")
    path = tmp_path / "test.gff3"
    write_models(path, {model: 1}, {"a": "A"*16})
    assert [x.split("\t")[7] for x in path.read_text().splitlines()
            if "\tCDS\t" in x] == ["2", "1"]
    with pytest.raises(FileExistsError):
        write_models(path, {model: 1}, {"a": "A"*16})


def test_tiles_only_use_interior_closer_models_and_protect_consensus():
    from plant_trust import tile_choices
    from types import SimpleNamespace
    old, new = key((0, 60), (90, 150)), key((0, 57), (90, 150))
    def call(k, tile, center, inside=True):
        return SimpleNamespace(chrom=k[0], strand=k[1], cds_sig=k[2],
                               dist_center=center, is_interior=inside, source_tile=tile)
    cases = [call(old, 1, 120), call(new, 2, 70)]
    assert tile_choices({old}, cases)[0][0] == {new}
    assert tile_choices({old}, cases + [call(old, 3, 160)])[0][0] == {old}
    assert tile_choices({old}, [cases[0], call(new, 2, 70, False)])[0][0] == {old}
    with pytest.raises(ValueError):
        tile_choices({old}, [cases[1]])


def test_distinguish_internal_splice_from_ends_and_strand():
    from plant_trust_eval import splice_errors, gains
    from plant_repeat_support import mark
    old = key((0, 60), (90, 150))
    new = key((0, 57), (90, 150))
    ends = key((3, 60), (90, 153))
    opposite = key((0, 57), (90, 150), strand="-")
    truth = {old}
    counts = splice_errors(truth, {old, new, ends, opposite, key((0, 150))},
                           mark({"a":"A"*200}, truth))
    assert counts == (1, 1)
    assert gains({old, ends}, {ends, new, opposite}) == (1, 2)


def test_within_donor_disallows_new_loci_extensions_and_splits():
    p = key((1, 61), (91, 151))
    internal = key((1, 58), (91, 151))
    outside = key((0, 57), (91, 151))
    new = key((500, 600))
    assert refine({p}, {new, internal}, within=True)[1] == {internal}
    assert refine({p}, {new, outside}, within=True)[1] == {p}
    assert refine({p}, {key((1, 61)), key((91, 151))}, within=True)[1] == {p}


def test_block_totals_and_order_are_checked():
    from plant_trust_eval import block_matrix
    rows = [dict(chrom="a", block="0", tp="1", pred="2", ref="3")]
    metric = dict(tp="1", pred="2", ref="3")
    assert block_matrix(rows, [("a", 0)], metric).tolist() == [[1, 2, 3]]
    with pytest.raises(ValueError):
        block_matrix(rows, [("b", 0)], metric)
    with pytest.raises(ValueError):
        block_matrix(rows, [("a", 0)], dict(metric, tp="0"))


def test_apply_helixer_inputs_and_duplicate_detection(tmp_path):
    from patch_helixer import apply
    old = key((0, 60), (90, 150))
    new = key((0, 57), (90, 150))
    genome = {"a":"A"*300}
    fa = tmp_path/"input.fa"
    fa.write_text(">a\n"+genome["a"]+"\n>unannotated\nAAA\n")
    donor = tmp_path/"donor.gff3"
    write_models(donor, {old:0}, genome)
    voters = [tmp_path/f"v{i}.gff3" for i in range(4)]
    for p in voters:
        write_models(p, {new:0}, genome)
    output = tmp_path/"Patch_HEL.gff3"
    with pytest.raises(ValueError):
        apply(fa, donor, [voters[0]]*4, output)
    with pytest.raises(ValueError):
        apply(fa, donor, voters[:-1], output)
    assert apply(fa, donor, voters, output)["changes"] == 1
    from plant_score import read_models
    assert read_models(output, genome)[1] == {new:0}


def test_repeated_voter_cds_is_one_vote_and_gzip_is_not_mislabeled(tmp_path):
    from patch_helixer import apply
    genome = {"a":"A"*200}
    fa = tmp_path/"x.fa"
    fa.write_text(">a\n"+genome["a"]+"\n")
    old, new = key((1, 61), (91, 151)), key((1, 58), (91, 151))
    donor = tmp_path/"donor.gff3"
    write_models(donor, {old:0}, genome)
    votes = [tmp_path/f"v{i}.gff3" for i in range(4)]
    for path in votes:
        write_models(path, {new:0}, genome)
    with pytest.raises(ValueError, match="compressed"):
        apply(fa, donor, votes, tmp_path/"out.gff3.gz")
    text = votes[0].read_text()
    votes[0].write_text(text+text.split("\n", 1)[1].replace(".g1", ".g2"))
    assert apply(fa, donor, votes, tmp_path/"out.gff3")["changes"] == 1


def test_reject_modified_supplementary_read_list(tmp_path):
    from plant_trust_eval import read_dirs
    from independent_inputs import digest
    path = tmp_path/"Vpi_nouf"
    path.mkdir()
    manifest = tmp_path/"reads.sha256"
    files = [path/name for name in ("supp_reads.txt.gz", "intervals_all.tsv.gz")]
    for f in files:
        f.write_bytes(b"test")
    manifest.write_text("".join(f"{digest(f)}  Vpi_nouf/{f.name}\n" for f in files))
    assert read_dirs(tmp_path, "Vpi", manifest) == [path]
    files[0].write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed file"):
        read_dirs(tmp_path, "Vpi", manifest)
