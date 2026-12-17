"""Regression for pygustus retaining a gap in chunk 1 before chunk 2 starts at g1."""
from pathlib import Path
import re
import runpy
from tempfile import TemporaryDirectory


def scenario(module,chrom="CM1"):
    def block(num, start, isoforms=1):
        name = f"g{num}"
        prefix = f"{chrom}\tAUGUSTUS\t"
        suffix = f"\t{start}\t{start+8}\t.\t+\t"
        text = f"# start gene {name}\n{prefix}gene{suffix}.\t{name}\n"
        for t in range(1, isoforms+1):
            text += f"{prefix}transcript{suffix}.\t{name}.t{t}\n"
            text += f'{prefix}CDS{suffix}0\ttranscript_id "{name}.t{t}"; gene_id "{name}";\n'
        return text + f"# end gene {name}\n"

    with TemporaryDirectory() as td:
        a, b, out = [Path(td) / n for n in ("left", "right", "out")]
        a.write_text("# header\n# prediction on sequence number 1\n"
                     + block(1,1) + block(2,5) + block(3,30,2))
        b.write_text("# prediction on sequence number 1\n" + block(1,60))
        runpy.run_path(str(module))["join_aug_pred"](str(out),[str(a),str(b)])
        text = out.read_text()
        ids = re.findall(r"^# start gene (\w+)$", text, re.MULTILINE)
        assert len(ids) == len(set(ids)) == 3, ids
        assert text == "# header\n" + block(1,1) + block(2,30,2) + block(3,60), text


def test_unknown_source_rejected():
    from plant_galba_ids import prepare
    with TemporaryDirectory() as td:
        root = Path(td)
        (root/"gff_methods.py").write_text("unregistered")
        try:
            prepare(root, root/"private")
        except ValueError:
            assert not (root/"private").exists()
        else:
            raise AssertionError("Unexpected source accepted")


if __name__ == "__main__":
    import sys
    scenario(Path(sys.argv[1]))
    try:
        scenario(Path(sys.argv[1]), "contig3")
    except ValueError as exc:
        assert "sequence name" in str(exc)
    else:
        raise AssertionError("unsafe literal replacement was accepted")
    print("UNIQUE_JOIN_TEST_OK")
