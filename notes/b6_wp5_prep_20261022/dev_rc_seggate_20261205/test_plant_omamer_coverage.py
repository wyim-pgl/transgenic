"""The frozen LUCA index searches six-residue words, including length exactly six."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from plant_omamer_coverage import unsearched


class Coverage(TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.fa = Path(work.name) / "panel.pep"
        self.out = Path(work.name) / "query.omamer"
        self.fa.write_text(">a\nAA\nAA\n>b\nBBBBBB\n>c\nCCCCCCC\n")
        # OMAmer 2.1.2 includes the trailing buffer separator in qseqlen.
        self.two = "c\tN/A\t8\nb\tHOG\t7\n"

    @property
    def header(self):
        return (
            "!omamer-version: 2.1.2\n"
            f"!query-md5: {hashlib.md5(self.fa.read_bytes()).hexdigest()}\n"
            "!db-info-database_hash: c259ac11f2fe04d44b5e031a6ec1b496\n"
            "qseqid\thogid\tqseqlen\n"
        )

    def test_reject_different_peptide_content(self):
        self.out.write_text(self.header + self.two)
        self.fa.write_text(self.fa.read_text().replace("BBBBBB", "BXBBBB"))
        with self.assertRaises(ValueError):
            unsearched(self.fa, self.out, 3)

    def test_below_k_is_reported_and_exactly_k_required(self):
        self.out.write_text(self.header + self.two)
        self.assertEqual(unsearched(self.fa, self.out, 3), {"a": 4})
        self.fa.write_text(">b\nBBBBBB\n>c\nCCCCCCC\n")
        self.out.write_text(self.header + self.two)
        self.assertEqual(unsearched(self.fa, self.out, 2), {})

    def test_reject_missing_duplicate_extra_misreported_or_wrong_index(self):
        for bad in ("c\tN/A\t8\n", "c\tN/A\t8\n"*2, self.two+"a\tN/A\t5\n",
                    self.two.replace("b\t", "x\t"), self.two.replace("8", "7")):
            with self.subTest(output=bad), self.assertRaises(ValueError):
                self.out.write_text(self.header + bad)
                unsearched(self.fa, self.out, 3)
        self.out.write_text(self.header.replace("c259ac", "c259ad") + self.two)
        with self.assertRaises(ValueError):
            unsearched(self.fa, self.out, 3)

    def test_duplicate_query_columns(self):
        self.out.write_text(self.header.replace("hogid", "qseqid") + self.two)
        with self.assertRaises(ValueError):
            unsearched(self.fa, self.out, 3)

    def test_shell_rejects_conflicting_omark_summaries(self):
        import subprocess
        script = Path(__file__).with_name("plant_quality_ph.sbatch")
        check, = (s for s in script.read_text().splitlines() if "there are " in s)
        summary = self.fa.parent / "omark/query.sum"
        summary.parent.mkdir()
        for totals in ((2,), (1,), (2, 2), (1, 2), ()):
            summary.write_text("".join(f"#On the whole proteome, there are {n} proteins\n" for n in totals))
            cmd = ["bash", "-euc", "assessed=2\n" + check]
            run = subprocess.run(cmd, cwd=self.fa.parent)
            self.assertEqual(run.returncode == 0, totals == (2,))

    def test_reject_bad_inputs_and_no_searchable_records(self):
        self.out.write_text(self.header + self.two)
        with self.assertRaises(ValueError):
            unsearched(self.fa, self.out, 4)
        for source in (">a\nAAA\n>a\nAAA\n", ">a\n>b\nBB\n", ">c\nCCC\n"):
            self.fa.write_text(source)
            self.out.write_text(self.header)
            with self.assertRaises(ValueError):
                unsearched(self.fa, self.out, source.count(">"))

    def test_full_input_and_native_query_counts_are_separate_on_fresh_and_cached_runs(self):
        from unittest.mock import patch
        import plant_quality as qc

        out = self.fa.parent / "work"

        full = out / "result/run_embryophyta_odb10/full_table.tsv"

        def run_tools(*args, **kwargs):
            full.parent.mkdir(parents=True)
            full.write_text("BUSCO rows\n")
            kwargs["stdout"].write("PIPELINE_DONE\n")
            (out / "query.omamer").write_text(self.header + self.two)

        args = (Path("image"), Path("db"), 1, self.fa, qc.digest(self.fa), 3, out, 1)
        with patch.object(qc.subprocess, "run", side_effect=run_tools) as tools, \
             patch.object(qc, "read_result", side_effect=lambda _bus, _om, n: {"n_proteins": n}) as read:
            result = qc.measure(*args)
            self.assertEqual(result["n_proteins"], 3)
            self.assertEqual(result["omark_assessed"], 2)
            self.assertEqual(result["omark_below_k"], 1)
            self.assertEqual(qc.measure(*args), result)
            tools.assert_called_once()
            self.assertTrue(all(call.args[-1] == 2 for call in read.call_args_list))
            for path, bad in ((out / "tool.log", "NOT_PIPELINE_DONE"), (out / "tool.log", None),
                              (full, ""), (full, "changed"), (full, None)):
                with self.subTest(file=path.name, contents=bad):
                    old = path.read_text()
                    if bad is None:
                        path.unlink()
                    else:
                        path.write_text(bad)
                    with self.assertRaises(ValueError):
                        qc.measure(*args)
                    path.write_text(old)
            tools.assert_called_once()
            (out / "query.omamer").write_text(self.header + "b\tHOG\t7\n")
            with self.assertRaises(ValueError):
                qc.measure(*args)
