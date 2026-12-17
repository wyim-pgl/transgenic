import tempfile
import unittest
from pathlib import Path

import numpy as np

import plant_panel as p


class Decision(unittest.TestCase):
    def test_two_parents_and_matching_denominators(self):
        self.assertEqual(p.bases("Hybrid_TIB"), ["TIB", "TG_DN"])
        self.assertEqual(p.bases("TG_DN"), ["HEL", "ANN", "TIB"])
        self.assertEqual(p.bases("TG_EV"), ["BR3", "TG_DN"])
        self.assertEqual(p.bases("TG_PROT"), ["MP", "GAL", "TG_DN"])
        self.assertEqual(p.bases("GAL"), [])

    def test_paired_bootstrap_and_damage(self):
        def ex(values, hits):
            return dict(f1=float(np.mean(values)), draws=np.asarray(values), exact=set(hits))

        a = ex([0.5, 0.75, 0.25], [1, 3, 4])
        b = ex([0.25, 0.5, 0], [1, 2])
        result = p.contrast(a, b)
        self.assertEqual(result["delta"], 0.25)
        self.assertEqual((result["low"], result["high"]), (0.25, 0.25))
        self.assertEqual((result["repaired"], result["damaged"]), (2, 1))
        self.assertEqual(result["independent_chain_support"], "NA")

    def test_readonly_freeze(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "x"
            f.write_text("predictions")
            d = p.digest(f)
            inventory = [dict(species="a", arm="X", path="x", sha256=d)]
            self.assertEqual(p.verify_inputs(folder, inventory, {("a", "X")})[("a", "X")], f)
            for bad in ([], inventory * 2):
                with self.assertRaises(ValueError):
                    p.verify_inputs(folder, bad, {("a", "X")})
            f.write_text("changed")
            with self.assertRaises(ValueError):
                p.verify_inputs(folder, inventory, {("a", "X")})

    def test_longest_translation_per_gene_even_shared_coordinate(self):
        with tempfile.TemporaryDirectory() as d:
            pth = Path(d) / "x.faa"
            model = ("a", "+", ((0, 9),))
            m = p.proteome(
                {"g1": {model}, "g2": {model}},
                {model: 0},
                {"a": "ATGAAATAA"},
                pth,
                {"ATG": "M", "AAA": "K", "TAA": "*"},
            )
            self.assertEqual(m["representative_proteins"], 2)
            self.assertEqual(pth.read_text().count("MK\n"), 2)

    def test_chromosome_draws_vary_between_species(self):
        blocks = {("c", i): i for i in range(5)}
        rng = np.random.default_rng(20261216)
        a = p.sc.weights(blocks, reps=40, rng=rng)
        b = p.sc.weights(blocks, reps=40, rng=rng)
        self.assertFalse(np.array_equal(a, b))
        np.testing.assert_equal(a, p.sc.weights(blocks, reps=40))

    def test_mock_full_panel(self):
        from unittest.mock import patch
        import plant_ep4_dna  # Load the offline Step 4 dependencies.

        def gff(ch, delta):
            return (
                f"{ch}\tx\tgene\t1\t9\t.\t+\t.\tID=g\n" f"{ch}\tx\tCDS\t{1+delta}\t9\t.\t+\t0\tParent=g\n"
            )

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            m = root / "m"
            m.mkdir()
            (root / "ref").mkdir()
            apps = ["ANN", "TIB", "HEL", "BR3", "GAL"]
            arms = (
                apps
                + ["MP", "TG_EV", "TG_PROT", "TG_DN"]
                + [f"{kind}_{app}" for app in apps for kind in ("B_lr_ont", "A1", "Hybrid")]
            )
            inv = []
            groups = []
            mat = []
            for sp in ["Zjp", "Cro", "Vpi", "Pse"]:
                sub = root / "prepped" / sp
                sub.mkdir(parents=True)
                fa = sub / "nuclear.fa"
                fa.write_text(">chr\nATGAAATAAATGAAATAA\n")
                rg = root / "ref" / (sp + ".nuclear.gff3")
                rg.write_text(gff("chr", 0))
                groups.append(
                    dict(species=sp, nuclear_fasta_sha256=p.digest(fa), nuclear_gff_sha256=p.digest(rg))
                )
                for arm in arms + (["TG_LR"] if sp == "Zjp" else []):
                    fi = root / f"{sp}_{arm}.gff"
                    fi.write_text(gff("chr", int(arm in ("ANN", "HEL"))))
                    mat.append(dict(species=sp, arm=arm))
                    inv.append(dict(species=sp, arm=arm, path=fi.name, sha256=p.digest(fi)))
            p.write(m / "runs.tsv", mat)
            p.write(m / "assemblies.tsv", groups)
            p.write(root / "freeze.tsv", inv)
            lh = m / "locked.sha256"
            lh.write_text("".join(f"{p.digest(a)}  {a.name}\n" for a in m.glob("*.tsv")))

            out = root / "result"
            with patch.object(p, "LOCK", p.digest(lh)):
                p.run(root, m, root / "freeze.tsv", p.digest(root / "freeze.tsv"), out)
            assert len(p.read_tsv(out / "diagnostics.tsv")) == 97
            assert len(p.read_tsv(out / "paired.tsv")) == 153
            assert len(p.read_tsv(out / "macro.tsv")) == 38
            pair = p.read_tsv(out / "paired.tsv")
            assert all(
                float(r["low"]) == float(r["high"]) == 1 and r["repaired"] == "1" and r["damaged"] == "0"
                for r in pair
                if r["baseline"] == "ANN"
            )
            assert len(list(out.glob("*/*.pep"))) == 101
