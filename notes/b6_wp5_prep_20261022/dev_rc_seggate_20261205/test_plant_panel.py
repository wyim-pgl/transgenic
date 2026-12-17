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
            f = Path(folder) / "results/a/HEL/pred.gff3"
            f.parent.mkdir(parents=True)
            f.write_text("predictions")
            d = p.digest(f)
            inventory = [dict(species="a", arm="HEL", path="results/a/HEL/pred.gff3", sha256=d)]
            self.assertEqual(p.verify_inputs(folder, inventory, {("a", "HEL")})[("a", "HEL")], f)
            for bad in ([], inventory * 2):
                with self.assertRaises(ValueError):
                    p.verify_inputs(folder, bad, {("a", "HEL")})
            f.write_text("changed")
            with self.assertRaises(ValueError):
                p.verify_inputs(folder, inventory, {("a", "HEL")})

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
                    fi = root / p.prediction_path(sp, arm)
                    fi.parent.mkdir(parents=True)
                    text = gff("chr", int(arm in ("ANN", "HEL")))
                    if arm == "MP":
                        import gzip

                        fi.write_bytes(gzip.compress(text.encode()))
                    else:
                        fi.write_text(text)
                    mat.append(dict(species=sp, arm=arm))
                    inv.append(
                        dict(species=sp, arm=arm, path=str(fi.relative_to(root)), sha256=p.digest(fi))
                    )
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

    def test_reference_and_alias_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            f = root / "ref/a.nuclear.gff3"
            f.parent.mkdir()
            f.write_text("not predictions")
            inventory = [
                dict(species="a", arm=arm, path="ref/a.nuclear.gff3", sha256=p.digest(f))
                for arm in ("HEL", "ANN")
            ]
            with self.assertRaises(ValueError):
                p.verify_inputs(root, inventory, {("a", "HEL"), ("a", "ANN")})
            for item in inventory:
                dst = root / "results" / "a" / item["arm"] / "pred.gff3"
                dst.parent.mkdir(parents=True)
                dst.symlink_to(f)
                item["path"] = str(dst.relative_to(root))
            with self.assertRaises(ValueError):
                p.verify_inputs(root, inventory, {("a", "HEL"), ("a", "ANN")})

    def test_fragment_is_retained_without_protein(self):
        with tempfile.TemporaryDirectory() as d:
            fragment = ("a", "+", ((0, 2),))
            report = p.proteome({"g": {fragment}}, {fragment: 0}, {"a": "AA"}, Path(d) / "p", {})
            self.assertEqual(report["representative_proteins"], 0)
            self.assertEqual(report["proteome_status"], "no_translatable_models")

    def test_stop_before_trailing_partial_codon(self):
        with tempfile.TemporaryDirectory() as d:
            key = ("a", "+", ((0, 7),))
            report = p.proteome(
                {"g": {key}}, {key: 0}, {"a": "ATGTAAC"}, Path(d) / "p", {"ATG": "M", "TAA": "*"}
            )
            self.assertEqual(report["internal_stop_tx"], 1)
            self.assertEqual((Path(d) / "p").read_text(), ">p1\nMX\n")
