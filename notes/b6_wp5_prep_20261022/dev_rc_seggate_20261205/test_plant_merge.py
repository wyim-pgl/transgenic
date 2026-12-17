import unittest
import gzip
import json
import tempfile
from pathlib import Path

from plant_merge import checked_tiles, partition_receipts


class Reconcile(unittest.TestCase):
    def test_one_complete_receipt_per_partition(self):
        entries = [dict(species="Zjp", tool="TG_LR", task=str(i)) for i in range(7)]
        for wrong in (entries[:-1], [*entries, entries[-1]], entries[1:] + [dict(entries[0], task="7")]):
            with self.assertRaises(ValueError):
                partition_receipts(wrong, "Zjp", "TG_LR")
        self.assertEqual(partition_receipts(entries[::-1], "Zjp", "TG_LR"), entries)

    def test_order_chrom_and_arm(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.gz"
            tiles = [dict(chrom="a", start0=0, end0=4), dict(chrom="a", start0=2, end0=6)]
            good = [[0, "a", 0, 4, {"TG_LR": ""}], [1, "a", 2, 6, {"TG_LR": "x"}]]
            for variant in [
                good,
                good[:1],
                good[::-1],
                good + good,
                [good[0], [1, "a", 2, 6, {"TG_EV": "x"}]],
            ]:
                with gzip.open(p, "wt") as f:
                    for row in variant:
                        f.write(json.dumps(row) + "\n")
                if variant is good:
                    self.assertEqual(list(checked_tiles(p, range(2), tiles, "TG_LR")), good)
                else:
                    with self.assertRaises(ValueError):
                        list(checked_tiles(p, range(2), tiles, "TG_LR"))

    def test_protein_reuse_receipt_requires_replay(self):
        import plant_merge as m
        from independent_inputs import digest

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            d = root / "TG_PROT" / "1_0"
            d.mkdir(parents=True)
            archive = d / "tiles.jsonl.gz"
            with gzip.open(archive, "wt") as g:
                g.write(json.dumps([0, "x", 0, 3, {"TG_PROT": ""}]) + "\n")
            tiles = [
                dict(chrom="x", start0=i, end0=i + 3, is_leftmost=(i == 0), is_rightmost=False)
                for i in range(7)
            ]
            meta = dict(
                task=0,
                count=1,
                species="Zjp",
                tool="TG_PROT",
                pilot=False,
                mode="de_novo",
                calls=digest(archive),
                code="1a434fa7f26ee5d0d682e3e17ead27759c4668f2e55dd6525616acf51d9ec533",
                share_code="2d5d1093b5e1f9b40efd06755259bdfda3540b227a3fdf8b53f6446fde2465af",
                fasta="f",
                paired=True,
                dna_replays=1,
                sources={"protein": "p"},
            )

            def run(row):
                p = d / "done.json"
                p.write_text(json.dumps(row))
                receipt = dict(task=0, job="1_0", windows=1, meta=digest(p), calls=digest(archive))
                return list(m.load_tasks(root, [receipt], "Zjp", "TG_PROT", tiles, "f"))

            self.assertEqual(len(run(meta)), 1)
            for extra in (
                {"dna_replays": 0},
                {"dna_replays": 2},
                {"share_code": "bad"},
                {"sources": {"pacbio": "p"}},
                {"mode": "evidence_on"},
            ):
                with self.assertRaises(ValueError):
                    run(dict(meta, **extra))
