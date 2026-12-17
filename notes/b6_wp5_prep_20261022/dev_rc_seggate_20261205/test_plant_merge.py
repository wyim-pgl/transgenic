import unittest
import gzip
import json
import tempfile
from pathlib import Path

from plant_merge import checked_tiles, partition_receipts


class Reconcile(unittest.TestCase):
    def test_one_complete_receipt_per_partition(self):
        entries = [dict(species="Zjp", tool="TG_LR", task=str(i)) for i in range(7)]
        for wrong in (entries[:-1], [*entries, entries[-1]], entries[1:]+[dict(entries[0],task="7")]):
            with self.assertRaises(ValueError):
                partition_receipts(wrong,"Zjp","TG_LR")
        self.assertEqual(partition_receipts(entries[::-1],"Zjp","TG_LR"), entries)

    def test_order_chrom_and_arm(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"t.gz"
            tiles=[dict(chrom="a",start0=0,end0=4),dict(chrom="a",start0=2,end0=6)]
            good=[[0,"a",0,4,{"TG_LR":""}],[1,"a",2,6,{"TG_LR":"x"}]]
            for variant in [good,good[:1],good[::-1],good+good,[good[0],[1,"a",2,6,{"TG_EV":"x"}]]]:
                with gzip.open(p,"wt") as f:
                    for row in variant:
                        f.write(json.dumps(row)+"\n")
                if variant is good:
                    self.assertEqual(list(checked_tiles(p,range(2),tiles,"TG_LR")), good)
                else:
                    with self.assertRaises(ValueError):
                        list(checked_tiles(p,range(2),tiles,"TG_LR"))
