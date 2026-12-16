"""Tests for the training-only location panel."""
from collections import Counter
import unittest

import ep4_long_panel as panel


class LocationPanel(unittest.TestCase):
    def test_balanced_partitions_and_exclusions(self):
        rows = []
        for bp in (129024, 61440, 30720):
            for empty in (False, True):
                for species in ("X", "Y"):
                    for start in range(0, 4*bp, bp):
                        rows.append((1+len(rows), species, f"{bp}_{empty}", start, start+bp, empty, 0))
        ids = {r[0] for r in rows}
        denied = [dict(rn=1, species="X", chromosome="129024_False", start=0, fin=129024)]
        for i in range(60, 100):
            rows.extend([(i,"Athaliana","Chr4",i*30720,(i+1)*30720,True,0),
                         (i+100,"Athaliana","Chr5",i*30720,(i+1)*30720,True,0),
                         (i+200,"Y","noisy",i*30720,(i+1)*30720,True,1537),
                         (i+300,"X","unknown",i*30720,(i+1)*30720,True,0)])
        allowed = ids | set(range(60,300))
        picked = panel.select(rows,allowed,denied,counts=(6,3))
        self.assertEqual(picked,panel.select(reversed(rows),allowed,denied,counts=(6,3)))
        self.assertTrue({x["rn"] for x in picked} <= ids-{1})
        self.assertEqual(len(picked),27)
        for pos in range(0,27,9):
            block = picked[pos:pos+9]
            self.assertEqual([x["reserve"] for x in block], [False,False,True]*3)
            self.assertEqual(Counter(x["species"] for x in block[:6]),{"X":3,"Y":3})

    def test_never_substitute_overlapping_or_missing_examples(self):
        rows = [(1,"X","c",0,129024,False,0),(2,"X","c",129023,258047,False,0)]
        with self.assertRaisesRegex(ValueError,"129024"):
            panel.select(rows,{1,2},[],counts=(2,0))
