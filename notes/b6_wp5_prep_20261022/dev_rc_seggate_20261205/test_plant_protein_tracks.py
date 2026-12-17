import unittest
import numpy as np
from pathlib import Path

from plant_protein_tracks import aggregate
from plant_rna_tracks import frozen


class OrganismSupport(unittest.TestCase):
    def test_counts_one_organism_once_and_keeps_strands(self):
        ts, ex = frozen(Path(__file__).resolve().parents[3])
        data = ["+\ta\ta:1\t0-9-0", "+\ta\ta:2\t0-9-0", "-\ta\ta:3\t6-12-0",
                "+\tb\tb:1\t0-9-0", "-\tc\tc:1\t0-9-0"]
        sig, x = aggregate(data, 17, ex)
        self.assertEqual(len(sig), 3)
        self.assertEqual(x.shape, (17,1))
        target = np.log1p([3]*9 + [1]*3 + [0]*5).astype(np.float32).astype(np.float16)
        np.testing.assert_array_equal(x[:,0], target)
        ref = ex.WindowBucket()
        ref.proteins = [("a", 0, 9), ("a", 0, 9), ("a", 6, 12), ("b", 0, 9), ("c", 0, 9)]
        direct = ex.build_window_arrays(ref, "Zjp", 0, 17, "small", [], set(), ts)[0]
        np.testing.assert_array_equal(x[:,0], direct[:,24])

    def test_wrong_org_and_outside_genome(self):
        _, ex = frozen(Path(__file__).resolve().parents[3])
        for data in ["+\ta\tb:1\t0-9-0", "+\ta\ta:1\t0-19-0", "+\ta\ta:1\t0-9-4"]:
            with self.assertRaises(ValueError):
                aggregate([data], 10, ex)
