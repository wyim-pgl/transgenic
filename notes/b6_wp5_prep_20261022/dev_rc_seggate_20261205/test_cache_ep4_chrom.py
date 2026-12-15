"""Integrity checks for the fixed de novo inference cache."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import cache_ep4_chrom as cache


class ChromCache(unittest.TestCase):
    def test_padded_terminal_tile_and_bad_coordinates_or_digest(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / '0000.npz'
            a = np.zeros((5, 11), dtype=np.float16)
            b = np.zeros((6, 11), dtype=np.float16)
            tile = dict(start0=11, end0=16, model_len=6)
            np.savez(p, start=11, end=16, seg=a, bnd=b)
            digest = cache.CU.file_sha256(p)
            seg, bnd = cache.read_tile(p, tile, digest)
            np.testing.assert_array_equal(seg, a)
            np.testing.assert_array_equal(bnd, b)
            with self.assertRaises(ValueError):
                cache.read_tile(p, {**tile, "start0": 10}, digest)
            with self.assertRaises(ValueError):
                cache.read_tile(p, tile, "0" * 64)
            np.savez(p, start=11, end=16, seg=a, bnd=a)
            with self.assertRaises(ValueError):
                cache.read_tile(p, tile, cache.CU.file_sha256(p))

    def test_only_the_two_registered_chromosomes_are_loaded(self):
        with self.assertRaises(ValueError):
            cache.chromosome(Path("/missing"), "Chr1")
