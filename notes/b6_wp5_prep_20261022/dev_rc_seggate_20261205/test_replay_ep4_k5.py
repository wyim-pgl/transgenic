"""K=5 replay needs a complete matching baseline and a valid frozen cache."""
import unittest

from replay_ep4_k5 import check_baseline


class Replay(unittest.TestCase):
    def test_half_open_tile_identity_and_sequence(self):
        tile = {"start0": 5, "end0": 20}
        record = {"tile_idx": 3, "ws": 5, "we": 20, "dag_de_novo": {"gsf_v2s": "expected"}}
        check_baseline(3, tile, record, "expected")
        for change in [{"tile_idx": 1}, {"ws": 4}, {"we": 19}, {"dag_de_novo": {"gsf_v2s": "other"}}]:
            with self.assertRaises(ValueError):
                check_baseline(3, tile, {**record, **change}, "expected")
