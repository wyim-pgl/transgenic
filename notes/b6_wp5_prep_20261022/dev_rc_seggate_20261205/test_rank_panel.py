"""Training panel selection never imports validation examples."""
import unittest

import rank_panel as panel


def row(rn, start, chrom="Chr1", species="Athaliana"):
    return dict(rn=rn, start=start, fin=start + 10, species=species, chromosome=chrom)


class PanelTests(unittest.TestCase):
    def test_preserves_source_order_and_rotates_across_species(self):
        rows = [row(7, 0), row(4, 10), row(2, 100, species="Gmax"), row(9, 6)]
        selected = panel.select_panel(rows, {2, 4, 7, 9}, 3)
        self.assertEqual([r["rn"] for r in selected], [7, 2, 4])

    def test_training_ids_and_chromosome_exclusions_are_mandatory(self):
        rows = [row(1, 0), row(2, 0, "Chr4"), row(3, 0, "Chr5"), row(4, 5), row(5, 9)]
        self.assertEqual(panel.select_panel(rows, {2, 3, 4, 5}, 1), [rows[3]])
        with self.assertRaises(ValueError):
            panel.select_panel(rows, {2, 3, 4, 5}, 2)

    def test_any_evaluation_overlap_or_reused_id_fails_closed(self):
        panel.check_disjoint([row(2, 15)], [row(5, 5), row(7, 16, "Chr3")])
        for excluded in (row(4, 14), row(2, 900)):
            with self.assertRaises(ValueError):
                panel.check_disjoint([row(2, 15)], [excluded])
