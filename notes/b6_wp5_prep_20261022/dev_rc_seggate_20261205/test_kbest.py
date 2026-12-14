"""Regression cases for retaining alternative CDS chains before reconciliation."""
import dataclasses
import unittest

import numpy as np

import step2_dag_decoder as dag


class KBestPaths(unittest.TestCase):
    def setUp(self):
        self.config = dag.DagConfig(
            w_seg=0, w_bnd=1, gene_open_pen=1, intron_open_pen=1,
            min_cds_bp=120, min_multi_exon_cds_bp=120, min_intron=60, max_intron=60,
        )

    def solve(self, dna, boundary, k, cfg=None):
        collected = []
        result = dag.solve_strand_dag(
            dna, np.zeros((3, len(dna))), np.zeros(len(dna)), boundary,
            cfg or self.config, top_k=k, candidates=collected,
        )
        return result, collected

    def test_dominated_prefixes_can_still_be_second_and_third_at_a_shared_stop(self):
        dna = list("C" * 240)
        bnd = np.full((241, 4), -100.0)
        for start, score in ((0, 3), (30, 2), (60, 1)):
            dna[start:start + 3] = "ATG"
            bnd[start, 0] = score
        dna[120:122] = "GT"
        dna[138:141] = "TAA"
        dna[178:180] = "AG"
        dna[237:240] = "TAA"
        bnd[120, 2] = bnd[180, 3] = bnd[240, 1] = 4
        for k in (1, 2, 3, 5):
            result, candidates = self.solve("".join(dna), bnd, k)
            self.assertEqual(result, [(13.0, [(0, 120), (180, 240)])])
            at_end = [c for c in candidates if c.exons[-1][1] == 240]
            self.assertEqual([c.exons for c in at_end], [
                ((0, 120), (180, 240)), ((30, 120), (180, 240)), ((60, 120), (180, 240))
            ][:k])
            self.assertEqual([c.gain for c in at_end], [13, 12, 11][:k])
            self.assertEqual([c.rank for c in at_end], [1, 2, 3][:k])
        bnd[60, 0] = 100
        _, candidates = self.solve("".join(dna), bnd, 3, dataclasses.replace(self.config, min_multi_exon_cds_bp=150))
        self.assertEqual([c.gain for c in candidates if c.exons[-1][1] == 240], [13, 12])

    def test_scores_are_marginal_per_gene_and_do_not_cross_internal_stops(self):
        gene = "ATG" + "C" * 114 + "TAA"
        dna = gene + gene
        bnd = np.full((241, 4), -100.0)
        bnd[0, 0] = bnd[120, 0] = 3
        bnd[120, 1] = bnd[240, 1] = 4
        result, candidates = self.solve(dna, bnd, 3)
        self.assertEqual(result, [(6, [(0, 120)]), (6, [(120, 240)])])
        self.assertEqual([c.gain for c in candidates], [6, 6])
        self.assertEqual([c.total for c in candidates], [6, 12])

    def test_frontier_matches_exhaustive_top_scores_at_each_length_cutoff(self):
        rng = np.random.default_rng(610)
        records = [tuple(map(int, row)) for row in rng.integers(0, 20, (80, 2))]
        for k in (1, 3, 5):
            frontier = []
            for rec in records:
                dag._insert_frontier(frontier, rec, k)
            for cutoff in range(21):
                expected = sorted((v for v, n in records if n >= cutoff), reverse=True)[:k]
                self.assertEqual([v for v, n in frontier if n >= cutoff][:k], expected)

    def test_rejects_zero_candidates_even_on_short_inputs(self):
        with self.assertRaises(ValueError):
            self.solve("C", np.zeros((2, 4)), 0)


class WindowCandidates(unittest.TestCase):
    def test_kbest_projects_both_strands_and_preserves_legacy_selection(self):
        import dag_rank as rank
        from test_step2_dag_decoder import _paint_synthetic_signals
        from step4_proteome_eval import _revcomp

        gene = "ATG" + "C" * 27 + "ATG" + "C" * 144 + "TAA"
        seq = gene + "C" * 60 + _revcomp(gene)
        sl, bl = _paint_synthetic_signals(len(seq), [("+", [(0, 180)]), ("-", [(240, 420)])])
        bl[30, 1] = bl[390, 5] = 5
        config = dag.DagConfig(gene_open_pen=2)
        expected = dag.decode_window_dag(seq, sl, bl, config)
        for k in (1, 3, 5):
            pool = rank.propose(seq, sl, bl, config, k)
            self.assertEqual(rank.render_baseline(pool, config), expected)
            signatures = {c.key for c in pool}
            self.assertIn(("+", ((0, 180),)), signatures)
            self.assertIn(("-", ((240, 420),)), signatures)
            if k > 1:
                self.assertIn(("+", ((30, 180),)), signatures)
                self.assertIn(("-", ((240, 390),)), signatures)
            self.assertTrue(all(np.isfinite(c.features).all() for c in pool))
            self.assertEqual(len(signatures), len(pool))

    def test_no_candidate_does_not_invent_a_gene(self):
        import dag_rank as rank

        config = dag.default_dag_config("de_novo")
        pool = rank.propose("C" * 180, np.zeros((180, 11)), np.zeros((181, 11)), config, 3)
        self.assertEqual(pool, [])
        self.assertEqual(rank.render_baseline(pool, config), ("<empty>", []))
