"""No teacher evidence at inference, no validation-to-train leakage or stale scores."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import run_ep4_ranking as pilot


def scores(overall=0.34, long=0.21):
    def row(tx):
        return dict(tx_f1=tx, ic_f1=0.36, bnd_f1=0.7, bp_f1=0.78, iv_f1=0.63, emp_fp=2, ref_hits=115)
    return {"all": row(overall), "tier_129024": row(long), "ex1_exact": 11, "short_exact": 2}


class PilotGuards(unittest.TestCase):
    def test_dev_gate_requires_recall_and_long_tier_not_just_overall_f1(self):
        baseline = scores(0.309, 0.1897)
        for tier in ("all", "tier_129024"):
            baseline[tier]["bnd_f1"] = 0.68
        self.assertEqual(pilot.gate(scores(), baseline), [])
        for field, value in (("ref_hits", 112), ("emp_fp", 3), ("ic_f1", 0.30), ("tx_f1", 0.307)):
            result = scores()
            result["all"][field] = value
            self.assertTrue(pilot.gate(result, baseline), field)
        self.assertTrue(pilot.gate(scores(long=0.18), baseline))
        self.assertTrue(pilot.gate({**scores(), "ex1_exact": 9}, baseline))
        self.assertTrue(pilot.gate({**scores(), "short_exact": 0}, baseline))
        self.assertTrue(pilot.gate(scores(), scores(0.3, 0.17)))

    def test_rejects_holdout_as_training_data_and_unverified_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            bundle = path / "train.jsonl"
            bundle.write_text('{"rn": 42, "split": "test"}\n')
            with self.assertRaises(ValueError):
                pilot.read_panel(bundle, path, "train")
            with self.assertRaises(ValueError):
                pilot.read_panel(bundle, path, "dev")
            with self.assertRaises(ValueError):
                pilot.read_panel(bundle, path, "holdout")

    def test_dev_decode_has_no_dependency_on_evidence_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "de_novo").mkdir()
            (root / "evidence_on").mkdir()
            (root / "evidence_on/rn_42.npz").write_bytes(b"must not be read")
            np.savez(root / "de_novo/rn_42.npz", seg_logits=np.zeros((180, 11)), bnd_logits=np.zeros((181, 11)))
            row = dict(rn=42, sequence="C" * 180, gff="<empty>")
            pool, gold, teacher = pilot.decode_row(row, root, use_teacher=False)
            self.assertEqual((pool, gold, teacher), ([], set(), None))
            with self.assertRaises(ValueError):
                pilot.decode_row(row, root, use_teacher=True)


class RankingEntryPoints(unittest.TestCase):
    def test_ranked_model_changes_only_sequence_mode_in_both_reports(self):
        import dag_rank as rank
        import step2_dag_decoder as dag
        import eval_step2_dag_oof as eo
        from test_step2_dag_decoder import _paint_synthetic_signals

        seq = "ATG" + "C" * 27 + "ATG" + "C" * 144 + "TAA"
        sl, bl = _paint_synthetic_signals(180, [("+", [(0, 180)])])
        bl[30, 1] = 5
        config = dag.DagConfig(gene_open_pen=2)
        # A strong preference for the shorter of two alternative starts.
        weights = (-100.0,) + (0.0,) * (len(rank.FEATURES) - 1)
        model = rank.Ranker(rank.LinearScores(weights, 0), 3, 128, "anchors")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for mode in ("de_novo", "evidence_on"):
                (root / mode).mkdir()
                np.savez(root / mode / "rn_9.npz", seg_logits=sl, bnd_logits=bl)
            bundle = root / "rows.jsonl"
            row = dict(rn=9, sequence=seq, locus_id="w", species="Athaliana", gff="30|CDS1|180|+|A>CDS1")
            bundle.write_text(json.dumps(row) + "\n")
            result = dag.eval_dag_on_dev(root, bundle, root/"missing", root/"out.json", config, ranker=model)
            sub = eo.score_bundle_subgroups(root, bundle, root/"missing", config, ranker=model)
            for mode, expected in (("de_novo", 1.0), ("evidence_on", 0.0)):
                self.assertEqual(result["modes"][mode]["tiers"]["all"]["tx_f1"], expected)
                self.assertEqual(sub["groups"]["sp:Athaliana"][mode]["tx_f1"], expected)
            self.assertIn("ranker_sha256", result)

    def test_artifact_rejects_mismatch_in_frozen_inputs_or_decoder(self):
        import dataclasses
        import dag_rank as rank
        import step2_dag_decoder as dag

        model = rank.Ranker(rank.LinearScores((0.0,) * len(rank.FEATURES), 0), 3, 8, "global")
        cfg = dag.default_dag_config("de_novo")
        frozen = dict(encoders=rank.FROZEN_ENCODERS, train_sha256=rank.PANEL_SHA, ranker=model.to_dict(),
                      config=dataclasses.asdict(cfg))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"winner.json"
            path.write_text(json.dumps(frozen))
            self.assertEqual(rank.load_ranker(path, cfg, rank.FROZEN_ENCODERS), model)
            for field in rank.FROZEN_ENCODERS:
                changed = {**rank.FROZEN_ENCODERS, field: "unrelated"}
                with self.subTest(field=field), self.assertRaises(ValueError):
                    rank.load_ranker(path, cfg, changed)
            with self.assertRaises(ValueError):
                rank.load_ranker(path, dataclasses.replace(cfg, gene_open_pen=1), rank.FROZEN_ENCODERS)
            path.write_text(json.dumps({**frozen, "train_sha256": "dev"}))
            with self.assertRaises(ValueError):
                rank.load_ranker(path, cfg, rank.FROZEN_ENCODERS)
