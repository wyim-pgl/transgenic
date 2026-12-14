"""No teacher evidence at inference, no validation-to-train leakage or stale scores."""
import hashlib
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


    def test_longer_teacher_arrays_are_rejected_before_they_can_be_truncated(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, length in (("de_novo", 180), ("evidence_on", 300)):
                (root / name).mkdir()
                np.savez(root / name / "rn_42.npz", seg_logits=np.zeros((length, 11)),
                         bnd_logits=np.zeros((length+1, 11)))
            with self.assertRaises(ValueError):
                pilot.decode_row(dict(rn=42, sequence="C" * 180, gff="<empty>"), root, True)

    def test_gains_and_losses_do_not_cancel_for_equal_f1(self):
        import dag_rank as rank
        from test_dag_rank import candidate
        pool = [candidate(0, 180, 2, 1, selected=True), candidate(30, 180, 4, 1)]
        ref = "0|CDS1|180|+|A>CDS1<gene>30|CDS1|180|+|A>CDS1"
        rows = [dict(sequence="C" * 180, gff=ref)]
        gold = {item.key for item in pool}
        scorer = rank.LinearScores((0.0,)*len(rank.FEATURES), 0)
        model = rank.Ranker(scorer, 3, 1, "anchors")
        report = pilot.evaluate(rows, [(pool, gold, None)], model)
        for key in ("all", "tier_180"):
            self.assertEqual(report[key]["gained_exact"], 1)
            self.assertEqual(report[key]["lost_exact"], 1)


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
        trial = dict(k=3, strength=8, selection="global", rejected_by=[], teacher_weight=0.0)
        frozen = dict(encoders=rank.FROZEN_ENCODERS, train_sha256=rank.PANEL_SHA, ranker=model.to_dict(),
                      config=dataclasses.asdict(cfg), dev_sha256=pilot.DEV_SHA, trial=trial)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"winner.json"
            path.write_text(json.dumps(frozen))
            expected = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(rank.load_ranker(path, cfg, rank.FROZEN_ENCODERS, expected), model)
            with self.assertRaises(ValueError):
                rank.load_ranker(path, cfg, rank.FROZEN_ENCODERS, "0" * 64)
            for field in rank.FROZEN_ENCODERS:
                changed = {**rank.FROZEN_ENCODERS, field: "unrelated"}
                with self.subTest(field=field), self.assertRaises(ValueError):
                    rank.load_ranker(path, cfg, changed, expected)
            with self.assertRaises(ValueError):
                rank.load_ranker(path, dataclasses.replace(cfg, gene_open_pen=1), rank.FROZEN_ENCODERS, expected)
            for bad in ({"train_sha256": "dev"}, {"dev_sha256": "test"}, {"trial": {}},
                        {"trial": {**trial, "k": 1}}, {"trial": {**trial, "rejected_by": ["lost recall"]}}):
                path.write_text(json.dumps({**frozen, **bad}))
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    rank.load_ranker(path, cfg, rank.FROZEN_ENCODERS, digest)

    def test_ranked_holdout_rejects_dev_alias_and_writes_to_a_separate_directory(self):
        from argparse import Namespace
        import eval_step2_dag_oof as eo

        args = Namespace(rank_model="chosen.json", rank_model_sha256="4"*64, bench_name="holdout",
                         use_rc_ensemble=True, w_rc=0.25, max_bnd_boost=0.15, out_dir="runs")
        dev = {"bundle_jsonl_sha256": pilot.DEV_SHA, "ev_npz_sha256": pilot.DEV_EV_SHA}
        with self.assertRaisesRegex(ValueError, "holdout"):
            eo._load_ranker(args, {}, dev)
        self.assertEqual(eo.output_root(args), Path("runs") / ("rank_" + "4"*64))
        args.rank_model_sha256 = "../invalid"
        with self.assertRaises(ValueError):
            eo.output_root(args)
        args.rank_model = args.rank_model_sha256 = None
        self.assertEqual(eo.output_root(args), Path("runs"))

    def test_ranked_defaults_never_point_to_legacy_holdout_cache(self):
        from argparse import Namespace
        import eval_step2_dag_oof as eo

        args = Namespace(rank_model="rank.json", bench_name="dev", holdout_cache_dir=None,
                         holdout_rc_cache_dir=None, holdout_ens_cache_dir=None, helixer_holdout_gff=None)
        eo.set_bundle_paths(args, Path("run/dev_oof_rc"))
        self.assertEqual(Path(args.holdout_cache_dir), Path("run/dev_oof_rc/dev_dense_cache"))
        self.assertEqual(Path(args.holdout_rc_cache_dir), Path("run/dev_oof_rc/dev_rc_dense_cache"))
        self.assertEqual(Path(args.holdout_ens_cache_dir), Path("run/dev_oof_rc/dev_ens_cache"))
        self.assertEqual(Path(args.helixer_holdout_gff).name, "helixer_dev.gff3")

    def test_ranked_cache_never_rewrites_stale_or_incomplete_archives(self):
        import eval_step2_dag_oof as eo

        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            eo.guard_ranked_cache(cache, {"ckpt": "Ep4"}, [{"rn": 2}], False)
            path = cache / "meta.json"
            path.write_text('{"ckpt": "Ep2"}')
            with self.assertRaises(ValueError):
                eo.guard_ranked_cache(cache, {"ckpt": "Ep4"}, [{"rn": 2}], False)
            self.assertEqual(json.loads(path.read_text()), {"ckpt": "Ep2"})
            path.write_text('{"ckpt": "Ep4"}')
            with self.assertRaises(ValueError):
                eo.guard_ranked_cache(cache, {"ckpt": "Ep4"}, [{"rn": 2}], False)
