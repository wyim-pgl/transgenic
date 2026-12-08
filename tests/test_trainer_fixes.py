"""Regression tests for GitHub Issue #83 (and #34 segmentation trainer fixes)."""
from __future__ import annotations

import ast
import importlib.util
import json
import sys
import types
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SEG_TRAINER = ROOT / "train" / "train_HyenaSegment.py"
HYENA_TRAINER = ROOT / "train" / "train_HyenaTransgenic.py"
HYENA_T5_TRAINER = ROOT / "train" / "train_HyenaT5Transgenic.py"
NT_T5_TRAINER = ROOT / "train" / "train_NTT5Transgenic.py"


def _exec_functions(src_path: Path, fn_names: tuple[str, ...], extra_ns: dict | None = None) -> dict:
    """Compile and execute selected top-level functions from a trainer file without importing torch."""
    src = src_path.read_text()
    tree = ast.parse(src)
    wanted = set(fn_names)
    selected = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    found = {n.name for n in selected}
    missing = sorted(wanted - found)
    assert not missing, f"{src_path} missing expected functions: {missing}"

    import argparse
    import math
    import os
    import random
    import re
    from typing import Sequence

    ns = {
        "argparse": argparse,
        "math": math,
        "os": os,
        "random": random,
        "re": re,
        "Sequence": Sequence,
    }
    if extra_ns:
        ns.update(extra_ns)
    mod_ast = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod_ast)
    exec(compile(mod_ast, str(src_path), "exec"), ns)
    return ns


def _seg_pure_helpers(gsf) -> dict:
    return _exec_functions(
        SEG_TRAINER,
        (
            "resolve_seg_classes",
            "fetch_segment_metadata",
            "filter_segment_metadata",
            "_assign_groups_by_deficit",
            "_resolve_cross_split_overlaps",
            "build_contig_block_split",
            "parse_args",
        ),
        extra_ns={
            "SEG_CLASSES": gsf.SEG_CLASSES,
            "DEFAULT_NUM_SEG_CLASSES": len(gsf.SEG_CLASSES),
        },
    )


def _make_seg_db(path: Path, rows: list[tuple[int | None, str, str, str, int, int]], with_rn: bool = True):
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect(str(path))
    blob = zlib.compress(np.zeros((10, 14), dtype=np.float32).tobytes())
    if with_rn:
        con.sql(
            "CREATE TABLE data (rn INT, sequence VARCHAR, label BLOB, organism VARCHAR, "
            "chromosome VARCHAR, start INT, fin INT)"
        )
        for rn, seq, org, chrom, start, fin in rows:
            con.execute("INSERT INTO data VALUES (?,?,?,?,?,?,?)", [rn, seq, blob, org, chrom, start, fin])
    else:
        con.sql(
            "CREATE TABLE data (sequence VARCHAR, label BLOB, organism VARCHAR, "
            "chromosome VARCHAR, start INT, fin INT)"
        )
        for _, seq, org, chrom, start, fin in rows:
            con.execute("INSERT INTO data VALUES (?,?,?,?,?,?)", [seq, blob, org, chrom, start, fin])
    con.close()


# ---------------------------------------------------------------------------
# 1. train_HyenaSegment.py — CLI flags, frozen random encoder guard, AST DDP contracts
# ---------------------------------------------------------------------------

def test_hyena_segment_cli_defaults_and_new_flags(gsf):
    helpers = _seg_pure_helpers(gsf)
    parse_args = helpers["parse_args"]

    defaults = parse_args([])
    assert defaults.num_seg_classes == 14
    assert defaults.freeze_encoder is True
    assert defaults.unit_weight is False
    assert defaults.safetensors_model is None

    unfrozen = parse_args(["--no-freeze-encoder", "--unit-weight"])
    assert unfrozen.freeze_encoder is False
    assert unfrozen.unit_weight is True


def test_hyena_segment_rejects_frozen_random_encoder_source_and_pure():
    src = SEG_TRAINER.read_text()
    tree = ast.parse(src)
    train_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "trainTransgenicFCGAccelerate")
    fn_src = ast.get_source_segment(src, train_fn)
    assert "if freeze_encoder and not safetensors_model:" in fn_src
    assert "raise ValueError(" in fn_src


def test_hyena_segment_ddp_order_atomic_checkpoints_reduce_and_no_midloop_zm_skip():
    src = SEG_TRAINER.read_text()
    tree = ast.parse(src)
    train_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "trainTransgenicFCGAccelerate")
    fn_src = ast.get_source_segment(src, train_fn)

    # Accelerator initialized BEFORE wandb.init, and wandb calls gated on is_main
    i_acc = fn_src.index("accelerator = Accelerator()")
    i_wb_init = fn_src.index("_wandb().init(")
    assert i_acc < i_wb_init, "Accelerator() must be initialized before _wandb().init()"
    assert "if log_wandb and is_main:" in fn_src

    # All _wandb() calls inside trainTransgenicFCGAccelerate sit inside an is_main-gated `if` block
    guarded_wandb_calls = set()
    for node in ast.walk(train_fn):
        if isinstance(node, ast.If):
            test_names = {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
            if "is_main" in test_names:
                for inner in ast.walk(node):
                    if isinstance(inner, ast.Call):
                        guarded_wandb_calls.add(id(inner))
    for call in ast.walk(train_fn):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
            if isinstance(call.func.value, ast.Call) and isinstance(call.func.value.func, ast.Name):
                if call.func.value.func.id == "_wandb":
                    assert call.func.attr in {"init", "log", "finish"}
                    assert id(call) in guarded_wandb_calls, f"_wandb().{call.func.attr} not gated on is_main"

    # Periodic snapshots separated from best checkpoint, both written atomically via _save_model_atomic
    assert 'os.path.join(checkpoint_path, "latest_step", "model.safetensors")' in fn_src
    assert 'os.path.join(checkpoint_path, "model.safetensors")' in fn_src
    assert "_save_model_atomic(" in fn_src
    assert "os.replace(" in src

    # Eval numerator & denominator reduced across ranks before best-checkpoint selection
    i_red_loss = fn_src.index("eval_loss_sum = accelerator.reduce(eval_loss")
    i_red_steps = fn_src.index("eval_steps_sum = accelerator.reduce(")
    i_best = fn_src.index("if best_eval_score is None or current_score < best_eval_score:")
    assert i_red_loss < i_best and i_red_steps < i_best

    # Completed microbatches & epoch-end trailing flush
    assert "micro_done += 1" in fn_src
    assert "pending_micro += 1" in fn_src
    assert "(step + 1) % accumulation_steps" not in fn_src
    assert "if pending_micro > 0:" in fn_src

    # No mid-loop Zm batch skip or row-level random_split
    assert '"Zm"' not in fn_src
    assert not any(isinstance(n, ast.Continue) for n in ast.walk(train_fn))
    assert "torch.utils.data.random_split" not in src
    assert "build_contig_block_split" in src


def test_hyena_segment_metadata_filtering_and_contig_split(tmp_path, gsf):
    helpers = _seg_pure_helpers(gsf)
    fetch_segment_metadata = helpers["fetch_segment_metadata"]
    build_contig_block_split = helpers["build_contig_block_split"]

    db = tmp_path / "seg_multi.db"
    rows = [
        # Valid overlapping windows across 4 contigs
        (1, "ACGTACGTAC", "Ath", "Chr1", 0, 10),
        (2, "ACGTACGTAC", "Ath", "Chr1", 8, 18),
        (3, "ACGTACGTAC", "Ath", "Chr1", 16, 26),
        (4, "ACGTACGTAC", "Ath", "Chr2", 0, 10),
        (5, "ACGTACGTAC", "Ath", "Chr2", 8, 18),
        (6, "ACGTACGTAC", "Osa", "Chr1", 0, 10),
        (7, "ACGTACGTAC", "Osa", "Chr1", 8, 18),
        (8, "ACGTACGTAC", "Ptr", "Chr1", 0, 10),
        (9, "ACGTACGTAC", "Ptr", "Chr1", 8, 18),
        # Excluded organisms & ambiguous N / empty sequences
        (10, "ACGTACGTAC", "Zm", "Chr1", 0, 10),
        (11, "ACGTACGTAC", "Zmays", "Chr2", 0, 10),
        (12, "ACGTNACGT", "Ath", "Chr1", 24, 34),
        (13, "acgtnacgt", "Osa", "Chr2", 0, 9),
        (14, "", "Ptr", "Chr2", 0, 0),
    ]
    _make_seg_db(db, rows, with_rn=True)

    meta = fetch_segment_metadata(str(db))
    assert len(meta) == 14
    by_rn = {r["rn"]: r for r in meta}
    assert by_rn[12]["has_n"] is True
    assert by_rn[13]["has_n"] is True
    assert by_rn[14]["has_n"] is True
    assert by_rn[1]["has_n"] is False

    tr, ev, te = build_contig_block_split(meta, seed=123)
    all_assigned = tr + ev + te
    # Excluded Zm / Zmays / N / empty rows are completely absent
    assert set(all_assigned) == {1, 2, 3, 4, 5, 6, 7, 8, 9}
    assert len(all_assigned) == len(set(all_assigned))
    assert tr and ev and te

    # No contig (organism, chromosome) appears in more than one split
    split_contigs = {}
    for name, rns in (("train", tr), ("eval", ev), ("test", te)):
        split_contigs[name] = {(by_rn[rn]["organism"], by_rn[rn]["chromosome"]) for rn in rns}
    assert split_contigs["train"].isdisjoint(split_contigs["eval"])
    assert split_contigs["train"].isdisjoint(split_contigs["test"])
    assert split_contigs["eval"].isdisjoint(split_contigs["test"])

    # Deterministic across repeated calls with same seed
    assert build_contig_block_split(str(db), seed=123) == (tr, ev, te)


def test_hyena_segment_single_contig_block_split_has_zero_cross_split_overlap(tmp_path, gsf):
    helpers = _seg_pure_helpers(gsf)
    build_contig_block_split = helpers["build_contig_block_split"]

    db = tmp_path / "seg_single_contig.db"
    # 15 overlapping sliding windows on a single chromosome (step=80, width=100 -> 20bp overlap)
    rows = [
        (i + 1, "ACGTACGTAC", "Ath", "Chr1", i * 80, i * 80 + 100)
        for i in range(15)
    ]
    _make_seg_db(db, rows, with_rn=False)  # Also test rowid+1 fallback when rn column absent
    meta = helpers["fetch_segment_metadata"](str(db))
    tr, ev, te = build_contig_block_split(meta, seed=42)
    assert tr and ev and te
    assert set(tr).isdisjoint(ev) and set(tr).isdisjoint(te) and set(ev).isdisjoint(te)

    by_rn = {r["rn"]: r for r in meta}
    pairs = [("train", tr), ("eval", ev), ("test", te)]
    for i, (sa, rns_a) in enumerate(pairs):
        for sb, rns_b in pairs[i + 1:]:
            for ra in rns_a:
                for rb in rns_b:
                    a, b = by_rn[ra], by_rn[rb]
                    assert a["fin"] <= b["start"] or b["fin"] <= a["start"], (
                        f"cross-split overlap between {sa} rn={ra} [{a['start']},{a['fin']}) "
                        f"and {sb} rn={rb} [{b['start']},{b['fin']})"
                    )

    # Explicit block_size also keeps cross-split intervals disjoint
    tr_b, ev_b, te_b = build_contig_block_split(meta, seed=7, block_size=250)
    assert tr_b and ev_b and te_b
    for i, (_, rns_a) in enumerate((("train", tr_b), ("eval", ev_b), ("test", te_b))):
        for _, rns_b in (("train", tr_b), ("eval", ev_b), ("test", te_b))[i + 1:]:
            for ra in rns_a:
                for rb in rns_b:
                    a, b = by_rn[ra], by_rn[rb]
                    assert a["fin"] <= b["start"] or b["fin"] <= a["start"]


# ---------------------------------------------------------------------------
# 2. train_HyenaTransgenic.py — :667 loss scale, :505 pending grads, :931 canonical locus
# ---------------------------------------------------------------------------

def test_hyena_transgenic_loss_log_and_save_state_contracts():
    src = HYENA_TRAINER.read_text()
    # :667 logs undivided step_loss, never step_loss * accumulation_steps
    assert "step_loss * accumulation_steps" not in src
    assert '"loss": step_loss' in src

    # :505 _save_state records pending_micro and writes pending_grads when pending > 0
    tree = ast.parse(src)
    train_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "train")
    save_state_fn = next(n for n in ast.walk(train_fn) if isinstance(n, ast.FunctionDef) and n.name == "_save_state")
    ss_src = ast.get_source_segment(src, save_state_fn)
    assert "_save_pending_grads" in ss_src
    assert '"pending_micro": pending' in ss_src

    # :931 legacy fallback uses canonical locus grouping, not row-level random_split
    main_block = src.split("if __name__ == '__main__':", 1)[1]
    assert "torch.utils.data.random_split" not in main_block
    assert "build_canonical_locus_split" in main_block


def test_hyena_transgenic_canonical_locus_split_keeps_rc_twins_together():
    ns = _exec_functions(HYENA_TRAINER, ("canonical_locus", "build_canonical_locus_split"))
    canonical_locus = ns["canonical_locus"]
    build_split = ns["build_canonical_locus_split"]

    assert canonical_locus("AT1G01010") == "AT1G01010"
    assert canonical_locus("AT1G01010-rc") == "AT1G01010"
    assert canonical_locus("gene-rc-1") == "gene-rc-1"

    gene_models = [
        "AT1G001", "AT1G001-rc",
        "AT1G002", "AT1G002-rc",
        "AT1G003", "AT1G003-rc",
        "AT1G004",
        "AT1G005", "AT1G005-rc",
        "AT1G006", "AT1G006-rc",
    ]
    tr, ev, te = build_split(gene_models, seed=123)
    assert tr and ev and te
    assert sorted(tr + ev + te) == list(range(len(gene_models)))

    for sname_a, idxs_a in (("train", tr), ("eval", ev), ("test", te)):
        loci_a = {canonical_locus(gene_models[i]) for i in idxs_a}
        for sname_b, idxs_b in (("train", tr), ("eval", ev), ("test", te)):
            if sname_a == sname_b:
                continue
            loci_b = {canonical_locus(gene_models[i]) for i in idxs_b}
            assert loci_a.isdisjoint(loci_b), f"{sname_a} and {sname_b} share canonical locus: {loci_a & loci_b}"


# ---------------------------------------------------------------------------
# 3. train_HyenaT5Transgenic.py & train_NTT5Transgenic.py — t_total & except safety
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("path", [HYENA_T5_TRAINER, NT_T5_TRAINER])
def test_t5_trainers_t_total_and_no_bare_except_ast(path: Path):
    src = path.read_text()
    tree = ast.parse(src)

    # No bare except anywhere in the module
    bare = [n for n in ast.walk(tree) if isinstance(n, ast.ExceptHandler) and n.type is None]
    assert not bare, f"{path} still has bare except handlers"

    # Correct t_total formula
    assert "t_total = max(1, (len(train_ds) // max(1, accumulation_steps)) * num_epochs)" in src
    assert "len(train_ds) // num_epochs * accumulation_steps" not in src

    # Exception handler logs, clears grads, resets pending_micro & outputs, and continues
    handlers = [n for n in ast.walk(tree) if isinstance(n, ast.ExceptHandler)]
    assert len(handlers) == 1
    h = handlers[0]
    assert isinstance(h.type, ast.Name) and h.type.id == "Exception"
    assert h.name == "exc"
    h_src = ast.get_source_segment(src, h)
    assert "continue" in h_src
    assert "optimizer.zero_grad(" in h_src
    assert "outputs = None" in h_src
    assert "pending_micro = 0" in h_src


# ---------------------------------------------------------------------------
# 4. Torch runtime exercises (run on pgl-gpu or any env with PyTorch installed)
# ---------------------------------------------------------------------------

def _make_fake_accelerate_module(torch, is_main: bool = True, world_size: int = 1, process_index: int = 0, reduce_fn=None, instances=None):
    mod = types.ModuleType("accelerate")
    utils_mod = types.ModuleType("accelerate.utils")

    class FakeAccelerator:
        def __init__(self, *args, **kwargs):
            self.is_main_process = is_main
            self.num_processes = world_size
            self.process_index = process_index
            self.device = torch.device("cpu")
            self.barrier_calls = 0
            self.reduce_calls = []
            if instances is not None:
                instances.append(self)

        def wait_for_everyone(self):
            self.barrier_calls += 1

        def prepare(self, *objs):
            return objs

        def unwrap_model(self, m):
            return m

        def backward(self, loss):
            loss.backward()

        def reduce(self, tensor, reduction="sum"):
            self.reduce_calls.append((tensor.detach().clone(), reduction))
            if reduce_fn is not None:
                return reduce_fn(tensor, reduction)
            return tensor

        def save_state(self, output_dir):
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            (Path(output_dir) / f"random_states_{self.process_index}.pkl").write_bytes(b"ok")

        def load_state(self, input_dir):
            pass

    mod.Accelerator = FakeAccelerator
    utils_mod.DataLoaderConfiguration = lambda **kw: kw
    utils_mod.DistributedDataParallelKwargs = lambda **kw: kw
    return mod, utils_mod


def test_seg_loss_mask_and_unit_weight_and_frozen_guard(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors")

    acc_mod, acc_utils = _make_fake_accelerate_module(torch)
    monkeypatch.setitem(sys.modules, "accelerate", acc_mod)
    monkeypatch.setitem(sys.modules, "accelerate.utils", acc_utils)

    spec = importlib.util.spec_from_file_location("seg_mod_test", SEG_TRAINER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. Left-padded positions receive zero loss weight and zero gradient when weights=None and mask=am
    logits = torch.tensor(
        [[[8.0, -8.0], [8.0, -8.0], [2.0, -2.0], [-2.0, 2.0]]],
        dtype=torch.float32,
        requires_grad=True,
    )
    targets = torch.tensor(
        [[[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]],
        dtype=torch.float32,
    )
    am = torch.tensor([[False, False, True, True]], dtype=torch.bool)
    loss_masked = mod.compute_weighted_segmentation_loss(logits, targets, weights=None, mask=am)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(logits[:, 2:, :], targets[:, 2:, :])
    assert torch.allclose(loss_masked, expected)
    loss_masked.backward()
    assert torch.all(logits.grad[:, :2, :] == 0.0)
    assert torch.any(logits.grad[:, 2:, :] != 0.0)

    # Even with explicit weights=ones, mask=am zeros padded positions
    logits2 = logits.detach().clone().requires_grad_(True)
    loss_w_masked = mod.compute_weighted_segmentation_loss(logits2, targets, weights=torch.ones_like(targets), mask=am)
    assert torch.allclose(loss_w_masked, expected)
    loss_w_masked.backward()
    assert torch.all(logits2.grad[:, :2, :] == 0.0)

    # 2. HyenaSegmentationModel propagates attention_mask into loss even with minimal encoder
    class MinimalEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(8, 4)

        def forward(self, input_ids):
            return mod.HyenaModelOutput(last_hidden_state=self.emb(input_ids))

    seg_model = mod.HyenaSegmentationModel(MinimalEncoder(), num_seg_classes=2, d_model=4)
    ii = torch.tensor([[0, 0, 1, 2]], dtype=torch.long)
    out = seg_model(ii, segLabels=targets, segWeights=None, attention_mask=am)
    expected_from_model = mod.compute_weighted_segmentation_loss(out.segmentation_logits, targets, weights=None, mask=am)
    assert torch.allclose(out.segmentation_loss, expected_from_model)

    # 3. freeze_encoder=True without safetensors_model raises ValueError immediately
    dummy_ds = [(
        {"input_ids": torch.ones((1, 4), dtype=torch.long)},
        torch.ones((1, 4), dtype=torch.bool),
        torch.zeros((4, 14), dtype=torch.float32),
        "Ath", "Chr1", 0, 4,
    )]
    with pytest.raises(ValueError, match="safetensors-model"):
        mod.trainTransgenicFCGAccelerate(
            dummy_ds,
            dummy_ds,
            lr=1e-3,
            num_epochs=1,
            schedule_lr=False,
            eval=False,
            batch_size=1,
            checkpoint_path=str(tmp_path / "ckpt"),
            output_dir=str(tmp_path / "out"),
            safetensors_model=None,
            freeze_encoder=True,
            log_wandb=False,
            num_workers=0,
        )


def test_seg_trainer_trailing_flush_scaling_ddp_gating_and_eval_reduce(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors")

    acc_instances = []
    acc_mod, acc_utils = _make_fake_accelerate_module(
        torch,
        is_main=True,
        world_size=2,
        process_index=0,
        reduce_fn=lambda t, reduction: t * 2.0,
        instances=acc_instances,
    )
    monkeypatch.setitem(sys.modules, "accelerate", acc_mod)
    monkeypatch.setitem(sys.modules, "accelerate.utils", acc_utils)

    wandb_events = []
    fake_wandb = types.ModuleType("wandb")
    fake_wandb.init = lambda **kw: wandb_events.append(("init", kw))
    fake_wandb.log = lambda data: wandb_events.append(("log", data))
    fake_wandb.finish = lambda: wandb_events.append(("finish", None))
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    spec = importlib.util.spec_from_file_location("seg_mod_ddp", SEG_TRAINER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class TinyEnc(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(8, 4)

        def forward(self, input_ids, *args, **kwargs):
            return mod.HyenaModelOutput(last_hidden_state=self.emb(input_ids))

    # 5 samples with accumulation_steps=4 -> 1 full step (4) + 1 trailing flush step (1 scaled by 1/1)
    samples = []
    for k in range(5):
        lab = torch.zeros((4, 2), dtype=torch.float32)
        lab[:, 0] = 1.0
        w = torch.full((4, 2), 5.0, dtype=torch.float32)
        samples.append((
            {"input_ids": torch.tensor([[1, 2, 3, 1]], dtype=torch.long)},
            torch.ones((1, 4), dtype=torch.bool),
            lab,
            "Ath",
            "Chr1",
            k * 4,
            (k + 1) * 4,
            w,
        ))

    m1 = mod.HyenaSegmentationModel(TinyEnc(), num_seg_classes=2, d_model=4)
    # Track gradients passed to optimizer.step() to verify trailing pending_micro=1 uses 1/1 scaling
    observed_step_grad_norms = []
    orig_adamw = mod.optim.AdamW

    class SpyAdamW(orig_adamw):
        def step(self, closure=None):
            norms = [p.grad.detach().norm().item() for g in self.param_groups for p in g["params"] if p.grad is not None]
            observed_step_grad_norms.append(sum(norms))
            return super().step(closure=closure)

    monkeypatch.setattr(mod.optim, "AdamW", SpyAdamW)
    ckpt_dir = tmp_path / "ckpt_main"
    mod.trainTransgenicFCGAccelerate(
        samples,
        samples[:2],
        lr=1e-2,
        num_epochs=1,
        schedule_lr=True,
        eval=True,
        batch_size=1,
        accumulation_steps=4,
        checkpoint_path=str(ckpt_dir),
        output_dir=str(tmp_path / "out_main"),
        log_wandb=True,
        num_seg_classes=2,
        seg_classes=["c0", "c1"],
        freeze_encoder=False,
        unit_weight=True,
        num_workers=0,
        model=m1,
    )
    assert (ckpt_dir / "model.safetensors").exists()
    assert len(observed_step_grad_norms) == 2
    assert observed_step_grad_norms[1] > 0.0
    assert len(acc_instances) == 1
    assert any(r[1] == "sum" for r in acc_instances[0].reduce_calls)
    assert len(acc_instances[0].reduce_calls) >= 7  # train loss/steps + eval loss/steps/genic/mlp/mlr
    assert acc_instances[0].barrier_calls >= 2
    assert [e[0] for e in wandb_events].count("init") == 1
    assert [e[0] for e in wandb_events].count("finish") == 1
    # 2 optimizer step logs (full window + trailing flush) + 1 epoch eval log
    log_events = [d for kind, d in wandb_events if kind == "log"]
    assert len(log_events) == 3
    assert "epoch_eval_loss" in log_events[-1] and torch.isfinite(log_events[-1]["epoch_eval_loss"])

    # Verify atomic save helper writes target cleanly with no leftover .tmp
    atomic_target = tmp_path / "ckpt_main" / "latest_step" / "model.safetensors"
    mod._save_model_atomic(m1, str(atomic_target))
    assert atomic_target.exists()
    assert not list(atomic_target.parent.glob("*.tmp"))

    # Also verify trailing flush scaling explicitly: single sample with acc=4 equals single sample with acc=1
    torch.manual_seed(0)
    m_acc4 = mod.HyenaSegmentationModel(TinyEnc(), num_seg_classes=2, d_model=4)
    w_init = {k: v.detach().clone() for k, v in m_acc4.state_dict().items()}
    torch.manual_seed(0)
    m_acc1 = mod.HyenaSegmentationModel(TinyEnc(), num_seg_classes=2, d_model=4)
    m_acc1.load_state_dict(w_init)

    mod.trainTransgenicFCGAccelerate(
        samples[:1], samples[:1], lr=1e-2, num_epochs=1, schedule_lr=False, eval=False,
        batch_size=1, accumulation_steps=4, checkpoint_path=str(tmp_path / "c_acc4"),
        output_dir=str(tmp_path / "o_acc4"), log_wandb=False, num_seg_classes=2,
        seg_classes=["c0", "c1"], freeze_encoder=False, unit_weight=True, num_workers=0, model=m_acc4,
    )
    mod.trainTransgenicFCGAccelerate(
        samples[:1], samples[:1], lr=1e-2, num_epochs=1, schedule_lr=False, eval=False,
        batch_size=1, accumulation_steps=1, checkpoint_path=str(tmp_path / "c_acc1"),
        output_dir=str(tmp_path / "o_acc1"), log_wandb=False, num_seg_classes=2,
        seg_classes=["c0", "c1"], freeze_encoder=False, unit_weight=True, num_workers=0, model=m_acc1,
    )
    for k in w_init:
        assert torch.allclose(m_acc4.state_dict()[k], m_acc1.state_dict()[k], atol=1e-6)

    # Non-main rank (is_main=False) must NEVER call wandb or write model.safetensors
    wandb_events.clear()
    acc_nonmain, _ = _make_fake_accelerate_module(torch, is_main=False, world_size=2, process_index=1)
    monkeypatch.setitem(sys.modules, "accelerate", acc_nonmain)
    m2 = mod.HyenaSegmentationModel(TinyEnc(), num_seg_classes=2, d_model=4)
    ckpt_nonmain = tmp_path / "ckpt_nonmain"
    mod.trainTransgenicFCGAccelerate(
        samples,
        samples[:2],
        lr=1e-2,
        num_epochs=1,
        schedule_lr=False,
        eval=True,
        batch_size=1,
        accumulation_steps=4,
        checkpoint_path=str(ckpt_nonmain),
        output_dir=str(tmp_path / "out_nonmain"),
        log_wandb=True,
        num_seg_classes=2,
        seg_classes=["c0", "c1"],
        freeze_encoder=False,
        unit_weight=True,
        num_workers=0,
        model=m2,
    )
    assert wandb_events == []
    assert not (ckpt_nonmain / "model.safetensors").exists()


def test_hyena_transgenic_save_state_pending_grads_and_loss_log(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors")

    acc_mod, acc_utils = _make_fake_accelerate_module(torch, is_main=True, world_size=1, process_index=0)
    monkeypatch.setitem(sys.modules, "accelerate", acc_mod)
    monkeypatch.setitem(sys.modules, "accelerate.utils", acc_utils)

    wandb_logs = []
    fake_wandb = types.ModuleType("wandb")
    fake_wandb.init = lambda **kw: None
    fake_wandb.log = lambda data: wandb_logs.append(dict(data))
    fake_wandb.finish = lambda: None
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    # Stub bitsandbytes if absent so AdamW8bit branch or AdamW works
    spec = importlib.util.spec_from_file_location("ht_mod_test", HYENA_TRAINER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class TinySeq2Seq(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(3.0))

        def gradient_checkpointing_enable(self, **kw):
            pass

        def forward(self, input_ids, attention_mask=None, labels=None, return_dict=True):
            loss = (self.w * input_ids.float().mean()) ** 2
            return types.SimpleNamespace(loss=loss)

    tiny_model = TinySeq2Seq()
    monkeypatch.setattr(mod, "HyenaTransgenicConfig", lambda **kw: object())
    monkeypatch.setattr(mod, "transgenicForConditionalGeneration", lambda cfg: tiny_model)
    monkeypatch.setattr(mod, "hyena_collate_fn", lambda b: b[0])
    monkeypatch.setattr(mod, "epoch_batches", lambda dl, ep, skip=0: enumerate(dl))
    monkeypatch.setattr(torch, "compile", lambda m: m)
    monkeypatch.setattr(
        mod,
        "bnb",
        types.SimpleNamespace(optim=types.SimpleNamespace(AdamW8bit=torch.optim.AdamW)),
    )

    # 3 rows with accumulation_steps=2 -> 1 optimizer step at row 2 (logs undivided loss!)
    # and 1 trailing pending microbatch at epoch end saved by _save_state.
    batch_item = (
        torch.ones((1, 4), dtype=torch.long),
        torch.ones((1, 4), dtype=torch.bool),
        torch.ones((1, 4), dtype=torch.long),
    )
    ds = [batch_item, batch_item, batch_item]
    ckpt_root = tmp_path / "ht_ckpts"
    mod.train(
        ds,
        ds[:1],
        lr=1e-2,
        num_epochs=1,
        schedule_lr=True,
        do_eval=False,
        batch_size=1,
        checkpoint_path=str(ckpt_root),
        output_dir=str(tmp_path / "ht_out"),
        accumulation_steps=2,
        num_workers=0,
        save_every_epoch=True,
        save_every_n_steps=0,
        log_wandb=True,
    )
    # Step log must equal undivided step_loss (~9.0), NOT step_loss * accumulation_steps (~18.0)
    assert len(wandb_logs) == 1
    assert float(wandb_logs[0]["loss"]) == pytest.approx(9.0, rel=1e-4)

    # Epoch checkpoint saved via _save_state must record pending_micro == 1 and pending_grads
    ep_dir = ckpt_root / "accelerate_epoch1_step1"
    meta = json.loads((ep_dir / "meta.json").read_text())
    assert meta["pending_micro"] == 1
    m2 = TinySeq2Seq()
    assert mod._load_pending_grads(m2, str(ep_dir), 0) == 1
    assert m2.w.grad is not None and torch.isfinite(m2.w.grad)


def _load_t5_trainer_with_stubs(path: Path, torch, monkeypatch, pkg_name: str):
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = []
    ds_pkg = types.ModuleType(f"{pkg_name}.datasets")
    ds_pkg.__path__ = []
    ds_sub = types.ModuleType(f"{pkg_name}.datasets.datasets")
    mdl_pkg = types.ModuleType(f"{pkg_name}.models")
    mdl_pkg.__path__ = []
    tok_sub = types.ModuleType(f"{pkg_name}.models.tokenization_transgenic")
    mod_sub = types.ModuleType(f"{pkg_name}.models.modeling_HeynaTransgenic")
    cfg_sub = types.ModuleType(f"{pkg_name}.models.configuration_transgenic")

    sys.path.insert(0, str(ROOT / "src"))
    from transgenic.datasets.datasets import makeDataLoader

    ds_sub.isoformData = object
    ds_sub.isoformDataHyena = object
    ds_sub.makeDataLoader = makeDataLoader
    ds_sub.hyena_collate_fn = lambda b: b[0]
    ds_sub.target_collate_fn = lambda b: b[0]
    tok_sub.GFFTokenizer = object
    mod_sub.transgenicForConditionalGenerationT5 = object
    cfg_sub.HyenaTransgenicT5Config = object
    cfg_sub.NTTransgenicT5Config = object

    fake_wandb = types.ModuleType("wandb")
    fake_wandb.init = lambda **kw: None
    fake_wandb.log = lambda data: None
    fake_wandb.finish = lambda: None

    for name, m in {
        pkg_name: pkg,
        f"{pkg_name}.datasets": ds_pkg,
        f"{pkg_name}.datasets.datasets": ds_sub,
        f"{pkg_name}.models": mdl_pkg,
        f"{pkg_name}.models.tokenization_transgenic": tok_sub,
        f"{pkg_name}.models.modeling_HeynaTransgenic": mod_sub,
        f"{pkg_name}.models.configuration_transgenic": cfg_sub,
        "wandb": fake_wandb,
    }.items():
        monkeypatch.setitem(sys.modules, name, m)

    subpkg_name = f"{pkg_name}.train"
    subpkg = types.ModuleType(subpkg_name)
    subpkg.__path__ = [str(path.parent)]
    monkeypatch.setitem(sys.modules, subpkg_name, subpkg)

    full_name = f"{subpkg_name}.{path.stem}"
    spec = importlib.util.spec_from_file_location(full_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_t5_trainers_runtime_exception_safety_and_t_total(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors")

    orig_adamw = torch.optim.AdamW

    def _make_spy_adamw(model_ref, step_log):
        class SpyOpt(orig_adamw):
            def step(self, closure=None):
                step_log.append(float(model_ref.w.detach().item()))
                return super().step(closure=closure)
        return SpyOpt

    for idx, (path, fn_name, is_nt) in enumerate([
        (HYENA_T5_TRAINER, "trainTransgenicFCGAccelerate", False),
        (NT_T5_TRAINER, "trainT5Transgenic", True),
    ]):
        mod = _load_t5_trainer_with_stubs(path, torch, monkeypatch, f"_fake_t5_{idx}")
        captured_t_total = []
        orig_sched = mod.get_linear_schedule_with_warmup

        def _capture_sched(*, optimizer, num_warmup_steps, num_training_steps, _log=captured_t_total, _orig=orig_sched):
            _log.append(num_training_steps)
            return _orig(optimizer=optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=num_training_steps)

        monkeypatch.setattr(mod, "get_linear_schedule_with_warmup", _capture_sched)

        class FlakyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.tensor(2.0))
                self.calls = 0

            def forward(self, input_ids, attention_mask=None, decoder_input_ids=None, labels=None, return_dict=True):
                self.calls += 1
                if self.calls == 2:
                    raise RuntimeError("simulated batch failure")
                loss = (self.w * input_ids.float().mean()) ** 2
                return types.SimpleNamespace(loss=loss)

        def _make_batch(val, org):
            ii = torch.full((1, 2), float(val))
            am = torch.ones((1, 2), dtype=torch.bool)
            lab = torch.ones((1, 2), dtype=torch.long)
            if is_nt:
                return (ii, am, None, lab, (org,))
            return (ii, am, lab, (org,))

        train_batches = [
            _make_batch(1.0, "Ath"),
            _make_batch(1.0, "Ath"),
            _make_batch(1.0, "Ath"),
            _make_batch(1.0, "Ath"),
            _make_batch(1.0, "Ath"),
        ]
        m = FlakyModel()
        opt_steps = []
        monkeypatch.setattr(torch.optim, "AdamW", _make_spy_adamw(m, opt_steps))
        fn = getattr(mod, fn_name)
        fn(
            train_batches,
            train_batches[:1],
            lr=1e-2,
            num_epochs=3,
            schedule_lr=True,
            eval=False,
            batch_size=1,
            accumulation_steps=2,
            checkpoint_path=str(tmp_path / f"ckpt_{idx}"),
            output_dir=str(tmp_path / f"out_{idx}"),
            log_wandb=False,
            num_workers=0,
            model=m,
        )
        # len=5, acc=2, epochs=3 -> max(1, (5 // 2) * 3) == 6 (old buggy formula gave 5 // 3 * 2 == 2)
        assert captured_t_total[-1] == 6
        # Epoch 0 has 1 failed batch (step 1) leaving 3 good batches after reset -> 1 step; epochs 1, 2 -> 2 steps each
        assert len(opt_steps) == 5
        assert torch.isfinite(m.w) and float(m.w.item()) < 2.0
