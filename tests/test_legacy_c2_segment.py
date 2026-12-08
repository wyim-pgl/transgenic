"""Regression tests for #34: legacy 14-class C2 segmentation preprocessing and trainer."""
import ast
import importlib.util
import sys
import types
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SEG_TRAINER = ROOT / "train" / "train_HyenaSegment.py"
PREPROCESS = ROOT / "src" / "transgenic" / "datasets" / "preprocess.py"


def _load_preprocess_module():
	"""Load preprocess.py, stubbing only torch-importing sequence utils in torch-free envs."""
	try:
		import torch  # noqa: F401
		sys.path.insert(0, str(ROOT / "src"))
		import transgenic.datasets.preprocess as mod
		return mod
	except ImportError:
		pass

	def _load_genome(path):
		genome = {}
		header, chunks = None, []
		with open(path, "r") as fh:
			for line in fh:
				if line.startswith(">"):
					if header is not None:
						genome[header] = "".join(chunks)
						chunks = []
					header = line.strip().split(" ")[0][1:]
				else:
					chunks.append(line.strip())
		if header is not None:
			genome[header] = "".join(chunks)
		return genome

	saved = {}
	stub_mods = {
		"transgenic": types.ModuleType("transgenic"),
		"transgenic.datasets": types.ModuleType("transgenic.datasets"),
		"transgenic.utils": types.ModuleType("transgenic.utils"),
		"transgenic.utils.sequence": types.ModuleType("transgenic.utils.sequence"),
		"transgenic.utils.gsf": types.ModuleType("transgenic.utils.gsf"),
		"transgenic.utils.gsf_contract": types.ModuleType("transgenic.utils.gsf_contract"),
	}
	stub_mods["transgenic"].__path__ = [str(ROOT / "src" / "transgenic")]
	stub_mods["transgenic.datasets"].__path__ = [str(ROOT / "src" / "transgenic" / "datasets")]
	stub_mods["transgenic.utils"].__path__ = [str(ROOT / "src" / "transgenic" / "utils")]
	stub_mods["transgenic.utils.sequence"].loadGenome = _load_genome
	stub_mods["transgenic.utils.sequence"].reverseComplement = lambda s: s
	stub_mods["transgenic.utils.sequence"].validateCDS = lambda *a, **k: True
	stub_mods["transgenic.utils.gsf"].reverseComplement_gffString = lambda s, *a, **k: s

	gsf_path = ROOT / "src" / "transgenic" / "utils" / "gsf_contract.py"
	for name, mod in stub_mods.items():
		saved[name] = sys.modules.get(name)
		sys.modules[name] = mod
	try:
		exec(compile(gsf_path.read_text(), str(gsf_path), "exec"), stub_mods["transgenic.utils.gsf_contract"].__dict__)
		spec = importlib.util.spec_from_file_location("transgenic.datasets.preprocess", PREPROCESS)
		mod = importlib.util.module_from_spec(spec)
		saved["transgenic.datasets.preprocess"] = sys.modules.get("transgenic.datasets.preprocess")
		sys.modules["transgenic.datasets.preprocess"] = mod
		spec.loader.exec_module(mod)
		return mod
	finally:
		for name, prev in saved.items():
			if prev is None:
				sys.modules.pop(name, None)
			else:
				sys.modules[name] = prev


def _read_preprocessed_tsv(path: Path, num_classes: int = 14):
	rows = []
	for line in path.read_text().splitlines():
		seq, blob_repr, org, chrom, start, end = line.split("\t")
		raw = zlib.decompress(ast.literal_eval(blob_repr))
		arr = np.frombuffer(raw, dtype=np.float32).reshape(len(seq), num_classes).copy()
		rows.append((seq, arr, org, chrom, int(start), int(end)))
	return rows


def test_preprocess_segmentation_fixes_1based_start_and_matches_contract(tmp_path, gsf):
	"""#34: GFF3 1-based [start1, end1] must map to 0-based half-open [start1 - 1, end1) across 14 classes."""
	pp = _load_preprocess_module()
	fa = tmp_path / "genome.fa"
	gff = tmp_path / "ann.gff3"
	out_tsv = tmp_path / "seg.tsv"
	fa.write_text(">Chr1\n" + ("ACGTACGTAC" * 3) + "\n")  # 30 nt
	gff.write_text(
		"Chr1\tt\tgene\t1\t20\t.\t+\t.\tID=g1\n"
		"Chr1\tt\tfive_prime_UTR\t1\t4\t.\t+\t.\tID=u5;Parent=g1\n"
		"Chr1\tt\texon\t10\t12\t.\t+\t.\tID=e1;Parent=g1\n"
		"Chr1\tt\tfive_prime_cis_splice_site\t13\t13\t.\t+\t.\tID=sd;Parent=g1\n"
		"Chr1\tt\tintron\t13\t16\t.\t+\t.\tID=in1;Parent=g1\n"
		"Chr1\tt\tthree_prime_cis_splice_site\t16\t16\t.\t+\t.\tID=sa;Parent=g1\n"
		"Chr1\tt\tthree_prime_UTR\t17\t20\t.\t+\t.\tID=u3;Parent=g1\n"
	)

	# Positional 6-arg call remains backwards-compatible and defaults to 14 classes.
	pp.genome2PreprocessedSegmentationDt(str(out_tsv), str(fa), str(gff), "Ath", 30, 30)
	rows = _read_preprocessed_tsv(out_tsv, num_classes=14)
	assert len(rows) == 1
	seq, arr, org, chrom, start, end = rows[0]
	assert (org, chrom, start, end) == ("Ath", "Chr1", 0, 30)
	assert arr.shape == (30, 14)

	cls = {c: i for i, c in enumerate(gsf.SEG_CLASSES)}
	# Exact 0-based [start1 - 1, end1) spans:
	assert list(arr[:, cls["protein_coding_gene"]]) == [1.0 if 0 <= i < 20 else 0.0 for i in range(30)]
	assert list(arr[:, cls["5UTR"]]) == [1.0 if 0 <= i < 4 else 0.0 for i in range(30)]
	assert list(arr[:, cls["exon"]]) == [1.0 if 9 <= i < 12 else 0.0 for i in range(30)]
	assert list(arr[:, cls["splice_donor"]]) == [1.0 if i == 12 else 0.0 for i in range(30)]
	assert list(arr[:, cls["intron"]]) == [1.0 if 12 <= i < 16 else 0.0 for i in range(30)]
	assert list(arr[:, cls["splice_acceptor"]]) == [1.0 if i == 15 else 0.0 for i in range(30)]
	assert list(arr[:, cls["3UTR"]]) == [1.0 if 16 <= i < 20 else 0.0 for i in range(30)]
	assert np.all(arr[:, cls["lncRNA"]] == 0.0)
	for extra in range(8, 14):
		assert np.all(arr[:, extra] == 0.0)

	# Cross-check exon positions directly against gsf_contract.segmentation_labels.
	expected_labels, _ = gsf.segmentation_labels([("exon", 10, 12, "+")], L=30, window_start=0)
	assert list(arr[:, cls["exon"]]) == [row[cls["exon"]] for row in expected_labels]


def test_preprocess_segmentation_num_classes_and_lncrna_skip(tmp_path):
	"""#34: optional num_classes parameter supports 9/14 cleanly and validates bounds."""
	pp = _load_preprocess_module()
	fa = tmp_path / "genome.fa"
	gff = tmp_path / "ann.gff3"
	out_9 = tmp_path / "seg9.tsv"
	fa.write_text(">Chr1\n" + ("ACGT" * 5) + "\n")  # 20 nt
	gff.write_text(
		"Chr1\tt\tgene\t1\t10\t.\t+\t.\tID=g_lnc\n"
		"Chr1\tt\tlncRNA\t1\t10\t.\t+\t.\tID=tx_lnc;Parent=g_lnc\n"
		"Chr1\tt\texon\t1\t5\t.\t+\t.\tID=e_lnc;Parent=tx_lnc\n"
		"Chr1\tt\tgene\t12\t15\t.\t+\t.\tID=g_pcg\n"
		"Chr1\tt\texon\t12\t15\t.\t+\t.\tID=e_pcg;Parent=g_pcg\n"
	)
	pp.genome2PreprocessedSegmentationDt(str(out_9), str(fa), str(gff), "Ath", 20, 20, num_classes=9)
	rows = _read_preprocessed_tsv(out_9, num_classes=9)
	assert len(rows) == 1 and rows[0][1].shape == (20, 9)
	arr = rows[0][1]
	assert np.all(arr[:10, :] == 0.0)
	assert list(arr[:, 0]) == [1.0 if 11 <= i < 15 else 0.0 for i in range(20)]
	assert list(arr[:, 2]) == [1.0 if 11 <= i < 15 else 0.0 for i in range(20)]

	for bad in (0, -1, 15, True):
		with pytest.raises(ValueError):
			pp.genome2PreprocessedSegmentationDt(str(out_9), str(fa), str(gff), "Ath", 20, 20, num_classes=bad)

	empty_gff = tmp_path / "empty.gff3"
	empty_tsv = tmp_path / "empty.tsv"
	empty_gff.write_text("##gff-version 3\n")
	pp.genome2PreprocessedSegmentationDt(str(empty_tsv), str(fa), str(empty_gff), "Ath", 20, 20)
	assert np.all(_read_preprocessed_tsv(empty_tsv, num_classes=14)[0][1] == 0.0)


def test_train_hyena_segment_source_and_cli_contract(gsf):
	"""#34: train_HyenaSegment.py uses 14 gsf_contract classes, not hardcoded 9 classes or 0:9 slicing."""
	src = SEG_TRAINER.read_text()
	tree = ast.parse(src)
	top_imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
	top_names = {a.name.split(".")[0] for n in top_imports if isinstance(n, ast.Import) for a in n.names}
	top_names |= {(n.module or "").split(".")[0] for n in top_imports if isinstance(n, ast.ImportFrom)}
	assert "wandb" not in top_names, "wandb must be imported lazily"
	assert "torchmetrics" not in top_names, "metrics should not require torchmetrics at module load"
	assert "numSegClasses=9" not in src and "0:9" not in src
	assert "Hyena_Gen9G_6144nt_768L12_E22.safetensors" not in src
	assert "from transgenic.utils.gsf_contract import SEG_CLASSES" in src
	assert "DEFAULT_NUM_SEG_CLASSES = len(SEG_CLASSES)" in src
	assert "numSegClasses=num_seg_classes" in src
	assert len(gsf.SEG_CLASSES) == 14


def _load_seg_trainer():
	spec = importlib.util.spec_from_file_location("train_hyena_segment_mod", SEG_TRAINER)
	mod = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(mod)
	return mod


def test_train_hyena_segment_model_weights_and_batch_helpers():
	"""#34: exercise 14-class head, per-cell weighted loss, batch unpacking, and 14-class metrics."""
	torch = pytest.importorskip("torch")
	pytest.importorskip("transformers")
	pytest.importorskip("safetensors")
	mod = _load_seg_trainer()

	args = mod.parse_args([])
	assert args.num_seg_classes == 14
	assert mod.resolve_seg_classes(14) == list(mod.SEG_CLASSES)
	assert len(mod.resolve_seg_classes(9)) == 9
	with pytest.raises(ValueError):
		mod.resolve_seg_classes(15)

	class TinyEncoder(torch.nn.Module):
		def __init__(self, d=16):
			super().__init__()
			self.proj = torch.nn.Embedding(16, d)

		def forward(self, input_ids, *args, **kwargs):
			return mod.HyenaModelOutput(last_hidden_state=self.proj(input_ids))

	model = mod.HyenaSegmentationModel(TinyEncoder(16), num_seg_classes=14, d_model=16)
	x = torch.randint(0, 16, (2, 12))
	y = torch.zeros((2, 12, 14), dtype=torch.float32)
	y[0, 2:5, 2] = 1.0
	y[1, 1:4, 13] = 1.0  # class index 13 (beyond old 0:9 slice)
	w = torch.ones_like(y)
	w[1, 1:4, 13] = 3.5

	out = model(x, segLabels=y, segWeights=w)
	assert out.segmentation_logits.shape == (2, 12, 14)
	assert out.segmentation_loss.ndim == 0 and torch.isfinite(out.segmentation_loss)
	out.segmentation_loss.backward()
	assert model.segmentation_head.weight.grad is not None

	# Legacy 9-class override remains supported cleanly when requested explicitly.
	model9 = mod.HyenaSegmentationModel(TinyEncoder(16), num_seg_classes=9, d_model=16)
	assert model9(x).segmentation_logits.shape == (2, 12, 9)


def test_compute_weighted_segmentation_loss_contracts():
	torch = pytest.importorskip("torch")
	pytest.importorskip("transformers")
	pytest.importorskip("safetensors")
	mod = _load_seg_trainer()

	logits = torch.tensor([[[2.0, -2.0], [0.5, -0.5]]], dtype=torch.float32, requires_grad=True)
	targets = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float32)

	loss_none = mod.compute_weighted_segmentation_loss(logits, targets, weights=None)
	loss_ones = mod.compute_weighted_segmentation_loss(logits, targets, weights=torch.ones_like(targets))
	assert torch.allclose(loss_none, loss_ones)

	# Neutral cells with weight=0 produce zero gradient; positive weighted cells dominate.
	mask_w = torch.tensor([[[4.0, 0.0], [0.0, 0.0]]], dtype=torch.float32)
	loss_masked = mod.compute_weighted_segmentation_loss(logits, targets, weights=mask_w)
	expected = torch.nn.functional.binary_cross_entropy_with_logits(logits[0, 0, 0], targets[0, 0, 0])
	assert torch.allclose(loss_masked, expected)

	zero_w = torch.zeros_like(targets)
	loss_zero = mod.compute_weighted_segmentation_loss(logits, targets, weights=zero_w)
	assert float(loss_zero.item()) == 0.0 and torch.isfinite(loss_zero)

	with pytest.raises(ValueError):
		mod.compute_weighted_segmentation_loss(logits, targets, weights=torch.tensor([[[-1.0, 1.0], [1.0, 1.0]]]))
	with pytest.raises(ValueError):
		mod.compute_weighted_segmentation_loss(logits[:, :, :1], targets)


def test_unpack_segment_batch_and_metrics():
	torch = pytest.importorskip("torch")
	pytest.importorskip("transformers")
	pytest.importorskip("safetensors")
	mod = _load_seg_trainer()

	ii = torch.zeros((2, 8), dtype=torch.long)
	am = torch.ones((2, 8), dtype=torch.bool)
	lab14 = torch.zeros((2, 8, 14), dtype=torch.float32)
	lab14[:, 0, 0] = 1.0
	lab14[:, 2, 13] = 1.0
	w14 = torch.full((2, 8, 14), 2.0, dtype=torch.float32)

	_, _, u_lab, u_w, org = mod._unpack_segment_batch((ii, am, lab14, ("Ath", "Ath"), ("Chr1", "Chr1"), (0, 0), (8, 8)), 14)
	assert u_lab.shape == (2, 8, 14) and u_w is None and org == "Ath"

	_, _, u_lab8, u_w8, _ = mod._unpack_segment_batch((ii, am, lab14, ("Ath", "Ath"), ("Chr1", "Chr1"), (0, 0), (8, 8), w14), 14)
	assert u_lab8.shape == (2, 8, 14) and torch.equal(u_w8, w14)

	packed = torch.cat([lab14, w14], dim=-1)
	_, _, u_labp, u_wp, _ = mod._unpack_segment_batch((ii, am, packed, ("Ath", "Ath"), ("Chr1", "Chr1"), (0, 0), (8, 8)), 14)
	assert torch.equal(u_labp, lab14) and torch.equal(u_wp, w14)

	_, _, u_labd, u_wd, _ = mod._unpack_segment_batch({"input_ids": ii, "attention_mask": am, "labels": lab14, "weights": w14}, 14)
	assert torch.equal(u_labd, lab14) and torch.equal(u_wd, w14)

	# Legacy 9-channel labels are rejected when 14 classes are expected.
	with pytest.raises(ValueError):
		mod._unpack_segment_batch((ii, am, lab14[:, :, :9], ("Ath", "Ath"), ("Chr1", "Chr1"), (0, 0), (8, 8)), 14)

	logits = torch.full((2, 8, 14), -10.0)
	logits[:, 0, 0] = 10.0
	logits[:, 2, 13] = 10.0
	p, r = mod._multilabel_precision_recall(logits, lab14, num_classes=14)
	assert len(p) == 14 and len(r) == 14
	assert p[0] == 1.0 and r[0] == 1.0 and p[13] == 1.0 and r[13] == 1.0


def test_hyena_segment_collate_fn_and_optional_weights():
	torch = pytest.importorskip("torch")
	pytest.importorskip("transformers")
	sys.path.insert(0, str(ROOT / "src"))
	from transgenic.datasets.datasets import hyena_segment_collate_fn

	s1 = ({"input_ids": torch.ones((1, 4), dtype=torch.long)}, torch.ones((1, 4), dtype=torch.bool),
	      torch.ones((4, 14), dtype=torch.float32), "Ath", "Chr1", 0, 4)
	s2 = ({"input_ids": torch.ones((1, 6), dtype=torch.long)}, torch.ones((1, 6), dtype=torch.bool),
	      torch.ones((6, 14), dtype=torch.float32), "Ath", "Chr1", 0, 6)
	seqs, masks, labs, *_ = hyena_segment_collate_fn([s1, s2])
	assert seqs.shape == (2, 6) and masks.shape == (2, 6) and labs.shape == (2, 6, 14)
	assert torch.all(labs[0, :2, :] == 0.0) and torch.all(labs[0, 2:, :] == 1.0)

	w1 = torch.full((4, 14), 2.5, dtype=torch.float32)
	w2 = torch.full((6, 14), 3.0, dtype=torch.float32)
	out8 = hyena_segment_collate_fn([s1 + (w1,), s2 + (w2,)])
	assert len(out8) == 8 and out8[7].shape == (2, 6, 14)
	assert torch.all(out8[7][0, :2, :] == 0.0) and torch.all(out8[7][0, 2:, :] == 2.5)
