#!/usr/bin/env python
"""Train the HyenaDNA segmentation head (C2 14-class contract / legacy compat).

Supports the 14 nucleotide-level segmentation classes defined in
``transgenic.utils.gsf_contract.SEG_CLASSES`` as well as optional per-cell
sample weights (e.g., from C2 evidence-weighted labels or 8-tuple batches).
"""
import argparse
import gc
import inspect
import math
import os
import random
import sys
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from safetensors.torch import safe_open, save_model
from torch.nn.utils import clip_grad_norm_
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

os.environ.setdefault("HF_HOME", "./HFmodels")

_SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC_DIR not in sys.path:
	sys.path.insert(0, _SRC_DIR)

from transgenic.datasets.datasets import (
	hyena_segment_collate_fn,
	isoformData,
	makeDataLoader,
	preprocessedSegmentationDatasetHyena,
)
from transgenic.model.configuration_transgenic import HyenaTransgenicConfig
from transgenic.model.modeling_HeynaTransgenic import HyenaEncoder, HyenaModelOutput
from transgenic.model.tokenization_transgenic import GFFTokenizer
from transgenic.utils.gsf_contract import SEG_CLASSES

DEFAULT_NUM_SEG_CLASSES = len(SEG_CLASSES)

wandb = None


def _wandb():
	"""Lazily import wandb only when logging is enabled."""
	global wandb
	if wandb is None:
		import wandb as _w
		wandb = _w
	return wandb


def resolve_seg_classes(num_seg_classes: int = DEFAULT_NUM_SEG_CLASSES, seg_classes=None) -> list[str]:
	"""Validate and return the ordered list of segmentation class names."""
	if isinstance(num_seg_classes, bool) or not isinstance(num_seg_classes, int) or num_seg_classes <= 0:
		raise ValueError(f"num_seg_classes must be a positive integer, got {num_seg_classes!r}")
	if seg_classes is None:
		if num_seg_classes > len(SEG_CLASSES):
			raise ValueError(
				f"num_seg_classes={num_seg_classes} exceeds gsf_contract.SEG_CLASSES ({len(SEG_CLASSES)})"
			)
		return list(SEG_CLASSES[:num_seg_classes])
	names = list(seg_classes)
	if len(names) < num_seg_classes:
		raise ValueError(f"seg_classes length {len(names)} < num_seg_classes={num_seg_classes}")
	return names[:num_seg_classes]


def compute_weighted_segmentation_loss(
	logits: torch.Tensor,
	targets: torch.Tensor,
	weights: torch.Tensor | None = None,
	mask: torch.Tensor | None = None,
) -> torch.Tensor:
	"""Compute per-cell weighted multi-label BCE loss across all segmentation classes.

	Args:
		logits: Predicted logits of shape ``(B, L, C)``.
		targets: Float/binary targets of shape ``(B, L, C)``.
		weights: Optional non-negative per-cell weights of shape ``(B, L, C)``.
			When ``None``, unmasked cells receive unit weight.
			Cells with weight ``0.0`` are masked out (neutral/unlabelled).
		mask: Optional nucleotide attention mask of shape ``(B, L)``, ``(B, L, 1)``,
			or ``(B, L, C)``. Zero/False positions (such as left-padded tokens) are
			excluded from both loss numerator and denominator so padding never
			teaches negative labels.
	"""
	if logits.shape != targets.shape:
		raise ValueError(f"logits shape {tuple(logits.shape)} != targets shape {tuple(targets.shape)}")
	targets_f = targets.to(device=logits.device, dtype=logits.dtype)
	bce = F.binary_cross_entropy_with_logits(logits, targets_f, reduction="none")

	mask_w = None
	if mask is not None:
		m = mask.to(device=logits.device)
		if m.ndim == 2:
			if m.shape != logits.shape[:2]:
				raise ValueError(f"mask shape {tuple(mask.shape)} incompatible with logits shape {tuple(logits.shape)}")
			m = m.unsqueeze(-1).expand_as(logits)
		elif m.ndim == 3:
			if m.shape[:2] != logits.shape[:2] or m.shape[2] not in (1, logits.shape[2]):
				raise ValueError(f"mask shape {tuple(mask.shape)} incompatible with logits shape {tuple(logits.shape)}")
			m = m.expand_as(logits)
		else:
			raise ValueError(f"mask shape {tuple(mask.shape)} incompatible with logits shape {tuple(logits.shape)}")
		mask_w = (m != 0).to(dtype=logits.dtype)

	if weights is None:
		if mask_w is None:
			return bce.mean()
		w = mask_w
	else:
		if weights.shape != targets.shape:
			raise ValueError(f"weights shape {tuple(weights.shape)} != targets shape {tuple(targets.shape)}")
		w = weights.to(device=logits.device, dtype=logits.dtype)
		if torch.any(w < 0):
			raise ValueError("segmentation sample weights must be non-negative")
		if mask_w is not None:
			w = w * mask_w

	denom = w.sum()
	if float(denom.detach().item()) == 0.0:
		return (bce * w).sum()
	return (bce * w).sum() / denom


class HyenaSegmentationModel(nn.Module):
	"""HyenaEncoder paired with a ``num_seg_classes`` (default 14) segmentation head."""

	def __init__(self, encoder: nn.Module, num_seg_classes: int = DEFAULT_NUM_SEG_CLASSES, d_model: int | None = None):
		super().__init__()
		self.encoder = encoder
		self.num_seg_classes = int(num_seg_classes)
		self.numSegClasses = self.num_seg_classes
		self.config = getattr(encoder, "config", None)
		sig = inspect.signature(encoder.forward)
		self._encoder_accepts_attn_mask = "attention_mask" in sig.parameters or any(
			p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
		)

		existing_head = getattr(encoder, "segmentation_head", None)
		if existing_head is not None and getattr(existing_head, "out_features", self.num_seg_classes) == self.num_seg_classes:
			self.segmentation_head = existing_head
		else:
			in_dim = d_model if d_model is not None else getattr(self.config, "encoder_d_model", None) or getattr(self.config, "d_model", 768)
			self.segmentation_head = nn.Linear(int(in_dim), self.num_seg_classes)

	def forward(
		self,
		input_ids: torch.Tensor,
		segLabels: torch.Tensor | None = None,
		segWeights: torch.Tensor | None = None,
		attention_mask: torch.Tensor | None = None,
		*args,
		**kwargs,
	) -> HyenaModelOutput:
		enc_kwargs = dict(kwargs)
		if attention_mask is not None and self._encoder_accepts_attn_mask:
			enc_kwargs["attention_mask"] = attention_mask
		enc_out = self.encoder(input_ids, *args, **enc_kwargs)
		hidden = enc_out.last_hidden_state
		enc_logits = getattr(enc_out, "segmentation_logits", None)
		if enc_logits is not None and enc_logits.shape[-1] == self.num_seg_classes:
			seg_logits = enc_logits
		else:
			seg_logits = self.segmentation_head(hidden)
		seg_loss = (
			compute_weighted_segmentation_loss(seg_logits, segLabels, weights=segWeights, mask=attention_mask)
			if segLabels is not None
			else None
		)
		return HyenaModelOutput(
			last_hidden_state=hidden,
			encoder_hidden_states=getattr(enc_out, "encoder_hidden_states", None),
			segmentation_logits=seg_logits,
			segmentation_loss=seg_loss,
		)


def _unpack_segment_batch(
	batch,
	num_seg_classes: int = DEFAULT_NUM_SEG_CLASSES,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None, str | None]:
	"""Extract ``(input_ids, attention_mask, labels, weights, sample_name)`` from tuple or dict batches.

	Supports:
	  - 7-tuple ``(ii, am, lab, org, chrom, start, end)``
	  - 8-tuple ``(ii, am, lab, org, chrom, start, end, weights)``
	  - Dict with ``input_ids``, ``labels``, and optional ``attention_mask`` / ``weights``
	  - Concatenated ``(B, L, 2 * num_seg_classes)`` label+weight tensors when ``weights`` is not separate
	"""
	if isinstance(batch, dict):
		ii = batch["input_ids"]
		am = batch.get("attention_mask")
		lab = batch["labels"]
		weights = batch.get("weights")
		sample_name = batch.get("organism")
		if isinstance(sample_name, (list, tuple)) and sample_name:
			sample_name = sample_name[0]
	else:
		if len(batch) < 3:
			raise ValueError(f"expected segmentation batch with at least 3 elements, got {len(batch)}")
		ii, am, lab = batch[0], batch[1], batch[2]
		weights = batch[7] if len(batch) > 7 else None
		sample_name = batch[3][0] if len(batch) > 3 and batch[3] else None

	if lab is None or lab.ndim != 3:
		raise ValueError(f"segmentation labels must be 3D (B, L, C), got {None if lab is None else tuple(lab.shape)}")

	channels = lab.shape[-1]
	if channels == 2 * num_seg_classes and weights is None:
		weights = lab[:, :, num_seg_classes:]
		lab = lab[:, :, :num_seg_classes]
	elif channels < num_seg_classes:
		raise ValueError(
			f"segmentation labels have {channels} class channels, expected at least {num_seg_classes}"
		)
	elif channels > num_seg_classes:
		if num_seg_classes == DEFAULT_NUM_SEG_CLASSES:
			raise ValueError(
				f"unexpected segmentation label channels {channels} for num_seg_classes={num_seg_classes}"
			)
		lab = lab[:, :, :num_seg_classes]

	if weights is not None:
		if weights.ndim != 3:
			raise ValueError(f"segmentation weights must be 3D (B, L, C), got {tuple(weights.shape)}")
		if weights.shape[-1] < num_seg_classes:
			raise ValueError(
				f"segmentation weights have {weights.shape[-1]} channels, expected {num_seg_classes}"
			)
		if weights.shape[-1] > num_seg_classes:
			if num_seg_classes == DEFAULT_NUM_SEG_CLASSES:
				raise ValueError(
					f"unexpected segmentation weight channels {weights.shape[-1]} for num_seg_classes={num_seg_classes}"
				)
			weights = weights[:, :, :num_seg_classes]

	return ii, am, lab, weights, sample_name


def _multilabel_precision_recall(
	logits: torch.Tensor,
	targets: torch.Tensor,
	num_classes: int,
	threshold: float = 0.5,
	mask: torch.Tensor | None = None,
) -> tuple[list[float], list[float]]:
	"""Compute per-class multilabel precision and recall across ``(B, L)``."""
	probs = torch.sigmoid(logits.detach().float())
	preds = (probs >= threshold).reshape(-1, num_classes)
	gold = (targets.detach() > 0.5).reshape(-1, num_classes)
	if mask is not None:
		valid = (mask.detach().reshape(-1) != 0).to(device=preds.device)
		preds = preds[valid]
		gold = gold[valid]
	tp = (preds & gold).sum(dim=0).float()
	pred_pos = preds.sum(dim=0).float()
	true_pos = gold.sum(dim=0).float()
	precision = torch.where(pred_pos > 0, tp / pred_pos.clamp_min(1.0), torch.zeros_like(tp))
	recall = torch.where(true_pos > 0, tp / true_pos.clamp_min(1.0), torch.zeros_like(tp))
	return precision.tolist(), recall.tolist()


def fetch_segment_metadata(db: str) -> list[dict]:
	"""Inspect DuckDB ``data`` metadata (rn, organism, chromosome, start, fin, sequence)."""
	import duckdb

	with duckdb.connect(db, config={"access_mode": "READ_ONLY"}) as con:
		cols = [r[1] for r in con.sql("PRAGMA table_info('data')").fetchall()]
		col_set = set(cols)
		required = {"organism", "chromosome", "start", "fin", "sequence"}
		missing = sorted(required - col_set)
		if missing:
			raise ValueError(f"{db}: data table missing required columns {missing}")
		rn_expr = "rn" if "rn" in col_set else "(rowid + 1) AS rn"
		cur = con.execute(
			f"SELECT {rn_expr}, organism, chromosome, start, fin, sequence FROM data ORDER BY 1"
		)
		records = []
		while True:
			chunk = cur.fetchmany(4096)
			if not chunk:
				break
			for rn, org, chrom, start, fin, seq in chunk:
				seq_str = "" if seq is None else str(seq)
				records.append({
					"rn": int(rn),
					"organism": "" if org is None else str(org),
					"chromosome": "" if chrom is None else str(chrom),
					"start": int(start),
					"fin": int(fin),
					"has_n": (not seq_str) or ("N" in seq_str.upper()),
					"seq_len": len(seq_str),
				})
	return records


def filter_segment_metadata(
	records: Sequence[dict],
	exclude_organisms: Sequence[str] = ("Zm", "Zmays"),
	exclude_ambiguous_n: bool = True,
) -> list[dict]:
	"""Filter out excluded organisms (e.g. Zm/Zmays) and N-containing/empty sequences upfront."""
	kept = []
	for rec in records:
		org = "" if rec.get("organism") is None else str(rec.get("organism"))
		if exclude_organisms and any(ex in org for ex in exclude_organisms):
			continue
		if exclude_ambiguous_n:
			if "sequence" in rec:
				seq = rec.get("sequence")
				if not seq or "N" in str(seq).upper():
					continue
			else:
				if rec.get("has_n", False) or rec.get("seq_len", 1) == 0:
					continue
		kept.append(rec)
	return kept


def _assign_groups_by_deficit(
	groups: list[list[dict]],
	norm_fracs: dict[str, float],
	seed: int,
) -> dict[str, list[dict]]:
	"""Assign non-empty groups deterministically to splits while matching target proportions."""
	splits = ("train", "eval", "test")
	assigned: dict[str, list[dict]] = {s: [] for s in splits}
	active = [s for s in splits if norm_fracs[s] > 0.0]
	if not groups or not active:
		return assigned

	total_rows = sum(len(g) for g in groups)
	targets = {s: total_rows * norm_fracs[s] for s in splits}
	counts = {s: 0 for s in splits}

	rng = random.Random(seed)
	ordered = list(groups)
	rng.shuffle(ordered)
	if len(ordered) >= len(active):
		# Place larger groups first (with seeded tie-breaking across equal sizes) so
		# smaller splits do not absorb huge contigs first.
		ordered.sort(key=lambda g: (-len(g), rng.random()))

	for idx, grp in enumerate(ordered):
		remaining = len(ordered) - idx
		empty_active = [s for s in active if counts[s] == 0]
		if len(empty_active) >= remaining and empty_active:
			chosen = max(empty_active, key=lambda s: (targets[s], s == "train"))
		else:
			chosen = max(
				active,
				key=lambda s: (
					(targets[s] - counts[s]) / max(targets[s], 1.0),
					targets[s] - counts[s],
					s == "train",
				),
			)
		assigned[chosen].extend(grp)
		counts[chosen] += len(grp)
	return assigned


def _resolve_cross_split_overlaps(assigned: dict[str, list[dict]]) -> dict[str, list[int]]:
	"""Drop minimal boundary windows if any block-split contig has cross-split [start, fin) overlap."""
	splits = ("train", "eval", "test")
	split_rows: dict[str, dict[int, dict]] = {
		s: {int(r["rn"]): r for r in assigned[s]} for s in splits
	}
	by_contig: dict[tuple[str, str], list[tuple[str, dict]]] = {}
	for s in splits:
		for r in split_rows[s].values():
			by_contig.setdefault((str(r["organism"]), str(r["chromosome"])), []).append((s, r))

	for items in by_contig.values():
		items.sort(key=lambda sr: (int(sr[1]["start"]), int(sr[1]["fin"]), int(sr[1]["rn"])))
		if len({s for s, _ in items}) <= 1:
			continue
		active_items = [(s, r) for s, r in items]
		while True:
			conflicts: dict[tuple[str, int], int] = {}
			n = len(active_items)
			for i in range(n):
				si, ri = active_items[i]
				s_i, f_i, rn_i = int(ri["start"]), int(ri["fin"]), int(ri["rn"])
				for j in range(i + 1, n):
					sj, rj = active_items[j]
					s_j, f_j, rn_j = int(rj["start"]), int(rj["fin"]), int(rj["rn"])
					if s_j >= f_i:
						break
					if si != sj and s_i < f_j and s_j < f_i:
						conflicts[(si, rn_i)] = conflicts.get((si, rn_i), 0) + 1
						conflicts[(sj, rn_j)] = conflicts.get((sj, rn_j), 0) + 1
			if not conflicts:
				break
			drop_split, drop_rn = max(
				conflicts.keys(),
				key=lambda key: (
					1 if len(split_rows[key[0]]) > 1 else 0,
					conflicts[key],
					len(split_rows[key[0]]),
					int(split_rows[key[0]][key[1]]["start"]),
					key[1],
				),
			)
			split_rows[drop_split].pop(drop_rn, None)
			active_items = [(s, r) for s, r in active_items if not (s == drop_split and int(r["rn"]) == drop_rn)]

	return {
		s: sorted(split_rows[s].keys())
		for s in splits
	}


def build_contig_block_split(
	records_or_db,
	train_frac: float = 0.75,
	eval_frac: float = 0.10,
	test_frac: float = 0.15,
	seed: int = 123,
	exclude_organisms: Sequence[str] = ("Zm", "Zmays"),
	exclude_ambiguous_n: bool = True,
	block_size: int | None = None,
) -> tuple[list[int], list[int], list[int]]:
	"""Filter upfront and split rows into (train_rns, eval_rns, test_rns) by contig/block.

	Contigs ``(organism, chromosome)`` are kept intact whenever enough contigs exist
	to populate every non-zero split and ``block_size`` is ``None``. When a dataset has
	fewer contigs than active splits or ``block_size`` is provided, contigs are
	partitioned into contiguous genomic blocks and boundary overlaps across splits are
	removed so no ``[start, fin)`` interval ever overlaps across splits.
	"""
	if train_frac < 0 or eval_frac < 0 or test_frac < 0:
		raise ValueError("split fractions must be non-negative")
	total_frac = float(train_frac + eval_frac + test_frac)
	if total_frac <= 0.0:
		raise ValueError("at least one split fraction must be positive")
	if block_size is not None and block_size <= 0:
		raise ValueError(f"block_size must be positive when provided, got {block_size!r}")

	records = fetch_segment_metadata(str(records_or_db)) if isinstance(records_or_db, (str, os.PathLike)) else list(records_or_db)
	filtered = filter_segment_metadata(
		records,
		exclude_organisms=exclude_organisms,
		exclude_ambiguous_n=exclude_ambiguous_n,
	)
	if not filtered:
		return [], [], []

	norm = {
		"train": float(train_frac) / total_frac,
		"eval": float(eval_frac) / total_frac,
		"test": float(test_frac) / total_frac,
	}
	active = [s for s in ("train", "eval", "test") if norm[s] > 0.0]

	by_contig: dict[tuple[str, str], list[dict]] = {}
	for rec in filtered:
		by_contig.setdefault((str(rec["organism"]), str(rec["chromosome"])), []).append(rec)
	for rows in by_contig.values():
		rows.sort(key=lambda r: (int(r["start"]), int(r["fin"]), int(r["rn"])))

	sorted_contigs = [by_contig[k] for k in sorted(by_contig.keys())]

	if block_size is None and len(sorted_contigs) >= len(active):
		assigned = _assign_groups_by_deficit(sorted_contigs, norm, seed=seed)
		return (
			sorted(int(r["rn"]) for r in assigned["train"]),
			sorted(int(r["rn"]) for r in assigned["eval"]),
			sorted(int(r["rn"]) for r in assigned["test"]),
		)

	# Block-level grouping when block_size is requested or fewer contigs than active splits.
	if block_size is not None:
		blocks: list[list[dict]] = []
		for contig_rows in sorted_contigs:
			by_blk: dict[int, list[dict]] = {}
			for r in contig_rows:
				by_blk.setdefault(int(r["start"]) // int(block_size), []).append(r)
			for b_id in sorted(by_blk.keys()):
				blocks.append(by_blk[b_id])
		assigned = _assign_groups_by_deficit(blocks, norm, seed=seed)
	else:
		# Partition contiguous runs per contig along genomic coordinates.
		rng = random.Random(seed)
		assigned = {"train": [], "eval": [], "test": []}
		split_order = list(active)
		rng.shuffle(split_order)
		for contig_rows in sorted_contigs:
			n = len(contig_rows)
			cursor = 0
			for idx, sp in enumerate(split_order):
				if idx == len(split_order) - 1:
					end = n
				else:
					take = max(1, int(round(n * norm[sp]))) if n - cursor > (len(split_order) - idx - 1) else 0
					end = min(n - (len(split_order) - idx - 1), cursor + take)
				if end > cursor:
					assigned[sp].extend(contig_rows[cursor:end])
					cursor = end

	resolved = _resolve_cross_split_overlaps(assigned)
	return resolved["train"], resolved["eval"], resolved["test"]


def filter_segmentation_dataset(
	ds,
	exclude_organisms: Sequence[str] = ("Zm", "Zmays"),
	exclude_ambiguous_n: bool = True,
):
	"""Filter an unwrapped preprocessedSegmentationDatasetHyena upfront before DataLoader/DDP."""
	if isinstance(ds, preprocessedSegmentationDatasetHyena):
		kept = filter_segment_metadata(
			fetch_segment_metadata(ds.db),
			exclude_organisms=exclude_organisms,
			exclude_ambiguous_n=exclude_ambiguous_n,
		)
		return torch.utils.data.Subset(ds, [int(r["rn"]) - 1 for r in kept])
	return ds


def _save_model_atomic(model: nn.Module, path: str) -> None:
	"""Write model safetensors to a temp file and atomically replace target path."""
	abs_path = os.path.abspath(path)
	os.makedirs(os.path.dirname(abs_path), exist_ok=True)
	tmp_path = f"{abs_path}.{os.getpid()}.tmp"
	save_model(model, tmp_path)
	os.replace(tmp_path, abs_path)


def _load_encoder_safetensors(model: HyenaSegmentationModel, checkpoint_path: str) -> None:
	"""Load encoder (and matching segmentation_head) tensors from a safetensors file."""
	if not os.path.exists(checkpoint_path):
		raise FileNotFoundError(f"safetensors checkpoint not found: {checkpoint_path}")

	tensors = {}
	with safe_open(checkpoint_path, framework="pt", device="cpu") as f:
		for k in f.keys():
			if (
				("transgenic.decoder" not in k)
				and ("lm_head" not in k)
				and ("transgenic.downsample" not in k)
				and ("final_logits_bias" not in k)
				and ("transgenic.EncoderOutputPositionalEmbedding" not in k)
			):
				tensors[k.replace("_orig_mod.", "")] = f.get_tensor(k)

	enc_tensors = {}
	head_tensors = {}
	for key, val in tensors.items():
		cleaned = key.replace("transgenic.encoder.", "")
		if cleaned.startswith("encoder."):
			cleaned = cleaned[len("encoder."):]
		if cleaned.startswith("segmentation_head."):
			head_key = cleaned[len("segmentation_head."):]
			head_tensors[head_key] = val
		else:
			enc_tensors[cleaned] = val

	freq_tensors = {}
	for k, v in enc_tensors.items():
		if "freq" in k:
			prefix = ".".join(k.split(".")[0:7])
			freq_tensors[prefix + ".3.freq"] = v
			freq_tensors[prefix + ".5.freq"] = v

	model.encoder.load_state_dict(enc_tensors | freq_tensors, strict=False)
	if head_tensors:
		head_state = model.segmentation_head.state_dict()
		compatible = {k: v for k, v in head_tensors.items() if k in head_state and tuple(v.shape) == tuple(head_state[k].shape)}
		if compatible:
			model.segmentation_head.load_state_dict(compatible, strict=False)


def linear_decay(step, total_steps, start_value=0.5, end_value=0.0):
	if step >= total_steps:
		return end_value

	decay_rate = (start_value - end_value) / total_steps
	return start_value - (decay_rate * step)


def trainTransgenicFCGAccelerate(
	train_ds: isoformData,
	eval_ds: isoformData,
	lr,
	num_epochs,
	schedule_lr,
	eval,
	batch_size,
	max_grad_norm=1.0,
	checkpoint_path="checkpoints_FCG/",
	safetensors_model=None,
	output_dir="saved_models_FCG/",
	accumulation_steps=32,
	notes="",
	encoder_model="LongSafari/hyenadna-large-1m-seqlen-hf",
	unlink=False,
	log_wandb=True,
	num_seg_classes: int = DEFAULT_NUM_SEG_CLASSES,
	seg_classes=None,
	freeze_encoder: bool = True,
	unit_weight: bool = False,
	num_workers: int = 4,
	seed: int = 678,
	model: nn.Module | None = None,
):
	"""Train the Hyena segmentation head over ``num_seg_classes`` (default 14) classes."""
	from accelerate import Accelerator

	features = resolve_seg_classes(num_seg_classes, seg_classes)
	if accumulation_steps < 1:
		raise ValueError(f"accumulation_steps must be >= 1, got {accumulation_steps!r}")
	if freeze_encoder and not safetensors_model:
		raise ValueError(
			"freeze_encoder=True requires --safetensors-model; pass --safetensors-model PATH "
			"or --no-freeze-encoder (freeze_encoder=False) to train without pretrained encoder weights"
		)

	train_ds = filter_segmentation_dataset(train_ds)
	if len(train_ds) == 0:
		raise ValueError("train_ds has zero samples after upfront filtering")
	if eval:
		eval_ds = filter_segmentation_dataset(eval_ds)
		if len(eval_ds) == 0:
			raise ValueError("eval_ds has zero samples after upfront filtering")

	accelerator = Accelerator()
	is_main = accelerator.is_main_process
	barrier = accelerator.wait_for_everyone
	device = accelerator.device

	if is_main:
		os.makedirs(checkpoint_path, exist_ok=True)
		os.makedirs(output_dir, exist_ok=True)
	barrier()

	if log_wandb and is_main:
		_wandb().init(
			project="transgenic",
			config={
				"learning_rate": lr,
				"schedule_lr": schedule_lr,
				"architecture": "Hyena",
				"dataset": "9G_6144nt",
				"epochs": num_epochs,
				"max_grad_norm": max_grad_norm,
				"accumulation_steps": accumulation_steps,
				"num_seg_classes": num_seg_classes,
				"seg_classes": features,
				"freeze_encoder": freeze_encoder,
				"unit_weight": unit_weight,
				"Optimizer": "AdamW",
				"Checkpoints": checkpoint_path,
				"Outputs": output_dir,
				"Notes": notes,
			},
		)

	if is_main:
		print(
			f"Training transgenic segmentation with Hyena ({num_seg_classes} classes). "
			f"{checkpoint_path=} {output_dir=} {safetensors_model=} {freeze_encoder=} {unit_weight=}",
			file=sys.stderr,
		)
		print(f"Using: {device}", file=sys.stderr)

	# Set up DataLoaders
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)
	train_dl = makeDataLoader(
		train_ds, shuffle=True, batch_size=batch_size, pin_memory=torch.cuda.is_available(),
		num_workers=num_workers, collate_fn=hyena_segment_collate_fn,
	)
	eval_dl = makeDataLoader(
		eval_ds, shuffle=False, batch_size=batch_size, pin_memory=torch.cuda.is_available(),
		num_workers=num_workers, collate_fn=hyena_segment_collate_fn,
	)

	if model is None:
		layers = 12
		attentionWindow = [1024] * layers
		config = HyenaTransgenicConfig(
			do_segment=True,
			numSegClasses=num_seg_classes,
			d_model=768,
			encoder_layers=layers,
			decoder_layers=layers,
			encoder_n_layer=layers,
			attention_window=attentionWindow,
			dropout=0.1,
			encoder_attention_heads=6,
			decoder_attention_heads=6,
			encoder_model=encoder_model,
			unlink=unlink,
		)
		encoder = HyenaEncoder(config)
		model = HyenaSegmentationModel(encoder, num_seg_classes=num_seg_classes, d_model=config.encoder_d_model)

	if safetensors_model:
		_load_encoder_safetensors(model, safetensors_model)

	model.to(device)
	model.train()
	if freeze_encoder and hasattr(model, "encoder"):
		for param in model.encoder.parameters():
			param.requires_grad = False
	if hasattr(model, "segmentation_head"):
		for param in model.segmentation_head.parameters():
			param.requires_grad = True

	trainable_params = [p for p in model.parameters() if p.requires_grad]
	optimizer = optim.AdamW(trainable_params, lr=lr)
	optimizer.zero_grad(set_to_none=True)

	steps_per_epoch = max(1, math.ceil(len(train_dl) / accumulation_steps))
	t_total = max(1, steps_per_epoch * num_epochs)
	lr_scheduler = None
	if schedule_lr:
		lr_scheduler = get_linear_schedule_with_warmup(
			optimizer=optimizer,
			num_warmup_steps=int(0.05 * t_total),
			num_training_steps=t_total,
		)

	if lr_scheduler is not None:
		model, optimizer, train_dl, eval_dl, lr_scheduler = accelerator.prepare(
			model, optimizer, train_dl, eval_dl, lr_scheduler
		)
	else:
		model, optimizer, train_dl, eval_dl = accelerator.prepare(
			model, optimizer, train_dl, eval_dl
		)

	best_eval_score = None
	micro_done = 0
	pending_micro = 0

	def _flush_optimizer_step(
		epoch_idx: int,
		step_idx: int,
		step_loss_val: torch.Tensor,
		total_loss_val: torch.Tensor,
		epoch_steps_val: int,
		genic_steps_val: int,
		total_mlp_val: torch.Tensor,
		total_mlr_val: torch.Tensor,
		pending_count: int,
	) -> None:
		if pending_count < accumulation_steps:
			scale = float(accumulation_steps) / float(pending_count)
			for param in model.parameters():
				if param.grad is not None:
					param.grad.mul_(scale)
		clip_grad_norm_(model.parameters(), max_grad_norm)
		optimizer.step()
		if lr_scheduler is not None:
			lr_scheduler.step()
		if log_wandb and is_main:
			denom = max(1, genic_steps_val)
			wandb_log = {
				"epoch": epoch_idx,
				"step": step_idx,
				"loss": step_loss_val,
				"mean_loss": total_loss_val / max(1, epoch_steps_val),
			}
			if lr_scheduler is not None:
				wandb_log["lr"] = lr_scheduler.get_last_lr()[0]
			for cls_idx, cls in enumerate(features):
				wandb_log[f"total_mlp_{cls}"] = float(total_mlp_val[cls_idx].item()) / denom
				wandb_log[f"total_mlr_{cls}"] = float(total_mlr_val[cls_idx].item()) / denom
			for name, param in model.named_parameters():
				if param.grad is not None and param.requires_grad:
					wandb_log[f"{name}_grad_norm"] = param.grad.norm().detach().item()
			_wandb().log(wandb_log)
		optimizer.zero_grad(set_to_none=True)

	for epoch in range(num_epochs):
		model.train()
		total_loss = torch.zeros((), dtype=torch.float32, device=device)
		total_mlp = torch.zeros(len(features), dtype=torch.float32, device=device)
		total_mlr = torch.zeros(len(features), dtype=torch.float32, device=device)
		genic_steps = 0
		epoch_steps = 0
		last_step = 0
		last_step_loss = torch.zeros((), dtype=torch.float32, device=device)

		for step, batch in enumerate(tqdm(train_dl, miniters=10, disable=not is_main)):
			ii, am, lab, weights, _sample_name = _unpack_segment_batch(batch, num_seg_classes=num_seg_classes)
			ii = ii.to(device)
			am_dev = am.to(device) if am is not None else None
			lab = lab.to(device)
			weights_dev = None if unit_weight else (weights.to(device) if weights is not None else None)

			outputs = model(ii, segLabels=lab, segWeights=weights_dev, attention_mask=am_dev)

			if torch.sum(lab[:, :, 0]) > 0:
				genic_steps += 1
				mlp, mlr = _multilabel_precision_recall(outputs.segmentation_logits, lab, num_seg_classes, mask=am_dev)
				total_mlp += torch.tensor(mlp, dtype=torch.float32, device=device)
				total_mlr += torch.tensor(mlr, dtype=torch.float32, device=device)

			step_loss = outputs.segmentation_loss.detach().float()
			total_loss += step_loss
			last_step = step
			last_step_loss = step_loss
			epoch_steps += 1
			micro_done += 1
			pending_micro += 1
			accelerator.backward(outputs.segmentation_loss / accumulation_steps)

			if pending_micro >= accumulation_steps:
				_flush_optimizer_step(
					epoch, step, step_loss, total_loss, epoch_steps,
					genic_steps, total_mlp, total_mlr, pending_micro,
				)
				pending_micro = 0

			if step % 5000 == 0 and step != 0:
				barrier()
				if is_main:
					print(f"Epoch {epoch}, Step {step}, Loss {float(step_loss.item())}", file=sys.stderr)
					_save_model_atomic(
						accelerator.unwrap_model(model),
						os.path.join(checkpoint_path, "latest_step", "model.safetensors"),
					)
				barrier()

			del outputs
			if torch.cuda.is_available():
				torch.cuda.empty_cache()

		if pending_micro > 0:
			_flush_optimizer_step(
				epoch, last_step, last_step_loss, total_loss, epoch_steps,
				genic_steps, total_mlp, total_mlr, pending_micro,
			)
			pending_micro = 0

		train_loss_sum = accelerator.reduce(total_loss, reduction="sum")
		train_steps_sum = accelerator.reduce(
			torch.tensor(float(epoch_steps), dtype=torch.float32, device=device), reduction="sum"
		)
		train_epoch_loss = train_loss_sum / train_steps_sum.clamp_min(1.0)
		train_ppl = torch.exp(train_epoch_loss)

		if eval:
			model.eval()
			eval_mlp = torch.zeros(len(features), dtype=torch.float32, device=device)
			eval_mlr = torch.zeros(len(features), dtype=torch.float32, device=device)
			eval_genic_steps = 0
			eval_loss = torch.zeros((), dtype=torch.float32, device=device)
			eval_steps = 0
			for batch in tqdm(eval_dl, miniters=10, disable=not is_main):
				ii, am, lab, weights, _sample_name = _unpack_segment_batch(batch, num_seg_classes=num_seg_classes)
				ii = ii.to(device)
				am_dev = am.to(device) if am is not None else None
				lab = lab.to(device)
				weights_dev = None if unit_weight else (weights.to(device) if weights is not None else None)
				with torch.no_grad():
					outputs = model(ii, segLabels=lab, segWeights=weights_dev, attention_mask=am_dev)

				if torch.sum(lab[:, :, 0]) > 0:
					eval_genic_steps += 1
					mlp, mlr = _multilabel_precision_recall(outputs.segmentation_logits, lab, num_seg_classes, mask=am_dev)
					eval_mlp += torch.tensor(mlp, dtype=torch.float32, device=device)
					eval_mlr += torch.tensor(mlr, dtype=torch.float32, device=device)

				eval_loss += outputs.segmentation_loss.detach().float()
				eval_steps += 1

			eval_loss_sum = accelerator.reduce(eval_loss, reduction="sum")
			eval_steps_sum = accelerator.reduce(
				torch.tensor(float(eval_steps), dtype=torch.float32, device=device), reduction="sum"
			)
			eval_epoch_loss = eval_loss_sum / eval_steps_sum.clamp_min(1.0)
			eval_ppl = torch.exp(eval_epoch_loss)
			eval_genic_sum = accelerator.reduce(
				torch.tensor(float(eval_genic_steps), dtype=torch.float32, device=device), reduction="sum"
			)
			eval_mlp_sum = accelerator.reduce(eval_mlp, reduction="sum")
			eval_mlr_sum = accelerator.reduce(eval_mlr, reduction="sum")
			if is_main:
				print(f"{epoch=}: {train_ppl=}, {train_epoch_loss=}, {eval_ppl=}, {eval_epoch_loss=}", file=sys.stderr)
				if log_wandb:
					denom = float(eval_genic_sum.clamp_min(1.0).item())
					wandb_log = {
						"epoch_train_ppl": train_ppl,
						"epoch_train_loss": train_epoch_loss,
						"epoch_eval_ppl": eval_ppl,
						"epoch_eval_loss": eval_epoch_loss,
					}
					for cls_idx, cls in enumerate(features):
						wandb_log[f"eval_total_mlp_{cls}"] = float(eval_mlp_sum[cls_idx].item()) / denom
						wandb_log[f"eval_total_mlr_{cls}"] = float(eval_mlr_sum[cls_idx].item()) / denom
					_wandb().log(wandb_log)
		else:
			if is_main:
				print(f"Epoch {epoch=}: {train_ppl=}, {train_epoch_loss=}", file=sys.stderr)

		current_score = float((eval_epoch_loss if eval else train_epoch_loss).item())
		if best_eval_score is None or current_score < best_eval_score:
			best_eval_score = current_score
			barrier()
			if is_main:
				_save_model_atomic(
					accelerator.unwrap_model(model),
					os.path.join(checkpoint_path, "model.safetensors"),
				)
				print(f"New best model saved with loss={current_score:.6f}", file=sys.stderr)
			barrier()

		if torch.cuda.is_available():
			torch.cuda.empty_cache()
		gc.collect()

	barrier()
	if log_wandb and is_main:
		_wandb().finish()


def parse_args(argv=None) -> argparse.Namespace:
	"""Parse CLI arguments with C2 14-class segmentation defaults."""
	parser = argparse.ArgumentParser(description="Train HyenaDNA segmentation head (C2 14-class contract)")
	parser.add_argument("--db", type=str, default="Segmentation_9Genomes_preprocessed_scodons.db")
	parser.add_argument("--num-seg-classes", type=int, default=DEFAULT_NUM_SEG_CLASSES,
						help="Number of segmentation output classes (default: 14 from gsf_contract.SEG_CLASSES)")
	parser.add_argument("--checkpoint-path", type=str, default="checkpoints_HyenaSegment/")
	parser.add_argument("--output-dir", type=str, default="saved_models_Hyena/")
	parser.add_argument("--safetensors-model", type=str, default=None)
	parser.add_argument("--encoder-model", type=str, default="LongSafari/hyenadna-large-1m-seqlen-hf")
	parser.add_argument("--lr", type=float, default=5e-5)
	parser.add_argument("--num-epochs", type=int, default=20)
	parser.add_argument("--batch-size", type=int, default=1)
	parser.add_argument("--accumulation-steps", type=int, default=96)
	parser.add_argument("--max-grad-norm", type=float, default=1.0)
	parser.add_argument("--seed", type=int, default=123)
	parser.add_argument("--notes", type=str, default="Training with Hyena")
	parser.add_argument("--no-freeze-encoder", dest="freeze_encoder", action="store_false", default=True,
						help="Unfreeze encoder parameters (required if --safetensors-model is omitted)")
	parser.add_argument("--unit-weight", action="store_true",
						help="Ablation: ignore sample/evidence weights and use unit weights (W = 1) on valid tokens")
	parser.add_argument("--no-wandb", action="store_true")
	parser.add_argument("--no-eval", action="store_true")
	parser.add_argument("--no-schedule-lr", action="store_true")
	return parser.parse_args(argv)


if __name__ == "__main__":
	args = parse_args()
	torch.manual_seed(args.seed)

	metadata = fetch_segment_metadata(args.db)
	train_rns, eval_rns, _ = build_contig_block_split(metadata, seed=args.seed)
	if not train_rns:
		raise ValueError(f"no training windows remain after upfront filtering in {args.db}")
	if not args.no_eval and not eval_rns:
		raise ValueError(f"no eval windows remain after contig/block splitting in {args.db}")

	ds = preprocessedSegmentationDatasetHyena(
		args.db,
		encoder_model=args.encoder_model,
		num_classes=args.num_seg_classes,
	)
	train_data = torch.utils.data.Subset(ds, [rn - 1 for rn in train_rns])
	eval_data = torch.utils.data.Subset(ds, [rn - 1 for rn in eval_rns])

	trainTransgenicFCGAccelerate(
		train_data,
		eval_data,
		lr=args.lr,
		num_epochs=args.num_epochs,
		schedule_lr=not args.no_schedule_lr,
		eval=not args.no_eval,
		batch_size=args.batch_size,
		max_grad_norm=args.max_grad_norm,
		checkpoint_path=args.checkpoint_path,
		safetensors_model=args.safetensors_model,
		output_dir=args.output_dir,
		accumulation_steps=args.accumulation_steps,
		notes=args.notes,
		encoder_model=args.encoder_model,
		unlink=False,
		log_wandb=not args.no_wandb,
		num_seg_classes=args.num_seg_classes,
		freeze_encoder=args.freeze_encoder,
		unit_weight=args.unit_weight,
		seed=args.seed,
	)
