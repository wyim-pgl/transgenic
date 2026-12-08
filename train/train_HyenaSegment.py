#!/usr/bin/env python
"""Train the HyenaDNA segmentation head (C2 14-class contract / legacy compat).

Supports the 14 nucleotide-level segmentation classes defined in
``transgenic.utils.gsf_contract.SEG_CLASSES`` as well as optional per-cell
sample weights (e.g., from C2 evidence-weighted labels or 8-tuple batches).
"""
import argparse
import gc
import os
import sys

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
) -> torch.Tensor:
	"""Compute per-cell weighted multi-label BCE loss across all segmentation classes.

	Args:
		logits: Predicted logits of shape ``(B, L, C)``.
		targets: Float/binary targets of shape ``(B, L, C)``.
		weights: Optional non-negative per-cell weights of shape ``(B, L, C)``.
			When ``None``, all cells receive unit weight (equivalent to ``bce.mean()``).
			Cells with weight ``0.0`` are masked out (neutral/unlabelled).
	"""
	if logits.shape != targets.shape:
		raise ValueError(f"logits shape {tuple(logits.shape)} != targets shape {tuple(targets.shape)}")
	targets_f = targets.to(device=logits.device, dtype=logits.dtype)
	bce = F.binary_cross_entropy_with_logits(logits, targets_f, reduction="none")
	if weights is None:
		return bce.mean()
	if weights.shape != targets.shape:
		raise ValueError(f"weights shape {tuple(weights.shape)} != targets shape {tuple(targets.shape)}")
	w = weights.to(device=logits.device, dtype=logits.dtype)
	if torch.any(w < 0):
		raise ValueError("segmentation sample weights must be non-negative")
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
		*args,
		**kwargs,
	) -> HyenaModelOutput:
		enc_out = self.encoder(input_ids, *args, **kwargs)
		hidden = enc_out.last_hidden_state
		enc_logits = getattr(enc_out, "segmentation_logits", None)
		if enc_logits is not None and enc_logits.shape[-1] == self.num_seg_classes:
			seg_logits = enc_logits
		else:
			seg_logits = self.segmentation_head(hidden)
		seg_loss = (
			compute_weighted_segmentation_loss(seg_logits, segLabels, weights=segWeights)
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
) -> tuple[list[float], list[float]]:
	"""Compute per-class multilabel precision and recall across ``(B, L)``."""
	probs = torch.sigmoid(logits.detach().float())
	preds = (probs >= threshold).reshape(-1, num_classes)
	gold = (targets.detach() > 0.5).reshape(-1, num_classes)
	tp = (preds & gold).sum(dim=0).float()
	pred_pos = preds.sum(dim=0).float()
	true_pos = gold.sum(dim=0).float()
	precision = torch.where(pred_pos > 0, tp / pred_pos.clamp_min(1.0), torch.zeros_like(tp))
	recall = torch.where(true_pos > 0, tp / true_pos.clamp_min(1.0), torch.zeros_like(tp))
	return precision.tolist(), recall.tolist()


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
):
	"""Train the Hyena segmentation head over ``num_seg_classes`` (default 14) classes."""
	from accelerate import Accelerator

	features = resolve_seg_classes(num_seg_classes, seg_classes)
	os.makedirs(checkpoint_path, exist_ok=True)
	os.makedirs(output_dir, exist_ok=True)

	if log_wandb:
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
				"Optimizer": "AdamW",
				"Checkpoints": checkpoint_path,
				"Outputs": output_dir,
				"Notes": notes,
			},
		)

	print(
		f"Training transgenic segmentation with Hyena ({num_seg_classes} classes). "
		f"{checkpoint_path=} {output_dir=} {safetensors_model=}",
		file=sys.stderr,
	)

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	print(f"Using: {device}", file=sys.stderr)

	# Set up DataLoaders
	torch.manual_seed(678)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(678)
	train_dl = makeDataLoader(
		train_ds, shuffle=True, batch_size=batch_size, pin_memory=torch.cuda.is_available(),
		num_workers=4, collate_fn=hyena_segment_collate_fn,
	)
	eval_dl = makeDataLoader(
		eval_ds, shuffle=True, batch_size=batch_size, pin_memory=torch.cuda.is_available(),
		num_workers=4, collate_fn=hyena_segment_collate_fn,
	)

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
	if freeze_encoder:
		for param in model.encoder.parameters():
			param.requires_grad = False
	for param in model.segmentation_head.parameters():
		param.requires_grad = True

	trainable_params = [p for p in model.parameters() if p.requires_grad]
	optimizer = optim.AdamW(trainable_params, lr=lr)
	optimizer.zero_grad(set_to_none=True)

	t_total = max(1, (len(train_dl) // max(1, accumulation_steps)) * num_epochs)
	lr_scheduler = None
	if schedule_lr:
		lr_scheduler = get_linear_schedule_with_warmup(
			optimizer=optimizer,
			num_warmup_steps=int(0.05 * t_total),
			num_training_steps=t_total,
		)

	accelerator = Accelerator()
	if lr_scheduler is not None:
		model, optimizer, train_dl, eval_dl, lr_scheduler = accelerator.prepare(
			model, optimizer, train_dl, eval_dl, lr_scheduler
		)
	else:
		model, optimizer, train_dl, eval_dl = accelerator.prepare(
			model, optimizer, train_dl, eval_dl
		)

	best_eval_score = None
	for epoch in range(num_epochs):
		total_loss = torch.zeros((), dtype=torch.float32, device=accelerator.device)
		total_mlp = {cls: 0.0 for cls in features}
		total_mlr = {cls: 0.0 for cls in features}
		genic_steps = 0
		epoch_steps = 0

		for step, batch in enumerate(tqdm(train_dl, miniters=10, disable=False)):
			ii, am, lab, weights, sample_name = _unpack_segment_batch(batch, num_seg_classes=num_seg_classes)
			if sample_name is not None and "Zm" in str(sample_name):
				continue

			ii = ii.to(accelerator.device)
			lab = lab.to(accelerator.device)
			weights_dev = weights.to(accelerator.device) if weights is not None else None

			outputs = model(ii, segLabels=lab, segWeights=weights_dev)

			if torch.sum(lab[:, :, 0]) > 0:
				genic_steps += 1
				mlp, mlr = _multilabel_precision_recall(outputs.segmentation_logits, lab, num_seg_classes)
				for cls, p_val, r_val in zip(features, mlp, mlr):
					total_mlp[cls] += p_val
					total_mlr[cls] += r_val

			step_loss = outputs.segmentation_loss.detach().float()
			total_loss += step_loss
			epoch_steps += 1
			accelerator.backward(outputs.segmentation_loss / accumulation_steps)

			if (step + 1) % accumulation_steps == 0:
				clip_grad_norm_(model.parameters(), max_grad_norm)
				optimizer.step()
				if lr_scheduler is not None:
					lr_scheduler.step()
				if log_wandb:
					denom = max(1, genic_steps)
					wandb_log = {
						"epoch": epoch,
						"step": step,
						"loss": step_loss,
						"mean_loss": total_loss / max(1, epoch_steps),
					}
					if lr_scheduler is not None:
						wandb_log["lr"] = lr_scheduler.get_last_lr()[0]
					for cls in features:
						wandb_log[f"total_mlp_{cls}"] = total_mlp[cls] / denom
						wandb_log[f"total_mlr_{cls}"] = total_mlr[cls] / denom
					for name, param in model.named_parameters():
						if param.grad is not None and param.requires_grad:
							wandb_log[f"{name}_grad_norm"] = param.grad.norm().detach().item()
					_wandb().log(wandb_log)
				optimizer.zero_grad(set_to_none=True)

			if step % 5000 == 0 and step != 0:
				print(f"Epoch {epoch}, Step {step}, Loss {float(step_loss.item())}", file=sys.stderr)
				save_model(accelerator.unwrap_model(model), f"{checkpoint_path}/model.safetensors")
			del outputs
			if torch.cuda.is_available():
				torch.cuda.empty_cache()

		train_epoch_loss = total_loss / max(1, epoch_steps)
		train_ppl = torch.exp(train_epoch_loss)

		if eval:
			eval_mlp = {cls: 0.0 for cls in features}
			eval_mlr = {cls: 0.0 for cls in features}
			eval_genic_steps = 0
			eval_loss = torch.zeros((), dtype=torch.float32, device=accelerator.device)
			eval_steps = 0
			for batch in tqdm(eval_dl, miniters=10, disable=False):
				ii, _am, lab, weights, _sample_name = _unpack_segment_batch(batch, num_seg_classes=num_seg_classes)
				ii = ii.to(accelerator.device)
				lab = lab.to(accelerator.device)
				weights_dev = weights.to(accelerator.device) if weights is not None else None
				with torch.no_grad():
					outputs = model(ii, segLabels=lab, segWeights=weights_dev)

				if torch.sum(lab[:, :, 0]) > 0:
					eval_genic_steps += 1
					mlp, mlr = _multilabel_precision_recall(outputs.segmentation_logits, lab, num_seg_classes)
					for cls, p_val, r_val in zip(features, mlp, mlr):
						eval_mlp[cls] += p_val
						eval_mlr[cls] += r_val

				eval_loss += outputs.segmentation_loss.detach().float()
				eval_steps += 1
			eval_epoch_loss = eval_loss / max(1, eval_steps)
			eval_ppl = torch.exp(eval_epoch_loss)
			print(f"{epoch=}: {train_ppl=}, {train_epoch_loss=}, {eval_ppl=}, {eval_epoch_loss=}", file=sys.stderr)
			if log_wandb:
				denom = max(1, eval_genic_steps)
				wandb_log = {
					"epoch_train_ppl": train_ppl,
					"epoch_train_loss": train_epoch_loss,
					"epoch_eval_ppl": eval_ppl,
					"epoch_eval_loss": eval_epoch_loss,
				}
				for cls in features:
					wandb_log[f"eval_total_mlp_{cls}"] = eval_mlp[cls] / denom
					wandb_log[f"eval_total_mlr_{cls}"] = eval_mlr[cls] / denom
				_wandb().log(wandb_log)
		else:
			print(f"Epoch {epoch=}: {train_ppl=}, {train_epoch_loss=}", file=sys.stderr)

		current_score = float((eval_epoch_loss if eval else train_epoch_loss).item())
		if best_eval_score is None or current_score < best_eval_score:
			best_eval_score = current_score
			save_model(accelerator.unwrap_model(model), f"{checkpoint_path}/model.safetensors")
			print(f"New best model saved with loss={current_score:.6f}", file=sys.stderr)

		if torch.cuda.is_available():
			torch.cuda.empty_cache()
		gc.collect()

	if log_wandb:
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
	parser.add_argument("--no-wandb", action="store_true")
	parser.add_argument("--no-eval", action="store_true")
	parser.add_argument("--no-schedule-lr", action="store_true")
	return parser.parse_args(argv)


if __name__ == "__main__":
	args = parse_args()
	torch.manual_seed(args.seed)

	dt = GFFTokenizer()
	ds = preprocessedSegmentationDatasetHyena(
		args.db,
		encoder_model=args.encoder_model,
		num_classes=args.num_seg_classes,
	)
	n_total = len(ds)
	n_train = int(n_total * 0.75)
	n_eval = int(n_total * 0.10)
	n_test = n_total - n_train - n_eval
	train_data, eval_data, _ = torch.utils.data.random_split(ds, [n_train, n_eval, n_test])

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
	)
