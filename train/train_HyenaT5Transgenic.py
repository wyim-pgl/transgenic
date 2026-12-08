#!/usr/bin/env python
import torch, os, wandb, gc, sys
from tqdm import tqdm
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_
from transformers import get_linear_schedule_with_warmup
from safetensors.torch import save_model

from ..datasets.datasets import isoformData, isoformDataHyena, makeDataLoader, hyena_collate_fn
from ..models.tokenization_transgenic import GFFTokenizer
from ..models.modeling_HeynaTransgenic import transgenicForConditionalGenerationT5
from ..models.configuration_transgenic import HyenaTransgenicT5Config

os.environ['HF_HOME'] = './HFmodels'

def linear_decay(step, total_steps, start_value=0.5, end_value=0.0):
	if step >= total_steps:
		return end_value 
	
	decay_rate = (start_value - end_value) / total_steps
	return start_value - (decay_rate * step)

def trainTransgenicFCGAccelerate(
	train_ds:isoformData, 
	eval_ds:isoformData, 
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
	num_workers=4,
	model=None):

	if not os.path.exists(checkpoint_path):
		os.makedirs(checkpoint_path)
	if not os.path.exists(output_dir):
		os.makedirs(output_dir)

	# start a new wandb run to track this script
	if log_wandb:
		wandb.init(
			# set the wandb project where this run will be logged
			project="transgenic",

			# track hyperparameters and run metadata
			config={
			"learning_rate": lr,
			"schedule_lr": schedule_lr,
			"architecture": "Hyena",
			"dataset": "9G_6144nt",
			"epochs": num_epochs,
			"max_grad_norm": max_grad_norm,
			"accumulation_steps": accumulation_steps,
			"Optimizer": "AdamW",
			"Checkpoints":checkpoint_path,
			"Outputs":output_dir,
			"Notes":notes
			}
		)

	print(f"Training transgenic with Hyena. {checkpoint_path=} {output_dir=} {safetensors_model=}", file=sys.stderr)

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	print(f"Using: {device}", file=sys.stderr)
	
	# Set up DataLoaders
	torch.manual_seed(123)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(123)
	train_ds = makeDataLoader(train_ds, shuffle=True, batch_size=batch_size, pin_memory=torch.cuda.is_available(), num_workers=num_workers, collate_fn=hyena_collate_fn)
	eval_ds = makeDataLoader(eval_ds, shuffle=True, batch_size=batch_size, pin_memory=torch.cuda.is_available(), num_workers=num_workers, collate_fn=hyena_collate_fn)
	
	#model = getModel(None, safetensors_model=safetensors_model, device="cpu", mode="train")
	decoder_checkpoint = None
	segment_checkpoint = None

	if model is None:
		config = HyenaTransgenicT5Config()
		model = transgenicForConditionalGenerationT5(config)

	#tensors = {}
	#with safe_open(decoder_checkpoint, framework="pt", device="cpu") as f:
	#	for k in f.keys():
	#		tensors[k] = f.get_tensor(k)
	#tensors["transgenic.decoder_embed_tokens.weight"] = tensors["lm_head.weight"]
	#tensors["transgenic.decoder.embed_tokens.weight"] = tensors["transgenic.decoder_embed_tokens.weight"]

	#model.load_state_dict(tensors, strict=False)

	model.to(device)
	model.train()

	# Setup the optimizer
	optimizer = optim.AdamW(model.parameters(), lr=lr)
	optimizer.zero_grad(set_to_none=True)
	
	# Create the learning rate scheduler
	t_total = max(1, (len(train_ds) // max(1, accumulation_steps)) * num_epochs)
	lr_scheduler = None
	if schedule_lr:
		lr_scheduler = get_linear_schedule_with_warmup(
			optimizer=optimizer,
			num_warmup_steps=int(t_total * 0.05),
			num_training_steps=t_total,
		)
	
	# Training loop
	best_eval_score = None
	for epoch in range(num_epochs):
		total_loss = torch.zeros((), dtype=torch.float32, device=device)
		epoch_steps = 0
		pending_micro = 0
		for step, batch in enumerate(tqdm(train_ds, miniters=10, disable=False)):
			if batch[3] and 'Zm' in batch[3][0]:
				continue

			ii, am, lab = batch[0].to(device), batch[1].to(device), batch[2].to(device)
			dii = None
			outputs = None
			try:
				outputs = model(input_ids=ii, attention_mask=am, decoder_input_ids=dii, labels=lab, return_dict=True)
				step_loss = outputs.loss.detach().float()
				scaled_loss = outputs.loss / max(1, accumulation_steps)
				scaled_loss.backward()
			except Exception as exc:
				batch_id = batch[3] if len(batch) > 3 else "<unknown>"
				print(f"Error in batch {batch_id}: {exc}", file=sys.stderr)
				optimizer.zero_grad(set_to_none=True)
				model.zero_grad(set_to_none=True)
				pending_micro = 0
				outputs = None
				if torch.cuda.is_available():
					torch.cuda.empty_cache()
				continue

			total_loss += step_loss
			epoch_steps += 1
			pending_micro += 1

			if pending_micro >= max(1, accumulation_steps):
				clip_grad_norm_(model.parameters(), max_grad_norm)
				optimizer.step()
				if lr_scheduler is not None:
					lr_scheduler.step()
				# log metrics to wandb
				if log_wandb:
					wandb_log = {"epoch": epoch, "step": step, "loss": step_loss, "mean_loss": total_loss / max(1, epoch_steps)}
					if lr_scheduler is not None:
						wandb_log["lr"] = lr_scheduler.get_last_lr()[0]
					for name, param in model.named_parameters():
						if param.grad is not None and param.requires_grad:
							grad_norm = param.grad.norm().detach().item()
							wandb_log[f"{name}_grad_norm"] = grad_norm
					wandb.log(wandb_log)
				optimizer.zero_grad(set_to_none=True)
				pending_micro = 0
			
			if (step % 5000 == 0) & (step != 0):
				print(f"Epoch {epoch}, Step {step}, Loss {step_loss}", file=sys.stderr)
				save_model(model, f"{checkpoint_path}/model.safetensors")
			del outputs
			if torch.cuda.is_available():
				torch.cuda.empty_cache()
			
		if pending_micro > 0:
			optimizer.zero_grad(set_to_none=True)
			pending_micro = 0

		train_epoch_loss = total_loss / max(1, epoch_steps)
		train_ppl = torch.exp(train_epoch_loss)

		if eval:
			eval_loss = torch.zeros((), dtype=torch.float32, device=device)
			eval_steps = 0
			for batch in tqdm(eval_ds, miniters=10, disable=False):
				with torch.no_grad():
					outputs = model(input_ids=batch[0].to(device), attention_mask=batch[1].to(device), labels=batch[2].to(device), return_dict=True)
				eval_loss += outputs.loss.detach().float()
				eval_steps += 1

			eval_epoch_loss = eval_loss / max(1, eval_steps)
			eval_ppl = torch.exp(eval_epoch_loss)
			print(f"{epoch=}: {train_ppl=}, {train_epoch_loss=}, {eval_ppl=}, {eval_epoch_loss=}", file=sys.stderr)
			if log_wandb:
				wandb_log = {"epoch_train_ppl":train_ppl, "epoch_train_loss":train_epoch_loss, "epoch_eval_ppl":eval_ppl, "epoch_eval_loss":eval_epoch_loss}
				wandb.log(wandb_log)
		else:
			print(f"Epoch {epoch=}: {train_ppl=}, {train_epoch_loss=}", file=sys.stderr)
		
		if eval:
			if best_eval_score is None or eval_epoch_loss < best_eval_score:
				best_eval_score = eval_ppl
				os.makedirs(checkpoint_path, exist_ok=True)
				save_model(model, f"{checkpoint_path}/model.safetensors")
				print(f"New best model saved with {eval_epoch_loss=}", file=sys.stderr)
		else:
			if best_eval_score is None or train_epoch_loss < best_eval_score:
				best_eval_score = train_ppl
				os.makedirs(checkpoint_path, exist_ok=True)
				save_model(model, f"{checkpoint_path}/model.safetensors")
				print(f"New best model saved with {train_epoch_loss=}", file=sys.stderr)
		
		if torch.cuda.is_available():
			torch.cuda.empty_cache()
		gc.collect()
		total_loss = 0
		train_epoch_loss = 0
		train_ppl = 0
	
	if log_wandb:
		wandb.finish()


if __name__ == '__main__':
	torch.manual_seed(123)

	db="Generation_10G_static6144_addExtra200_addRCIsoOnly_clean.db"
	dt = GFFTokenizer()
	ds = isoformDataHyena(db, dt, mode="training", encoder_model="LongSafari/hyenadna-large-1m-seqlen-hf", global_attention=False)
	train_data, eval_data, test_data = torch.utils.data.random_split(ds, [339817, 45309,67964])

	trainTransgenicFCGAccelerate(
		train_data, 
		eval_data, 
		lr=1e-4, 
		num_epochs=20, 
		schedule_lr=True, 
		eval=True, 
		batch_size=1, 
		accumulation_steps=32,
		checkpoint_path="checkpoints_T5Hyena/", 
		safetensors_model=None,
		output_dir="saved_models_T5Hyena/",
		max_grad_norm=1,
		notes="Training with T5 and Hyena",
		encoder_model="LongSafari/hyenadna-large-1m-seqlen-hf",
		unlink = False,
		log_wandb=True
	)