"""
Nucleotide Transformer (NT) variant of the TransGenic model for genome annotation.

This module implements a sequence-to-sequence architecture that uses a pre-trained
Nucleotide Transformer (NT) / ESM model as the DNA encoder and either a Longformer
(LED) or T5 decoder to generate GFF-format gene annotations from raw nucleotide
sequences.

Key architectural differences from the HyenaDNA variant (modeling_transgenic.py):
  - Encoder: Uses ESM / Nucleotide Transformer instead of HyenaDNA for DNA encoding.
    The NT model has a fixed 1024-token context window, so long sequences are split
    into 1024-token segments and processed independently before being reassembled.
  - Dimension projection: A learned Linear layer (hidden_mapping) projects the NT
    hidden dimension to 768 to match the Longformer decoder's expected input size.
  - Optional segmentation: An optional U-Net head (from InstaDeep's SegmentNT)
    predicts per-nucleotide genomic features (exon, intron, splice sites, etc.).
  - FiLM conditioning: A Feature-wise Linear Modulation layer can condition the
    encoder output on the segmentation probabilities (currently commented out but
    kept for future experimentation).
  - T5 decoder variant: In addition to the LED-based decoder, a T5-based decoder
    variant is provided for comparison experiments.

Module structure:
  - Helper function: shift_tokens_right
  - Positional embedding: LEDLearnedPositionalEmbedding
  - FiLM layer: FiLMLayer
  - Output dataclasses: LEDSeq2SeqLMOutput, LEDSeq2SeqModelOutput
  - Numerical embedding: NumberMaskEmbedTokens
  - NT encoder wrapper: segmented_sequence_embeddings
  - LED-based model: transgenicModel / transgenicForConditionalGeneration
  - T5-based model: transgenicModelT5 / transgenicForConditionalGenerationT5
  - RLHF wrapper: TransgenicWithValueHead
  - Loss functions: HausdorffDistanceLoss, BoundaryLoss, numeric_token_loss, HybridLoss
"""

import sys, re, os, json
from typing import List, Optional, Tuple, Union
import torch
import torch.nn as nn
from transformers import AutoModelForMaskedLM, AutoConfig, PreTrainedTokenizer, PreTrainedModel, AutoModel
from transformers import LEDForConditionalGeneration, T5ForConditionalGeneration, T5Config, EsmForMaskedLM
from transformers.modeling_outputs import ModelOutput
from dataclasses import dataclass
from configuration_transgenic import NTTransgenicConfig
from trl import AutoModelForSeq2SeqLMWithValueHead

# =============================================================================
# Helper Functions
# =============================================================================

def shift_tokens_right(input_ids: torch.Tensor, pad_token_id: int, decoder_start_token_id: int):
	"""
	Shift input ids one token to the right for teacher-forced decoder input.

	During training, the decoder receives the target sequence shifted right by one
	position so that each decoder time-step predicts the next token. The first
	position is filled with ``decoder_start_token_id`` (typically <s> or <pad>),
	and any -100 ignore-index values (used by HuggingFace to mask loss) are
	replaced with ``pad_token_id`` so they form valid embedding lookups.

	Args:
		input_ids: Target token IDs of shape (batch_size, seq_len).
		pad_token_id: Token ID used for padding.
		decoder_start_token_id: Token ID inserted at position 0 to start decoding.

	Returns:
		shifted_input_ids: Right-shifted version of input_ids, same shape.
	"""
	shifted_input_ids = input_ids.new_zeros(input_ids.shape)
	shifted_input_ids[:, 1:] = input_ids[:, :-1].clone()
	shifted_input_ids[:, 0] = decoder_start_token_id

	if pad_token_id is None:
		raise ValueError("config.pad_token_id has to be defined.")
	# replace possible -100 values in labels by `pad_token_id`
	shifted_input_ids.masked_fill_(shifted_input_ids == -100, pad_token_id)

	return shifted_input_ids

# =============================================================================
# Positional Embedding (from LED / Longformer)
# =============================================================================

# Copied from transformers.models.led.modeling_led.py
class LEDLearnedPositionalEmbedding(nn.Embedding):
	"""
	Learned positional embeddings up to a fixed maximum sequence length.

	Unlike sinusoidal positional encodings, these embeddings are fully learned
	parameters. This is the standard positional embedding used by the LED
	(Longformer Encoder-Decoder) model. It is used here for the decoder side
	of the TransGenic architecture.
	"""

	def __init__(self, num_embeddings: int, embedding_dim: int):
		"""Initialize learned positional embeddings for the LED decoder.

		Args:
			num_embeddings: Maximum number of positions (i.e., max sequence length).
			embedding_dim: Dimension of each positional embedding vector.
		"""
		super().__init__(num_embeddings, embedding_dim)

	def forward(self, input_ids_shape: torch.Size, past_key_values_length: int = 0):
		"""`input_ids_shape` is expected to be [bsz x seqlen]."""
		bsz, seq_len = input_ids_shape[:2]
		# Create position indices starting from past_key_values_length to support
		# incremental decoding (where earlier positions are cached)
		positions = torch.arange(
			past_key_values_length, past_key_values_length + seq_len, dtype=torch.long, device=self.weight.device
		)
		return super().forward(positions)

# =============================================================================
# Feature-wise Linear Modulation (FiLM) Layer
# =============================================================================

class FiLMLayer(nn.Module):
	"""
	Feature-wise Linear Modulation (FiLM) layer for conditioning encoder output
	on segmentation probabilities.

	FiLM modulates feature maps by applying a learned affine transformation
	(scale gamma and shift beta) that is conditioned on an auxiliary input --
	in this case, the per-nucleotide segmentation class probabilities. This
	allows the decoder to be informed about predicted genomic feature boundaries
	(exons, introns, splice sites) before generating the GFF annotation text.

	The conditioning signal (segmentation probabilities) is passed through a
	small MLP that outputs gamma and beta vectors of the same dimension as the
	encoder output. The modulated output is: gamma * encoder_output + beta.

	Args:
		num_labels: Number of segmentation classes (input dimension for the
			conditioning signal). Default 2 for binary splice-site labels.
		hidden_dim: Hidden dimension of the conditioning MLP. Default 512.
		output_dim: Dimension of the encoder output to modulate. Default 768
			(matching the Longformer decoder hidden size).

	Note:
		This layer is currently not active in the forward pass (the FiLM
		application is commented out in segmented_sequence_embeddings) but is
		retained for future experimentation.
	"""

	def __init__(self, num_labels=2, hidden_dim=512, output_dim=768):
		"""Initialize the FiLM conditioning layer.

		Builds a two-layer MLP that maps segmentation class probabilities to
		gamma (scale) and beta (shift) vectors for affine modulation.

		Args:
			num_labels: Number of segmentation classes (input dimension).
			hidden_dim: Hidden dimension of the conditioning MLP.
			output_dim: Dimension of the encoder output to modulate (must
				match the decoder hidden size).
		"""
		super(FiLMLayer, self).__init__()
		# MLP that maps segmentation probabilities to gamma and beta vectors.
		# Output is 2x output_dim because it is split into gamma and beta.
		self.mlp = nn.Sequential(
			nn.Linear(num_labels, hidden_dim),
			nn.ReLU(),
			nn.Dropout(0.2),
			nn.Linear(hidden_dim, output_dim * 2)  # For gamma and beta
		)
		self.dropout = nn.Dropout(0.2)

	def forward(self, probabilities, encoder_output):
		"""
		Apply feature-wise linear modulation to the encoder output.

		Args:
			probabilities: Segmentation class probabilities of shape
				(batch, seq_len, num_labels).
			encoder_output: Encoder hidden states of shape
				(batch, seq_len, output_dim).

		Returns:
			Modulated encoder output of the same shape as encoder_output.
		"""
		# probabilities: (n, t, m) -> (batch, seqlen, classes)
		n, t, m = probabilities.size()
		out = self.mlp(probabilities.view(-1, m))  # Flatten to (n*t, m)
		out = out.view(encoder_output.shape[0], encoder_output.shape[1], -1)  # Reshape to match encoder_output
		gamma, beta = out.chunk(2, dim=-1)  # Split into gamma and beta
		# Apply affine transformation: scale by gamma and shift by beta
		return self.dropout(gamma) * encoder_output + self.dropout(beta)

# =============================================================================
# Custom Output Dataclasses
# =============================================================================
# These extend the standard HuggingFace ModelOutput dataclasses with an
# additional `segmentation_logits` field to carry U-Net segmentation predictions
# alongside the standard seq2seq outputs through the model pipeline.

# Copied from transformers.models.led.modeling_led.py, extended with segmentation_logits
@dataclass
class LEDSeq2SeqLMOutput(ModelOutput):
	"""
	Output dataclass for TransGenic conditional generation models (LM head variant).

	Extends the standard LED seq2seq LM output with a ``segmentation_logits``
	field that carries the per-nucleotide genomic feature predictions from the
	optional U-Net segmentation head.

	Args:
		loss (`torch.FloatTensor` of shape `(1,)`, *optional*, returned when `labels` is provided):
			Language modeling loss.
		logits (`torch.FloatTensor` of shape `(batch_size, sequence_length, config.vocab_size)`):
			Prediction scores of the language modeling head (scores for each vocabulary token before SoftMax).
		past_key_values (`List[torch.FloatTensor]`, *optional*, returned when `use_cache=True` is passed or when `config.use_cache=True`):
			List of `torch.FloatTensor` of length `config.n_layers`, with each tensor of shape `(2, batch_size,
			num_heads, sequence_length, embed_size_per_head)`).

			Contains pre-computed hidden-states (key and values in the attention blocks) of the decoder that can be
			used (see `past_key_values` input) to speed up sequential decoding.
		decoder_hidden_states (`tuple(torch.FloatTensor)`, *optional*, returned when `output_hidden_states=True` is passed or when `config.output_hidden_states=True`):
			Tuple of `torch.FloatTensor` (one for the output of the embeddings + one for the output of each layer) of
			shape `(batch_size, sequence_length, hidden_size)`.

			Hidden-states of the decoder at the output of each layer plus the initial embedding outputs.
		decoder_attentions (`tuple(torch.FloatTensor)`, *optional*, returned when `output_attentions=True` is passed or when `config.output_attentions=True`):
			Tuple of `torch.FloatTensor` (one for each layer) of shape `(batch_size, num_heads, sequence_length,
			sequence_length)`.

			Attentions weights of the decoder, after the attention softmax, used to compute the weighted average in the
			self-attention heads.
		cross_attentions (`tuple(torch.FloatTensor)`, *optional*, returned when `output_attentions=True` is passed or when `config.output_attentions=True`):
			Tuple of `torch.FloatTensor` (one for each layer) of shape `(batch_size, num_heads, sequence_length,
			sequence_length)`.

			Attentions weights of the decoder's cross-attention layer, after the attention softmax, used to compute the
			weighted average in the cross-attention heads.
		encoder_last_hidden_state (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`, *optional*):
			Sequence of hidden-states at the output of the last layer of the encoder of the model.
		encoder_hidden_states (`tuple(torch.FloatTensor)`, *optional*, returned when `output_hidden_states=True` is passed or when `config.output_hidden_states=True`):
			Tuple of `torch.FloatTensor` (one for the output of the embeddings + one for the output of each layer) of
			shape `(batch_size, sequence_length, hidden_size)`.

			Hidden-states of the encoder at the output of each layer plus the initial embedding outputs.
		encoder_attentions (`tuple(torch.FloatTensor)`, *optional*, returned when `output_attentions=True` is passed or when `config.output_attentions=True`):
			Tuple of `torch.FloatTensor` (one for each layer) of shape `(batch_size, num_heads, sequence_length,
			sequence_length)`.

			Attentions weights of the encoder, after the attention softmax, used to compute the weighted average in the
			self-attention heads.
		encoder_global_attentions (`tuple(torch.FloatTensor)`, *optional*, returned when `output_attentions=True` is passed or when `config.output_attentions=True`):
			Tuple of `torch.FloatTensor` (one for each layer) of shape `(batch_size, num_heads, sequence_length, x)`,
			where `x` is the number of tokens with global attention mask.

			Global attentions weights after the attention softmax, used to compute the weighted average in the
			self-attention heads. Those are the attention weights from every token with global attention to every token
			in the sequence.
		segmentation_logits (`torch.FloatTensor`, *optional*):
			Per-nucleotide segmentation logits from the optional U-Net head, with shape
			(batch_size, seq_len, num_seg_classes, 2). Present only when the model is
			configured with ``do_segment=True``.
	"""

	loss: Optional[torch.FloatTensor] = None
	logits: torch.FloatTensor = None
	past_key_values: Optional[List[torch.FloatTensor]] = None
	decoder_hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
	decoder_attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
	cross_attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
	encoder_last_hidden_state: Optional[torch.FloatTensor] = None
	encoder_hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
	encoder_attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
	encoder_global_attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
	segmentation_logits: Optional[Tuple[torch.FloatTensor, ...]] = None

# Copied from transformers.models.led.modeling_led.py, extended with segmentation_logits
@dataclass
class LEDSeq2SeqModelOutput(ModelOutput):
	"""
	Output dataclass for TransGenic base models (without LM head).

	Extends the standard LED seq2seq model output with a ``segmentation_logits``
	field. This is used by the base model classes (transgenicModel, transgenicModelT5)
	that return decoder hidden states before the LM head projection.

	Args:
		last_hidden_state (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`):
			Sequence of hidden-states at the output of the last layer of the decoder of the model.

			If `past_key_values` is used only the last hidden-state of the sequences of shape `(batch_size, 1,
			hidden_size)` is output.
		past_key_values (`List[torch.FloatTensor]`, *optional*, returned when `use_cache=True` is passed or when `config.use_cache=True`):
			List of `torch.FloatTensor` of length `config.n_layers`, with each tensor of shape `(2, batch_size,
			num_heads, sequence_length, embed_size_per_head)`).

			Contains pre-computed hidden-states (key and values in the attention blocks) of the decoder that can be
			used (see `past_key_values` input) to speed up sequential decoding.
		decoder_hidden_states (`tuple(torch.FloatTensor)`, *optional*, returned when `output_hidden_states=True` is passed or when `config.output_hidden_states=True`):
			Tuple of `torch.FloatTensor` (one for the output of the embeddings + one for the output of each layer) of
			shape `(batch_size, sequence_length, hidden_size)`.

			Hidden-states of the decoder at the output of each layer plus the initial embedding outputs.
		decoder_attentions (`tuple(torch.FloatTensor)`, *optional*, returned when `output_attentions=True` is passed or when `config.output_attentions=True`):
			Tuple of `torch.FloatTensor` (one for each layer) of shape `(batch_size, num_heads, sequence_length,
			sequence_length)`.

			Attentions weights of the decoder, after the attention softmax, used to compute the weighted average in the
			self-attention heads.
		cross_attentions (`tuple(torch.FloatTensor)`, *optional*, returned when `output_attentions=True` is passed or when `config.output_attentions=True`):
			Tuple of `torch.FloatTensor` (one for each layer) of shape `(batch_size, num_heads, sequence_length,
			sequence_length)`.

			Attentions weights of the decoder's cross-attention layer, after the attention softmax, used to compute the
			weighted average in the cross-attention heads.
		encoder_last_hidden_state (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`, *optional*):
			Sequence of hidden-states at the output of the last layer of the encoder of the model.
		encoder_hidden_states (`tuple(torch.FloatTensor)`, *optional*, returned when `output_hidden_states=True` is passed or when `config.output_hidden_states=True`):
			Tuple of `torch.FloatTensor` (one for the output of the embeddings + one for the output of each layer) of
			shape `(batch_size, sequence_length, hidden_size)`.

			Hidden-states of the encoder at the output of each layer plus the initial embedding outputs.
		encoder_attentions (`tuple(torch.FloatTensor)`, *optional*, returned when `output_attentions=True` is passed or when `config.output_attentions=True`):
			Tuple of `torch.FloatTensor` (one for each layer) of shape `(batch_size, num_heads, sequence_length,
			sequence_length)`.

			Attentions weights of the encoder, after the attention softmax, used to compute the weighted average in the
			self-attention heads.
		encoder_global_attentions (`tuple(torch.FloatTensor)`, *optional*, returned when `output_attentions=True` is passed or when `config.output_attentions=True`):
			Tuple of `torch.FloatTensor` (one for each layer) of shape `(batch_size, num_heads, sequence_length, x)`,
			where `x` is the number of tokens with global attention mask.

			Global attentions weights after the attention softmax, used to compute the weighted average in the
			self-attention heads. Those are the attention weights from every token with global attention to every token
			in the sequence.
		segmentation_logits (`torch.FloatTensor`, *optional*):
			Per-nucleotide segmentation logits from the optional U-Net head.
	"""

	last_hidden_state: torch.FloatTensor = None
	past_key_values: Optional[List[torch.FloatTensor]] = None
	decoder_hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
	decoder_attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
	cross_attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
	encoder_last_hidden_state: Optional[torch.FloatTensor] = None
	encoder_hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
	encoder_attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
	encoder_global_attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
	segmentation_logits: Optional[Tuple[torch.FloatTensor, ...]] = None

# =============================================================================
# Numerical Token Embedding Layer
# =============================================================================

class NumberMaskEmbedTokens(nn.Embedding):
	"""
	Token embedding layer with an additional learnable embedding for digit tokens.

	In the GFF annotation output, genomic coordinates are represented as sequences
	of digit tokens (token IDs 4-13, representing digits 0-9). Standard token
	embeddings treat each digit as an independent symbol with no numerical
	semantics. This layer adds a learned binary feature embedding on top of the
	standard token embeddings to help the model distinguish digit tokens from
	non-digit tokens and potentially learn numerical value relationships.

	The binary mask is: 1 for digit tokens (IDs 4-13), 0 for all other tokens.
	A 2-class embedding (nn.Embedding(2, embedding_dim)) maps this mask to a
	dense vector that is added element-wise to the standard token embedding.

	Note:
		This class is currently not used in the active model configuration --
		the standard nn.Embedding is used instead (see transgenicModel.__init__).
		It is retained for experimental purposes.

	Args:
		num_embeddings: Size of the token vocabulary.
		embedding_dim: Dimension of each token embedding vector.
		padding_idx: Index of the padding token (default 0).
	"""

	def __init__(self, num_embeddings, embedding_dim, padding_idx=0):
		"""Initialize token embeddings with an additive digit-token feature.

		Creates the standard token embedding table plus a binary embedding
		that distinguishes digit tokens (IDs 4-13) from non-digit tokens.

		Args:
			num_embeddings: Size of the token vocabulary.
			embedding_dim: Dimension of each token embedding vector.
			padding_idx: Index of the padding token (default 0).
		"""
		super().__init__(num_embeddings, embedding_dim, padding_idx=padding_idx)
		# Binary embedding: index 0 = non-digit token, index 1 = digit token
		self.num_feature_embed = nn.Embedding(2, embedding_dim)

	def forward(self, input_ids):
		"""
		Compute token embeddings with additive digit-token feature.

		Args:
			input_ids: Token IDs of shape (batch_size, seq_len).

		Returns:
			Token embeddings of shape (batch_size, seq_len, embedding_dim),
			with the digit feature embedding added to digit token positions.
		"""
		# Create a mask for numerical tokens and embed it
		num_mask = self.create_numerical_mask(input_ids)
		num_mask = self.num_feature_embed(num_mask)

		# Generate embeddings for the input tokens
		num_embeddings = super().forward(input_ids)

		# Add the numerical mask to the embeddings
		num_embeddings = num_embeddings + num_mask

		return num_embeddings

	def create_numerical_mask(self, input_ids):
		"""
		Create a binary mask identifying digit tokens in the input.

		Digit tokens have IDs in the range [4, 13], corresponding to the
		characters '0' through '9' in the GFF annotation tokenizer.

		Args:
			input_ids: Token IDs of shape (batch_size, seq_len).

		Returns:
			Binary mask of shape (batch_size, seq_len) with dtype torch.long,
			where 1 indicates a digit token and 0 indicates a non-digit token.
		"""
		# Create a binary mask where 1 indicates a numerical token and 0 otherwise
		num_mask = torch.zeros_like(input_ids, dtype=torch.long)
		for i, sentence in enumerate(input_ids):
			for j, token in enumerate(sentence):
				if (token.item() >= 4) & (token.item() <= 13):
					num_mask[i,j] = 1
		return num_mask

# =============================================================================
# Nucleotide Transformer Encoder with Optional Segmentation U-Net
# =============================================================================

class segmented_sequence_embeddings(EsmForMaskedLM):
	"""
	Nucleotide Transformer (NT) encoder wrapper with optional genomic segmentation.

	This class wraps a pre-trained ESM/NT model to encode raw DNA sequences and
	optionally runs a U-Net segmentation head (from InstaDeep's SegmentNT) to
	predict per-nucleotide genomic features (exon, intron, UTR, splice sites, etc.).

	Because the NT model has a fixed context window of 1024 tokens, long input
	sequences are split into non-overlapping 1024-token segments. Each segment is
	processed independently through the NT encoder, and the resulting hidden states
	are concatenated back into the full sequence length. A learned linear projection
	(hidden_mapping) then maps the NT hidden dimension to 768 to match the
	Longformer decoder's expected input size.

	When segmentation is enabled (do_segment=True), the U-Net components from a
	pre-trained SegmentNT model are loaded and used to predict per-nucleotide
	feature labels. The segmentation loss (BCEWithLogitsLoss with class-imbalance
	weighting) is computed during training when ground-truth labels are provided.

	Args:
		e_model: Name or path of the pre-trained NT/ESM model (e.g.,
			"InstaDeepAI/nucleotide-transformer-v2-500m-multi-species").
		s_model: Name or path of the pre-trained SegmentNT model for the U-Net
			segmentation head.
		numSegClasses: Number of segmentation classes (e.g., 14 for the full
			set of genomic feature types).
		outputSize: Target output dimension for the decoder (default 768).
		do_segment: Whether to enable the U-Net segmentation head.
	"""

	def __init__(self, e_model, s_model, numSegClasses, outputSize = 768, do_segment=False):
		"""Initialize the NT encoder wrapper with optional segmentation head.

		Loads a pre-trained ESM/NT model for DNA encoding, creates a linear
		projection layer to map the NT hidden dimension to the decoder dimension
		(768), and optionally loads U-Net segmentation components from a
		pre-trained SegmentNT model.

		Args:
			e_model: Name or path of the pre-trained NT/ESM model.
			s_model: Name or path of the pre-trained SegmentNT model.
			numSegClasses: Number of segmentation classes.
			outputSize: Target output dimension for the decoder (default 768).
			do_segment: Whether to enable the U-Net segmentation head.
		"""
		self.cache_dir = "./HFmodels"
		self.encoder_model = e_model
		self.segmentation_model = s_model
		self.numSegClasses = numSegClasses
		self.do_segment = do_segment
		config = AutoConfig.from_pretrained(self.encoder_model, is_decoder=False, trust_remote_code=True)
		super().__init__(config)

		# Load the pre-trained NT/ESM encoder model for DNA sequence encoding
		# TODO: Explore other options? (hidden states, BiLSTM, linear, attention, pooling, convolution)
		# TODO: Put output size into config - plants -> 1500, multispecies -> 1024, longformer -> 768
		self.esm = AutoModelForMaskedLM.from_pretrained(self.encoder_model, cache_dir=self.cache_dir, trust_remote_code=True)
		# Linear projection: NT hidden dimension -> 768 (Longformer decoder dimension)
		self.hidden_mapping = nn.Linear(config.hidden_size, 768)
		self.hidden_mapping_layernorm = nn.LayerNorm(768, eps=1e-5)

		if do_segment:
			# Load U-Net segmentation components from a pre-trained SegmentNT model
			SegmentNT = AutoModel.from_pretrained(self.segmentation_model, trust_remote_code=True)
			self.unet = SegmentNT.unet                  # U-Net convolutional backbone
			self.uFC = SegmentNT.fc                      # Final fully connected classification head
			self.uActivation = SegmentNT.activation_fn   # Activation function (e.g., GELU)
			#self.film = FiLMLayer(num_labels=2, hidden_dim=512, output_dim=768)
			# Linear projection: NT hidden dimension -> 1024 (U-Net expected input dimension)
			self.unet_mapping = nn.Linear(config.hidden_size, 1024)
			self.unet_mapping_layernorm = nn.LayerNorm(1024, eps=1e-5)
	
	def forward(self, input_ids, attention_mask=None, segLabels=None, **kwargs):
		"""
		Encode DNA sequences through the NT model, optionally run segmentation.

		The input DNA token sequence is split into 1024-token segments (the NT
		context window size). Each segment is independently encoded by the NT
		model. The resulting hidden states are concatenated, projected to the
		decoder dimension via hidden_mapping, and optionally processed by the
		segmentation U-Net.

		Args:
			input_ids: DNA token IDs of shape (batch_size, seq_len), where
				seq_len must be a multiple of 1024.
			attention_mask: Attention mask of shape (batch_size, seq_len).
			segLabels: Optional ground-truth segmentation labels of shape
				(batch_size, seq_len, num_seg_classes) for computing
				segmentation loss during training.
			**kwargs: Additional keyword arguments (passed through but unused).

		Returns:
			ModelOutput with fields:
				- inputs_embeds: Projected encoder hidden states for the decoder,
				  shape (batch_size, seq_len, 768).
				- attention_mask: Reassembled attention mask, shape (batch_size, seq_len).
				- seg_logits: Segmentation logits if do_segment=True, else None.
				- seg_loss: Segmentation loss if do_segment=True and segLabels
				  provided, else None.
				- boundary_loss: Boundary loss (currently always None, placeholder
				  for future Hausdorff-based boundary loss).
		"""
		# Handle unbatched input by adding a batch dimension
		if len(input_ids.shape) == 1:
			input_ids = input_ids.unsqueeze(dim=0)
		if attention_mask is None:
			attention_mask = torch.ones_like(input_ids)
		elif attention_mask.ndim == 1:
			attention_mask = attention_mask.unsqueeze(dim=0)

		batch_size = input_ids.shape[0]
		# Calculate number of 1024-token segments needed to cover the full sequence
		num_segs = input_ids.shape[1] // 1024

		# Reshape from (batch, seq_len) -> (batch, num_segments, 1024) for per-segment encoding
		input_ids = input_ids.reshape(batch_size, int(num_segs), 1024)
		attention_mask = attention_mask.reshape(batch_size, int(num_segs), 1024)

		# Process each batch item through the NT encoder segment by segment
		for i in range(batch_size):
			# Encode all segments for this batch item simultaneously
			# (num_segs segments are treated as a batch of independent 1024-length sequences)
			embeddings = self.esm(
				input_ids[i, :, :],
				attention_mask=attention_mask[i,:,:],
				encoder_attention_mask=attention_mask[i,:,:],
				output_hidden_states=True
			)['hidden_states'][-1]  # Use the last hidden layer output

			# Flatten segments back to a single sequence and accumulate across the batch
			if i == 0:
				batch_embeds = embeddings.reshape(1, num_segs*1024, -1)
				batch_mask = attention_mask[i,:,:].reshape(1, num_segs*1024)
			else:
				batch_embeds = torch.cat((batch_embeds, embeddings.reshape(1, num_segs*1024, -1)), dim=0)
				batch_mask = torch.cat((batch_mask, attention_mask[i,:,:].reshape(1, num_segs*1024)), dim=0)

		# Commented-out overlapping segment strategy: instead of simple concatenation,
		# this would use overlapping windows (256-token overlap) and average the
		# overlapping regions to reduce boundary artifacts between segments.
		#if num_segs > 1:
		#	batch_embeds = batch_embeds.reshape(num_segs, 1024, -1)
		#	batch_mask = batch_mask.reshape(num_segs, 1024)
		#	original_sequence = batch_embeds[0, 0:768].clone()
		#	original_mask = batch_mask[0, 0:768].clone()
		#	for i in range(1, num_segs):
		#		if i+1 < num_segs:
		#			original_sequence = torch.cat((original_sequence, batch_embeds[i, 256:768]), dim=0)
		#			original_mask = torch.cat((original_mask, batch_mask[i, 256:768]), dim=0)
		#		else:
		#			original_sequence = torch.cat((original_sequence, batch_embeds[i, 256:]), dim=0)
		#			original_mask = torch.cat((original_mask, batch_mask[i, 256:]), dim=0)
		#	batch_embeds = original_sequence.unsqueeze(dim=0)
		#	batch_mask = original_mask.unsqueeze(dim=0)

		# Project NT hidden states from NT hidden dimension -> 768 (decoder dimension)
		# and apply layer normalization for training stability
		decoder_inputs_embeds = self.hidden_mapping(batch_embeds)
		decoder_inputs_embeds = self.hidden_mapping_layernorm(decoder_inputs_embeds)

		# --- Optional segmentation U-Net branch ---
		if self.do_segment:
			# Project NT hidden states to the U-Net's expected input dimension (1024)
			# Note: the U-Net requires the sequence length to be divisible by 2^(num_pooling_layers)
			seg_inputs = self.unet_mapping(batch_embeds)
			seg_inputs = self.unet_mapping_layernorm(seg_inputs)

			# Transpose from (batch, seq_len, channels) -> (batch, channels, seq_len)
			# because the 1D U-Net operates on the channel-first convention
			seg_inputs = torch.transpose(seg_inputs, 2,1)

			# Pass through the U-Net and apply activation
			x = self.uActivation(self.unet(seg_inputs))

			# Transpose back to (batch, seq_len, channels) for the classification head
			x = torch.transpose(x, 2,1)

			# Apply the final fully connected layer to produce per-nucleotide class logits
			seg_logits = self.uFC(x)

			# Reshape U-Net output: the U-Net processes at a 6x reduced resolution,
			# so we unfold the last dimension to recover per-nucleotide predictions.
			# Final shape: (batch, seq_len, num_seg_classes, 2) where the last dim
			# holds logits for the positive and negative class of each feature type.
			seg_logits = torch.reshape(seg_logits, (seg_logits.shape[0], seg_logits.shape[1] * 6, self.numSegClasses, 2))

			# Commented-out FiLM conditioning: this would use splice-site segmentation
			# probabilities (classes 4,5) to modulate the encoder hidden states via FiLM,
			# allowing the decoder to be explicitly conditioned on predicted splice sites.
			#sl_aggregated = torch.nn.functional.softmax(seg_logits, dim=-1)[...,0].view(-1, 6, 1024, self.numSegClasses)[:,:,:,(4,5)]
			#sl_aggregated = sl_aggregated.mean(dim=1)
			#decoder_inputs_embeds = self.film(sl_aggregated, decoder_inputs_embeds)

			# --- Compute segmentation loss during training ---
			if segLabels != None:

				# Positive class weights to address severe class imbalance for rare
				# genomic features. Splice junction signals (classes 1, 8) are very
				# sparse so they get 21x weight; donor/acceptor sites (classes 4, 5)
				# get 7x weight.
				pos_weight = torch.ones(self.numSegClasses)
				pos_weight[[1,8]] = 21.0
				pos_weight[[4,5]] = 7.0
				pos_weight = pos_weight.to(segLabels.device)

				# Per-class loss weights: the first 9 classes (core genic features)
				# are weighted at 5.0; the remaining 5 classes (auxiliary features)
				# are zeroed out to focus training on the primary annotation tasks.
				weight = torch.Tensor((5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0))
				weight = weight.to(segLabels.device)

				# Binary cross-entropy loss with logits, incorporating both per-class
				# positive weights and per-class loss weights
				segLossFn = nn.BCEWithLogitsLoss(pos_weight=pos_weight, weight=weight)
				#boundaryLossFn = BoundaryLoss()
				# Truncate seg_logits to match segLabels length and take first binary
				# prediction channel ([...,0])
				seg_loss = segLossFn(seg_logits[:,0:segLabels.shape[1]][...,0], segLabels)
				#boundary_loss = boundaryLossFn(seg_logits[:,0:segLabels.shape[1]], segLabels)
				boundary_loss = None
			else:
				seg_loss = None
				boundary_loss = None

			# Commented-out FiLM aggregation: alternative approach to condition decoder
			# on segmentation by averaging U-Net logits across the 6-nucleotide blocks
			# and applying FiLM modulation.
			# TODO: portion embeddings into a batch for the film layer
			#sl_aggregated = seg_logits[...,0].view(-1, 6, 1024, self.numSegClasses)
			#sl_aggregated = sl_aggregated.mean(dim=1)
			#decoder_inputs_embeds = self.film(decoder_inputs_embeds, sl_aggregated)
		else:
			seg_logits = None
			seg_loss = None
			boundary_loss = None

		# Store segmentation logits as an instance attribute for external access
		self.segmentation_logits = seg_logits

		return ModelOutput(
			inputs_embeds=decoder_inputs_embeds,
			attention_mask=batch_mask,
			seg_logits=seg_logits,
			seg_loss=seg_loss,
			boundary_loss=boundary_loss)

class TransgenicPreTrainedModel(PreTrainedModel):
	config_class = NTTransgenicConfig
	base_model_prefix = "led"
	supports_gradient_checkpointing = True

	def _init_weights(self, module):
		"""Initialize weights for Linear and Embedding layers.

		Linear weights are drawn from a normal distribution with mean 0 and
		standard deviation ``config.init_std``; biases are zeroed. Embedding
		weights follow the same normal distribution, with the padding index
		row zeroed out.

		Args:
			module: The ``nn.Module`` whose parameters are to be initialized.
		"""
		std = self.config.init_std
		if isinstance(module, nn.Linear):
			module.weight.data.normal_(mean=0.0, std=std)
			if module.bias is not None:
				module.bias.data.zero_()
		elif isinstance(module, nn.Embedding):
			module.weight.data.normal_(mean=0.0, std=std)
			if module.padding_idx is not None:
				module.weight.data[module.padding_idx].zero_()

	@property
	def dummy_inputs(self):
		"""Return dummy input tensors for tracing or testing the model.

		Produces a minimal batch of two sequences with corresponding
		attention masks derived from the pad token ID, suitable for
		``torch.jit.trace`` or quick forward-pass sanity checks.

		Returns:
			dict: A dictionary with ``"input_ids"`` and ``"attention_mask"`` tensors.
		"""
		pad_token = self.config.pad_token_id
		input_ids = torch.tensor([[0, 6, 10, 4, 2], [0, 8, 12, 2, pad_token]], device=self.device)
		dummy_inputs = {
			"attention_mask": input_ids.ne(pad_token),
			"input_ids": input_ids,
		}
		return dummy_inputs

class transgenicModel(TransgenicPreTrainedModel):
	_tied_weights_keys = ["decoder_embed_tokens.weight", "decoder.embed_tokens.weight"]

	def __init__(self, config):
		super().__init__(config)

		padding_idx, vocab_size = config.pad_token_id, config.vocab_size
		#self.decoder_embed_tokens = NumberMaskEmbedTokens(vocab_size, config.d_model, padding_idx)
		self.decoder_embed_tokens = nn.Embedding(vocab_size, config.d_model, padding_idx)
		
		self.encoder = segmented_sequence_embeddings(config.encoder_model, config.s_model, config.numSegClasses, do_segment=config.do_segment)
		self.decoder = LEDForConditionalGeneration(config).led.decoder
		self.decoder.embed_tokens = self.decoder_embed_tokens

		# Initialize weights and apply final processing
		self.post_init()

	def get_input_embeddings(self):
		return self.decoder_embed_tokens

	def set_input_embeddings(self, value):
		self.decoder_embed_tokens = value
		self.decoder.embed_tokens = self.decoder_embed_tokens

	def get_encoder(self):
		return self.encoder

	def get_decoder(self):
		return self.decoder

	#@add_start_docstrings_to_model_forward(LED_INPUTS_DOCSTRING)
	#@add_code_sample_docstrings(
	#	checkpoint=_CHECKPOINT_FOR_DOC,
	#	output_type=Seq2SeqModelOutput,
	#	config_class=_CONFIG_FOR_DOC,
	#)
	def forward(
		self,
		input_ids: Optional[torch.LongTensor] = None,
		attention_mask: Optional[torch.Tensor] = None,
		decoder_input_ids: Optional[torch.LongTensor] = None,
		decoder_attention_mask: Optional[torch.LongTensor] = None,
		head_mask: Optional[torch.Tensor] = None,
		decoder_head_mask: Optional[torch.Tensor] = None,
		cross_attn_head_mask: Optional[torch.Tensor] = None,
		encoder_outputs: Optional[Tuple[Tuple[torch.FloatTensor]]] = None,
		global_attention_mask: Optional[torch.FloatTensor] = None,
		past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None,
		inputs_embeds: Optional[torch.FloatTensor] = None,
		decoder_inputs_embeds: Optional[torch.FloatTensor] = None,
		use_cache: Optional[bool] = None,
		output_attentions: Optional[bool] = None,
		output_hidden_states: Optional[bool] = None,
		return_dict: Optional[bool] = None,
	) -> Union[Tuple[torch.Tensor], LEDSeq2SeqModelOutput]:
		"""Forward pass through the NT encoder and LED decoder (base model).

		Encodes DNA token IDs through the segmented NT encoder, then decodes
		GFF annotation tokens with the Longformer decoder using cross-attention
		over the encoder hidden states. If ``encoder_outputs`` is provided
		(e.g., during generation), the encoder step is skipped.

		Args:
			input_ids: DNA token IDs of shape ``(batch, seq_len)``.
			attention_mask: Mask for the encoder input.
			decoder_input_ids: Target GFF token IDs, right-shifted for
				teacher forcing. Auto-generated from ``input_ids`` if not given.
			decoder_attention_mask: Mask for the decoder input.
			head_mask: Mask to nullify selected encoder attention heads.
			decoder_head_mask: Mask to nullify selected decoder attention heads.
			cross_attn_head_mask: Mask for decoder cross-attention heads.
			encoder_outputs: Pre-computed encoder outputs (skips encoding).
			global_attention_mask: LED global attention mask (for Longformer).
			past_key_values: Cached decoder key/value states for fast decoding.
			inputs_embeds: Pre-computed encoder input embeddings (unused here).
			decoder_inputs_embeds: Pre-computed decoder input embeddings.
			use_cache: Whether to return ``past_key_values`` for caching.
			output_attentions: Whether to return attention weight tensors.
			output_hidden_states: Whether to return all hidden state tensors.
			return_dict: Whether to return a ``LEDSeq2SeqModelOutput`` instead
				of a plain tuple.

		Returns:
			``LEDSeq2SeqModelOutput`` (if ``return_dict=True``) or a tuple of
			decoder and encoder outputs, including segmentation logits when the
			segmentation head is active.
		"""
		# --- Phase 1: Resolve configuration defaults for optional flags ---
		output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
		output_hidden_states = (
			output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
		)
		use_cache = use_cache if use_cache is not None else self.config.use_cache
		return_dict = return_dict if return_dict is not None else self.config.use_return_dict

		# --- Phase 2: Prepare decoder inputs via teacher forcing ---
		# Using this like Bart, as LED is derived from it. So far
		# No checkpoint on the hub exists that uses that in practice.
		# https://github.com/huggingface/transformers/blob/ac3cb660cad283163f7c73cad511124e845ca388/src/transformers/models/bart/modeling_bart.py#L1153
		if decoder_input_ids is None and decoder_inputs_embeds is None:
			# Auto-generate right-shifted decoder input from the encoder input_ids
			decoder_input_ids = shift_tokens_right(
				input_ids, self.config.pad_token_id, self.config.decoder_start_token_id
			)

		# --- Phase 3: Encode DNA sequence through the segmented NT encoder ---
		# Compute the embeddings with nucleotide transformer encoder
		if encoder_outputs is None:
			# Run the NT encoder and convert the ModelOutput to a tuple for indexing
			encoder_outputs = self.encoder(input_ids,
										attention_mask=attention_mask,
										return_dict=return_dict
										).to_tuple()
		else:
			# Unpack pre-computed encoder outputs into the expected tuple format:
			# (encoder_hidden_states, attention_mask, segmentation_logits)
			encoder_outputs = (encoder_outputs["inputs_embeds"], encoder_outputs["attention_mask"], encoder_outputs["seg_logits"])
		#if encoder_outputs is None:
		#	encoder_outputs = self.encoder(
		#		input_ids=input_ids,
		#		attention_mask=attention_mask,
		#		global_attention_mask=global_attention_mask,
		#		head_mask=head_mask,
		#		inputs_embeds=inputs_embeds,
		#		output_attentions=output_attentions,
		#		output_hidden_states=output_hidden_states,
		#		return_dict=return_dict,
		#	)

		# If the user passed a tuple for encoder_outputs, we wrap it in a LEDEncoderBaseModelOutput when return_dict=False
		#elif return_dict and not isinstance(encoder_outputs, LEDEncoderBaseModelOutput):
		#	encoder_outputs = LEDEncoderBaseModelOutput(
		#		last_hidden_state=encoder_outputs[0],
		#		hidden_states=encoder_outputs[1] if len(encoder_outputs) > 1 else None,
		#		attentions=encoder_outputs[2] if len(encoder_outputs) > 2 else None,
		#		global_attentions=encoder_outputs[3] if len(encoder_outputs) > 3 else None,
		#	)

		# --- Phase 4: Decode GFF annotation tokens via Longformer decoder ---
		# decoder outputs consists of (dec_features, past_key_value, dec_hidden, dec_attn)
		# encoder_outputs[0] = projected hidden states, encoder_outputs[1] = attention mask
		decoder_outputs = self.decoder(
			input_ids=decoder_input_ids,
			attention_mask=decoder_attention_mask,
			encoder_hidden_states=encoder_outputs[0],
			encoder_attention_mask=encoder_outputs[1].long(), #attention_mask,
			global_attention_mask=global_attention_mask,
			head_mask=decoder_head_mask,
			cross_attn_head_mask=cross_attn_head_mask,
			past_key_values=past_key_values,
			inputs_embeds=decoder_inputs_embeds,
			use_cache=use_cache,
			output_attentions=output_attentions,
			output_hidden_states=output_hidden_states,
			return_dict=return_dict,
		)

		# --- Phase 5: Package and return outputs ---
		if not return_dict:
			return decoder_outputs + encoder_outputs

		return LEDSeq2SeqModelOutput(
			last_hidden_state=decoder_outputs.last_hidden_state,
			past_key_values=decoder_outputs.past_key_values,
			decoder_hidden_states=decoder_outputs.hidden_states,
			decoder_attentions=decoder_outputs.attentions,
			cross_attentions=decoder_outputs.cross_attentions,
			encoder_last_hidden_state=encoder_outputs[0],
			encoder_hidden_states=None,
			encoder_attentions=encoder_outputs[1],
			encoder_global_attentions=None,
			segmentation_logits = encoder_outputs[2],
		)

class transgenicForConditionalGeneration(TransgenicPreTrainedModel):
	base_model_prefix = "transgenic"
	_keys_to_ignore_on_load_missing = ["final_logits_bias"]
	_tied_weights_keys = ["transgenic.decoder_embed_tokens.weight", "lm_head.weight"]

	def __init__(self, config, unlink=False):
		"""Initialize the LED-based conditional generation model.

		Wraps the base ``transgenicModel`` (NT encoder + LED decoder) and adds
		a linear language-model head that projects decoder hidden states to
		vocabulary logits, plus a ``final_logits_bias`` buffer. Decoder
		linear layer weights are Xavier-initialized after ``post_init``.

		Args:
			config: ``NTTransgenicConfig`` instance with model hyperparameters.
			unlink: If True, untie the decoder embedding and LM head weights
				(default False keeps them tied).
		"""
		if not unlink:
			_tied_weights_keys = []
		super().__init__(config)
		self.transgenic = transgenicModel(config)
		self.register_buffer("final_logits_bias", torch.zeros((1, self.transgenic.decoder_embed_tokens.num_embeddings))) # Fix biases
		self.lm_head = nn.Linear(config.d_model, self.transgenic.decoder_embed_tokens.num_embeddings, bias=False)

		# Initialize weights and apply final processing
		self.post_init()
		self.initialize_weights()

	def get_encoder(self):
		return self.transgenic.get_encoder()

	def get_decoder(self):
		return self.transgenic.get_decoder()

	def resize_token_embeddings(self, new_num_tokens: int, pad_to_multiple_of: Optional[int] = None) -> nn.Embedding:
		new_embeddings = super().resize_token_embeddings(new_num_tokens, pad_to_multiple_of)
		self._resize_final_logits_bias(new_embeddings.weight.shape[0])
		return new_embeddings

	def _resize_final_logits_bias(self, new_num_tokens: int) -> None:
		old_num_tokens = self.final_logits_bias.shape[-1]
		if new_num_tokens <= old_num_tokens:
			new_bias = self.final_logits_bias[:, :new_num_tokens]
		else:
			extra_bias = torch.zeros((1, new_num_tokens - old_num_tokens), device=self.final_logits_bias.device)
			new_bias = torch.cat([self.final_logits_bias, extra_bias], dim=1)
		self.register_buffer("final_logits_bias", new_bias)

	def get_output_embeddings(self):
		return self.lm_head

	def set_output_embeddings(self, new_embeddings):
		self.lm_head = new_embeddings
	
	def initialize_weights(self):
		for m in self.transgenic.decoder.modules():
			if isinstance(m, nn.Linear):
				nn.init.xavier_uniform_(m.weight)
				if m.bias is not None:
					nn.init.constant_(m.bias, 0)
		#nn.init.xavier_uniform_(self.transgenic.encoder.hidden_mapping.weight)
		#nn.init.constant_(self.transgenic.encoder.hidden_mapping.bias, 0)

	#@add_start_docstrings_to_model_forward(LED_INPUTS_DOCSTRING)
	#@replace_return_docstrings(output_type=Seq2SeqLMOutput, config_class=_CONFIG_FOR_DOC)
	#@add_end_docstrings(LED_GENERATION_EXAMPLE)
	def forward(
		self,
		input_ids: Optional[torch.LongTensor] = None,
		attention_mask: Optional[torch.Tensor] = None,
		decoder_input_ids: Optional[torch.LongTensor] = None,
		decoder_attention_mask: Optional[torch.LongTensor] = None,
		head_mask: Optional[torch.Tensor] = None,
		decoder_head_mask: Optional[torch.Tensor] = None,
		cross_attn_head_mask: Optional[torch.Tensor] = None,
		encoder_outputs: Optional[Tuple[Tuple[torch.FloatTensor]]] = None,
		global_attention_mask: Optional[torch.FloatTensor] = None,
		past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None,
		inputs_embeds: Optional[torch.FloatTensor] = None,
		decoder_inputs_embeds: Optional[torch.FloatTensor] = None,
		labels: Optional[torch.LongTensor] = None,
		use_cache: Optional[bool] = None,
		output_attentions: Optional[bool] = None,
		output_hidden_states: Optional[bool] = None,
		return_dict: Optional[bool] = None,
	) -> Union[Tuple[torch.Tensor], LEDSeq2SeqLMOutput]:
		r"""
		labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
			Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
			config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
			(masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

		Returns:

		Conditional generation example:

		```python
		>>> from transformers import AutoTokenizer, LEDForConditionalGeneration

		>>> tokenizer = AutoTokenizer.from_pretrained("allenai/led-base-16384")
		>>> TXT = "My friends are <mask> but they eat too many carbs."

		>>> model = LEDForConditionalGeneration.from_pretrained("allenai/led-base-16384")
		>>> input_ids = tokenizer([TXT], return_tensors="pt")["input_ids"]

		>>> prediction = model.generate(input_ids)[0]
		>>> print(tokenizer.decode(prediction, skip_special_tokens=True))
		```"""
		return_dict = return_dict if return_dict is not None else self.config.use_return_dict

		if labels is not None:
			if use_cache:
				print("The `use_cache` argument is changed to `False` since `labels` is provided.", file=sys.stderr)
			use_cache = False
			if decoder_input_ids is None and decoder_inputs_embeds is None:
				decoder_input_ids = shift_tokens_right(
					labels, self.config.pad_token_id, self.config.decoder_start_token_id
				)
		
		outputs = self.transgenic(
			input_ids,
			attention_mask=attention_mask,
			decoder_input_ids=decoder_input_ids,
			decoder_attention_mask=decoder_attention_mask,
			encoder_outputs=encoder_outputs,
			global_attention_mask=global_attention_mask,
			head_mask=head_mask,
			decoder_head_mask=decoder_head_mask,
			cross_attn_head_mask=cross_attn_head_mask,
			past_key_values=past_key_values,
			inputs_embeds=inputs_embeds,
			decoder_inputs_embeds=decoder_inputs_embeds,
			use_cache=use_cache,
			output_attentions=output_attentions,
			output_hidden_states=output_hidden_states,
			return_dict=return_dict,
		)
		lm_logits = self.lm_head(outputs[0]) + self.final_logits_bias

		if not return_dict:
			output = (lm_logits,) + outputs[1:]
			return ((masked_lm_loss,) + output) if masked_lm_loss is not None else output

		masked_lm_loss = None
		if labels is not None:
			#weights = torch.ones(50262).to(lm_logits.device)
			#weights[262:] = 2
			loss_fct = nn.CrossEntropyLoss()
			masked_lm_loss = loss_fct(lm_logits.view(-1, self.config.vocab_size), labels.view(-1))
			#masked_lm_loss = HybridLoss(lm_logits.view(-1, self.config.vocab_size), labels.view(-1))
			#loss_fct = HybridSequenceLoss()
			#masked_lm_loss = loss_fct(lm_logits, labels)

		return LEDSeq2SeqLMOutput(
			loss=masked_lm_loss,
			logits=lm_logits,
			past_key_values=outputs.past_key_values,
			decoder_hidden_states=outputs.decoder_hidden_states,
			decoder_attentions=outputs.decoder_attentions,
			cross_attentions=outputs.cross_attentions,
			encoder_last_hidden_state=outputs.encoder_last_hidden_state,
			encoder_hidden_states=outputs.encoder_hidden_states,
			encoder_attentions=outputs.encoder_attentions,
			encoder_global_attentions=outputs.encoder_global_attentions,
			segmentation_logits=outputs.segmentation_logits,
		)

	def prepare_inputs_for_generation(
		self,
		decoder_input_ids,
		past_key_values=None,
		attention_mask=None,
		global_attention_mask=None,
		head_mask=None,
		decoder_head_mask=None,
		cross_attn_head_mask=None,
		use_cache=None,
		encoder_outputs=None,
		**kwargs,
	):
		"""Prepare model inputs for autoregressive generation.

		Called at each generation step by ``model.generate()``. When cached
		key/value states (``past_key_values``) are available, only the last
		decoder token is kept to avoid redundant computation. The encoder is
		not re-run because ``encoder_outputs`` is passed through.

		Returns:
			dict: Keyword arguments to be passed to ``forward()``.
		"""
		# cut decoder_input_ids if past is used
		if past_key_values is not None:
			decoder_input_ids = decoder_input_ids[:, -1:]

		return {
			"input_ids": None,  # encoder_outputs is defined. input_ids not needed
			"encoder_outputs": encoder_outputs,
			"past_key_values": past_key_values,
			"decoder_input_ids": decoder_input_ids,
			"attention_mask": attention_mask,
			"global_attention_mask": global_attention_mask,
			"head_mask": head_mask,
			"decoder_head_mask": decoder_head_mask,
			"cross_attn_head_mask": cross_attn_head_mask,
			"use_cache": use_cache,  # change this to avoid caching (presumably for debugging)
		}

	def prepare_decoder_input_ids_from_labels(self, labels: torch.Tensor):
		"""Create decoder input IDs from labels by shifting them right.

		Used during training to produce teacher-forced decoder inputs from
		the ground-truth label sequence.

		Args:
			labels: Target token IDs of shape ``(batch_size, seq_len)``.

		Returns:
			Right-shifted label IDs suitable for decoder input.
		"""
		return shift_tokens_right(labels, self.config.pad_token_id, self.config.decoder_start_token_id)

	@staticmethod
	def _reorder_cache(past_key_values, beam_idx):
		"""Reorder cached key/value states for beam search.

		During beam search, hypotheses are reordered at each step. This
		method reindexes the cached decoder self-attention states to match
		the new beam ordering. Cross-attention states are not reordered
		because they are identical across all beams.

		Args:
			past_key_values: Tuple of cached layer states from the decoder.
			beam_idx: Index tensor mapping new beam positions to old ones.

		Returns:
			Reordered ``past_key_values`` tuple.
		"""
		reordered_past = ()
		for layer_past in past_key_values:
			# cached cross_attention states don't have to be reordered -> they are always the same
			reordered_past += (
				tuple(past_state.index_select(0, beam_idx.to(past_state.device)) for past_state in layer_past[:2])
				+ layer_past[2:],
			)
		return reordered_past

class transgenicModelT5(TransgenicPreTrainedModel):

	def __init__(self, config):
		"""Initialize the T5-based TransGenic base model.

		Pairs the segmented NT encoder with a T5 decoder (instead of LED).
		The encoder processes DNA tokens and the T5 decoder generates GFF
		annotation tokens via cross-attention over the projected encoder
		hidden states.

		Args:
			config: ``NTTransgenicConfig`` instance with model hyperparameters.
		"""
		super().__init__(config)
		self.encoder = segmented_sequence_embeddings(config.encoder_model, config.s_model, config.numSegClasses, do_segment=config.do_segment)
		self.decoder = T5ForConditionalGeneration(config).decoder

		# Initialize weights and apply final processing
		self.post_init()

	def get_input_embeddings(self):
		return self.decoder.embed_tokens

	def set_input_embeddings(self, value):
		self.decoder.embed_tokens = value

	def get_encoder(self):
		return self.encoder

	def get_decoder(self):
		return self.decoder

	def forward(
		self,
		input_ids: Optional[torch.LongTensor] = None,
		attention_mask: Optional[torch.Tensor] = None,
		decoder_input_ids: Optional[torch.LongTensor] = None,
		decoder_attention_mask: Optional[torch.LongTensor] = None,
		head_mask: Optional[torch.Tensor] = None,
		decoder_head_mask: Optional[torch.Tensor] = None,
		cross_attn_head_mask: Optional[torch.Tensor] = None,
		encoder_outputs: Optional[Tuple[Tuple[torch.FloatTensor]]] = None,
		global_attention_mask: Optional[torch.FloatTensor] = None,
		past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None,
		inputs_embeds: Optional[torch.FloatTensor] = None,
		decoder_inputs_embeds: Optional[torch.FloatTensor] = None,
		use_cache: Optional[bool] = None,
		output_attentions: Optional[bool] = None,
		output_hidden_states: Optional[bool] = None,
		return_dict: Optional[bool] = None,
	) -> Union[Tuple[torch.Tensor], LEDSeq2SeqModelOutput]:
		"""Forward pass through the NT encoder and T5 decoder (base model).

		Mirrors ``transgenicModel.forward()`` but uses a T5 decoder instead
		of the LED/Longformer decoder. The NT encoder hidden states are
		projected and passed as ``encoder_hidden_states`` to the T5 decoder
		for cross-attention. Note that T5 does not support global attention
		masks, so that argument is accepted but unused.

		Args:
			input_ids: DNA token IDs of shape ``(batch, seq_len)``.
			attention_mask: Mask for the encoder input.
			decoder_input_ids: Target GFF token IDs, right-shifted.
			decoder_attention_mask: Mask for the decoder input.
			head_mask: Mask to nullify selected encoder attention heads.
			decoder_head_mask: Mask to nullify selected decoder attention heads.
			cross_attn_head_mask: Mask for decoder cross-attention heads.
			encoder_outputs: Pre-computed encoder outputs (skips encoding).
			global_attention_mask: Unused (kept for API compatibility with LED).
			past_key_values: Cached decoder key/value states for fast decoding.
			inputs_embeds: Pre-computed encoder input embeddings (unused).
			decoder_inputs_embeds: Pre-computed decoder input embeddings.
			use_cache: Whether to return ``past_key_values`` for caching.
			output_attentions: Whether to return attention weight tensors.
			output_hidden_states: Whether to return all hidden state tensors.
			return_dict: Whether to return a ``LEDSeq2SeqModelOutput``.

		Returns:
			``LEDSeq2SeqModelOutput`` or tuple of decoder and encoder outputs.
		"""
		output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
		output_hidden_states = (
			output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
		)
		use_cache = use_cache if use_cache is not None else self.config.use_cache
		return_dict = return_dict if return_dict is not None else self.config.use_return_dict

		# Using this like Bart, as LED is derived from it. So far
		# No checkpoint on the hub exists that uses that in practice.
		# https://github.com/huggingface/transformers/blob/ac3cb660cad283163f7c73cad511124e845ca388/src/transformers/models/bart/modeling_bart.py#L1153
		if decoder_input_ids is None and decoder_inputs_embeds is None:
			decoder_input_ids = shift_tokens_right(
				input_ids, self.config.pad_token_id, self.config.decoder_start_token_id
			)
		# Compute the embeddings with nucleotide transformer encoder
		if encoder_outputs is None:
			encoder_outputs = self.encoder(input_ids,
										attention_mask=attention_mask,
										return_dict=return_dict
										).to_tuple()
		else:
			# Unpack pre-computed encoder outputs into the expected tuple format
			encoder_outputs = (encoder_outputs["inputs_embeds"], encoder_outputs["attention_mask"], encoder_outputs["seg_logits"])

		decoder_outputs = self.decoder(
			input_ids=decoder_input_ids,
			attention_mask=decoder_attention_mask,
			encoder_hidden_states=encoder_outputs[0],
			encoder_attention_mask=encoder_outputs[1].long(),
			head_mask=decoder_head_mask,
			cross_attn_head_mask=cross_attn_head_mask,
			past_key_values=past_key_values,
			inputs_embeds=decoder_inputs_embeds,
			use_cache=use_cache,
			output_attentions=output_attentions,
			output_hidden_states=output_hidden_states,
			return_dict=return_dict,
		)

		if not return_dict:
			return decoder_outputs + encoder_outputs

		return LEDSeq2SeqModelOutput(
			last_hidden_state=decoder_outputs.last_hidden_state,
			past_key_values=decoder_outputs.past_key_values,
			decoder_hidden_states=decoder_outputs.hidden_states,
			decoder_attentions=decoder_outputs.attentions,
			cross_attentions=decoder_outputs.cross_attentions,
			encoder_last_hidden_state=encoder_outputs[0],
			encoder_hidden_states=None,
			encoder_attentions=encoder_outputs[1],
			encoder_global_attentions=None,
			segmentation_logits = encoder_outputs[2],
		)

class transgenicForConditionalGenerationT5(TransgenicPreTrainedModel):
	base_model_prefix = "transgenic"
	_keys_to_ignore_on_load_missing = ["final_logits_bias"]
	_tied_weights_keys = ["transgenic.decoder.embed_tokens.weight", "gff_head.weight"]

	def __init__(self, config, unlink=False):
		"""Initialize the T5-based conditional generation model.

		Wraps the base ``transgenicModelT5`` (NT encoder + T5 decoder) and
		adds a linear ``gff_head`` that projects decoder hidden states to
		vocabulary logits. Decoder linear layer weights are Xavier-initialized
		after ``post_init``.

		Args:
			config: ``NTTransgenicConfig`` instance with model hyperparameters.
			unlink: If True, untie the decoder embedding and LM head weights
				(default False keeps them tied).
		"""
		if not unlink:
			_tied_weights_keys = []
		super().__init__(config)
		self.transgenic = transgenicModelT5(config)
		self.gff_head = nn.Linear(config.d_model, config.vocab_size, bias=True)

		# Initialize weights and apply final processing
		self.post_init()
		self.initialize_weights()

	def get_encoder(self):
		return self.transgenic.get_encoder()

	def get_decoder(self):
		return self.transgenic.get_decoder()

	def resize_token_embeddings(self, new_num_tokens: int, pad_to_multiple_of: Optional[int] = None) -> nn.Embedding:
		new_embeddings = super().resize_token_embeddings(new_num_tokens, pad_to_multiple_of)
		self._resize_final_logits_bias(new_embeddings.weight.shape[0])
		return new_embeddings

	def _resize_final_logits_bias(self, new_num_tokens: int) -> None:
		old_num_tokens = self.final_logits_bias.shape[-1]
		if new_num_tokens <= old_num_tokens:
			new_bias = self.final_logits_bias[:, :new_num_tokens]
		else:
			extra_bias = torch.zeros((1, new_num_tokens - old_num_tokens), device=self.final_logits_bias.device)
			new_bias = torch.cat([self.final_logits_bias, extra_bias], dim=1)
		self.register_buffer("final_logits_bias", new_bias)

	def get_output_embeddings(self):
		return self.gff_head

	def set_output_embeddings(self, new_embeddings):
		self.gff_head = new_embeddings
	
	def initialize_weights(self):
		for m in self.transgenic.decoder.modules():
			if isinstance(m, nn.Linear):
				nn.init.xavier_uniform_(m.weight)
				if m.bias is not None:
					nn.init.constant_(m.bias, 0)

	def forward(
		self,
		input_ids: Optional[torch.LongTensor] = None,
		attention_mask: Optional[torch.Tensor] = None,
		decoder_input_ids: Optional[torch.LongTensor] = None,
		decoder_attention_mask: Optional[torch.LongTensor] = None,
		head_mask: Optional[torch.Tensor] = None,
		decoder_head_mask: Optional[torch.Tensor] = None,
		cross_attn_head_mask: Optional[torch.Tensor] = None,
		encoder_outputs: Optional[Tuple[Tuple[torch.FloatTensor]]] = None,
		global_attention_mask: Optional[torch.FloatTensor] = None,
		past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None,
		inputs_embeds: Optional[torch.FloatTensor] = None,
		decoder_inputs_embeds: Optional[torch.FloatTensor] = None,
		labels: Optional[torch.LongTensor] = None,
		use_cache: Optional[bool] = None,
		output_attentions: Optional[bool] = None,
		output_hidden_states: Optional[bool] = None,
		return_dict: Optional[bool] = None,
	) -> Union[Tuple[torch.Tensor], LEDSeq2SeqLMOutput]:
		r"""
		labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
			Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
			config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
			(masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

		Returns:

		Conditional generation example:

		```python
		>>> from transformers import AutoTokenizer, LEDForConditionalGeneration

		>>> tokenizer = AutoTokenizer.from_pretrained("allenai/led-base-16384")
		>>> TXT = "My friends are <mask> but they eat too many carbs."

		>>> model = LEDForConditionalGeneration.from_pretrained("allenai/led-base-16384")
		>>> input_ids = tokenizer([TXT], return_tensors="pt")["input_ids"]

		>>> prediction = model.generate(input_ids)[0]
		>>> print(tokenizer.decode(prediction, skip_special_tokens=True))
		```"""
		return_dict = return_dict if return_dict is not None else self.config.use_return_dict

		if labels is not None:
			if use_cache:
				print("The `use_cache` argument is changed to `False` since `labels` is provided.", file=sys.stderr)
			use_cache = False
			if decoder_input_ids is None and decoder_inputs_embeds is None:
				decoder_input_ids = shift_tokens_right(
					labels, self.config.pad_token_id, self.config.decoder_start_token_id
				)
		
		outputs = self.transgenic(
			input_ids,
			attention_mask=attention_mask,
			decoder_input_ids=decoder_input_ids,
			decoder_attention_mask=decoder_attention_mask,
			encoder_outputs=encoder_outputs,
			global_attention_mask=global_attention_mask,
			head_mask=head_mask,
			decoder_head_mask=decoder_head_mask,
			cross_attn_head_mask=cross_attn_head_mask,
			past_key_values=past_key_values,
			inputs_embeds=inputs_embeds,
			decoder_inputs_embeds=decoder_inputs_embeds,
			use_cache=use_cache,
			output_attentions=output_attentions,
			output_hidden_states=output_hidden_states,
			return_dict=return_dict,
		)
		lm_logits = self.gff_head(outputs[0])

		if not return_dict:
			output = (lm_logits,) + outputs[1:]
			return ((masked_lm_loss,) + output) if masked_lm_loss is not None else output

		masked_lm_loss = None
		if labels is not None:
			#weights = torch.ones(50262).to(lm_logits.device)
			#weights[262:] = 2
			loss_fct = nn.CrossEntropyLoss()
			masked_lm_loss = loss_fct(lm_logits.view(-1, self.config.vocab_size), labels.view(-1))
			#masked_lm_loss = HybridLoss(lm_logits.view(-1, self.config.vocab_size), labels.view(-1))
			#loss_fct = HybridSequenceLoss()
			#masked_lm_loss = loss_fct(lm_logits, labels)

		return LEDSeq2SeqLMOutput(
			loss=masked_lm_loss,
			logits=lm_logits,
			past_key_values=outputs.past_key_values,
			decoder_hidden_states=outputs.decoder_hidden_states,
			decoder_attentions=outputs.decoder_attentions,
			cross_attentions=outputs.cross_attentions,
			encoder_last_hidden_state=outputs.encoder_last_hidden_state,
			encoder_hidden_states=outputs.encoder_hidden_states,
			encoder_attentions=outputs.encoder_attentions,
			encoder_global_attentions=outputs.encoder_global_attentions,
			segmentation_logits=outputs.segmentation_logits,
		)

	def prepare_inputs_for_generation(
		self,
		decoder_input_ids,
		past_key_values=None,
		attention_mask=None,
		global_attention_mask=None,
		head_mask=None,
		decoder_head_mask=None,
		cross_attn_head_mask=None,
		use_cache=None,
		encoder_outputs=None,
		**kwargs,
	):
		"""Prepare model inputs for autoregressive generation (T5 variant).

		Identical to the LED variant: when cached key/value states are
		available, only the last decoder token is retained to avoid
		redundant computation.

		Returns:
			dict: Keyword arguments to be passed to ``forward()``.
		"""
		# cut decoder_input_ids if past is used
		if past_key_values is not None:
			decoder_input_ids = decoder_input_ids[:, -1:]

		return {
			"input_ids": None,  # encoder_outputs is defined. input_ids not needed
			"encoder_outputs": encoder_outputs,
			"past_key_values": past_key_values,
			"decoder_input_ids": decoder_input_ids,
			"attention_mask": attention_mask,
			"global_attention_mask": global_attention_mask,
			"head_mask": head_mask,
			"decoder_head_mask": decoder_head_mask,
			"cross_attn_head_mask": cross_attn_head_mask,
			"use_cache": use_cache,  # change this to avoid caching (presumably for debugging)
		}

	def prepare_decoder_input_ids_from_labels(self, labels: torch.Tensor):
		"""Create decoder input IDs from labels by shifting them right.

		Args:
			labels: Target token IDs of shape ``(batch_size, seq_len)``.

		Returns:
			Right-shifted label IDs suitable for decoder input.
		"""
		return shift_tokens_right(labels, self.config.pad_token_id, self.config.decoder_start_token_id)

	@staticmethod
	def _reorder_cache(past_key_values, beam_idx):
		"""Reorder cached key/value states for beam search (T5 variant).

		Reindexes cached decoder self-attention states to match the new
		beam ordering. Cross-attention states are unchanged across beams.

		Args:
			past_key_values: Tuple of cached layer states from the decoder.
			beam_idx: Index tensor mapping new beam positions to old ones.

		Returns:
			Reordered ``past_key_values`` tuple.
		"""
		reordered_past = ()
		for layer_past in past_key_values:
			# cached cross_attention states don't have to be reordered -> they are always the same
			reordered_past += (
				tuple(past_state.index_select(0, beam_idx.to(past_state.device)) for past_state in layer_past[:2])
				+ layer_past[2:],
			)
		return reordered_past


class TransgenicWithValueHead(AutoModelForSeq2SeqLMWithValueHead):
	def __init__(self, base_model):
		"""Initialize the RLHF value-head wrapper for TransGenic.

		Extends ``AutoModelForSeq2SeqLMWithValueHead`` from the TRL library
		by adding a scalar value head on top of the seq2seq model for
		reinforcement learning from human feedback (RLHF) training.
		Explicitly sets ``is_peft_model = False`` to avoid PEFT-related
		code paths in TRL.

		Args:
			base_model: A pre-trained ``transgenicForConditionalGeneration``
				(or T5 variant) model instance.
		"""
		super().__init__(base_model)
		self.is_peft_model = False

class HausdorffDistanceLoss(nn.Module):
	def __init__(self, alpha=0.01):
		"""Initialize the Hausdorff distance-based boundary loss.

		The loss encourages predicted segmentation boundaries to align with
		ground-truth boundaries by computing a Chamfer-like average distance
		between boundary point sets, scaled by ``alpha``.

		Args:
			alpha: Scaling factor applied to the final Hausdorff loss
				(default 0.01 to keep it small relative to BCE loss).
		"""
		super(HausdorffDistanceLoss, self).__init__()
		self.alpha = alpha

	def forward(self, pred, target):
		"""
		Forward pass to calculate the Hausdorff distance-based loss.
		Args:
		- pred (Tensor): Predicted segmentation output (logits) of shape (N, C, H, W).
		- target (Tensor): Ground truth labels of shape (N, C, H, W) for multilabel.
		
		Returns:
		- hausdorff_loss (Tensor): The Hausdorff distance-based loss value.
		"""
		# Convert logits to probabilities, and threshold to binary predictions
		pred = torch.nn.functional.softmax(pred, dim=-1)[...,0][:,:,(0,2,3,4,5,6,7)]
		pred_bin = (pred > 0.5).float()
		target_bin = target[:,:,(0,2,3,4,5,6,7)].float()

		# Initialize loss
		hausdorff_loss = 0.0
		
		# Calculate Hausdorff loss per class (C classes)
		for c in range(pred_bin.shape[2]):
			pred_boundaries = self._extract_boundaries(pred_bin[:, :, c])
			target_boundaries = self._extract_boundaries(target_bin[:, :, c])
			
			# Compute the pairwise distance between the boundary points
			d_pred_to_target = self._pairwise_distance(pred_boundaries, target_boundaries)
			d_target_to_pred = self._pairwise_distance(target_boundaries, pred_boundaries)

			# Add the Chamfer-like average distance for class `c`
			hausdorff_loss += torch.mean(d_pred_to_target) + torch.mean(d_target_to_pred)
		
		# Average over all classes (optional depending on how you want to combine class losses)
		hausdorff_loss /= pred_bin.shape[2]
		
		return hausdorff_loss * self.alpha

	def _extract_boundaries(self, binary_sequence):
		"""
		Extracts boundary points from a binary sequence mask using gradient differences.
		Args:
		- binary_sequence (Tensor): Binary segmentation map of shape (batch, sequence).
		
		Returns:
		- boundary_points (Tensor): Boundary point indices (batch, sequence, 1).
		"""
		# Approximate boundary extraction using 1D gradient (difference between neighboring points)
		grad = torch.abs(binary_sequence[:, 1:] - binary_sequence[:, :-1])
		boundary_points = (grad > 0).nonzero(as_tuple=False)  # Get indices where gradient indicates boundary

		return boundary_points

	def _pairwise_distance(self, points1, points2):
		"""
		Compute the pairwise Euclidean distance between two sets of 1D points.
		Args:
		- points1 (Tensor): First set of boundary points (batch, sequence, 1).
		- points2 (Tensor): Second set of boundary points (batch, sequence, 1).
		
		Returns:
		- dists (Tensor): Pairwise distances between points.
		"""
		if len(points1) == 0 or len(points2) == 0:
			return torch.zeros(1, device=points1.device)  # Return 0 if no boundary points exist
		
		# Compute pairwise distances between all points in the two sets
		dists = torch.cdist(points1.float(), points2.float(), p=2)
		
		# For each point in points1, find the minimum distance to points2
		min_dists, _ = torch.min(dists, dim=1)

		return min_dists

# Combined Loss: BCEWithLogits + Hausdorff Loss for DNA Segmentation
class BoundaryLoss(nn.Module):
	def __init__(self, alpha=0.01, beta=1.0, numSegClasses=14, device=torch.device("cuda")):
		"""
		Initializes the combined loss function for DNA segmentation.
		Args:
		- alpha (float): Weight for Hausdorff loss.
		- beta (float): Weight for Binary Cross-Entropy loss.
		"""
		super(BoundaryLoss, self).__init__()
		self.hausdorff_loss = HausdorffDistanceLoss(alpha)
		
		# Define weight of positive splice junction classes to counteract class imbalance
		pos_weight = torch.ones(numSegClasses)
		pos_weight[[4, 5]] = 7.0
		pos_weight = pos_weight.to(device)

		# Define per-nucleotide weights to focus on basic genic features
		weight = torch.Tensor((5.0, 0.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
		weight = weight.to(device)

		# Define the loss function with pos_weight
		self.bce_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight, weight=weight)  # For multilabel classification
		self.beta = beta

	def forward(self, pred, target):
		"""
		Forward pass to calculate the combined loss.
		Args:
		- pred (Tensor): Predicted logits from the model (batch, sequence, num_classes).
		- target (Tensor): Ground truth labels (batch, sequence, num_classes).
		
		Returns:
		- combined_loss (Tensor): Weighted sum of BCE and Hausdorff losses.
		"""
		# BCEWithLogitsLoss expects the target in the same shape as the prediction
		bce_loss = self.bce_loss(pred[...,0], target)
		
		# Hausdorff Loss for boundary accuracy
		hausdorff_loss = self.hausdorff_loss(pred, target)

		# Combine the two losses with specified weights
		combined_loss = bce_loss * self.beta + hausdorff_loss
		return combined_loss
	
#def numeric_token_loss(logits, label):
#	digit_tokens = {'0': 4, '1': 5, '2': 6, '3': 7,'4': 8, '5': 9, '6': 10, '7': 11, '8': 12, '9': 13}
#	digit_token_ids = {digit_tokens[k]:k for k in digit_tokens}
#	digit_values = torch.tensor([int(token) for token in digit_tokens], dtype=torch.float32, device=logits.device)
#	
#	# Find contigous digits representing a number
#	digit_positions = [i for i, token in enumerate(label.tolist()) if token in digit_token_ids.keys()] 
#	contiguous_digits = []
#	number = []
#	for j,i in enumerate(digit_positions):
#		if j == 0: 
#			number.append(i)
#		elif i-1 == digit_positions[j-1]:
#			number.append(i)
#		else:
#			contiguous_digits.append(number)
#			number = [i]
#	if number:
#		contiguous_digits.append(number)
#	
#	numeric_loss = torch.tensor(0.0, device=logits.device)
#	for number in contiguous_digits:
#		number_logits = logits[number]																		# Extract digit logits and target digits
#		label_digits = label[number]
		
		#number_logits_max = number_logits.max(dim=-1, keepdim=True)[0]
		#number_logits_stable = number_logits - number_logits_max
#		digit_probs = torch.softmax(number_logits, dim=-1)[:, list(digit_token_ids.keys())] 			# Convert logits to probabilities
#		
#		expected_digits = (digit_probs * digit_values).sum(dim=-1) 											# Expected digit values
#		predicted_number = (expected_digits * (10 ** torch.arange(len(expected_digits) - 1, -1, -1).to(expected_digits.device))).sum() # Compute predicted number
#		target_number = int(''.join([str(digit_token_ids[d.item()]) for d in label_digits])) 				# Compute target number
#		numeric_loss += (predicted_number - target_number).abs()  								# Compute numeric loss
#	if torch.isnan(numeric_loss):
#		pass
#	return numeric_loss/(len(contiguous_digits)+1e-8)

def numeric_token_loss(logits, label):
	"""Compute a soft numeric distance loss for number-valued tokens.

	For each position in ``label`` that corresponds to a numeric token
	(IDs 262 through 50261, representing integer values 0 through 49999),
	this function computes the expected numeric value from the model's
	softmax distribution over the numeric token IDs and penalizes the
	absolute difference from the true numeric value. This encourages the
	model to predict numbers that are numerically close to the target,
	even when the exact token is wrong.

	Args:
		logits: Model output logits for a single sequence, shape
			``(seq_len, vocab_size)``.
		label: Ground-truth token IDs for a single sequence, shape
			``(seq_len,)``.

	Returns:
		Scalar tensor with the mean absolute numeric error across all
		numeric token positions (zero if no numeric tokens are present).
	"""
	# Map string integers "0".."49999" to token IDs 262..50261 (offset by 262 in the vocabulary)
	digit_tokens = {str(i):i+262 for i in range(0,50000)}
	# Reverse mapping: token ID -> string integer value
	digit_token_ids = {digit_tokens[k]:k for k in digit_tokens}
	# Tensor of numeric values [0, 1, 2, ..., 49999] for computing the expected value
	digit_values = torch.tensor([int(token) for token in digit_tokens], dtype=torch.float32, device=logits.device)

	# Find all positions in the label sequence that contain numeric tokens
	digit_positions = [i for i, token in enumerate(label.tolist()) if token in digit_token_ids.keys()]

	numeric_loss = torch.tensor(0.0, device=logits.device)
	for number in digit_positions:
		number_logits = logits[number]								# Extract logits at this numeric position
		label_digits = label[number]								# Ground-truth token ID at this position
		# Softmax over all numeric token IDs to get probability distribution over numeric values
		digit_probs = torch.softmax(number_logits, dim=-1)[list(digit_token_ids.keys())]

		# Compute expected numeric value as weighted sum: sum(prob_i * value_i)
		expected_digits = (digit_probs * digit_values).sum(dim=-1)
		# Convert token ID back to numeric value by subtracting the vocabulary offset
		target_number = label_digits -262
		# Accumulate absolute error between predicted and target numeric values
		numeric_loss += (expected_digits - target_number).abs()
	# Guard against NaN (can occur with degenerate inputs); leave loss unchanged
	if torch.isnan(numeric_loss):
		pass
	# Normalize by number of numeric positions (epsilon avoids division by zero)
	return numeric_loss/(len(digit_positions)+1e-8)

# Total loss
def HybridLoss(logits, label, alpha=1, beta=0.01):
	"""Compute a combined cross-entropy and numeric token loss.

	Blends the standard cross-entropy loss (for all tokens) with a soft
	numeric distance penalty (for numeric tokens only) to encourage both
	exact token accuracy and numerical proximity in the predicted GFF
	coordinate values.

	Args:
		logits: Flattened model logits of shape ``(batch * seq_len, vocab_size)``.
		label: Flattened ground-truth token IDs of shape ``(batch * seq_len,)``.
		alpha: Weight for the cross-entropy component (default 1).
		beta: Weight for the numeric token loss component (default 0.01).

	Returns:
		Scalar tensor with the weighted sum of the two loss terms.
	"""
	ce_loss = nn.CrossEntropyLoss()
	return alpha * ce_loss(logits, label) + beta * numeric_token_loss(logits, label)