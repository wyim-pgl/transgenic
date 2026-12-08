"""Regression tests for Issue #81 fixes across tokenizers, models, scripts, and utils."""
import ast
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_pure_module(mod_name, rel_path, needs_torch_stub=False, needs_tf_stub=False):
    """Load a module directly by path, stubbing torch/transformers only if missing."""
    path = ROOT / rel_path
    try:
        import torch  # noqa: F401
        has_torch = True
    except ImportError:
        has_torch = False
    try:
        import transformers  # noqa: F401
        has_tf = True
    except ImportError:
        has_tf = False

    if (not needs_torch_stub or has_torch) and (not needs_tf_stub or has_tf) and has_torch and has_tf:
        if str(ROOT / "src") not in sys.path:
            sys.path.insert(0, str(ROOT / "src"))
        return importlib.import_module(mod_name)

    saved = {}
    to_restore = [
        "torch",
        "transformers",
        "transgenic",
        "transgenic.utils",
        "transgenic.utils.gsf",
        "transgenic.utils.sequence",
        "transgenic.utils.postprocess",
        "transgenic.model",
        "transgenic.model.tokenization_transgenic",
    ]
    for name in to_restore:
        saved[name] = sys.modules.get(name)

    def _pkg(name, pkg_path):
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(pkg_path)]
        sys.modules[name] = pkg
        return pkg

    def _exec(name, file_path):
        spec = importlib.util.spec_from_file_location(name, str(file_path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    try:
        if not has_torch:
            sys.modules["torch"] = types.ModuleType("torch")
        if not has_tf:
            mini_tf = types.ModuleType("transformers")

            class PreTrainedTokenizer:
                def __init__(self, **kwargs):
                    self.added_tokens_encoder = {}

            mini_tf.PreTrainedTokenizer = PreTrainedTokenizer
            sys.modules["transformers"] = mini_tf

        _pkg("transgenic", ROOT / "src/transgenic")
        _pkg("transgenic.utils", ROOT / "src/transgenic/utils")
        _pkg("transgenic.model", ROOT / "src/transgenic/model")
        if mod_name == "transgenic.utils.postprocess":
            _exec("transgenic.utils.sequence", ROOT / "src/transgenic/utils/sequence.py")
            _exec("transgenic.utils.gsf", ROOT / "src/transgenic/utils/gsf.py")
        return _exec(mod_name, path)
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


def _extract_func_from_script(rel_path, func_name):
    """Compile a single top-level function from a script without running module top-level code."""
    src = (ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(ROOT / rel_path))
    fn_node = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == func_name
    )
    mod_ast = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod_ast)
    ns = {}
    exec(compile(mod_ast, str(ROOT / rel_path), "exec"), ns)
    return ns[func_name], tree


# ---------------------------------------------------------------------------
# Item 3: tokenization_transgenic.py
# ---------------------------------------------------------------------------

def test_gff_tokenizer_v2_emits_iso_between_all_16_plus_transcripts():
    tok_mod = _load_pure_module(
        "transgenic.model.tokenization_transgenic",
        "src/transgenic/model/tokenization_transgenic.py",
        needs_tf_stub=True,
    )
    tok = tok_mod.GFFTokenizer(vocab_version="v2")

    # 17 transcripts: planning token must clamp at <tx15>, while <iso> must
    # appear between ALL 17 transcripts (16 times).
    txs = [f"CDS{i}" for i in range(1, 18)]
    feat = ";".join(f"{100 * i}|CDS{i}|{100 * i + 60}|+|A" for i in range(1, 18))
    gsf = f"{feat}>{';'.join(txs)}"

    tokens = tok._tokenize(gsf)
    assert "<tx15>" in tokens
    assert all(f"<tx{k}>" not in tokens for k in range(16, 20))
    assert tokens.count("<iso>") == 16
    assert tokens[-1] == "</s>"

    ids = [tok._convert_token_to_id(t) for t in tokens]
    assert all(0 <= tid < 288 for tid in ids)
    assert tok.vocab["<unk>"] not in ids

    roundtrip = tok.convert_tokens_to_string(ids[1:-1])
    assert roundtrip == gsf


def test_gff_tokenizer_v2_single_and_two_transcripts():
    tok_mod = _load_pure_module(
        "transgenic.model.tokenization_transgenic",
        "src/transgenic/model/tokenization_transgenic.py",
        needs_tf_stub=True,
    )
    tok = tok_mod.GFFTokenizer(vocab_version="v2")

    t1 = tok._tokenize("100|CDS1|200|+|A>CDS1")
    assert "<tx1>" in t1
    assert "<iso>" not in t1

    t2 = tok._tokenize("100|CDS1|200|+|A;300|CDS2|400|+|A>CDS1;CDS2")
    assert "<tx2>" in t2
    assert t2.count("<iso>") == 1


def test_gff_tokenizer_v3_many_transcripts_in_gene_block():
    tok_mod = _load_pure_module(
        "transgenic.model.tokenization_transgenic",
        "src/transgenic/model/tokenization_transgenic.py",
        needs_tf_stub=True,
    )
    tok = tok_mod.GFFTokenizer(vocab_version="v3")
    txs = ";".join(f"CDS{i}" for i in range(1, 17))
    block1 = f"100|CDS1|200|+|A>{txs}"
    block2 = "500|CDS1|600|+|A>CDS1"
    tokens = tok._tokenize(f"{block1}<gene>{block2}")
    assert tokens.count("<tx15>") == 1
    assert tokens.count("<tx1>") == 1
    assert tokens.count("<iso>") == 15
    assert tokens.count("<gene>") == 1


# ---------------------------------------------------------------------------
# Item 4: revision/scripts/fig3_infer_prompted.py
# ---------------------------------------------------------------------------

def test_fig3_infer_prompted_flip_rc_matches_fig3_infer_and_shifts_by_st():
    gsf_mod = _load_pure_module("transgenic.utils.gsf", "src/transgenic/utils/gsf.py")
    flip_prompted, tree_prompted = _extract_func_from_script(
        "revision/scripts/fig3_infer_prompted.py", "flip_rc"
    )
    flip_ref, _ = _extract_func_from_script("revision/scripts/fig3_infer.py", "flip_rc")

    st, fin = 10000, 16144
    # Feature in RC window [0, 6144) at [10, 100) on '+' strand
    lines = gsf_mod.gffString2GFF3("10|CDS1|100|+|A>CDS1", "Chr1", st, "GM=AT1G01010-rc")
    lines_with_comment = ["# header", ""] + lines

    out_prompted = flip_prompted(lines_with_comment, st, fin)
    out_ref = flip_ref(lines_with_comment, st, fin)
    assert out_prompted == out_ref
    assert len(out_prompted) == len(lines)

    for ln in out_prompted:
        fields = ln.split("\t")
        s, e = int(fields[3]), int(fields[4])
        # Coordinates must lie inside [st+1, fin] and represent [16045, 16134]
        assert st + 1 <= s <= e <= fin
        assert (s, e) == (16045, 16134)
        assert fields[6] == "-"

    # Verify write_pred calls flip_rc(lines, st, fin)
    write_pred_node = next(
        node for node in tree_prompted.body
        if isinstance(node, ast.FunctionDef) and node.name == "write_pred"
    )
    flip_calls = [
        node for node in ast.walk(write_pred_node)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "flip_rc"
    ]
    assert len(flip_calls) == 1
    assert [arg.id for arg in flip_calls[0].args] == ["lines", "st", "fin"]


# ---------------------------------------------------------------------------
# Item 5A & 5B: src/transgenic/utils/sequence.py
# ---------------------------------------------------------------------------

def test_scan_global_attention_tokens_uses_prev_plus_cur_order():
    seq_mod = _load_pure_module(
        "transgenic.utils.sequence",
        "src/transgenic/utils/sequence.py",
        needs_torch_stub=True,
    )
    vocab = {
        "<cls>": 0,
        "CCCCAG": 1,   # ends with AG
        "GTCCCC": 2,   # starts with GT -> prev+cur has AGGT
        "CCCCAC": 3,   # ends with AC
        "CTCCCC": 4,   # starts with CT -> prev+cur has ACCT (rev donor)
        "AAACTC": 5,   # ends with CTC
        "TGACAA": 6,   # starts with TGAC -> prev+cur has CTCTGAC (fwd branchpoint YNYURAY)
        "AAAGTC": 7,   # ends with GTC
        "AGAGAA": 8,   # starts with AGAG -> prev+cur has GTCAGAG (revComplement of CTCTGAC)
        "GGGGGG": 9,   # inert spacer that cannot form donor or branchpoint motifs
    }

    # Positive cross-boundary matches (prev + cur)
    for tok1, tok2 in [(1, 2), (3, 4), (5, 6), (7, 8)]:
        mask = seq_mod.scanGlobalAttentionTokens(vocab, [0, 9, tok1, tok2, 9], 24)[0]
        assert mask == [0, 0, 1, 1, 0], f"failed positive cross-boundary for {(tok1, tok2)}: {mask}"

    # Negative controls: reversed token pairs would ONLY match under buggy cur+prev!
    for tok1, tok2 in [(2, 1), (4, 3), (6, 5), (8, 7)]:
        mask = seq_mod.scanGlobalAttentionTokens(vocab, [0, 9, tok1, tok2, 9], 24)[0]
        assert mask == [0, 0, 0, 0, 0], f"false positive on reversed pair {(tok1, tok2)}: {mask}"


def test_validate_cds_checks_first_cds_after_utr_and_rejects_empty_cds_transcript():
    seq_mod = _load_pure_module(
        "transgenic.utils.sequence",
        "src/transgenic/utils/sequence.py",
        needs_torch_stub=True,
    )

    # Sequence layout: [0:10]=5'UTR, [10:19]=CDS1(ATGAAATTT), [19:28]=CDS2(CCCTGGTAG), [28:35]=3'UTR
    seq_plus = "A" * 10 + "ATGAAATTT" + "CCCTGGTAG" + "A" * 7
    valid_gsf = (
        "0|five_prime_UTR1|10|+|.;10|CDS1|19|+|A;19|CDS2|28|+|A;28|three_prime_UTR1|35|+|."
        ">five_prime_UTR1|CDS1|CDS2|three_prime_UTR1"
    )
    assert seq_mod.validateCDS(valid_gsf, seq_plus, "G1") == (True, None)

    # Bad start codon on CDS1 preceded by 5' UTR: previously skipped because i != 0
    bad_start_seq = "A" * 10 + "TTGAAATTT" + "CCCTGGTAG" + "A" * 7
    ok, msg = seq_mod.validateCDS(valid_gsf, bad_start_seq, "G1")
    assert ok is False and "Start codon missing" in msg

    # Minus strand with preceding UTR and missing RC stop codon at CDS1 start
    seq_minus_valid = "A" * 10 + "TTAAAATTT" + "CCCTGGCAT" + "A" * 7
    gsf_minus = (
        "0|three_prime_UTR1|10|-|.;10|CDS1|19|-|A;19|CDS2|28|-|A;28|five_prime_UTR1|35|-|."
        ">three_prime_UTR1|CDS1|CDS2|five_prime_UTR1"
    )
    assert seq_mod.validateCDS(gsf_minus, seq_minus_valid, "G2") == (True, None)
    seq_minus_bad = "A" * 10 + "GGGAAATTT" + "CCCTGGCAT" + "A" * 7
    ok, msg = seq_mod.validateCDS(gsf_minus, seq_minus_bad, "G2")
    assert ok is False and "Stop codon missing" in msg

    # Multi-transcript where transcript 1 is valid and transcript 2 has no CDS features
    seq_multi = "ATGAAATAA"
    gsf_empty_tx2 = "0|CDS1|9|+|A;0|five_prime_UTR1|3|+|.>CDS1;five_prime_UTR1"
    ok, msg = seq_mod.validateCDS(gsf_empty_tx2, seq_multi, "G3")
    assert ok is False and "No CDS" in msg


# ---------------------------------------------------------------------------
# Item 5C: src/transgenic/utils/postprocess.py
# ---------------------------------------------------------------------------

def test_postprocess_start_codons_per_cds_flag_and_start_clamp():
    pp_mod = _load_pure_module(
        "transgenic.utils.postprocess",
        "src/transgenic/utils/postprocess.py",
        needs_torch_stub=True,
    )

    # Multi-transcript: CDS1 has no seqFeature nearby (falls back to sequence ATG at 105),
    # while CDS2 DOES have a seqFeature start codon at 305.
    seq = ["N"] * 500
    seq[105:108] = list("ATG")
    seq[150:153] = list("TAA")
    seq[305:308] = list("ATG")
    seq[360:363] = list("TAA")
    seq_str = "".join(seq)

    gsf = "100|CDS1|153|+|A;300|CDS2|363|+|A>CDS1;CDS2"
    proc = pp_mod.PredictionProcessor(gsf, seq_str, probs=None)
    proc.seqFeatures = {"startCodons": [305], "stopCodons": [], "donors": [], "acceptors": []}
    proc.usedSeqFeatures = {"startCodons": [], "stopCodons": [], "donors": [], "acceptors": []}

    proc.checkStartCodons(buff=20, usingSeqFeature=True)

    assert proc.features[proc.feature_index_dict["CDS1"]][0] == "105"
    assert "start" in proc.feature_flag_dict["CDS1"]
    assert proc.features[proc.feature_index_dict["CDS2"]][0] == "305"
    assert "start" not in proc.feature_flag_dict["CDS2"]
    assert 305 in proc.usedSeqFeatures["startCodons"]

    # Boundary clamp: start < buff must NOT negatively index chromosome tail
    seq_near0 = list("NNATGCCCCC" + "N" * 180 + "ATGCCCCC")
    seq_near0_str = "".join(seq_near0)
    gsf_near0 = "10|CDS1|40|+|A>CDS1"
    proc_near0 = pp_mod.PredictionProcessor(gsf_near0, seq_near0_str, probs=None)
    proc_near0.checkStartCodons(buff=50, usingSeqFeature=False)
    assert proc_near0.features[proc_near0.feature_index_dict["CDS1"]][0] == "2"


def test_postprocess_stop_codons_per_cds_flag_and_start_clamp():
    pp_mod = _load_pure_module(
        "transgenic.utils.postprocess",
        "src/transgenic/utils/postprocess.py",
        needs_torch_stub=True,
    )

    # CDS1: start=100, end=150; no seqFeature stop near 150 -> falls back to TAA at 148..151 (end=151)
    # CDS2: start=300, end=351; seqFeature stop at 357 gives valid length 57 (div by 3)
    seq = ["N"] * 500
    seq[100:103] = list("ATG")
    seq[148:151] = list("TAA")
    seq[300:303] = list("ATG")
    seq[354:357] = list("TGA")
    seq_str = "".join(seq)

    gsf = "100|CDS1|150|+|A;300|CDS2|351|+|A>CDS1;CDS2"
    proc = pp_mod.PredictionProcessor(gsf, seq_str, probs=None)
    proc.seqFeatures = {"startCodons": [], "stopCodons": [357], "donors": [], "acceptors": []}
    proc.usedSeqFeatures = {"startCodons": [], "stopCodons": [], "donors": [], "acceptors": []}

    proc.checkStopCodons(buff=20, usingSeqFeature=True)

    assert proc.features[proc.feature_index_dict["CDS1"]][2] == "151"
    assert "stop" in proc.feature_flag_dict["CDS1"]
    assert proc.features[proc.feature_index_dict["CDS2"]][2] == "357"
    assert "stop" not in proc.feature_flag_dict["CDS2"]
    assert 357 in proc.usedSeqFeatures["stopCodons"]

    # Boundary clamp: stop < buff must NOT negatively index chromosome tail
    seq_near0 = list("NNNTAA" + "N" * 180 + "TAA")
    seq_near0_str = "".join(seq_near0)
    gsf_near0 = "0|CDS1|10|+|A>CDS1"
    proc_near0 = pp_mod.PredictionProcessor(gsf_near0, seq_near0_str, probs=None)
    proc_near0.checkStopCodons(buff=50, usingSeqFeature=False)
    assert proc_near0.features[proc_near0.feature_index_dict["CDS1"]][2] == "6"


# ---------------------------------------------------------------------------
# Items 1 & 2: Torch / Transformers model runtime tests (skipped if no torch)
# ---------------------------------------------------------------------------

def _make_tiny_hyena_model(mod_name, unlink=False):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch.nn as nn
    from transformers import AutoConfig, AutoModel
    from transformers.modeling_outputs import BaseModelOutput

    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    from transgenic.model.configuration_transgenic import HyenaTransgenicConfig

    mod = importlib.import_module(mod_name)
    cfg = HyenaTransgenicConfig(
        vocab_size=288,
        d_model=16,
        encoder_d_model=16,
        decoder_d_model=32,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        attention_window=[4],
        max_encoder_position_embeddings=64,
        max_decoder_position_embeddings=32,
        max_encoder_seqlen=64,
        encoder_n_layer=1,
        load_pretrained_encoder=False,
    )

    class _DummyHyenaCfg:
        max_seq_len = 64
        d_model = 16
        n_layer = 1

    class _DummyHyena(nn.Module):
        def __init__(self, d_model):
            super().__init__()
            self.emb = nn.Embedding(32, d_model)

        def forward(self, input_ids):
            return BaseModelOutput(last_hidden_state=self.emb(input_ids), hidden_states=None)

    orig_cfg_fp = AutoConfig.from_pretrained
    orig_mdl_fc = AutoModel.from_config
    try:
        AutoConfig.from_pretrained = staticmethod(lambda *a, **kw: _DummyHyenaCfg())
        AutoModel.from_config = staticmethod(lambda c, **kw: _DummyHyena(c.d_model))
        model = mod.transgenicForConditionalGeneration(cfg, unlink=unlink)
    finally:
        AutoConfig.from_pretrained = orig_cfg_fp
        AutoModel.from_config = orig_mdl_fc

    model.eval()
    return torch, mod, model


@pytest.mark.parametrize(
    "mod_name",
    [
        "transgenic.model.modeling_HyenaTransgenic",
        "transgenic.model.modeling_HeynaTransgenic",
    ],
)
def test_hyena_and_heyna_return_dict_false_forward(mod_name):
    torch, mod, model = _make_tiny_hyena_model(mod_name, unlink=False)
    torch.manual_seed(0)

    input_ids = torch.randint(0, 16, (2, 12))
    attention_mask = torch.ones_like(input_ids)
    labels = torch.tensor([[0, 4, 22, 17, 2], [0, 5, 22, 21, 2]])

    # Base transgenicModel.forward with return_dict=False
    base_dict = model.transgenic(
        input_ids=input_ids,
        attention_mask=attention_mask,
        decoder_input_ids=labels,
        return_dict=True,
        use_cache=False,
    )
    base_tup = model.transgenic(
        input_ids=input_ids,
        attention_mask=attention_mask,
        decoder_input_ids=labels,
        return_dict=False,
        use_cache=False,
    )
    assert isinstance(base_tup, tuple)
    assert torch.allclose(base_tup[0], base_dict.last_hidden_state)

    # Full LM forward with labels=None and return_dict=False (no UnboundLocalError)
    out_nolab_dict = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        decoder_input_ids=labels,
        labels=None,
        return_dict=True,
        use_cache=False,
    )
    out_nolab_tup = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        decoder_input_ids=labels,
        labels=None,
        return_dict=False,
        use_cache=False,
    )
    assert isinstance(out_nolab_tup, tuple)
    assert torch.allclose(out_nolab_tup[0], out_nolab_dict.logits)

    # Full LM forward with labels and return_dict=False returns (loss, logits, ...)
    out_lab_dict = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        return_dict=True,
    )
    out_lab_tup = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        return_dict=False,
    )
    assert isinstance(out_lab_tup, tuple)
    assert torch.allclose(out_lab_tup[0], out_lab_dict.loss)
    assert torch.allclose(out_lab_tup[1], out_lab_dict.logits)

    # Hyena model also supports transcript_counts with return_dict=False
    if mod_name.endswith("modeling_HyenaTransgenic"):
        tc = torch.tensor([1.0, 2.0])
        out_tc_dict = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            transcript_counts=tc,
            return_dict=True,
        )
        out_tc_tup = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            transcript_counts=tc,
            return_dict=False,
        )
        assert isinstance(out_tc_tup, tuple)
        assert torch.allclose(out_tc_tup[0], out_tc_dict.loss)

    # Guard past_key_values tuple conversion when decoder returns a legacy-convertible cache
    orig_decoder = model.transgenic.decoder

    class _CacheObj:
        def to_legacy_cache(self):
            return (("legacy_k", "legacy_v"),)

    class _TupleCacheDecoder(torch.nn.Module):
        def forward(self, **kwargs):
            return (torch.zeros(2, 5, model.config.decoder_d_model), _CacheObj())

    try:
        model.transgenic.decoder = _TupleCacheDecoder()
        cached_tup = model.transgenic(
            input_ids=input_ids,
            attention_mask=attention_mask,
            decoder_input_ids=labels,
            return_dict=False,
            use_cache=True,
        )
        assert isinstance(cached_tup, tuple)
        assert cached_tup[1] == (("legacy_k", "legacy_v"),)
    finally:
        model.transgenic.decoder = orig_decoder


@pytest.mark.parametrize(
    "mod_name",
    [
        "transgenic.model.modeling_HyenaTransgenic",
        "transgenic.model.modeling_HeynaTransgenic",
    ],
)
def test_hyena_and_heyna_unlink_weight_tying_and_save_pretrained(mod_name, tmp_path):
    _, mod, tied_model = _make_tiny_hyena_model(mod_name, unlink=False)
    assert tied_model.lm_head.weight is tied_model.transgenic.decoder_embed_tokens.weight
    assert tied_model._tied_weights_keys == ["transgenic.decoder_embed_tokens.weight", "lm_head.weight"]

    _, _, unlinked_model = _make_tiny_hyena_model(mod_name, unlink=True)
    assert unlinked_model._tied_weights_keys == []
    assert unlinked_model.lm_head.weight is not unlinked_model.transgenic.decoder_embed_tokens.weight
    # Class attribute must stay intact so subsequent unlink=False instances stay tied
    assert mod.transgenicForConditionalGeneration._tied_weights_keys == [
        "transgenic.decoder_embed_tokens.weight",
        "lm_head.weight",
    ]
    _, _, tied_again = _make_tiny_hyena_model(mod_name, unlink=False)
    assert tied_again.lm_head.weight is tied_again.transgenic.decoder_embed_tokens.weight

    # save_pretrained must succeed for unlinked models without shared-tensor error
    unlinked_model.save_pretrained(tmp_path / "unlinked")
    tied_model.save_pretrained(tmp_path / "tied")


def test_nt_segmented_sequence_embeddings_accepts_1d_unbatched_inputs():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch.nn as nn
    from transformers import AutoConfig, AutoModelForMaskedLM, EsmConfig

    saved = {k: sys.modules.get(k) for k in ("configuration_transgenic", "trl", "modeling_NTTransgenic_test")}
    try:
        try:
            import configuration_transgenic  # noqa: F401
        except ImportError:
            cfg_mod = types.ModuleType("configuration_transgenic")

            class NTTransgenicConfig:
                pass

            cfg_mod.NTTransgenicConfig = NTTransgenicConfig
            sys.modules["configuration_transgenic"] = cfg_mod
        try:
            import trl  # noqa: F401
        except ImportError:
            trl_mod = types.ModuleType("trl")

            class AutoModelForSeq2SeqLMWithValueHead:
                pass

            trl_mod.AutoModelForSeq2SeqLMWithValueHead = AutoModelForSeq2SeqLMWithValueHead
            sys.modules["trl"] = trl_mod

        spec = importlib.util.spec_from_file_location(
            "modeling_NTTransgenic_test",
            str(ROOT / "src/transgenic/model/modeling_NTTransgenic.py"),
        )
        nt_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(nt_mod)
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev

    esm_cfg = EsmConfig(
        vocab_size=16,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=1,
        intermediate_size=16,
    )

    class _DummyEsm(nn.Module):
        def forward(self, input_ids, attention_mask=None, encoder_attention_mask=None, output_hidden_states=True):
            b, l = input_ids.shape
            return {"hidden_states": [torch.ones(b, l, 8)]}

    orig_cfg_fp = AutoConfig.from_pretrained
    orig_mlm_fp = AutoModelForMaskedLM.from_pretrained
    try:
        AutoConfig.from_pretrained = staticmethod(lambda *a, **kw: esm_cfg)
        AutoModelForMaskedLM.from_pretrained = staticmethod(lambda *a, **kw: _DummyEsm())
        enc = nt_mod.segmented_sequence_embeddings("dummy", None, numSegClasses=14, do_segment=False)
    finally:
        AutoConfig.from_pretrained = orig_cfg_fp
        AutoModelForMaskedLM.from_pretrained = orig_mlm_fp

    ids_1d = torch.randint(0, 16, (1024,))
    mask_1d = torch.ones(1024, dtype=torch.long)

    out = enc(ids_1d, attention_mask=mask_1d)
    assert out["inputs_embeds"].shape == (1, 1024, 768)
    assert out["attention_mask"].shape == (1, 1024)

    out_nomask = enc(ids_1d)
    assert out_nomask["inputs_embeds"].shape == (1, 1024, 768)
    assert out_nomask["attention_mask"].shape == (1, 1024)
