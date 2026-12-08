"""Grammar-constrained decoding (protocol A24 & issue #48)."""
import ast
import importlib.util
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
g = types.ModuleType("gsf_grammar"); g.__file__ = str(ROOT / "src/transgenic/utils/gsf_grammar.py"); sys.modules["gsf_grammar"] = g
exec(compile(Path(g.__file__).read_text(), g.__file__, "exec"), g.__dict__)

W = 6144


def toks(s):
    return ["<s>"] + s.split()


def _make_mini_torch():
    """Minimal numpy-backed torch tensor surface for running LogitsProcessor in torch-free test envs."""
    class MiniTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr)

        @property
        def shape(self):
            return self._arr.shape

        def tolist(self):
            return self._arr.tolist()

        def __getitem__(self, item):
            val = self._arr[item]
            return MiniTensor(val) if isinstance(val, np.ndarray) else val

        def __setitem__(self, key, value):
            if isinstance(key, tuple) and len(key) == 2 and isinstance(key[1], list) and len(key[1]) == 0:
                return
            self._arr[key] = value._arr if isinstance(value, MiniTensor) else value

        def __add__(self, other):
            rhs = other._arr if isinstance(other, MiniTensor) else other
            return MiniTensor(self._arr + rhs)

    def tensor(data, dtype=None):
        return MiniTensor(np.array(data, dtype=dtype if dtype is not None else np.int64))

    def zeros(*shape, dtype=None):
        dims = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        return MiniTensor(np.zeros(dims, dtype=dtype if dtype is not None else np.float32))

    def full_like(t, fill_value):
        return MiniTensor(np.full_like(t._arr, fill_value))

    def equal(a, b):
        aa = a._arr if isinstance(a, MiniTensor) else np.asarray(a)
        bb = b._arr if isinstance(b, MiniTensor) else np.asarray(b)
        return aa.shape == bb.shape and bool(np.array_equal(aa, bb, equal_nan=False))

    mod = types.ModuleType("torch")
    mod.Tensor = MiniTensor
    mod.LongTensor = MiniTensor
    mod.FloatTensor = MiniTensor
    mod.float32 = np.float32
    mod.int64 = np.int64
    mod.tensor = tensor
    mod.zeros = zeros
    mod.full_like = full_like
    mod.equal = equal
    return mod


def _load_decoding_stack():
    """Load constrained decoding modules + GFFTokenizer using real torch/transformers when present."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        if str(ROOT / "src") not in sys.path:
            sys.path.insert(0, str(ROOT / "src"))
        from transgenic.model.constrained_decoding import GSFGrammarLogitsProcessor
        from transgenic.model.constrained_decoding_txnum import GSFGrammarTxnumLogitsProcessor
        from transgenic.model.tokenization_transgenic import GFFTokenizer
        from transgenic.utils import gsf_grammar as real_g, gsf_grammar_txnum as real_g_tx
        return torch, GSFGrammarLogitsProcessor, GSFGrammarTxnumLogitsProcessor, GFFTokenizer, real_g, real_g_tx
    except ImportError:
        pass

    saved = {
        name: sys.modules.get(name)
        for name in (
            "torch",
            "transformers",
            "transgenic",
            "transgenic.utils",
            "transgenic.utils.gsf_grammar",
            "transgenic.utils.gsf_grammar_txnum",
            "transgenic.model",
            "transgenic.model.tokenization_transgenic",
            "transgenic.model.constrained_decoding",
            "transgenic.model.constrained_decoding_txnum",
        )
    }
    mini_torch = _make_mini_torch()
    mini_tf = types.ModuleType("transformers")

    class LogitsProcessor:
        pass

    class PreTrainedTokenizer:
        def __init__(self, **kwargs):
            self.added_tokens_encoder = {}

    mini_tf.LogitsProcessor = LogitsProcessor
    mini_tf.PreTrainedTokenizer = PreTrainedTokenizer

    def _pkg(name, path):
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(path)]
        sys.modules[name] = pkg
        return pkg

    def _exec_mod(name, path):
        spec = importlib.util.spec_from_file_location(name, str(path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    try:
        sys.modules["torch"] = mini_torch
        sys.modules["transformers"] = mini_tf
        _pkg("transgenic", ROOT / "src/transgenic")
        _pkg("transgenic.utils", ROOT / "src/transgenic/utils")
        _pkg("transgenic.model", ROOT / "src/transgenic/model")
        real_g = _exec_mod("transgenic.utils.gsf_grammar", ROOT / "src/transgenic/utils/gsf_grammar.py")
        real_g_tx = _exec_mod("transgenic.utils.gsf_grammar_txnum", ROOT / "src/transgenic/utils/gsf_grammar_txnum.py")
        tok_mod = _exec_mod("transgenic.model.tokenization_transgenic", ROOT / "src/transgenic/model/tokenization_transgenic.py")
        cd_mod = _exec_mod("transgenic.model.constrained_decoding", ROOT / "src/transgenic/model/constrained_decoding.py")
        cd_tx_mod = _exec_mod("transgenic.model.constrained_decoding_txnum", ROOT / "src/transgenic/model/constrained_decoding_txnum.py")
        return (
            mini_torch,
            cd_mod.GSFGrammarLogitsProcessor,
            cd_tx_mod.GSFGrammarTxnumLogitsProcessor,
            tok_mod.GFFTokenizer,
            real_g,
            real_g_tx,
        )
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


def test_start_digits_bounded_by_window_and_monotone():
    a = g.allowed_next(toks(""), W)
    assert "1" in a and "CDS1" not in a and "</s>" not in a
    a = g.allowed_next(toks("6 1"), W)           # 61.. can still become 6100 < 6143
    assert "0" in a and "CDS1" in a
    a = g.allowed_next(toks("6 1 4"), W)         # 614x must stay < 6143
    assert "3" not in a and "2" in a


def test_feature_names_follow_first_use_numbering_and_caps():
    a = g.allowed_next(toks("1 0"), W)
    assert {"CDS1", "five_prime_UTR1", "three_prime_UTR1"} <= a and "CDS2" not in a
    a = g.allowed_next(toks("0 CDS1 5 0 + A ; 1 0 0"), W)
    assert "CDS2" in a and "CDS1" not in a


def test_end_must_exceed_start_and_strand_is_consistent():
    a = g.allowed_next(toks("1 0 0 CDS1 1 0 0"), W)      # end == start -> must add another digit
    assert "+" not in a and "0" in a
    a = g.allowed_next(toks("1 0 0 CDS1 2 0 0"), W)
    assert {"+", "-"} <= a                                # strand may follow (more digits are still possible too)
    a = g.allowed_next(toks("1 0 0 CDS1 2 0 0 + A ; 3 0 0 CDS2 4 0 0"), W)
    assert "+" in a and "-" not in a                      # second feature cannot flip strand


def test_phase_letters_depend_on_feature_type():
    assert g.allowed_next(toks("1 0 0 CDS1 2 0 0 +"), W) == {"A", "B", "C"}
    assert g.allowed_next(toks("1 0 0 five_prime_UTR1 2 0 0 +"), W) == {"."}


def test_transcript_plan_and_membership():
    base = "1 0 0 CDS1 2 0 0 + A ; 3 0 0 CDS2 4 0 0 + B"
    a = g.allowed_next(toks(base), W)
    assert ";" in a and "<tx1>" in a and "<tx2>" in a and "<tx3>" not in a   # only two features exist
    assert g.allowed_next(toks(base + " <tx2>"), W) == {">"}
    a = g.allowed_next(toks(base + " <tx2> >"), W)
    assert a == {"CDS1", "CDS2"}
    a = g.allowed_next(toks(base + " <tx2> > CDS2"), W)
    assert "CDS1" not in a and "<iso>" in a and "</s>" not in a              # plan says two transcripts; CDS1 lies upstream of CDS2 on +
    a = g.allowed_next(toks(base + " <tx2> > CDS1 CDS2 <iso> CDS2"), W)
    assert a == {"</s>"} or a == {"</s>", "CDS1"} - {"CDS1"}


def test_utr_only_transcript_cannot_close():
    base = "1 0 0 five_prime_UTR1 2 0 0 + . ; 3 0 0 CDS1 4 0 0 + A <tx1> > five_prime_UTR1"
    a = g.allowed_next(toks(base), W)
    assert "</s>" not in a and "CDS1" in a


def test_validate_gsf_reports_each_violation_class():
    ok = "0|CDS1|300|+|A;400|CDS2|502|+|A>CDS1|CDS2"
    assert g.validate_gsf(ok, W) == []
    bad = "500|CDS1|300|-|A;100|CDS2|200|+|.;100|CDS2|200|+|A>CDS1|CDS2|CDS9;CDS2|CDS2"
    v = "\n".join(g.validate_gsf(bad, W))
    for key in ("reversed", "not coordinate-sorted", "phase", "mixed strands", "duplicate", "undefined", "repeated", "multiple of 3"):
        assert key in v, key


def test_v3_gene_separator_and_empty_label():
    assert "<empty>" in g.allowed_next(toks(""), W, v3=True) and "<empty>" not in g.allowed_next(toks(""), W)
    assert g.allowed_next(toks("<empty>"), W, v3=True) == {"</s>"}
    base = "1 0 0 CDS1 2 0 0 + A <tx1> > CDS1"
    a = g.allowed_next(toks(base), W, v3=True)
    assert {"</s>", "<gene>"} <= a
    a = g.allowed_next(toks(base + " <gene>"), W, v3=True)
    assert "<empty>" not in a and "0" not in a and "2" in a     # next gene starts at/after 200: a lone 0 is impossible, 1xxx is still possible
    a = g.allowed_next(toks(base + " <gene> 3 0 0"), W, v3=True)
    assert "CDS1" in a                                             # numbering restarts per gene
    a = g.allowed_next(toks(base + " <gene> 3 0 0 CDS1 4 0 0"), W, v3=True)
    assert {"+", "-"} <= a                                         # strand is free again for the new gene


def test_validate_gsf_v3_empty_and_multigene_windows():
    assert g.validate_gsf("<empty>", W) == []
    assert g.validate_gsf("<empty>", W, v3=True) == []
    assert g.validate_gsf("<empty>", W, v3=False) == ["<empty> is only valid in v3"]

    multi_ok = "0|CDS1|300|+|A>CDS1<gene>100|CDS2|250|-|A;300|CDS1|360|-|A>CDS1|CDS2"
    assert g.validate_gsf(multi_ok, W) == []
    assert g.validate_gsf(multi_ok, W, v3=True) == []
    assert g.validate_gsf(multi_ok, W, v3=False) == ["<gene> separator is only valid in v3"]

    # Overlapping blocks starting at the same coordinate remain admissible without error under A33.1
    equal_start = "100|CDS1|400|+|A>CDS1<gene>100|CDS1|250|-|A>CDS1"
    assert g.validate_gsf(equal_start, W, v3=True) == []

    # Malformed v3 cases
    assert g.classify_gsf_violations(g.validate_gsf("", W))["empty"] == 1
    assert g.classify_gsf_violations(g.validate_gsf("<empty><gene>0|CDS1|300|+|A>CDS1", W))["empty"] == 1
    assert "empty gene block" in "\n".join(g.validate_gsf("0|CDS1|300|+|A>CDS1<gene>", W))
    assert "empty gene block" in "\n".join(g.validate_gsf("<gene>0|CDS1|300|+|A>CDS1", W))
    unsorted = "1000|CDS1|1300|+|A>CDS1<gene>0|CDS1|300|+|A>CDS1"
    v_unsorted = g.validate_gsf(unsorted, W)
    assert any("gene 2: gene block not coordinate-sorted" in m for m in v_unsorted)
    assert g.classify_gsf_violations(v_unsorted)["boundary"] == 1

    too_many = "<gene>".join(f"{i * 10}|CDS1|{i * 10 + 3}|+|A>CDS1" for i in range(97))
    v_many = g.validate_gsf(too_many, W)
    assert any("too many gene blocks" in m for m in v_many)
    assert g.classify_gsf_violations(v_many)["boundary"] == 1

    # Missing '>' and >15 transcripts / no CDS
    assert "missing '>' separator" in g.validate_gsf("0|CDS1|300|+|A", W)
    too_many_tx = "0|CDS1|300|+|A>" + ";".join(["CDS1"] * 16)
    assert g.classify_gsf_violations(g.validate_gsf(too_many_tx, W))["txnum"] == 1
    no_cds = "0|five_prime_UTR1|300|+|.>five_prime_UTR1"
    assert g.classify_gsf_violations(g.validate_gsf(no_cds, W))["txnum"] == 1


def test_classify_gsf_violations_aggregator():
    bad = "500|CDS1|300|-|A;100|CDS2|200|+|.;100|CDS2|200|+|A>CDS1|CDS2|CDS9;CDS2|CDS2"
    counts = g.classify_gsf_violations(g.validate_gsf(bad, W))
    assert counts["boundary"] >= 2
    assert counts["malformed"] >= 4
    assert counts["frame"] == 2
    assert counts["grammar_violations"] == counts["total"] - counts["frame"]

    summary = g.summarize_gsf_violations([
        ("<empty>", 30720),
        ("0|CDS1|300|+|A>CDS1<gene>1000|CDS1|1300|-|A>CDS1", 30720),
        ("0|CDS1|301|+|A>CDS1", 30720),                # frame note only -> grammar_valid
        ("", 30720),                                    # empty failure
        ("0|CDS1|300|+|A>" + ";".join(["CDS1"] * 16), 30720),   # txnum failure
        ("40000|CDS1|40300|+|A>CDS1", 30720),           # boundary failure
    ], v3=True)
    assert summary["total_records"] == 6
    assert summary["valid_records"] == 2
    assert summary["grammar_valid_records"] == 3
    assert summary["counts"]["empty"] == 1
    assert summary["counts"]["txnum"] == 1
    assert summary["counts"]["boundary"] == 1
    assert summary["counts"]["frame"] == 1


def _ref_mask_scores(torch, tok, seq_batch, window_lens, num_beams, allowed_fn, scores, v2, v3):
    id2tok = {i: t for t, i in tok.get_vocab().items()}
    tok2id = {t: i for i, t in id2tok.items()}
    mask = torch.full_like(scores, float("-inf"))
    masked_positions = 0
    for row, ids_row in enumerate(seq_batch):
        tokens = [id2tok.get(int(i), "<unk>") for i in ids_row]
        wlen = window_lens[min(row // max(1, num_beams), len(window_lens) - 1)]
        allowed = allowed_fn(tokens, wlen, v2=v2, v3=v3) or {"</s>"}
        ids = [tok2id[t] for t in allowed if t in tok2id]
        mask[row, ids] = 0.0
        masked_positions += scores.shape[1] - len(ids)
    return scores + mask, masked_positions


def test_logits_processor_matches_full_replay_bit_for_bit_v2_and_v3():
    torch, Proc, _, GFFTokenizer, real_g, _ = _load_decoding_stack()
    for v3_flag, traj_strings in [
        (
            False,
            [
                ["<s>", "1", "0", "0", "CDS1", "2", "0", "0", "+", "A", "<tx1>", ">", "CDS1", "</s>", "<pad>"],
                ["<s>", "1", "0", "0", "five_prime_UTR1", "1", "5", "0", "-", ".", ";", "2", "0", "0", "CDS1", "3", "0", "0", "-", "A", "<tx1>", ">", "CDS1", "five_prime_UTR1", "</s>"],
            ],
        ),
        (
            True,
            [
                ["<s>", "1", "0", "0", "CDS1", "2", "0", "0", "+", "A", "<tx1>", ">", "CDS1", "<gene>", "3", "0", "0", "CDS1", "4", "0", "0", "-", "A", "<tx1>", ">", "CDS1", "</s>", "<pad>"],
                ["<s>", "<empty>", "</s>", "<pad>"],
            ],
        ),
    ]:
        tok = GFFTokenizer(vocab_version="v3" if v3_flag else "v2")
        vocab = tok.get_vocab()
        w_lens = [6144, 30720]
        lp = Proc(tok, w_lens, num_beams=2, v2=True, v3=v3_flag, max_cache_entries=6)
        max_steps = max(len(t) for t in traj_strings)
        expected_masked = 0
        for step in range(1, max_steps + 1):
            # 4 rows: beam reordering + shared-prefix branching across beams
            seqs = [
                [vocab[t] for t in traj_strings[0][:min(step, len(traj_strings[0]))]],
                [vocab[t] for t in (traj_strings[0][:min(step, len(traj_strings[0]))] if step % 2 else traj_strings[1][:min(step, len(traj_strings[1]))])],
                [vocab[t] for t in traj_strings[1][:min(step, len(traj_strings[1]))]],
                [vocab[t] for t in traj_strings[0][:min(step, len(traj_strings[0]))]],
            ]
            # Pad rows in a step to uniform length just like HF beam search
            max_len_step = max(len(r) for r in seqs)
            seqs = [r + [vocab["<pad>"]] * (max_len_step - len(r)) for r in seqs]
            # Inject deterministic non-zero logits to verify exact preservation at unmasked indices
            base = [[((r * 31 + c * 7) % 19) * 0.25 - 2.0 for c in range(tok.vocab_size)] for r in range(4)]
            scores_cached_in = torch.tensor(base, dtype=torch.float32)
            scores_ref_in = torch.tensor(base, dtype=torch.float32)
            input_ids = torch.tensor(seqs, dtype=torch.int64)
            got = lp(input_ids, scores_cached_in)
            ref, step_masked = _ref_mask_scores(
                torch, tok, seqs, w_lens, 2, real_g.allowed_next, scores_ref_in, v2=True, v3=v3_flag
            )
            expected_masked += step_masked
            assert torch.equal(got, ref), f"mismatch at step {step} (v3={v3_flag})"
        assert lp.stats == {"steps": max_steps, "masked_positions": expected_masked}

        # Multi-token jump step from a cached prefix
        jump_seq = [[vocab[t] for t in traj_strings[0][:6]]]
        base_jump = [[0.5 for _ in range(tok.vocab_size)]]
        got_jump = lp(torch.tensor(jump_seq, dtype=torch.int64), torch.tensor(base_jump, dtype=torch.float32))
        ref_jump, _ = _ref_mask_scores(
            torch, tok, jump_seq, w_lens, 2, real_g.allowed_next, torch.tensor(base_jump, dtype=torch.float32), v2=True, v3=v3_flag
        )
        assert torch.equal(got_jump, ref_jump)


def test_txnum_logits_processor_matches_full_replay_and_start_aware():
    torch, _, TxProc, GFFTokenizer, _, real_g_tx = _load_decoding_stack()
    tok = GFFTokenizer(vocab_version="v3")
    vocab = tok.get_vocab()
    # Transcription-ordered names (CDS2 before CDS1) + <tx3> over 2 features + <gene>
    traj_a = ["<s>", "1", "0", "0", "CDS2", "2", "0", "0", "-", "A", ";", "3", "0", "0", "CDS1", "4", "0", "0", "-", "A", "<tx3>", ">", "CDS1", "CDS2", "<iso>", "CDS1", "<iso>", "CDS2", "<gene>", "5", "0", "0", "CDS1", "6", "0", "0", "+", "A", "<tx1>", ">", "CDS1", "</s>"]
    traj_b = ["<s>", "<empty>", "</s>"] + ["<pad>"] * (len(traj_a) - 3)

    class StartAwareTxnumProc(TxProc):
        def __call__(self, input_ids, scores):
            if input_ids.shape[1] > 1:
                return super().__call__(input_ids[:, 1:], scores)
            mask = torch.full_like(scores, float("-inf"))
            mask[:, [self.tok2id["<s>"]]] = 0.0
            return scores + mask

    lp = StartAwareTxnumProc(tok, [30720], num_beams=2, v2=True, v3=True)
    # Step 0: [</s>] forces <s>
    s0 = lp(torch.tensor([[vocab["</s>"], ], [vocab["</s>"]]], dtype=torch.int64), torch.zeros((2, tok.vocab_size)))
    assert torch.equal(
        s0,
        _ref_mask_scores(torch, tok, [[vocab["</s>"]], [vocab["</s>"]]], [30720], 2,
                         lambda *a, **k: {"<s>"}, torch.zeros((2, tok.vocab_size)), True, True)[0],
    )
    for step in range(1, len(traj_a) + 1):
        seqs = [[vocab[t] for t in traj_a[:step]], [vocab[t] for t in traj_b[:step]]]
        dec_seqs = [[vocab["</s>"]] + r for r in seqs]
        base = [[0.1 * ((r + c) % 11) for c in range(tok.vocab_size)] for r in range(2)]
        got = lp(torch.tensor(dec_seqs, dtype=torch.int64), torch.tensor(base, dtype=torch.float32))
        ref, _ = _ref_mask_scores(
            torch, tok, seqs, [30720], 2, real_g_tx.allowed_next, torch.tensor(base, dtype=torch.float32), v2=True, v3=True
        )
        assert torch.equal(got, ref), f"txnum mismatch at step {step}"


def test_logits_processor_prefix_cache_is_linear_and_faster_than_full_replay(monkeypatch):
    torch, Proc, _, GFFTokenizer, real_g, _ = _load_decoding_stack()
    tok = GFFTokenizer(vocab_version="v3")
    vocab = tok.get_vocab()

    # Build a long v3 multi-gene trajectory (~1,190 tokens across 40 genes)
    seq_tokens = ["<s>"]
    for gi in range(40):
        s0 = str(gi * 500 + 10)
        e0 = str(gi * 500 + 310)
        s1 = str(gi * 500 + 350)
        e1 = str(gi * 500 + 470)
        if gi > 0:
            seq_tokens.append("<gene>")
        seq_tokens.extend(list(s0) + ["CDS1"] + list(e0) + ["+", "A", ";"] + list(s1) + ["CDS2"] + list(e1) + ["+", "A", "<tx1>", ">", "CDS1", "CDS2"])
    seq_tokens.append("</s>")
    n_tok = len(seq_tokens)
    assert n_tok >= 1000
    ids = [vocab[t] for t in seq_tokens]
    full_ids = torch.tensor([ids, ids], dtype=torch.int64)
    zeros = torch.zeros((2, tok.vocab_size), dtype=torch.float32)

    # 1. Exact _advance call-count scaling check: O(N) vs O(N^2)
    orig_advance = real_g._advance
    calls = {"n": 0}

    def counted_advance(st, tk):
        calls["n"] += 1
        return orig_advance(st, tk)

    monkeypatch.setattr(real_g, "_advance", counted_advance)
    lp = Proc(tok, [30720], num_beams=2, v2=True, v3=True)
    for step in range(1, n_tok + 1):
        # 2 beams following the trajectory (step 1 has 2 identical [<s>] rows, subsequent steps extend by 1 token)
        lp(full_ids[:, :step], zeros)
    cached_advance_calls = calls["n"]
    # Beam 0 steps each non-<s> token once; beam 1 hits the exact sequence already cached by beam 0!
    assert cached_advance_calls == n_tok - 1, f"expected O(N)={n_tok - 1} calls, got {cached_advance_calls}"
    assert lp.cache_stats["hits"] > 0 and lp.cache_stats["tokens_stepped"] == n_tok

    # Compare against O(N^2) replay call count
    calls["n"] = 0
    for step in range(1, n_tok + 1):
        real_g.allowed_next(seq_tokens[:step], 30720, v2=True, v3=True)
    replay_advance_calls = calls["n"]
    assert replay_advance_calls > 100 * cached_advance_calls

    # 2. Wall-clock speedup assertion without monkeypatch overhead
    monkeypatch.setattr(real_g, "_advance", orig_advance)
    lp_fast = Proc(tok, [30720], num_beams=2, v2=True, v3=True)
    t0 = time.perf_counter()
    for step in range(1, n_tok + 1):
        lp_fast(full_ids[:, :step], zeros)
    t_cached = time.perf_counter() - t0

    id2tok = {i: t for t, i in vocab.items()}
    tok2id = {t: i for i, t in id2tok.items()}
    t1 = time.perf_counter()
    for step in range(1, n_tok + 1):
        mask = torch.full_like(zeros, float("-inf"))
        for row in range(2):
            tokens = [id2tok[i] for i in full_ids[row, :step].tolist()]
            allowed = real_g.allowed_next(tokens, 30720, v2=True, v3=True)
            mask[row, [tok2id[t] for t in allowed if t in tok2id]] = 0.0
        _ = zeros + mask
    t_replay = time.perf_counter() - t1
    assert t_cached < t_replay * 0.4, f"cached {t_cached:.4f}s not faster than replay {t_replay:.4f}s"


def test_run_genome_annotation_passes_v2_v3_and_num_beams():
    src = (ROOT / "src" / "run_genome_annotation.py").read_text()
    tree = ast.parse(src)
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "GSFGrammarLogitsProcessor"
    ]
    assert len(calls) == 1
    call = calls[0]
    kw = {k.arg: k.value for k in call.keywords}
    assert {"num_beams", "v2", "v3"} <= set(kw), kw.keys()
    assert ast.unparse(kw["v3"]) == "gffTokenizer.vocab_version == 'v3'"

    def eval_kw(vocab_ver, beams):
        ns = {
            "gffTokenizer": types.SimpleNamespace(vocab_version=vocab_ver),
            "args": types.SimpleNamespace(num_beams=beams),
        }
        return {name: eval(compile(ast.Expression(expr), "<ast>", "eval"), ns) for name, expr in kw.items()}

    assert eval_kw("v1", 4) == {"num_beams": 4, "v2": False, "v3": False}
    assert eval_kw("v2", 2) == {"num_beams": 2, "v2": True, "v3": False}
    assert eval_kw("v3", 4) == {"num_beams": 4, "v2": True, "v3": True}


@pytest.mark.parametrize("use_txnum", [False, True])
@pytest.mark.parametrize("v3_flag", [False, True])
def test_logits_processor_handles_leading_decoder_start_and_closing_eos(use_txnum, v3_flag):
    torch, Proc, TxProc, GFFTokenizer, real_g, real_g_tx = _load_decoding_stack()
    cls = TxProc if use_txnum else Proc
    allowed_fn = real_g_tx.allowed_next if use_txnum else real_g.allowed_next
    tok = GFFTokenizer(vocab_version="v3" if v3_flag else "v2")
    vocab = tok.get_vocab()

    # Step 0 with HF default decoder_start_token_id=2 ('</s>') must not crash and must match initial start state.
    lp = cls(tok, [W], num_beams=2, v2=True, v3=v3_flag)
    step0_ids = torch.tensor([[vocab["</s>"]], [vocab["</s>"]]], dtype=torch.int64)
    zeros = torch.zeros((2, tok.vocab_size), dtype=torch.float32)
    got0 = lp(step0_ids, zeros)
    ref0, _ = _ref_mask_scores(
        torch, tok, [[vocab["<s>"]], [vocab["<s>"]]], [W], 2, allowed_fn,
        torch.zeros((2, tok.vocab_size), dtype=torch.float32), v2=True, v3=v3_flag,
    )
    assert torch.equal(got0, ref0)

    # Leading </s> (and optional </s>,<s> or <pad>,</s>) skips only before first content token;
    # closing </s> at EOS still advances to stage='done' where only <pad> is allowed.
    content_trajs = [
        ["1", "0", "0", "CDS1", "2", "0", "0", "+", "A", "<tx1>", ">", "CDS1", "</s>", "<pad>"],
    ]
    if use_txnum:
        content_trajs.append(["1", "0", "0", "CDS2", "2", "0", "0", "-", "A", "<tx1>", ">", "CDS2", "</s>", "<pad>"])
    if v3_flag:
        content_trajs.append(["<empty>", "</s>", "<pad>"])

    for lead_prefix in (["</s>"], ["</s>", "<s>"], ["<pad>", "</s>"]):
        for content in content_trajs:
            lp_traj = cls(tok, [W], num_beams=1, v2=True, v3=v3_flag)
            for step in range(1, len(content) + 1):
                dec_seq = [vocab[t] for t in (lead_prefix + content[:step])]
                ref_seq = [vocab[t] for t in (["<s>"] + content[:step])]
                base = [[0.25 * ((c + step) % 7) for c in range(tok.vocab_size)]]
                got = lp_traj(torch.tensor([dec_seq], dtype=torch.int64), torch.tensor(base, dtype=torch.float32))
                ref, _ = _ref_mask_scores(
                    torch, tok, [ref_seq], [W], 1, allowed_fn,
                    torch.tensor(base, dtype=torch.float32), v2=True, v3=v3_flag,
                )
                assert torch.equal(got, ref), f"mismatch at step {step} prefix={lead_prefix} content={content[:step]}"
            # Verify closing </s> actually transitioned to 'done' (only <pad> permitted after closing </s>).
            eos_idx = content.index("</s>") + 1
            after_eos = [vocab[t] for t in (lead_prefix + content[:eos_idx])]
            st_done = lp_traj._state_for_sequence(tuple(after_eos), 64)
            assert st_done.stage == "done"
            assert lp_traj._allowed_from_state(st_done, W) == {"<pad>"}


def test_logits_processor_respects_custom_decoder_start_token_id():
    torch, Proc, TxProc, GFFTokenizer, real_g, _ = _load_decoding_stack()
    tok = GFFTokenizer(vocab_version="v3")
    custom_bos_id = tok.vocab_size
    tok.vocab["<bos>"] = custom_bos_id
    tok.ids_to_tokens[custom_bos_id] = "<bos>"
    tok.decoder_start_token_id = custom_bos_id
    vocab = tok.get_vocab()

    for cls in (Proc, TxProc):
        lp = cls(tok, [W], num_beams=1, v2=True, v3=True)
        # Step 0 with custom decoder_start_token_id skips BOS and allows digits + <empty>
        got0 = lp(torch.tensor([[custom_bos_id]], dtype=torch.int64), torch.zeros((1, len(vocab)), dtype=torch.float32))
        row0 = got0.tolist()[0]
        assert row0[vocab["1"]] == 0.0 and row0[vocab["<empty>"]] == 0.0
        assert row0[vocab["</s>"]] == float("-inf") and row0[vocab["CDS1"]] == float("-inf")
        # Subsequent sequence with custom BOS still closes on trailing </s>
        seq = [custom_bos_id] + [vocab[t] for t in ("1", "0", "0", "CDS1", "2", "0", "0", "+", "A", "<tx1>", ">", "CDS1", "</s>")]
        st_done = lp._state_for_sequence(tuple(seq), 64)
        assert st_done.stage == "done"
        assert lp._allowed_from_state(st_done, W) == {"<pad>"}
