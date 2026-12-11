"""Regression tests for GitHub Issue #80 (and related #48) in gsf.py, run_genome_annotation.py, and run_self_prompted.sh."""
import contextlib
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_gsf_module():
    """Load src/transgenic/utils/gsf.py directly (pure Python, no torch dependency)."""
    spec = importlib.util.spec_from_file_location("gsf_under_test", str(ROOT / "src/transgenic/utils/gsf.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_mini_torch():
    """Minimal numpy-backed torch shim for running run_genome_annotation.py in torch-free envs."""
    class MiniTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr)

        @property
        def shape(self):
            return self._arr.shape

        def __len__(self):
            return len(self._arr)

        def to(self, *args, **kwargs):
            return self

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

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

    class _Sampler:
        pass

    class _DataLoader:
        def __init__(self, dataset, batch_size=1, sampler=None, collate_fn=None, **kwargs):
            self.dataset = dataset
            self.batch_size = batch_size
            self.sampler = sampler if sampler is not None else range(len(dataset))
            self.collate_fn = collate_fn

        def __iter__(self):
            indices = list(self.sampler)
            for start in range(0, len(indices), self.batch_size):
                items = [self.dataset[i] for i in indices[start:start + self.batch_size]]
                yield self.collate_fn(items) if self.collate_fn else items

    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = MiniTensor
    torch_mod.LongTensor = MiniTensor
    torch_mod.FloatTensor = MiniTensor
    torch_mod.float32 = np.float32
    torch_mod.int64 = np.int64
    torch_mod.tensor = lambda data, dtype=None: MiniTensor(np.array(data, dtype=dtype if dtype is not None else np.int64))
    torch_mod.zeros = lambda *shape, dtype=None: MiniTensor(
        np.zeros(shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape,
                 dtype=dtype if dtype is not None else np.float32)
    )
    torch_mod.full_like = lambda t, fill_value: MiniTensor(np.full_like(t._arr, fill_value))
    torch_mod.device = lambda d: d
    torch_mod.inference_mode = contextlib.nullcontext
    torch_mod.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch_mod.backends = types.SimpleNamespace(
        cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False)),
        cudnn=types.SimpleNamespace(benchmark=False),
    )
    torch_mod.set_float32_matmul_precision = lambda *a, **k: None

    mp_mod = types.ModuleType("torch.multiprocessing")
    mp_mod.get_context = lambda name: None
    torch_mod.multiprocessing = mp_mod

    utils_mod = types.ModuleType("torch.utils")
    data_mod = types.ModuleType("torch.utils.data")
    data_mod.Sampler = _Sampler
    data_mod.DataLoader = _DataLoader
    utils_mod.data = data_mod
    torch_mod.utils = utils_mod
    return torch_mod, mp_mod, utils_mod, data_mod


def _load_run_genome_annotation(monkeypatch):
    """Load src/run_genome_annotation.py using real torch/transformers or clean monkeypatched shims."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        if str(ROOT / "src") not in sys.path:
            monkeypatch.syspath_prepend(str(ROOT / "src"))
        spec = importlib.util.spec_from_file_location("run_genome_annotation_test", str(ROOT / "src/run_genome_annotation.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, torch
    except ImportError:
        pass

    torch_mod, mp_mod, utils_mod, data_mod = _make_mini_torch()
    tf_mod = types.ModuleType("transformers")

    class LogitsProcessor:
        pass

    class LogitsProcessorList(list):
        def __call__(self, input_ids, scores):
            for proc in self:
                scores = proc(input_ids, scores)
            return scores

    class PreTrainedTokenizer:
        def __init__(self, **kwargs):
            self.added_tokens_encoder = {}

        def batch_decode(self, sequences, skip_special_tokens=True, **kwargs):
            specials = {
                getattr(self, attr, None)
                for attr in ("pad_token", "unk_token", "eos_token", "bos_token")
            } - {None}
            out = []
            for seq in sequences:
                toks = [self._convert_id_to_token(int(i)) for i in seq]
                if skip_special_tokens:
                    toks = [t for t in toks if t not in specials]
                out.append(self.convert_tokens_to_string(toks))
            return out

    class AutoModel:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            raise RuntimeError("AutoModel stub must be monkeypatched in test")

    class AutoTokenizer:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            raise RuntimeError("AutoTokenizer stub must be monkeypatched in test")

    tf_mod.LogitsProcessor = LogitsProcessor
    tf_mod.LogitsProcessorList = LogitsProcessorList
    tf_mod.PreTrainedTokenizer = PreTrainedTokenizer
    tf_mod.AutoModel = AutoModel
    tf_mod.AutoTokenizer = AutoTokenizer

    def _pkg(name, path):
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, name, pkg)
        return pkg

    def _exec_mod(name, path):
        spec = importlib.util.spec_from_file_location(name, str(path))
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, mod)
        spec.loader.exec_module(mod)
        return mod

    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "torch.multiprocessing", mp_mod)
    monkeypatch.setitem(sys.modules, "torch.utils", utils_mod)
    monkeypatch.setitem(sys.modules, "torch.utils.data", data_mod)
    monkeypatch.setitem(sys.modules, "transformers", tf_mod)

    _pkg("transgenic", ROOT / "src/transgenic")
    _pkg("transgenic.utils", ROOT / "src/transgenic/utils")
    _pkg("transgenic.model", ROOT / "src/transgenic/model")
    _pkg("transgenic.datasets", ROOT / "src/transgenic/datasets")

    _exec_mod("transgenic.utils.gsf", ROOT / "src/transgenic/utils/gsf.py")
    _exec_mod("transgenic.utils.gsf_grammar", ROOT / "src/transgenic/utils/gsf_grammar.py")
    _exec_mod("transgenic.model.tokenization_transgenic", ROOT / "src/transgenic/model/tokenization_transgenic.py")
    _exec_mod("transgenic.model.constrained_decoding", ROOT / "src/transgenic/model/constrained_decoding.py")

    pre_mod = types.ModuleType("transgenic.datasets.preprocess")
    pre_mod.genome2GSFDataset = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "transgenic.datasets.preprocess", pre_mod)

    ds_mod = types.ModuleType("transgenic.datasets.datasets")
    ds_mod.isoformDataHyena = lambda *a, **k: []
    ds_mod.hyena_collate_fn = lambda items: items
    monkeypatch.setitem(sys.modules, "transgenic.datasets.datasets", ds_mod)

    run_mod = _exec_mod("run_genome_annotation_test", ROOT / "src/run_genome_annotation.py")
    return run_mod, torch_mod


def test_gffString2GFF3_v3_empty_without_parse_error(capsys):
    gsf = _load_gsf_module()
    assert gsf.gffString2GFF3("<empty>", "Chr1", 1000, "GM=g1") == []
    assert gsf.gffString2GFF3("<s><empty></s>", "Chr1", 1000, "GM=g1") == []
    assert gsf.gffString2GFF3("  <empty>  ", "Chr1", 1000, "GM=g1") == []
    assert capsys.readouterr().err == ""

    # Genuinely malformed strings still signal parse failure via [""].
    assert gsf.gffString2GFF3("", "Chr1", 1000, "GM=g1") == [""]
    assert gsf.gffString2GFF3("0|CDS1|300|+|A", "Chr1", 1000, "GM=g1") == [""]


def test_gffString2GFF3_v3_multigene_flat_list_and_strands():
    gsf = _load_gsf_module()
    pred = "0|CDS1|300|+|A>CDS1<gene>1000|CDS1|1300|-|A>CDS1"
    lines = gsf.gffString2GFF3(pred, "Chr2", 500, "GM=win1")
    assert len(lines) == 8
    cols = [ln.split("\t") for ln in lines]
    assert [c[2] for c in cols] == ["gene", "mRNA", "exon", "CDS", "gene", "mRNA", "exon", "CDS"]
    assert cols[0][6] == "+" and (cols[0][3], cols[0][4]) == ("501", "800")
    assert cols[4][6] == "-" and (cols[4][3], cols[4][4]) == ("1501", "1800")
    g1_id = cols[0][8].split(";")[0].removeprefix("ID=")
    g2_id = cols[4][8].split(";")[0].removeprefix("ID=")
    assert g1_id != g2_id
    assert f"Parent={g1_id}" in cols[1][8] and f"Parent={g2_id}" in cols[5][8]

    # Trailing empty <gene> block does not corrupt valid gene 1; all-bad <gene> returns [""].
    partial = gsf.gffString2GFF3("0|CDS1|300|+|A>CDS1<gene>", "Chr2", 0, "GM=win2")
    assert len(partial) == 4 and partial[0].split("\t")[2] == "gene"
    assert gsf.gffString2GFF3("bad1<gene>bad2", "Chr2", 0, "GM=win3") == [""]


def test_gffString2GFF3_missing_cds1_and_short_terminal_cds():
    gsf = _load_gsf_module()

    # Missing CDS1: strand derived from CDS2 / UTR without KeyError.
    no_cds1 = gsf.gffString2GFF3("100|CDS2|400|-|A;500|CDS3|700|-|A>CDS3|CDS2", "Chr3", 0, "GM=txnum1")
    assert len(no_cds1) == 6
    assert all(ln.split("\t")[6] == "-" for ln in no_cds1)
    assert [ln.split("\t")[2] for ln in no_cds1] == ["gene", "mRNA", "exon", "exon", "CDS", "CDS"]

    utr_only = gsf.gffString2GFF3("50|five_prime_UTR1|150|+|.>five_prime_UTR1", "Chr3", 10, "GM=utr1")
    assert len(utr_only) == 4
    assert utr_only[0].split("\t")[6] == "+" and (utr_only[3].split("\t")[3], utr_only[3].split("\t")[4]) == ("61", "160")

    # <3 bp terminal CDS exons (1bp and 2bp) must be preserved, not skipped.
    short_2bp = gsf.gffString2GFF3("0|CDS1|99|+|A;200|CDS2|202|+|A>CDS1|CDS2", "Chr4", 10, "GM=short2")
    cds_rows_2 = [ln.split("\t") for ln in short_2bp if ln.split("\t")[2] == "CDS"]
    assert len(cds_rows_2) == 2
    assert (cds_rows_2[1][3], cds_rows_2[1][4]) == ("211", "212")

    short_1bp = gsf.gffString2GFF3("0|CDS1|100|+|A;200|CDS2|201|+|C>CDS1|CDS2", "Chr4", 10, "GM=short1")
    cds_rows_1 = [ln.split("\t") for ln in short_1bp if ln.split("\t")[2] == "CDS"]
    assert len(cds_rows_1) == 2
    assert (cds_rows_1[1][3], cds_rows_1[1][4]) == ("211", "211")

    # Flipped or negative features are still rejected.
    bad = gsf.gffString2GFF3("-1|CDS1|100|+|A;200|CDS2|150|+|A;300|CDS3|302|+|A>CDS1|CDS2|CDS3", "Chr4", 0, "GM=bad")
    cds_kept = [ln.split("\t") for ln in bad if ln.split("\t")[2] == "CDS"]
    assert len(cds_kept) == 1 and (cds_kept[0][3], cds_kept[0][4]) == ("301", "302")


def test_dedup_keeps_existing_gff_when_replacement_fails(tmp_path, monkeypatch):
    gsf = _load_gsf_module()
    output = tmp_path / "pred.gff3"
    first = gsf.gffString2GFF3("0|CDS1|12|+|A>CDS1", "Chr1", 0, "GM=first")
    last = gsf.gffString2GFF3("0|CDS1|12|+|A>CDS1", "Chr1", 0, "GM=last")
    original = "\n".join(["##gff-version 3", *first, *last, ""])
    output.write_text(original)

    def fail_replace(src, dst):
        raise OSError("simulated replacement failure")

    with monkeypatch.context() as patch:
        import os
        patch.setattr(os, "replace", fail_replace)
        with pytest.raises(OSError, match="replacement failure"):
            gsf.dedup_gff3_file(output)

    assert output.read_text() == original
    assert list(tmp_path.iterdir()) == [output]
    assert gsf.dedup_gff3_file(output) == 1
    assert "GM=last" in output.read_text() and "GM=first" not in output.read_text()


def test_checkpoint_rejects_changed_input_at_same_path(tmp_path, monkeypatch):
    rga, _ = _load_run_genome_annotation(monkeypatch)
    fasta = tmp_path / "genome.fa"
    gff = tmp_path / "genes.gff3"
    fasta.write_text(">Chr1\nACGT\n")
    gff.write_text("##gff-version 3\n")
    output = tmp_path / "output.gff3"
    checkpoint = tmp_path / "checkpoint.json"
    identity = rga.build_checkpoint_identity(fasta, gff, "org/model", output)
    rga.save_checkpoint(checkpoint, 1, identity=identity)
    gff.write_text("##gff-version 3\n# different input\n")
    changed = rga.build_checkpoint_identity(fasta, gff, "org/model", output)
    with pytest.raises(ValueError, match="identity mismatch"):
        rga.load_checkpoint(checkpoint, expected_identity=changed)


def test_save_checkpoint_atomic_and_load_checkpoint_validation(tmp_path, monkeypatch):
    rga, _ = _load_run_genome_annotation(monkeypatch)
    fasta = tmp_path / "genome.fa"
    gff = tmp_path / "genes.gff3"
    out = tmp_path / "out.gff3"
    ckpt = tmp_path / "out.gff3.ckpt.json"
    fasta.write_text(">Chr1\nACGT\n")
    gff.write_text("##gff-version 3\n")

    ident = rga.build_checkpoint_identity(str(fasta), str(gff), "org/model-v3", str(out))
    rga.save_checkpoint(str(ckpt), 7, identity=ident)
    data = json.loads(ckpt.read_text())
    assert data == {**ident, "completed": 7}
    assert data["completed"] == 7

    # Equivalent relative path resolves to the same identity.
    monkeypatch.chdir(tmp_path)
    rel_ident = rga.build_checkpoint_identity("genome.fa", "genes.gff3", "org/model-v3", "out.gff3")
    assert rga.load_checkpoint(str(ckpt), expected_identity=rel_ident)["completed"] == 7

    # Atomic save: os.replace failure preserves old checkpoint and cleans temp file.
    def boom_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(rga.os, "replace", boom_replace)
    rga.save_checkpoint(str(ckpt), 99, identity=ident)
    assert json.loads(ckpt.read_text())["completed"] == 7
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []
    monkeypatch.undo()

    # Fail closed on identity mismatch (fasta, gff, model, output) and missing identity fields.
    (tmp_path / "other.fa").write_text(fasta.read_text())
    (tmp_path / "other.gff3").write_text(gff.read_text())
    for bad_kw in (
        {"fasta_file": str(tmp_path / "other.fa")},
        {"gff_file": str(tmp_path / "other.gff3")},
        {"model": "org/other-model"},
        {"output": str(tmp_path / "other.gff3")},
    ):
        other_ident = rga.build_checkpoint_identity(
            bad_kw.get("fasta_file", str(fasta)),
            bad_kw.get("gff_file", str(gff)),
            bad_kw.get("model", "org/model-v3"),
            bad_kw.get("output", str(out)),
        )
        with pytest.raises(ValueError, match="identity mismatch"):
            rga.load_checkpoint(str(ckpt), expected_identity=other_ident)

    legacy_ckpt = tmp_path / "legacy.ckpt.json"
    legacy_ckpt.write_text(json.dumps({"completed": 3}))
    with pytest.raises(ValueError, match="missing run identity"):
        rga.load_checkpoint(str(legacy_ckpt), expected_identity=ident)

    # Fail closed on corrupt JSON, non-dict JSON, or invalid completed count.
    corrupt_ckpt = tmp_path / "corrupt.ckpt.json"
    corrupt_ckpt.write_text("{broken")
    with pytest.raises(ValueError, match="Corrupt or unreadable"):
        rga.load_checkpoint(str(corrupt_ckpt), expected_identity=ident)

    for bad_payload in ("[1, 2]", json.dumps({"fasta": ident["fasta"]}), json.dumps({**ident, "completed": -1}), json.dumps({**ident, "completed": True})):
        corrupt_ckpt.write_text(bad_payload)
        with pytest.raises(ValueError):
            rga.load_checkpoint(str(corrupt_ckpt), expected_identity=ident)


def _setup_mock_inference_env(rga, torch_mod, monkeypatch, tmp_path, samples, predictions, generate_side_effect=None, use_v3=True):
    """Wire fake dataset, tokenizer, and model into run_genome_annotation for end-to-end CLI tests."""
    from transgenic.model.tokenization_transgenic import GFFTokenizer

    monkeypatch.chdir(tmp_path)
    fasta = tmp_path / "test.fa"
    gff = tmp_path / "test.gff3"
    fasta.write_text(">Chr1\n" + ("ACGT" * 2000) + "\n")
    gff.write_text("##gff-version 3\nChr1\tsrc\tgene\t1\t500\t.\t+\t.\tID=g1\n")

    tok = GFFTokenizer(vocab_version="v3" if use_v3 else "v2")
    vocab = tok.get_vocab()

    class FakeDataset:
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            return self.items[idx]

    def fake_collate(items):
        ids = torch_mod.tensor([[1, 2, 3] for _ in items], dtype=torch_mod.int64)
        mask = torch_mod.tensor([[1, 1, 1] for _ in items], dtype=torch_mod.int64)
        labels = None
        gms = [it[0] for it in items]
        chroms = [it[1] for it in items]
        starts = [it[2] for it in items]
        ends = [it[3] for it in items]
        return (ids, mask, labels, gms, chroms, starts, ends)

    class FakeModel:
        def __init__(self):
            self.config = types.SimpleNamespace(vocab_size=tok.vocab_size, decoder_start_token_id=vocab["</s>"])
            self.calls = 0

        def eval(self):
            return self

        def to(self, device):
            return self

        def generate(self, **kwargs):
            if generate_side_effect is not None:
                generate_side_effect(self.calls, kwargs)
            batch_n = len(kwargs["inputs"])
            if "logits_processor" in kwargs:
                # Exercise step-0 decoder_start_token_id=2 ('</s>') through the real LogitsProcessor.
                step0_ids = torch_mod.tensor([[vocab["</s>"]] for _ in range(batch_n)], dtype=torch_mod.int64)
                step0_scores = torch_mod.zeros((batch_n, tok.vocab_size), dtype=torch_mod.float32)
                masked = kwargs["logits_processor"](step0_ids, step0_scores)
                for row in masked.tolist():
                    assert row[vocab["0"]] == 0.0 and row[vocab["</s>"]] == float("-inf")
            out_seqs = []
            for k in range(batch_n):
                pred_spec = predictions[self.calls + k]
                if isinstance(pred_spec, list):
                    tok_strs = pred_spec
                else:
                    # Drop leading <s> so outputs match constrained generation after decoder_start_token_id=2.
                    tok_strs = tok._tokenize(pred_spec)[1:]
                out_seqs.append([vocab["</s>"]] + [vocab[t] for t in tok_strs])
            self.calls += batch_n
            max_l = max(len(s) for s in out_seqs)
            padded = [s + [vocab["<pad>"]] * (max_l - len(s)) for s in out_seqs]
            return torch_mod.tensor(padded, dtype=torch_mod.int64)

    fake_model = FakeModel()
    def fake_build(**kwargs):
        with rga.duckdb.connect(kwargs["db"]) as connection:
            connection.execute("CREATE TABLE test_samples (id INTEGER)")

    monkeypatch.setattr(rga, "genome2GSFDataset", fake_build)
    monkeypatch.setattr(rga, "isoformDataHyena", lambda db, mode="inference": FakeDataset(samples))
    monkeypatch.setattr(rga, "hyena_collate_fn", fake_collate)
    monkeypatch.setattr(rga.AutoModel, "from_pretrained", lambda *a, **k: fake_model)
    monkeypatch.setattr(rga.AutoTokenizer, "from_pretrained", lambda *a, **k: tok)
    return fasta, gff, fake_model


def test_run_genome_annotation_e2e_v3_empty_multigene_short_cds_constrained_and_summary(monkeypatch, tmp_path, capsys):
    rga, torch_mod = _load_run_genome_annotation(monkeypatch)
    samples = [
        ("g_empty", "Chr1", 0, 6144),
        ("g_multi", "Chr1", 100, 6244),
        ("g_short", "Chr1", 200, 6344),
        ("g_bad", "Chr1", 300, 6444),
    ]
    preds = [
        "<empty>",
        "0|CDS1|300|+|A>CDS1<gene>1000|CDS2|1300|-|A>CDS2",
        "0|CDS1|99|+|A;200|CDS2|202|+|A>CDS1|CDS2",
        ["0", "CDS1", "3", "0", "0", "+", "A", "</s>"],  # missing '>' separator
    ]
    fasta, gff, _ = _setup_mock_inference_env(rga, torch_mod, monkeypatch, tmp_path, samples, preds, use_v3=True)
    out = tmp_path / "pred.gff3"
    ckpt = tmp_path / "pred.gff3.ckpt.json"

    monkeypatch.setattr(sys, "argv", [
        "run_genome_annotation.py", str(fasta), str(gff),
        "-o", str(out), "--no_sort", "--device", "cpu", "--batch_size", "2", "--num_workers", "0", "--constrained",
    ])
    rga.main()
    captured = capsys.readouterr().out

    # <empty> is NOT counted as rejected; only g_bad is rejected (1, not 2).
    assert "Rejected 1 predictions" in captured
    assert "GSF grammar summary: 3/4 grammar-valid (2/4 fully valid);" in captured
    assert "violations(malformed=1, empty=0, txnum=1, boundary=0, frame=1, grammar_total=2)" in captured
    assert f"Done. Results saved to {out}" in captured

    gff_text = out.read_text()
    gene_rows = [ln for ln in gff_text.splitlines() if not ln.startswith("#") and ln.split("\t")[2] == "gene"]
    cds_rows = [ln.split("\t") for ln in gff_text.splitlines() if not ln.startswith("#") and ln.split("\t")[2] == "CDS"]
    assert len(gene_rows) == 3  # 2 from <gene> + 1 from g_short
    assert any((c[3], c[4]) == ("401", "402") for c in cds_rows)  # 200..202 shifted by +201 -> 401..402 (2bp CDS kept)
    assert json.loads(ckpt.read_text())["completed"] == 4


def test_run_genome_annotation_reraises_inference_exception_after_cleanup(monkeypatch, tmp_path, capsys):
    rga, torch_mod = _load_run_genome_annotation(monkeypatch)
    samples = [("g1", "Chr1", 0, 6144)]
    preds = ["0|CDS1|300|+|A>CDS1"]

    def fail_on_generate(calls, kwargs):
        raise RuntimeError("CUDA OOM simulated")

    fasta, gff, _ = _setup_mock_inference_env(
        rga, torch_mod, monkeypatch, tmp_path, samples, preds, generate_side_effect=fail_on_generate
    )
    out = tmp_path / "fail.gff3"

    monkeypatch.setattr(rga, "check_agat_installed", lambda: "agat_convert_sp_gxf2gxf.pl")
    monkeypatch.setattr(rga, "sort_gff", lambda inp, outp, cmd: Path(outp).write_text(Path(inp).read_text()))
    monkeypatch.setattr(sys, "argv", [
        "run_genome_annotation.py", str(fasta), str(gff),
        "-o", str(out), "--device", "cpu", "--num_workers", "0",
    ])

    with pytest.raises(RuntimeError, match="CUDA OOM simulated"):
        rga.main()

    captured = capsys.readouterr()
    assert "Done." not in captured.out
    assert "CUDA OOM simulated" in captured.err
    # finally: cleanup must still have removed temp_sorted_gff and db_path.
    assert list(tmp_path.glob("*.sorted.tmp.gff3")) == []
    assert list(tmp_path.glob(f"{out.name}.*.transgenic.db")) == []


def test_run_genome_annotation_resume_fails_closed_and_resumes_valid(monkeypatch, tmp_path):
    rga, torch_mod = _load_run_genome_annotation(monkeypatch)
    samples = [("g1", "Chr1", 0, 6144), ("g2", "Chr1", 100, 6244)]
    preds = ["0|CDS1|300|+|A>CDS1", "0|CDS1|300|-|A>CDS1"]
    fasta, gff, fake_model = _setup_mock_inference_env(rga, torch_mod, monkeypatch, tmp_path, samples, preds)
    out = tmp_path / "resume.gff3"
    ckpt = tmp_path / "resume.gff3.ckpt.json"

    # Simulate partial run: 1 of 2 completed, DB kept, output has gene 1.
    out.write_text("##gff-version 3\nChr1\ttransgenic\tgene\t1\t300\t.\t+\t.\tID=g1;GM=g1\n")
    ident = rga.build_checkpoint_identity(fasta, gff, "jlomas/HyenaTransgenic-768L12A6-400M", out, no_sort=True)
    db_path = Path(rga._database_path(out, ident))
    rga._record_database_identity(db_path, {**ident, "gff_sha256": "wrong run"})

    # 1) Corrupt JSON checkpoint -> fail closed before touching DB or output.
    ckpt.write_text("{corrupt")
    monkeypatch.setattr(sys, "argv", [
        "run_genome_annotation.py", str(fasta), str(gff),
        "-o", str(out), "--resume", "--no_sort", "--device", "cpu", "--num_workers", "0",
    ])
    with pytest.raises(SystemExit) as exc:
        rga.main()
    assert exc.value.code == 1
    assert db_path.exists() and "ID=g1" in out.read_text()

    # 2) Model mismatch -> fail closed.
    rga.save_checkpoint(str(ckpt), 1, identity={**ident, "model": "other/model"})
    with pytest.raises(SystemExit) as exc:
        rga.main()
    assert exc.value.code == 1
    assert db_path.exists()

    # 3) Missing checkpoint with existing annotation records in output -> fail closed.
    ckpt.unlink()
    with pytest.raises(SystemExit) as exc:
        rga.main()
    assert exc.value.code == 1

    # 4) Refuse the correct checkpoint with a database from a different run.
    rga.save_checkpoint(ckpt, 1, identity={**ident, "model_revision": "old"}, output_size=out.stat().st_size)
    with pytest.raises(SystemExit) as exc:
        rga.main()
    assert exc.value.code == 1
    assert fake_model.calls == 0 and db_path.exists()
    db_path.unlink()
    rga._record_database_identity(db_path, ident)

    # 5) A moved remote model revision must fail before writing any prediction.
    fake_model.config._commit_hash = "new"
    with pytest.raises(SystemExit) as exc:
        rga.main()
    assert exc.value.code == 1
    assert fake_model.calls == 0 and "ID=g1" in out.read_text()

    # 6) Resume from the second sample using the verified database and revision.
    fake_model.config._commit_hash = "old"
    # In resume mode, FakeModel.generate receives only sample 1 (offset 0 in predictions list).
    preds[:] = ["0|CDS1|300|-|A>CDS1"]
    committed_output = out.read_text()
    out.write_text("##gff-version 3\n")
    with pytest.raises(SystemExit) as exc:
        rga.main()
    assert exc.value.code == 1 and fake_model.calls == 0
    out.write_text(committed_output + "Chr1\ttransgenic\tgene\t1\t3\t.\t+\t.\tID=uncommitted\n")
    rga.main()
    assert "ID=uncommitted" not in out.read_text()
    assert fake_model.calls == 1
    assert json.loads(ckpt.read_text())["completed"] == 2
    final_lines = [ln for ln in out.read_text().splitlines() if not ln.startswith("#") and ln.split("\t")[2] == "gene"]
    assert len(final_lines) == 2


@pytest.mark.parametrize("identity_fields", ["count_only", "paths", "no_output_size"])
def test_legacy_resume_replays_and_preserves_original_files(monkeypatch, tmp_path, identity_fields):
    rga, torch_mod = _load_run_genome_annotation(monkeypatch)
    samples = [("g1", "Chr1", 0, 6144), ("g2", "Chr1", 100, 6244)]
    predictions = ["0|CDS1|300|+|A>CDS1", "0|CDS1|300|-|A>CDS1"]
    fasta, gff, model = _setup_mock_inference_env(rga, torch_mod, monkeypatch, tmp_path, samples, predictions)
    output = tmp_path / "run.gff3"
    checkpoint = tmp_path / "saved.json"
    original = "##gff-version 3\nChr1\told\tgene\t1\t300\t.\t+\t.\tID=old\n"
    output.write_text(original)
    identity = rga.build_checkpoint_identity(fasta, gff, "org/model", output, no_sort=True)
    fields = {
        "count_only": {},
        "paths": {key: identity[key] for key in ("fasta", "gff", "model", "output")},
        "no_output_size": {**identity, "model_revision": None},
    }
    original_checkpoint = json.dumps({**fields[identity_fields], "completed": 1})
    checkpoint.write_text(original_checkpoint)
    monkeypatch.setattr(sys, "argv", [
        "run_genome_annotation.py", str(fasta), str(gff), "-m", "org/model", "-o", str(output),
        "--checkpoint_path", str(checkpoint), "--resume", "--no_sort", "--device", "cpu", "--num_workers", "0",
    ])

    rga.main()

    assert model.calls == 2
    assert "ID=old" not in output.read_text()
    assert "GM=g1" in output.read_text() and "GM=g2" in output.read_text()
    backup, = tmp_path.glob("run.gff3.legacy-*")
    assert (backup / "output.gff3").read_text() == original
    assert (backup / "checkpoint.json").read_text() == original_checkpoint
    data = json.loads(checkpoint.read_text())
    assert data["completed"] == 2
    assert data["output_size"] == output.stat().st_size


def test_resume_final_batch_retries_dedup_without_loading_model(monkeypatch, tmp_path):
    rga, torch_mod = _load_run_genome_annotation(monkeypatch)
    fasta, gff, model = _setup_mock_inference_env(
        rga, torch_mod, monkeypatch, tmp_path, [("g1", "Chr1", 0, 6144)], []
    )
    output = tmp_path / "run.gff3"
    first = rga.gffString2GFF3("0|CDS1|12|+|A>CDS1", "Chr1", 0, "GM=first")
    last = rga.gffString2GFF3("0|CDS1|12|+|A>CDS1", "Chr1", 0, "GM=last")
    output.write_text("\n".join(["##gff-version 3", *first, *last, ""]))
    identity = rga.build_checkpoint_identity(fasta, gff, "org/model", output, no_sort=True)
    rga.save_checkpoint(f"{output}.ckpt.json", 1, {**identity, "model_revision": None}, output_size=output.stat().st_size)
    monkeypatch.setattr(sys, "argv", [
        "run_genome_annotation.py", str(fasta), str(gff), "-m", "org/model",
        "-o", str(output), "--resume", "--no_sort", "--num_workers", "0",
    ])

    # Lose the process after the GFF3 replacement but before the checkpoint rewrite.
    replace = rga.os.replace

    def stop_after_publish(source, target):
        replace(source, target)
        if Path(target) == output:
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(rga.os, "replace", stop_after_publish)
        with pytest.raises(KeyboardInterrupt):
            rga.main()

    rga.main()

    checkpoint = json.loads(Path(f"{output}.ckpt.json").read_text())
    assert checkpoint["output_size"] == output.stat().st_size
    assert "GM=last" in output.read_text() and "GM=first" not in output.read_text()
    assert model.calls == 0
    assert list(tmp_path.glob(f"{output.name}.*.transgenic.db")) == []


def test_distinct_outputs_keep_distinct_databases_and_failed_rebuild_preserves_old_db(monkeypatch, tmp_path):
    rga, torch_mod = _load_run_genome_annotation(monkeypatch)
    fasta, gff, model = _setup_mock_inference_env(
        rga, torch_mod, monkeypatch, tmp_path, [("g1", "Chr1", 0, 6144)], ["<empty>", "<empty>"]
    )
    gff_other = tmp_path / "other.gff3"
    gff_other.write_text(gff.read_text() + "# second input\n")

    def run(output, annotation):
        monkeypatch.setattr(sys, "argv", [
            "run_genome_annotation.py", str(fasta), str(annotation), "-m", "org/model",
            "-o", str(output), "--no_sort", "--keep_db", "--num_workers", "0",
        ])
        rga.main()

    output1, output2 = tmp_path / "one.gff3", tmp_path / "two.gff3"
    run(output1, gff)
    db1, = tmp_path.glob(f"{output1.name}.*.transgenic.db")
    before = db1.read_bytes()
    run(output2, gff_other)
    assert model.calls == 2
    assert db1.read_bytes() == before and len(list(tmp_path.glob(f"{output2.name}.*.transgenic.db"))) == 1

    prior_checkpoint = Path(f"{output1}.ckpt.json").read_bytes()
    prior_output = output1.read_bytes()
    def failing_model(*args, **kwargs):
        raise OSError("interrupted model load")

    with monkeypatch.context() as patch:
        patch.setattr(rga.AutoModel, "from_pretrained", failing_model)
        with pytest.raises(SystemExit) as exc:
            run(output1, gff_other)
        assert exc.value.code == 1
    assert db1.read_bytes() == before
    assert Path(f"{output1}.ckpt.json").read_bytes() == prior_checkpoint
    assert output1.read_bytes() == prior_output

    def failing_build(**kwargs):
        Path(kwargs["db"]).write_bytes(b"partial")
        raise OSError("interrupted preprocessing")

    monkeypatch.setattr(rga, "genome2GSFDataset", failing_build)
    with pytest.raises(SystemExit) as exc:
        run(output1, gff)
    assert exc.value.code == 1
    assert db1.read_bytes() == before
    assert list(tmp_path.glob(".annotation-db-*")) == []


def test_same_output_cannot_be_used_by_two_annotation_runs(monkeypatch, tmp_path):
    import fcntl

    rga, _ = _load_run_genome_annotation(monkeypatch)
    output = tmp_path / "contended.gff3"
    output.write_text("existing output")
    monkeypatch.setattr(sys, "argv", [
        "run_genome_annotation.py", "not-opened.fa", "not-opened.gff3", "-o", str(output),
    ])

    with Path(f"{output}.lock").open("a") as locked:
        fcntl.flock(locked.fileno(), fcntl.LOCK_EX)
        with pytest.raises(SystemExit, match="Another annotation run"):
            rga.main()
    assert output.read_text() == "existing output"


def test_run_self_prompted_sh_passes_model_to_stage1_and_valid_syntax():
    script = ROOT / "examples" / "run_self_prompted.sh"
    res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    text = script.read_text()
    stage1_chunk = text.split("=== Stage 1:")[1].split("=== Stage 2:")[0]
    assert '--model "$MODEL"' in stage1_chunk
