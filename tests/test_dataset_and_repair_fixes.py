"""Regression tests for Issue #82 (related #76, #34): corpus repair, dataset/collate, preprocess, standardize_gff."""
from __future__ import annotations

import ast
import importlib.util
import sys
import types
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

duckdb = pytest.importorskip("duckdb")


def _load_by_path(rel_path: str, name: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_preprocess_module():
    """Load preprocess.py without pulling in torch in torch-free environments."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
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
        return _load_by_path("src/transgenic/datasets/preprocess.py", "transgenic.datasets.preprocess")
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


def _make_torch_shim():
    """Minimal numpy-backed torch/transformers shim for executing datasets.py in CPU-only CI."""

    class _Tensor:
        def __init__(self, arr):
            self.arr = np.asarray(arr)

        @property
        def shape(self):
            return self.arr.shape

        @property
        def dtype(self):
            return self.arr.dtype

        @property
        def device(self):
            return "cpu"

        @property
        def ndim(self):
            return self.arr.ndim

        def flatten(self):
            return _Tensor(self.arr.reshape(-1))

        def item(self):
            return self.arr.item()

        def numpy(self):
            return self.arr

        def tolist(self):
            return self.arr.tolist()

        def __getitem__(self, item):
            res = self.arr[item]
            return _Tensor(res) if isinstance(res, np.ndarray) else res

        def __ne__(self, other):
            if other is None:
                return NotImplemented
            other_val = other.arr if isinstance(other, _Tensor) else other
            return _Tensor(self.arr != other_val)

        def __eq__(self, other):
            if other is None:
                return NotImplemented
            other_val = other.arr if isinstance(other, _Tensor) else other
            return _Tensor(self.arr == other_val)

        def __array__(self, dtype=None):
            return np.asarray(self.arr, dtype=dtype) if dtype is not None else self.arr

    def _pad(tensor, pad, value=0):
        arr = tensor.arr
        # PyTorch pad tuple starts from last dim backwards: (last_left, last_right, ...)
        pad_pairs = [(0, 0)] * arr.ndim
        for i in range(0, len(pad), 2):
            axis = arr.ndim - 1 - (i // 2)
            pad_pairs[axis] = (int(pad[i]), int(pad[i + 1]))
        return _Tensor(np.pad(arr, pad_pairs, mode="constant", constant_values=value))

    torch_mod = types.ModuleType("torch")
    nn_mod = types.ModuleType("torch.nn")
    f_mod = types.ModuleType("torch.nn.functional")
    utils_mod = types.ModuleType("torch.utils")
    data_mod = types.ModuleType("torch.utils.data")

    f_mod.pad = _pad
    nn_mod.functional = f_mod
    torch_mod.nn = nn_mod
    torch_mod.utils = utils_mod
    utils_mod.data = data_mod
    torch_mod.Tensor = _Tensor
    torch_mod.float32 = np.float32
    torch_mod.float16 = np.float16
    torch_mod.int64 = np.int64
    torch_mod.bool = np.bool_
    torch_mod.from_numpy = lambda a: _Tensor(np.asarray(a))
    torch_mod.tensor = lambda x, dtype=None, device=None: _Tensor(np.array(x, dtype=dtype))
    torch_mod.LongTensor = lambda x: _Tensor(np.array(x, dtype=np.int64))
    torch_mod.ones = lambda shape, dtype=np.float32, device=None: _Tensor(np.ones(shape, dtype=dtype))
    torch_mod.ones_like = lambda t, dtype=None, device=None: _Tensor(
        np.ones(t.shape, dtype=dtype or t.dtype)
    )
    torch_mod.zeros = lambda shape, dtype=np.float32, device=None: _Tensor(np.zeros(shape, dtype=dtype))
    torch_mod.stack = lambda seq, dim=0: _Tensor(np.stack([s.arr for s in seq], axis=dim))
    torch_mod.cat = lambda seq, dim=0: _Tensor(np.concatenate([s.arr for s in seq], axis=dim))
    def _randint(low_or_high, high_or_size=None, size=None):
        if size is None and isinstance(high_or_size, tuple):
            return _Tensor(np.random.randint(0, low_or_high, size=high_or_size))
        return _Tensor(np.random.randint(low_or_high, high_or_size, size=size or (1,)))

    torch_mod.randint = _randint
    torch_mod.all = lambda t: bool(np.all(t.arr))
    torch_mod.equal = lambda a, b: bool(np.array_equal(a.arr, b.arr))

    class _Dataset:
        pass

    class _DataLoader:
        pass

    data_mod.Dataset = _Dataset
    data_mod.DataLoader = _DataLoader

    tf_mod = types.ModuleType("transformers")

    class _AutoTokenizer:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            raise RuntimeError("stubbed AutoTokenizer")

    tf_mod.AutoTokenizer = _AutoTokenizer
    return torch_mod, nn_mod, f_mod, utils_mod, data_mod, tf_mod


def _load_datasets_module():
    """Return (datasets_mod, torch_mod, is_real_torch)."""
    try:
        import torch
        import transformers  # noqa: F401
        if str(ROOT / "src") not in sys.path:
            sys.path.insert(0, str(ROOT / "src"))
        import transgenic.datasets.datasets as ds_mod
        return ds_mod, torch, True
    except ImportError:
        pass

    torch_mod, nn_mod, f_mod, utils_mod, data_mod, tf_mod = _make_torch_shim()
    saved = {}
    stub_mods = {
        "torch": torch_mod,
        "torch.nn": nn_mod,
        "torch.nn.functional": f_mod,
        "torch.utils": utils_mod,
        "torch.utils.data": data_mod,
        "transformers": tf_mod,
        "transgenic": types.ModuleType("transgenic"),
        "transgenic.datasets": types.ModuleType("transgenic.datasets"),
        "transgenic.utils": types.ModuleType("transgenic.utils"),
        "transgenic.utils.sequence": types.ModuleType("transgenic.utils.sequence"),
        "transgenic.model": types.ModuleType("transgenic.model"),
        "transgenic.model.tokenization_transgenic": types.ModuleType("transgenic.model.tokenization_transgenic"),
    }
    stub_mods["transgenic"].__path__ = [str(ROOT / "src" / "transgenic")]
    stub_mods["transgenic.datasets"].__path__ = [str(ROOT / "src" / "transgenic" / "datasets")]
    stub_mods["transgenic.utils"].__path__ = [str(ROOT / "src" / "transgenic" / "utils")]
    stub_mods["transgenic.model"].__path__ = [str(ROOT / "src" / "transgenic" / "model")]
    stub_mods["transgenic.utils.sequence"].segmentSequence = lambda seq, piece_size=6144: [
        seq[i:i + piece_size] for i in range(0, len(seq), piece_size)
    ] or [""]
    stub_mods["transgenic.utils.sequence"].scanGlobalAttentionTokens = lambda *a, **k: []
    stub_mods["transgenic.utils.sequence"].mask_sequences = lambda x: (x, x)
    stub_mods["transgenic.model.tokenization_transgenic"].GFFTokenizer = object

    for name, mod in stub_mods.items():
        saved[name] = sys.modules.get(name)
        sys.modules[name] = mod
    try:
        ds_mod = _load_by_path("src/transgenic/datasets/datasets.py", "transgenic.datasets.datasets")
        return ds_mod, torch_mod, False
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


# ---------------------------------------------------------------------------
# 1. b6_corpus_repair: blocks=ctx.blocks[chrom] + strict is_seed invariant
# ---------------------------------------------------------------------------
def test_b6_corpus_repair_cross_block_overhang_replays_and_keeps_strict_is_seed(tmp_path, monkeypatch):
    """#82/#76: repair_tile passes blocks=ctx.blocks[chrom] to LK.tile_masks; is_seed stays strict."""
    import random
    from transgenic.evidence import b6_corpus_repair as CR
    from transgenic.evidence import leakage as LK

    b5 = _load_by_path("src/transgenic/datasets/build_b5.py", "_test_build_b5_82")
    monkeypatch.setattr(LK, "load_build_b5", lambda: b5)

    rng = random.Random(42)
    chrom_len = 60000
    seq = "".join(rng.choice("ACGT") for _ in range(chrom_len))
    fasta = tmp_path / "g.fa"
    fasta.write_text(f">Chr1\n{seq}\n")

    # Tile window will be [10000, 40720), overhanging train [0, 20000) and valid [20000, 60000) -> split='valid'.
    # - g_tr_in: train gene inside [12001, 12600] -> masked by #76 bidirectional overhang inside valid tile!
    # - g_va_in: valid gene inside [25001, 25600] -> remains labelled inside valid tile.
    # - g_tr_edge: train gene crossing left edge [9801, 10200] -> NOT a seed in is_seed (not in b6-intervals-v2).
    # - g_te_edge: test gene crossing right edge [40501, 41000] -> IS a seed in is_seed -> repaired via manifest.
    genes = [
        ("Chr1", "g_tr_edge", "+", 9801, 10200, "train"),
        ("Chr1", "g_tr_in", "+", 12001, 12600, "train"),
        ("Chr1", "g_va_in", "+", 25001, 25600, "valid"),
        ("Chr1", "g_te_edge", "+", 40501, 41000, "test"),
    ]
    gff_lines = ["##gff-version 3"]
    split_lines = ["species_id\tgene_id\torthogroup_id\tsplit\tstrict_holdout\tseed\tsource_version"]
    for i, (ch, gid, st, s1, e1, sp) in enumerate(genes):
        gff_lines += [
            f"{ch}\tt\tgene\t{s1}\t{e1}\t.\t{st}\t.\tID={gid};Name={gid}",
            f"{ch}\tt\tmRNA\t{s1}\t{e1}\t.\t{st}\t.\tID={gid}.1;Parent={gid}",
            f"{ch}\tt\tCDS\t{s1}\t{e1}\t.\t{st}\t0\tID={gid}.1.c;Parent={gid}.1",
        ]
        split_lines.append(f"Athaliana\t{gid}\tOG{i}\t{sp}\tfalse\t123\tv1")
    gff = tmp_path / "g.gff3"
    gff.write_text("\n".join(gff_lines) + "\n")
    splits = tmp_path / "splits.tsv"
    splits.write_text("\n".join(split_lines) + "\n")
    flags = tmp_path / "flags.tsv"
    flags.write_text("species_id\tgene_id\ttranscript_id\tflag\tstart\tend\n")
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        f"species_id\tspecies\ttable_s1_version\tfasta\tfasta_md5\tgff\tgff_md5\tnote\n"
        f"Athaliana\tA\tTAIR10\t{fasta}\t\t{gff}\t\t\n"
    )

    monkeypatch.setattr(b5.gc, "WINDOW_TIERS", (30720,))
    monkeypatch.setattr(b5.gc, "DECOY_MAX", 0)
    monkeypatch.setattr(b5.gc, "block_splits", lambda clen, block_rng, **kw: [(0, 20000, "train"), (20000, clen, "valid")])
    monkeypatch.setattr(b5.gc, "tile_windows", lambda clen, tier, offset=0: [(10000, 40720)])

    base_db = tmp_path / "base.db"
    b5.build_b5_database(str(base_db), str(manifest), str(splits), rc="none", verify_md5=False,
                         window_policy="tile6144-v3", seed=123)

    lk_model = LK.build_leakage_model(
        corpus_db=str(base_db), species="Athaliana", splits_path=str(splits),
        flags_path=str(flags), build_flags=[str(flags)], seed=123, verify_tiles=True,
    )
    iv_path = tmp_path / "intervals.jsonl"
    LK.write_interval_manifest(lk_model.interval_manifest, iv_path)

    # Without blocks=ctx.blocks[chrom], repair_tile previously failed with RepairError("A40 tile does not replay").
    # With bidirectional is_seed, g_tr_edge would have crashed with "has no component in the interval manifest".
    report, measured = CR.measure(
        str(base_db), splits=str(splits), flags=str(flags), build_flags=[str(flags)],
        seed=123, manifests=[str(iv_path)],
    )
    assert report.species["Athaliana"]["tiles_repaired"] == 1
    assert report.species["Athaliana"]["edge_partial_unmasked"] == 1

    out_db = tmp_path / "repaired.db"
    freeze = tmp_path / "freeze.json"
    CR.apply(
        str(base_db), str(out_db), str(freeze), splits=str(splits), flags=str(flags),
        build_flags=[str(flags)], seed=123, manifests=[str(iv_path)],
    )
    con = duckdb.connect(str(out_db), read_only=True)
    try:
        seq_out, gff_out = con.execute("SELECT sequence, gff FROM geneList WHERE NOT is_rc").fetchone()
        # Inside #76-masked g_tr_in remains N-masked; edge-crossing test gene g_te_edge [40500, 40720) is repaired-masked.
        assert seq_out[12000 - 10000:12600 - 10000] == "N" * 600
        assert seq_out[40500 - 10000:40720 - 10000] == "N" * 220
        assert seq_out[25000 - 10000:25600 - 10000] != "N" * 600
        assert gff_out != "<empty>"
        wg_ids = [r[0] for r in con.execute("SELECT gene_id FROM window_genes WHERE NOT is_rc").fetchall()]
        assert wg_ids == ["g_va_in"]
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 2. preprocess.py: numeric chromosome IDs & zero-overlap guard
# ---------------------------------------------------------------------------
def test_preprocess_numeric_chrom_ids_and_zero_overlap_error(tmp_path):
    """#82: GFF chromosome column read as str so '1' matches FASTA '>1', and zero overlap raises."""
    pp = _load_preprocess_module()

    fa = tmp_path / "maize.fa"
    fa.write_text(">1\n" + ("ACGT" * 5) + "\n")
    gff_num = tmp_path / "maize.gff3"
    gff_num.write_text(
        "1\tphyto\tgene\t1\t8\t.\t+\t.\tID=g1\n"
        "1\tphyto\texon\t1\t4\t.\t+\t.\tID=e1;Parent=g1\n"
    )
    out_tsv = tmp_path / "maize_seg.tsv"
    pp.genome2PreprocessedSegmentationDt(str(out_tsv), str(fa), str(gff_num), "Zma", 20, 20, num_classes=14)
    line = out_tsv.read_text().splitlines()[0]
    seq, blob_repr, org, chrom, start, end = line.split("\t")
    arr = np.frombuffer(zlib.decompress(ast.literal_eval(blob_repr)), dtype=np.float32).reshape(len(seq), 14)
    assert (org, chrom, int(start), int(end)) == ("Zma", "1", 0, 20)
    assert np.all(arr[0:8, 0] == 1.0)
    assert np.all(arr[0:4, 2] == 1.0)

    # Also verify genome2SegmentationDataset preserves string chromosome IDs in DuckDB
    seg_db = tmp_path / "seg_raw.db"
    pp.genome2SegmentationDataset(str(fa), str(gff_num), "zma", str(seg_db))
    con = duckdb.connect(str(seg_db), read_only=True)
    try:
        rows = con.sql("SELECT chromosome, feature FROM zma_gff").fetchall()
        assert rows == [("1", "gene"), ("1", "exon")]
    finally:
        con.close()

    # Non-empty GFF with zero overlap against FASTA chromosomes must fail explicitly instead of all-zero labels
    gff_mismatch = tmp_path / "mismatch.gff3"
    gff_mismatch.write_text("Chr1\tphyto\tgene\t1\t8\t.\t+\t.\tID=g1\n")
    with pytest.raises(ValueError, match="zero overlap"):
        pp.genome2PreprocessedSegmentationDt(str(tmp_path / "bad.tsv"), str(fa), str(gff_mismatch), "Zma", 20, 20)


# ---------------------------------------------------------------------------
# 3. scripts/standardize_gff.py: multi-parent Parent=t1,t2 & CDS phase fix
# ---------------------------------------------------------------------------
def test_standardize_gff_multiparent_and_cds_phase_fix(tmp_path):
    """#82: multi-parent Parent=t1,t2 links to all matching parents; _fix_inverted_cds updates + strand phase."""
    sg = _load_by_path("scripts/standardize_gff.py", "_test_standardize_gff_82")

    # Direct unit test of _fix_inverted_cds phase semantics
    cds_plus = [
        {"start": 10, "end": 30, "strand": "+", "phase": "0"},
        {"start": 29, "end": 60, "strand": "+", "phase": "0"},  # trim_bp = 31 - 29 = 2 -> (0 - 2) % 3 = 1
        {"start": 59, "end": 90, "strand": "+", "phase": "2"},  # trim_bp = 61 - 59 = 2 -> (2 - 2) % 3 = 0
    ]
    assert sg._fix_inverted_cds(cds_plus) == 2
    assert [(c["start"], c["end"], c["phase"]) for c in cds_plus] == [
        (10, 30, "0"),
        (31, 60, "1"),
        (61, 90, "0"),
    ]

    # '-' strand: 5' coordinate is end (untouched), so phase must remain unchanged
    cds_minus = [
        {"start": 10, "end": 30, "strand": "-", "phase": "2"},
        {"start": 29, "end": 60, "strand": "-", "phase": "1"},
    ]
    assert sg._fix_inverted_cds(cds_minus) == 1
    assert [(c["start"], c["end"], c["phase"]) for c in cds_minus] == [
        (10, 30, "2"),
        (31, 60, "1"),
    ]

    # Invalid phase '.' on '+' strand should not crash
    cds_dot = [
        {"start": 10, "end": 30, "strand": "+", "phase": "0"},
        {"start": 29, "end": 60, "strand": "+", "phase": "."},
    ]
    assert sg._fix_inverted_cds(cds_dot) == 1
    assert cds_dot[1]["start"] == 31 and cds_dot[1]["phase"] == "."

    # End-to-end standardize_gff with comma-separated multi-parent + overlapping CDS on + and - strands
    in_gff = tmp_path / "in.gff3"
    out_gff = tmp_path / "out.gff3"
    in_gff.write_text(
        "Chr1\tsrc\tgene\t10\t200\t.\t+\t.\tID=g1\n"
        "Chr1\tsrc\tmRNA\t10\t200\t.\t+\t.\tID=t1;Parent=g1\n"
        "Chr1\tsrc\tmRNA\t10\t200\t.\t+\t.\tID=t2;Parent=g1\n"
        "Chr1\tsrc\texon\t10\t30\t.\t+\t.\tID=ex_shared;Parent=t1,t2\n"
        "Chr1\tsrc\texon\t29\t90\t.\t+\t.\tID=ex_t1_2;Parent=t1\n"
        "Chr1\tsrc\texon\t100\t150\t.\t+\t.\tID=ex_t2_2;Parent=t2,missing_t\n"
        "Chr1\tsrc\tCDS\t10\t30\t.\t+\t0\tID=cds_shared;Parent=t1,t2\n"
        "Chr1\tsrc\tCDS\t29\t90\t.\t+\t0\tID=cds_t1_2;Parent=t1\n"
        "Chr1\tsrc\tCDS\t100\t150\t.\t+\t0\tID=cds_t2_2;Parent=t2\n"
        "Chr1\tsrc\tgene\t300\t400\t.\t-\t.\tID=g2\n"
        "Chr1\tsrc\tmRNA\t300\t400\t.\t-\t.\tID=t3;Parent=g2\n"
        "Chr1\tsrc\tCDS\t300\t330\t.\t-\t2\tID=c3_1;Parent=t3\n"
        "Chr1\tsrc\tCDS\t329\t360\t.\t-\t1\tID=c3_2;Parent=t3\n"
    )
    sg.standardize_gff(str(in_gff), str(out_gff), "Ath", "testtool")
    text = out_gff.read_text()
    assert "Dropped orphan features" not in text

    rows = [line.split("\t") for line in text.splitlines() if line and not line.startswith("#")]
    cds_rows = [r for r in rows if r[2] == "CDS"]
    exon_rows = [r for r in rows if r[2] == "exon"]
    # t1 has 2 CDS + 2 exons, t2 has 2 CDS + 2 exons, t3 has 2 CDS + 2 exons
    assert len(cds_rows) == 6
    assert len(exon_rows) == 6
    # Shared CDS linked independently to both t1 and t2 with distinct Parents
    t1_cds = [(int(r[3]), int(r[4]), r[7], r[8]) for r in cds_rows if "Parent=Ath_g000001.t1" in r[8]]
    t2_cds = [(int(r[3]), int(r[4]), r[7], r[8]) for r in cds_rows if "Parent=Ath_g000001.t2" in r[8]]
    t3_cds = [(int(r[3]), int(r[4]), r[7], r[8]) for r in cds_rows if "Parent=Ath_g000002.t1" in r[8]]
    assert [(s, e, ph) for s, e, ph, _ in t1_cds] == [(10, 30, "0"), (31, 90, "1")]
    assert [(s, e, ph) for s, e, ph, _ in t2_cds] == [(10, 30, "0"), (100, 150, "0")]
    assert [(s, e, ph) for s, e, ph, _ in t3_cds] == [(300, 330, "2"), (331, 360, "1")]


# ---------------------------------------------------------------------------
# 4. datasets.py helpers, datasets, and collate functions
# ---------------------------------------------------------------------------
def _make_seg_db(path: Path, rows, *, with_weights: bool = False):
    """Create a preprocessed segmentation DuckDB table.

    rows: list of (rn, seq, label_arr[, weight_arr])
    """
    con = duckdb.connect(str(path))
    cols = "rn INT, sequence VARCHAR, label BLOB, organism VARCHAR, chromosome VARCHAR, start INT, fin INT"
    if with_weights:
        cols += ", weights_blob BLOB"
    con.sql(f"CREATE TABLE data ({cols})")
    for item in rows:
        rn, seq, lab = item[:3]
        lab_blob = zlib.compress(np.ascontiguousarray(lab, dtype=np.float32).tobytes())
        if with_weights:
            w_arr = item[3] if len(item) > 3 else None
            w_blob = zlib.compress(np.ascontiguousarray(w_arr, dtype=np.float32).tobytes()) if w_arr is not None else None
            con.execute(
                "INSERT INTO data VALUES (?,?,?,?,?,?,?,?)",
                [rn, seq, lab_blob, "Ath", "Chr1", 0, len(seq), w_blob],
            )
        else:
            con.execute(
                "INSERT INTO data VALUES (?,?,?,?,?,?,?)",
                [rn, seq, lab_blob, "Ath", "Chr1", 0, len(seq)],
            )
    con.close()


def _exercise_datasets_suite(ds_mod, torch_mod, tmp_path, monkeypatch):
    # A. isoformData: 1-indexed fallback & inference mode guard
    iso_db = tmp_path / "iso.db"
    con = duckdb.connect(str(iso_db))
    con.sql(
        "CREATE TABLE geneList (rn INT, geneModel VARCHAR, start INT, fin INT, strand VARCHAR, "
        "chromosome VARCHAR, sequence VARCHAR, gff VARCHAR, static_fpb INT, static_tpb INT, "
        "five_prime_buf INT, three_prime_buf INT)"
    )
    # Deliberately omit rn=1 so idx=0 -> rn=1 fails and triggers fallback to valid 1-indexed rn=2
    con.execute(
        "INSERT INTO geneList VALUES (2,'g2',0,12,'+','Chr1','ACGTACGTACGT','0|CDS1|12|+|A>CDS1',0,0,0,0)"
    )
    con.close()

    class _DummyEncTok:
        pad_token_id = 4

        def batch_encode_plus(self, seqs, **kw):
            return {"input_ids": torch_mod.tensor([[1, 2, 3, 4]] * len(seqs), dtype=torch_mod.int64)}

    class _DummyDecTok:
        vocab = {"</s>": 2}

        def batch_encode_plus(self, gffs, **kw):
            return {"input_ids": torch_mod.tensor([[0, 5, 6, 7, 2]], dtype=torch_mod.int64)}

    iso_inf = ds_mod.isoformData.__new__(ds_mod.isoformData)
    iso_inf.db = str(iso_db)
    iso_inf.mode = "inference"
    iso_inf.shuffle = False
    iso_inf.global_attention = False
    iso_inf.maxlength = 4
    iso_inf.encoder_tokenizer = _DummyEncTok()
    iso_inf.decoder_tokenizer = _DummyDecTok()

    # Constrain randint to verify it asks for [1, len+1) -> picking 2 (never 0!)
    seen_bounds = []

    def _fake_randint(low, high=None, size=(1,)):
        seen_bounds.append((low, high))
        return torch_mod.tensor([2], dtype=torch_mod.int64)

    with monkeypatch.context() as mp:
        mp.setattr(ds_mod.torch, "randint", _fake_randint)
        mp.setattr(iso_inf, "__len__", lambda: 2)
        out_inf = iso_inf[0]
        assert out_inf[3] is None and out_inf[4] == "g2"
        assert seen_bounds == [(1, 3)]

        iso_inf.mode = "training"
        out_tr = iso_inf[0]
        assert out_tr[3].shape == (1, 4) and int(out_tr[3][0, -1].item()) == 2

    # B. _load_preprocessed_segment_row: class inference, slicing, and error cases
    seg_db = tmp_path / "seg9.db"
    lab9 = np.zeros((8, 9), dtype=np.float32)
    lab9[:, 2] = 1.0
    w9 = np.full((8, 9), 2.0, dtype=np.float32)
    lab14 = np.zeros((8, 14), dtype=np.float32)
    lab14[:, 13] = 1.0
    w14 = np.full((8, 14), 3.0, dtype=np.float32)
    _make_seg_db(seg_db, [(1, "ACGTACGT", lab9, w9), (2, "TGCATGCA", lab14, w14)], with_weights=True)

    seq1, c1, wt1, *_ = ds_mod._load_preprocessed_segment_row(str(seg_db), 1, num_classes=9)
    assert seq1 == "ACGTACGT" and c1.shape == (8, 9) and wt1.shape == (8, 9)

    # stored_classes > num_classes slices cleanly on both label and weights
    seq2, c2_9, wt2_9, *_ = ds_mod._load_preprocessed_segment_row(str(seg_db), 2, num_classes=9)
    assert seq2 == "TGCATGCA" and c2_9.shape == (8, 9) and wt2_9.shape == (8, 9)

    # stored_classes < num_classes fails clearly
    with pytest.raises(ValueError, match="fewer than|stored classes < requested"):
        ds_mod._load_preprocessed_segment_row(str(seg_db), 1, num_classes=14)

    # Indivisible blob fails clearly
    bad_db = tmp_path / "bad_blob.db"
    _make_seg_db(bad_db, [(1, "ACGTACGT", np.zeros((5, 3), dtype=np.float32))])
    with pytest.raises(ValueError, match="not divisible"):
        ds_mod._load_preprocessed_segment_row(str(bad_db), 1, num_classes=3)

    # C. _fetch_segment_window + both preprocessed datasets: no cross-split leak or RecursionError
    amb_db = tmp_path / "amb.db"
    _make_seg_db(
        amb_db,
        [
            (1, "ACGTNCGT", lab14, w14),  # eligible train, has N
            (2, "ACGTACGT", lab14, w14),  # eligible train, clean
            (3, "TGCATGCA", lab14, w14),  # DIFFERENT split (not in eligible_rns!)
        ],
        with_weights=True,
    )
    # Resamples iteratively within eligible_rns=[1, 2] to rn=2
    seq_f, *_ = ds_mod._fetch_segment_window(str(amb_db), 1, num_classes=14, eligible_rns=[1, 2], filter_ambiguous=True)
    assert seq_f == "ACGTACGT"

    # When only N-containing rows are eligible, never leaks rn=3 and raises RuntimeError (no RecursionError)
    with pytest.raises(RuntimeError, match="unambiguous"):
        ds_mod._fetch_segment_window(str(amb_db), 1, num_classes=14, eligible_rns=[1], filter_ambiguous=True)

    # Empty eligible_rns fails loudly
    with pytest.raises(ValueError, match="empty"):
        ds_mod._fetch_segment_window(str(amb_db), 1, num_classes=14, eligible_rns=[], filter_ambiguous=True)

    # When eligible_rns=None and all DB rows contain N, fails iteratively with RuntimeError (no RecursionError)
    all_n_db = tmp_path / "all_n.db"
    _make_seg_db(all_n_db, [(1, "ACGTNCGT", lab14), (2, "TGCANGCA", lab14)], with_weights=False)
    with pytest.raises(RuntimeError, match="unambiguous"):
        ds_mod._fetch_segment_window(str(all_n_db), 1, num_classes=14, eligible_rns=None, filter_ambiguous=True)

    # allow_ambiguous / filter_ambiguous=False admits the N-containing row directly
    seq_allow, *_ = ds_mod._fetch_segment_window(str(amb_db), 1, num_classes=14, eligible_rns=[1], filter_ambiguous=False)
    assert seq_allow == "ACGTNCGT"

    # Shape error is never caught for DB recursion
    with pytest.raises(ValueError, match="stored classes < requested"):
        ds_mod._fetch_segment_window(str(seg_db), 1, num_classes=14)

    # Both NT and Hyena preprocessed dataset classes share _fetch_segment_window & eligible_rns
    class _HybridTok:
        pad_token_id = 0

        def batch_encode_plus(self, seqs, **kw):
            s = seqs[0]
            if kw.get("padding") == "max_length":
                return {"input_ids": torch_mod.tensor([[1] * 1024] * len(seqs), dtype=torch_mod.int64)}
            return {"input_ids": torch_mod.tensor([[1] * (len(s) + 1)], dtype=torch_mod.int64)}

    nt_ds = ds_mod.preprocessedSegmentationDataset.__new__(ds_mod.preprocessedSegmentationDataset)
    nt_ds.db = str(amb_db)
    nt_ds.num_classes = 14
    nt_ds.eligible_rns = [1, 2]
    nt_ds.allow_ambiguous = False
    nt_ds.max_retries = 8
    nt_ds.encoder_tokenizer = _HybridTok()
    assert len(nt_ds) == 2
    nt_item = nt_ds[0]
    assert len(nt_item) == 8 and nt_item[2].shape == (8, 14)

    hy_ds = ds_mod.preprocessedSegmentationDatasetHyena.__new__(ds_mod.preprocessedSegmentationDatasetHyena)
    hy_ds.db = str(amb_db)
    hy_ds.num_classes = 14
    hy_ds.eligible_rns = [1]
    hy_ds.allow_ambiguous = False
    hy_ds.max_retries = 8
    hy_ds.encoder_tokenizer = _HybridTok()
    with pytest.raises(RuntimeError, match="unambiguous"):
        _ = hy_ds[0]

    # D. Collate functions: 7-tuple, 8-tuple, mixed 7/8-tuple, and variable seq_len
    # Hyena segment collate
    h1 = ({"input_ids": torch_mod.tensor([[1, 2, 3, 4]], dtype=torch_mod.int64)},
          torch_mod.tensor([[True, True, True, True]], dtype=torch_mod.bool),
          torch_mod.ones((4, 14), dtype=torch_mod.float32), "Ath", "Chr1", 0, 4)
    h2 = ({"input_ids": torch_mod.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch_mod.int64)},
          torch_mod.tensor([[True, True, True, True, True, True]], dtype=torch_mod.bool),
          torch_mod.ones((6, 14), dtype=torch_mod.float32), "Ath", "Chr1", 0, 6)
    w2 = torch_mod.tensor(np.full((6, 14), 3.0, dtype=np.float32))

    # Pure 7-tuple or all-None weights -> 7-tuple
    out_h7 = ds_mod.hyena_segment_collate_fn([h1, h2])
    assert len(out_h7) == 7 and out_h7[2].shape == (2, 6, 14)
    out_h7_none = ds_mod.hyena_segment_collate_fn([h1 + (None,), h2 + (None,)])
    assert len(out_h7_none) == 7

    # Mixed 7-tuple + 8-tuple -> 8-tuple with 1.0 on real nucleotides of unweighted row, 0.0 on left-pad
    out_hmix = ds_mod.hyena_segment_collate_fn([h1, h2 + (w2,)])
    assert len(out_hmix) == 8 and out_hmix[7].shape == (2, 6, 14)
    assert np.all(out_hmix[7].numpy()[0, :2, :] == 0.0)
    assert np.all(out_hmix[7].numpy()[0, 2:, :] == 1.0)
    assert np.all(out_hmix[7].numpy()[1, :, :] == 3.0)

    # NT segment_collate_fn: variable seq_len & mixed 7/8-tuple
    n1 = (torch_mod.ones((1, 1024), dtype=torch_mod.int64),
          torch_mod.tensor(np.ones((1, 1024), dtype=bool)),
          torch_mod.ones((4, 14), dtype=torch_mod.float32), "Ath", "Chr1", 0, 4)
    n2 = (torch_mod.ones((2, 1024), dtype=torch_mod.int64),
          torch_mod.tensor(np.ones((2, 1024), dtype=bool)),
          torch_mod.ones((6, 14), dtype=torch_mod.float32), "Ath", "Chr1", 0, 6)
    out_n7 = ds_mod.segment_collate_fn([n1, n2])
    assert len(out_n7) == 7 and out_n7[2].shape == (2, 6, 14)
    assert np.all(out_n7[2].numpy()[0, :4, :] == 1.0)
    assert np.all(out_n7[2].numpy()[0, 4:, :] == 0.0)

    out_nmix = ds_mod.segment_collate_fn([n1, n2 + (w2,)])
    assert len(out_nmix) == 8 and out_nmix[7].shape == (2, 6, 14)
    assert np.all(out_nmix[7].numpy()[0, :4, :] == 1.0)
    assert np.all(out_nmix[7].numpy()[0, 4:, :] == 0.0)
    assert np.all(out_nmix[7].numpy()[1, :, :] == 3.0)


def test_datasets_fixes_with_numpy_shim_or_torch(tmp_path, monkeypatch):
    """Execute datasets.py fixes against DuckDB using real torch if available or numpy shim."""
    ds_mod, torch_mod, _ = _load_datasets_module()
    _exercise_datasets_suite(ds_mod, torch_mod, tmp_path, monkeypatch)


def test_datasets_fixes_real_torch(tmp_path, monkeypatch):
    """Full real-PyTorch verification for pgl-gpu (skips when torch/transformers absent)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    import transgenic.datasets.datasets as ds_mod
    _exercise_datasets_suite(ds_mod, torch, tmp_path, monkeypatch)
