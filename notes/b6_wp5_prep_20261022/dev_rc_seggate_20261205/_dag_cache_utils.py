"""Shared cache provenance, atomic I/O, GFF3/fusion-audit, and torch-optional import helpers.

Pure Python (+ optional NumPy): never imports PyTorch at module load time so CPU-only test
environments (`outrigger-env`) can import and test all DAG / bridge / Chr4 modules cleanly.
"""
from __future__ import annotations

import collections
import contextlib
import hashlib
import importlib.util
import json
import os
import tempfile
import time
import types
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

_GSF_GRAMMAR_CACHE: Dict[str, Any] = {}


@contextlib.contextmanager
def temporary_torch_stub_if_missing() -> Iterator[None]:
    """Provide minimal dummy `torch` submodules while importing pure-Python helpers from torch modules.

    Restores `sys.modules` immediately on exit so `pytest.importorskip("torch")` in other test suites
    still accurately reports `torch` as unavailable when it is not installed.
    """
    import sys

    try:
        import torch  # noqa: F401
        has_torch = True
    except ImportError:
        has_torch = False

    if has_torch:
        yield
        return

    keys = ("torch", "torch.nn", "torch.nn.functional", "torch.utils", "torch.utils.checkpoint")
    saved = {k: sys.modules.get(k) for k in keys}
    try:
        torch_mod = types.ModuleType("torch")
        nn_mod = types.ModuleType("torch.nn")
        f_mod = types.ModuleType("torch.nn.functional")
        utils_mod = types.ModuleType("torch.utils")
        ckpt_mod = types.ModuleType("torch.utils.checkpoint")

        class _DummyModule:
            pass

        nn_mod.Module = _DummyModule
        torch_mod.nn = nn_mod
        torch_mod.utils = utils_mod
        utils_mod.checkpoint = ckpt_mod
        torch_mod.Tensor = object
        torch_mod.LongTensor = object
        torch_mod.FloatTensor = object
        torch_mod.device = object
        torch_mod.no_grad = lambda: (lambda fn: fn)

        sys.modules["torch"] = torch_mod
        sys.modules["torch.nn"] = nn_mod
        sys.modules["torch.nn.functional"] = f_mod
        sys.modules["torch.utils"] = utils_mod
        sys.modules["torch.utils.checkpoint"] = ckpt_mod
        yield
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def configure_offline_hf() -> None:
    """Configure offline HuggingFace environment defaults for air-gapped / HPC execution."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    if not os.environ.get("HF_HOME") and Path("/home/wyim/lsativa_rerun/HFmodels").is_dir():
        os.environ["HF_HOME"] = "/home/wyim/lsativa_rerun/HFmodels"


def load_gsf_grammar(repo_dir: Optional[Union[str, Path]] = None):
    """Load `src/transgenic/utils/gsf_grammar.py` directly without importing `transgenic` or colliding in `sys.modules`."""
    candidates: List[Path] = []
    if repo_dir:
        candidates.append(Path(repo_dir) / "src" / "transgenic" / "utils" / "gsf_grammar.py")
    env_repo = os.environ.get("TRANSGENIC_REPO_DIR", "").strip()
    if env_repo:
        candidates.append(Path(env_repo) / "src" / "transgenic" / "utils" / "gsf_grammar.py")
    repo_root = Path(__file__).resolve().parents[3]
    candidates.append(repo_root / "src" / "transgenic" / "utils" / "gsf_grammar.py")
    candidates.append(Path(__file__).resolve().parent.parent / "src_head" / "src" / "transgenic" / "utils" / "gsf_grammar.py")
    candidates.append(Path("/home/wyim/wp5/src_40c96b8/src/transgenic/utils/gsf_grammar.py"))

    for cand in candidates:
        if cand.is_file():
            key = str(cand.resolve())
            if key in _GSF_GRAMMAR_CACHE:
                return _GSF_GRAMMAR_CACHE[key]
            spec = importlib.util.spec_from_file_location("_dag_gsf_grammar", str(cand))
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not create module spec for {cand}")
            mod = importlib.util.module_from_spec(spec)
            import sys

            sys.modules[mod.__name__] = mod
            spec.loader.exec_module(mod)
            _GSF_GRAMMAR_CACHE[key] = mod
            return mod
    raise FileNotFoundError(f"Could not locate gsf_grammar.py in {candidates}")


def file_sha256(path: Optional[Union[str, Path]]) -> Optional[str]:
    """Return lowercase hex SHA-256 of an existing regular file, or None if missing/unset."""
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def json_sha256(payload: Any) -> str:
    """Return deterministic SHA-256 hex digest of a JSON-serializable Python structure."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_json_atomic(path: Path, payload: Any, indent: int = 2, sort_keys: bool = True) -> None:
    """Atomically write JSON via a sibling temp file + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=indent, sort_keys=sort_keys) + "\n")
            fh.flush()
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def write_text_atomic(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via a sibling temp file + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def savez_atomic(out_path: Path, **arrays: Any) -> None:
    """Atomically write a NumPy `.npz` archive via sibling `.tmp.npz` + `os.replace`."""
    import numpy as np

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(out_path.parent), prefix=f".{out_path.name}.", suffix=".tmp.npz")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        np.savez(tmp_path, **arrays)
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def check_cache_meta(
    meta_path: Path,
    expected: Dict[str, Any],
    overwrite: bool = False,
) -> Tuple[bool, str]:
    """Fail-closed provenance check for cached artifacts against expected hashes/config."""
    if overwrite:
        return False, "overwrite_requested"
    if not meta_path.is_file():
        return False, "missing_meta"
    try:
        stored = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, "corrupt_meta"
    if not isinstance(stored, dict):
        return False, "corrupt_meta"
    for key, val in expected.items():
        if key not in stored or stored[key] != val:
            return False, f"stale:{key}"
    return True, "ok"


def write_cache_meta(meta_path: Path, payload: Dict[str, Any]) -> None:
    """Write cache provenance metadata atomically."""
    write_json_atomic(meta_path, payload, indent=2, sort_keys=True)


def build_model_provenance_meta(args: Any) -> Dict[str, Any]:
    """Build standard model/checkpoint/config provenance metadata dict from CLI/test args."""
    ckpt = getattr(args, "ckpt", None)
    base_v2 = getattr(args, "base_v2_ckpt", None)
    e22 = getattr(args, "e22_safetensors", None)
    cfg = getattr(args, "config", None)
    return {
        "ckpt": str(ckpt) if ckpt else "",
        "ckpt_sha256": file_sha256(ckpt),
        "base_v2_ckpt": str(base_v2) if base_v2 else "",
        "base_v2_sha256": file_sha256(base_v2),
        "e22_safetensors": str(e22) if e22 else "",
        "e22_safetensors_sha256": file_sha256(e22),
        "config": str(cfg) if cfg else "",
        "config_sha256": file_sha256(cfg),
    }


def encode_dense_window_cache(
    target_dir: Path,
    rows: Sequence[Dict[str, Any]],
    expected_meta: Dict[str, Any],
    encode_one_fn: Callable[[Dict[str, Any], bool], Tuple[Any, Any]],
    modes: Sequence[str] = ("de_novo", "evidence_on"),
    ev_npz_path: Optional[Union[str, Path]] = None,
    overwrite: bool = False,
    tag: str = "dense cache",
    progress_every: int = 25,
    empty_cache_fn: Optional[Callable[[], None]] = None,
) -> Tuple[bool, str]:
    """Verify cache provenance (fail-closed) and rebuild missing/stale float16 dense logit `.npz` caches.

    Never stamps `meta.json` onto unverified legacy caches; unlinks stale `meta.json` before
    modifying any cached array and writes `meta.json` atomically only after ALL items succeed.
    """
    import numpy as np

    if "evidence_on" in modes:
        if not ev_npz_path or not Path(ev_npz_path).is_file():
            raise FileNotFoundError(f"Missing evidence NPZ required for evidence_on ({tag}): {ev_npz_path}")

    meta_path = target_dir / "meta.json"
    meta_ok, meta_reason = check_cache_meta(meta_path, expected_meta, overwrite=overwrite)
    if not meta_ok:
        print(f"  [{tag}: rebuilding due to {meta_reason}]", flush=True)

    missing_by_mode: Dict[str, List[Dict[str, Any]]] = {}
    for mode in modes:
        mdir = target_dir / mode
        mdir.mkdir(parents=True, exist_ok=True)
        missing_by_mode[mode] = (
            list(rows)
            if not meta_ok
            else [r for r in rows if not (mdir / f"rn_{int(r['rn'])}.npz").is_file()]
        )

    need_work = any(missing_by_mode.values())
    if not need_work:
        if not meta_ok:
            # Only reachable if rows is empty; still record verified empty cache cleanly.
            write_cache_meta(meta_path, expected_meta)
        return meta_ok, meta_reason

    if not meta_ok:
        meta_path.unlink(missing_ok=True)

    for mode in modes:
        is_dn = (mode == "de_novo")
        mdir = target_dir / mode
        missing = missing_by_mode[mode]
        if not missing:
            continue
        t0 = time.time()
        for idx, r in enumerate(missing):
            rn = int(r["rn"])
            sl, bl = encode_one_fn(r, is_dn)
            savez_atomic(
                mdir / f"rn_{rn}.npz",
                seg_logits=np.asarray(sl, dtype=np.float16),
                bnd_logits=np.asarray(bl, dtype=np.float16),
            )
            if (idx + 1) % progress_every == 0 or idx + 1 == len(missing):
                if empty_cache_fn is not None:
                    empty_cache_fn()
                print(f"  [{tag} {mode}: {idx+1}/{len(missing)} t={time.time()-t0:.1f}s]", flush=True)

    write_cache_meta(meta_path, expected_meta)
    return meta_ok, meta_reason


def parse_gff3_txs(
    gff_path: Path, chrom: str
) -> Tuple[Dict[str, List[Tuple[int, int, str]]], Dict[str, str]]:
    """Parse 0-based CDS intervals `[(a0, b0, strand)]` per mRNA ID and `mRNA -> gene` mapping."""
    tx_cds: Dict[str, List[Tuple[int, int, str]]] = collections.defaultdict(list)
    mrna2gene: Dict[str, str] = {}
    with open(gff_path, encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip() or ln.startswith("#"):
                continue
            cols = ln.rstrip("\n").split("\t")
            if len(cols) != 9 or cols[0] != chrom:
                continue
            attrs = dict(p.split("=", 1) for p in cols[8].split(";") if "=" in p)
            if cols[2] in ("mRNA", "transcript") and "ID" in attrs:
                mrna2gene[attrs["ID"]] = attrs.get("Parent", attrs["ID"]).split(",")[0]
            elif cols[2] == "CDS":
                a0, b0, st = int(cols[3]) - 1, int(cols[4]), cols[6]
                for pid in attrs.get("Parent", "").split(","):
                    if pid:
                        tx_cds[pid].append((a0, b0, st))
    return dict(tx_cds), mrna2gene


def find_disjoint_hit_chain(
    st: str,
    cds_s: Sequence[Tuple[int, int]],
    ref_spans: Sequence[Tuple[str, int, int, Sequence[Tuple[int, int]]]],
) -> List[Tuple[int, int]]:
    """Return greedy max-cardinality disjoint same-strand Ref gene spans hit by `cds_s`.

    `hits` are sorted by `(end, start)` (earliest end first) so a wide enclosing Ref gene span
    `[0, 100)` never masks disjoint fused Ref genes `[10, 20)` + `[30, 40)`.
    """
    if not cds_s:
        return []
    pa, pb = cds_s[0][0], cds_s[-1][1]
    hits = [
        (r0, r1)
        for rst, r0, r1, rivs in ref_spans
        if rst == st
        and r1 > pa
        and r0 < pb
        and any(b > ra and a < rb_ for a, b in cds_s for ra, rb_ in rivs)
    ]
    hits.sort(key=lambda h: (h[1], h[0]))
    chain: List[Tuple[int, int]] = []
    for h in hits:
        if not chain or h[0] >= chain[-1][1]:
            chain.append(h)
    return chain
