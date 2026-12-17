"""Combine one external prediction with verified DNA windows without loading a reference GFF."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import json
import multiprocessing
from pathlib import Path
import resource
import time

import plant_ep4_dna as dna
from plant_ep4_dna import CU, cache

TOOLS = ("ANN", "HEL", "TIB", "GAL", "BR3")


def check_source(lock, paths):
    registered = {Path(k).name: h for h, k in (r.split() for r in lock.read_text().splitlines())}
    for path in paths:
        digest = CU.file_sha256(path)
        if registered.get(path.name) != digest:
            raise ValueError(f"Imported source differs from register: {path} {digest}")
        print("IMPORT_OK", path.name, digest)


@lru_cache(maxsize=1)
def checked_modules():
    import os
    import step0_modes_and_refinement as s
    lock = Path(os.environ["A2"]).parent / "manifest" / "tg_code.sha256"
    check_source(lock, [Path(m.__file__) for m in (s, s.SD, s.EO, s.RE, s.S4)])
    return s


def arms(tool):
    if tool not in TOOLS:
        raise ValueError("Unknown external annotation")
    return (["TG_DN"] if tool == "ANN" else []) + [
        f"A1_{tool}", f"B_lr_ont_{tool}", f"Hybrid_{tool}"]


@lru_cache(maxsize=1)
def grammar():
    return CU.load_gsf_grammar()


def filtered(seq, logits, hints, mode="de_novo"):
    s = checked_modules()
    cfg = s.SD.default_dag_config(mode)
    gsf, feats = s.decode_window_dag_with_hints(
        seq, *logits, cfg, ext_hints=hints,
        lambda_bnd=2.0 if hints else 0.0, lambda_cds=.25 if hints else 0.0)
    status = s.EO.classify_dag_gsf_status(gsf, len(seq), grammar())
    if status == "invalid":
        raise ValueError("Invalid decoded GSF")
    if status == "empty":
        return ""
    kept = s.AN.filter_gsf_by_gene_feats(gsf, feats, min_p_cds_same=cfg.min_p_cds_same)
    if not kept or kept == s.rb.EMPTY:
        return ""
    if s.EO.classify_dag_gsf_status(kept, len(seq), grammar()) != "non-empty-valid":
        raise ValueError("Invalid filtered GSF")
    return kept


def decode(tool, seq, base, conditioned, hints):
    a, b, ab = arms(tool)[-3:]
    calls = {a: filtered(seq, base, hints), b: filtered(seq, conditioned, None)}
    calls[ab] = filtered(seq, conditioned, hints) if hints else calls[b]
    if tool == "ANN":
        calls["TG_DN"] = filtered(seq, base, None) if hints else calls[a]
    return calls


def decode_txs(tool, seq, base, conditioned, txs, start):
    s = checked_modules()
    hints = s.extract_window_ext_hints(txs, start, start+len(seq), collect_cds_phase=True) if txs else None
    return decode(tool, seq, base, conditioned, hints)


def mark(i, tile):
    return [i, tile["chrom"], tile["start0"], tile["end0"]]


def read_calls(path, ids, tiles, tool):
    with gzip.open(path, "rt") as fh:
        for i in ids:
            row = json.loads(fh.readline())
            if row[:4] != mark(i, tiles[i]) or len(row) != 5 or set(row[4]) != set(arms(tool)):
                raise ValueError(f"Wrong location or output set for {i}")
            if not all(isinstance(call, str) for call in row[4].values()):
                raise ValueError("Missing call")
            yield row
        if fh.read(1):
            raise ValueError("Unexpected extra windows")


def control(root, key, sp, row, task, ids):
    base = root / "results" / "TG_DN" / f"3801507_{task}"
    path = base / "manifest.json"
    if CU.file_sha256(path) != key:
        raise ValueError("DNA receipt mismatch")
    meta = json.loads(path.read_text())
    dna.rank.check_encoders(meta)
    expected = dict(task=task, species=sp, mode="de_novo", lock=dna.LOCK,
                    code=CU.file_sha256(Path(dna.__file__)), fasta_sha256=row["nuclear_fasta_sha256"])
    if any(meta[k] != v for k, v in expected.items()):
        raise ValueError("Wrong DNA control")
    at = ids.start
    for a, b, digest in meta["groups"]:
        if a != at or b != min(a+dna.GROUP, ids.stop):
            raise ValueError("Missing or repeated DNA group")
        for j, logits in enumerate(dna.read_group(base / f"{a:05d}.npz", digest, b-a)):
            yield a+j, logits
        at = b
    if at != ids.stop:
        raise ValueError("Incomplete control cache")


def refine(root, task, out, tool, index, digest, pilot):
    import torch
    s = checked_modules()
    torch.set_float32_matmul_precision("highest")
    sp, part = dna.partition(task)
    row, seqs, tiles = dna.panel(root, sp)
    ids = dna.owned(sp, part, len(tiles))
    if CU.file_sha256(index) != digest:
        raise ValueError("Receipt register changed")
    locked = json.loads(index.read_text())
    entry = locked[str(task)]
    if (entry["species"], entry["tool"]) != (sp, tool):
        raise ValueError("Wrong tool or species")
    gff = root / "inputs" / sp / tool / "pred.gff3"
    if CU.file_sha256(gff) != entry["gff"]:
        raise ValueError("External prediction changed")
    lookup = s.SyntheticGffEvidenceLookup(gff, variant="B_lr_ont", n_mol=5)
    if set(lookup.by_chrom) != set(seqs) or sum(len(x.txs) for x in lookup.by_chrom.values()) != entry["transcripts"]:
        raise ValueError("External chromosome or transcript mismatch")
    model, ctx = cache.load_ep4(root / "a2")
    model.eval().requires_grad_(False)
    tracks = cache.oof.RE.load_b6_track_spec(str(root / "a2" / "src_head"))
    out.mkdir(parents=True, exist_ok=False)
    path = out / "tiles.jsonl.gz"
    chosen = ids[:32] if pilot else ids
    n = 0
    start = time.monotonic()
    print("BEGIN_REFINE", task, tool, sp, chosen)
    pending = deque()

    def emit():
        nonlocal n
        i, job = pending.popleft()
        if i != chosen[n]:
            raise ValueError("Unexpected tile order")
        fh.write(json.dumps(mark(i, tiles[i]) + [job.result()], separators=(",", ":")) + "\n")
        n += 1
        if n % 32 == 0 or n == len(chosen):
            print("DECODED", sp, tool, n, len(chosen), round(time.monotonic()-start, 2))

    with ProcessPoolExecutor(5, mp_context=multiprocessing.get_context("spawn")) as pool, \
            gzip.open(path, "xt", compresslevel=2) as fh, torch.inference_mode():
        for i, base in control(root, entry["dna"], sp, row, task, ids):
            if i not in chosen:
                break
            _, chrom, a, b = mark(i, tiles[i])
            seq = seqs[chrom][a:b]
            if pilot:
                actual = cache.oof.RE.encode_fwd_rc_logits(
                    model, ctx, seq, -(i+1), None, tracks, is_denovo=True,
                    model_len=tiles[i]["model_len"], w_rc=.25, max_bnd_boost=.15)
                if any(x.tobytes() != y.tobytes() for x, y in zip(actual, base, strict=True)):
                    raise ValueError(f"DNA logits differ on pilot tile {i}")
            rn = lookup.resolve_tile_rn(i, chrom, a, b)
            txs = lookup.by_chrom[chrom].query(a, b)
            logits = cache.oof.RE.encode_fwd_rc_logits(
                model, ctx, seq, rn, lookup, tracks, is_denovo=False, model_len=tiles[i]["model_len"],
                w_rc=.25, max_bnd_boost=.15)
            dna.rank.validate_logits(b-a, *logits)
            pending.append((i, pool.submit(decode_txs, tool, seq, base, logits, txs, a)))
            if len(pending) >= 10:
                emit()
        while pending:
            emit()
    if n != len(chosen) or sum(1 for _ in read_calls(path, chosen, tiles, tool)) != n:
        raise ValueError("Incomplete decoded block")
    if pilot:
        print("DNA_BYTES_MATCH", n)
    meta = dict(**entry, count=n, task=task, pilot=pilot, register=digest,
                calls=CU.file_sha256(path), code=CU.file_sha256(Path(__file__)), arms=arms(tool),
                elapsed=time.monotonic()-start, peak_gpu=torch.cuda.max_memory_allocated(),
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    CU.write_json_atomic(out / "done.json", meta)
    print("REFINE_VERIFIED", task, sp, tool, n, CU.file_sha256(out / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("task", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("tool", choices=TOOLS)
    p.add_argument("index", type=Path)
    p.add_argument("digest")
    p.add_argument("--pilot", action="store_true")
    refine(**vars(p.parse_args()))
