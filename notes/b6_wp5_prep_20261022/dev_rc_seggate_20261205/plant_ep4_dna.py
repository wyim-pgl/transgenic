"""Shard the locked nuclear FASTAs using the frozen Ep4 chromosome encoder."""
import argparse
import csv
import resource
import time
from pathlib import Path

import numpy as np

import cache_ep4_chrom as cache
from cache_ep4_chrom import CU, S4, rank

LOCK = "2da7c6523bdc977191c2784cf98b3c72d68d533ae048e0efa9109b4b55378f89"
PARTS = {"Zjp": 7, "Cro": 7, "Pse": 9, "Vpi": 13}
COUNTS = {"Zjp": 8900, "Cro": 8947, "Pse": 12414, "Vpi": 17073}
GROUP = 32


def partition(task):
    for sp, n in PARTS.items():
        if 0 <= task < n:
            return sp, task
        task -= n
    raise ValueError("Unknown array index")


def owned(sp, part, n):
    if not 0 <= part < PARTS[sp]:
        raise ValueError("Invalid species partition")
    return range(n * part // PARTS[sp], n * (part + 1) // PARTS[sp])


def windows(path, row):
    if CU.file_sha256(path) != row["nuclear_fasta_sha256"]:
        raise ValueError("FASTA digest changed")
    seqs = S4.read_fasta(path)
    lengths = {key: len(seq) for key, seq in seqs.items()}
    if (len(seqs), sum(lengths.values())) != (int(row["n_seq"]), int(row["bp"])):
        raise ValueError("Unexpected FASTA length or sequence count")
    tiles = S4.plan_tiles(lengths, tile_len=61440, stride=30720)
    if any(t["end0"] - t["start0"] != 61440 for t in tiles):
        raise ValueError("This panel requires full-length windows")
    return seqs, tiles


def panel(root, sp):
    manifest = root / "manifest"
    if CU.file_sha256(manifest / "locked.sha256") != LOCK:
        raise ValueError("Unexpected input register")
    with (manifest / "assemblies.tsv").open() as fh:
        row, = [r for r in csv.DictReader(fh, delimiter="\t") if r["species"] == sp]
    seqs, tiles = windows(root / "inputs" / sp / "nuclear.fa", row)
    if len(tiles) != COUNTS[sp]:
        raise ValueError("Unexpected window count")
    return row, seqs, tiles


def read_group(path, digest, count):
    if CU.file_sha256(path) != digest:
        raise ValueError(f"Corrupt group: {path}")
    with np.load(path, allow_pickle=False) as data:
        seg, bnd = data["seg"], data["bnd"]
    if any(len(x) != count or x.dtype != np.float16 for x in (seg, bnd)):
        raise ValueError("Wrong number or precision of windows")
    for s, b in zip(seg, bnd):
        rank.validate_logits(61440, s, b)
        yield s, b


def encode(root, task, out):
    import torch

    sp, part = partition(task)
    row, seqs, tiles = panel(root, sp)
    ids = owned(sp, part, len(tiles))
    out.mkdir(parents=True, exist_ok=False)
    torch.set_float32_matmul_precision("highest")
    a2 = root / "a2"
    model, ctx = cache.load_ep4(a2)
    model.eval().requires_grad_(False)
    tracks = cache.oof.RE.load_b6_track_spec(str(a2 / "src_head"))
    groups = []
    start = time.monotonic()
    print("BEGIN_DNA", sp, task, ids, torch.__version__, torch.cuda.get_device_name())
    with torch.inference_mode():
        for offset in range(0, len(ids), GROUP):
            block = ids[offset:offset+GROUP]
            seg = np.empty((len(block), 61440, 11), dtype=np.float16)
            bnd = np.empty((len(block), 61441, 11), dtype=np.float16)
            for j, idx in enumerate(block):
                t = tiles[idx]
                seq = seqs[t["chrom"]][t["start0"]:t["end0"]]
                s, b = cache.oof.RE.encode_fwd_rc_logits(
                    model, ctx, seq, -(idx+1), None, tracks, is_denovo=True,
                    model_len=t["model_len"], w_rc=.25, max_bnd_boost=.15)
                rank.validate_logits(len(seq), s, b)
                if s.dtype != np.float16 or b.dtype != np.float16:
                    raise ValueError("Unexpected precision")
                seg[j], bnd[j] = s, b
            p = out / f"{block.start:05d}.npz"
            CU.savez_atomic(p, seg=seg, bnd=bnd)
            digest = CU.file_sha256(p)
            for j, (s, b) in enumerate(read_group(p, digest, len(block))):
                if not (np.array_equal(s, seg[j]) and np.array_equal(b, bnd[j])):
                    raise ValueError("Logits changed during write")
            groups.append([block.start, block.stop, digest])
            print("VERIFIED", sp, offset+len(block), len(ids), round(time.monotonic()-start, 2))
    meta = dict(rank.FROZEN_ENCODERS, species=sp, task=task, mode="de_novo",
                fasta_sha256=row["nuclear_fasta_sha256"], lock=LOCK, groups=groups,
                code=CU.file_sha256(Path(__file__)), cuda=torch.cuda.get_device_name(),
                gpu_peak_bytes=torch.cuda.max_memory_allocated(),
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    CU.write_json_atomic(out / "manifest.json", meta)
    print("DNA_VERIFIED", sp, task, len(ids), CU.file_sha256(out / "manifest.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("task", type=int)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    encode(args.root, args.task, args.out)
