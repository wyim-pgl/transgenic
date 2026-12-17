"""Run the registered input-only modes. External predictions and annotation files are never opened."""
import argparse
import gzip
import json
from pathlib import Path
import resource
import time

import numpy as np

import plant_ep4_dna as dna
from plant_ep4_dna import CU, cache
from plant_refine import checked_modules, filtered, mark

REVIO = {
    "SRR35247226": "7e179917423cc19f48386b46d0245177bd0afe0f78d0245b2f6302f44aa54a4e",
    "SRR35247227": "7e79b613265b53a7b725d7b97872835f7dd61c929d29ee14ee9fb5853b6aff0d",
    "SRR35247228": "20cf22cf965fbe2a17dbc3cb4c2670c3530fbc3f4b50fa89f2ad6390084d9411",
    "SRR35247229": "c491c422340aa8d59e222d981cc5f37f960a036693e6c6dbea9ddd8a320dfeb7"
}
CHANNELS = {"pacbio": (16, 23), "assembly_proxy": (0, 7), "protein": (24, 25)}


def layout(arm, sp):
    if arm == "TG_LR" and sp == "Zjp":
        return ("pacbio",)
    if arm == "TG_EV":
        return ("assembly_proxy", "protein")
    if arm == "TG_PROT":
        return ("protein",)
    raise ValueError("Unregistered source assignment")


class Tracks:
    def __init__(self, root, sp, name, receipt, fasta, seqs, spec):
        self.path = root / "inputs" / sp / name
        p = self.path / "tracks.json"
        if CU.file_sha256(p) != receipt:
            raise ValueError("Source checksum mismatch")
        meta = json.loads(p.read_text())
        self.hashes = meta["hashes"]
        self.lengths = {ch: len(seq) for ch, seq in seqs.items()}
        if ((meta["species"], meta["mode"], meta["fasta"], meta["track_spec"]) != (sp, name, fasta, spec)
                or set(self.hashes) != set(seqs)):
            raise ValueError("Wrong assembly or track type")
        if name == "pacbio" and (sp != "Zjp" or meta["sources"] != REVIO):
            raise ValueError("Unregistered PacBio input")
        if name == "assembly_proxy" and not {"aligned.bam","assembled.gtf"} <= meta["sources"].keys():
            raise ValueError("Missing short RNA receipts")
        self.width = CHANNELS[name][1] - CHANNELS[name][0]
        self.chrom = None

    def window(self, chrom, a, b):
        if self.chrom != chrom:
            path = self.path / f"{chrom}.npz"
            if CU.file_sha256(path) != self.hashes[chrom]:
                raise ValueError("Chromosome track hash mismatch")
            with np.load(path, allow_pickle=False) as data:
                x = data["tracks"]
            if (x.shape != (self.lengths[chrom], self.width) or x.dtype != np.float16
                    or not np.isfinite(x).all() or x.min() < 0):
                raise ValueError("Malformed tracks")
            self.chrom, self.data = chrom, x
        return self.data[a:b]


class Lookup:
    def __init__(self, rn, channels):
        self.rn = rn
        n = len(next(iter(channels.values())))
        self.tracks = np.zeros((n, 31), dtype=np.float16)
        for name, arr in channels.items():
            a, b = CHANNELS[name]
            if arr.shape != (n, b-a):
                raise ValueError("Mismatched source lengths")
            self.tracks[:,a:b] = arr
            if name != "protein":
                self.tracks[:,b] = 1

    def has_rn(self, rn):
        if self.rn != rn:
            raise ValueError("Evidence used for the wrong window")
        return True

    def get(self, rn, length):
        self.has_rn(rn)
        if length != len(self.tracks):
            raise ValueError("Window length changed")
        # The frozen dense heads consume tracks. The unused chain-memory tensors stay masked.
        return (self.tracks, np.zeros((512,2), dtype=np.int64),
                np.zeros((512,6), dtype=np.int16), np.zeros(512, dtype=bool))


def run(root, task, out, arm, hashes, pilot):
    import torch
    checked_modules()
    torch.set_float32_matmul_precision("highest")
    sp, part = dna.partition(task)
    row, seqs, tiles = dna.panel(root, sp)
    a2 = root / "a2"
    spec = cache.oof.RE.load_b6_track_spec(str(a2 / "src_head"))
    receipts = dict(zip(layout(arm, sp), hashes, strict=True))
    inputs = {k: Tracks(root, sp, k, h, row["nuclear_fasta_sha256"], seqs, spec.TRACK_SPEC_SHA)
              for k,h in receipts.items()}
    ids = dna.owned(sp, part, len(tiles))
    mode = "de_novo" if arm == "TG_PROT" else "evidence_on"
    if pilot:
        ids = ids[:32]
    model, ctx = cache.load_ep4(a2)
    model.eval().requires_grad_(False)
    out.mkdir(parents=True, exist_ok=False)
    calls = out / "tiles.jsonl.gz"
    print("BEGIN_CHANNEL", arm, sp, task, ids)
    start = time.monotonic()
    with torch.inference_mode(), gzip.open(calls, "xt", compresslevel=2) as fh:
        for count,i in enumerate(ids, 1):
            _, chrom, a, b = mark(i, tiles[i])
            seq = seqs[chrom][a:b]
            lookup = Lookup(i, {k:t.window(chrom,a,b) for k,t in inputs.items()})
            logits = cache.oof.RE.encode_fwd_rc_logits(
                model, ctx, seq, i, lookup, spec, is_denovo=False,
                model_len=tiles[i]["model_len"], w_rc=.25, max_bnd_boost=.15)
            dna.rank.validate_logits(b-a, *logits)
            gsf = filtered(seq, logits, None, mode)
            fh.write(json.dumps(mark(i, tiles[i])+[{arm:gsf}], separators=(",",":"))+"\n")
            if count%32 == 0 or count == len(ids):
                print("DECODED", sp, arm, count, len(ids), round(time.monotonic()-start, 2))
    with gzip.open(calls, "rt") as fh:
        for i, line in zip(ids, fh, strict=True):
            r = json.loads(line)
            if r[:4] != mark(i, tiles[i]) or len(r) != 5 or set(r[4]) != {arm} or not isinstance(r[4][arm], str):
                raise ValueError("Call archive mismatch")
    meta = dict(species=sp, tool=arm, arms=[arm], sources=receipts, count=len(ids), task=task,
                mode=mode, pilot=pilot, fasta=row["nuclear_fasta_sha256"], calls=CU.file_sha256(calls),
                code=CU.file_sha256(Path(__file__)), elapsed=time.monotonic()-start,
                peak_gpu=torch.cuda.max_memory_allocated(),
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    CU.write_json_atomic(out / "done.json", meta)
    print("CHANNEL_VERIFIED", task, sp, arm, len(ids), CU.file_sha256(out / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("task", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("arm", choices=("TG_LR", "TG_PROT", "TG_EV"))
    p.add_argument("hashes", nargs="+")
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
