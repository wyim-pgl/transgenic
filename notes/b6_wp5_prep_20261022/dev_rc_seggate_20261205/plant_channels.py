"""Run the registered input-only modes. External predictions and annotation files are never opened."""
import argparse
from contextlib import ExitStack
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
    "SRR35247229": "c491c422340aa8d59e222d981cc5f37f960a036693e6c6dbea9ddd8a320dfeb7",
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
        if (meta["species"], meta["mode"], meta["fasta"], meta["track_spec"]) != (
            sp,
            name,
            fasta,
            spec,
        ) or set(self.hashes) != set(seqs):
            raise ValueError("Wrong assembly or track type")
        if name == "pacbio" and (sp != "Zjp" or meta["sources"] != REVIO):
            raise ValueError("Unregistered PacBio input")
        if name == "assembly_proxy" and not {"aligned.bam", "assembled.gtf"} <= meta["sources"].keys():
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
            if (
                x.shape != (self.lengths[chrom], self.width)
                or x.dtype != np.float16
                or not np.isfinite(x).all()
                or x.min() < 0
            ):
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
            if arr.shape != (n, b - a):
                raise ValueError("Mismatched source lengths")
            self.tracks[:, a:b] = arr
            if name != "protein":
                self.tracks[:, b] = 1

    def has_rn(self, rn):
        if self.rn != rn:
            raise ValueError("Evidence used for the wrong window")
        return True

    def get(self, rn, length):
        self.has_rn(rn)
        if length != len(self.tracks):
            raise ValueError("Window length changed")
        # The frozen dense heads consume tracks. The unused chain-memory tensors stay masked.
        return (
            self.tracks,
            np.zeros((512, 2), dtype=np.int64),
            np.zeros((512, 6), dtype=np.int16),
            np.zeros(512, dtype=bool),
        )


def output_dirs(out, arm, paired):
    if not paired:
        return {arm: out}
    if arm != "TG_EV" or out.parent.name != "TG_EV":
        raise ValueError("Can only pair RNA+protein with the identical protein-only input")
    return {"TG_PROT": out.parent.parent / "TG_PROT" / out.name, "TG_EV": out}


def lookups(i, sp, arms, arrays):
    return {name: Lookup(i, {k: arrays[k] for k in layout(name, sp)}) for name in arms}


def decoder_mode(arm):
    return "de_novo" if arm == "TG_PROT" else "evidence_on"


def run(root, task, out, arm, hashes, pilot, paired=False):
    import torch
    from plant_share import paired_logits

    checked_modules()
    torch.set_float32_matmul_precision("highest")
    sp, part = dna.partition(task)
    row, seqs, tiles = dna.panel(root, sp)
    a2 = root / "a2"
    spec = cache.oof.RE.load_b6_track_spec(str(a2 / "src_head"))
    receipts = dict(zip(layout(arm, sp), hashes, strict=True))
    inputs = {
        k: Tracks(root, sp, k, h, row["nuclear_fasta_sha256"], seqs, spec.TRACK_SPEC_SHA)
        for k, h in receipts.items()
    }
    ids = dna.owned(sp, part, len(tiles))
    if pilot:
        ids = ids[:32]
    model, ctx = cache.load_ep4(a2)
    model.eval().requires_grad_(False)
    targets = output_dirs(out, arm, paired)
    print("BEGIN_CHANNEL", sorted(targets), sp, task, ids)
    start = time.monotonic()
    checks = 0
    with torch.inference_mode(), ExitStack() as opened:
        files = {}
        for name, folder in targets.items():
            folder.mkdir(parents=True, exist_ok=False)
            files[name] = opened.enter_context(gzip.open(folder / "tiles.jsonl.gz", "xt", compresslevel=2))
        for count, i in enumerate(ids, 1):
            _, chrom, a, b = mark(i, tiles[i])
            seq = seqs[chrom][a:b]
            lk = lookups(i, sp, targets, {k: t.window(chrom, a, b) for k, t in inputs.items()})
            if paired:
                # Replay both conditions independently at each chromosome seam and both ends of each shard.
                verify = (
                    pilot or count in (1, len(ids)) or tiles[i]["is_leftmost"] or tiles[i]["is_rightmost"]
                )
                results = paired_logits(dna, model, ctx, spec, seq, i, lk, verify=verify)
                checks += int(verify)
            else:
                results = {
                    arm: cache.oof.RE.encode_fwd_rc_logits(
                        model,
                        ctx,
                        seq,
                        i,
                        lk[arm],
                        spec,
                        is_denovo=False,
                        model_len=tiles[i]["model_len"],
                        w_rc=0.25,
                        max_bnd_boost=0.15,
                    )
                }
            for name, logits in results.items():
                dna.rank.validate_logits(b - a, *logits)
                gsf = filtered(seq, logits, None, decoder_mode(name))
                files[name].write(
                    json.dumps(mark(i, tiles[i]) + [{name: gsf}], separators=(",", ":")) + "\n"
                )
            if count % 32 == 0 or count == len(ids):
                print("DECODED", sp, sorted(targets), count, len(ids), round(time.monotonic() - start, 2))
    reports = {}
    for name, folder in targets.items():
        calls = folder / "tiles.jsonl.gz"
        with gzip.open(calls, "rt") as f:
            for i, line in zip(ids, f, strict=True):
                r = json.loads(line)
                if (
                    r[:4] != mark(i, tiles[i])
                    or len(r) != 5
                    or set(r[4]) != {name}
                    or not isinstance(r[4][name], str)
                ):
                    raise ValueError("Call archive mismatch")
        reports[name] = dict(
            species=sp,
            tool=name,
            arms=[name],
            sources={k: receipts[k] for k in layout(name, sp)},
            count=len(ids),
            task=task,
            mode=decoder_mode(name),
            pilot=pilot,
            fasta=row["nuclear_fasta_sha256"],
            calls=CU.file_sha256(calls),
            code=CU.file_sha256(Path(__file__)),
            paired=paired,
            dna_replays=checks,
            share_code=CU.file_sha256(Path(__file__).with_name("plant_share.py")),
            elapsed=time.monotonic() - start,
            peak_gpu=torch.cuda.max_memory_allocated(),
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
    for name, folder in targets.items():
        CU.write_json_atomic(folder / "done.json", reports[name])
        print("CHANNEL_VERIFIED", task, sp, name, len(ids), CU.file_sha256(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("task", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("arm", choices=("TG_LR", "TG_PROT", "TG_EV"))
    p.add_argument("hashes", nargs="+")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--paired", action="store_true")
    run(**vars(p.parse_args()))
