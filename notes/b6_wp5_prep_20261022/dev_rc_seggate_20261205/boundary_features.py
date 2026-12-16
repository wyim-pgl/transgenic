"""Prepare checked Ep4 one-base features for both passes through the complete training panel."""
from __future__ import annotations

import argparse
import fcntl
import json
import time
from pathlib import Path

import numpy as np

import boundary_inputs as bi
import cache_ep4_chrom as enc
from cache_ep4_chrom import CU, oof
from run_ep4_ranking import rb

BATCH = {30720: 8, 61440: 4, 129024: 2}
SEED = 20261215


def token_map(tokenizer):
    table = np.full(256, -1, dtype=np.int16)
    known = "ACGTNRYSWKMBDHV"
    ids = tokenizer(known)["input_ids"][:-1]
    if len(ids) != len(known) or ids[:5] != [7, 8, 9, 10, 11]:
        raise ValueError("Unexpected frozen DNA tokenizer")
    table[np.frombuffer(known.encode(), dtype=np.uint8)] = ids
    return table


def token_ids(sequences, table):
    values = table[sequences.view(np.uint8).reshape(len(sequences), -1)]
    if np.any(values < 0):
        raise ValueError("Unsupported DNA characters")
    return values


def short_sites(gsf, length):
    keep = np.zeros(length+1, dtype=bool)
    if gsf != rb.EMPTY:
        for _, features, plans in rb.parse_gsf(gsf):
            for transcript in plans:
                cds = [features[k] for k in transcript if k.startswith("CDS")]
                if sum(b-a for a,b,_ in cds) < 300:
                    for a,b,_ in cds:
                        keep[a:b+1] = True
    return keep


def choose(rn, boundary, short, score):
    """Retain all labeled boundaries, short coding intervals and hard negatives."""
    forced = (boundary != 0) | short
    # Sample the terminal boundary separately from the base population.
    forced[-1] = True
    pool = np.flatnonzero(~forced)
    k = min(len(pool), max(1, (len(boundary)-1)//1024))
    if k:
        forced[pool[np.argpartition(score[pool], -k)[-k:]]] = True
    remaining = np.flatnonzero(~forced)
    take = min(len(remaining), (len(boundary)+94)//96)
    idx = np.flatnonzero(forced)
    inverse = np.ones(len(idx), dtype=np.float32)
    if take:
        sample = np.random.default_rng(SEED+int(rn)).choice(remaining, take, replace=False)
        idx = np.concatenate((idx, sample))
        inverse = np.concatenate((inverse, np.full(take, len(remaining)/take, dtype=np.float32)))
    return idx, inverse


def finish(path, inputs, positions):
    receipt = dict(inputs=inputs, positions=positions, sha256=CU.file_sha256(path))
    CU.write_json_atomic(path.with_suffix(".json"), receipt)
    return receipt


def completed(path, inputs):
    receipt = path.with_suffix(".json")
    if not receipt.is_file():
        return None
    info = json.loads(receipt.read_text())
    if info["inputs"] != inputs or info["sha256"] != CU.file_sha256(path):
        raise ValueError(f"Unverified feature shard {path}")
    return info


def encode_batch(model, ids):
    import torch
    ii = torch.as_tensor(ids, device="cuda", dtype=torch.long)
    tracks = torch.zeros((*ii.shape, 31), dtype=torch.float16, device=ii.device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        features = model.encode_features(ii, tracks)
    return features["f_1bp"], features["bnd_logits"], features["seg_logits"]


def rows(model, samples, lut, batch):
    import torch
    import step25_biptr_model as targets
    ids, seq, gsfs = samples
    length = seq.dtype.itemsize
    for start in range(0, len(ids), batch):
        tokens = token_ids(seq[start:start+batch], lut)
        feats, bl, sl = encode_batch(model, tokens)
        scores = (bl[:, :, 1:9].amax(-1)-bl[:, :, 0]).float().cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite boundary logits")
        for j, rn in enumerate(ids[start:start+batch]):
            gsf = gsfs[start+j]
            boundary = targets.extract_boundary_targets(gsf, length)
            seg = targets.extract_seg_targets(gsf, length)
            short = short_sites(gsf, length)
            idx, inv = choose(rn, boundary, short, scores[j])
            loc = torch.as_tensor(idx, device=feats.device)
            # Position L carries a boundary but has no segment target or logit.
            z = torch.cat((bl[j, loc], sl[j, loc.clamp_max(length-1)]), -1)
            x = feats[j, loc].to(torch.bfloat16).view(torch.int16).cpu().numpy()
            y = np.stack((boundary[idx], np.append(seg, -100)[idx], short[idx]), -1).astype(np.int8)
            yield x, z.to(torch.bfloat16).view(torch.int16).cpu().numpy(), y, inv
        del feats, bl, sl


def verify_input(root, digest):
    path = root / "manifest.json"
    if CU.file_sha256(path) != digest:
        raise ValueError("Input manifest digest changed")
    data = json.loads(path.read_text())
    if (data["indices"] != bi.rank_panel.INDEX_SHA or data["database"] != bi.CORPUS_SHA
            or sum(r["rows"] for r in data["parts"]) != sum(bi.SIZES.values())):
        raise ValueError("Unregistered Step 3 source")
    return data["parts"]


def extract(args):
    import torch
    parts = verify_input(args.train, args.digest)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/"lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        model, ctx = enc.load_ep4(args.a2)
        model.eval().requires_grad_(False)
        lut = token_map(ctx["enc_tok"])
        proof = dict(input_sha256=args.digest, encoder=enc.rank.FROZEN_ENCODERS,
                     schema=CU.file_sha256(Path(__file__)), seed=SEED)
        if args.probe:
            for length, batch in BATCH.items():
                sample = bi.read_part(args.train, next(x for x in parts if x["bp"] == length))
                for dna in sample[1][:batch]:
                    raw = ctx["enc_tok"](dna.decode())["input_ids"][:-1]
                    np.testing.assert_array_equal(token_ids(np.array([dna]), lut)[0], raw)
                torch.cuda.reset_peak_memory_stats()
                before = time.monotonic()
                output = list(rows(model, [x[:batch*2] for x in sample], lut, batch))
                assert len(output) == batch*2 and all(len(y)==len(inv)==len(x)==len(z) for x,z,y,inv in output)
                print("PROBE", length, batch, (time.monotonic()-before)/len(output),
                      torch.cuda.max_memory_allocated()//1048576, sum(len(x) for x,_,_,_ in output))
            print("ALL_LENGTHS_PASS")
            return
        total = 0
        start = time.monotonic()
        files = []
        for i, part in enumerate(parts):
            path = args.out / f"part_{i:04d}.npz"
            expected = dict(proof, part=part)
            info = completed(path, expected)
            if info is None:
                if path.exists():
                    path.rename(path.with_suffix(f".orphan-{time.time_ns()}"))
                sample = bi.read_part(args.train, part)
                results = list(rows(model, sample, lut, BATCH[part["bp"]]))
                if len(results) != part["rows"]:
                    raise ValueError("Incomplete feature extraction")
                offsets = np.cumsum([0]+[len(r[0]) for r in results])
                x,z,y,w = map(np.concatenate, zip(*results))
                if (not np.isclose(w.sum(dtype=np.float64), part["rows"]*(part["bp"]+1))
                        or x.shape != (len(w),128) or z.shape != (len(w),22)):
                    raise ValueError("Corrupt feature or inclusion count")
                CU.savez_atomic(path, ids=sample[0], offsets=offsets, x=x, logits=z, targets=y, weight=w)
                info = finish(path, expected, len(w))
                del x,z,y,w,results
            total += part["rows"]
            files.append(dict(file=path.name, sha256=info["sha256"], positions=info["positions"]))
            print("FEATURES", i+1, len(parts), total, part["bp"], info["positions"],
                  round(time.monotonic()-start, 1), torch.cuda.max_memory_allocated()//1048576, flush=True)
        CU.write_json_atomic(args.out / "manifest.json", dict(**proof, files=files, rows=total))
        print("FEATURE_CACHE_DONE", total, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("a2", "train", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--probe", action="store_true")
    extract(parser.parse_args())
