"""Two FP32 passes over fixed Ep4 features. No encoder or old head receives an update."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

import boundary_features as bf
from boundary_features import CU, bi, enc

INPUT_SHA = "6119b76faa188639e433b3a8b77a58d994ebd0f5a3ab4ddc2ae49fa056493814"
BATCH = 96
EPOCHS = 2
LR = 3e-4


def validate(data, length):
    ids, ends = data["ids"], data["offsets"]
    x, z, y, w = (data[k] for k in ("x", "logits", "targets", "weight"))
    n = len(w)
    if (ids.ndim != 1 or len(set(ids)) != len(ids) or ends.shape != (len(ids)+1,)
            or ends[0] != 0 or ends[-1] != n or not (np.diff(ends) > 0).all()
            or x.shape != (n,128) or z.shape != (n,22) or y.shape != (n,3) or w.shape != (n,)):
        raise ValueError("Invalid IDs or feature shape")
    for arr in (x,z):
        # The files carry raw bfloat16 bits. All exponent bits set means NaN or infinity.
        if arr.dtype != np.int16 or ((arr.view(np.uint16) & 0x7f80) == 0x7f80).any():
            raise ValueError("Invalid or nonfinite bfloat16 values")
    role, seg, short = y.T
    if (y.dtype != np.int8 or not ((role >= 0) & (role <= 10)).all()
            or not ((seg == -100) | ((seg >= 0) & (seg <= 10))).all()
            or not ((short == 0) | (short == 1)).all()
            or not (np.add.reduceat((seg == -100).astype(np.int64), ends[:-1]) == 1).all()):
        raise ValueError("Invalid labels or missing terminal boundary")
    if (not np.isfinite(w).all() or np.any(w < 1)
            or np.any(w[(seg == -100) | (role != 0) | (short != 0)] != 1)
            or not np.allclose(np.add.reduceat(w.astype(np.float64), ends[:-1]), length+1, rtol=0, atol=.01)):
        raise ValueError("Invalid inverse inclusion weights")


def read_features(path, digest):
    if CU.file_sha256(path) != digest:
        raise ValueError(f"Cached features changed: {path}")
    with np.load(path, allow_pickle=False) as contents:
        return dict(contents)


def audit(train, features, indices):
    if CU.file_sha256(indices) != bi.rank_panel.INDEX_SHA:
        raise ValueError("Unexpected Step 3 manifest")
    expected = set(json.loads(indices.read_text())["train_rns"])
    parts = bf.verify_input(train, INPUT_SHA)
    doc = json.loads((features/"manifest.json").read_text())
    if (doc["input_sha256"] != INPUT_SHA or doc["encoder"] != enc.rank.FROZEN_ENCODERS
            or doc["schema"] != CU.file_sha256(Path(bf.__file__)) or doc["seed"] != bf.SEED
            or doc["rows"] != len(expected) or len(doc["files"]) != len(parts)):
        raise ValueError("Unexpected feature cache provenance")
    covered = set()
    positions = 0
    for i, (part, shard) in enumerate(zip(parts, doc["files"], strict=True)):
        if shard["file"] != f"part_{i:04d}.npz":
            raise ValueError("Wrong shard sequence")
        path = features / shard["file"]
        receipt = json.loads(path.with_suffix(".json").read_text())
        proof = dict(input_sha256=INPUT_SHA, encoder=enc.rank.FROZEN_ENCODERS,
                     schema=doc["schema"], seed=bf.SEED, part=part)
        if receipt != dict(inputs=proof, positions=shard["positions"], sha256=shard["sha256"]):
            raise ValueError("Feature receipt mismatch")
        data = read_features(path, shard["sha256"])
        validate(data, part["bp"])
        ids = data["ids"]
        with np.load(train/part["file"], allow_pickle=False) as original:
            same = np.array_equal(ids, original["ids"])
        if (not same or len(ids) != part["rows"] or covered.intersection(ids)
                or len(data["weight"]) != shard["positions"]):
            raise ValueError("Mismatched shard membership")
        covered.update(ids)
        positions += shard["positions"]
        if (i+1) % 100 == 0:
            print("AUDIT", i+1, len(covered), positions, flush=True)
    if covered != expected:
        raise ValueError("Unexpected training population")
    print("FEATURE_AUDIT_OK", len(covered), positions, flush=True)
    return doc["files"], expected


def batches(features, files, epoch):
    rng = np.random.default_rng(bf.SEED+epoch)
    order = rng.permutation(len(files))
    waiting = []
    for start in range(0, len(order), 12):
        for i in order[start:start+12]:
            shard = files[i]
            data = read_features(features / shard["file"], shard["sha256"])
            buf = [data[k] for k in ("x", "logits", "targets", "weight")]
            for rn, a, b in zip(data["ids"], data["offsets"][:-1], data["offsets"][1:], strict=True):
                waiting.append((int(rn), *(v[a:b] for v in buf)))
        rng.shuffle(waiting)
        while len(waiting) >= BATCH:
            yield waiting[-BATCH:]
            del waiting[-BATCH:]
    if waiting:
        yield waiting


def make_head():
    from torch import nn
    model = nn.Sequential(nn.Linear(128,128), nn.GELU(), nn.Linear(128,22))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


def correction(model, x):
    import torch
    return 2.0 * torch.tanh(model(x.float()) * 0.5)


def objective(delta, logits, targets, inv):
    import torch
    import torch.nn.functional as F
    from step25_v2_biptr_model import W_BND_WEIGHTS, W_SEG_WEIGHTS

    role, seg, short = targets.long().T
    wb = inv.new_tensor(W_BND_WEIGHTS)[role]
    wb = wb * torch.where((role >= 1) & (role <= 8), torch.where(short.bool(), 3.0, 1.25), 1.0)
    ws = inv.new_tensor(W_SEG_WEIGHTS)[seg.clamp_min(0)]
    ws = ws * torch.where(short.bool() & (seg >= 5), 2.0, 1.0) * (seg != -100)
    # The terminal point has no segment label. It must not affect the anchor either.
    def term(cols, label, weight):
        weight = weight * inv
        ce = F.cross_entropy(logits[:,cols]+delta[:,cols], label, reduction="none", ignore_index=-100)
        penalty = 0.02 * delta[:,cols].square().mean(dim=1)
        return ((ce+penalty)*weight).sum()/weight.sum().clamp_min(1)
    boundary = term(slice(0,11), role, wb)
    segmentation = term(slice(11,22), seg, ws)
    return boundary + 0.75*segmentation, boundary.detach(), segmentation.detach()


def tensors(batch, device):
    import torch
    rns, *fields = zip(*batch, strict=True)
    x, z, y, w = [torch.from_numpy(np.concatenate(column)) for column in fields]
    return (rns, x.view(torch.bfloat16).to(device, torch.float32),
            z.view(torch.bfloat16).to(device, torch.float32), y.to(device), w.to(device))


def run(args):
    import torch
    files, expected = audit(args.train, args.features, args.indices)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(bf.SEED)
    model = make_head().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    total = EPOCHS * math.ceil(len(expected)/BATCH)
    steps = 0
    history = []
    provenance = dict(encoder=enc.rank.FROZEN_ENCODERS, train=INPUT_SHA, indices=bi.rank_panel.INDEX_SHA,
                      cache=CU.file_sha256(args.features/"manifest.json"), seed=bf.SEED,
                      precision=torch.get_float32_matmul_precision(), code=CU.file_sha256(Path(__file__)))
    for epoch in range(1,EPOCHS+1):
        covered = set()
        digest = hashlib.sha256()
        sums = np.zeros(3)
        n = 0
        for batch in batches(args.features, files, epoch):
            ids, x, z, y, w = tensors(batch, "cuda")
            if len(set(ids)) != len(ids) or covered.intersection(ids):
                raise ValueError("Duplicate training window")
            digest.update(np.asarray(ids, dtype="<i8").tobytes())
            covered.update(ids)
            steps += 1
            schedule = min(1, steps/100) * (0.55+0.45*math.cos(math.pi*steps/total))
            opt.param_groups[0]["lr"] = LR*schedule
            opt.zero_grad(set_to_none=True)
            loss, b, s = objective(correction(model,x), z, y, w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            opt.step()
            sums += torch.stack((loss.detach(),b,s)).cpu().numpy()
            n += 1
            if steps % 100 == 0:
                print("UPDATE", epoch, steps, total, len(covered), (sums/n).tolist(), flush=True)
        if (covered != expected or n != math.ceil(len(expected)/BATCH)
                or not np.isfinite(sums).all() or not all(torch.isfinite(t).all() for t in model.parameters())):
            raise ValueError("Incomplete training pass or nonfinite parameters")
        history.append(dict(epoch=epoch, rows=len(covered), order_sha256=digest.hexdigest(),
                            updates=n, mean_loss=(sums/n).tolist()))
        ckpt = args.out / f"epoch_{epoch}.pt"
        tmp = ckpt.with_suffix(".tmp")
        torch.save(dict(head=model.state_dict(), history=history, provenance=provenance), tmp)
        verify = torch.load(tmp, map_location="cpu", weights_only=True)
        check = make_head()
        check.load_state_dict(verify["head"], strict=True)
        if any(not torch.equal(x.cpu(), y) for x,y in zip(model.parameters(),check.parameters(),strict=True)):
            raise ValueError("Head round trip failed")
        os.replace(tmp, ckpt)
        print("HEAD_EPOCH",epoch,history[-1],CU.file_sha256(ckpt),flush=True)
    files = [CU.file_sha256(args.out/f"epoch_{i}.pt") for i in (1,2)]
    CU.write_json_atomic(args.out/"training.json",dict(provenance=provenance,history=history,checkpoints=files))
    print("BOUNDARY_TRAINING_DONE",steps,flush=True)


if __name__ == "__main__":
    import torch
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("train","features","indices","out"):
        ap.add_argument("--"+arg,type=Path,required=True)
    run(ap.parse_args())
