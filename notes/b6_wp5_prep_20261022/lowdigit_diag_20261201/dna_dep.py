"""Exploratory (NON-SCORING), PLAN.md D1 + memory capture for D2. Teacher-forced digit distributions of B6 epoch 22 under
orig / shifted / shuffled DNA, same reference labels. usage: dna_dep.py CKPT_DIR HASHES_TSV EPOCH STEP E22_RECORDS OUT_DIR"""
import collections, hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/pgl/scratch1/wyim/wp5_decode/a2/run_e12_20261107/audit")
import decision_audit_ckpt as A

ckdir, hashes, epoch, step, e22rec, outd = sys.argv[1:7]
out = Path(outd); out.mkdir(parents=True, exist_ok=False)
H = {l.split("\t")[1]: l.split("\t")[0] for l in open(hashes) if l.strip()}
cohort = A.load_cohort("/home/pgl/scratch1/wyim/wp5_decode/a2/run_e12_20261107/audit/COHORT_E12.json",
                       "bd2a64d6b9ab8d4e1137d31068834f42dd78d95e309f56ce053985a700773d98")
P = A.import_src()
windows, dna, meta, _ = A.setup(P, cohort)
env = A.Env(P, dict(dir=Path(ckdir), meta=H[f"{epoch}/meta.json"], model=H[f"{epoch}/model.safetensors"],
                    comp=H[f"{step}/meta.json"]), "cuda:0")
torch = env.torch
tok_label = env.D._mod("transgenic.datasets.b6_dataset").gff_label_tokenizer("v3")
rows = {json.loads(l)["rn"]: json.loads(l) for l in open(A.INPUTS["diag_rows.jsonl"])}
DIG = [env.vocab[d] for d in "0123456789"]; digset = set(DIG)
cd = {w["locus_id"]: w["input_batch_sha256"] for w in cohort["windows"]}
env.load_model()

captured = {}
hooked = 0
for mod in env.model.modules():
    ds = getattr(mod, "downsample_states", None)
    if ds is None:
        continue
    if isinstance(ds, torch.nn.Module):
        ds.register_forward_hook(lambda m, i, o: captured.__setitem__("mem", o))
    else:
        def wrapped(x, _f=ds):
            y = _f(x); captured["mem"] = y; return y
        object.__setattr__(mod, "downsample_states", wrapped)
    hooked += 1
assert hooked == 1, f"expected one downsample_states owner, found {hooked}"


def conditions(seq, locus):
    yield "orig", seq
    for s in (1, 2, 3, 4, 5):
        yield f"shift+{s}", "N" * s + seq[:-s]
    for s in (1, 2, 3):
        yield f"shift-{s}", seq[s:] + "N" * s
    rs = np.random.RandomState(int(hashlib.sha256(locus.encode()).hexdigest()[:8], 16))
    yield "shuffle", "".join(np.array(list(seq))[rs.permutation(len(seq))])


def numbers(lab):
    """(start_index, end_index_exclusive) of every digit run in the label token ids."""
    i = 0; n = len(lab); runs = []
    while i < n:
        if lab[i] in digset:
            j = i
            while j < n and lab[j] in digset:
                j += 1
            runs.append((i, j)); i = j
        else:
            i += 1
    return runs


with open(out / "records.jsonl", "w") as fh:
    for w in windows:
        m = meta[w.locus_id]
        if m["set"] not in ("train", "valid"):
            continue
        seq = dna[w.locus_id]
        lab = np.asarray(tok_label(rows[m["rn"]]["gff"]), np.int64)
        runs = numbers(lab)
        L = torch.tensor(lab, device=env.dev)[None]
        dec = torch.cat([torch.tensor([[env.E]], device=env.dev), L[:, :-1]], 1)
        seen = set(); info = []
        for q, (i, j) in enumerate(runs):
            num = "".join(str(DIG.index(lab[k])) for k in range(i, j))
            info.append({"ord": q, "x": int(num), "kind": "start" if q % 2 == 0 else "end", "novel": num not in seen, "len": j - i})
            seen.add(num)
        for cond, s in conditions(seq, w.locus_id):
            assert len(s) == len(seq)
            tc, digest = env.inputs(w, s)
            if cond == "orig":
                assert digest == cd[w.locus_id], w.locus_id
            t = {k: v.to(env.dev) for k, v in tc.items()}
            captured.clear()
            with torch.inference_mode():
                lg = env.model(**t, decoder_input_ids=dec).logits[0].float().double().cpu().numpy()
            if cond == "orig":
                mem = captured["mem"]
                mem = mem[0] if mem.dim() == 3 else mem
                np.save(out / f"mem.{w.locus_id}.npy", mem.float().cpu().numpy().astype(np.float16))
                (out / f"seq.{w.locus_id}.txt").write_text(seq)
                memshape = list(mem.shape)
            for (i, j), inf in zip(runs, info):
                rec = dict(inf, set=m["set"], locus=w.locus_id, cond=cond, digits=[DIG.index(lab[k]) for k in range(i, j)])
                ps = []
                for k in range(max(i, j - 3), j):                       # last three digits, in label order
                    z = lg[k, DIG]; ps.append([float(v) for v in np.exp(z - np.logaddexp.reduce(z))])
                rec["p_last3"] = ps
                fh.write(json.dumps(rec) + "\n")
            torch.cuda.empty_cache()
        print(w.locus_id, m["set"], len(lab), len(runs), memshape, flush=True)

# check against the registered epoch-22 records, keyed by (set, locus, ordinal of the number inside the locus)
old = {}; cnt = collections.Counter()
for r in map(json.loads, open(e22rec)):
    if r.get("from_end") == 1:
        old[(r["set"], r["locus"], cnt[r["locus"]])] = r; cnt[r["locus"]] += 1
new = {(r["set"], r["locus"], r["ord"]): r for r in map(json.loads, open(out / "records.jsonl")) if r["cond"] == "orig"}
assert set(old) == set(new), (len(old), len(new))
d = 0.0
for k, r in new.items():
    o = old[k]
    assert o["true"] == r["digits"][-1] and o["len"] == r["len"], k
    d = max(d, abs(o["p_true"] - r["p_last3"][-1][r["digits"][-1]]))
print("ORIG_VS_E22_MAXDIFF", d)
(out / "CHECK.json").write_text(json.dumps({"orig_vs_e22_last_digit_p_true_maxdiff": d, "n": len(new), "ok": d <= 1e-6}) + "\n")
assert d <= 1e-6, "orig condition does not reproduce the epoch-22 records"
