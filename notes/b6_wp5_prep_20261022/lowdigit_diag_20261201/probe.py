"""PLAN.md D2: linear probes on the saved decoder memory. usage: probe.py OUT_DIR"""
import collections, json, sys
import numpy as np, torch
out = sys.argv[1]
assert json.load(open(out + "/CHECK.json"))["ok"] is True, "capture did not reproduce the epoch-22 records"
recs = [json.loads(l) for l in open(out + "/records.jsonl")]
loci = {}
for r in recs:
    if r["cond"] == "orig":
        loci.setdefault(r["locus"], r["set"])
mem = {l: np.load(f"{out}/mem.{l}.npy").astype(np.float32) for l in loci}
seq = {l: open(f"{out}/seq.{l}.txt").read() for l in loci}
nb = {l: mem[l].shape[0] for l in loci}
print("bins per window", sorted(set(nb.values())), "seq len", sorted({len(s) for s in seq.values()}), flush=True)
dev = "cuda:0" if torch.cuda.is_available() else "cpu"; rs = np.random.RandomState(20261201); B = {"A": 0, "C": 1, "G": 2, "T": 3}
OFF = list(range(-3, 9))
tr = [l for l in sorted(loci) if loci[l] == "train"]; te = [l for l in sorted(loci) if loci[l] == "valid"]


def fit(Xtr, ytr, Xte, ncls, epochs=40, wd=1e-2):
    torch.manual_seed(0)
    Xtr = torch.tensor(Xtr, device=dev); Xte = torch.tensor(Xte, device=dev); y = torch.tensor(ytr, device=dev)
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    W = torch.nn.Linear(Xtr.shape[1], ncls).to(dev); opt = torch.optim.AdamW(W.parameters(), lr=1e-3, weight_decay=wd)
    n = Xtr.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, 1024):
            idx = perm[i:i + 1024]; opt.zero_grad()
            torch.nn.functional.cross_entropy(W(Xtr[idx]), y[idx]).backward(); opt.step()
    with torch.no_grad():
        lt = W(Xte).cpu().numpy()
        return lt.argmax(1), W(Xtr).argmax(1).cpu().numpy(), lt


# ---- P-a nucleotide identity ----
bins = {l: rs.choice(np.arange(2, nb[l] - 2), size=min(2000, nb[l] - 4), replace=False) for l in loci}
res = {"P_a": {}, "P_b": {}}
for o in OFF:
    def data(ls):
        X, y = [], []
        for l in ls:
            for j in bins[l]:
                p = 6 * int(j) + o
                c = seq[l][p] if 0 <= p < len(seq[l]) else "N"
                if c in B:
                    X.append(mem[l][j]); y.append(B[c])
        return np.stack(X), np.array(y)
    Xtr, ytr = data(tr); Xte, yte = data(te)
    pred, ptr, _ = fit(Xtr, ytr, Xte, 4)
    base = float(np.bincount(yte, minlength=4).max() / len(yte))
    res["P_a"][str(o)] = {"test_acc": float((pred == yte).mean()), "train_acc": float((ptr == ytr).mean()), "baseline": base,
                          "n_train": int(len(ytr)), "n_test": int(len(yte))}
    print("P_a offset", o, res["P_a"][str(o)], flush=True)
# composition control: the target is the base at a random in-bin offset (0..5) of the same bin, so a probe that only
# knows the bin's base composition does as well here as on an aligned target
def data_comp(ls):
    X, y = [], []
    for l in ls:
        for j in bins[l]:
            c = seq[l][6 * int(j) + int(rs.randint(0, 6))]
            if c in B:
                X.append(mem[l][j]); y.append(B[c])
    return np.stack(X), np.array(y)
Xtr, ytr = data_comp(tr); Xte, yte = data_comp(te)
pred, ptr, _ = fit(Xtr, ytr, Xte, 4)
comp = float((pred == yte).mean())
res["P_a"]["composition_control_test_acc"] = comp
print("P_a composition control", comp, flush=True)
ok = [res["P_a"][str(o)]["test_acc"] - comp >= 0.10 for o in OFF]
run = best = 0
for v in ok:
    run = run + 1 if v else 0; best = max(best, run)
res["P_a"]["max_consecutive_offsets_above_composition_control"] = best
res["P_a"]["reading"] = ("position-specific base identity linearly decodable" if best >= 6 else
                         "not linearly decodable beyond composition by this probe")

# ---- P-b boundary offset ----
Xp = np.concatenate([mem[l][bins[l]] for l in tr]); mu = Xp.mean(0)
U, S, Vt = np.linalg.svd(Xp - mu, full_matrices=False); PC = Vt[:64].T


def feats(l, x):
    j = x // 6
    return np.concatenate([(mem[l][k] - mu) @ PC for k in (j - 1, j, j + 1)])


for kind in ("start", "end"):
    pts = collections.defaultdict(set)
    for r in recs:
        if r["cond"] == "orig" and r["kind"] == kind and 12 <= r["x"] < 6 * nb[r["locus"]] - 12:
            pts[r["locus"]].add(r["x"])
    def data(ls):
        X, y, g = [], [], []
        for l in ls:
            for x in sorted(pts[l]):
                X.append(feats(l, x)); y.append(x % 6); g.append(l)
        return np.stack(X).astype(np.float32), np.array(y), np.array(g)
    Xtr, ytr, _ = data(tr); Xte, yte, gte = data(te)
    pred, ptr, lt = fit(Xtr, ytr, Xte, 6, epochs=200, wd=1e-1)
    # within-phase control: training labels r and r+3 swapped at random inside each codon-phase class, so everything a
    # probe can get from x mod 3 is kept and only the r vs r+3 information is destroyed
    yperm = np.where(rs.randint(0, 2, len(ytr)) == 1, (ytr + 3) % 6, ytr)
    _, _, ltc = fit(Xtr, yperm, Xte, 6, epochs=200, wd=1e-1)
    idx = np.arange(len(yte)); alt = (yte + 3) % 6
    hit = ((lt[idx, yte] > lt[idx, alt]) | ((lt[idx, yte] == lt[idx, alt]) & (yte < alt))).astype(float)          # r vs r+3 given the true phase; chance 0.5
    hitc = ((ltc[idx, yte] > ltc[idx, alt]) | ((ltc[idx, yte] == ltc[idx, alt]) & (yte < alt))).astype(float)
    six = (pred == yte).astype(float)
    maj6 = float(np.bincount(yte, minlength=6).max() / len(yte))
    # within-phase majority baseline: always answer the more frequent of r / r+3 (frequencies from the training set)
    ftr = np.bincount(ytr, minlength=6)
    majw = float(np.mean([(ftr[y] > ftr[(y + 3) % 6]) or (ftr[y] == ftr[(y + 3) % 6] and y < (y + 3) % 6) for y in yte]))
    bs, bsd, b6 = [], [], []
    L = sorted(set(gte))
    for _ in range(2000):
        pick = [L[i] for i in rs.randint(0, len(L), len(L))]
        ii = np.concatenate([np.where(gte == l)[0] for l in pick])
        bs.append(hit[ii].mean()); bsd.append(hit[ii].mean() - hitc[ii].mean()); b6.append(six[ii].mean())
    r = {"within_phase_acc": float(hit.mean()), "within_phase_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
         "within_phase_control_acc": float(hitc.mean()), "within_phase_majority_baseline": majw,
         "diff_vs_control_ci95": [float(np.percentile(bsd, 2.5)), float(np.percentile(bsd, 97.5))],
         "six_way_test_acc": float(six.mean()), "six_way_ci95": [float(np.percentile(b6, 2.5)), float(np.percentile(b6, 97.5))],
         "six_way_majority_baseline": maj6, "six_way_train_acc": float((ptr == ytr).mean()),
         "n_train": int(len(ytr)), "n_test": int(len(yte)), "test_loci": len(L),
         "target_hist_train": ftr.tolist(), "target_hist_test": np.bincount(yte, minlength=6).tolist()}
    r["reading"] = ("boundary offset within codon phase linearly decodable"
                    if r["diff_vs_control_ci95"][0] > 0 and r["within_phase_ci95"][0] > max(0.5, majw)
                    else "not linearly decodable within phase by this probe")
    res["P_b"][kind] = r
    print("P_b", kind, r, flush=True)
open(out + "/probe_result.json", "w").write(json.dumps(res, indent=1) + "\n")
