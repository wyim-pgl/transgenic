"""Exploratory (NON-SCORING): teacher-forced accuracy per coordinate-digit position, B6 de novo input, 36 train/valid
windows of COHORT_E12. Decoder input = </s> + label[:-1] (training shift). For each digit token of the reference label:
position from the end of its number (1 = last digit), raw argmax hit, argmax-among-digits hit, p(true) renormalised over
the 10 digits, and digit entropy (bits). usage: tf_digits.py LABEL CKPT_DIR HASHES_TSV EPOCH STEP OUT_JSON"""
import collections, json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/pgl/scratch1/wyim/wp5_decode/a2/run_e12_20261107/audit")
import decision_audit_ckpt as A

label, ckdir, hashes, epoch, step, outp = sys.argv[1:7]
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
recs = []
for w in windows:
    m = meta[w.locus_id]
    if m["set"] not in ("train", "valid"):
        continue
    tc, digest = env.inputs(w, dna[w.locus_id])
    assert digest == cd[w.locus_id], w.locus_id
    lab = np.asarray(tok_label(rows[m["rn"]]["gff"]), np.int64)
    t = {k: v.to(env.dev) for k, v in tc.items()}
    L = torch.tensor(lab, device=env.dev)[None]
    dec = torch.cat([torch.tensor([[env.E]], device=env.dev), L[:, :-1]], 1)
    with torch.inference_mode():
        lg = env.model(**t, decoder_input_ids=dec).logits[0].float().double().cpu().numpy()
    am = lg.argmax(-1)
    i = 0; n = len(lab)
    nd_hit = [int(am[j] == lab[j]) for j in range(n) if lab[j] not in digset]
    while i < n:
        if lab[i] in digset:
            j = i
            while j < n and lab[j] in digset:
                j += 1
            for k in range(i, j):
                z = lg[k, DIG]; p = np.exp(z - np.logaddexp.reduce(z))
                true = DIG.index(lab[k]); pred = int(p.argmax())
                recs.append({"set": m["set"], "locus": w.locus_id, "from_end": j - k, "len": j - i,
                             "raw_hit": int(am[k] == lab[k]), "dig_hit": int(pred == true), "p_true": float(p[true]),
                             "H": float(-(p * np.log2(np.clip(p, 1e-300, 1))).sum()), "true": true, "pred": pred})
            i = j
        else:
            i += 1
    recs.append({"set": m["set"], "locus": w.locus_id, "nondigit_n": len(nd_hit), "nondigit_hit": sum(nd_hit)})
    print(w.locus_id, len(lab), flush=True)
    torch.cuda.empty_cache()
summ = {"label": label, "ckpt": ckdir, "epoch": epoch, "by": {}}
for st in ("train", "valid"):
    for fe in (1, 2, 3, 4, 5):
        x = [r for r in recs if r.get("from_end") == fe and r["set"] == st]
        if x:
            summ["by"][f"{st}_fromend{fe}"] = {"n": len(x), "raw_acc": sum(r["raw_hit"] for r in x) / len(x),
                "digit_acc": sum(r["dig_hit"] for r in x) / len(x), "mean_p_true": float(np.mean([r["p_true"] for r in x])),
                "mean_entropy_bits": float(np.mean([r["H"] for r in x]))}
    x = [r for r in recs if r.get("from_end") == 1 and r["set"] == st]
    summ["by"][f"{st}_last_pred_hist"] = dict(sorted(collections.Counter(r["pred"] for r in x).items()))
    summ["by"][f"{st}_last_diff_mod10"] = dict(sorted(collections.Counter((r["pred"] - r["true"]) % 10 for r in x).items()))
    nd = [r for r in recs if "nondigit_n" in r and r["set"] == st]
    summ["by"][f"{st}_nondigit_acc"] = sum(r["nondigit_hit"] for r in nd) / sum(r["nondigit_n"] for r in nd)
Path(outp).write_text(json.dumps(summ, indent=1) + "\n")
Path(outp.replace(".json", ".records.jsonl")).write_text("".join(json.dumps(r) + "\n" for r in recs))
print(json.dumps(summ["by"], indent=1))
