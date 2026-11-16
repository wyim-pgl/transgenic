"""Build the epoch-12 decode-mode cohort manifest from the epoch-8 audit records (read-only inputs; CPU only).
usage: cohort_e12.py OUT_JSON"""
import hashlib, json, os, sys
from pathlib import Path
import torch
SRC = Path(os.path.expanduser("~/wp5/src_40c96b8"))
sys.path.insert(0, str(SRC / "src")); sys.path.insert(0, str(SRC / "revision/scripts/b6"))
import a2_probe_tile_decode as P
D = P.D
A = Path("/home/pgl/scratch1/wyim/wp5_decode/a2")
AUD = A / "decision_audit_e08_20261102"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
recs = [json.loads(l) for l in open(AUD / "out/records.jsonl")]
real = [r for r in recs if r["dna"] == "real"]
assert len(real) == 60
gff = D._mod("transgenic.model.tokenization_transgenic").GFFTokenizer(vocab_version="v3")
vocab = gff.get_vocab(); inv = {v: k for k, v in vocab.items()}
base = D._mod("transgenic.model.constrained_decoding_txnum").GSFGrammarTxnumLogitsProcessor
proc = D.start_aware_processor_cls(base)(gff, [D.WINDOW_LENGTH], num_beams=1, v2=True, v3=True)
mask = torch.isfinite(proc(torch.tensor([[vocab["</s>"], vocab["<s>"]]]), torch.zeros(1, len(vocab)))[0])
allowed = sorted(inv[i] for i in torch.nonzero(mask)[:, 0].tolist())
inputs = {
 "diag_rows.jsonl": os.path.expanduser("~/wp5/diag_20261024/diag_rows.jsonl"),
 "diag_empty_rows.jsonl": os.path.expanduser("~/wp5/diag_20261024/diag_empty_rows.jsonl"),
 "b6_panels_v1.tsv": str(SRC / "revision/protocols/b6_panels_v1.tsv"),
 "Athaliana_167_TAIR10.fa": str(A.parent / "ref/Athaliana_167_TAIR10.fa"),
 "epoch8_records.jsonl": str(AUD / "out/records.jsonl"),
}
out = {"built_from": "decision_audit_e08_20261102 (epoch 8, real-DNA records)", "src_commit": open(SRC / "SOURCE_COMMIT").read().strip(),
       "inputs": {k: {"path": v, "sha256": sha(v)} for k, v in inputs.items()},
       "decoder": {"num_beams": 2, "length_penalty": 1.0, "do_sample": False, "grammar": "txnum-v1",
                   "max_length": D.GENERATION["max_length"], "window_length": D.WINDOW_LENGTH, "max_time": None,
                   "first_decision_prefix": ["</s>", "<s>"]},
       "first_token_allowed_set": allowed, "n_allowed": len(allowed),
       "windows": sorted(({"locus_id": r["locus_id"], "set": r["set"], "species": r["species"], "rn": r["rn"],
                           "input_batch_sha256": r["input_batch_sha256"],
                           "cds_reference": r["set"] in ("train", "valid")} for r in real),
                         key=lambda x: (x["set"], x["locus_id"]))}
from collections import Counter
out["counts"] = dict(Counter(w["set"] for w in out["windows"]))
assert out["counts"] == {"train": 24, "valid": 12, "pilot": 12, "empty": 12}, out["counts"]
assert len({w["locus_id"] for w in out["windows"]}) == 60
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps({k: out[k] for k in ("counts", "n_allowed", "first_token_allowed_set", "decoder", "src_commit")}))
