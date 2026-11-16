"""Input-dependence probe on archived B5 seed 123 checkpoints (same loss recipe as B6/C2), exploratory, non-scoring.
Same 24 train tiles and measurements as diag_input_dep.py: first-decision p(<empty>) after </s> <s>, teacher-forced
mean log p(reference) and token accuracy, with the tile's own DNA, another tile's DNA (seeded permutation) and all-N.
Usage: python probe_b5.py OUT_DIR ROWS_JSONL EMPTY_ROWS_JSONL CKPT_DIR [CKPT_DIR ...]
"""
import json, os, random, sys
import numpy as np

OUT, ROWS, EROWS, CKPTS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
SRC = os.path.expanduser("~/wp5/src_93c2307")
sys.path.insert(0, SRC + "/src")
os.makedirs(OUT, exist_ok=False)
import torch
import torch.nn.functional as F
from safetensors.torch import load_model
from transformers import AutoTokenizer
from transgenic.training.b5_runtime import load_b5_config, model_kwargs
from transgenic.model.configuration_transgenic import HyenaTransgenicConfig
from transgenic.model.modeling_HyenaTransgenic import transgenicForConditionalGeneration
from transgenic.model.tokenization_transgenic import GFFTokenizer
from transgenic.datasets.b6_dataset import gff_label_tokenizer

HYENA = "LongSafari/hyenadna-large-1m-seqlen-hf"
REV = "0a629abf9c7f85b4ec9aa6a1aefa3adcf1907446"
enc = AutoTokenizer.from_pretrained(HYENA, cache_dir=os.environ["HF_HOME"], revision=REV, trust_remote_code=True)
gff = GFFTokenizer(vocab_version="v3"); vocab = gff.get_vocab()
tok_label = gff_label_tokenizer("v3")
S, E, EMPTY = vocab["<s>"], vocab["</s>"], vocab["<empty>"]
DIG = [vocab[d] for d in "0123456789"]
dev = "cuda:0"
rows = [json.loads(l) for l in open(ROWS)][:24]
erows = [json.loads(l) for l in open(EROWS)]
rng = random.Random(20261024); perm = list(range(len(rows))); rng.shuffle(perm)
log = open(os.path.join(OUT, "probe_b5.jsonl"), "w")

def build():
    cfg = load_b5_config(os.path.join(SRC, "configs/b5_400m_win_v3.json"))
    kw = model_kwargs(cfg); kw.update(unlink=False)
    config = HyenaTransgenicConfig(**kw)
    config.load_pretrained_encoder = False
    return transgenicForConditionalGeneration(config), cfg

def ids_of(seq):
    ids = np.asarray(enc(seq)["input_ids"][:-1], np.int64)
    assert len(ids) == 30720
    t = torch.from_numpy(ids)[None].to(dev)
    return t, (t != enc.pad_token_id)

def fwd(model, seq, dec):
    i, m = ids_of(seq)
    with torch.inference_mode():
        return model(input_ids=i, attention_mask=m, decoder_input_ids=dec).logits[0].float()

for ck in CKPTS:
    model, cfg = build()
    from safetensors.torch import load_file
    sd = {k.removeprefix("_orig_mod."): v for k, v in load_file(os.path.join(ck, "model.safetensors")).items()}
    res = model.load_state_dict(sd, strict=False)
    missing, unexpected = set(res.missing_keys), set(res.unexpected_keys)
    st = model.state_dict(keep_vars=True)
    loaded_ptrs = {st[k].data_ptr() for k in sd if k in st}
    tied = {k for k in missing if st[k].data_ptr() in loaded_ptrs}      # aliases of loaded tensors only
    missing -= tied
    print("load", ck, "missing", sorted(missing)[:5], len(missing), "unexpected", sorted(unexpected)[:5], len(unexpected), flush=True)
    assert not unexpected, unexpected
    assert all("evidence_proj" in k for k in missing), sorted(missing)[:10]   # only an absent evidence projection
    model = model.to(dev).eval()
    meta = json.load(open(os.path.join(ck, "meta.json")))
    for j, r in enumerate(rows):
        label = tok_label(r["gff"])
        lab = torch.tensor(np.asarray(label, np.int64), device=dev)
        dec = torch.cat([torch.tensor([E], device=dev), lab[:-1]])[None]
        rec = {"ckpt": os.path.basename(ck.rstrip("/")), "epoch": meta.get("epoch"), "global_step": meta.get("global_step"),
               "rn": r["rn"], "species": r["species"], "n_label": int(len(label))}
        for kind, seq in (("real", r["sequence"]), ("shuffled", rows[perm[j]]["sequence"]), ("allN", "N" * 30720)):
            p = F.softmax(fwd(model, seq, torch.tensor([[E, S]], device=dev))[-1], -1)
            lg = fwd(model, seq, dec)
            lp = F.log_softmax(lg, -1).gather(1, lab[:, None])[:, 0]
            rec[kind] = {"p_empty": float(p[EMPTY]), "p_digits": float(p[DIG].sum()), "lp_ref_mean": float(lp.mean()),
                         "tf_acc": float((lg.argmax(-1) == lab).float().mean())}
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(json.dumps(rec)[:300], flush=True)
        torch.cuda.empty_cache()
    for r in erows:
        p = F.softmax(fwd(model, r["sequence"], torch.tensor([[E, S]], device=dev))[-1], -1)
        rec = {"ckpt": os.path.basename(ck.rstrip("/")), "epoch": meta.get("epoch"), "set": "empty_control", "rn": r["rn"],
               "p_empty": float(p[EMPTY])}
        log.write(json.dumps(rec) + "\n"); log.flush()
    del model; torch.cuda.empty_cache()
print("DONE", flush=True)
