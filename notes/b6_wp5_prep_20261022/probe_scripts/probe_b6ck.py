"""WP5 empty-decode diagnostic (pre-registered WP5_EMPTY_DIAGNOSTIC_PREREG_20261024.md, sha256 bb9c5ab3...).
Read-only on checkpoints/panel; writes only OUT_DIR.  NOT WP5 evidence; never scored.
Usage: python diag_empty.py OUT_DIR ROWS_JSONL [--arms c2,b6_denovo] [--gen-pilot N]
"""
import importlib.util, json, os, sys, time
import numpy as np

OUT, ROWS = sys.argv[1], sys.argv[2]
def opt(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
ARMS_RUN = opt("--arms", "c2,b6_denovo").split(",")
N_GEN_PILOT = int(opt("--gen-pilot", "4"))
MAX_TIME = float(opt("--max-time", "600"))
N_PILOT = 12
GEN_IDX = {0, 1, 2, 3, 12, 13, 14, 15, 24, 25, 30, 31}   # train Ath 4, train other 4, valid Ath 2, valid other 2
SRC = os.path.expanduser("~/wp5/src_93c2307")
sys.path.insert(0, SRC + "/src")
spec = importlib.util.spec_from_file_location("wp5_decode", SRC + "/revision/scripts/b6/wp5_decode.py")
D = importlib.util.module_from_spec(spec); sys.modules["wp5_decode"] = D; spec.loader.exec_module(D)
W = "/home/pgl/scratch1/wyim/wp5_decode"
CKPTS = {"c2": ("C2", "abcca47754137cbc04d68ab8b93ddd256b034c2f2ecdfe45ca81888eef942b9b",
                "411358d18d51c36f16b191180d6c7b05d821025388b1bb50ca153a719e66d2cd"),
         "b6_denovo": ("B6", "f1b4acb6e1af4c96b3a80ada31eaaeb7027fc157e7ac324c14c2523545c40fd7",
                       "3d24194516ba96e385fd8685fe33419ff067e543ec6d83da23ff9b240f9e0f77")}
os.makedirs(OUT, exist_ok=False)  # addon: input-dependence probe (exploratory, post-prereg, Kimi check (a))

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, GenerationConfig, LogitsProcessor, LogitsProcessorList

rt = D._mod("transgenic.training.b6_runtime")
ds = D._mod("transgenic.datasets.b6_dataset")
TS = D._mod("transgenic.evidence.b6_track_spec")
AG = D._mod("transgenic.evidence.b6_aug")
CH = D._mod("transgenic.evidence.b6_chains")
G = D._mod("transgenic.utils.gsf_grammar")
GFFTok = D._mod("transgenic.model.tokenization_transgenic").GFFTokenizer
hf_home = os.environ["HF_HOME"]
enc = AutoTokenizer.from_pretrained(D.ENCODER_MODEL, cache_dir=hf_home, revision=D.HYENA_REVISION,
                                    trust_remote_code=True)
gff = GFFTok(vocab_version="v3")
vocab = gff.get_vocab(); inv = {v: k for k, v in vocab.items()}
tok_label = ds.gff_label_tokenizer("v3")
DIG = [vocab[d] for d in "0123456789"]
S, E, EMPTY = vocab["<s>"], vocab["</s>"], vocab["<empty>"]
EMPTY_LABEL = tok_label("<empty>")
print("empty label tokens", [inv[int(i)] for i in EMPTY_LABEL], flush=True)
dev = "cuda:0"
log = open(os.path.join(OUT, "diag.jsonl"), "w")
def emit(rec):
    log.write(json.dumps(rec) + "\n"); log.flush()
    print(json.dumps({k: v for k, v in rec.items() if k not in ("pred", "top5")})[:400], flush=True)

# ------------------------------------------------------------------ inputs
corpus = [json.loads(l) for l in open(ROWS)]
windows, dna, _ = D.load_windows(SRC + "/revision/protocols/b6_panels_v1.tsv", W + "/ref/Athaliana_167_TAIR10.fa")
pilot = windows[:N_PILOT]

def corpus_batch(r):
    ids = np.asarray(enc(r["sequence"])["input_ids"][:-1], np.int64)
    assert len(ids) == D.WINDOW_LENGTH
    tile = CH.empty_tile()
    s = {"input_ids": ids, "attention_mask": ids != enc.pad_token_id,
         "evidence_tracks": AG.apply_arm_tracks(np.zeros((len(ids), TS.K), np.float16), "C2"), "labels": None,
         "chain_pos": tile.chain_pos, "chain_feat": tile.chain_feat, "chain_mask": tile.chain_mask,
         "meta": {"row": str(r["rn"]), "epoch": 0, "arm": "C2", "uniforms_sha256": None, "resolved": None,
                  "context_kind": "eval"}}
    return ds.b6_collate_fn([s])

def pilot_batch(arm, w):
    ids, am = D.encode_window(dna[w.locus_id], enc)
    return D.arm_batch(arm, w, ids, am)

def to_dev(batch):
    t = {k: torch.from_numpy(np.ascontiguousarray(batch[k])) for k in rt.MODEL_KEYS if batch.get(k) is not None}
    t["labels"] = None; t["meta"] = batch["meta"]
    v = rt.de_novo_view(t)
    return {k: v[k].to(dev) for k in ("input_ids", "attention_mask", "evidence_tracks", "chain_idx", "chain_feat",
                                      "chain_mask")}

def seq_logprob(model, t, label):
    """sum/mean log p(label) under teacher forcing with the training shift (</s> + label[:-1])."""
    lab = torch.tensor(np.asarray(label, np.int64), device=dev)[None]
    dec = torch.cat([torch.tensor([[E]], device=dev), lab[:, :-1]], 1)
    with torch.inference_mode():
        lg = model(**t, decoder_input_ids=dec).logits[0].float()
    lp = F.log_softmax(lg, -1).gather(1, lab[0][:, None])[:, 0]
    return float(lp.sum()), float(lp.mean()), lg

def first_decision(model, t):
    dec = torch.tensor([[E, S]], device=dev)
    with torch.inference_mode():
        p = F.softmax(model(**t, decoder_input_ids=dec).logits[0, -1].float(), -1)
    top = torch.topk(p, 5)
    return {"p_empty": float(p[EMPTY]), "p_digits": float(p[DIG].sum()), "p_eos": float(p[E]),
            "top5": [(inv[int(i)], round(float(v), 4)) for v, i in zip(top.values, top.indices)]}

def grammar_replay(label):
    toks = [inv[int(i)] for i in label]
    assert toks[0] == "<s>"
    for k in range(1, len(toks)):
        if toks[k] not in G.allowed_next(toks[:k], D.WINDOW_LENGTH, v2=True, v3=True):
            return {"ok": False, "at": k, "token": toks[k], "prefix_tail": toks[max(0, k - 8):k]}
    return {"ok": True}

class BanEmptyFirst(LogitsProcessor):
    def __call__(self, input_ids, scores):
        if input_ids.shape[1] == 2:
            scores[:, EMPTY] = float("-inf")
        return scores

def generate(model, t, *, beams, ban_empty=False, use_cache=True, scores=False):
    proc = D.start_aware_processor_cls(D._mod("transgenic.model.constrained_decoding").GSFGrammarLogitsProcessor)(
        gff, [D.WINDOW_LENGTH], num_beams=beams, v2=True, v3=True)
    lps = [proc] + ([BanEmptyFirst()] if ban_empty else [])
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(t["input_ids"], attention_mask=t["attention_mask"], evidence_tracks=t["evidence_tracks"],
            chain_idx=t["chain_idx"], chain_feat=t["chain_feat"], chain_mask=t["chain_mask"],
            decoder_input_ids=torch.tensor([[E]], device=dev), decoder_start_token_id=E, num_beams=beams,
            do_sample=False, use_cache=use_cache, max_length=D.GENERATION["max_length"],
            generation_config=GenerationConfig(), num_return_sequences=1, eos_token_id=E, pad_token_id=vocab["<pad>"],
            logits_processor=LogitsProcessorList(lps), max_time=MAX_TIME, return_dict_in_generate=True, output_scores=scores)
    toks = out.sequences[0].tolist()
    try:
        D.validate_decode(toks, gff); valid = True
    except Exception as e:  # recorded, never hidden
        valid = f"{type(e).__name__}: {str(e)[:120]}"
    secs = time.time() - t0
    return {"toks": toks, "n": len(toks), "valid": valid, "secs": round(secs, 1), "hit_max_time": secs >= MAX_TIME,
            "pred": "".join(inv[x] for x in toks)[:400], "is_empty": toks[1:4] == [S, EMPTY, E]}, out


import random
rt_loss = D._mod("transgenic.model.modeling_b6").b5_gsf_loss
rows = corpus[:24]                                  # train tiles
EMPTY_ROWS = [json.loads(l) for l in open(opt("--empty-rows", ROWS))] if "--empty-rows" in sys.argv else []
rng = random.Random(20261024)
perm = list(range(len(rows))); rng.shuffle(perm)
def variant_batch(r, kind, j):
    if kind == "real":
        rr = r
    elif kind == "shuffled":
        rr = dict(r, sequence=rows[perm[j]]["sequence"])
    else:
        rr = dict(r, sequence="N" * D.WINDOW_LENGTH)
    return to_dev(corpus_batch(rr))
def load_any(path):
    rt6 = D._mod("transgenic.training.b6_runtime"); mb6 = D._mod("transgenic.model.modeling_b6")
    cfg = rt6.load_b6_config(os.path.join(SRC, D.RECIPE_CONFIG))
    kw = rt6.b6_model_kwargs(cfg); kw["load_pretrained_encoder"] = False
    torch.manual_seed(rt6.SEED)
    m = mb6.B6TransgenicForConditionalGeneration(mb6.b6_config(**kw))
    assert rt6.architecture_sha256(rt6.model_architecture(m)) == rt6.FROZEN_ARCHITECTURE_SHA256
    rt6.load_weights(m, os.path.join(path, "model.safetensors"))
    return m.to(device=dev, dtype=torch.float32).eval()
CK_PATHS = opt("--ckpts", "").split(",")
for ckp in CK_PATHS:
    arm = os.path.basename(os.path.dirname(ckp.rstrip("/"))) + "/" + os.path.basename(ckp.rstrip("/"))
    model = load_any(ckp)
    print("loaded", ckp, flush=True)
    for j, r in enumerate(rows):
        label = tok_label(r["gff"])
        lab = torch.tensor(np.asarray(label, np.int64), device=dev)[None]
        rec = {"arm": arm, "rn": r["rn"], "species": r["species"], "n_label": int(len(label))}
        for kind in ("real", "shuffled", "allN"):
            t = variant_batch(r, kind, j)
            fd = first_decision(model, t)
            s_, m_, lg = seq_logprob(model, t, label)
            wl = float(rt_loss(lg[None], lab, model.config.vocab_size))
            rec[kind] = {"p_empty": fd["p_empty"], "lp_ref_mean": m_, "wloss": wl,
                         "tf_acc": float((lg.argmax(-1).cpu().numpy() == label).mean())}
        emit(rec)
        torch.cuda.empty_cache()
    for r in EMPTY_ROWS:
        t = to_dev(corpus_batch(r))
        emit({"arm": arm, "set": "empty_control", "rn": r["rn"], "species": r["species"], **first_decision(model, t)})
    del model; torch.cuda.empty_cache()
print("DONE", flush=True)
