"""B6 A2 decode-mode audit, parameterised by checkpoint (A2_DECODE_MODES_PREREG_E12_20261102.md, revision 2).
Derived from decision_audit_e08.py (Codex-approved at epoch 8). Exploratory, NON-SCORING; P is primary.

Per window of COHORT_E12.json (24 train + 12 valid + 12 pilot gene windows, 12 empty controls; real DNA, b6_denovo):
  (a) first decision after decoder prefix </s> <s>: allowed set A from the txnum-v1 start-aware processor (token strings,
      must equal the cohort's first_token_allowed_set), p_empty_txnum = exp(z_empty - logsumexp(z_A)) in float64
      (unrounded; must be finite and in [0, 1]) and the raw softmax p_empty;
  (b) P: production decode (beam 2, txnum-v1, no ban), compared token for token with the BASE_RUN production raw ids
      and input digest;
  (c) FORCED: the same decoder with <empty> banned at the first decision only.
Modes R' / R2 are applied by analyze_modes.py on the unrounded p. Status = production window_outputs.
Every input digest must equal the cohort value before any decoding (else exit 4). A window whose inference fails is
recorded with its error (never dropped); VERDICT.json = PARITY_OK only if all 60 records exist, have no error and match
production; otherwise PARITY_FAIL with the failures (exit 3).
Writes only into a NEW --out directory; imports wp5_decode / a2_probe_tile_decode unchanged from src_40c96b8.
"""
import argparse, hashlib, json, os, sys, time, traceback
from pathlib import Path

import numpy as np

SRC = Path(os.path.expanduser("~/wp5/src_40c96b8"))
W = Path("/home/pgl/scratch1/wyim/wp5_decode")
GRAMMAR = "txnum-v1"
INPUTS = {"diag_rows.jsonl": os.path.expanduser("~/wp5/diag_20261024/diag_rows.jsonl"),
          "diag_empty_rows.jsonl": os.path.expanduser("~/wp5/diag_20261024/diag_empty_rows.jsonl"),
          "b6_panels_v1.tsv": str(SRC / "revision/protocols/b6_panels_v1.tsv"),
          "Athaliana_167_TAIR10.fa": str(W / "ref/Athaliana_167_TAIR10.fa")}


class AuditError(Exception):
    pass


# ---------------- pure helpers (tested without torch) ----------------

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_cohort(path, expected_sha256):
    got = sha256_file(path)
    if got != expected_sha256:
        raise AuditError(f"cohort sha256 {got} != expected {expected_sha256}")
    return json.loads(Path(path).read_text())


def new_out_dir(path):
    Path(path).mkdir()                                   # must be new (FileExistsError otherwise)
    return Path(path)


def allowed_tokens(mask, inv):
    return sorted(inv[i] for i, m in enumerate(mask) if m)


def check_allowed(tokens, cohort):
    got, want = sorted(tokens), sorted(cohort["first_token_allowed_set"])
    if len(got) != len(set(got)) or got != want or "<empty>" not in got:
        raise AuditError(f"allowed first-token set {got} != cohort {want}")
    return got


def p_empty_txnum(logits64, mask, empty_idx):
    """exp(z_empty - logsumexp(z over allowed)), float64, renormalised in log space (no underflow 0/0)."""
    lg, mask = np.asarray(logits64, dtype=np.float64), np.asarray(mask, dtype=bool)
    if not mask[empty_idx]:
        raise AuditError("<empty> must be an allowed first token")
    allowed = lg[mask]
    if not np.all(np.isfinite(allowed)):
        raise AuditError("non-finite allowed logits")
    p = float(np.exp(float(lg[empty_idx]) - float(np.logaddexp.reduce(allowed))))
    if not (np.isfinite(p) and 0.0 <= p <= 1.0):
        raise AuditError(f"p_empty_txnum {p}")
    return p


def check_cohort_windows(cohort, loaded):
    """loaded: [(locus_id, set)] of the windows actually loaded; must equal the cohort's, one each."""
    want = sorted((w["locus_id"], w["set"]) for w in cohort["windows"])
    got = sorted(loaded)
    if len(got) != len(set(got)) or len(want) != len(set(want)) or got != want:
        raise AuditError(f"loaded windows != cohort: missing {sorted(set(want) - set(got))[:5]}, "
                         f"extra {sorted(set(got) - set(want))[:5]}, n {len(got)} vs {len(want)}")


REGISTERED_SETS = ("train", "valid", "pilot", "empty")
NOT_REGISTERED = ("pilot_reported",)     # pilot ranks 1-12: loaded by load_pilot_windows, not in the cohort


def registered_windows(loaded):
    """loaded: [(locus_id, set)] -> the registered ones; pilot_reported dropped; any other set is an error."""
    unknown = sorted({s for _, s in loaded if s not in REGISTERED_SETS + NOT_REGISTERED})
    if unknown:
        raise AuditError(f"unknown window sets {unknown}")
    return [x for x in loaded if x[1] in REGISTERED_SETS]


def digest_mismatches(cohort, digests):
    return [{"locus_id": w["locus_id"], "cohort": w["input_batch_sha256"], "got": digests.get(w["locus_id"])}
            for w in cohort["windows"] if digests.get(w["locus_id"]) != w["input_batch_sha256"]]


def parity_compare(locus_id, raw, digest, base):
    b = base.get(locus_id)
    r = {"matches_production": b is not None and raw == b["raw_token_ids"],
         "production_input_batch_sha256_equal": b is not None and b["input_batch_sha256"] == digest,
         "production_status": None if b is None else b["probe_status"]}
    r["parity_ok"] = r["matches_production"] and r["production_input_batch_sha256_equal"]
    return r


def verdict(records, loci):
    seen = {r["locus_id"]: r for r in records}
    fails = []
    for l in loci:
        r = seen.get(l)
        if r is None:
            fails.append({"locus_id": l, "reason": "missing"})
        elif r.get("error"):
            fails.append({"locus_id": l, "reason": "error"})
        elif not r.get("parity_ok"):
            fails.append({"locus_id": l, "reason": "parity_mismatch"})
    if len(records) != len(seen) or set(seen) - set(loci):
        fails.append({"locus_id": None, "reason": "duplicate_or_unexpected_records"})
    return {"verdict": "PARITY_FAIL" if fails else "PARITY_OK", "failures": fails}


# ---------------- GPU part ----------------

def import_src():
    sys.path.insert(0, str(SRC / "src"))
    sys.path.insert(0, str(SRC / "revision/scripts/b6"))
    import a2_probe_tile_decode as P
    return P


def setup(P, cohort):
    for k, p in INPUTS.items():                          # the inputs the cohort was built from
        if sha256_file(p) != cohort["inputs"][k]["sha256"]:
            raise AuditError(f"input {k} sha256 != cohort")
    windows, dna, meta, _ = P.load_tiles({"gene": (INPUTS["diag_rows.jsonl"], P.ROWS_SHA256["gene"]),
                                          "empty": (INPUTS["diag_empty_rows.jsonl"], P.ROWS_SHA256["empty"])})
    pilot = P.load_pilot_windows(INPUTS["b6_panels_v1.tsv"], INPUTS["Athaliana_167_TAIR10.fa"])
    return (list(windows) + list(pilot["windows"]), dict(dna, **pilot["dna"]), dict(meta, **pilot["meta"]),
            pilot["chrom_lengths"])


class Env:
    def __init__(self, P, ck, device):
        import torch
        from transformers import AutoTokenizer
        D = P.D
        self.torch, self.D, self.P = torch, D, P
        self.record = P.checkpoint_record(str(ck["dir"]), mode="a2", arm="b6_denovo", meta_sha256=ck["meta"],
                                          model_sha256=ck["model"], companion_meta_sha256=ck["comp"])
        hf = os.environ["HF_HOME"]
        self.enc = AutoTokenizer.from_pretrained(D.ENCODER_MODEL, cache_dir=hf, revision=D.HYENA_REVISION,
                                                 trust_remote_code=True)
        self.gff = D._mod("transgenic.model.tokenization_transgenic").GFFTokenizer(vocab_version="v3")
        self.vocab = self.gff.get_vocab()
        self.inv = {v: k for k, v in self.vocab.items()}
        self.rt = D._mod("transgenic.training.b6_runtime")
        self.S, self.E, self.EMPTY = self.vocab["<s>"], self.vocab["</s>"], self.vocab["<empty>"]
        self.proc_base = D._mod("transgenic.model.constrained_decoding_txnum").GSFGrammarTxnumLogitsProcessor
        self.model = None
        self.dev = device

    def load_model(self):
        self.model, _ = self.D.load_model(self.record, self.dev)

    def allowed_mask(self, vocab_size):
        torch, D = self.torch, self.D
        proc = D.start_aware_processor_cls(self.proc_base)(self.gff, [D.WINDOW_LENGTH], num_beams=1, v2=True, v3=True)
        return torch.isfinite(proc(torch.tensor([[self.E, self.S]]), torch.zeros(1, vocab_size))[0]).numpy()

    def inputs(self, w, seq):
        torch, rt, D = self.torch, self.rt, self.D
        ids, att = D.encode_window(seq, self.enc)
        batch = D.arm_batch("b6_denovo", w, ids, att)
        t = {k: torch.from_numpy(np.ascontiguousarray(batch[k])) for k in rt.MODEL_KEYS if batch.get(k) is not None}
        t["labels"] = None
        t["meta"] = batch["meta"]
        rt.validate_b6_batch(t, with_labels=False)
        checked = rt.de_novo_view(t)
        for k in ("evidence_tracks", "chain_idx", "chain_feat", "chain_mask"):
            assert torch.equal(checked[k], t[k]), k                     # de novo: zero tracks, masked chains
        return {k: v for k, v in t.items() if k in rt.MODEL_KEYS and v is not None}, D.batch_digest(batch)

    def first_decision(self, t, cohort):
        torch = self.torch
        dec = torch.tensor([[self.E, self.S]], device=self.dev)
        with torch.inference_mode():
            lg64 = self.model(**t, decoder_input_ids=dec).logits[0, -1].float().double().cpu().numpy()
        mask = self.allowed_mask(self.model.config.vocab_size)        # before any added ban
        allowed = check_allowed(allowed_tokens(mask, self.inv), cohort)
        p_raw = float(np.exp(lg64[self.EMPTY] - np.logaddexp.reduce(lg64)))
        if not (np.isfinite(p_raw) and 0.0 <= p_raw <= 1.0):
            raise AuditError(f"p_empty_raw {p_raw}")
        return {"p_empty_txnum": p_empty_txnum(lg64, mask, self.EMPTY), "p_empty_raw": p_raw,
                "n_allowed": int(mask.sum()), "allowed_set": allowed}

    def generate(self, t, w, chrom_length, *, ban_empty):
        torch, D = self.torch, self.D
        from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList
        EMPTY = self.EMPTY

        class BanEmptyFirst(LogitsProcessor):           # decoder prefix [</s>, <s>] (as audit_b6.py)
            def __call__(self, input_ids, scores):
                if input_ids.shape[1] == 2:
                    scores[:, EMPTY] = float("-inf")
                return scores

        proc = D.start_aware_processor_cls(self.proc_base)(self.gff, [D.WINDOW_LENGTH], num_beams=2, v2=True, v3=True)
        lps = [proc] + ([BanEmptyFirst()] if ban_empty else [])
        t0 = time.time()
        with torch.inference_mode():
            out = self.model.generate(
                t["input_ids"], attention_mask=t["attention_mask"], evidence_tracks=t["evidence_tracks"],
                chain_idx=t["chain_idx"], chain_feat=t["chain_feat"], chain_mask=t["chain_mask"],
                decoder_input_ids=torch.tensor([[self.E]], device=self.dev), decoder_start_token_id=self.E,
                num_beams=2, do_sample=False, use_cache=True, max_length=D.GENERATION["max_length"],
                generation_config=GenerationConfig(), num_return_sequences=1, eos_token_id=self.E,
                pad_token_id=self.vocab["<pad>"], logits_processor=LogitsProcessorList(lps),
                return_dict_in_generate=True, output_scores=False)
        secs = time.time() - t0
        raw = out.sequences[0].cpu().tolist()
        while len(raw) > 1 and raw[-1] == self.vocab["<pad>"]:
            raw = raw[:-1]
        torch.cuda.empty_cache()
        rec = {"raw_token_ids": raw, "n_tokens": len(raw), "secs": round(secs, 2),
               "is_empty": raw == [self.E, self.S, EMPTY, self.E]}
        out_raw, gff, wp5, reason = D.window_outputs(raw, self.gff, w, "b6_denovo", chrom_length, grammar=GRAMMAR)
        if wp5 == "ok":                                  # = a2_probe_tile_decode.tile_record classification
            status, kind = ("empty" if out_raw["gsf"] == "<empty>" else "non-empty-valid"), None
        else:
            status, kind = "invalid", (wp5 if wp5 in ("invalid_gff", "cap_error") else "other")
        rec.update(status=status, invalid_kind=kind, wp5_status=wp5, reason=reason, gsf_normalized=out_raw["gsf"])
        rec["signature"] = self.P.signature([self.inv[i] for i in raw]) if status == "non-empty-valid" else None
        return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--meta-sha256", required=True)
    ap.add_argument("--model-sha256", required=True)
    ap.add_argument("--companion-sha256", required=True)
    ap.add_argument("--epoch-label", required=True)
    ap.add_argument("--base-run", required=True, help="production tile_results.jsonl of this checkpoint")
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--cohort-sha256", required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    out = new_out_dir(a.out)
    cohort = load_cohort(a.cohort, a.cohort_sha256)
    P = import_src()
    windows, dna, meta, chrom_lengths = setup(P, cohort)
    keep = {x[0] for x in registered_windows([(w.locus_id, meta[w.locus_id]["set"]) for w in windows])}
    windows = [w for w in windows if w.locus_id in keep]
    check_cohort_windows(cohort, [(w.locus_id, meta[w.locus_id]["set"]) for w in windows])
    base = {}
    for l in open(a.base_run):
        b = json.loads(l)
        assert b["locus_id"] not in base, b["locus_id"]
        base[b["locus_id"]] = b
    ck = dict(dir=Path(a.ckpt_dir), meta=a.meta_sha256, model=a.model_sha256, comp=a.companion_sha256)
    env = Env(P, ck, a.device)
    run_info = {"epoch": a.epoch_label, "checkpoint_dir": str(ck["dir"]), "meta_sha256": ck["meta"],
                "model_sha256": ck["model"], "companion_meta_sha256": ck["comp"], "base_run": a.base_run,
                "base_run_sha256": sha256_file(a.base_run), "cohort": a.cohort, "cohort_sha256": a.cohort_sha256,
                "src": str(SRC), "src_commit": (SRC / "SOURCE_COMMIT").read_text().strip()}
    run_info["allowed_set"] = check_allowed(allowed_tokens(env.allowed_mask(len(env.vocab)), env.inv), cohort)
    (out / "RUN.json").write_text(json.dumps(run_info, indent=1) + "\n")
    order = {w["locus_id"]: i for i, w in enumerate(cohort["windows"])}
    cdig = {w["locus_id"]: w["input_batch_sha256"] for w in cohort["windows"]}
    windows = sorted(windows, key=lambda w: order[w.locus_id])
    batches = {w.locus_id: env.inputs(w, dna[w.locus_id]) for w in windows}       # CPU; digest gate before decoding
    bad = digest_mismatches(cohort, {k: v[1] for k, v in batches.items()})
    if bad:
        (out / "VERDICT.json").write_text(json.dumps({"verdict": "COHORT_DIGEST_FAIL", "failures": bad,
                                                      "n": 0}) + "\n")
        print("COHORT_DIGEST_FAIL", bad, flush=True)
        sys.exit(4)
    env.load_model()
    fh = open(out / "records.jsonl", "x")
    t_all = time.time()
    recs = []
    for w in windows:
        m = meta[w.locus_id]
        tc, digest = batches[w.locus_id]
        rec = {"locus_id": w.locus_id, "set": m["set"], "rn": m["rn"], "species": m["species"],
               "input_batch_sha256": digest, "cohort_input_batch_sha256_equal": digest == cdig[w.locus_id],
               "error": None, "parity_ok": None}
        cl = (chrom_lengths or {}).get(w.chrom) if m["set"] == "pilot" else None   # as wp5_decode.main passes them
        try:
            t = {k: v.to(env.dev) for k, v in tc.items()}
            rec["first_decision"] = env.first_decision(t, cohort)
            rec["forced"] = env.generate(t, w, cl, ban_empty=True)
            par = env.generate(t, w, cl, ban_empty=False)
            par.update(parity_compare(w.locus_id, par["raw_token_ids"], digest, base))
            rec["parity"] = par
            rec["parity_ok"] = par["parity_ok"]
        except Exception as e:                           # recorded, never dropped, never a fallback to P
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["traceback"] = traceback.format_exc()
            try:
                env.torch.cuda.empty_cache()
            except Exception:
                pass
        recs.append(rec)
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        print(w.locus_id, m["set"], rec.get("first_decision", {}).get("p_empty_txnum"),
              rec.get("forced", {}).get("status"), rec.get("parity", {}).get("status"), rec["parity_ok"],
              rec["error"], flush=True)
    fh.close()
    v = verdict(recs, [w["locus_id"] for w in cohort["windows"]])
    v.update(n=len(recs), seconds=round(time.time() - t_all, 1), epoch=a.epoch_label)
    (out / "VERDICT.json").write_text(json.dumps(v) + "\n")
    print(v["verdict"], v["failures"], flush=True)
    sys.exit(3 if v["failures"] else 0)


if __name__ == "__main__":
    main()
