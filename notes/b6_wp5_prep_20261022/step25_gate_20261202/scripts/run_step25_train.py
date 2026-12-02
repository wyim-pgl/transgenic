"""Step 2.5 Dual-Mode Training (10,000 windows, 900 updates, p_denovo=0.50) on pgl-gpu."""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/pgl/scratch1/wyim/wp5_decode/a2/run_e12_20261107/audit")
sys.path.insert(0, "/home/pgl/scratch1/wyim/wp5_decode/a2/step2_gate_20261201/scripts")
sys.path.insert(0, str(Path(__file__).parent))

import decision_audit_ckpt as A
import run_gate2a_ablation as G2A
import step25_biptr_model as M

BASE = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/step25_gate_20261202")
DATA = BASE / "data"
RUNS = BASE / "runs"
FROZEN_V2 = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/boundary_refine_20261107/frozen_v2")


def load_mod(name: str, path: Path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


class SparseEvidenceStore:
    """In-memory CSR reader for evidence_train10k_sparse.npz / evidence_dev48_sparse.npz."""

    def __init__(self, npz_path: Path):
        z = np.load(npz_path)
        self.rns = z["rns"]
        self.rn_to_idx = {int(rn): i for i, rn in enumerate(self.rns)}
        self.tr_ptr = z["tr_ptr"]
        self.tr_idx = z["tr_idx"]
        self.tr_val = z["tr_val"]
        self.ch_ptr = z["ch_ptr"]
        self.ch_idx = z["ch_idx"]
        self.ch_pos = z["ch_pos"]
        self.ch_feat = z["ch_feat"]
        z.close()

    def reconstruct(self, rn: int, seq_len: int = 30720):
        i = self.rn_to_idx[int(rn)]
        tr = np.zeros((seq_len, 31), dtype=np.float16)
        ts, te = int(self.tr_ptr[i]), int(self.tr_ptr[i + 1])
        if te > ts:
            tr[self.tr_idx[ts:te]] = self.tr_val[ts:te]

        cpos = np.zeros((512, 2), dtype=np.int64)
        cfeat = np.zeros((512, 6), dtype=np.int16)
        cmask = np.zeros((512,), dtype=bool)
        cs, ce = int(self.ch_ptr[i]), int(self.ch_ptr[i + 1])
        if ce > cs:
            cidx = self.ch_idx[cs:ce]
            cpos[cidx] = self.ch_pos[cs:ce]
            cfeat[cidx] = self.ch_feat[cs:ce]
            cmask[cidx] = True
        return tr, cpos, cfeat, cmask


def encode_compact_rows(rows, D, env):
    """Store DNA ids (uint8) and GSF labels (int16) compactly to keep host RAM < 2 GB."""
    out = []
    for row in rows:
        ids, _ = D.encode_window(row["sequence"], env.enc)
        lab = env.gff.encode(row["gff"])
        if len(lab) > 8192:
            lab = lab[:8191] + [env.E]
        out.append({
            "row": row,
            "input_ids": np.asarray(ids, dtype=np.uint8),
            "labels": np.asarray(lab, dtype=np.int16),
        })
    return out


def make_batch_tensors(item, ev_store: SparseEvidenceStore, env, b6_dataset, is_denovo: bool, rng=None, ch_drop_p: float = 0.0):
    """Build GPU-ready tensors + targets for one 30,720-bp window."""
    row = item["row"]
    rn = int(row["rn"])
    ids_np = item["input_ids"].astype(np.int64)
    lab_list = item["labels"].astype(np.int64).tolist()
    dec_in_list = [env.E] + lab_list[:-1]

    if is_denovo:
        ev_tracks = np.zeros((30720, 31), dtype=np.float16)
        cpos = np.zeros((512, 2), dtype=np.int64)
        cfeat = np.zeros((512, 6), dtype=np.int16)
        cmask = np.zeros((512,), dtype=bool)
    else:
        ev_tracks, cpos, cfeat, cmask = ev_store.reconstruct(rn, 30720)
        if ch_drop_p > 0.0 and rng is not None:
            keep = (rng.random(31) >= ch_drop_p).astype(np.float16)
            ev_tracks = ev_tracks * keep[None, :]

    sample = {
        "input_ids": ids_np,
        "attention_mask": np.ones(30720, dtype=bool),
        "evidence_tracks": ev_tracks,
        "labels": np.asarray(lab_list, dtype=np.int64),
        "chain_pos": cpos,
        "chain_feat": cfeat,
        "chain_mask": cmask,
        "meta": {"row": str(rn), "epoch": 0, "arm": "B6", "uniforms_sha256": "0" * 64, "resolved": {}, "context_kind": "corpus"},
    }
    collated = b6_dataset.b6_collate_fn_torch([sample])
    if is_denovo:
        collated = env.rt.de_novo_view(collated)

    bnd_t = torch.from_numpy(M.extract_boundary_targets(row["gff"], max_pos=30720)).unsqueeze(0)
    seg_t = torch.from_numpy(M.extract_seg_targets(row["gff"], seq_len=30720)).unsqueeze(0)
    ct_t = torch.from_numpy(M.extract_coord_targets(dec_in_list, lab_list, max_pos=30720)).unsqueeze(0)
    dec_in_t = torch.tensor([dec_in_list], dtype=torch.long)
    return collated, dec_in_t, bnd_t, seg_t, ct_t, lab_list


def _stage2_trainable_flag(name: str) -> bool:
    if "tx_count_head" in name:
        return False
    if name.startswith("base."):
        if name.startswith("base.transgenic.encoder.hyena."):
            return ("layers.10." in name) or ("layers.11." in name) or ("ln_f" in name)
        if name.startswith("base.transgenic.encoder.evidence_proj"):
            return True
        if name.startswith("base.transgenic.encoder."):
            return False
        if "decoder.embed_tokens" in name or "decoder.embed_positions" in name:
            return False
        # downsample, chain_memory, all 12 decoder.layers.*, layernorm_embedding, decoder.layer_norm, lm_head, final_logits_bias
        return True
    return True


def build_stage_optimizer(model: M.Step25BiPtrModel, freeze_base: bool):
    for name, p in model.named_parameters():
        if freeze_base:
            p.requires_grad_(not name.startswith("base."))
        else:
            p.requires_grad_(_stage2_trainable_flag(name))

    model.base.transgenic.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    g_enc_d, g_enc_nd = [], []
    g_base_d, g_base_nd = [], []
    g_new_d, g_new_nd = [], []
    new_lr = 6e-4 if freeze_base else 3.5e-4
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_nd = (p.ndim <= 1) or name.endswith(".bias") or ("norm" in name.lower()) or ("alpha" in name) or ("beta" in name)
        if name.startswith("base.transgenic.encoder."):
            (g_enc_nd if is_nd else g_enc_d).append(p)
        elif name.startswith("base."):
            (g_base_nd if is_nd else g_base_d).append(p)
        else:
            (g_new_nd if is_nd else g_new_d).append(p)

    groups = []
    for params, lr, wd in (
        (g_enc_d, 1.5e-6, 0.01), (g_enc_nd, 1.5e-6, 0.0),
        (g_base_d, 3.5e-6, 0.01), (g_base_nd, 3.5e-6, 0.0),
        (g_new_d, new_lr, 0.01), (g_new_nd, new_lr, 0.0),
    ):
        if params:
            groups.append({"params": params, "lr": lr, "weight_decay": wd})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Step2.5 freeze_base={freeze_base}] Trainable params: {n_train:,}", flush=True)
    return opt


def extract_save_state(model: M.Step25BiPtrModel):
    return {k: v.detach().cpu() for k, v in model.named_parameters() if _stage2_trainable_flag(k)}


@torch.no_grad()
def eval_tf_digits_mode(model: M.Step25BiPtrModel, dev_items, ev_store: SparseEvidenceStore, env, b6_dataset, mode: str):
    model.eval()
    dev = env.dev
    is_dn = (mode == "de_novo")
    total_gsf = total_seg = 0.0
    nd_hit = nd_tot = 0
    hits = collections.defaultdict(lambda: [0, 0])
    frac09 = [0, 0]
    ptr_hits = {0: 0, 1: 0, 3: 0, 10: 0, 50: 0, "tot": 0}
    role_tp = role_pred = role_ref = 0
    seg_cm_tp = np.zeros(M.N_SEG, dtype=np.int64)
    seg_cm_fp = np.zeros(M.N_SEG, dtype=np.int64)
    seg_cm_fn = np.zeros(M.N_SEG, dtype=np.int64)
    n_coding = 0

    for item in dev_items:
        collated, dec_in, bnd_t, seg_t, ct_t, raw_lab = make_batch_tensors(
            item, ev_store, env, b6_dataset, is_denovo=is_dn
        )
        ii = collated["input_ids"].to(dev)
        ev = collated["evidence_tracks"].to(dev)
        cidx = None if is_dn else collated["chain_idx"].to(dev)
        cft = None if is_dn else collated["chain_feat"].to(dev)
        cmsk = None if is_dn else collated["chain_mask"].to(dev)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            res = model.forward_train(
                ii, ev, dec_in.to(dev), collated["labels"].to(dev),
                bnd_targets=bnd_t.to(dev), seg_targets=seg_t.to(dev), coord_targets=ct_t.to(dev),
                chain_idx=cidx, chain_feat=cft, chain_mask=cmsk,
            )

        # Seg macro F1 across all 11 classes on all dev windows
        spred = res["feats"]["seg_logits"][0].float().argmax(-1).cpu().numpy()
        sref = seg_t[0].numpy()
        for c in range(M.N_SEG):
            pm = spred == c
            rm = sref == c
            tp = int((pm & rm).sum())
            seg_cm_tp[c] += tp
            seg_cm_fp[c] += int((pm & (~rm)).sum())
            seg_cm_fn[c] += int(((~pm) & rm).sum())
        total_seg += float(res["loss_seg"].item())

        if item["row"]["gff"] == "<empty>":
            continue
        n_coding += 1
        total_gsf += float(res["loss_gsf"].item())

        bp = res["feats"]["bnd_logits"][0].float().argmax(-1).cpu().numpy()
        bt = bnd_t[0].numpy()
        role_tp += int(((bp == bt) & (bt > 0)).sum())
        role_pred += int((bp > 0).sum())
        role_ref += int((bt > 0).sum())

        act, plen, _ = M.parse_coord_prefixes_batch(dec_in.to(dev), max_digits=M.MAX_DIGITS)
        ct_dev = ct_t.to(dev)
        idx_p0 = torch.nonzero((act[0]) & (plen[0] == 0) & (ct_dev[0] >= 0), as_tuple=False).squeeze(-1)
        if len(idx_p0) > 0:
            sc = model.ptr_head.score_batch_item(
                res["dec_h"][0, idx_p0], res["feats"]["k_bin"][0], res["feats"]["k_fine"][0], res["feats"]["bnd_logits"][0]
            )
            pred_p = sc.argmax(dim=-1).cpu().numpy()
            true_p = ct_t[0].numpy()[idx_p0.cpu().numpy()]
            d_err = np.abs(pred_p - true_p)
            ptr_hits["tot"] += len(d_err)
            for tol in (0, 1, 3, 10, 50):
                ptr_hits[tol] += int((d_err <= tol).sum())

        lg = res["logits"][0].float().cpu().numpy()
        am = lg.argmax(-1)
        seen = set()
        i = 0
        n = len(raw_lab)
        while i < n:
            tok = raw_lab[i]
            if tok not in M.DIG_SET:
                nd_hit += int(am[i] == tok)
                nd_tot += 1
                i += 1
            else:
                j = i
                while j < n and raw_lab[j] in M.DIG_SET:
                    j += 1
                num_s = "".join(str(raw_lab[k] - M.DIG_START) for k in range(i, j))
                kind = "copy" if num_s in seen else "novel"
                seen.add(num_s)
                for k in range(i, j):
                    fe = j - k
                    if fe <= 3:
                        true_d = raw_lab[k] - M.DIG_START
                        pred_d = int(lg[k, M.DIG_START:M.DIG_END + 1].argmax())
                        hits[(kind, fe)][0] += int(pred_d == true_d)
                        hits[(kind, fe)][1] += 1
                        if kind == "novel" and fe == 1:
                            frac09[0] += int(pred_d in (0, 9))
                            frac09[1] += 1
                i = j

    seg_f1s = []
    for c in range(M.N_SEG):
        denom = 2 * seg_cm_tp[c] + seg_cm_fp[c] + seg_cm_fn[c]
        if denom > 0:
            seg_f1s.append(float(2 * seg_cm_tp[c] / denom))
    acc = lambda k, fe: (hits[(k, fe)][0] / hits[(k, fe)][1]) if hits[(k, fe)][1] else 0.0
    out = {
        "mode": mode,
        "n_coding": n_coding,
        "gsf_loss": total_gsf / max(1, n_coding),
        "seg_loss": total_seg / max(1, len(dev_items)),
        "seg_macro_f1": float(np.mean(seg_f1s)) if seg_f1s else 0.0,
        "nondigit_acc": nd_hit / max(1, nd_tot),
        "novel_fe1": acc("novel", 1),
        "novel_fe2": acc("novel", 2),
        "novel_fe3": acc("novel", 3),
        "copy_fe1": acc("copy", 1),
        "novel_fe1_frac09": frac09[0] / max(1, frac09[1]),
        "bnd_role_f1": (2 * role_tp / (role_pred + role_ref)) if (role_pred + role_ref) > 0 else 0.0,
    }
    if ptr_hits["tot"] > 0:
        out["ptr_p0_acc"] = {str(t): ptr_hits[t] / ptr_hits["tot"] for t in (0, 1, 3, 10, 50)}
    return out


def decode_and_score_dev12(
    model: M.Step25BiPtrModel,
    dev12_items,
    ev_store: SparseEvidenceStore,
    empty_ctrl,
    D,
    env,
    b6_dataset,
    rb,
    er,
    v2,
    hooks,
    mode: str,
):
    from transformers import LogitsProcessorList

    model.eval()
    dev = env.dev
    is_dn = (mode == "de_novo")
    norm_mod = D._mod("transgenic.utils.gsf_txnum_normalize")
    gc = D._mod("transgenic.model.tokenization_transgenic")
    pairs_raw, pairs_v2s = [], []
    statuses = collections.Counter()
    rescued = 0

    for item in dev12_items:
        row = item["row"]
        collated, _, _, _, _, _ = make_batch_tensors(item, ev_store, env, b6_dataset, is_denovo=is_dn)
        ii = collated["input_ids"].to(dev)
        ev = collated["evidence_tracks"].to(dev)
        cidx = None if is_dn else collated["chain_idx"].to(dev)
        cft = None if is_dn else collated["chain_feat"].to(dev)
        cmsk = None if is_dn else collated["chain_mask"].to(dev)

        proc = D.start_aware_processor_cls(env.proc_base)(env.gff, [D.WINDOW_LENGTH], num_beams=2, v2=True, v3=True)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            seq_ids = model.generate_beam2(
                ii, ev, LogitsProcessorList([proc]),
                chain_idx=cidx, chain_feat=cft, chain_mask=cmsk,
                eos_token_id=env.E, pad_token_id=env.vocab["<pad>"],
                num_beams=2, max_length=D.GENERATION["max_length"], use_cache=True,
            )
        while len(seq_ids) > 1 and seq_ids[-1] == env.vocab["<pad>"]:
            seq_ids = seq_ids[:-1]

        w_local = D.Window(row["locus_id"], row["locus_id"], "+", 0, 30720, 0, 30720, D.sha256_bytes(row["sequence"].encode()))
        out_raw, _, wp5_st, reason = D.window_outputs(seq_ids, env.gff, w_local, f"step25_{mode}", 30720, grammar="txnum-v1")
        gsf_raw = out_raw["gsf"]
        if wp5_st == "ok":
            st = "empty" if gsf_raw == "<empty>" else "non-empty-valid"
        else:
            # Canonicalize raw decoded GSF to rescue duplicate-feature/orphan txnum refusals
            raw_dec = out_raw.get("gsf_decoded") or ""
            st = "invalid"
            gsf_raw = ""
            if raw_dec and raw_dec != "<empty>":
                try:
                    cgsf = M.canonicalize_gsf_v1(raw_dec)
                    if cgsf != "<empty>":
                        gsf_norm = norm_mod.normalize_v3(cgsf)
                        if rb.in_window(gsf_norm, 30720):
                            gsf_raw = gsf_norm
                            st = "non-empty-valid"
                            rescued += 1
                    else:
                        gsf_raw = "<empty>"
                        st = "empty"
                        rescued += 1
                except Exception:
                    pass

        statuses[st] += 1
        ref_cds = er.cds(row["gff"])
        raw_cds = er.cds(gsf_raw) if (st == "non-empty-valid" and gsf_raw and gsf_raw != "<empty>") else set()
        pairs_raw.append((raw_cds, ref_cds))
        if st == "non-empty-valid" and gsf_raw and gsf_raw != "<empty>":
            ri = v2.refine_info_v2(gsf_raw, row["sequence"], 50, **hooks)
            pairs_v2s.append((er.cds(ri["gsf"]), ref_cds))
        else:
            pairs_v2s.append((set(), ref_cds))

    mr = er.metrics(pairs_raw)
    mv = er.metrics(pairs_v2s)
    f1 = lambda p, r: (2 * p * r / (p + r)) if (p is not None and r is not None and (p + r) > 0) else 0.0

    empty_fp = 0
    if is_dn and empty_ctrl:
        ev0 = torch.zeros((1, 30720, 31), dtype=torch.float16, device=dev)
        for erow in empty_ctrl:
            ids, _ = D.encode_window(erow["sequence"], env.enc)
            ii = torch.from_numpy(np.asarray([ids], dtype=np.int64)).to(dev)
            proc = D.start_aware_processor_cls(env.proc_base)(env.gff, [D.WINDOW_LENGTH], num_beams=2, v2=True, v3=True)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                seq_ids = model.generate_beam2(
                    ii, ev0, LogitsProcessorList([proc]),
                    eos_token_id=env.E, pad_token_id=env.vocab["<pad>"],
                    num_beams=2, max_length=D.GENERATION["max_length"], use_cache=True,
                )
            w_local = D.Window(erow["locus_id"], erow["locus_id"], "+", 0, 30720, 0, 30720, D.sha256_bytes(erow["sequence"].encode()))
            out_raw, _, wp5_st, _ = D.window_outputs(seq_ids, env.gff, w_local, "step25_empty", 30720, grammar="txnum-v1")
            if wp5_st != "ok" or out_raw["gsf"] != "<empty>":
                empty_fp += 1

    return {
        "mode": mode,
        "statuses": dict(statuses),
        "canonicalize_rescued": rescued,
        "empty_ctrl_fp": empty_fp,
        "raw": {
            "boundary_f1": f1(mr["boundary_precision"], mr["boundary_recall"]),
            "interval_f1": f1(mr["interval_precision"], mr["interval_recall"]),
            "cds_bp_f1": f1(mr["cds_bp_precision"], mr["cds_bp_recall"]),
        },
        "v2s": {
            "boundary_f1": f1(mv["boundary_precision"], mv["boundary_recall"]),
            "interval_f1": f1(mv["interval_precision"], mv["interval_recall"]),
            "cds_bp_f1": f1(mv["cds_bp_precision"], mv["cds_bp_recall"]),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup-updates", type=int, default=180)
    ap.add_argument("--joint-updates", type=int, default=720)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--p-denovo", type=float, default=0.50)
    ap.add_argument("--init-head-ckpt", default="")
    args = ap.parse_args()

    RUNS.mkdir(parents=True, exist_ok=True)
    total_updates = args.warmup_updates + args.joint_updates

    rb = load_mod("refine_boundaries", FROZEN_V2 / "refine_boundaries.py")
    er = load_mod("eval_refine", FROZEN_V2 / "eval_refine.py")
    v2 = load_mod("refine_v2", FROZEN_V2 / "refine_v2.py")
    sp = load_mod("splice_pwm", FROZEN_V2 / "splice_pwm.py")
    hooks = sp.load_hooks(FROZEN_V2 / "v2s_rule.json")

    P = A.import_src()
    D = P.D
    b6_dataset = D._mod("transgenic.datasets.b6_dataset")
    ckdir = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/ckpt_e22/B6")
    H = {l.split("\t")[1]: l.split("\t")[0] for l in open(ckdir / "HASHES.tsv") if l.strip()}
    env = A.Env(P, {"dir": ckdir / "epoch_22", "meta": H["epoch_22/meta.json"],
                    "model": H["epoch_22/model.safetensors"], "comp": H["step_45094/meta.json"]}, "cuda:0")
    env.load_model()
    model = M.Step25BiPtrModel(env.model, max_L=129024, zero_init_poe=False).to(env.dev)
    if args.init_head_ckpt:
        ck_init = torch.load(args.init_head_ckpt, map_location="cpu")
        head_sd = {k: v for k, v in ck_init["model"].items() if not k.startswith("base.")}
        assert len(head_sd) > 0, f"No head keys in {args.init_head_ckpt}"
        model.load_state_dict(head_sd, strict=False)
        print(f"Warm-started {len(head_sd)} non-base head/adapter tensors from {args.init_head_ckpt} (upd={ck_init.get('update')})", flush=True)

    train_rows = [json.loads(l) for l in open(DATA / "train_step25_10000.jsonl") if l.strip()]
    dev_rows = [json.loads(l) for l in open(DATA / "dev_valid_48.jsonl") if l.strip()]
    assert len(train_rows) == 10000 and len(dev_rows) == 48
    ev_tr_store = SparseEvidenceStore(DATA / "evidence_train10k_sparse.npz")
    ev_dev_store = SparseEvidenceStore(DATA / "evidence_dev48_sparse.npz")

    # Stratified dev12 subset + COHORT_E12 12 empty controls
    by_sp = collections.defaultdict(list)
    for r in dev_rows:
        by_sp[r["species"]].append(r)
    dev12_rows, ptrs = [], {sp_: 0 for sp_ in sorted(by_sp)}
    while len(dev12_rows) < 12:
        for sp_ in sorted(by_sp):
            if len(dev12_rows) >= 12:
                break
            if ptrs[sp_] < len(by_sp[sp_]):
                dev12_rows.append(by_sp[sp_][ptrs[sp_]])
                ptrs[sp_] += 1
    dev12_ids = {r["locus_id"] for r in dev12_rows}

    e12 = A.load_cohort(
        "/home/pgl/scratch1/wyim/wp5_decode/a2/run_e12_20261107/audit/COHORT_E12.json",
        "bd2a64d6b9ab8d4e1137d31068834f42dd78d95e309f56ce053985a700773d98",
    )
    e12_wins, e12_dna, _, _ = A.setup(P, e12)
    empty_ctrl = [{"locus_id": w.locus_id, "sequence": e12_dna[w.locus_id]} for w in e12_wins if w.locus_id.startswith("empty")]

    print("Pre-encoding 10,000 train + 48 dev windows cleanly into compact RAM arrays...", flush=True)
    enc_tr = encode_compact_rows(train_rows, D, env)
    enc_dev = encode_compact_rows(dev_rows, D, env)
    enc_dev12 = [x for x in enc_dev if x["row"]["locus_id"] in dev12_ids]
    print("Compact encoding complete.", flush=True)

    best_ckpt = RUNS / "step25_best_dev.pt"
    last_ckpt = RUNS / "step25_last.pt"
    history = []
    best_score = -1e9
    best_upd = 0
    t0 = time.time()

    tf_dn0 = eval_tf_digits_mode(model, enc_dev, ev_dev_store, env, b6_dataset, "de_novo")
    tf_ev0 = eval_tf_digits_mode(model, enc_dev, ev_dev_store, env, b6_dataset, "evidence_on")
    print(
        f"[Step2.5 upd=0] DN(fe1={tf_dn0['novel_fe1']:.4f} seg_f1={tf_dn0['seg_macro_f1']:.3f} gsf={tf_dn0['gsf_loss']:.4f}) "
        f"EV(fe1={tf_ev0['novel_fe1']:.4f} seg_f1={tf_ev0['seg_macro_f1']:.3f} gsf={tf_ev0['gsf_loss']:.4f})",
        flush=True,
    )
    history.append({"update": 0, "phase": "init", "dev_denovo": tf_dn0, "dev_evidence": tf_ev0})

    def evaluate_and_maybe_save(upd: int, phase: str, train_loss_val: float):
        nonlocal best_score, best_upd
        tf_dn = eval_tf_digits_mode(model, enc_dev, ev_dev_store, env, b6_dataset, "de_novo")
        tf_ev = eval_tf_digits_mode(model, enc_dev, ev_dev_store, env, b6_dataset, "evidence_on")
        g_dn = decode_and_score_dev12(model, enc_dev12, ev_dev_store, empty_ctrl, D, env, b6_dataset, rb, er, v2, hooks, "de_novo")
        g_ev = decode_and_score_dev12(model, enc_dev12, ev_dev_store, [], D, env, b6_dataset, rb, er, v2, hooks, "evidence_on")

        dn_bf1 = g_dn["v2s"]["boundary_f1"] or 0.0
        ev_bf1 = g_ev["v2s"]["boundary_f1"] or 0.0
        dn_p0 = tf_dn.get("ptr_p0_acc", {}).get("0", 0.0)
        ev_p0 = tf_ev.get("ptr_p0_acc", {}).get("0", 0.0)
        dn_inv = g_dn["statuses"].get("invalid", 0)
        ev_inv = g_ev["statuses"].get("invalid", 0)
        empty_fp = g_dn["empty_ctrl_fp"]
        sc = (
            0.5 * (dn_bf1 + ev_bf1)
            + 0.25 * (dn_p0 + ev_p0)
            + 0.20 * (tf_dn["novel_fe1"] + tf_ev["novel_fe1"])
            + 0.15 * (tf_dn["bnd_role_f1"] + tf_ev["bnd_role_f1"])
            - 0.5 * ((dn_inv + ev_inv) / 24.0)
            - 1.0 * max(0, empty_fp - 1)
        )
        if sc > best_score:
            best_score = sc
            best_upd = upd
            torch.save({"model": extract_save_state(model), "update": upd, "score": sc}, best_ckpt)

        print(
            f"[Step2.5 DEV upd={upd} ({phase})] "
            f"DN(fe1={tf_dn['novel_fe1']:.4f} ptr0={dn_p0:.3f} bnd={tf_dn['bnd_role_f1']:.3f} seg={tf_dn['seg_macro_f1']:.3f} "
            f"raw_bf1={g_dn['raw']['boundary_f1']:.4f} v2s_bf1={dn_bf1:.4f} st={g_dn['statuses']} empty_fp={empty_fp}/12) | "
            f"EV(fe1={tf_ev['novel_fe1']:.4f} ptr0={ev_p0:.3f} bnd={tf_ev['bnd_role_f1']:.3f} seg={tf_ev['seg_macro_f1']:.3f} "
            f"raw_bf1={g_ev['raw']['boundary_f1']:.4f} v2s_bf1={ev_bf1:.4f} st={g_ev['statuses']}) | sc={sc:.4f} best={best_upd}",
            flush=True,
        )
        history.append({
            "update": upd,
            "phase": phase,
            "train_batch_loss": train_loss_val,
            "score": sc,
            "dev_denovo": tf_dn,
            "dev_evidence": tf_ev,
            "gen_dev12_denovo": g_dn,
            "gen_dev12_evidence": g_ev,
        })
        (RUNS / "step25_train_history.json").write_text(json.dumps({"history": history, "best_update": best_upd, "best_score": best_score}, indent=1) + "\n")

    rng = np.random.default_rng(20261202)
    order = []

    # Stage A: Head/BiGRU warmup
    if args.warmup_updates > 0:
        opt = build_stage_optimizer(model, freeze_base=True)
        base_lrs = [g["lr"] for g in opt.param_groups]
        opt.zero_grad(set_to_none=True)
        last_acc_loss = 0.0
        for upd in range(1, args.warmup_updates + 1):
            model.train()
            mult = min(1.0, float(upd) / 20.0)
            for g, blr in zip(opt.param_groups, base_lrs):
                g["lr"] = blr * mult
            acc_loss = 0.0
            for _ in range(args.grad_accum):
                if not order:
                    order.extend(rng.permutation(len(enc_tr)).tolist())
                item = enc_tr[order.pop()]
                is_dn = bool(rng.random() < args.p_denovo)
                collated, dec_in, bnd_t, seg_t, ct_t, _ = make_batch_tensors(
                    item, ev_tr_store, env, b6_dataset, is_denovo=is_dn, rng=rng, ch_drop_p=0.20
                )
                cidx = None if is_dn else collated["chain_idx"].to(env.dev)
                cft = None if is_dn else collated["chain_feat"].to(env.dev)
                cmsk = None if is_dn else collated["chain_mask"].to(env.dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model.forward_train(
                        collated["input_ids"].to(env.dev),
                        collated["evidence_tracks"].to(env.dev),
                        dec_in.to(env.dev),
                        collated["labels"].to(env.dev),
                        bnd_targets=bnd_t.to(env.dev),
                        seg_targets=seg_t.to(env.dev),
                        coord_targets=ct_t.to(env.dev),
                        chain_idx=cidx,
                        chain_feat=cft,
                        chain_mask=cmsk,
                    )
                    loss = out["loss"] / args.grad_accum
                loss.backward()
                acc_loss += float(loss.item())
                del out, loss
            trainable = [p for p in model.parameters() if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            last_acc_loss = acc_loss
            if upd in (1, 30, 60, 90, 120, 150, args.warmup_updates):
                vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                print(f"  [Step2.5 warmup {upd}/{args.warmup_updates}] loss={acc_loss:.3f} t={time.time()-t0:.1f}s vram={vram_gb:.2f}GB", flush=True)
        evaluate_and_maybe_save(args.warmup_updates, "warmup", last_acc_loss)
        del opt

    # Stage B: Joint fine-tuning
    opt = build_stage_optimizer(model, freeze_base=False)
    base_lrs = [g["lr"] for g in opt.param_groups]
    opt.zero_grad(set_to_none=True)
    eval_points = {args.warmup_updates + k for k in (180, 360, 540, args.joint_updates)}

    for step_j in range(1, args.joint_updates + 1):
        upd = args.warmup_updates + step_j
        model.train()
        mult = G2A.lr_multiplier(step_j - 1, total_steps=args.joint_updates, warmup=30, min_ratio=0.1)
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * mult
        acc_loss = 0.0
        for _ in range(args.grad_accum):
            if not order:
                order.extend(rng.permutation(len(enc_tr)).tolist())
            item = enc_tr[order.pop()]
            is_dn = bool(rng.random() < args.p_denovo)
            collated, dec_in, bnd_t, seg_t, ct_t, _ = make_batch_tensors(
                item, ev_tr_store, env, b6_dataset, is_denovo=is_dn, rng=rng, ch_drop_p=0.20
            )
            cidx = None if is_dn else collated["chain_idx"].to(env.dev)
            cft = None if is_dn else collated["chain_feat"].to(env.dev)
            cmsk = None if is_dn else collated["chain_mask"].to(env.dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.forward_train(
                    collated["input_ids"].to(env.dev),
                    collated["evidence_tracks"].to(env.dev),
                    dec_in.to(env.dev),
                    collated["labels"].to(env.dev),
                    bnd_targets=bnd_t.to(env.dev),
                    seg_targets=seg_t.to(env.dev),
                    coord_targets=ct_t.to(env.dev),
                    chain_idx=cidx,
                    chain_feat=cft,
                    chain_mask=cmsk,
                )
                loss = out["loss"] / args.grad_accum
            loss.backward()
            acc_loss += float(loss.item())
            del out, loss
        trainable = [p for p in model.parameters() if p.requires_grad]
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

        if step_j == 1 or step_j % 30 == 0 or upd in eval_points:
            vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(f"  [Step2.5 joint upd={upd}/{total_updates}] loss={acc_loss:.3f} t={time.time()-t0:.1f}s vram={vram_gb:.2f}GB", flush=True)

        if upd in eval_points:
            evaluate_and_maybe_save(upd, "joint", acc_loss)

    torch.save({"model": extract_save_state(model), "update": total_updates}, last_ckpt)
    summary = {
        "schema": "step25_train_v1",
        "total_updates": total_updates,
        "warmup_updates": args.warmup_updates,
        "joint_updates": args.joint_updates,
        "grad_accum": args.grad_accum,
        "p_denovo": args.p_denovo,
        "best_update": best_upd,
        "best_score": best_score,
        "elapsed_secs": round(time.time() - t0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
        "history": history,
    }
    (RUNS / "step25_train_history.json").write_text(json.dumps(summary, indent=1) + "\n")
    (RUNS / "STEP25_TRAIN_DONE").write_text(json.dumps({"best_update": best_upd, "best_score": best_score}) + "\n")
    print("STEP25_TRAIN_DONE", json.dumps({"best_upd": best_upd, "best_score": best_score}), flush=True)


if __name__ == "__main__":
    main()
