"""Unit & integration tests for Step 2.5 Step25BiPtrModel & canonicalize_gsf_v1 on pgl-gpu."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, "/tmp/b6-a2-bridge/src")
sys.path.insert(0, "/home/pgl/scratch1/wyim/wp5_decode/a2/run_e12_20261107/audit")
sys.path.insert(0, "/home/pgl/scratch1/wyim/wp5_decode/a2/step1_bench_20261201/scripts")
sys.path.insert(0, "/home/pgl/scratch1/wyim/wp5_decode/a2/step2_gate_20261201/scripts")

import step25_biptr_model as M
import decision_audit_ckpt as A
import run_gate2a_ablation as G2A


def test_canonicalizer_on_step2_txnum_invalids(D):
    norm_mod = D._mod("transgenic.utils.gsf_txnum_normalize")
    rec_path = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/step2_gate_20261201/step2_decode_180.records.jsonl")
    recs = [json.loads(l) for l in rec_path.open()]
    tx_bad = [r for r in recs if "txnum normalisation refused" in str(r["step2_denovo"].get("reason", ""))]
    assert len(tx_bad) == 9, f"Expected 9 txnum refusals, got {len(tx_bad)}"

    rescued = 0
    for r in tx_bad:
        raw_gsf = r["step2_denovo"]["gsf_decoded"]
        canon = M.canonicalize_gsf_v1(raw_gsf)
        norm_mod.normalize_v3(canon)  # Raises on refusal
        rescued += 1
    assert rescued == 9
    assert M.canonicalize_gsf_v1("<empty>") == "<empty>"
    assert M.canonicalize_gsf_v1("") == "<empty>"
    print(f"[PASS] canonicalize_gsf_v1 rescued {rescued}/9 Step 2 txnum refusals")


def test_seg_and_boundary_targets():
    # + strand: 5'UTR [100,120), CDS1 [120,125) len=5, CDS2 [150,157) len=7
    gsf = (
        "100|five_prime_UTR1|120|+|.;120|CDS1|125|+|A;150|CDS2|157|+|A;157|three_prime_UTR1|170|+|."
        ">five_prime_UTR1|CDS1|CDS2|three_prime_UTR1"
        "<gene>"
        "500|three_prime_UTR1|510|-|.;510|CDS2|515|-|A;540|CDS1|546|-|A"
        ">CDS1|CDS2|three_prime_UTR1"
    )
    seg = M.extract_seg_targets(gsf, seq_len=600)
    assert seg[50] == M.SEG_INTERGENIC
    assert list(seg[100:103]) == [M.SEG_UTR_POS] * 3
    assert list(seg[120:125]) == [5, 6, 7, 5, 6]
    assert list(seg[125:130]) == [M.SEG_INTRON_POS] * 5
    # CDS2 continues cumulative len=5 -> phases (5+0..6)%3 = 2,0,1,2,0,1,2 -> 7,5,6,7,5,6,7
    assert list(seg[150:157]) == [7, 5, 6, 7, 5, 6, 7]
    assert list(seg[157:160]) == [M.SEG_UTR_POS] * 3
    # Minus strand: CDS1 [540, 546) len=6 -> 545 is 5' start (phase 0 -> 8), 540 is phase 5%3=2 -> 10
    assert list(seg[540:546]) == [10, 9, 8, 10, 9, 8]
    assert list(seg[515:520]) == [M.SEG_INTRON_NEG] * 5
    # CDS2 [510, 515) continues len=6 -> pos=514 has k=6%3=0 (8), ..., pos=510 has k=10%3=1 (9) -> [9, 8, 10, 9, 8]
    assert list(seg[510:515]) == [9, 8, 10, 9, 8]
    assert list(seg[500:503]) == [M.SEG_UTR_NEG] * 3

    bnd = M.extract_boundary_targets(gsf, max_pos=600)
    assert bnd[120] == M.ROLE_MAP[("+", "start")]
    assert bnd[125] == M.ROLE_MAP[("+", "donor")]
    assert bnd[150] == M.ROLE_MAP[("+", "acceptor")]
    assert bnd[157] == M.ROLE_MAP[("+", "stop")]
    assert bnd[546] == M.ROLE_MAP[("-", "start")]
    assert bnd[540] == M.ROLE_MAP[("-", "donor")]
    assert bnd[515] == M.ROLE_MAP[("-", "acceptor")]
    assert bnd[510] == M.ROLE_MAP[("-", "stop")]
    print("[PASS] extract_seg_targets (+ and - frame continuity, UTR, intron) & extract_boundary_targets")


def test_prefix_marginalizer_multitier():
    torch.manual_seed(42)
    marg = M.PrefixMarginalizer(max_L=129024, max_digits=6)
    # 1. Exact check at L=30720
    logits_30k = torch.randn(3, 30721, dtype=torch.float32) * 0.5
    p_true_30k = F.softmax(logits_30k, dim=-1)
    plen = torch.tensor([0, 2, 4], dtype=torch.long)
    pval = torch.tensor([0, 12, 3072], dtype=torch.long)
    lp, has_act = marg.marginalize(logits_30k, plen, pval)
    p_marg = lp.exp()
    # Check row 0 (plen=0) sum==1, digit masses match direct sum
    assert abs(float(p_marg[0, :10].sum()) - 1.0) < 1e-5
    # Check row 2: prefix "3072" covers p in [3072, 30720] -> "3072" (stop), "30720" (digit 0)
    expected_stop = p_true_30k[2, 3072] / (p_true_30k[2, 3072] + p_true_30k[2, 30720])
    assert abs(float(p_marg[2, 10]) - float(expected_stop)) < 1e-5
    assert bool(has_act[2, 0]) and bool(has_act[2, 10]) and not bool(has_act[2, 1])

    # 2. Exact check at L=129024 (6 digits)
    logits_129k = torch.randn(2, 129025, dtype=torch.float32) * 0.4
    p_true_129k = F.softmax(logits_129k, dim=-1)
    plen6 = torch.tensor([5, 6], dtype=torch.long)
    pval6 = torch.tensor([12902, 129024], dtype=torch.long)
    lp6, has6 = marg.marginalize(logits_129k, plen6, pval6)
    p_m6 = lp6.exp()
    # Prefix "12902" -> "12902" (stop) + 129020..129024 (digits 0..4)
    denom5 = p_true_129k[0, 12902] + p_true_129k[0, 129020:129025].sum()
    assert abs(float(p_m6[0, 10]) - float(p_true_129k[0, 12902] / denom5)) < 1e-5
    assert all(bool(has6[0, d]) for d in (0, 1, 2, 3, 4, 10))
    assert not any(bool(has6[0, d]) for d in (5, 6, 7, 8, 9))
    assert bool(has6[1, 10]) and abs(float(p_m6[1, 10]) - 1.0) < 1e-5

    # 3. Check 6-digit prefix parsing
    tok_seq = torch.tensor([[M.TOK_BOS, 4 + 1, 4 + 2, 4 + 9, 4 + 0, 4 + 2, 4 + 4, M.TOK_GT, 4 + 5]], dtype=torch.long)
    act, pl, pv = M.parse_coord_prefixes_batch(tok_seq, max_digits=6)
    assert act[0, :7].all() and not act[0, 7] and not act[0, 8]
    assert pl[0, :7].tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert pv[0, :7].tolist() == [0, 1, 12, 129, 1290, 12902, 129024]
    print("[PASS] PrefixMarginalizer & parse_coord_prefixes_batch multi-tier 30k + 129k (<1e-5 error)")


def test_model_parity_cache_and_backward(env):
    b6_dataset = env.D._mod("transgenic.datasets.b6_dataset")
    dev = torch.device("cuda:0")
    base = env.model
    base.eval()

    # Load one coding sample with chains from cohort180 + evidence180.npz
    cohort_path = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/step1_bench_20261201/cohort180.jsonl")
    ev_npz = np.load("/home/pgl/scratch1/wyim/wp5_decode/a2/step1_bench_20261201/evidence180.npz")
    rec = None
    for l in cohort_path.open():
        r = json.loads(l)
        if r["n_chains"] > 0 and r["gff"] != "<empty>":
            rec = r
            break
    assert rec is not None
    rn = rec["rn"]
    arr, _ = env.D.encode_window(rec["sequence"], env.enc)
    lab = env.gff.encode(rec["gff"])
    if len(lab) > 8192:
        lab = lab[:8191] + [env.E]
    sample_ev = {
        "input_ids": np.asarray(arr, dtype=np.int64),
        "attention_mask": np.ones(len(rec["sequence"]), dtype=np.int64),
        "evidence_tracks": ev_npz[f"{rn}_tracks"],
        "labels": np.asarray(lab, dtype=np.int64),
        "chain_pos": ev_npz[f"{rn}_chain_pos"],
        "chain_feat": ev_npz[f"{rn}_chain_feat"],
        "chain_mask": ev_npz[f"{rn}_chain_mask"],
        "meta": rec.get("meta", {}),
    }
    b_ev = b6_dataset.b6_collate_fn_torch([sample_ev])
    b_dn = env.rt.de_novo_view(b_ev)

    dec_in = torch.tensor([[env.E] + list(lab[:-1])], dtype=torch.long, device=dev)
    lab_t = b_ev["labels"].to(dev)

    # 1. Zero-gate parity check against frozen base model in BOTH modes
    wrapper_zero = M.Step25BiPtrModel(base, max_L=30720, zero_init_poe=True).to(dev)
    wrapper_zero.eval()

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for mode_name, batch in (("de_novo", b_dn), ("evidence_on", b_ev)):
            ii = batch["input_ids"].to(dev)
            ev = batch["evidence_tracks"].to(dev)
            cidx = batch.get("chain_idx")
            cft = batch.get("chain_feat")
            cmsk = batch.get("chain_mask")
            if cidx is not None:
                cidx = cidx.to(dev)
                cft = cft.to(dev)
                cmsk = cmsk.to(dev)

            base_kwargs = dict(
                input_ids=ii,
                attention_mask=batch["attention_mask"].to(dev),
                evidence_tracks=ev,
                decoder_input_ids=dec_in,
                use_cache=False,
            )
            if cidx is not None:
                base_kwargs["chain_idx"] = cidx
                base_kwargs["chain_feat"] = cft
                base_kwargs["chain_mask"] = cmsk
            base_logits = base(**base_kwargs).logits.float()

            feats = wrapper_zero.encode_features(ii, ev, chain_idx=cidx, chain_feat=cft, chain_mask=cmsk)
            dec_out = wrapper_zero._run_decoder(dec_in, feats, use_cache=False)
            wrap_logits = (base.lm_head(dec_out.last_hidden_state) + base.final_logits_bias).float()
            diff = float((base_logits - wrap_logits).abs().max().item())
            assert diff < 1e-4, f"{mode_name} zero-gate parity diff={diff}"
            print(f"[PASS] {mode_name} zero-gate parity max_diff={diff:.2e}")

    del wrapper_zero
    torch.cuda.empty_cache()

    # 2. KV-cache beam-2 equivalence (non-zero PoE weights, both modes)
    wrapper = M.Step25BiPtrModel(base, max_L=30720, zero_init_poe=False).to(dev)
    wrapper.eval()
    # Nudge gates non-zero to exercise full adapter + BiGRU path during decode
    with torch.no_grad():
        wrapper.bin_pe.alpha.fill_(0.2)
        wrapper.adapter.alpha_skip.fill_(0.2)
        wrapper.adapter.alpha_bi_bin.fill_(0.2)

    from transformers import LogitsProcessorList

    def make_lp():
        proc = env.D.start_aware_processor_cls(env.proc_base)(env.gff, [30720], num_beams=2, v2=True, v3=True)
        return LogitsProcessorList([proc])

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for mode_name, batch in (("de_novo", b_dn), ("evidence_on", b_ev)):
            ii = batch["input_ids"].to(dev)
            ev = batch["evidence_tracks"].to(dev)
            cidx = batch.get("chain_idx")
            cft = batch.get("chain_feat")
            cmsk = batch.get("chain_mask")
            if cidx is not None:
                cidx = cidx.to(dev)
                cft = cft.to(dev)
                cmsk = cmsk.to(dev)
            seq_cached = wrapper.generate_beam2(
                ii, ev, make_lp(), chain_idx=cidx, chain_feat=cft, chain_mask=cmsk, max_length=64, use_cache=True
            )
            seq_uncached = wrapper.generate_beam2(
                ii, ev, make_lp(), chain_idx=cidx, chain_feat=cft, chain_mask=cmsk, max_length=64, use_cache=False
            )
            assert seq_cached == seq_uncached, f"{mode_name} KV cache mismatch"
            seq_tau_c = wrapper.generate_beam2(
                ii, ev, make_lp(), chain_idx=cidx, chain_feat=cft, chain_mask=cmsk, max_length=64, use_cache=True,
                empty_prob_threshold=0.85,
            )
            seq_tau_u = wrapper.generate_beam2(
                ii, ev, make_lp(), chain_idx=cidx, chain_feat=cft, chain_mask=cmsk, max_length=64, use_cache=False,
                empty_prob_threshold=0.85,
            )
            assert seq_tau_c == seq_tau_u, f"{mode_name} tau=0.85 KV cache mismatch"
            print(f"[PASS] {mode_name} KV-cache beam2 equivalence ({len(seq_cached)} / {len(seq_tau_c)} toks)")

    # 3. Forward + backward stability under bfloat16 autocast in BOTH modes (with Stage B freeze + decoder GC)
    for name, p in wrapper.named_parameters():
        if name.startswith("base.transgenic.encoder.hyena."):
            p.requires_grad_(("layers.10." in name) or ("layers.11." in name) or ("ln_f" in name))
        elif name.startswith("base.transgenic.encoder."):
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)
    wrapper.base.transgenic.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    torch.cuda.reset_peak_memory_stats(dev)
    wrapper.train()
    bnd_t = torch.from_numpy(M.extract_boundary_targets(rec["gff"], max_pos=30720)).unsqueeze(0).to(dev)
    seg_t = torch.from_numpy(M.extract_seg_targets(rec["gff"], seq_len=30720)).unsqueeze(0).to(dev)
    ct_t = torch.from_numpy(
        M.extract_coord_targets(dec_in[0].cpu().tolist(), lab_t[0].cpu().tolist(), max_pos=30720)
    ).unsqueeze(0).to(dev)

    for mode_name, batch in (("de_novo", b_dn), ("evidence_on", b_ev)):
        wrapper.zero_grad(set_to_none=True)
        ii = batch["input_ids"].to(dev)
        ev = batch["evidence_tracks"].to(dev)
        cidx = batch.get("chain_idx")
        cft = batch.get("chain_feat")
        cmsk = batch.get("chain_mask")
        if cidx is not None:
            cidx = cidx.to(dev)
            cft = cft.to(dev)
            cmsk = cmsk.to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = wrapper.forward_train(
                ii, ev, dec_in, lab_t,
                bnd_targets=bnd_t, seg_targets=seg_t, coord_targets=ct_t,
                chain_idx=cidx, chain_feat=cft, chain_mask=cmsk,
            )
        loss = out["loss"]
        assert torch.isfinite(loss), f"{mode_name} non-finite loss"
        loss.backward()
        assert wrapper.adapter.seg_head.weight.grad is not None and wrapper.adapter.seg_head.weight.grad.abs().sum() > 0
        assert wrapper.adapter.role_head.weight.grad is not None and wrapper.adapter.role_head.weight.grad.abs().sum() > 0
        assert wrapper.adapter.bigru.weight_hh_l0.grad is not None and wrapper.adapter.bigru.weight_hh_l0.grad.abs().sum() > 0
        assert wrapper.ptr_head.q_fine_proj.weight.grad is not None and wrapper.ptr_head.q_fine_proj.weight.grad.abs().sum() > 0
        assert wrapper.beta_poe.grad is not None and wrapper.beta_poe.grad.abs().sum() > 0
        print(
            f"[PASS] {mode_name} bf16 train backward: loss={float(loss):.4f} "
            f"(gsf={float(out['loss_gsf']):.4f} bnd={float(out['loss_bnd']):.4f} "
            f"ptr={float(out['loss_ptr']):.4f} seg={float(out['loss_seg']):.4f}) "
            f"peak_vram={torch.cuda.max_memory_allocated(dev) / 1e9:.2f} GB"
        )


def main():
    P = A.import_src()
    ckdir = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/ckpt_e22/B6")
    H = {l.split("\t")[1]: l.split("\t")[0] for l in open(ckdir / "HASHES.tsv") if l.strip()}
    env = A.Env(
        P,
        {
            "dir": ckdir / "epoch_22",
            "meta": H["epoch_22/meta.json"],
            "model": H["epoch_22/model.safetensors"],
            "comp": H["step_45094/meta.json"],
        },
        "cuda:0",
    )
    env.load_model()
    env.D = P.D
    test_canonicalizer_on_step2_txnum_invalids(P.D)
    test_seg_and_boundary_targets()
    test_prefix_marginalizer_multitier()
    test_model_parity_cache_and_backward(env)
    print("ALL_STEP25_TESTS_PASSED")


if __name__ == "__main__":
    main()
