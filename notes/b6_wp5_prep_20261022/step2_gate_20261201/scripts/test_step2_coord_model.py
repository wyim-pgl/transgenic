"""Mandatory unit tests for Step 2 architectures (PrefixMarginalizer exactness, zero-gate parity, KV-cache eq)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/pgl/scratch1/wyim/wp5_decode/a2/run_e12_20261107/audit")
sys.path.insert(0, str(Path(__file__).parent))
import decision_audit_ckpt as A
import step2_coord_model as S2


def test_prefix_marginalizer_and_telescoping():
    torch.manual_seed(0)
    max_L = 30720
    marg = S2.PrefixMarginalizer(max_L=max_L).cuda()
    test_coords = [0, 5, 10, 99, 845, 9999, 24783, 30719, 30720]
    logits = torch.randn((max_L + 1,), device="cuda", dtype=torch.float32, requires_grad=True)
    log_p_true = F.log_softmax(logits, dim=-1)

    for p_star in test_coords:
        s = str(p_star)
        telescoping = torch.zeros((), device="cuda", dtype=torch.float32)
        for plen in range(len(s) + 1):
            pval = 0 if plen == 0 else int(s[:plen])
            act = 10 if plen == len(s) else int(s[plen])
            plen_t = torch.tensor([plen], device="cuda", dtype=torch.long)
            pval_t = torch.tensor([pval], device="cuda", dtype=torch.long)
            lp_act, has_act = marg.marginalize(logits.unsqueeze(0), plen_t, pval_t)
            assert bool(has_act[0, act]), f"Missing valid action at p*={p_star}, plen={plen}"
            # Verify against brute-force Python mask logsumexp
            prefix_s = "" if plen == 0 else str(pval)
            vals_d = []
            for p in range(max_L + 1):
                sp = str(p)
                if sp.startswith(prefix_s):
                    a_p = 10 if len(sp) == plen else int(sp[plen])
                    if a_p == act:
                        vals_d.append(logits[p].item())
            all_vals = [logits[p].item() for p in range(max_L + 1) if str(p).startswith(prefix_s)]
            brute = math.log(sum(math.exp(v - max(vals_d)) for v in vals_d)) + max(vals_d) - (
                math.log(sum(math.exp(v - max(all_vals)) for v in all_vals)) + max(all_vals)
            )
            err = abs(float(lp_act[0, act].item()) - brute)
            assert err < 1e-4, f"Brute-force mismatch at p*={p_star}, plen={plen}: err={err}"
            telescoping = telescoping + lp_act[0, act]

        tele_err = abs(float(telescoping.item()) - float(log_p_true[p_star].item()))
        assert tele_err < 1e-4, f"Chain-rule telescoping failed at p*={p_star}: err={tele_err}"

    # Verify finite non-NaN backward gradient
    loss = -telescoping
    loss.backward()
    assert torch.isfinite(logits.grad).all(), "Non-finite gradients from PrefixMarginalizer!"
    print("PASS: test_prefix_marginalizer_and_telescoping (all 9 test coords, max err < 1e-4, grad finite)")


def test_mixed_radix_roundtrip():
    gsfs = [
        "3|CDS1|9|+|A;100|CDS2|359|+|A>CDS1|CDS2",
        "1234|five_prime_UTR1|1500|-|.;1500|CDS1|2999|-|A<gene>0|CDS1|30720|+|A>CDS1",
        "24783|CDS1|25100|+|A>CDS1",
    ]
    for g in gsfs:
        enc = S2.encode_gsf_mixed_radix(g)
        dec = S2.decode_gsf_mixed_radix(enc)
        assert dec == g, f"Roundtrip failed: {g} -> {enc} -> {dec}"
    # Verify extract_coord_targets with mixed_radix=True recovers exact 1-bp p=24783 from '41303'
    assert S2.encode_gsf_mixed_radix("24783|CDS1|25100|+|A>CDS1").startswith("41303|")
    toks = [S2.TOK_BOS, 8, 5, 7, 4, 7, 20, 22, 20, 8, 5, 5, 12, 6, 20, S2.TOK_GT]  # '41303|CDS1|4182|>'
    # Use dec_in shifted right by EOS/BOS
    dec_in = [S2.TOK_EOS] + toks[:-1]
    ct_mr = S2.extract_coord_targets(dec_in, toks, max_pos=30720, mixed_radix=True)
    # positions 1..5 ('41303') and terminating '|' (pos 6) should equal 24783 (4130*6 + 3)
    assert all(ct_mr[k] == 24783 for k in range(1, 7)), f"Expected 24783 across 41303|, got {ct_mr[:8]}"
    print("PASS: test_mixed_radix_roundtrip + extract_coord_targets(mixed_radix=True)")


def test_zero_gate_parity_and_kv_cache():
    P = A.import_src()
    D = P.D
    ckdir = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/ckpt_e22/B6")
    H = {l.split("\t")[1]: l.split("\t")[0] for l in open(ckdir / "HASHES.tsv") if l.strip()}
    env = A.Env(P, {"dir": ckdir / "epoch_22", "meta": H["epoch_22/meta.json"],
                    "model": H["epoch_22/model.safetensors"], "comp": H["step_45094/meta.json"]}, "cuda:0")
    env.load_model()
    env.model.eval()
    b6_dataset = D._mod("transgenic.datasets.b6_dataset")

    data_path = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/step1_bench_20261201/cohort180.jsonl")
    row = next(json.loads(l) for l in open(data_path) if json.loads(l)["gff"].count("CDS") >= 3)
    ids, att = D.encode_window(row["sequence"], env.enc)
    lab = env.gff.encode(row["gff"])
    sample = {
        "input_ids": np.asarray(ids, np.int64),
        "attention_mask": np.asarray(att, bool),
        "evidence_tracks": np.zeros((30720, 31), np.float16),
        "labels": np.asarray(lab, np.int64),
        "chain_pos": np.zeros((512, 2), np.int64),
        "chain_feat": np.zeros((512, 6), np.int16),
        "chain_mask": np.zeros(512, bool),
        "meta": {"row": row["rn"], "epoch": 0, "arm": "B6", "uniforms_sha256": "0"*64, "resolved": {}, "context_kind": "test"},
    }
    t_dn = env.rt.de_novo_view(b6_dataset.b6_collate_fn_torch([sample]))
    inp = {k: v.to(env.dev) for k, v in t_dn.items() if k in env.rt.MODEL_KEYS and v is not None}
    L = torch.tensor([lab], device=env.dev)
    dec = torch.cat([torch.tensor([[env.E]], device=env.dev), L[:, :-1]], 1)

    with torch.inference_mode():
        ref_out = env.model(**inp, decoder_input_ids=dec)
        ref_logits = ref_out.logits.float()

    # Check zero-gate parity on A1, A2(zero_init_poe=True), A3
    for arm, zpoe in [("A1_pe_skip_ptr_attn", False), ("A2_explicit_1bp_ptr_poe", True), ("A3_mixed_radix_bin_offset", False)]:
        m = S2.Step2CoordModel(env.model, arm=arm, max_L=30720, zero_init_poe=zpoe).to(env.dev).eval()
        # Note: A3 uses alpha=0 on bin_gather, so standard input dec stays identical at step 0!
        with torch.inference_mode():
            out = m.forward_train(inp["input_ids"], inp["evidence_tracks"], dec, L)
        diff = float((out["logits"].float() - ref_logits).abs().max().item())
        assert diff < 1e-4, f"Zero-gate parity failed for {arm}: max_diff={diff}"
        print(f"PASS: zero-gate parity for {arm}: max_diff={diff:.2e}")
        del m, out
    del ref_out, ref_logits
    torch.cuda.empty_cache()

    # Test KV-cached generate_beam2 vs uncached forward_decode_step logits & A2 beam-2 end-to-end
    m_a2 = S2.Step2CoordModel(env.model, arm="A2_explicit_1bp_ptr_poe", max_L=30720, zero_init_poe=False).to(env.dev).eval()
    with torch.inference_mode():
        feats = m_a2.encode_features(inp["input_ids"], inp["evidence_tracks"])
        kv = None
        for step_k in range(1, min(35, len(lab))):
            prefix = dec[:, :step_k]
            lg_cached, kv = m_a2.forward_decode_step(prefix, feats, past_key_values=kv, use_cache=True)
            lg_uncached, _ = m_a2.forward_decode_step(prefix, feats, past_key_values=None, use_cache=False)
            d = float((lg_cached - lg_uncached).abs().max().item())
            assert d < 1e-3, f"KV cache logit mismatch at step {step_k}: {d}"

    from transformers import LogitsProcessorList
    proc = D.start_aware_processor_cls(env.proc_base)(env.gff, [D.WINDOW_LENGTH], num_beams=2, v2=True, v3=True)
    seq_cached = m_a2.generate_beam2(inp["input_ids"], inp["evidence_tracks"], LogitsProcessorList([proc]),
                                     eos_token_id=env.E, pad_token_id=env.vocab["<pad>"],
                                     num_beams=2, max_length=256, use_cache=True)
    proc2 = D.start_aware_processor_cls(env.proc_base)(env.gff, [D.WINDOW_LENGTH], num_beams=2, v2=True, v3=True)
    seq_uncached = m_a2.generate_beam2(inp["input_ids"], inp["evidence_tracks"], LogitsProcessorList([proc2]),
                                       eos_token_id=env.E, pad_token_id=env.vocab["<pad>"],
                                       num_beams=2, max_length=256, use_cache=False)
    assert seq_cached == seq_uncached, f"Beam-2 cached vs uncached diverged!\ncached={seq_cached}\nuncached={seq_uncached}"
    print(f"PASS: KV-cached vs uncached beam-2 generate identical (len={len(seq_cached)})")
    del m_a2, feats, kv, lg_cached, lg_uncached
    torch.cuda.empty_cache()

    # Verify parse_coord_prefixes_batch marks digits 1..5 immediately after TOK_BOS and TOK_GENE as active with plen 1..5
    # Test: <s> 24783 | CDS1 | 25100 > CDS1 <gene> 1234 | CDS1 | 1500
    g_seq = "24783|CDS1|25100|+|A>CDS1<gene>1234|CDS1|1500|+|A>CDS1"
    enc_g = env.gff.encode(g_seq)
    dec_g = [env.E] + enc_g[:-1]
    # Note: enc_g[0] is TOK_BOS ('<s>'), followed by '2','4','7','8','3' at indices 1..5!
    # So inside decoder_input_ids (dec_g), index 1 has dec_g[1] == TOK_BOS (predicting '2' at plen=0),
    # and indices 2..6 have dec_g[2..6] == '2','4','7','8','3' (plen=1..5)!
    act_g, plen_g, pval_g = S2.parse_coord_prefixes_batch(torch.tensor([dec_g], device=env.dev))
    assert act_g[0, 1:7].all(), f"TOK_BOS first coord should be active across plen=0..5, got {act_g[0, 1:7].tolist()}"
    assert plen_g[0, 1:7].tolist() == [0, 1, 2, 3, 4, 5], f"Expected plen 0..5 after TOK_BOS, got {plen_g[0, 1:7].tolist()}"
    gene_idx = dec_g.index(S2.TOK_GENE)
    assert act_g[0, gene_idx:gene_idx + 5].all(), f"TOK_GENE first coord should be active, got {act_g[0, gene_idx:gene_idx + 5].tolist()}"
    assert plen_g[0, gene_idx:gene_idx + 5].tolist() == [0, 1, 2, 3, 4], f"Expected plen 0..4 after TOK_GENE, got {plen_g[0, gene_idx:gene_idx + 5].tolist()}"
    print("PASS: parse_coord_prefixes_batch covers first coord after TOK_BOS & TOK_GENE")

    # Verify A1 and A3 train-mode forward+backward passes never fail across 10 consecutive calls (even on empty ctrl)
    empty_lab = env.gff.encode("<empty>")
    empty_L = torch.tensor([empty_lab], device=env.dev)
    empty_dec = torch.cat([torch.tensor([[env.E]], device=env.dev), empty_L[:, :-1]], 1)
    for arm in ("A1_pe_skip_ptr_attn", "A3_mixed_radix_bin_offset"):
        m_tr = S2.Step2CoordModel(env.model, arm=arm, max_L=30720, zero_init_poe=False).to(env.dev).train()
        assert m_tr.base.transgenic.decoder.layerdrop == 0.0
        for pname, p in m_tr.named_parameters():
            if pname.startswith("base.transgenic.encoder.hyena."):
                p.requires_grad_(any(f"layers.{k}." in pname for k in (10, 11)) or "ln_f" in pname)
        m_tr.base.transgenic.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for step_k in range(10):
            use_empty = (step_k % 2 == 1)
            d_i = empty_dec if use_empty else dec
            l_i = empty_L if use_empty else L
            ct_i = S2.extract_coord_targets(d_i[0].tolist(), l_i[0].tolist(), max_pos=30720, mixed_radix=(arm == "A3_mixed_radix_bin_offset"))
            ct_t = torch.from_numpy(ct_i).unsqueeze(0).to(env.dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                res = m_tr.forward_train(inp["input_ids"], inp["evidence_tracks"], d_i, l_i, None, ct_t)
                loss = res["loss"]
            assert torch.isfinite(loss), f"Non-finite loss in {arm} train test"
            loss.backward()
            m_tr.zero_grad(set_to_none=True)
            del res, loss
        del m_tr
        torch.cuda.empty_cache()
    print("PASS: A1 & A3 train-mode forward_train stable across coding+<empty> inputs (layerdrop=0.0)")


if __name__ == "__main__":
    test_prefix_marginalizer_and_telescoping()
    test_mixed_radix_roundtrip()
    test_zero_gate_parity_and_kv_cache()
    print("ALL_STEP2_UNIT_TESTS_PASSED")
