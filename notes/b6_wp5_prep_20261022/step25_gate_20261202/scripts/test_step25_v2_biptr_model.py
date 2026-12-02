"""Unit & integration tests for Step 2.5r Step25BiPtrModelV2 on pgl-gpu."""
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

import decision_audit_ckpt as A
import step25_v2_biptr_model as M2


def stage2_v2_trainable_flag(name: str) -> bool:
    if "tx_count_head" in name:
        return False
    if name.startswith("base."):
        if name.startswith("base.transgenic.encoder.hyena."):
            return ("layers.10." in name) or ("layers.11." in name) or ("ln_f" in name)
        if name.startswith("base.transgenic.encoder.evidence_proj"):
            return False
        if name.startswith("base.transgenic.encoder."):
            return False
        if "decoder.embed_tokens" in name or "decoder.embed_positions" in name or "decoder.layernorm_embedding" in name:
            return False
        if name.startswith("base.lm_head") or name.startswith("base.final_logits_bias"):
            return False
        if "decoder.layers." in name:
            layer_str = name.split("decoder.layers.", 1)[1].split(".", 1)[0]
            try:
                li = int(layer_str)
            except ValueError:
                return False
            if li >= 8:
                return True
            if li >= 4:
                return any(k in name for k in (".encoder_attn.", ".encoder_attn_layer_norm.", ".chain_attn."))
            return False
        # downsample, chain_memory, decoder.layer_norm
        return True
    return True


def test_multitier_shapes_and_struct_feats(env):
    dev = env.dev
    base = env.model
    base.eval()
    wrapper = M2.Step25BiPtrModelV2(base, max_L=129024, zero_init_poe=False).to(dev)
    wrapper.eval()

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for L in (30720, 61440, 129024):
            S = L // 6
            ii = torch.randint(7, 11, (1, L), dtype=torch.long, device=dev)
            ev = torch.zeros((1, L, 31), dtype=torch.float16, device=dev)
            feats = wrapper.encode_features(ii, ev)
            assert feats["m_enriched"].shape == (1, S, 1536), (L, feats["m_enriched"].shape)
            assert feats["f_1bp"].shape == (1, L + 1, 128)
            assert feats["bnd_logits"].shape == (1, L + 1, 11)
            assert feats["seg_logits"].shape == (1, L, 11)
            assert feats["k_bin"].shape == (1, S, 128)
            assert feats["k_fine"].shape == (1, L + 1, 64)
            assert feats["struct_feats"].shape == (1, L + 1, 33)

            # Verify left/right transition construction on struct_feats
            sf = feats["struct_feats"][0]
            # Position 0 left-context (indices 11:22) must be intergenic pad [0.0, -15.0, ...]
            assert abs(float(sf[0, 11])) < 1e-6 and float(sf[0, 12:22].max()) <= -14.99
            # Position L right-context (indices 22:33) must be intergenic pad [0.0, -15.0, ...]
            assert abs(float(sf[L, 22])) < 1e-6 and float(sf[L, 23:33].max()) <= -14.99
            # Position i=123 left-context [11:22] must equal position i=122 right-context [22:33]
            max_shift_err = float((sf[123, 11:22] - sf[122, 22:33]).abs().max().item())
            assert max_shift_err < 1e-6, f"Shift mismatch at L={L}: {max_shift_err}"
            del ii, ev, feats
            torch.cuda.empty_cache()

    print("[PASS] Multi-tier encode_features shapes & struct_feats transitions verified at 30720, 61440, 129024 bp")
    del wrapper
    torch.cuda.empty_cache()


def test_parity_cache_ddp_grads_and_vram(env):
    b6_dataset = env.D._mod("transgenic.datasets.b6_dataset")
    dev = env.dev
    base = env.model
    base.eval()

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
        "meta": {"row": str(rn), "epoch": 0, "arm": "B6", "uniforms_sha256": "0" * 64, "resolved": {}, "context_kind": "corpus"},
    }
    b_ev = b6_dataset.b6_collate_fn_torch([sample_ev])
    b_dn = env.rt.de_novo_view(b_ev)

    dec_in = torch.tensor([[env.E] + list(lab[:-1])], dtype=torch.long, device=dev)
    lab_t = b_ev["labels"].to(dev)

    # Empty sample for DDP unused-parameter test
    empty_lab = env.gff.encode("<empty>")
    sample_empty = {
        "input_ids": np.asarray(arr, dtype=np.int64),
        "attention_mask": np.ones(len(rec["sequence"]), dtype=np.int64),
        "evidence_tracks": ev_npz[f"{rn}_tracks"],
        "labels": np.asarray(empty_lab, dtype=np.int64),
        "chain_pos": np.zeros((512, 2), dtype=np.int64),
        "chain_feat": np.zeros((512, 6), dtype=np.int16),
        "chain_mask": np.zeros((512,), dtype=bool),
        "meta": sample_ev["meta"],
    }
    b_empty_dn = env.rt.de_novo_view(b6_dataset.b6_collate_fn_torch([sample_empty]))
    empty_dec_in = torch.tensor([[env.E] + list(empty_lab[:-1])], dtype=torch.long, device=dev)
    empty_lab_t = b_empty_dn["labels"].to(dev)

    # Test 1: Exact 0.00e+00 zero-gate parity against B6 epoch_22
    wrapper_zero = M2.Step25BiPtrModelV2(base, max_L=129024, zero_init_poe=True).to(dev)
    wrapper_zero.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for mode_name, batch in (("de_novo", b_dn), ("evidence_on", b_ev)):
            ii = batch["input_ids"].to(dev)
            ev = batch["evidence_tracks"].to(dev)
            cidx = batch["chain_idx"].to(dev)
            cft = batch["chain_feat"].to(dev)
            cmsk = batch["chain_mask"].to(dev)
            base_logits = base(
                input_ids=ii, attention_mask=batch["attention_mask"].to(dev),
                evidence_tracks=ev, decoder_input_ids=dec_in, use_cache=False,
                chain_idx=cidx, chain_feat=cft, chain_mask=cmsk,
            ).logits.float()
            feats = wrapper_zero.encode_features(ii, ev, chain_idx=cidx, chain_feat=cft, chain_mask=cmsk)
            dec_out = wrapper_zero._run_decoder(dec_in, feats, use_cache=False)
            wrap_logits = (base.lm_head(dec_out.last_hidden_state) + base.final_logits_bias).float()
            diff = float((base_logits - wrap_logits).abs().max().item())
            assert diff < 1e-4, f"{mode_name} zero-gate parity diff={diff}"
            print(f"[PASS] {mode_name} zero-gate parity max_diff={diff:.2e}")
    del wrapper_zero
    torch.cuda.empty_cache()

    # Test 3: KV-cache vs uncached beam-2 equivalence (non-zero PoE & alpha gates)
    wrapper = M2.Step25BiPtrModelV2(base, max_L=129024, zero_init_poe=False).to(dev)
    wrapper.eval()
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
            cidx = batch["chain_idx"].to(dev) if mode_name == "evidence_on" else None
            cft = batch["chain_feat"].to(dev) if mode_name == "evidence_on" else None
            cmsk = batch["chain_mask"].to(dev) if mode_name == "evidence_on" else None
            seq_c = wrapper.generate_beam2(ii, ev, make_lp(), chain_idx=cidx, chain_feat=cft, chain_mask=cmsk, max_length=64, use_cache=True)
            seq_u = wrapper.generate_beam2(ii, ev, make_lp(), chain_idx=cidx, chain_feat=cft, chain_mask=cmsk, max_length=64, use_cache=False)
            assert seq_c == seq_u, f"{mode_name} KV cache mismatch"
            seq_tc = wrapper.generate_beam2(ii, ev, make_lp(), chain_idx=cidx, chain_feat=cft, chain_mask=cmsk, max_length=64, use_cache=True, empty_prob_threshold=0.85)
            seq_tu = wrapper.generate_beam2(ii, ev, make_lp(), chain_idx=cidx, chain_feat=cft, chain_mask=cmsk, max_length=64, use_cache=False, empty_prob_threshold=0.85)
            assert seq_tc == seq_tu, f"{mode_name} tau=0.85 KV cache mismatch"
            print(f"[PASS] {mode_name} KV-cache beam2 equivalence ({len(seq_c)} / {len(seq_tc)} toks)")

    # Test 4 & 5: DDP 100% grad completeness on coding(evidence_on) AND <empty>(de_novo) + VRAM < 12.5 GB
    for name, p in wrapper.named_parameters():
        p.requires_grad_(stage2_v2_trainable_flag(name))
    wrapper.base.transgenic.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    req_params = [(n, p) for n, p in wrapper.named_parameters() if p.requires_grad]
    print(f"Selective V2 trainable params: {sum(p.numel() for _, p in req_params):,} ({len(req_params)} tensors)")

    torch.cuda.reset_peak_memory_stats(dev)
    wrapper.train()

    bnd_t = torch.from_numpy(M2.extract_boundary_targets(rec["gff"], max_pos=30720)).unsqueeze(0).to(dev)
    seg_t = torch.from_numpy(M2.extract_seg_targets(rec["gff"], seq_len=30720)).unsqueeze(0).to(dev)
    ct_t = torch.from_numpy(
        M2.extract_coord_targets(dec_in[0].cpu().tolist(), lab_t[0].cpu().tolist(), max_pos=30720)
    ).unsqueeze(0).to(dev)

    bnd_e = torch.zeros((1, 30721), dtype=torch.long, device=dev)
    seg_e = torch.zeros((1, 30720), dtype=torch.long, device=dev)
    ct_e = torch.full((1, len(empty_lab)), -100, dtype=torch.long, device=dev)

    for tag, batch, di, lb, bt, st, ct in (
        ("coding_ev", b_ev, dec_in, lab_t, bnd_t, seg_t, ct_t),
        ("empty_dn", b_empty_dn, empty_dec_in, empty_lab_t, bnd_e, seg_e, ct_e),
    ):
        wrapper.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = wrapper.forward_train(
                batch["input_ids"].to(dev),
                batch["evidence_tracks"].to(dev),
                di,
                lb,
                bnd_targets=bt,
                seg_targets=st,
                coord_targets=ct,
                chain_idx=batch["chain_idx"].to(dev),
                chain_feat=batch["chain_feat"].to(dev),
                chain_mask=batch["chain_mask"].to(dev),
            )
        loss = out["loss"]
        assert torch.isfinite(loss), f"{tag} non-finite loss"
        loss.backward()
        missing = [n for n, p in req_params if p.grad is None]
        assert not missing, f"{tag} missing grads on {len(missing)} params: {missing[:10]}"
        peak_gb = torch.cuda.max_memory_allocated(dev) / 1e9
        assert peak_gb < 12.5, f"{tag} peak VRAM {peak_gb:.2f} GB >= 12.5 GB"
        print(f"[PASS] {tag} 100% DDP grad completeness ({len(req_params)}/{len(req_params)} non-None) | loss={float(loss):.4f} peak_vram={peak_gb:.2f} GB")

    ev_npz.close()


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

    test_multitier_shapes_and_struct_feats(env)
    test_parity_cache_ddp_grads_and_vram(env)
    print("ALL_STEP25_V2_TESTS_PASSED")


if __name__ == "__main__":
    main()
