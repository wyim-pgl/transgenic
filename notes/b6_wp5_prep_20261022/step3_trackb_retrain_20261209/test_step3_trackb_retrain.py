"""CPU unit tests for Step 3 Track B dense-head retraining losses, unfreezing, checkpointing, and wrapper."""
from __future__ import annotations

import collections
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import trackb_retrain_loss as TR  # noqa: E402
import train_step3_trackb_ddp as TB  # noqa: E402


class _TinyBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.tanh(self.proj(x))


class _TinyHyenaBackbone(nn.Module):
    def __init__(self, dim: int, n_layers: int = 6):
        super().__init__()
        self.layers = nn.ModuleList([_TinyBlock(dim) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(dim)
        self.gradient_checkpointing = False
        self._gradient_checkpointing_func = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            if self.gradient_checkpointing and self.training and self._gradient_checkpointing_func is not None:
                x = self._gradient_checkpointing_func(layer.__call__, x)
            else:
                x = layer(x)
        return self.ln_f(x)


class _StubCore(nn.Module):
    """Minimal Track-B compatible model exercising Hyena, evidence_proj, and dense seg/bnd heads."""

    def __init__(self, dim: int = 8, n_layers: int = 12, ev_ch: int = 4):
        super().__init__()
        self.vocab_size = 32
        self.base = nn.Module()
        self.base.transgenic = nn.Module()
        enc = nn.Module()
        enc.hyena = nn.Module()
        enc.hyena.backbone = _TinyHyenaBackbone(dim=dim, n_layers=n_layers)
        enc.evidence_proj = nn.Linear(ev_ch, dim)
        self.base.transgenic.encoder = enc
        self.base.transgenic.decoder = nn.Module()
        self.base.lm_head = nn.Linear(dim, self.vocab_size)
        self.base.register_parameter("final_logits_bias", nn.Parameter(torch.zeros(1, self.vocab_size)))

        self.adapter = nn.Module()
        self.adapter.role_head = nn.Linear(dim, 11)
        self.adapter.seg_head = nn.Linear(dim, 11)
        self.w_poe = torch.zeros(1)

    def encode_features(self, input_ids, evidence_tracks, **_kwargs):
        B, L = input_ids.shape
        x = input_ids.unsqueeze(-1).float().expand(B, L, 8) * 0.05
        h = self.base.transgenic.encoder.hyena.backbone(x)
        h = h + self.base.transgenic.encoder.evidence_proj(evidence_tracks)
        seg_logits = self.adapter.seg_head(h)
        h_pad = torch.cat([h, h[:, -1:, :]], dim=1)
        bnd_logits = self.adapter.role_head(h_pad)
        return {
            "m_enriched": h,
            "f_1bp": h,
            "bnd_logits": bnd_logits,
            "seg_logits": seg_logits,
            "k_bin": h,
            "k_fine": h,
            "struct_feats": h,
        }


class TestStep3TrackBRetrain(unittest.TestCase):
    def test_focal_ohem_ignores_padding_and_targets_hard_bg_fps(self):
        # Empty/ignored targets return exact 0
        logits = torch.zeros((2, 6, 11), dtype=torch.float32)
        tgt_ign = torch.full((2, 6), -100, dtype=torch.long)
        w = torch.tensor(TR.BASE_BND_WEIGHTS, dtype=torch.float32)
        self.assertEqual(float(TR.focal_ohem_cross_entropy(logits, tgt_ign, w).item()), 0.0)

        # Position 0 is an easy BG; position 1 is a hard false-positive BG (high logit on role 1); position 2 is role 1
        lg = torch.full((1, 4, 11), -5.0, dtype=torch.float32, requires_grad=True)
        with torch.no_grad():
            lg[0, 0, 0] = 5.0
            lg[0, 1, 0] = -2.0
            lg[0, 1, 1] = 4.0  # hard false alarm on BG position!
            lg[0, 2, 1] = 0.0
            lg[0, 2, 0] = 0.0
        tgt = torch.tensor([[0, 0, 1, -100]], dtype=torch.long)

        l_no_ohem = TR.focal_ohem_cross_entropy(lg, tgt, w, focal_gamma=1.5, bg_ohem_topk=0, bg_ohem_mult=1.0)
        l_ohem = TR.focal_ohem_cross_entropy(lg, tgt, w, focal_gamma=1.5, bg_ohem_topk=1, bg_ohem_mult=6.0)
        self.assertGreater(float(l_ohem.item()), float(l_no_ohem.item()))
        self.assertTrue(torch.isfinite(l_ohem))

        g_no = torch.autograd.grad(l_no_ohem, lg, retain_graph=True)[0]
        g_yes = torch.autograd.grad(l_ohem, lg)[0]
        # Hard BG position 1 gets stronger gradient amplification than easy BG position 0 under OHEM.
        self.assertGreater(float(g_yes[0, 1].abs().sum() / max(1e-8, g_no[0, 1].abs().sum())), 1.5)
        self.assertLess(float(g_yes[0, 0].abs().sum()), float(g_no[0, 0].abs().sum()) + 1e-6)

    def test_trainable_flag_covers_evidence_proj_80gb_and_48gb_modes(self):
        # 80GB default: Hyena 4..11 + ln_f + evidence_proj + dense heads trainable; 0..3 & lm_head frozen
        for i in range(4):
            self.assertFalse(TR.trackb_trainable_flag(f"base.transgenic.encoder.hyena.backbone.layers.{i}.proj.weight"))
        for i in range(4, 12):
            self.assertTrue(TR.trackb_trainable_flag(f"base.transgenic.encoder.hyena.backbone.layers.{i}.proj.weight"))
        self.assertTrue(TR.trackb_trainable_flag("base.transgenic.encoder.hyena.backbone.ln_f.weight"))
        self.assertTrue(TR.trackb_trainable_flag("base.transgenic.encoder.evidence_proj.weight"))
        self.assertTrue(TR.trackb_trainable_flag("adapter.seg_head.weight"))
        self.assertFalse(TR.trackb_trainable_flag("base.lm_head.weight"))
        self.assertFalse(TR.trackb_trainable_flag("base.transgenic.decoder.layers.2.self_attn.q_proj.weight"))
        self.assertTrue(TR.trackb_trainable_flag("base.transgenic.decoder.layers.5.encoder_attn.k_proj.weight"))
        self.assertTrue(TR.trackb_trainable_flag("base.transgenic.decoder.layers.9.fc1.weight"))

        # 48GB fallback (--freeze-hyena-to-2 -> hyena_unfreeze_from=10): 0..9 frozen, 10..11 + evidence_proj trainable
        self.assertFalse(TR.trackb_trainable_flag("base.transgenic.encoder.hyena.backbone.layers.9.proj.weight", hyena_unfreeze_from=10))
        self.assertTrue(TR.trackb_trainable_flag("base.transgenic.encoder.hyena.backbone.layers.10.proj.weight", hyena_unfreeze_from=10))
        self.assertTrue(TR.trackb_trainable_flag("base.transgenic.encoder.evidence_proj.bias", hyena_unfreeze_from=10))
        self.assertFalse(TR.trackb_trainable_flag("base.transgenic.encoder.evidence_proj.weight", unfreeze_evidence_proj=False))

        args_48 = TB.parse_args(["--freeze-hyena-to-2"])
        self.assertEqual(args_48.hyena_unfreeze_from, 10)

    def test_selective_hyena_grad_ckpt_matches_uncheckpointed_grads_and_skips_frozen(self):
        torch.manual_seed(7)
        bb_ref = _TinyHyenaBackbone(dim=6, n_layers=6)
        bb_ck = _TinyHyenaBackbone(dim=6, n_layers=6)
        bb_ck.load_state_dict(bb_ref.state_dict())

        for bb in (bb_ref, bb_ck):
            for idx, blk in enumerate(bb.layers):
                for p in blk.parameters():
                    p.requires_grad_(idx >= 2)

        wrapper_stub = nn.Module()
        wrapper_stub.base = nn.Module()
        wrapper_stub.base.transgenic = nn.Module()
        wrapper_stub.base.transgenic.encoder = nn.Module()
        wrapper_stub.base.transgenic.encoder.hyena = nn.Module()
        wrapper_stub.base.transgenic.encoder.hyena.backbone = bb_ck

        ckpt_flags = []
        n_tr = TR.enable_hyena_selective_grad_ckpt(wrapper_stub)
        self.assertEqual(n_tr, 4)
        real_ckpt = TR.ckpt_utils.checkpoint

        def _spy_ckpt(fn, *args, **kwargs):
            ckpt_flags.append(fn.__self__)
            return real_ckpt(fn, *args, **kwargs)

        x = torch.randn(2, 12, 6)
        bb_ref.train()
        bb_ck.train()
        out_ref = bb_ref(x)
        with mock.patch.object(TR.ckpt_utils, "checkpoint", side_effect=_spy_ckpt):
            out_ck = bb_ck(x)
        self.assertTrue(torch.allclose(out_ref, out_ck, atol=1e-6))

        out_ref.sum().backward()
        out_ck.sum().backward()
        # Only trainable layers 2..5 invoke torch.utils.checkpoint; frozen layers 0..1 bypass it completely.
        self.assertEqual(ckpt_flags, [bb_ck.layers[i] for i in range(2, 6)])
        for idx in range(6):
            for p_r, p_c in zip(bb_ref.layers[idx].parameters(), bb_ck.layers[idx].parameters()):
                if idx < 2:
                    self.assertIsNone(p_r.grad)
                    self.assertIsNone(p_c.grad)
                else:
                    self.assertTrue(torch.allclose(p_r.grad, p_c.grad, atol=1e-6))

    def test_weighted_epoch_order_2x_129k_and_divisibility(self):
        rns = [1, 2, 3, 4, 5, 6]
        len_map = {1: 30720, 2: 30720, 3: 61440, 4: 61440, 5: 129024, 6: 129024}
        o0 = TR.build_weighted_epoch_order(rns, len_map, epoch=0, world_size=4, grad_accum=3)
        o1 = TR.build_weighted_epoch_order(rns, len_map, epoch=1, world_size=4, grad_accum=3)
        self.assertEqual(len(o0) % 12, 0)
        self.assertNotEqual(o0, o1)
        # Base weighted length is 1+1+1+1+2+2 = 8 -> padded to multiple of 12 (=12)
        self.assertEqual(len(o0), 12)
        # Exact unpadded test (world=4, accum=2 -> unit=8 divides 8 exactly)
        o_exact = TR.build_weighted_epoch_order(rns, len_map, epoch=0, world_size=4, grad_accum=2)
        cnt = collections.Counter(o_exact)
        self.assertEqual(cnt[1], 1)
        self.assertEqual(cnt[3], 1)
        self.assertEqual(cnt[5], 2)
        self.assertEqual(cnt[6], 2)

    def test_wrapper_optimizer_grad_flow_to_evidence_proj_and_dense_heads(self):
        core = _StubCore(dim=8, n_layers=12, ev_ch=4)
        loss_cfg = TR.TrackBLossConfig(gsf_loss_weight=0.0, ptr_loss_weight=0.0)
        opt, n_ckpt = TB.build_trackb_optimizer(core, hyena_unfreeze_from=4, unfreeze_evidence_proj=True)
        self.assertEqual(n_ckpt, 8)
        roles = {g["role"] for g in opt.param_groups}
        self.assertTrue({"hy_d", "hy_nd", "ev_d", "ev_nd", "hd_d", "hd_nd"}.issubset(roles))

        wrapper = TB.TrackBRetrainWrapper(core, loss_cfg)
        wrapper.train()
        opt.zero_grad()
        B, L = 1, 24
        ii = torch.randint(1, 5, (B, L))
        ev = torch.randn(B, L, 4)
        di = torch.ones((B, 4), dtype=torch.long)
        lb = torch.ones((B, 4), dtype=torch.long)
        bnd_t = torch.zeros((B, L + 1), dtype=torch.long)
        bnd_t[0, 3] = 1
        bnd_t[0, 18] = 2
        seg_t = torch.zeros((B, L), dtype=torch.long)
        seg_t[0, 3:18] = 5

        out = wrapper(ii, ev, di, lb, bnd_targets=bnd_t, seg_targets=seg_t)
        out["loss"].backward()
        opt.step()

        self.assertIsNone(core.base.transgenic.encoder.hyena.backbone.layers[2].proj.weight.grad)
        self.assertIsNotNone(core.base.transgenic.encoder.hyena.backbone.layers[4].proj.weight.grad)
        self.assertIsNotNone(core.base.transgenic.encoder.evidence_proj.weight.grad)
        self.assertGreater(float(core.base.transgenic.encoder.evidence_proj.weight.grad.abs().sum()), 0.0)
        self.assertIsNotNone(core.adapter.seg_head.weight.grad)
        self.assertIsNotNone(core.adapter.role_head.weight.grad)

        with tempfile.TemporaryDirectory() as td:
            ck_p = Path(td) / "trackb_test.pt"
            TB.save_trackb_ckpt(
                ck_p, core, opt, epoch=1, step_in_epoch=3, global_step=10,
                best_score=0.5, history=[], loss_cfg=loss_cfg, train_args={"epochs": 2}, save_full_state=True,
            )
            saved = torch.load(ck_p, map_location="cpu")
            self.assertFalse(any(k.startswith("core.") for k in saved["model"]))
            self.assertIn("base.transgenic.encoder.evidence_proj.weight", saved["model"])
            missing, unexp = core.load_state_dict(saved["model"], strict=False)
            self.assertEqual(unexp, [])

    def test_compute_trackb_val_score_prefers_sharper_dense_heads(self):
        blurry = {"bnd_role_f1_cal": 0.72, "seg_cds_f1": 0.78, "ptr_p0_acc_0bp": 0.85, "novel_fe1": 0.82, "seg_loss": 0.28, "gsf_loss": 0.25}
        sharp = {"bnd_role_f1_cal": 0.80, "seg_cds_f1": 0.86, "ptr_p0_acc_0bp": 0.84, "novel_fe1": 0.81, "seg_loss": 0.16, "gsf_loss": 0.27}
        self.assertGreater(TR.compute_trackb_val_score(sharp, sharp), TR.compute_trackb_val_score(blurry, blurry))


if __name__ == "__main__":
    unittest.main()
