"""Cache integrity and numerical safety of the small additive heads."""
import unittest

import numpy as np

import train_boundary_heads as fit


def valid_arrays():
    return dict(ids=np.array([4,7]), offsets=np.array([0,3,5]), x=np.zeros((5,128), np.int16),
                logits=np.zeros((5,22),np.int16), targets=np.array(
                    [[1,5,1],[0,0,0],[0,-100,0],[0,0,0],[0,-100,0]],np.int8),
                weight=np.array([1,3,1,4,1],np.float32))


class CacheAudit(unittest.TestCase):
    def test_bfloat_nonfinite_in_segment_or_role9_or_features_fails_before_fit(self):
        a = valid_arrays()
        fit.validate(a, 4)
        for k, col, value in (("x",127,0x7f80),("logits",9,0x7f81),("logits",21,0xff80)):
            a = valid_arrays()
            a[k].view(np.uint16)[3,col] = value
            with self.assertRaises(ValueError):
                fit.validate(a,4)

    def test_mandatory_positions_have_unit_weight(self):
        for j in (0, 2):
            a = valid_arrays()
            a['weight'][1] = 1
            a['weight'][j] = 3
            with self.assertRaises(ValueError):
                fit.validate(a,4)

    def test_wrong_per_row_weight_or_terminal_count_raises(self):
        for k, val in (("weight",[1,2,1,5,1]),("offsets",[0,4,5]),("ids",[7,7])):
            a = valid_arrays()
            a[k][:] = val
            with self.assertRaises(ValueError):
                fit.validate(a,4)
        for i,j,v in ((2,1,0),(1,0,11),(0,1,-1),(3,2,3)):
            a = valid_arrays()
            a["targets"][i,j] = v
            with self.assertRaises(ValueError):
                fit.validate(a,4)


try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None,"real PyTorch needed for training")
class AdditiveHead(unittest.TestCase):
    def test_fp32_identity_bound_and_gradients(self):
        x = torch.randn(64,128)
        model = fit.make_head()
        delta = fit.correction(model, x)
        self.assertEqual(delta.dtype, torch.float32)
        self.assertEqual(torch.count_nonzero(delta).item(),0)
        opt = torch.optim.AdamW(model.parameters(),lr=.001)
        delta.sum().backward()
        opt.step()
        self.assertGreater(fit.correction(model,x).abs().sum().item(),0)
        self.assertLessEqual(fit.correction(model,x*1e5).abs().max().item(),2)

    def test_terminal_has_no_segmentation_gradient_and_short_boost_is_specific(self):
        target = torch.tensor([[1,5,1],[1,5,0],[0,0,1],[0,0,0],[0,-100,1]])
        values = torch.ones((5,22),requires_grad=True)
        loss, _, _ = fit.objective(values,torch.zeros_like(values),target,torch.ones(5))
        loss.backward()
        grad = values.grad
        self.assertEqual(torch.count_nonzero(grad[-1,11:]).item(),0)
        self.assertGreater(grad[0,1].abs().item(), grad[1,1].abs().item())
        self.assertGreater(grad[0,16].abs().item(), grad[1,16].abs().item())
        self.assertEqual(grad[2,11].item(),grad[3,11].item())
        self.assertTrue(torch.isfinite(grad).all().item())
