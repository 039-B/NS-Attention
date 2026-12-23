"""CPU tests, no dataset/checkpoint download or training required."""
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'imagenet')]
os.environ.setdefault('TORCHDYNAMO_DISABLE', '1')  # run JiT blocks without compiling
import unittest
from unittest.mock import patch
import contextlib
import io
import torch
from spectral_protocol import model_args, dataset_spec
from models.create_model import create_model, MODELS
from analyze_feature_ns_eigenvalues import spectrum_metrics
from model_jit import JiT
from ns_attention import ns_attention
from models.swin_ns import NSWindowAttention, _newton_schulz_step, feature_axis_ns


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(4)

    def test_models(self):
        for name in MODELS:
            for classes in (10, 100):
                model = create_model(32, classes, model_args(name)).eval()
                with torch.inference_mode():
                    output = model(torch.randn(2, 3, 32, 32))
                self.assertEqual(output.shape, (2, classes))
                self.assertTrue(torch.isfinite(output).all())

    def test_k1_matches_general_operator_with_one_iteration(self):
        a = create_model(32, 100, model_args('vit_ns')).eval()
        b = create_model(32, 100, model_args('vit_ns_k2')).eval()
        b.load_state_dict(a.state_dict(), strict=True)
        for layer in b.transformer.layers:
            layer[0].fn.num_iters = 1
        x = torch.randn(2, 3, 32, 32)
        with torch.inference_mode():
            self.assertTrue(torch.equal(a(x), b(x)))

    def test_small_gram_matches_original_step_and_gradient(self):
        torch.manual_seed(0)
        for shape in ((5, 3, 32, 16), (4, 16, 65), (2, 16, 16)):
            x = torch.randn(*shape, dtype=torch.float64, requires_grad=True)
            y = x.detach().clone().requires_grad_(True)
            out_a = _newton_schulz_step(x)
            out_b = _newton_schulz_step(y, small_gram=True)
            self.assertTrue(torch.allclose(out_a, out_b, atol=1e-12), shape)
            w = torch.randn(*shape, dtype=torch.float64)
            ga, = torch.autograd.grad((out_a * w).sum(), x)
            gb, = torch.autograd.grad((out_b * w).sum(), y)
            self.assertTrue(torch.allclose(ga, gb, atol=1e-10), shape)

    def test_swin_uses_small_gram_by_default(self):
        torch.manual_seed(0)
        model = create_model(32, 100, model_args('swin_ns')).eval()
        attns = [m for m in model.modules() if isinstance(m, NSWindowAttention)]
        self.assertEqual(len(attns), 12)
        self.assertEqual({m.ns_small_gram for m in attns}, {True})
        images = torch.randn(2, 3, 32, 32)
        with torch.inference_mode():
            small = model(images)
            for m in attns:
                m.ns_small_gram = False
            original = model(images)
        self.assertTrue(torch.allclose(original, small, atol=1e-4))

    def test_imagenet_operator_matches_release_operator(self):
        torch.manual_seed(0)
        for shape in ((2, 12, 64, 64), (2, 12, 65, 16), (2, 4, 16, 64)):
            x = torch.randn(shape)
            self.assertLess((ns_attention(x) - feature_axis_ns(x)).abs().max().item(), 1e-5)
        for dtype in (torch.bfloat16, torch.float16):
            y = ns_attention(torch.randn(2, 12, 64, 64).to(dtype))
            self.assertEqual(y.dtype, dtype)
            self.assertTrue(torch.isfinite(y).all())

    def test_imagenet_model(self):
        kwargs = dict(input_size=64, hidden_size=64, depth=2, num_heads=4, num_classes=10)
        torch.manual_seed(0)
        standard, ns = JiT(**kwargs), JiT(ns=True, **kwargs)
        ns.load_state_dict(standard.state_dict(), strict=True)
        x = torch.randn(2, 3, 64, 64)
        outputs = [model(x) for model in (standard, ns)]
        self.assertFalse(torch.allclose(*outputs))
        for model, output in zip((standard, ns), outputs):
            self.assertEqual(output.shape, (2, 10))
            output.square().mean().backward()
            for name, p in model.named_parameters():
                if p.requires_grad:
                    self.assertTrue(p.grad is not None and torch.isfinite(p.grad).all(), name)

    def test_spectrum_definition(self):
        canonical = torch.eye(4).reshape(1, 1, 4, 4)
        _, p, metrics = spectrum_metrics(canonical, 1e-6)
        self.assertTrue(torch.equal(p, torch.full_like(p, .25)))
        self.assertAlmostEqual(metrics['effective_rank'].item(), 4.)
        self.assertEqual(metrics['normalized_std'].item(), 0.)
        self.assertEqual(dataset_spec('CIFAR100').classes, 100)

    def test_public_scope(self):
        import main
        import evaluate
        allowed = {'vit', 'vit_ns',
                   'vit_ns_k2', 'swin', 'swin_ns'}
        self.assertEqual(set(MODELS), allowed)
        parser = main.init_parser()
        self.assertEqual(set(next(a.choices for a in parser._actions if a.dest == 'model')), allowed)
        self.assertEqual(set(evaluate.DATASETS), {'CIFAR10', 'CIFAR100'})
        for option in ('--is_SPT', '--is_LSA', '--channel', '--depth', '--disable-cos'):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args([option])

    def test_training_backwards(self):
        for name in MODELS:
            model = create_model(32, 10, model_args(name)).train()
            x = torch.randn(2, 3, 32, 32, requires_grad=True)
            model(x).square().mean().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                                for p in model.parameters()))


if __name__ == '__main__':
    unittest.main()
