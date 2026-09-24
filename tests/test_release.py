"""CPU tests, no dataset/checkpoint download or training required."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest
from unittest.mock import patch
import contextlib
import io
import torch
from spectral_protocol import model_args, dataset_spec
from models.create_model import create_model, MODELS
from analyze_feature_ns_eigenvalues import spectrum_metrics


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
