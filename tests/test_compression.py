"""Numerical and integration checks; synthetic data, no dataset download."""
import copy
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from torch.nn import functional as F
import compression_lab as lab
from src import training

torch.set_num_threads(2)


class CompressionChecks(unittest.TestCase):
    def setUp(self):
        lab.seed_all(11)

    def test_architectures(self):
        expected = {"teacher": (16, 512), "student": (8, 256)}
        for arch, (blocks, features) in expected.items():
            m = lab.CIFARResNet(arch).eval()
            self.assertEqual(len([b for b in m.modules() if isinstance(b, lab.BasicBlock)]), blocks)
            self.assertEqual(m.fc.in_features, features)
            with torch.no_grad():
                self.assertEqual(tuple(m(torch.randn(2, 3, 32, 32)).shape), (2, 100))

    def test_pruning_masks_rounding_and_export(self):
        m = lab.CIFARResNet("student")
        opt = torch.optim.SGD(m.parameters(), lr=.01, momentum=.9, weight_decay=5e-4)
        previous = {}
        for k in range(1, 6):
            target = 1 - (1 - .9) ** (k / 5)
            lab.prune_to(m, target)
            lab.check_masks(m, previous, unchanged=False)
            previous = lab.mask_snapshot(m)
        for _ in range(2):
            opt.zero_grad()
            F.cross_entropy(m(torch.randn(2, 3, 32, 32)), torch.tensor([1, 2])).backward()
            opt.step()
            lab.check_masks(m, previous)
        m.eval()
        x = torch.randn(2, 3, 32, 32)
        exported = lab.export_copy(m)
        with torch.no_grad():
            torch.testing.assert_close(m(x), exported(x))
        self.assertFalse(any("mask" in k or "orig" in k for k in exported.state_dict()))
        restored = lab.restore_model(lab.model_payload(m)).eval()
        with torch.no_grad():
            torch.testing.assert_close(m(x), restored(x))

    def test_structured_surgery_shapes_and_macs(self):
        m = lab.CIFARResNet("student")
        before = sum(p.numel() for p in m.parameters())
        mac_before, _ = lab.count_macs(m)
        lab.prune_channels(m, .5)  # Internal block equivalence assertions run here.
        self.assertLess(sum(p.numel() for p in m.parameters()), before)
        mac_after, _ = lab.count_macs(m)
        self.assertLess(mac_after, mac_before)
        m.train()
        m(torch.randn(2, 3, 32, 32)).sum().backward()
        restored = lab.restore_model(lab.model_payload(m)).eval()
        m.eval()
        x = torch.randn(2, 3, 32, 32)
        with torch.no_grad():
            torch.testing.assert_close(m(x), restored(x))

    def test_resume_pruning_ranks_restored_weights_before_forward(self):
        original = lab.CIFARResNet("student")
        lab.prune_to(original, .5)
        restored = lab.restore_model(lab.model_payload(original))
        lab.prune_to(original, .9)
        lab.prune_to(restored, .9)
        a, b = lab.mask_snapshot(original), lab.mask_snapshot(restored)
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))

    def test_kd_direction_scaling_and_teacher(self):
        s = torch.randn(3, 100, requires_grad=True)
        t = torch.randn(3, 100, requires_grad=True)
        y = torch.tensor([1, 2, 3])
        torch.testing.assert_close(lab.kd_loss(s, t, y, 4, 0), F.cross_entropy(s, y))
        self.assertLess(abs(lab.kd_loss(s, s, y, 4, 1).item()), 1e-5)
        loss = lab.kd_loss(s, t, y, 4, 1)
        loss.backward()
        expected = 4 * (F.softmax(s.detach() / 4, 1) - F.softmax(t.detach() / 4, 1)) / 3
        torch.testing.assert_close(s.grad, expected, rtol=1e-4, atol=1e-7)
        self.assertIsNone(t.grad)
        teacher = lab.CIFARResNet("student").eval().requires_grad_(False)
        state = copy.deepcopy(teacher.state_dict())
        with torch.no_grad():
            teacher(torch.randn(2, 3, 32, 32))
        self.assertTrue(all(torch.equal(v, state[n]) for n, v in teacher.state_dict().items()))

    def test_matrix_selection_and_pareto(self):
        self.assertEqual(len(lab.experiment_specs()), 34)
        self.assertEqual(sum(s["family"] == "kd" for s in lab.experiment_specs().values()), 12)
        self.assertEqual(lab.pareto_mask([80, 80, 79, 81], [2, 3, 4, 5]).tolist(), [True, False, False, True])

    def test_epoch_resume_and_iterative_final_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = lab.Config(mode="smoke", output=str(Path(temp) / "smoke_runs"), batch_size=4,
                             dense_epochs=1, recovery_epochs=5, warmup_epochs=0, device="cpu")
            data = lab.Data(cfg)
            spec = dict(id="integration", family="iterative", arch="student", sparsity=.9)
            model = lab.CIFARResNet("student")
            directory = cfg.root / "integration"
            recovered, metrics = lab.fit(model, data, cfg, directory, spec, 5, .01, iterative_target=.9)
            layers = lab.layer_sparsity(recovered)
            total = sum(r["eligible"] for r in layers)
            self.assertEqual(sum(r["eligible"] - r["nonzero"] for r in layers), round(.9 * total))
            before = lab.file_hash(directory / "last.pt")
            resumed, _ = lab.fit(lab.CIFARResNet("student"), data, cfg, directory, spec, 5, .01, iterative_target=.9)
            self.assertEqual(before, lab.file_hash(directory / "last.pt"))
            self.assertEqual(metrics["training_gpu_hours"], None)
            saved = torch.load(directory / "best.pt", weights_only=False)
            self.assertEqual(saved["epoch"], 4)  # Only final-mask checkpoints eligible.

    def test_interrupted_iterative_resume_matches_uninterrupted(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = lab.Config(mode="smoke", output=str(Path(temp) / "smoke_runs"), batch_size=4,
                             dense_epochs=1, recovery_epochs=5, warmup_epochs=0, device="cpu")
            data = lab.Data(cfg)
            initial = lab.model_payload(lab.CIFARResNet("student"))
            spec = dict(id="resume", family="iterative", arch="student", sparsity=.9)
            complete, _ = lab.fit(lab.restore_model(initial), data, cfg, cfg.root / "complete", spec, 5, .01, iterative_target=.9)
            original_save = training.torch_save
            def interrupt_after_epoch(path, payload):
                original_save(path, payload)
                if Path(path).name == "last.pt" and payload["epoch"] == 1:
                    raise InterruptedError("Simulated interruption after committed epoch")
            with patch.object(training, "torch_save", side_effect=interrupt_after_epoch):
                with self.assertRaises(InterruptedError):
                    lab.fit(lab.restore_model(initial), data, cfg, cfg.root / "interrupted", spec, 5, .01, iterative_target=.9)
            resumed, _ = lab.fit(lab.restore_model(initial), data, cfg, cfg.root / "interrupted", spec, 5, .01, iterative_target=.9)
            for name, value in complete.state_dict().items():
                torch.testing.assert_close(value, resumed.state_dict()[name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
