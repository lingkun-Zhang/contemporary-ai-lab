"""Small model contract and gradient checks; no dataset download is required."""

import unittest

import torch
from torch import nn

from cifar_lab.models import SEBlock, build_model, count_parameters, get_target_layer


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(min(2, cls.original_threads))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def test_all_models_return_finite_class_logits(self):
        for name in ("tinycnn", "resnet18", "se_resnet18"):
            with self.subTest(model=name):
                torch.manual_seed(7)
                model = build_model(name, num_classes=7).eval()
                with torch.no_grad():
                    logits = model(torch.randn(2, 3, 32, 32))
                self.assertEqual(logits.shape, (2, 7))
                self.assertTrue(torch.isfinite(logits).all())
                self.assertGreater(count_parameters(model), 0)
                self.assertFalse(model.model_config["pretrained"])

    def test_attention_gates_receive_training_gradients(self):
        torch.manual_seed(17)
        model = build_model("se_resnet18").train()
        logits = model(torch.randn(3, 3, 32, 32))
        loss = nn.CrossEntropyLoss()(logits, torch.tensor([1, 4, 8]))
        loss.backward()
        gate = model.layer1[0].se
        self.assertIsInstance(gate, SEBlock)
        for parameter in (gate.fc1.weight, gate.fc2.weight):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0.0)

    def test_target_layers_expose_spatial_maps_and_gradients(self):
        for name in ("tinycnn", "resnet18", "se_resnet18"):
            with self.subTest(model=name):
                torch.manual_seed(2)
                model = build_model(name).eval()
                captured = []

                def capture(_module, _inputs, output):
                    output.retain_grad()
                    captured.append(output)

                handle = get_target_layer(model).register_forward_hook(capture)
                try:
                    model(torch.randn(1, 3, 32, 32))[:, 0].sum().backward()
                finally:
                    handle.remove()
                self.assertEqual(len(captured), 1)
                self.assertEqual(captured[0].shape[-2:], (8, 8))
                self.assertIsNotNone(captured[0].grad)
                self.assertTrue(torch.isfinite(captured[0].grad).all())

    def test_se_only_adds_a_modest_parameter_overhead(self):
        base = count_parameters(build_model("resnet18"))
        attention = count_parameters(build_model("se_resnet18"))
        self.assertGreater(attention, base)
        self.assertLess(attention, base * 1.05)

    def test_invalid_names_and_class_counts_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown model"):
            build_model("unavailable")
        with self.assertRaises(TypeError):
            build_model(None)
        for classes in (0, 1, -1):
            with self.subTest(classes=classes), self.assertRaises(ValueError):
                build_model("tinycnn", num_classes=classes)
        with self.assertRaises(TypeError):
            build_model("tinycnn", num_classes=True)
        with self.assertRaises(TypeError):
            get_target_layer(nn.Identity())

    def test_bad_image_batches_fail_with_actionable_errors(self):
        model = build_model("tinycnn")
        for shape in ((3, 32, 32), (2, 1, 32, 32), (2, 3, 28, 28), (0, 3, 32, 32)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "32, 32"):
                model(torch.randn(*shape))
        with self.assertRaisesRegex(TypeError, "floating point"):
            model(torch.zeros(2, 3, 32, 32, dtype=torch.uint8))


if __name__ == "__main__":
    unittest.main()
