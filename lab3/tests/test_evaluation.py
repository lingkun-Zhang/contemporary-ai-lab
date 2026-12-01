"""Regression checks for metrics, artifact integrity, and Grad-CAM gradients."""

import csv
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cifar_lab.evaluation import classification_metrics, plot_training_history, save_evaluation_artifacts


@contextmanager
def test_directory():
    # Keep generated files inside this workspace; desktop hosts can restrict
    # creation of files in the operating system's redirected temporary folder.
    base = Path(__file__).resolve().parents[1] / ".cache" / "test-evaluation"
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="evaluation-", dir=base) as temporary:
        destination = Path(temporary).resolve()
        if base.resolve() not in destination.parents:
            raise RuntimeError("Temporary evaluation path escaped the workspace.")
        yield destination


class ClassificationMetricsTests(unittest.TestCase):
    def test_known_confusion_and_calibration(self):
        # Predictions [0,1,1,0], correctness [1,0,1,0], confidence always .8.
        truth = np.array([0, 0, 1, 1])
        probs = np.array([[.8, .2], [.2, .8], [.2, .8], [.8, .2]])
        result = classification_metrics(truth, probs, n_bins=5)
        self.assertEqual(result["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual(result["confusion_matrix_normalized"], [[.5, .5], [.5, .5]])
        self.assertEqual(result["accuracy"], .5)
        self.assertEqual(result["macro_f1"], .5)
        self.assertAlmostEqual(result["ece"], .3)
        self.assertAlmostEqual(result["brier"], .68)
        self.assertAlmostEqual(result["nll"], -(.5 * np.log(.8) + .5 * np.log(.2)))
        self.assertEqual(sum(b["count"] for b in result["reliability_bins"]), 4)
        self.assertEqual(result["accuracy_ci95"], classification_metrics(truth, probs)["accuracy_ci95"])
        json.dumps(result, allow_nan=False)

    def test_missing_class_is_explicit_and_finite(self):
        result = classification_metrics(np.array([0, 0]), [[.8, .1, .1], [.1, .8, .1]])
        absent = result["per_class"][2]
        self.assertIsNone(absent["accuracy"])
        self.assertIsNone(absent["precision"])
        self.assertEqual(absent["f1"], 0)
        self.assertEqual(result["confusion_matrix_normalized"][2], [0, 0, 0])
        self.assertEqual(result["balanced_accuracy"], .5)
        json.dumps(result, allow_nan=False)

    def test_per_class_accuracy_is_recall_not_precision(self):
        result = classification_metrics(np.array([0, 0, 1]), [[.9, .1], [.9, .1], [.9, .1]])
        self.assertEqual(result["per_class"][0]["accuracy"], 1)
        self.assertAlmostEqual(result["per_class"][0]["precision"], 2 / 3)

    def test_single_sample_confidence_one_and_zero_true_probability(self):
        perfect = classification_metrics(np.array([0]), [[1, 0]])
        self.assertEqual(perfect["accuracy"], 1)
        self.assertEqual(perfect["ece"], 0)
        self.assertEqual(perfect["reliability_bins"][-1]["count"], 1)
        self.assertLess(perfect["accuracy_wilson_ci95"]["lower"], 1)
        wrong = classification_metrics(np.array([1]), [[1, 0]])
        self.assertTrue(np.isfinite(wrong["nll"]))
        self.assertEqual(wrong["ece"], 1)

    def test_rejects_invalid_inputs(self):
        invalid = [([], []), ([0], [[2, -1]]), ([0], [[.2, .2]]),
                   ([0], [[np.nan, .2]]), ([2], [[.5, .5]]),
                   ([-1], [[.5, .5]]), ([0.0], [[.5, .5]]), ([0, 1], [[.5, .5]])]
        for truth, probabilities in invalid:
            with self.subTest(truth=truth, probabilities=probabilities):
                with self.assertRaises(ValueError):
                    classification_metrics(truth, probabilities)
        for bins in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                classification_metrics([0], [[.5, .5]], bins)

    def test_artifacts_preserve_all_predictions_and_example_order(self):
        truth = np.array([0, 0, 1, 1])
        probs = np.array([[.8, .2], [.2, .8], [.2, .8], [.8, .2]])
        images = np.zeros((4, 8, 8, 3), dtype=np.uint8)
        with test_directory() as temporary:
            output = Path(temporary)
            metrics = save_evaluation_artifacts(output, truth, probs, ["a", "b"],
                                                image_indices=np.array([40, 10, 30, 20]), images=images)
            saved = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["accuracy"], metrics["accuracy"])
            for filename in metrics["artifact_files"]:
                self.assertGreater((output / filename).stat().st_size, 0)
            with np.load(output / "predictions.npz", allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["y_true"], truth)
                np.testing.assert_array_equal(archive["image_indices"], [40, 10, 30, 20])
            with (output / "misclassified_examples.csv").open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([int(row["image_index"]) for row in rows], [10, 20])

    def test_training_plot_accepts_actual_csv_schema(self):
        with test_directory() as temporary:
            output = Path(temporary)
            history = output / "history.csv"
            history.write_text("epoch,train_loss,train_accuracy,val_loss,val_accuracy,lr\n"
                               "1,1.2,0.5,1.3,0.4,0.01\n2,0.8,0.7,1.0,0.6,0.005\n", encoding="utf-8")
            paths = plot_training_history(history, output)
            self.assertGreater(Path(paths["training_curves"]).stat().st_size, 0)


class GradCAMTests(unittest.TestCase):
    def test_gradcam_works_with_frozen_model_inside_inference_mode(self):
        import torch
        from torch import nn
        from cifar_lab.explain import GradCAM
        torch.manual_seed(0)
        convolution = nn.Conv2d(3, 4, 3, padding=1)
        model = nn.Sequential(convolution, nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 2))
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        with GradCAM(model, convolution) as cam:
            with torch.inference_mode():
                maps = cam(torch.randn(2, 3, 8, 8), [0, 1])
            self.assertEqual(tuple(maps.shape), (2, 8, 8))
            self.assertTrue(torch.isfinite(maps).all())
            self.assertGreaterEqual(float(maps.min()), 0)
            self.assertLessEqual(float(maps.max()), 1)
            self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        with self.assertRaises(RuntimeError):
            cam(torch.randn(1, 3, 8, 8))
        self.assertEqual(len(convolution._forward_hooks), 0)

    def test_gradcam_grid_preserves_modes_and_archives_maps(self):
        import torch
        from torch import nn
        from cifar_lab.explain import save_gradcam_grid
        torch.manual_seed(1)
        convolution = nn.Conv2d(3, 4, 3, padding=1)
        batchnorm = nn.BatchNorm2d(4)
        model = nn.Sequential(convolution, batchnorm, nn.ReLU(inplace=True),
                              nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 2))
        model.train()
        batchnorm.eval()  # Deliberately preserve mixed per-module modes.
        initial_modes = [module.training for module in model.modules()]
        initial_mean = batchnorm.running_mean.clone()
        with test_directory() as temporary:
            destination = temporary / "gradcam.png"
            paths = save_gradcam_grid(model, convolution, torch.randn(2, 3, 8, 8),
                                     np.zeros((2, 8, 8, 3), dtype=np.uint8),
                                     [0, 1], [1, 1], ["a", "b"], destination)
            self.assertGreater(destination.stat().st_size, 0)
            with np.load(paths["heatmaps"], allow_pickle=False) as archive:
                self.assertEqual(archive["true_class_cam"].shape, (2, 8, 8))
                np.testing.assert_array_equal(archive["y_true"], [0, 1])
        self.assertEqual([module.training for module in model.modules()], initial_modes)
        torch.testing.assert_close(batchnorm.running_mean, initial_mean)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        self.assertEqual(len(convolution._forward_hooks), 0)


if __name__ == "__main__":
    unittest.main()
