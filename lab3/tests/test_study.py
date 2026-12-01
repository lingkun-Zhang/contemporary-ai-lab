"""Final-test access must be impossible before a valid frozen protocol exists."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from cifar_lab.common import read_json, write_json
from cifar_lab.config import DEFAULTS
from cifar_lab.study import evaluate_manifest, freeze_runs


@contextmanager
def workspace_directory():
    base = Path(__file__).resolve().parents[1] / ".cache" / "test-study"
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="study-", dir=base) as temporary:
        destination = Path(temporary).resolve()
        if base.resolve() not in destination.parents:
            raise RuntimeError("Temporary study path escaped the workspace.")
        yield destination


def make_run(root, name="run_a", accuracy=.8, loss=.6, diagnostic=False,
             synthetic=False, status="completed", signature="b" * 64):
    directory = root / name
    directory.mkdir()
    config = {**DEFAULTS, "name": name, "model": "tinycnn", "epochs": 2, "threads": 2}
    metadata = {
        "name": name, "seed": 0, "config": config, "diagnostic": diagnostic,
        "synthetic": synthetic, "limit_train": None, "limit_val": None,
        "data_source": "official_CIFAR10_verified_md5", "status": status,
        "test_data_accessed": False, "train_samples": 45_000, "val_samples": 5_000,
        "epoch": 2, "best_epoch": 1, "best_val_accuracy": accuracy, "best_val_loss": loss,
        "split_signature": signature, "source_sha256": "a" * 64,
        "normalization_mean": [.4, .5, .6], "normalization_std": [.2, .2, .2],
        "selection_rule": "maximum validation accuracy; ties: minimum validation loss",
    }
    write_json(directory / "run.json", metadata)
    write_json(directory / "config.json", config)
    np.savez_compressed(directory / "split.npz", train_indices=np.arange(45_000),
                        val_indices=np.arange(45_000, 50_000), mean=np.array([.4, .5, .6]), std=np.array([.2, .2, .2]))
    torch.save({"model": {"weight": torch.zeros(1, 1)}, "epoch": 1,
                "val_accuracy": accuracy, "val_loss": loss, "metadata": metadata}, directory / "best.pt")
    return directory


class FreezeGateTests(unittest.TestCase):
    def test_freeze_chooses_validation_only_without_accessing_images(self):
        with workspace_directory() as root:
            first = make_run(root, "a", accuracy=.8, loss=.5)
            second = make_run(root, "b", accuracy=.8, loss=.4)
            third = make_run(root, "c", accuracy=.79, loss=.2)
            destination = root / "study.json"
            with patch("cifar_lab.study.load_arrays", side_effect=AssertionError("Data must not load")) as loader:
                manifest = freeze_runs([third, first, second], destination)
            loader.assert_not_called()
            self.assertEqual(manifest["primary_by_validation"], "b")
            self.assertEqual([entry["run_id"] for entry in manifest["runs"]], ["a", "b", "c"])
            self.assertFalse(manifest["test_data_accessed"])
            self.assertEqual(read_json(destination), manifest)
            self.assertEqual(len(manifest["runs"][0]["checkpoint_sha256"]), 64)
            with self.assertRaises(FileExistsError):
                freeze_runs([first], destination)

    def test_rejects_synthetic_diagnostic_or_incomplete_runs(self):
        with workspace_directory() as root:
            variants = [{"diagnostic": True}, {"synthetic": True}, {"status": "running"}, {"status": "stopped"}]
            for index, variant in enumerate(variants):
                with self.subTest(variant=variant):
                    directory = make_run(root, f"run_{index}", **variant)
                    with self.assertRaises(ValueError):
                        freeze_runs([directory], root / f"invalid_{index}.json")
                    self.assertFalse((root / f"invalid_{index}.json").exists())

    def test_rejects_different_splits_and_duplicate_runs(self):
        with workspace_directory() as root:
            first = make_run(root, "a")
            second = make_run(root, "b", signature="c" * 64)
            with self.assertRaises(ValueError):
                freeze_runs([first, second], root / "different.json")
            with self.assertRaises(ValueError):
                freeze_runs([first, first], root / "duplicate.json")

    def test_rejects_checkpoint_and_configuration_disagreement(self):
        with workspace_directory() as root:
            directory = make_run(root)
            config = read_json(directory / "config.json")
            config["lr"] = .03
            write_json(directory / "config.json", config)
            with self.assertRaisesRegex(ValueError, "config"):
                freeze_runs([directory], root / "invalid.json")

    def test_checkpoint_tamper_after_freeze_blocks_all_test_access(self):
        with workspace_directory() as root:
            first = make_run(root, "a")
            second = make_run(root, "b")
            manifest_path = root / "study.json"
            freeze_runs([first, second], manifest_path)
            with (second / "best.pt").open("ab") as handle:
                handle.write(b"tampered")
            # A lightweight stand-in avoids constructing an actual ResNet; the
            # first unchanged checkpoint is validated before the second fails.
            with patch("cifar_lab.study.build_model", return_value=torch.nn.Linear(1, 1, bias=False)) as builder, \
                 patch("cifar_lab.study.load_arrays", side_effect=AssertionError("Test data touched")) as loader:
                with self.assertRaisesRegex(ValueError, "changed"):
                    evaluate_manifest(manifest_path, device="cpu")
            builder.assert_called_once()  # The unchanged first model passed weight validation.
            loader.assert_not_called()

    def test_valid_frozen_protocol_reaches_only_explicit_test_opt_in(self):
        with workspace_directory() as root:
            directory = make_run(root)
            manifest_path = root / "study.json"
            freeze_runs([directory], manifest_path)
            with patch("cifar_lab.study.build_model", return_value=torch.nn.Linear(1, 1, bias=False)), \
                 patch("cifar_lab.study.load_arrays", side_effect=RuntimeError("TEST_GATE_REACHED")) as loader:
                with self.assertRaisesRegex(RuntimeError, "TEST_GATE_REACHED"):
                    evaluate_manifest(manifest_path, device="cpu")
            self.assertEqual(loader.call_count, 1)
            self.assertEqual(loader.call_args.kwargs, {"synthetic": False, "include_test": True})

    def test_manifest_edit_blocks_test_access(self):
        with workspace_directory() as root:
            directory = make_run(root)
            manifest_path = root / "study.json"
            manifest = freeze_runs([directory], manifest_path)
            manifest["primary_by_validation"] = "different"
            write_json(manifest_path, manifest)
            with patch("cifar_lab.study.load_arrays", side_effect=AssertionError("Test data touched")) as loader:
                with self.assertRaisesRegex(ValueError, "manifest content"):
                    evaluate_manifest(manifest_path, device="cpu")
            loader.assert_not_called()

    def test_pause_present_before_evaluation_blocks_all_test_access(self):
        with workspace_directory() as root:
            directory = make_run(root)
            manifest_path = root / "study.json"
            freeze_runs([directory], manifest_path)
            pause = root / "STOP"
            pause.touch()
            with patch("cifar_lab.study.load_arrays", side_effect=AssertionError("Test data touched")) as loader:
                with self.assertRaises(InterruptedError):
                    evaluate_manifest(manifest_path, device="cpu", pause_path=pause)
            loader.assert_not_called()
            self.assertFalse((directory / "evaluation").exists())

    def test_pause_arriving_during_preflight_still_blocks_test_access(self):
        with workspace_directory() as root:
            directory = make_run(root)
            manifest_path = root / "study.json"
            freeze_runs([directory], manifest_path)
            pause = root / "STOP"

            def signal_pause_while_checking_weights(_name):
                pause.touch()
                return torch.nn.Linear(1, 1, bias=False)

            with patch("cifar_lab.study.build_model", side_effect=signal_pause_while_checking_weights), \
                 patch("cifar_lab.study.load_arrays", side_effect=AssertionError("Test data touched")) as loader:
                with self.assertRaises(InterruptedError):
                    evaluate_manifest(manifest_path, device="cpu", pause_path=pause)
            loader.assert_not_called()

    def test_pause_between_models_preserves_and_reuses_completed_evaluation(self):
        # These are explicitly mocked arrays and opaque artifact placeholders;
        # no official data or actual model inference is performed by this test.
        with workspace_directory() as root:
            first = make_run(root, "a", accuracy=.8)
            second = make_run(root, "b", accuracy=.79)
            manifest_path = root / "study.json"
            freeze_runs([first, second], manifest_path)
            pause = root / "STOP"
            labels = np.arange(10_000, dtype=np.int64) % 10
            images = np.zeros((10_000, 32, 32, 3), dtype=np.uint8)
            probabilities = np.eye(10, dtype=np.float32)[labels]
            calls = 0

            def fake_save(output, targets, probs, names, image_indices=None, images=None, metadata=None):
                output.mkdir(parents=True, exist_ok=True)
                result = {"num_samples": len(targets), "accuracy": 1.0, "metadata": metadata,
                          "artifact_files": ["metrics.json", "predictions.npz"]}
                np.savez_compressed(output / "predictions.npz", y_true=targets, y_pred=probs.argmax(1),
                                    probabilities=probs, image_indices=image_indices)
                write_json(output / "metrics.json", result)
                return result

            def fake_explain(model, dataset, raw, targets, probs, positions, output, device, selection_metadata):
                nonlocal calls
                calls += 1
                write_json(output / "gradcam_selection.json", {
                    **selection_metadata, "dataset_positions": positions.tolist(),
                    "image_indices": dataset.indices[positions].tolist(),
                })
                (output / "gradcam.png").write_bytes(b"fixture-only-placeholder")
                np.savez_compressed(output / "gradcam.npz", fixture=np.zeros(1))
                if calls == 1:
                    pause.touch()

            split = {"mean": np.array([.4, .5, .6]), "std": np.array([.2, .2, .2])}
            prediction = (object(), labels, probabilities, np.arange(10_000), .01)
            with patch("cifar_lab.study.build_model", return_value=torch.nn.Linear(1, 1, bias=False)), \
                 patch("cifar_lab.study.load_arrays", return_value=(images[:1], labels[:1], images, labels)) as loader, \
                 patch("cifar_lab.study._verify_data_binding", return_value=split), \
                 patch("cifar_lab.study._predict", return_value=prediction) as predict, \
                 patch("cifar_lab.study.save_evaluation_artifacts", side_effect=fake_save), \
                 patch("cifar_lab.study._explain", side_effect=fake_explain):
                with self.assertRaises(InterruptedError):
                    evaluate_manifest(manifest_path, device="cpu", pause_path=pause)
                self.assertTrue((first / "evaluation" / "test" / "evaluation_complete.json").is_file())
                self.assertFalse((second / "evaluation" / "test").exists())
                self.assertEqual(predict.call_count, 1)
                first_metric_bytes = (first / "evaluation" / "test" / "metrics.json").read_bytes()
                pause.unlink()
                summary = evaluate_manifest(manifest_path, device="cpu", pause_path=pause)
            self.assertEqual(predict.call_count, 2, "Resumption should infer only the remaining model")
            self.assertEqual(loader.call_count, 2)
            self.assertEqual(calls, 2)
            self.assertEqual((first / "evaluation" / "test" / "metrics.json").read_bytes(), first_metric_bytes)
            self.assertEqual([row["reused_saved_evaluation"] for row in summary["results"]], [True, False])


if __name__ == "__main__":
    unittest.main()
