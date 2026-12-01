"""CPU-only integration checks for artifacts and exact epoch-boundary resume.

The generated images are diagnostic patterns, not official CIFAR measurements.
These tests explicitly hide CUDA so a concurrent research run keeps its GPU.
"""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from cifar_lab import data, trainer
from cifar_lab.config import DEFAULTS


TEST_TEMP_ROOT = Path(__file__).resolve().parents[1] / "tmp" / "test-trainer"


class TrainerIntegrationTests(unittest.TestCase):
    def setUp(self):
        TEST_TEMP_ROOT.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT)
        self.root = Path(self.temporary.name)
        self.output_root = self.root / "runs"
        self.config = {
            **DEFAULTS,
            "name": "trainer_integration",
            "model": "tinycnn",
            "epochs": 2,
            "batch_size": 20,
            "lr": 0.01,
            "workers": 0,
            "threads": 2,
            "amp": False,
            "augment": True,
            "cutout_length": 8,
            "deterministic": True,
            "data_root": str(self.root / "data"),
            "output_root": str(self.output_root),
        }
        self.original_threads = torch.get_num_threads()
        self.cuda_hidden = mock.patch.object(torch.cuda, "is_available", return_value=False)
        self.cuda_hidden.start()
        self.no_plot = mock.patch("cifar_lab.evaluation.plot_training_history")
        self.plot = self.no_plot.start()
        real_load_arrays = data.load_arrays
        self.load_calls = []

        def training_data_guard(*args, **kwargs):
            self.assertFalse(kwargs.get("include_test", False), "Training tried to request test data.")
            result = real_load_arrays(*args, **kwargs)
            self.assertIsNone(result[2], "Training received held-out test images.")
            self.assertIsNone(result[3], "Training received held-out test labels.")
            self.load_calls.append(kwargs.copy())
            return result

        self.data_guard = mock.patch.object(trainer, "load_arrays", side_effect=training_data_guard)
        self.data_guard.start()

    def tearDown(self):
        self.data_guard.stop()
        self.no_plot.stop()
        self.cuda_hidden.stop()
        torch.set_num_threads(self.original_threads)
        target = self.root.resolve()
        if not target.is_relative_to(TEST_TEMP_ROOT.resolve()) or target == TEST_TEMP_ROOT.resolve():
            raise RuntimeError("Refusing recursive cleanup outside the dedicated trainer test directory.")
        self.temporary.cleanup()

    def train(self, run_name=None, config=None, seed=11, resume=None):
        return trainer.train(
            self.config if config is None else config,
            seed=seed,
            run_name=run_name,
            device="cpu",
            synthetic=True,
            limit_train=40,
            limit_val=20,
            resume=resume,
        )

    @staticmethod
    def read_history(directory):
        with (directory / "history.csv").open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    @staticmethod
    def read_metadata(directory):
        return json.loads((directory / "run.json").read_text(encoding="utf-8"))

    @staticmethod
    def load_last(directory):
        return torch.load(directory / "last.pt", map_location="cpu", weights_only=False)

    def test_training_writes_complete_artifacts_without_loading_test_data(self):
        directory = self.train("artifact_check")
        for filename in ("best.pt", "last.pt", "history.csv", "run.json", "config.json", "environment.json", "split.npz", "console.log"):
            with self.subTest(filename=filename):
                self.assertTrue((directory / filename).is_file())
        self.assertTrue((directory / "code_snapshot" / "trainer.py").is_file())
        rows = self.read_history(directory)
        self.assertEqual([int(row["epoch"]) for row in rows], [1, 2])
        self.assertEqual(sum(int(row["optimizer_steps"]) for row in rows), 4)
        self.assertTrue(all(int(row["skipped_amp_steps"]) == 0 for row in rows))
        metadata = self.read_metadata(directory)
        self.assertEqual(metadata["status"], "completed")
        self.assertEqual((metadata["train_samples"], metadata["val_samples"]), (40, 20))
        self.assertFalse(metadata["test_data_accessed"])
        self.assertTrue(metadata["diagnostic"])
        self.assertEqual(metadata["data_source"], "SYNTHETIC_DIAGNOSTIC_NOT_CIFAR")
        self.assertTrue(self.load_calls)
        self.assertTrue(all(call["synthetic"] for call in self.load_calls))
        self.assertEqual(self.load_last(directory)["epoch"], 2)
        self.plot.assert_called_once_with(directory / "history.csv", directory)

    def test_stop_and_resume_matches_uninterrupted_training_tensor_for_tensor(self):
        uninterrupted = self.train("uninterrupted")
        expected = self.load_last(uninterrupted)
        resumed_directory = self.output_root / "resumed"
        real_epoch = trainer._epoch
        calls = 0

        def stop_after_first_validation(*args, **kwargs):
            nonlocal calls
            result = real_epoch(*args, **kwargs)
            calls += 1
            if calls == 2:
                (resumed_directory / "STOP").write_text("integration test: stop after epoch 1\n", encoding="utf-8")
            return result

        with mock.patch.object(trainer, "_epoch", side_effect=stop_after_first_validation):
            self.train("resumed")
        self.assertEqual(self.read_metadata(resumed_directory)["status"], "stopped")
        self.assertEqual(self.load_last(resumed_directory)["epoch"], 1)
        self.assertEqual([int(row["epoch"]) for row in self.read_history(resumed_directory)], [1])
        (resumed_directory / "STOP").unlink()
        self.train(resume=resumed_directory / "last.pt")
        actual = self.load_last(resumed_directory)
        self.assertEqual(expected["model"].keys(), actual["model"].keys())
        for name in expected["model"]:
            with self.subTest(parameter=name):
                torch.testing.assert_close(expected["model"][name], actual["model"][name], rtol=0, atol=0)
        uninterrupted_rows = self.read_history(uninterrupted)
        resumed_rows = self.read_history(resumed_directory)
        self.assertEqual([int(row["epoch"]) for row in resumed_rows], [1, 2])
        for left, right in zip(uninterrupted_rows, resumed_rows):
            for key in trainer.HISTORY_FIELDS:
                if key != "seconds":
                    with self.subTest(epoch=left["epoch"], metric=key):
                        self.assertEqual(left[key], right[key])
        before = self.read_metadata(resumed_directory)
        self.assertEqual(before["status"], "completed")
        # A completed last.pt is a valid no-op resume; it must retain best fields.
        self.train(resume=resumed_directory / "last.pt")
        after = self.read_metadata(resumed_directory)
        for key in ("best_epoch", "best_val_accuracy", "best_val_loss", "epoch", "started_utc"):
            with self.subTest(metadata=key):
                self.assertEqual(before[key], after[key])
        self.assertEqual(after["status"], "completed")
        self.assertEqual([int(row["epoch"]) for row in self.read_history(resumed_directory)], [1, 2])

    def test_resume_mismatches_leave_original_run_metadata_unchanged(self):
        directory = self.train("resume_guard")
        original = (directory / "run.json").read_bytes()
        checkpoint = directory / "last.pt"
        with self.assertRaisesRegex(ValueError, "Resume mismatch for config"):
            self.train(config={**self.config, "lr": 0.02}, resume=checkpoint)
        self.assertEqual((directory / "run.json").read_bytes(), original)
        with self.assertRaisesRegex(ValueError, "Resume mismatch for seed"):
            self.train(seed=12, resume=checkpoint)
        self.assertEqual((directory / "run.json").read_bytes(), original)
        self.assertTrue((directory / "resume_error.json").is_file())
        self.assertEqual([int(row["epoch"]) for row in self.read_history(directory)], [1, 2])


if __name__ == "__main__":
    unittest.main()
