"""Leakage, integrity, augmentation, and configuration contract checks."""

import io
import json
import pickle
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from cifar_lab import data
from cifar_lab.common import seed_everything
from cifar_lab.config import load_config

TEST_TEMP_ROOT = Path(__file__).resolve().parents[1] / "tmp" / "test-data"


def make_temporary_directory():
    # Some managed Windows runtimes expose a TEMP that a child cannot write.
    TEST_TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT)


def clean_temporary_directory(temporary):
    # Validate the final target before tempfile's recursive cleanup on Windows.
    target = Path(temporary.name).resolve()
    if not target.is_relative_to(TEST_TEMP_ROOT.resolve()) or target == TEST_TEMP_ROOT.resolve():
        raise RuntimeError("Refusing cleanup outside the dedicated test directory.")
    temporary.cleanup()


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = make_temporary_directory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        clean_temporary_directory(self.temporary)

    def synthetic(self):
        return data.load_arrays(self.root, synthetic=True)

    def test_stratified_split_is_disjoint_complete_and_balanced(self):
        labels = np.repeat(np.arange(10), 20)
        train, val = data.stratified_split(labels, val_size=50, seed=0)
        self.assertEqual((len(train), len(val)), (150, 50))
        self.assertEqual(len(np.intersect1d(train, val)), 0)
        np.testing.assert_array_equal(np.sort(np.concatenate([train, val])), np.arange(200))
        np.testing.assert_array_equal(np.bincount(labels[val]), np.full(10, 5))
        for seed in (0, 2**32 - 1):
            left = data.stratified_split(labels, 50, seed)
            right = data.stratified_split(labels, 50, seed)
            np.testing.assert_array_equal(left[0], right[0])
            np.testing.assert_array_equal(left[1], right[1])
        self.assertFalse(np.array_equal(val, data.stratified_split(labels, 50, 1)[1]))

    def test_invalid_split_inputs_are_rejected(self):
        labels = np.repeat(np.arange(10), 5)
        for size in (0, -1, 3, 50, 60, 10.5, True):
            with self.subTest(size=size), self.assertRaises(ValueError):
                data.stratified_split(labels, size)
        for seed in (-1, 2**32, 2.5, True):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                data.stratified_split(labels, 10, seed)
        for labels in ([], [[0, 1]], [0.2, 0.7]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                data.stratified_split(labels, 1)

    def test_histogram_statistics_match_direct_float_computation(self):
        images = np.random.default_rng(8).integers(0, 256, (5, 32, 32, 3), dtype=np.uint8)
        mean, std = data.channel_statistics(images)
        values = images.astype(np.float64) / 255.0
        np.testing.assert_allclose(mean, values.mean(axis=(0, 1, 2)), atol=1e-12)
        np.testing.assert_allclose(std, values.std(axis=(0, 1, 2)), atol=1e-12)
        with self.assertRaises(ValueError):
            data.channel_statistics(np.zeros((2, 32, 32, 3), dtype=np.uint8))

    def test_normalization_uses_only_the_training_partition(self):
        images, labels, test_x, test_y = self.synthetic()
        self.assertIsNone(test_x)
        self.assertIsNone(test_y)
        train, val, mean, std, signature = data.prepare_split(self.root / "first", images, labels, synthetic=True)
        values = images[train].astype(np.float64) / 255.0
        np.testing.assert_allclose(mean, values.mean(axis=(0, 1, 2)), atol=1e-12)
        np.testing.assert_allclose(std, values.std(axis=(0, 1, 2)), atol=1e-12)
        changed_validation = images.copy()
        changed_validation[val] = 255
        alternative = data.prepare_split(self.root / "second", changed_validation, labels, synthetic=True)
        np.testing.assert_array_equal(mean, alternative[2])
        np.testing.assert_array_equal(std, alternative[3])
        self.assertNotEqual(signature, alternative[4])  # Dataset identity still changes.

    def test_cache_reuse_is_bound_to_dataset_contents(self):
        images, labels, _, _ = self.synthetic()
        first = data.prepare_split(self.root, images, labels, synthetic=True)
        second = data.prepare_split(self.root, images, labels, synthetic=True)
        self.assertEqual(first[-1], second[-1])
        modified = images.copy()
        modified[0, 0, 0, 0] ^= np.uint8(1)
        with self.assertRaisesRegex(ValueError, "different dataset contents"):
            data.prepare_split(self.root, modified, labels, synthetic=True)

    def test_corrupted_cached_statistics_are_rejected(self):
        images, labels, _, _ = self.synthetic()
        data.prepare_split(self.root, images, labels, synthetic=True)
        cache = self.root / "synthetic_split_seed42.npz"
        with np.load(cache, allow_pickle=False) as saved:
            payload = {name: saved[name] for name in saved.files}
        payload["std"] = np.array([1.0, np.nan, 0.0])
        np.savez_compressed(cache, **payload)
        with self.assertRaisesRegex(ValueError, "statistics are invalid"):
            data.prepare_split(self.root, images, labels, synthetic=True)

    def test_unbound_legacy_cache_is_not_silently_reused(self):
        images, labels, _, _ = self.synthetic()
        np.savez(self.root / "synthetic_split_seed42.npz", mean=np.zeros(3))
        with self.assertRaisesRegex(ValueError, "no verified dataset binding"):
            data.prepare_split(self.root, images, labels, synthetic=True)

    def test_validation_transform_is_deterministic_and_never_calls_randomness(self):
        images, labels, _, _ = self.synthetic()
        dataset = data.ImageDataset(images, labels, [9], np.zeros(3), np.ones(3))
        with mock.patch("numpy.random.randint", side_effect=AssertionError("random crop in evaluation")), \
                mock.patch("numpy.random.random", side_effect=AssertionError("random flip in evaluation")):
            left = dataset[0]
            right = dataset[0]
        torch.testing.assert_close(left[0], right[0], rtol=0, atol=0)
        self.assertEqual(left[1:], (9, 9))
        expected = torch.from_numpy(images[9].transpose(2, 0, 1).copy()).float() / 255
        torch.testing.assert_close(left[0], expected)

    def test_cutout_masks_expected_region_without_mutating_original_images(self):
        images = np.full((1, 32, 32, 3), 200, dtype=np.uint8)
        original = images.copy()
        dataset = data.ImageDataset(images, np.array([2]), [0], np.zeros(3), np.ones(3), cutout_length=8)
        with mock.patch("numpy.random.randint", return_value=np.array([16, 16])):
            tensor, label, index = dataset[0]
        self.assertEqual((label, index), (2, 0))
        self.assertEqual(int((tensor == 0).all(dim=0).sum()), 64)
        self.assertTrue(torch.all(tensor[:, 12:20, 12:20] == 0))
        np.testing.assert_array_equal(images, original)
        tensor.zero_()
        np.testing.assert_array_equal(images, original)

    def test_augmentation_is_repeatable_after_reseeding(self):
        images, labels, _, _ = self.synthetic()
        dataset = data.ImageDataset(images, labels, [0], np.zeros(3), np.ones(3), augment=True, cutout_length=8)
        np.random.seed(23)
        left = dataset[0][0]
        np.random.seed(23)
        right = dataset[0][0]
        torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_corrupt_archive_is_rejected_before_tar_or_pickle_is_opened(self):
        (self.root / "cifar-10-python.tar.gz").write_bytes(b"untrusted archive")
        with mock.patch.object(data.tarfile, "open") as tar_open, \
                mock.patch.object(data.pickle, "load") as pickle_load, \
                mock.patch.object(data.urllib.request, "urlopen") as urlopen:
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                data.load_arrays(self.root)
            tar_open.assert_not_called()
            pickle_load.assert_not_called()
            urlopen.assert_not_called()

    def test_failed_download_is_never_published_as_verified_archive(self):
        with mock.patch.object(data.urllib.request, "urlopen", side_effect=lambda *_a, **_k: io.BytesIO(b"bad response")):
            with self.assertRaisesRegex(RuntimeError, "MD5"):
                data.download_official(self.root)
        self.assertFalse((self.root / "cifar-10-python.tar.gz").exists())

    def test_official_test_member_is_read_only_with_explicit_opt_in(self):
        payload = pickle.dumps({b"data": np.zeros((2, 3072), dtype=np.uint8), b"labels": [0, 1]})
        members = []

        class FakeTar:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def extractfile(self, member):
                members.append(member)
                return io.BytesIO(payload)

        with mock.patch.object(data, "download_official", return_value=self.root / "verified.tar.gz"), \
                mock.patch.object(data.tarfile, "open", side_effect=lambda *_: FakeTar()):
            train_x, train_y, test_x, test_y = data.load_arrays(self.root)
            self.assertEqual((len(train_x), len(train_y), len(members)), (10, 10, 5))
            self.assertIsNone(test_x)
            self.assertIsNone(test_y)
            self.assertTrue(all("test_batch" not in name for name in members))
            members.clear()
            _, _, test_x, test_y = data.load_arrays(self.root, include_test=True)
            self.assertEqual((len(test_x), len(test_y), len(members)), (2, 2, 6))
            self.assertIn("cifar-10-batches-py/test_batch", members)

    def test_synthetic_test_arrays_also_require_explicit_opt_in(self):
        train_a, labels_a, omitted_x, omitted_y = self.synthetic()
        train_b, labels_b, test_x, test_y = data.load_arrays(self.root, synthetic=True, include_test=True)
        np.testing.assert_array_equal(train_a, train_b)
        np.testing.assert_array_equal(labels_a, labels_b)
        self.assertIsNone(omitted_x)
        self.assertIsNone(omitted_y)
        self.assertEqual((len(test_x), len(test_y)), (200, 200))

    def test_global_and_worker_seed_boundaries_are_repeatable(self):
        for seed in (0, 2**32 - 1):
            with self.subTest(seed=seed):
                seed_everything(seed)
                expected = (random.random(), np.random.random(), torch.rand(1))
                seed_everything(seed)
                actual = (random.random(), np.random.random(), torch.rand(1))
                self.assertEqual(expected[:2], actual[:2])
                torch.testing.assert_close(expected[2], actual[2], rtol=0, atol=0)
        with mock.patch.object(torch, "initial_seed", return_value=2**32 + 7):
            data.seed_worker(0)
        self.assertEqual(np.random.random(), np.random.RandomState(7).random_sample())


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.temporary = make_temporary_directory()
        self.path = Path(self.temporary.name) / "config.json"

    def tearDown(self):
        clean_temporary_directory(self.temporary)

    def load(self, values, overrides=None):
        self.path.write_text(json.dumps(values), encoding="utf-8")
        return load_config(self.path, overrides)

    def test_valid_defaults_and_boundary_values(self):
        config = self.load({"name": "B_resnet18", "split_seed": 2**32 - 1, "workers": 0})
        self.assertEqual(config["model"], "resnet18")
        self.assertEqual(config["split_seed"], 2**32 - 1)
        self.assertEqual(self.load({}, {"epochs": 2, "lr": None})["epochs"], 2)

    def test_unknown_keys_and_non_object_configs_are_rejected(self):
        for values, overrides in (({"typo_lr": 1}, None), ({}, {"typo_lr": 1}), ([], None)):
            with self.subTest(values=values, overrides=overrides), self.assertRaises(ValueError):
                self.load(values, overrides)

    def test_integer_fields_reject_fractional_boolean_and_out_of_range_values(self):
        invalid = [(key, 1.5) for key in ("epochs", "batch_size", "threads", "workers", "cutout_length", "split_seed")]
        invalid += [("epochs", True), ("workers", -1), ("cutout_length", 33), ("split_seed", -1), ("split_seed", 2**32)]
        for key, value in invalid:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.load({key: value})

    def test_nonfinite_and_invalid_numeric_ranges_are_rejected(self):
        for key in ("lr", "min_lr", "momentum", "weight_decay", "label_smoothing"):
            for value in (float("nan"), float("inf"), -float("inf"), True):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    self.load({key: value})
        for values in ({"lr": 0}, {"lr": 0.01, "min_lr": 0.02}, {"momentum": 1}, {"weight_decay": -1}, {"label_smoothing": 1}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.load(values)

    def test_booleans_paths_and_names_are_validated(self):
        for values in ({"amp": "false"}, {"augment": 1}, {"deterministic": None}, {"name": "../outside"}, {"data_root": ""}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.load(values)


if __name__ == "__main__":
    unittest.main()
