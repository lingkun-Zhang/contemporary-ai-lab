"""CPU checks for geometry balance, paired augmentation, and reconstruction."""

import unittest
import numpy as np
import torch

from cifar_lab.data import ImageDataset
from cifar_lab.geometry import GeometryDataset, epoch_templates, mask_templates


class GeometryTests(unittest.TestCase):
    def test_area_pixel_marginals_and_topology(self):
        for arm in ("square16", "four8"):
            masks = mask_templates(arm)
            self.assertTrue(torch.all(masks.sum((1, 2)) == 256))
            self.assertTrue(torch.all(masks.sum(0) == 1))
        square, four = mask_templates("square16"), mask_templates("four8")
        self.assertFalse(torch.equal(square, four))
        self.assertEqual(int(mask_templates("none").sum()), 0)

    def test_balanced_independent_and_reconstructed_epoch(self):
        np.random.seed(913)
        before = np.random.get_state()
        plan = epoch_templates(45000, 2, 7)
        after = np.random.get_state()
        self.assertTrue(np.array_equal(before[1], after[1]))
        self.assertEqual(before[2:], after[2:])
        self.assertTrue(np.array_equal(np.bincount(plan), [11250]*4))
        self.assertTrue(np.array_equal(plan, epoch_templates(45000, 2, 7)))
        self.assertFalse(np.array_equal(plan, epoch_templates(45000, 2, 8)))

    def test_paired_crop_flip_and_original_images_preserved(self):
        rng = np.random.default_rng(81)
        images = rng.integers(1, 255, size=(8, 32, 32, 3), dtype=np.uint8)
        untouched = images.copy()
        labels, indices = np.arange(8) % 10, np.arange(8)
        args = (images, labels, indices, [0.4]*3, [0.2]*3, True, 0)
        original = ImageDataset(*args)
        datasets = {arm: GeometryDataset(*args, arm=arm) for arm in ("none", "square16", "four8")}
        for dataset in datasets.values():
            dataset.set_geometry_epoch(3, 6)
        for index in (0, 3, 7):
            np.random.seed(1000+index)
            expected, _, _ = original[index]
            expected_rng = np.random.get_state()
            for arm, dataset in datasets.items():
                np.random.seed(1000+index)
                actual, _, _ = dataset[index]
                state = np.random.get_state()
                self.assertTrue(np.array_equal(state[1], expected_rng[1]))
                self.assertEqual(state[2:], expected_rng[2:])
                mask = dataset.masks[int(dataset.assignment[index])]
                self.assertTrue(torch.equal(actual[:, ~mask], expected[:, ~mask]))
                self.assertTrue(torch.all(actual[:, mask] == 0))
        self.assertTrue(np.array_equal(images, untouched))

    def test_resume_reconstructs_the_next_absolute_epoch(self):
        images = np.ones((8, 32, 32, 3), dtype=np.uint8)*128
        args = (images, np.arange(8), np.arange(8), [0.4]*3, [0.2]*3, True, 0)
        first = GeometryDataset(*args, arm="four8")
        first.set_geometry_epoch(4, 9)
        state = np.random.get_state()
        resumed = GeometryDataset(*args, arm="four8")
        metadata = resumed.set_geometry_epoch(4, 10)
        continuous = first.set_geometry_epoch(4, 10)
        self.assertEqual(metadata, continuous)
        np.random.set_state(state)
        a = first[2][0]
        np.random.set_state(state)
        b = resumed[2][0]
        self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
