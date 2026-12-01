"""Training-only equal-area geometry with a stateless, independent epoch PRNG."""

from __future__ import annotations

import hashlib
import numpy as np
import torch

from .data import ImageDataset

ARMS = ("none", "square16", "four8")
GEOMETRY_SEED = 20261127
GAUSSIAN_SEED = 20261129
GAUSSIAN_PROBABILITY = 0.5


def gaussian_definition(rgb_std):
    return {
        "rgb_std": rgb_std,
        "probability": GAUSSIAN_PROBABILITY if rgb_std else 0.0,
        "seed": GAUSSIAN_SEED,
        "order": "crop/flip; add iid per-channel Gaussian noise in RGB [0,1]; clip; normalize; mean-fill geometry mask",
        "rng": "PCG64(SeedSequence([20261129, training_seed, absolute_epoch, original_index]))",
    }


def geometry_definition(arm):
    if arm not in ARMS:
        raise ValueError(f"Unknown geometry arm: {arm}")
    return {
        "arm": arm, "area_pixels": 0 if arm == "none" else 256,
        "application_probability": 0 if arm == "none" else 1,
        "fill": "zero after normalization = per-channel training-partition RGB mean",
        "grid": "4 by 4 cells, each 8 by 8 pixels",
        "square16": "template t selects contiguous quadrant at (16*(t//2),16*(t%2))",
        "four8": "template t selects 8x8 cells at (8*(t//2)+dy,8*(t%2)+dx), dy,dx in {0,16}",
        "balance": "all four templates used equally per epoch; assignment indexed by saved training-index position",
        "prng": "local PCG64(SeedSequence([20261127, training_seed, absolute_epoch]))",
        "crop_flip_rng": "original global NumPy stream, never consumed by geometry assignment or masking",
        "resume": "reconstruct assignment at the saved last epoch + 1; original checkpoint restores all other RNGs",
        "workers": 0,
    }


def mask_templates(arm):
    if arm not in ARMS:
        raise ValueError(f"Unknown geometry arm: {arm}")
    result = torch.zeros(4, 32, 32, dtype=torch.bool)
    if arm == "none":
        return result
    for template in range(4):
        y, x = divmod(template, 2)
        if arm == "square16":
            result[template, y*16:y*16+16, x*16:x*16+16] = True
        else:
            for dy in (0, 16):
                for dx in (0, 16):
                    result[template, y*8+dy:y*8+dy+8, x*8+dx:x*8+dx+8] = True
    if not torch.all(result.sum((1, 2)) == 256) or not torch.all(result.sum(0) == 1):
        raise AssertionError("Geometry must remove 256 pixels and have matched 25% pixel marginals")
    return result


def epoch_templates(size, training_seed, epoch):
    if size <= 0 or size % 4:
        raise ValueError("Balanced geometry training requires a positive multiple of four samples")
    if not 0 <= training_seed < 2**32 or epoch < 1:
        raise ValueError("Invalid geometry seed or absolute epoch")
    assignment = (np.arange(size, dtype=np.int64) % 4).astype(np.uint8)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([GEOMETRY_SEED, training_seed, epoch])))
    rng.shuffle(assignment)
    return assignment


class GeometryDataset(ImageDataset):
    def __init__(self, *args, arm, gaussian_rgb_std=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        if self.cutout_length:
            raise ValueError("Original clipped Cutout cannot be combined with the geometry intervention")
        self.arm = arm
        self.gaussian_rgb_std = gaussian_rgb_std
        self.masks = mask_templates(arm)
        self.assignment = None

    def set_geometry_epoch(self, training_seed, epoch):
        self.assignment = epoch_templates(len(self.indices), training_seed, epoch)
        self.noise_epoch_key = (GAUSSIAN_SEED, training_seed, epoch)
        return {
            "arm": self.arm, "training_seed": training_seed, "absolute_epoch": epoch,
            "geometry_seed": GEOMETRY_SEED, "template_counts": np.bincount(self.assignment, minlength=4).tolist(),
            "assignment_sha256": hashlib.sha256(self.assignment.tobytes()).hexdigest(),
            "training_indices_sha256_int64_le": hashlib.sha256(self.indices.astype("<i8").tobytes()).hexdigest(),
        }

    def _rgb_tensor(self, image, original_index):
        tensor = super()._rgb_tensor(image, original_index)
        if self.gaussian_rgb_std:
            seed = np.random.SeedSequence((*self.noise_epoch_key, original_index))
            rng = np.random.Generator(np.random.PCG64(seed))
            if rng.random() < GAUSSIAN_PROBABILITY:
                noise = torch.from_numpy(rng.standard_normal(tuple(tensor.shape), dtype=np.float32))
                tensor.add_(noise, alpha=self.gaussian_rgb_std).clamp_(0.0, 1.0)
        return tensor

    def __getitem__(self, index):
        if self.assignment is None:
            raise RuntimeError("Set the absolute geometry epoch before iterating the training dataset")
        tensor, label, original_index = super().__getitem__(index)
        if self.arm != "none":
            tensor.masked_fill_(self.masks[int(self.assignment[index])].unsqueeze(0), 0.0)
        return tensor, label, original_index
