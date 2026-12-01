"""Official, checksum-verified CIFAR-10; no torchvision dependency.

Archive members are read in memory after MD5 verification, never extracted.
Training/validation indices and normalization statistics are fixed together.
"""
from __future__ import annotations

import hashlib
import numbers
import pickle
import random
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
ARCHIVE_MD5 = "c58f30108f718f92721af3b95e74349a"
ARCHIVE_URLS = [
    "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
    "https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz",
]


def digest_file(path: Path, algorithm="sha256") -> str:
    h = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download_official(root: Path) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "cifar-10-python.tar.gz"
    if archive.exists():
        if digest_file(archive, "md5") != ARCHIVE_MD5:
            raise ValueError(f"CIFAR archive checksum mismatch: {archive}. Move the invalid file aside before retrying.")
        return archive
    temporary = archive.with_suffix(".gz.part")
    errors = []
    for url in ARCHIVE_URLS:
        try:
            print(f"Downloading official CIFAR-10: {url}", flush=True)
            with urllib.request.urlopen(url, timeout=90) as source, temporary.open("wb") as target:
                while block := source.read(1024 * 1024):
                    target.write(block)
            if digest_file(temporary, "md5") != ARCHIVE_MD5:
                raise ValueError("Downloaded CIFAR archive did not match the official MD5.")
            temporary.replace(archive)
            return archive
        except Exception as exc:
            errors.append(f"{url}: {exc}")
    raise RuntimeError("Official data download failed. You can place the verified archive in the data directory.\n" + "\n".join(errors))


def load_arrays(root: Path, synthetic=False, include_test=False):
    """Load training images; touch the held-out test batch only when requested.

    The four-element return contract is stable: omitted test arrays are None.
    Diagnostic synthetic data follows exactly the same opt-in test contract.
    """
    if synthetic:
        # Explicit diagnostic data: learnable color/location patterns, NEVER report as CIFAR results.
        rng = np.random.default_rng(12345)
        def generate(n):
            labels = np.arange(n, dtype=np.int64) % 10
            images = rng.integers(0, 35, (n, 32, 32, 3), dtype=np.uint8)
            for i, label in enumerate(labels):
                images[i, :, :, label % 3] += np.uint8(75 + 10 * (label // 3))
                x = int(label % 5) * 5
                images[i, 8:24, x:x + 7, :] = 230
            return images, labels
        train_x, train_y = generate(1000)
        test_x, test_y = generate(200) if include_test else (None, None)
        return train_x, train_y, test_x, test_y
    root = Path(root)
    archive = download_official(root)
    images, labels = [], []
    with tarfile.open(archive, "r:gz") as tar:
        names = [f"data_batch_{i}" for i in range(1, 6)]
        if include_test:
            names.append("test_batch")
        for name in names:
            # Only known members of the verified official archive are unpickled.
            member = tar.extractfile(f"cifar-10-batches-py/{name}")
            if member is None:
                raise ValueError(f"Missing official archive member: {name}")
            item = pickle.load(member, encoding="bytes")
            x = item[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).copy()
            y = np.asarray(item[b"labels"], dtype=np.int64)
            images.append(x)
            labels.append(y)
    test_x, test_y = (images[5], labels[5]) if include_test else (None, None)
    return np.concatenate(images[:5]), np.concatenate(labels[:5]), test_x, test_y


def _integer(value, name, minimum=0, maximum=None):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer.")
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} is outside its supported range.")
    return int(value)


def stratified_split(labels, val_size=5000, seed=42):
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) == 0 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Labels must be a nonempty one-dimensional integer array.")
    val_size = _integer(val_size, "Validation size", minimum=1)
    seed = _integer(seed, "Split seed", maximum=2**32 - 1)
    classes, counts = np.unique(labels, return_counts=True)
    if not 0 < val_size < len(labels) or val_size % len(classes):
        raise ValueError("Validation size must be a positive multiple of the number of classes, smaller than the dataset.")
    per_class = val_size // len(classes)
    if np.any(counts <= per_class):
        raise ValueError("Every class needs at least one remaining training sample.")
    rng = np.random.default_rng(seed)
    train, val = [], []
    for cls in classes:
        indices = rng.permutation(np.flatnonzero(labels == cls))
        val.extend(indices[:per_class])
        train.extend(indices[per_class:])
    return np.sort(np.asarray(train, dtype=np.int64)), np.sort(np.asarray(val, dtype=np.int64))


def channel_statistics(images):
    images = np.asarray(images)
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[1:] != (32, 32, 3) or len(images) == 0:
        raise ValueError("Channel statistics require nonempty uint8 images shaped [N, 32, 32, 3].")
    # Histogram moments avoid allocating an enormous float copy of 45,000 images.
    levels = np.arange(256, dtype=np.float64) / 255.0
    mean, std = [], []
    for channel in range(3):
        histogram = np.bincount(images[..., channel].reshape(-1), minlength=256).astype(np.float64)
        histogram /= histogram.sum()
        m = float(histogram @ levels)
        mean.append(m)
        variance = max(0.0, float(histogram @ (levels ** 2) - m * m))
        std.append(float(np.sqrt(variance)))
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)) or min(std) <= 0:
        raise ValueError("A training channel has zero variance.")
    return np.asarray(mean), np.asarray(std)


def _dataset_fingerprint(images, labels):
    """Bind cached statistics to bytes and shape, without a large float copy."""
    h = hashlib.sha256()
    for array in (images, labels):
        contiguous = np.ascontiguousarray(array)
        h.update(str(contiguous.shape).encode("ascii"))
        h.update(contiguous.dtype.str.encode("ascii"))
        h.update(memoryview(contiguous).cast("B"))
    return h.hexdigest()


def _check_statistics(mean, std):
    if (mean.shape != (3,) or std.shape != (3,)
            or not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std))
            or np.any(mean < 0) or np.any(mean > 1) or np.any(std <= 0) or np.any(std > 1)):
        raise ValueError("Cached normalization statistics are invalid; mean/std must contain three finite channel values and positive std.")


def prepare_split(root, train_images, train_labels, split_seed=42, synthetic=False):
    train_images, train_labels = np.asarray(train_images), np.asarray(train_labels)
    if (train_images.dtype != np.uint8 or train_images.ndim != 4
            or train_images.shape[1:] != (32, 32, 3)
            or train_labels.ndim != 1 or len(train_images) != len(train_labels)):
        raise ValueError("Training arrays must be matching uint8 RGB CIFAR images and integer labels.")
    split_seed = _integer(split_seed, "Split seed", maximum=2**32 - 1)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    val_size = 200 if synthetic else 5000
    target = root / f"{'synthetic_' if synthetic else ''}split_seed{split_seed}.npz"
    train_indices, val_indices = stratified_split(train_labels, val_size, split_seed)
    data_sha256 = _dataset_fingerprint(train_images, train_labels)
    if target.exists():
        with np.load(target, allow_pickle=False) as stored:
            required = {"train_indices", "val_indices", "mean", "std", "data_sha256", "sample_count"}
            if not required.issubset(stored.files):
                raise ValueError("Existing split cache has no verified dataset binding. Move it aside and prepare a new split.")
            if str(stored["data_sha256"].item()) != data_sha256 or int(stored["sample_count"].item()) != len(train_labels):
                raise ValueError("Existing split cache belongs to different dataset contents.")
            if not np.array_equal(stored["train_indices"], train_indices) or not np.array_equal(stored["val_indices"], val_indices):
                raise ValueError("Existing split disagrees with the requested dataset/seed.")
            mean, std = stored["mean"], stored["std"]
            _check_statistics(mean, std)
    else:
        mean, std = channel_statistics(train_images[train_indices])
        _check_statistics(mean, std)
        temporary = target.with_suffix(".npz.tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, train_indices=train_indices, val_indices=val_indices, mean=mean, std=std,
                                data_sha256=np.asarray(data_sha256), sample_count=np.asarray(len(train_labels)))
        temporary.replace(target)
    signature = hashlib.sha256(data_sha256.encode("ascii") + train_indices.tobytes() + val_indices.tobytes() + mean.tobytes() + std.tobytes()).hexdigest()
    return train_indices, val_indices, mean, std, signature


class ImageDataset(Dataset):
    def __init__(self, images, labels, indices, mean, std, augment=False, cutout_length=0):
        self.images = images
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        self.augment = augment
        self.cutout_length = _integer(cutout_length, "Cutout length", maximum=32)
        _check_statistics(np.asarray(mean), np.asarray(std))
        if self.indices.ndim != 1 or np.any(self.indices < 0) or np.any(self.indices >= len(self.images)):
            raise ValueError("Dataset indices must be within the image array.")

    def __len__(self):
        return len(self.indices)

    def _rgb_tensor(self, image, original_index):
        return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float().div_(255.0)

    def __getitem__(self, index):
        original_index = int(self.indices[index])
        image = self.images[original_index]
        if self.augment:
            image = np.pad(image, ((4, 4), (4, 4), (0, 0)), mode="constant")
            y, x = np.random.randint(0, 9, size=2)
            image = image[y:y + 32, x:x + 32]
            if np.random.random() < 0.5:
                image = image[:, ::-1]
        tensor = self._rgb_tensor(image, original_index)
        tensor = (tensor - self.mean) / self.std
        if self.cutout_length:
            y, x = np.random.randint(0, 32, size=2)
            half = self.cutout_length // 2
            y0, y1 = max(0, y - half), min(32, y - half + self.cutout_length)
            x0, x1 = max(0, x - half), min(32, x - half + self.cutout_length)
            tensor[:, y0:y1, x0:x1] = 0  # Training-channel mean after normalization.
        return tensor, int(self.labels[original_index]), original_index


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
