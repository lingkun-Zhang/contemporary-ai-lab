"""Reproducible CIFAR-10 experiments with an explicit final-test protocol."""

import os

# The existing Windows conda environment uses MKL NumPy and PyTorch runtimes.
# A sequential MKL layer avoids loading a second Intel OpenMP runtime. This
# does not disable CUDA or PyTorch's own CPU worker threads.
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("MPLBACKEND", "Agg")

__version__ = "0.1.0"
