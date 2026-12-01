"""Grad-CAM for diagnostic comparisons, without an external CAM dependency.

Reference: Selvaraju et al., Grad-CAM, https://arxiv.org/abs/1610.02391.
Heatmaps show coarse model sensitivity, not segmentation or causal proof.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class GradCAM:
    """Create normalized [B,H,W] class-activation maps for a convolutional layer.

    Gradients are enabled internally, even inside a caller's no_grad context.
    Use a context manager or call close() to release the forward hook. Model
    parameter gradients and training/evaluation mode are not modified. Set
    model.eval() first when calling directly; save_gradcam_grid does so for you.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        if not any(layer is target_layer for layer in model.modules()):
            raise ValueError("target_layer must belong to model.")
        self.model = model
        self.activation: torch.Tensor | None = None
        self._closed = False
        self._handle = target_layer.register_forward_hook(self._capture)

    def _capture(self, module: nn.Module, inputs: Any, output: Any) -> None:
        if not isinstance(output, torch.Tensor) or output.ndim != 4:
            raise ValueError("Grad-CAM requires a target-layer tensor [B,C,H,W].")
        self.activation = output

    def __call__(self, inputs: torch.Tensor, targets: Any = None) -> torch.Tensor:
        if self._closed:
            raise RuntimeError("This GradCAM instance is closed.")
        if inputs.ndim != 4 or len(inputs) == 0:
            raise ValueError("inputs must be a nonempty [B,C,H,W] tensor.")
        self.activation = None
        # inference_mode cannot be overridden by enable_grad alone; clone in
        # a disabled inference context so frozen-parameter models also work.
        with torch.inference_mode(False), torch.enable_grad():
            batch = inputs.detach().clone().requires_grad_(True)
            logits = self.model(batch)
            if logits.ndim != 2 or logits.shape[0] != inputs.shape[0]:
                raise ValueError("Model must return logits [B,C].")
            if self.activation is None:
                raise RuntimeError("The target layer did not run during model forward.")
            classes = logits.argmax(dim=1) if targets is None else torch.as_tensor(targets, device=logits.device)
            if classes.ndim == 0 and len(inputs) == 1:
                classes = classes.unsqueeze(0)
            if classes.shape != (len(inputs),) or classes.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
                raise ValueError("targets must contain one integer class index per input.")
            classes = classes.long()
            if torch.any(classes < 0) or torch.any(classes >= logits.shape[1]):
                raise ValueError("A target class index is out of range.")
            scores = logits.gather(1, classes[:, None]).sum()
            gradients, = torch.autograd.grad(scores, self.activation, retain_graph=False, create_graph=False)
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            maps = (weights * self.activation).sum(dim=1, keepdim=True).relu()
            maps = F.interpolate(maps, size=inputs.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
            minimum = maps.flatten(1).min(dim=1).values[:, None, None]
            maximum = maps.flatten(1).max(dim=1).values[:, None, None]
            maps = (maps - minimum) / (maximum - minimum).clamp_min(1e-12)
            self.activation = None
            return maps.detach()

    def close(self) -> None:
        if not self._closed:
            self._handle.remove()
            self.activation = None
            self._closed = True

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


def overlay_heatmap(raw_image: Any, heatmap: Any, alpha: float = 0.45) -> np.ndarray:
    """Overlay a [H,W] heatmap on a uint8 RGB image; return uint8 RGB."""
    import matplotlib
    image = np.asarray(raw_image)
    heat = heatmap.detach().cpu().numpy() if isinstance(heatmap, torch.Tensor) else np.asarray(heatmap)
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError("raw_image must be uint8 RGB [H,W,3].")
    if heat.shape != image.shape[:2] or not np.isfinite(heat).all():
        raise ValueError("heatmap must be finite and match the image height/width.")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must lie in [0, 1].")
    colored = matplotlib.colormaps["turbo"](np.clip(heat, 0, 1))[..., :3]
    blended = (1 - alpha) * image.astype(float) / 255 + alpha * colored
    return np.round(np.clip(blended, 0, 1) * 255).astype(np.uint8)


def save_gradcam_grid(model: nn.Module, target_layer: nn.Module, inputs: torch.Tensor,
                      raw_images: Any, targets: Any, predictions: Any,
                      class_names: Sequence[str], output_path: str | Path) -> dict[str, Any]:
    """Show original, predicted-class CAM, and true-class CAM for fixed examples.

    Caller supplies example selection and records source indices separately.
    The model is temporarily evaluated and its exact module-mode flags are
    restored afterward. Inputs are normalized tensors; raw_images are uint8.
    """
    from .evaluation import _plt
    raw = np.asarray(raw_images)
    if raw.ndim != 4 or raw.shape[0] != len(inputs) or raw.shape[-1] != 3 or raw.dtype != np.uint8:
        raise ValueError("raw_images must be uint8 [B,H,W,3], matching inputs.")
    actual = torch.as_tensor(targets, device=inputs.device, dtype=torch.long)
    guessed = torch.as_tensor(predictions, device=inputs.device, dtype=torch.long)
    if actual.shape != (len(inputs),) or guessed.shape != (len(inputs),):
        raise ValueError("targets and predictions must be [B].")
    if len(inputs) == 0 or not class_names:
        raise ValueError("At least one example and one class name are required.")
    if torch.any(actual < 0) or torch.any(guessed < 0) or torch.any(actual >= len(class_names)) or torch.any(guessed >= len(class_names)):
        raise ValueError("Class indices must match class_names.")
    modes = {module: module.training for module in model.modules()}
    try:
        model.eval()
        with GradCAM(model, target_layer) as cam:
            predicted_maps = cam(inputs, guessed)
            actual_maps = cam(inputs, actual)
    finally:
        for module, training in modes.items():
            module.training = training
    plt = _plt()
    fig, axes = plt.subplots(len(inputs), 3, figsize=(9, max(2.5, len(inputs) * 2.3)),
                             squeeze=False, constrained_layout=True)
    for row in range(len(inputs)):
        true_name, guessed_name = class_names[int(actual[row])], class_names[int(guessed[row])]
        axes[row, 0].imshow(raw[row], interpolation="nearest")
        axes[row, 0].set_title(f"True: {true_name}; predicted: {guessed_name}", fontsize=9)
        axes[row, 1].imshow(overlay_heatmap(raw[row], predicted_maps[row]))
        axes[row, 1].set_title("Predicted-class Grad-CAM", fontsize=9)
        axes[row, 2].imshow(overlay_heatmap(raw[row], actual_maps[row]))
        axes[row, 2].set_title("True-class Grad-CAM", fontsize=9)
        for axis in axes[row]:
            axis.axis("off")
    fig.suptitle("Coarse attention diagnostic; not a segmentation map", fontsize=11)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    np.savez_compressed(destination.with_suffix(".npz"),
                        predicted_class_cam=predicted_maps.cpu().numpy(),
                        true_class_cam=actual_maps.cpu().numpy(),
                        y_true=actual.cpu().numpy(), y_pred=guessed.cpu().numpy())
    return {"figure": str(destination), "heatmaps": str(destination.with_suffix(".npz")),
            "num_examples": len(inputs), "limitation": "Coarse sensitivity maps, not precise localization or causal evidence."}
