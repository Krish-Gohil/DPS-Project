"""Pure PyTorch Grad-CAM explainability engine for Brain Tumor MRI predictions."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from src.config import CLASS_NAMES, IMAGE_SIZE
from src.data import get_transforms
from src.models import get_target_layer


class GradCAM:
    """Compute Grad-CAM activation heatmaps using forward and backward hooks."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module, _inputs, output) -> None:
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_input, grad_output) -> None:
        self.gradients = grad_output[0].detach()

    def remove_hooks(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, np.ndarray]:
        """Run forward/backward pass and return (cam_2d, predicted_idx, probabilities)."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits = self.model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        pred_idx = int(np.argmax(probs))
        class_idx = pred_idx if target_class is None else target_class

        score = logits[0, class_idx]
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam[0, 0].cpu().numpy()
        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max > cam_min:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)

        return cam_np, pred_idx, probs


def overlay_heatmap(
    original_image: Image.Image,
    cam: np.ndarray,
    alpha: float = 0.45,
) -> Image.Image:
    """Blend a [0, 1] Grad-CAM heatmap onto the original RGB MRI image."""
    rgb_img = original_image.convert("RGB")
    width, height = rgb_img.size

    cam_resized = Image.fromarray(np.uint8(255 * np.clip(cam, 0.0, 1.0))).resize(
        (width, height), Image.Resampling.BILINEAR
    )
    cam_norm = np.asarray(cam_resized, dtype=np.float32) / 255.0

    colormap = matplotlib.colormaps["jet"]
    heatmap_rgba = colormap(cam_norm)
    heatmap_rgb = np.uint8(255 * heatmap_rgba[:, :, :3])

    base_rgb = np.asarray(rgb_img, dtype=np.float32)
    blended = (1.0 - alpha) * base_rgb + alpha * heatmap_rgb.astype(np.float32)
    return Image.fromarray(np.uint8(np.clip(blended, 0, 255)))


def predict_with_gradcam(
    model: nn.Module,
    model_name: str,
    pil_image: Image.Image,
    device: torch.device,
    alpha: float = 0.45,
) -> Tuple[str, Dict[str, float], Image.Image]:
    """Run inference on a PIL MRI image and return class, probabilities, and Grad-CAM overlay."""
    _, eval_transform = get_transforms(image_size=IMAGE_SIZE)
    input_tensor = eval_transform(pil_image.convert("RGB")).unsqueeze(0).to(device)

    target_layer = get_target_layer(model, model_name)
    gradcam = GradCAM(model, target_layer)
    try:
        cam, pred_idx, probs = gradcam.generate(input_tensor)
    finally:
        gradcam.remove_hooks()

    probabilities = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}
    overlay = overlay_heatmap(pil_image, cam, alpha=alpha)
    return CLASS_NAMES[pred_idx], probabilities, overlay
