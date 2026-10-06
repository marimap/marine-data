"""Frozen-backbone feature extraction shared by the T1 baseline and the T4 fixed recipe."""

from __future__ import annotations

import numpy as np
import torch
import torchvision
from torch import nn

from .load_data import crop_patch, to_tensor

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def pick_device(name: str = "auto") -> torch.device:
    """``auto`` = CUDA, then Apple MPS, then CPU."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_backbone(name: str, weights: str, device: torch.device) -> tuple[nn.Module, int]:
    """Return (frozen feature extractor in eval mode, feature dim).

    ``name``: a torchvision ResNet (``resnet18``, ``resnet50``, ...) or ``timm:<model>``.
    ``weights``: ``imagenet`` (official pretrained weights) or ``none`` (random init, for tests).
    """
    if name.startswith("timm:"):
        import timm  # optional extra: uv sync --extra timm

        model = timm.create_model(name[5:], pretrained=weights == "imagenet", num_classes=0)
        dim = model.num_features
    else:
        model = getattr(torchvision.models, name)(
            weights="DEFAULT" if weights == "imagenet" else None
        )
        if not hasattr(model, "fc"):
            raise ValueError(
                f"{name}: only ResNet-style torchvision models or timm:<name> are supported"
            )
        dim = model.fc.in_features
        model.fc = nn.Identity()
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, dim


@torch.no_grad()
def point_features(
    backbone: nn.Module, image, xy: np.ndarray, patch_px: int, out_px: int, device, batch: int = 64
) -> np.ndarray:
    """Features of the patch centred on each normalised point of one image -> (N, D) float32."""
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    out = []
    for start in range(0, len(xy), batch):
        patches = torch.stack(
            [
                to_tensor(crop_patch(image, x, y, patch_px, out_px))
                for x, y in xy[start : start + batch]
            ]
        ).to(device)
        out.append(backbone((patches - mean) / std).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), dtype=np.float32)
