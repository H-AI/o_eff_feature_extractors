"""Model specification and preprocessing helpers for lane inference."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence

import numpy as np
import torch


@dataclass
class ImagePreprocessConfig:
    mean: Sequence[float]
    std: Sequence[float]


@dataclass
class VPDEncoderSpec:
    type: str
    img_hw: Sequence[int]
    base_stride: int
    num_point_classes: int
    num_strata: int
    stratum_centers: Sequence[float]
    stratum_widths: Sequence[float]
    z_ref_percentile: float
    z_dz_max: float


@dataclass
class LaneModelSpec:
    preprocess: ImagePreprocessConfig
    vpd_encoder: VPDEncoderSpec

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LaneModelSpec":
        preprocess = data["preprocess"]
        vpd_encoder = data["vpd_encoder"]
        return cls(
            preprocess=ImagePreprocessConfig(
                mean=preprocess["mean"],
                std=preprocess["std"],
            ),
            vpd_encoder=VPDEncoderSpec(
                type=vpd_encoder["type"],
                img_hw=vpd_encoder["img_hw"],
                base_stride=vpd_encoder["base_stride"],
                num_point_classes=vpd_encoder["num_point_classes"],
                num_strata=vpd_encoder["num_strata"],
                stratum_centers=vpd_encoder["stratum_centers"],
                stratum_widths=vpd_encoder["stratum_widths"],
                z_ref_percentile=vpd_encoder["z_ref_percentile"],
                z_dz_max=vpd_encoder["z_dz_max"],
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _ensure_path(path: str | Path) -> Path:
    return path if isinstance(path, Path) else Path(path)


def load_model_spec(path: str | Path) -> LaneModelSpec:
    with _ensure_path(path).open("r", encoding="utf-8") as handle:
        return LaneModelSpec.from_dict(json.load(handle))


def pad_point_cloud_batch(
    point_clouds: Sequence[np.ndarray | torch.Tensor] | torch.Tensor,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Pad a list of [N,4] point clouds to [B,Nmax,4] with NaNs."""
    if isinstance(point_clouds, torch.Tensor):
        if point_clouds.dim() == 3 and point_clouds.shape[-1] == 4:
            return (
                point_clouds.to(device=device)
                if device is not None
                else point_clouds
            )
        if point_clouds.dim() == 2 and point_clouds.shape[-1] == 4:
            point_clouds = [point_clouds]
        else:
            raise ValueError("point_cloud tensor must be [N,4] or [B,N,4]")

    tensors = [
        torch.as_tensor(cloud, dtype=torch.float32) for cloud in point_clouds
    ]
    max_points = max((tensor.shape[0] for tensor in tensors), default=0)
    batch = torch.full(
        (len(tensors), max_points, 4),
        float("nan"),
        dtype=torch.float32,
    )
    for index, tensor in enumerate(tensors):
        if tensor.numel() > 0:
            batch[index, : tensor.shape[0]] = tensor
    return batch.to(device=device) if device is not None else batch
