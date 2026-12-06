"""BEV encoder for lane segmentation."""

from __future__ import annotations

import math
from typing import List, Sequence

import torch
import torch.nn as nn


def _has_scatter_reduce() -> bool:
    return hasattr(torch.Tensor, "scatter_reduce_")


class HeightStratumVPDRasterizer(nn.Module):
    """Weight-free VPD point-cloud to height-stratum raster converter."""

    def __init__(
        self,
        img_hw: Sequence[int],
        base_stride: int = 4,
        num_point_classes: int = 3,
        num_strata: int = 3,
        stratum_centers: Sequence[float] = (-4.0, 0.0, 5.0),
        stratum_widths: Sequence[float] = (3.0, 4.0, 4.0),
        z_ref_percentile: float = 10.0,
        z_dz_max: float = 15.0,
    ) -> None:
        super().__init__()
        self.img_h, self.img_w = int(img_hw[0]), int(img_hw[1])
        if self.img_h % base_stride != 0 or self.img_w % base_stride != 0:
            raise ValueError("img_hw must be divisible by base_stride")
        self.base_stride = int(base_stride)
        self.height = self.img_h // self.base_stride
        self.width = self.img_w // self.base_stride
        self.eps = 1e-6

        self.num_point_classes = int(num_point_classes)
        self.num_strata = int(num_strata)
        self.z_ref_percentile = float(z_ref_percentile)
        self.z_dz_max = float(z_dz_max)

        if len(stratum_centers) != self.num_strata:
            raise ValueError(
                "stratum_centers length does not match num_strata"
            )
        if len(stratum_widths) != self.num_strata:
            raise ValueError("stratum_widths length does not match num_strata")

        self.register_buffer(
            "stratum_centers_t",
            torch.tensor(tuple(stratum_centers), dtype=torch.float32),
        )
        self.register_buffer(
            "stratum_widths_t",
            torch.tensor(tuple(stratum_widths), dtype=torch.float32),
        )
        self.in_channels = self.num_strata * (self.num_point_classes + 1) + 2

    def _soft_stratum_weights(self, dz: torch.Tensor) -> torch.Tensor:
        centers = self.stratum_centers_t.to(dtype=dz.dtype)
        widths = self.stratum_widths_t.to(dtype=dz.dtype)
        return (
            1.0
            - (dz[:, None] - centers[None, :]).abs()
            / (widths[None, :] + self.eps)
        ).clamp(min=0.0)

    def _build_heatmap(
        self,
        pts: torch.Tensor,
        batch_indices: torch.Tensor,
        ix: torch.Tensor,
        iy: torch.Tensor,
        z_ref: torch.Tensor,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        height = self.height
        width = self.width
        num_classes = self.num_point_classes
        num_strata = self.num_strata
        num_cells = batch_size * height * width
        num_points = pts.shape[0]

        z = pts[:, 2].float()
        cls_id = pts[:, 3].long().clamp(0, num_classes - 1)
        cell = batch_indices * (height * width) + iy * width + ix
        dz = z - z_ref[batch_indices]
        stratum_weights = self._soft_stratum_weights(dz)

        parts: List[torch.Tensor] = []
        for stratum_index in range(num_strata):
            weights = stratum_weights[:, stratum_index]

            class_one_hot = torch.zeros(
                (num_points, num_classes),
                device=device,
                dtype=torch.float32,
            )
            class_one_hot.scatter_(1, cls_id[:, None], weights[:, None])
            class_counts = torch.zeros(
                (num_cells, num_classes),
                device=device,
                dtype=torch.float32,
            )
            class_counts.index_add_(0, cell, class_one_hot)
            density = torch.log1p(class_counts) / math.log1p(50.0)

            weight_sum = torch.zeros(
                (num_cells, 1), device=device, dtype=torch.float32
            )
            weight_sum.index_add_(0, cell, weights[:, None])
            weighted_dz_sum = torch.zeros(
                (num_cells, 1),
                device=device,
                dtype=torch.float32,
            )
            weighted_dz_sum.index_add_(0, cell, (weights * dz)[:, None])
            mean_dz = weighted_dz_sum / (weight_sum + self.eps)
            mean_dz = (mean_dz / self.z_dz_max).clamp(-1.0, 1.0)

            parts.append(density)
            parts.append(mean_dz)

        ones = torch.ones((num_points, 1), device=device, dtype=torch.float32)
        total_count = torch.zeros(
            (num_cells, 1), device=device, dtype=torch.float32
        )
        total_count.index_add_(0, cell, ones)

        sum_dz = torch.zeros(
            (num_cells, 1), device=device, dtype=torch.float32
        )
        sum_dz.index_add_(0, cell, dz[:, None])
        mean_dz_global = (sum_dz / (total_count + self.eps)).clamp(
            min=-self.z_dz_max,
            max=self.z_dz_max,
        )
        mean_dz_global = (mean_dz_global / self.z_dz_max).clamp(-1.0, 1.0)

        if not _has_scatter_reduce():
            raise RuntimeError(
                "HeightStratumVPDRasterizer requires "
                "torch.Tensor.scatter_reduce for deployment preprocessing."
            )
        z_max = torch.full(
            (num_cells, 1),
            float("-inf"),
            device=device,
            dtype=torch.float32,
        )
        z_min = torch.full(
            (num_cells, 1),
            float("inf"),
            device=device,
            dtype=torch.float32,
        )
        z_max = z_max.scatter_reduce(
            0,
            cell[:, None],
            z[:, None],
            reduce="amax",
            include_self=True,
        )
        z_min = z_min.scatter_reduce(
            0,
            cell[:, None],
            z[:, None],
            reduce="amin",
            include_self=True,
        )

        z_range = (z_max - z_min).clamp(min=0.0) / (
            self.z_dz_max * 2.0 + self.eps
        )
        z_range = z_range.clamp(0.0, 1.0)

        parts.append(mean_dz_global)
        parts.append(z_range)

        heatmap_flat = torch.cat(parts, dim=1)
        return (
            heatmap_flat.view(batch_size, height, width, self.in_channels)
            .permute(0, 3, 1, 2)
            .contiguous()
        )

    def rasterize_vpd_strata(self, points: torch.Tensor) -> torch.Tensor:
        """Convert NaN-padded VPD points to a dense stratum-aware raster."""
        if points.dim() != 3 or points.size(-1) != 4:
            raise ValueError("points must be shaped [B, N, 4]")
        device = points.device
        batch_size, num_points, _ = points.shape

        pts = points.reshape(batch_size * num_points, 4).float()
        batch_indices = torch.arange(
            batch_size, device=device
        ).repeat_interleave(num_points)

        valid = torch.isfinite(pts).all(dim=1)
        ix = torch.floor(pts[:, 0] / self.base_stride).long()
        iy = torch.floor(pts[:, 1] / self.base_stride).long()
        in_bounds = (
            (ix >= 0) & (ix < self.width) & (iy >= 0) & (iy < self.height)
        )
        mask = valid & in_bounds

        if num_points > 0:
            z_ref = torch.nanquantile(
                points[:, :, 2].float(),
                self.z_ref_percentile / 100.0,
                dim=1,
            )
            z_ref = torch.nan_to_num(z_ref, nan=0.0)
        else:
            z_ref = torch.zeros(batch_size, device=device, dtype=torch.float32)

        if mask.sum() == 0:
            heatmap = torch.zeros(
                (batch_size, self.in_channels, self.height, self.width),
                device=device,
                dtype=torch.float32,
            )
        else:
            heatmap = self._build_heatmap(
                pts[mask],
                batch_indices[mask],
                ix[mask],
                iy[mask],
                z_ref,
                batch_size,
                device,
            )
        return heatmap
