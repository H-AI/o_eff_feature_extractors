"""Single-example preprocessing helpers."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .eff_lane_model import LaneModelSpec


TILE_ID_PATTERN = re.compile(r"(?P<tile_id>\d+_\d+)")
STYLE_CLASS_IDS = {
    "style_solid": 0,
    "style_dashed": 1,
    "style_in_group": 2,
}
DEFAULT_TILE_SIZE = 1280


def lonlat_to_bing_tile_indices(
    lonlat_coords: np.ndarray,
    zoom_level: int = 19,
) -> np.ndarray:
    lon, lat = lonlat_coords
    lat_rad = math.radians(max(min(lat, 85.05112878), -85.05112878))
    total_tiles = 2.0**zoom_level
    tile_x = (max(min(lon, 180.0), -180.0) + 180.0) / 360.0 * total_tiles
    tile_y = (
        (
            1.0
            - math.log(math.tan(lat_rad) + (1.0 / math.cos(lat_rad))) / math.pi
        )
        / 2.0
        * total_tiles
    )
    return np.array((tile_x, tile_y), dtype=np.float64)


def convert_lonlat_to_tile_xy(
    lonlat: np.ndarray,
    tile_id: str,
    tile_size: int = 1280,  # tile image size for 5x5 l19 w/o expanding bdr
    expand_boundary_size: int = 0,
) -> np.ndarray:
    tx, ty = tile_id.split("_")[:2]
    tile_upperleft = np.array((int(tx), int(ty)))
    tile_expand = np.around(expand_boundary_size, expand_boundary_size)

    bing_per_tile = tile_size // 256
    bing_txy = (
        np.apply_along_axis(lonlat_to_bing_tile_indices, 1, lonlat)
        / bing_per_tile
    )
    bing_txy -= tile_upperleft
    bing_txy = bing_txy * tile_size + tile_expand
    bing_txy = np.rint(bing_txy).astype(int)
    return bing_txy


def _project_lonlat_points_to_image_xy(
    lonlat: np.ndarray,
    tile_id: str,
    padding: int,
) -> np.ndarray:
    if padding < 0:
        raise ValueError("padding must be non-negative")

    xy = convert_lonlat_to_tile_xy(
        lonlat,
        tile_id,
        expand_boundary_size=padding,
    ).astype(np.float32, copy=False)
    return xy


def _load_dataset_style_vpd_npz(
    npz_path: Path,
    tile_id: str,
    bev_hw: Sequence[int] = (1408, 1408),
    padding: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(npz_path) as vpd_data:
        parts = []
        for style_name, class_id in STYLE_CLASS_IDS.items():
            pts = np.asarray(
                (
                    vpd_data[style_name]
                    if style_name in vpd_data.files
                    else np.zeros((0, 3), dtype=np.float64)
                ),
            )
            if pts.size == 0:
                continue
            if pts.ndim != 2 or pts.shape[1] < 3:
                raise ValueError(
                    f"{npz_path}::{style_name} must have shape [N,>=3]"
                )
            xy = _project_lonlat_points_to_image_xy(
                lonlat=pts[:, :2],
                tile_id=tile_id,
                padding=padding,
            )
            cls = np.full((pts.shape[0], 1), float(class_id), dtype=np.float32)
            z_coord = pts[:, 2:3].astype(np.float32, copy=False)
            parts.append(np.concatenate([xy, z_coord, cls], axis=1))

        bev_rb = np.zeros((bev_hw[0], bev_hw[1]), dtype=np.uint8)
        if vpd_data["road_boundary"].size > 0:
            rb_pc_xy = convert_lonlat_to_tile_xy(
                vpd_data["road_boundary"][..., :2],
                tile_id,
                expand_boundary_size=padding,
            )
            for xy in rb_pc_xy:
                x, y = int(xy[0]), int(xy[1])
                if 0 <= x < bev_hw[1] and 0 <= y < bev_hw[0]:
                    bev_rb[y, x] = 1

    if not parts:
        return bev_rb, np.zeros((0, 4), dtype=np.float32)
    return bev_rb, np.concatenate(parts, axis=0).astype(np.float32, copy=False)


def load_vpd_points(
    vpd_source: str | Path,
    tile_id: str,
    bev_hw: Sequence[int] = (1408, 1408),
    padding: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    assert isinstance(vpd_source, (str, Path)) or vpd_source is None
    if vpd_source is None or vpd_source == "__":
        return np.zeros((bev_hw[0], bev_hw[1]), dtype=np.uint8), np.zeros((0, 4), dtype=np.float32)

    path = Path(vpd_source)
    suffix = path.suffix.lower()
    if suffix != ".npz":
        raise ValueError(f"Unsupported VPD file type: {path}")

    return _load_dataset_style_vpd_npz(
        path,
        tile_id=tile_id,
        bev_hw=bev_hw,
        padding=padding,
    )


def clone_spec_with_image_size(
    spec: LaneModelSpec,
    image_hw: Sequence[int],
) -> LaneModelSpec:
    spec_dict = spec.to_dict()
    spec_dict["preprocess"]["input_size"] = [
        int(image_hw[0]),
        int(image_hw[1]),
    ]
    spec_dict["vpd_encoder"]["img_hw"] = [
        int(image_hw[0]),
        int(image_hw[1]),
    ]
    return LaneModelSpec.from_dict(spec_dict)
