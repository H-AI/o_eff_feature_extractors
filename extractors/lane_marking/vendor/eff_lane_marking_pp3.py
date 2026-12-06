from typing import Any, Dict, List, Tuple, Union

import cv2
import numpy as np
import shapely.geometry
import skimage
from shapely.geometry import LineString

from .geo_utils import SimpleTileUtil
from .eff_lm_pp3 import instances_to_ln_3d
from .hy_prune import hyprune


LM_CLASSES = [
    "bg",
    "dash_lane_boundary",
    "solid_lane_boundary",
    "in-group_dash_lane_boundary",
    "in-group_solid_lane_boundary",
]

LM_OUT_CLASSES = {
    "dash_lane_boundary": "dash_lane",
    "solid_lane_boundary": "solid_lane",
    "in-group_dash_lane_boundary": "dash_lane",
    "in-group_solid_lane_boundary": "solid_lane",
}


def lm_mask_2_skeleton(
    ln_mask: np.ndarray,
    max_hole_size: int = 120,
    prune_min_length: int = 5,
) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    seg_skeleton0 = skimage.morphology.skeletonize(ln_mask, method="lee")
    seg_skeleton1 = seg_skeleton0.astype(bool)
    seg_skeleton1 = skimage.morphology.remove_small_holes(
        seg_skeleton1, max_size=max_hole_size
    )
    seg_skeleton1 = seg_skeleton1.astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    seg_skeleton1 = cv2.morphologyEx(seg_skeleton1, cv2.MORPH_CLOSE, kernel)
    seg_skeleton2 = skimage.morphology.skeletonize(seg_skeleton1, method="lee")
    seg_skeleton2 = seg_skeleton2.astype(np.uint8) * 255
    seg_skeleton, _, _ = hyprune(skel_img=seg_skeleton2, size=prune_min_length)
    instances = skimage.measure.label(seg_skeleton / 255, background=0)
    indices = np.unique(instances)[1:]
    return indices, instances


def lm_mask_to_features_3d(
    lm_mask: np.ndarray,
    output_tile_size: int = 1280,
) -> List[List[Tuple[float, float, float]]]:
    inst_idx, insts_map = lm_mask_2_skeleton(lm_mask)
    link_list = instances_to_ln_3d(inst_idx, insts_map)

    image_size = lm_mask.shape[0]
    bd_margin = max((image_size - output_tile_size) // 2, 0)
    if bd_margin > 0:
        linestring_list = [LineString(link) for link in link_list]
        link_list = trim_3d_links_to_bbox(
            linestring_list,
            (
                bd_margin,
                bd_margin,
                bd_margin + output_tile_size,
                bd_margin + output_tile_size,
            ),
        )
    return link_list


def _interpolate_link_z(
    distances: np.ndarray,
    z_values: np.ndarray,
    distance: float,
) -> float:
    finite_mask = np.isfinite(z_values)
    if not finite_mask.any():
        return float("nan")
    if finite_mask.sum() == 1:
        return float(z_values[finite_mask][0])
    return float(
        np.interp(distance, distances[finite_mask], z_values[finite_mask])
    )


def trim_3d_links_to_bbox(
    link_list: List[List[Tuple[float, float, float]]],
    bbox: Tuple[int, int, int, int],
    dev_mode: bool = False,
) -> List[List[Tuple[float, float, float]]]:
    minx, miny, maxx, maxy = bbox
    bbox_poly = shapely.geometry.Polygon(
        [
            (minx, miny),
            (maxx, miny),
            (maxx, maxy),
            (minx, maxy),
            (minx, miny),
        ]
    )

    trimmed_links = []
    for link in link_list:
        coords = list(link.coords) if isinstance(link, LineString) else link
        if len(coords) < 2:
            continue

        xy_coords = [(pt[0], pt[1]) for pt in coords]
        z_values = np.array(
            [pt[2] if len(pt) > 2 else float("nan") for pt in coords],
            dtype=float,
        )
        xy_line = LineString(xy_coords)
        if xy_line.length == 0:
            continue

        distances = np.array(
            [xy_line.project(shapely.geometry.Point(xy)) for xy in xy_coords],
            dtype=float,
        )
        inter = xy_line.intersection(bbox_poly)
        if inter.is_empty:
            continue

        geoms = inter.geoms if hasattr(inter, "geoms") else [inter]
        for geom in geoms:
            if not isinstance(geom, LineString) or geom.length <= 0:
                continue

            trimmed_link = []
            for x, y in geom.coords:
                distance = xy_line.project(shapely.geometry.Point(x, y))
                z = _interpolate_link_z(distances, z_values, distance)
                if not dev_mode:
                    x -= minx
                    y -= miny
                trimmed_link.append((x, y, z))

            if len(trimmed_link) >= 2:
                trimmed_links.append(trimmed_link)

    return trimmed_links


def crop_pred_color_to_output_tile(
    pred_color: np.ndarray,
    output_tile_size: int = 1280,
    conf_floor: float = 0.01,
) -> np.ndarray:
    if pred_color.ndim != 3:
        raise ValueError("pred_color must have shape (C, H, W).")

    image_h, image_w = pred_color.shape[1:]
    if image_h == output_tile_size and image_w == output_tile_size:
        cropped_color = pred_color.copy()
    else:
        if image_h < output_tile_size or image_w < output_tile_size:
            raise ValueError(
                "pred_color spatial size must be at least output_tile_size."
            )

        y0 = (image_h - output_tile_size) // 2
        x0 = (image_w - output_tile_size) // 2
        cropped_color = pred_color[
            :, y0 : y0 + output_tile_size, x0 : x0 + output_tile_size
        ].copy()

    cropped_color[cropped_color < conf_floor] = 0.0
    return cropped_color


def render_color_to_links(
    link_list: List[List[Tuple[float, ...]]],
    pred_color: np.ndarray,
) -> List[List[Dict[str, float]]]:
    if pred_color.ndim != 3 or pred_color.shape[0] < 3:
        raise ValueError(
            "pred_color must have shape (C, H, W) with at least 3 channels."
        )

    image_h, image_w = pred_color.shape[1:]
    link_colors = []
    for link in link_list:
        node_colors = []
        for node in link:
            x, y = node[:2]
            if not np.isfinite(x) or not np.isfinite(y):
                node_colors.append({"white": 0.0, "yellow": 0.0})
                continue

            px = int(np.clip(int(x + 0.5), 0, image_w - 1))
            py = int(np.clip(int(y + 0.5), 0, image_h - 1))
            node_colors.append(
                {
                    "white": float(pred_color[1, py, px]),
                    "yellow": float(pred_color[2, py, px]),
                }
            )
        link_colors.append(node_colors)

    return link_colors


def eff_lm_post_process_tile(
    lm_geo_pred: np.ndarray,
    lm_color_pred: np.ndarray,
    conf_thresh: float,
    output_tile_size: int = 1280,
) -> Dict[str, Union[Dict[str, Any], np.ndarray]]:
    pred_masks = (lm_geo_pred > conf_thresh).astype(np.uint8) * 255
    pred_color = crop_pred_color_to_output_tile(
        lm_color_pred, output_tile_size=output_tile_size
    )

    pp_data = {}
    for ci, cls_name in enumerate(LM_CLASSES):
        if ci == 0 or pred_masks[ci].sum() == 0:
            continue

        link_list = lm_mask_to_features_3d(
            pred_masks[ci], output_tile_size=output_tile_size,
        )
        link_colors = render_color_to_links(link_list, pred_color)

        pp_data[cls_name] = {
            "link_list": link_list,
            "link_colors": link_colors,
        }

    return pp_data


def _classify_lm_node_color(
    node_color: Dict[str, float],
    tolerance: float,
    min_conf: float,
) -> str:
    white = float(node_color.get("white", 0.0))
    yellow = float(node_color.get("yellow", 0.0))

    if white > yellow + tolerance and white > min_conf:
        return "white"
    if yellow > white + tolerance and yellow > min_conf:
        return "yellow"
    if abs(yellow - white) <= tolerance and (
        white > min_conf or yellow > min_conf
    ):
        return "uncertain"
    if white <= min_conf and yellow <= min_conf:
        return "unknown"

    return "unknown"


def eff_lm_pp_data_to_feature(
    tile_id: str,
    pp_data: Dict[str, Union[Dict[str, Any], np.ndarray]],
    color_tolerance: float = 0.2,
    color_min_conf: float = 0.1,
) -> List[Dict[str, Any]]:
    stu = SimpleTileUtil()
    features = []
    for cls_name, out_name in LM_OUT_CLASSES.items():
        if cls_name not in pp_data:
            continue

        link_list = pp_data[cls_name]["link_list"]
        link_colors = pp_data[cls_name]["link_colors"]
        if len(link_list) != len(link_colors):
            raise ValueError(
                "link_colors must have one entry per link: "
                f"tile={tile_id}, class={cls_name}, "
                f"links={len(link_list)}, color_links={len(link_colors)}"
            )

        for link, color in zip(link_list, link_colors):
            if len(link) < 2:
                continue
            if len(link) != len(color):
                raise ValueError(
                    "link_colors must have one entry per link node: "
                    f"tile={tile_id}, class={cls_name}, "
                    f"link_nodes={len(link)}, color_nodes={len(color)}"
                )
            coords_xy = [(float(pt[0]), float(pt[1])) for pt in link]
            coords_z = [float(pt[2]) if len(pt) > 2 else 0.0 for pt in link]
            lonlat = stu.convert_features_xy_to_lonlat(tile_id, coords_xy)[
                :, :2
            ]
            lonlat_z = np.hstack([lonlat, np.array(coords_z).reshape(-1, 1)])
            node_attrs = [
                {
                    "class": out_name,
                    "color": _classify_lm_node_color(
                        node_color,
                        tolerance=color_tolerance,
                        min_conf=color_min_conf,
                    ),
                }
                for node_color in color
            ]
            feature = {
                "type": "Feature",
                "properties": {"node": node_attrs},
                "geometry": {
                    "type": "LineString",
                    "coordinates": lonlat_z.tolist(),
                },
            }
            features.append(feature)
    return features
