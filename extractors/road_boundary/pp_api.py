"""Road-boundary postprocessing API."""
from typing import List, Tuple

import cv2
import numpy as np
import shapely.affinity
import shapely.geometry
import skimage
from shapely.geometry import LineString

from .vendor.geometry_cleanup import (
    curviness_windowed_auto,
    dense_link_sanitation,
    split_polyline_at_corner,
    trim_link_terminals,
)
from .vendor.link_merge import (
    INIT_SUBSAMPLE_STEP,
    merge_links_2d,
    prepare_links_for_2d_merge,
    subsample_links_3d,
)
from .vendor.skeleton import get_key_points, get_single_link, hyprune

Link3D = List[Tuple[float, float, float]]


def pp_pred_to_mask(rb_pred: np.ndarray, uint8_thresh: int = 35) -> np.ndarray:
    """Prepare prediction mask to post-processing mask."""
    rb_pred = rb_pred.copy()
    rb_pred[rb_pred < uint8_thresh] = 0
    binarized = cv2.adaptiveThreshold(
        rb_pred, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 0
    )
    kernel = np.ones((2, 2), np.uint8)
    opening = cv2.morphologyEx(binarized, cv2.MORPH_OPEN, kernel)
    return opening


def rb_mask_2_skeleton(
    rbmask: np.ndarray,
    max_hole_size: int = 120,
    prune_min_length: int = 35,
    min_pixel_count: int = 10,
):
    """Skeletonize and prune a road-boundary mask."""
    seg_skeleton0 = skimage.morphology.skeletonize(rbmask, method="lee")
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

    for index in indices:
        instance_map = instances == index
        instance_points = np.where(instance_map == 1)
        if min_pixel_count > 0 and len(instance_points[0]) < min_pixel_count:
            seg_skeleton[instance_points] = 0

    return seg_skeleton, indices, instances


def subgroup_ln_parsing_2d(
    inst_idx: np.ndarray,
    inst_map: np.ndarray,
    min_link_pixels: int = 25,
    short_link_pixels: int = 150,
    curvy_threshold: float = 1.8,
    short_turning_pixels: int = 100,
    verbose: bool = False,
) -> dict:
    """Produce dense 2D links from skimage instance maps."""
    link_groups_3d = []
    closed_link_3d = []

    for ii in inst_idx:
        inst_mask = (inst_map == ii).astype(np.uint8) * 255
        junc_pts = get_key_points(inst_mask, mode="junction")[0]
        for it in junc_pts:
            inst_mask[it[1], it[0]] = 0

        init_dense_links = []
        while inst_mask.max() > 0:
            qua_idx = np.where(inst_mask == 255)
            coords = np.stack((qua_idx[1], qua_idx[0]), axis=1)
            coords = [tuple(it) for it in coords.tolist()]
            init_dense_links.append(get_single_link(inst_mask, coords[0]))

        init_dense_links = [
            it for it in init_dense_links if len(it) >= min_link_pixels
        ]
        if len(init_dense_links) == 0:
            continue

        init_dense_links = dense_link_sanitation(init_dense_links)

        updated_dense_links = []
        for link in init_dense_links:
            if len(link) > short_turning_pixels:
                updated_dense_links.append(link)
                continue
            updated_dense_links.extend(split_polyline_at_corner([link]))
        init_dense_links = updated_dense_links

        non_trim_ids = []
        for li, link in enumerate(init_dense_links):
            link2d = np.array(link, dtype=float)
            d_terminal = np.linalg.norm(link2d[0] - link2d[-1])
            if d_terminal < 15.0:
                non_trim_ids.append(li)
        trim_links = [
            lk
            for li, lk in enumerate(init_dense_links)
            if li not in non_trim_ids
        ]
        closed_link_2d = [init_dense_links[li] for li in non_trim_ids]

        curvatures = [
            curviness_windowed_auto(link)["mean_abs_curvature"]
            for link in trim_links
        ]
        dense_links = []
        for link, curv in zip(trim_links, curvatures):
            if len(link) < short_link_pixels and curv > curvy_threshold:
                continue
            dense_links.append(link)

        dense_links = trim_link_terminals(dense_links)
        if len(dense_links + closed_link_2d) == 0:
            continue

        dense_links_3d = [
            [(pt[0], pt[1], float("nan")) for pt in curve_xy]
            for curve_xy in dense_links
        ]
        link_groups_3d.append(dense_links_3d)
        closed_link_3d.extend(
            [
                [(pt[0], pt[1], float("nan")) for pt in curve_xy]
                for curve_xy in closed_link_2d
            ]
        )

    return link_groups_3d, closed_link_3d


def instances_to_links_2d(
    inst_idx: np.ndarray,
    inst_map: np.ndarray,
    verbose: bool = False,
) -> List[Link3D]:
    """Produce final 2D-merged links in 3D-shaped fallback format."""
    link_groups_3d, closed_link_3d = subgroup_ln_parsing_2d(
        inst_idx, inst_map, verbose=verbose
    )

    global_merged_links_3d = prepare_links_for_2d_merge(link_groups_3d)
    link_list = merge_links_2d(global_merged_links_3d, verbose=verbose)
    link_list += subsample_links_3d(closed_link_3d, step=INIT_SUBSAMPLE_STEP)

    return link_list


def trim_3d_links_to_bbox(
    link_list: List[Link3D],
    bbox: Tuple[int, int, int, int],
) -> List[Link3D]:
    """Trim 3D-shaped links to a 2D bounding box."""
    new_links = []
    minx, miny, maxx, maxy = bbox
    bbox_poly = shapely.geometry.Polygon(
        [
            (minx, miny, -np.inf),
            (maxx, miny, -np.inf),
            (maxx, maxy, np.inf),
            (minx, maxy, np.inf),
            (minx, miny, -np.inf),
        ]
    )

    for ls in link_list:
        ls = LineString(ls)
        inter = ls.intersection(bbox_poly)
        if inter.is_empty:
            continue
        if hasattr(inter, "geoms"):
            for geom in inter.geoms:
                if isinstance(geom, LineString) and geom.length > 0:
                    new_links.append(geom)
        elif isinstance(inter, LineString) and inter.length > 0:
            new_links.append(inter)

    for i, ls in enumerate(new_links):
        new_links[i] = shapely.affinity.translate(ls, xoff=-minx, yoff=-miny)

    return [list(ls.coords) for ls in new_links]


def rb_mask_to_features(
    rb_pred: np.ndarray,
    conf_threshold: float = 0.3,
    output_tile_size: int = 1280,
    verbose: bool = False,
) -> Tuple[List[Link3D], np.ndarray]:
    """Convert one road-boundary prediction mask to LineString links."""
    rb_mask = pp_pred_to_mask(rb_pred, uint8_thresh=int(conf_threshold * 255))
    _, inst_idx, insts_map = rb_mask_2_skeleton(rb_mask)

    link_list = instances_to_links_2d(inst_idx, insts_map, verbose=verbose)
    image_size = rb_pred.shape[0]
    bd_margin = max((image_size - output_tile_size) // 2, 0)
    if bd_margin > 0:
        link_list = trim_3d_links_to_bbox(
            link_list,
            (
                bd_margin,
                bd_margin,
                bd_margin + output_tile_size,
                bd_margin + output_tile_size,
            ),
        )
    link_list = [
        LineString([(int(pt[0] + 0.5), int(pt[1] + 0.5)) for pt in curve])
        for curve in link_list
    ]

    return link_list
