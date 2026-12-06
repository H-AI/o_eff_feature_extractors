from typing import Dict, List, Tuple, Union

import cv2
import numpy as np
import shapely
from shapely.geometry import LineString


INIT_SUBSAMPLE_STEP = 10


def random_color(N: int) -> tuple:
    color = np.random.randint(0, high=255, size=(N, 3))
    return [tuple(c.tolist()) for c in color]


def get_linestring_coords(line: shapely.geometry.LineString) -> List:
    simple_line = shapely.get_coordinates(line).tolist()
    return [(int(it[0] + 0.5), int(it[1] + 0.5)) for it in simple_line]


def show_one_link(
    feat: List,
    demo_img: np.ndarray,
    color: Tuple,
    node_color: Union[Tuple, None] = (255, 255, 255),
    line_thickness: int = 1,
) -> None:
    imh, imw = demo_img.shape[:2]
    for i in range(len(feat) - 1):
        start_point = feat[i]
        end_point = feat[i + 1]
        if max(start_point) >= max(imh, imw) or min(start_point) < 0:
            continue
        if max(end_point) >= max(imh, imw) or min(end_point) < 0:
            continue
        cv2.line(demo_img, start_point, end_point, color, line_thickness)
        if node_color is not None:
            demo_img[start_point[1], start_point[0]] = node_color


def show_links(
    rb_links: List,
    image_size: int = 1280,
    study_image: Union[None, np.ndarray] = None,
    show_nodes: bool = False,
    line_thickness: int = 1,
) -> np.ndarray:
    COLORS = random_color(len(rb_links))
    if study_image is None:
        study_image = np.zeros((image_size, image_size, 3), dtype=np.uint8)

    for iid, inst in enumerate(rb_links):
        if isinstance(inst, LineString):
            inst = get_linestring_coords(inst)
        color = COLORS[iid]
        node_color = (255, 255, 255) if show_nodes else None
        show_one_link(
            inst,
            study_image,
            color,
            node_color=node_color,
            line_thickness=line_thickness,
        )
        loc = inst[len(inst) // 2]
        cv2.putText(
            study_image,
            str(iid),
            loc,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1,
        )
    return study_image


def get_next_point(mask, point, point_value: int = 255):
    row, col = mask.shape[:2]

    x, y = point
    for dy in [-1, 0, 1]:
        y_p = y + dy
        for dx in [-1, 0, 1]:
            x_p = x + dx

            if dx == 0 and dy == 0:
                continue

            if (
                0 <= x_p < col
                and 0 <= y_p < row
                and mask[y_p, x_p] == point_value
            ):
                return (x_p, y_p)

    return None


def smart_subsample_links_3d(
    links_3d: List[List[Tuple[float, float, float]]], step: int = 5
) -> List[List[Tuple[float, float, float]]]:
    def _subsample(
        curve: List[Tuple[float, float, float]], s: int
    ) -> List[Tuple[float, float, float]]:
        n = len(curve)
        tail_anchor = n - 1 - s
        if tail_anchor < s:
            indices = list(range(0, n, s))
            if indices[-1] != n - 1:
                indices.append(n - 1)
            return [curve[i] for i in indices]
        indices = list(range(0, tail_anchor + 1, s))
        if indices[-1] < tail_anchor:
            indices.append(tail_anchor)
        indices.append(n - 1)
        return [curve[i] for i in indices]

    subsampled_links: List[List[Tuple[float, float, float]]] = []
    for curve_xyz in links_3d:
        if len(curve_xyz) > step + 1:
            subsampled_links.append(_subsample(curve_xyz, step))
        elif len(curve_xyz) > 5:
            subsampled_links.append(_subsample(curve_xyz, 2))
        else:
            subsampled_links.append(curve_xyz)
    return subsampled_links


def count_valid_neighbors(mask, point, point_value: int = 255):
    row, col = mask.shape[:2]

    x, y = point
    count = 0
    for dy in [-1, 0, 1]:
        y_p = y + dy
        for dx in [-1, 0, 1]:
            x_p = x + dx

            if dx == 0 and dy == 0:
                continue

            if (
                0 <= x_p < col
                and 0 <= y_p < row
                and mask[y_p, x_p] == point_value
            ):
                count += 1

    return count


def get_single_link(mask, keypoint, mask_value=255):
    count = count_valid_neighbors(mask, keypoint, point_value=mask_value)
    if count > 2:
        raise ValueError(
            f"//E: keypoint {keypoint} have more than 2 valid neighbors!"
        )

    link = [keypoint]
    mask[keypoint[1], keypoint[0]] = 0

    next_point = get_next_point(mask, keypoint, point_value=mask_value)
    while next_point is not None:
        link.append(next_point)
        mask[next_point[1], next_point[0]] = 0
        next_point = get_next_point(mask, next_point, point_value=mask_value)

    next_point = get_next_point(mask, keypoint, point_value=mask_value)
    backward = []
    while next_point is not None:
        backward.append(next_point)
        mask[next_point[1], next_point[0]] = 0
        next_point = get_next_point(mask, next_point, point_value=mask_value)

    backward.reverse()
    link = backward + link

    return link


def get_key_points(
    skeleton, mode="end", junction_thre: int = 12
) -> Tuple[List, np.ndarray]:
    skel = cv2.threshold(skeleton, 0, 1, cv2.THRESH_BINARY)[-1]

    kernel = np.uint8([[1, 1, 1], [1, 10, 1], [1, 1, 1]])
    filtered = cv2.filter2D(skel, -1, kernel, borderType=cv2.BORDER_CONSTANT)

    point_mask = np.zeros_like(skel)
    if mode == "end":
        point_mask[filtered == 11] = 255
    else:
        point_mask[filtered > junction_thre] = 255

    point_list = []
    for y, x in np.argwhere(point_mask == 255):
        point_list.append((x, y))

    return point_list, point_mask


def subgroup_ln_parsing_3d(
    inst_idx: np.ndarray,
    inst_map: np.ndarray,
    min_link_pixels: int = 5,
    dev_mode: bool = False,
    verbose: bool = False,
) -> Dict:
    link_groups_2d = []
    link_groups_3d = []
    primitive_groups = []
    closed_link_3d = []

    show_subgroup = True
    for ii in inst_idx:
        inst_mask = (inst_map == ii).astype(np.uint8) * 255
        if dev_mode and show_subgroup:
            cv2.imshow("inst-mask", inst_mask)

        junc_pts = get_key_points(inst_mask, mode="junction")[0]
        for it in junc_pts:
            inst_mask[it[1], it[0]] = 0
        if dev_mode and show_subgroup:
            cv2.imshow("inst-mask-breakout", inst_mask)

        init_dense_links = []
        while inst_mask.max() > 0:
            qua_idx = np.where(inst_mask == 255)
            coords = np.stack((qua_idx[1], qua_idx[0]), axis=1)
            coords = [tuple(it) for it in coords.tolist()]

            pt = coords[0]
            init_dense_links.append(get_single_link(inst_mask, pt))

        primitive_groups.extend(init_dense_links)

        init_dense_links = [
            it for it in init_dense_links if len(it) >= min_link_pixels
        ]
        if len(init_dense_links) == 0:
            continue

        non_trim_ids = []
        for li, link in enumerate(init_dense_links):
            link2d = np.array(link, dtype=float)
            d_terminal = np.linalg.norm(link2d[0] - link2d[-1])
            is_self_closed = d_terminal < 15.0
            if is_self_closed:
                non_trim_ids.append(li)
        trim_links = [
            lk
            for li, lk in enumerate(init_dense_links)
            if li not in non_trim_ids
        ]

        closed_link_2d = [init_dense_links[li] for li in non_trim_ids]

        dense_links = trim_links

        if len(dense_links + closed_link_2d) == 0:
            continue
        link_groups_2d.append(dense_links)

        if dev_mode and show_subgroup:
            image_size = inst_map.shape[0]
            demo_simplified = show_links(
                dense_links, image_size=image_size, show_nodes=True
            )
            cv2.imshow("subgroup removed curvy links", demo_simplified)
            cv2.waitKey()

        dense_links_3d = []
        for curve_xy in dense_links:
            curve_xyz = [(pt[0], pt[1], float("nan")) for pt in curve_xy]
            dense_links_3d.append(curve_xyz)
        link_groups_3d.append(dense_links_3d)

        dense_closed_3d = []
        for curve_xy in closed_link_2d:
            curve_xyz = [(pt[0], pt[1], float("nan")) for pt in curve_xy]
            dense_closed_3d.append(curve_xyz)
        closed_link_3d.extend(dense_closed_3d)

    subgroup_link_data = {
        "primitive_groups": primitive_groups,
        "link_groups": link_groups_2d,
        "link_groups_3d": link_groups_3d,
        "closed_link_3d": closed_link_3d,
    }
    return subgroup_link_data


def instances_to_ln_3d(
    inst_idx: np.ndarray,
    inst_map: np.ndarray,
    sort_links: bool = False,
) -> List:
    parsing_dev_mode = False
    link_groups_data = subgroup_ln_parsing_3d(
        inst_idx,
        inst_map,
        dev_mode=parsing_dev_mode,
        verbose=False,
    )

    link_groups_3d = link_groups_data["link_groups_3d"]
    closed_link_3d = link_groups_data["closed_link_3d"]
    global_merged_links_3d = []
    del link_groups_data

    global_merged_links_3d = [
        link for group in link_groups_3d for link in group
    ]
    link_list = smart_subsample_links_3d(
        global_merged_links_3d, step=INIT_SUBSAMPLE_STEP
    )

    link_list += smart_subsample_links_3d(
        closed_link_3d, step=INIT_SUBSAMPLE_STEP
    )

    if sort_links:
        link_list = sorted(link_list, key=lambda x: len(x), reverse=True)

    return link_list
