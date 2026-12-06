from typing import List, Tuple, Union

import cv2
import numpy as np


def hyprune(
    skel_img: np.ndarray,
    size: int = 0,
    mask: Union[np.ndarray, None] = None,
    line_thickness: int = 5,
) -> Tuple:
    pruned_img = skel_img.copy()

    _, objects = segment_skeleton(skel_img)
    kept_segments = []
    removed_segments = []

    if size > 0:
        secondary_objects, _ = segment_sort(skel_img, objects)

        for i in range(0, len(secondary_objects)):
            if len(secondary_objects[i]) > size:
                kept_segments.append(secondary_objects[i])
            else:
                removed_segments.append(secondary_objects[i])

        removed_barbs = np.zeros(skel_img.shape[:2], np.uint8)
        cv2.drawContours(
            removed_barbs, removed_segments, -1, 255, 1, lineType=8
        )

        pruned_img = image_subtract(pruned_img, removed_barbs)
        pruned_img = _iterative_prune(pruned_img, 1)

    if mask is None:
        pruned_plot = np.zeros(skel_img.shape[:2], np.uint8)
    else:
        pruned_plot = mask.copy()
    pruned_plot = cv2.cvtColor(pruned_plot, cv2.COLOR_GRAY2RGB)
    pruned_obj, _ = _cv2_findcontours(bin_img=pruned_img)
    cv2.drawContours(
        pruned_plot,
        removed_segments,
        -1,
        (0, 0, 255),
        line_thickness,
        lineType=8,
    )
    cv2.drawContours(
        pruned_plot,
        pruned_obj,
        -1,
        (150, 150, 150),
        line_thickness,
        lineType=8,
    )

    segmented_img, segment_objects = segment_skeleton(pruned_img, mask)

    return pruned_img, segmented_img, segment_objects


def dilate(gray_img: np.ndarray, ksize: int, iter: int) -> np.ndarray:
    if ksize <= 1:
        raise ValueError("ksize needs to be greater than 1 to have an effect")

    kernel1 = int(ksize)
    kernel2 = np.ones((kernel1, kernel1), np.uint8)
    dil_img = cv2.dilate(src=gray_img, kernel=kernel2, iterations=iter)

    return dil_img


def _cv2_findcontours(bin_img: np.ndarray) -> Tuple:
    contours, hierarchy = cv2.findContours(
        np.copy(bin_img), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE
    )[-2:]

    return contours, hierarchy


def find_branch_pts(skel_img: np.ndarray) -> np.ndarray:
    t1 = np.array([[-1, 1, -1], [1, 1, 1], [-1, -1, -1]])
    t2 = np.array([[1, -1, 1], [-1, 1, -1], [1, -1, -1]])
    t3 = np.rot90(t1)
    t4 = np.rot90(t2)
    t5 = np.rot90(t3)
    t6 = np.rot90(t4)
    t7 = np.rot90(t5)
    t8 = np.rot90(t6)

    y1 = np.array([[1, -1, 1], [0, 1, 0], [0, 1, 0]])
    y2 = np.array([[-1, 1, -1], [1, 1, 0], [-1, 0, 1]])
    y3 = np.rot90(y1)
    y4 = np.rot90(y2)
    y5 = np.rot90(y3)
    y6 = np.rot90(y4)
    y7 = np.rot90(y5)
    y8 = np.rot90(y6)
    kernels = [t1, t2, t3, t4, t5, t6, t7, t8, y1, y2, y3, y4, y5, y6, y7, y8]

    branch_pts_img = np.zeros(skel_img.shape[:2], dtype=int)

    for kernel in kernels:
        branch_pts_img = np.logical_or(
            cv2.morphologyEx(
                skel_img,
                op=cv2.MORPH_HITMISS,
                kernel=kernel,
                borderType=cv2.BORDER_CONSTANT,
                borderValue=0,
            ),
            branch_pts_img,
        )

    branch_pts_img = branch_pts_img.astype(np.uint8) * 255
    return branch_pts_img


def image_subtract(gray_img1: np.ndarray, gray_img2: np.ndarray) -> np.ndarray:
    if len(np.shape(gray_img1)) != 2 or len(np.shape(gray_img2)) != 2:
        raise ValueError("Input image is not gray-scale")

    new_img = gray_img1.astype(np.float64) - gray_img2.astype(np.float64)
    new_img[np.where(new_img < 0)] = 0
    new_img = new_img.astype(np.uint8)
    return new_img


def color_palette(
    num: int,
    color_sequence: str = "sequential",
) -> List:
    if num <= 0:
        return []
    hues = np.linspace(0, 179, num, dtype=np.uint8).reshape(-1, 1, 1)
    hsv = np.concatenate(
        [
            hues,
            np.full_like(hues, 255),
            np.full_like(hues, 255),
        ],
        axis=2,
    )
    colors = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).reshape(num, 3).tolist()
    if color_sequence == "random":
        np.random.shuffle(colors)
    return colors


def segment_skeleton(
    skel_img: np.ndarray,
    mask: Union[np.ndarray, None] = None,
    line_thickness: int = 5,
) -> Tuple[np.ndarray, List]:
    bp = find_branch_pts(skel_img)
    bp = dilate(bp, 3, 1)

    segments = image_subtract(skel_img, bp)

    segment_objects, _ = _cv2_findcontours(bin_img=segments)
    rand_color = color_palette(num=len(segment_objects))

    if mask is None:
        segmented_img = skel_img.copy()
    else:
        segmented_img = mask.copy()

    segmented_img = cv2.cvtColor(segmented_img, cv2.COLOR_GRAY2RGB)
    for i, _ in enumerate(segment_objects):
        cv2.drawContours(
            segmented_img,
            segment_objects,
            i,
            rand_color[i],
            line_thickness,
            lineType=8,
        )

    return segmented_img, list(segment_objects)


def _find_tips(
    skel_img: np.ndarray,
    mask: Union[np.ndarray, None] = None,
    line_thickness: int = 5,
) -> Tuple[np.ndarray, List, List[str]]:
    endpoint1 = np.array([[-1, -1, -1], [-1, 1, -1], [0, 1, 0]])
    endpoint2 = np.array([[-1, -1, -1], [-1, 1, 0], [-1, 0, 1]])

    endpoint3 = np.rot90(endpoint1)
    endpoint4 = np.rot90(endpoint2)
    endpoint5 = np.rot90(endpoint3)
    endpoint6 = np.rot90(endpoint4)
    endpoint7 = np.rot90(endpoint5)
    endpoint8 = np.rot90(endpoint6)

    endpoints = [
        endpoint1,
        endpoint2,
        endpoint3,
        endpoint4,
        endpoint5,
        endpoint6,
        endpoint7,
        endpoint8,
    ]
    tip_img = np.zeros(skel_img.shape[:2], dtype=int)
    for endpoint in endpoints:
        tip_img = np.logical_or(
            cv2.morphologyEx(
                skel_img,
                op=cv2.MORPH_HITMISS,
                kernel=endpoint,
                borderType=cv2.BORDER_CONSTANT,
                borderValue=0,
            ),
            tip_img,
        )
    tip_img = tip_img.astype(np.uint8) * 255
    tip_objects, _ = _cv2_findcontours(bin_img=tip_img)

    if mask is None:
        dilated_skel = dilate(skel_img, line_thickness, 1)
        tip_plot = cv2.cvtColor(dilated_skel, cv2.COLOR_GRAY2RGB)

    else:
        mask_copy = mask.copy()
        tip_plot = cv2.cvtColor(mask_copy, cv2.COLOR_GRAY2RGB)
        skel_obj, skel_hier = _cv2_findcontours(bin_img=skel_img)
        cv2.drawContours(
            tip_plot,
            skel_obj,
            -1,
            (150, 150, 150),
            line_thickness,
            lineType=8,
            hierarchy=skel_hier,
        )

    tip_list = []
    tip_labels = []
    for i, tip in enumerate(tip_objects):
        x, y = tip.ravel()[:2]
        coord = (int(x), int(y))
        tip_list.append(coord)
        tip_labels.append(i)
        cv2.circle(tip_plot, (x, y), line_thickness, (0, 255, 0), -1)

    return tip_img, tip_list, tip_labels


def _logical_operation(
    bin_img1: np.ndarray, bin_img2: np.ndarray, operation: str
) -> np.ndarray:
    operations = {
        "and": cv2.bitwise_and,
        "or": cv2.bitwise_or,
        "xor": cv2.bitwise_xor,
    }
    if operation.lower() not in operations:
        raise ValueError(f"Operation '{operation}' is not supported!")
    mask = operations[operation.lower()](bin_img1, bin_img2)
    return mask


def segment_sort(
    skel_img: np.ndarray,
    objects: List,
    first_stem: bool = True,
) -> Tuple[List, List]:
    secondary_objects = []
    primary_objects = []
    tips_img, _, _ = _find_tips(skel_img)
    tips_img = dilate(tips_img, 3, 1)

    for i, cnt in enumerate(objects):
        segment_plot = np.zeros(skel_img.shape[:2], np.uint8)
        cv2.drawContours(segment_plot, objects, i, 255, 1, lineType=8)
        overlap_img = _logical_operation(segment_plot, tips_img, "and")

        if i == 0 and first_stem:
            primary_objects.append(cnt)

        else:
            if np.sum(overlap_img) > 0:
                secondary_objects.append(cnt)
            else:
                primary_objects.append(cnt)

    return secondary_objects, primary_objects


def _iterative_prune(skel_img: np.ndarray, size: int) -> np.ndarray:
    pruned_img = skel_img.copy()

    for _ in range(0, size):
        endpoints, _, _ = _find_tips(pruned_img)
        pruned_img = image_subtract(pruned_img, endpoints)

    return pruned_img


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
    skeleton: np.ndarray, mode: str = "end", junction_thre: int = 12
) -> Tuple[List[Tuple[int, int]], np.ndarray]:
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
