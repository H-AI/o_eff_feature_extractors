import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _wrap_to_pi(dtheta: np.ndarray) -> np.ndarray:
    return (dtheta + np.pi) % (2 * np.pi) - np.pi


def curviness_windowed_auto(
    points,
    preferred_window: int = 5,
    min_turn_samples: int = 10,
    min_window: int = 1,
    eps: float = 1e-12,
    in_degrees: bool = True,
):
    P = np.asarray(points, dtype=float)
    if P.ndim != 2 or P.shape[1] != 2:
        raise ValueError("points must have shape (N, 2)")

    N = P.shape[0]
    if N < 2:
        return dict(
            N=N,
            window_used=0,
            reliable=False,
            arc_length=0.0,
            chord_length=0.0,
            sinuosity=1.0,
            total_abs_turn=0.0,
            mean_abs_curvature=0.0,
            num_tangents=0,
            num_turns=0,
        )

    V = P[1:] - P[:-1]
    seg = np.linalg.norm(V, axis=1)
    arc = float(seg.sum())
    chord = float(np.linalg.norm(P[-1] - P[0]))
    sinu = float(arc / max(chord, eps))

    max_w_for_k = int(np.floor((N - min_turn_samples - 1) / 2))
    w = min(preferred_window, max_w_for_k)

    w = max(w, min_window)
    while w >= min_window and (N - 2 * w - 1) < 1:
        w -= 1

    if w < min_window:
        return dict(
            N=N,
            window_used=0,
            reliable=False,
            arc_length=arc,
            chord_length=chord,
            sinuosity=sinu,
            total_abs_turn=0.0,
            mean_abs_curvature=0.0,
            num_tangents=0,
            num_turns=0,
        )

    idx = np.arange(w, N - w)
    T = P[idx + w] - P[idx - w]
    theta = np.unwrap(np.arctan2(T[:, 1], T[:, 0]))

    dtheta = _wrap_to_pi(theta[1:] - theta[:-1])
    total_abs_turn = float(np.sum(np.abs(dtheta)))
    if in_degrees:
        total_abs_turn = np.degrees(total_abs_turn)
    mean_abs_curv = float(total_abs_turn / max(arc, eps))

    M = int(len(theta))
    K = int(len(dtheta))

    reliable = K >= min_turn_samples

    return dict(
        N=N,
        window_used=int(w),
        reliable=bool(reliable),
        arc_length=arc,
        chord_length=chord,
        sinuosity=sinu,
        total_abs_turn=total_abs_turn,
        mean_abs_curvature=mean_abs_curv,
        num_tangents=M,
        num_turns=K,
    )


@dataclass
class CurvyConfig:
    window: int = 40
    ratio_thresh: float = 1.25
    chord_max: float = 80.0
    min_window_len: float = 30.0

    max_frac: float = 0.35
    ratio_min: float = 1.35
    min_L: float = 35.0
    max_D: float = 120.0

    dot_min: float = 0.30

    min_points_per_piece: int = 6


def _bresenham_line(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    x0, y0 = map(int, map(round, p0.tolist()))
    x1, y1 = map(int, map(round, p1.tolist()))

    pts: List[Tuple[int, int]] = []
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy

    x, y = x0, y0
    while True:
        pts.append((x, y))
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy

    return np.asarray(pts, dtype=float)


def _boundary_tangent_dot(pts: np.ndarray, i: int, j: int) -> float:
    n = len(pts)
    if n < 2:
        return 1.0

    if i > 0:
        v_in = pts[i] - pts[i - 1]
    else:
        v_in = pts[min(n - 1, i + 1)] - pts[i]

    if j < n - 1:
        v_out = pts[j + 1] - pts[j]
    else:
        v_out = pts[j] - pts[max(0, j - 1)]

    vin = v_in / (np.linalg.norm(v_in) + 1e-9)
    vout = v_out / (np.linalg.norm(v_out) + 1e-9)
    return float(vin @ vout)


def _detect_candidate_ranges(
    pts: np.ndarray, cfg: CurvyConfig
) -> List[Tuple[int, int]]:
    pts = np.asarray(pts, dtype=float)
    n = len(pts)
    if n < 3:
        return []

    seglen = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seglen)])

    def arclen(i: int, j: int) -> float:
        if j <= i:
            return 0.0
        return float(cum[j] - cum[i])

    half = max(1, cfg.window // 2)
    marked = np.zeros(n, dtype=bool)

    for c in range(n):
        i = max(0, c - half)
        j = min(n - 1, c + half)
        L = arclen(i, j)
        if L < cfg.min_window_len:
            continue
        D = float(np.linalg.norm(pts[j] - pts[i]))
        if D < 1e-6:
            continue
        ratio = L / D
        if ratio > cfg.ratio_thresh and D < cfg.chord_max:
            marked[c] = True

    if not marked.any():
        return []

    idx = np.where(marked)[0]

    groups: List[Tuple[int, int]] = []
    s = int(idx[0])
    prev = int(idx[0])
    for t in idx[1:]:
        t = int(t)
        if t == prev + 1:
            prev = t
        else:
            groups.append((s, prev))
            s, prev = t, t
    groups.append((s, prev))

    ranges: List[Tuple[int, int]] = []
    for a, b in groups:
        i = max(0, a - half)
        j = min(n - 1, b + half)
        ranges.append((i, j))

    ranges.sort()
    merged: List[Tuple[int, int]] = []
    for i, j in ranges:
        if not merged or i > merged[-1][1] + 1:
            merged.append((i, j))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], j))

    return merged


def _segment_metrics(
    pts: np.ndarray, i: int, j: int
) -> Tuple[float, float, float]:
    seg = pts[i : j + 1]
    L = float(np.sum(np.linalg.norm(np.diff(seg, axis=0), axis=1)))
    D = float(np.linalg.norm(seg[-1] - seg[0]))
    ratio = L / (D + 1e-9)
    return L, D, ratio


def _filter_bizarre_ranges(
    pts: np.ndarray, ranges: List[Tuple[int, int]], cfg: CurvyConfig
) -> List[Tuple[int, int]]:
    if not ranges:
        return []

    pts = np.asarray(pts, dtype=float)
    totalL = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))) + 1e-9
    keep: List[Tuple[int, int]] = []

    for i, j in ranges:
        L, D, ratio = _segment_metrics(pts, i, j)
        frac = L / totalL
        dot = _boundary_tangent_dot(pts, i, j)

        ok = (
            L >= cfg.min_L
            and frac <= cfg.max_frac
            and ratio >= cfg.ratio_min
            and D <= cfg.max_D
            and dot >= cfg.dot_min
        )
        if ok:
            keep.append((i, j))

    return keep


def _apply_fix_once(
    pts: np.ndarray, bad_ranges: List[Tuple[int, int]]
) -> np.ndarray:
    pts = np.asarray(pts, dtype=float)
    n = len(pts)
    if n < 2 or not bad_ranges:
        return pts

    bad_ranges = sorted(bad_ranges)
    out_parts: List[np.ndarray] = []
    cur = 0

    for i, j in bad_ranges:
        if i == 0:
            cur = max(cur, j + 1)
            continue

        if i > cur:
            out_parts.append(pts[cur:i])

        if j >= n - 1:
            cur = n
            break

        bridge = _bresenham_line(pts[i], pts[j])
        out_parts.append(bridge)
        cur = j + 1

    if cur < n:
        out_parts.append(pts[cur:])

    out = np.vstack([p for p in out_parts if len(p) > 0])

    if len(out) >= 2:
        diff = np.diff(out, axis=0)
        mask = np.ones(len(out), dtype=bool)
        mask[1:] = np.any(np.abs(diff) > 1e-9, axis=1)
        out = out[mask]

    return out


def _split_by_ranges(
    pts: np.ndarray, bad_ranges: List[Tuple[int, int]], min_points: int
) -> List[np.ndarray]:
    n = len(pts)
    if n == 0:
        return []
    if not bad_ranges:
        return [pts]

    bad_ranges = sorted(bad_ranges)

    merged = []
    for i, j in bad_ranges:
        i = max(0, int(i))
        j = min(n - 1, int(j))
        if i > j:
            continue
        if not merged or i > merged[-1][1] + 1:
            merged.append((i, j))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], j))

    pieces = []
    cur = 0
    for i, j in merged:
        if i > cur:
            seg = pts[cur:i]
            if len(seg) >= min_points:
                pieces.append(seg)
        cur = j + 1

    if cur < n:
        seg = pts[cur:n]
        if len(seg) >= min_points:
            pieces.append(seg)

    return pieces


def split_curvy_segments(
    polyline: List[Tuple[float, float]], cfg: CurvyConfig
) -> Tuple[List[np.ndarray], List[Tuple[int, int]]]:
    pts = np.asarray(polyline, dtype=float)
    if len(pts) < 2:
        return [pts], []

    cand = _detect_candidate_ranges(pts, cfg)
    bad = _filter_bizarre_ranges(pts, cand, cfg)

    pieces = _split_by_ranges(pts, bad, min_points=cfg.min_points_per_piece)
    if not pieces:
        pieces = [pts]

    return pieces, bad


def remove_curvy_segments(
    polyline: List[Tuple[float, float]], cfg: CurvyConfig, max_iters: int = 3
) -> np.ndarray:
    pts = np.asarray(polyline, dtype=float)
    for _ in range(max_iters):
        cand = _detect_candidate_ranges(pts, cfg)
        bad = _filter_bizarre_ranges(pts, cand, cfg)
        if not bad:
            break
        pts = _apply_fix_once(pts, bad)

    return pts


def dense_link_sanitation(
    curves: List[List[Tuple[float, float]]],
    mode: str = "split",
    verbose: bool = False,
) -> List[List[Tuple[int, int]]]:
    cfg = CurvyConfig(
        ratio_thresh=1.35,
        ratio_min=1.50,
        dot_min=0.60,
        min_L=60.0,
        min_window_len=45.0,
        chord_max=60.0,
        max_D=90.0,
    )
    cleaned_links = []
    for li, link in enumerate(curves):
        if mode == "split":
            pieces, bad_ranges = split_curvy_segments(link, cfg)
            for pi, piece in enumerate(pieces):
                cleaned_links.append(piece.astype(int).tolist())
        else:
            cleaned = remove_curvy_segments(link, cfg, max_iters=3)
            cleaned_links.append(cleaned.astype(int).tolist())
    return cleaned_links


@dataclass
class TurnConfig:
    angle_thresh_deg: float = 50.0
    k: int = 6
    min_disp: float = 2.0
    merge_gap: int = 3
    exclude_pad: int = 4
    min_points_per_piece: int = 6


def _turn_angles(points: np.ndarray, cfg: TurnConfig) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    ang = np.full(n, np.nan, dtype=float)
    k = int(cfg.k)

    if n < 2 * k + 1:
        return ang

    for i in range(k, n - k):
        v1 = pts[i] - pts[i - k]
        v2 = pts[i + k] - pts[i]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < cfg.min_disp or n2 < cfg.min_disp:
            continue
        c = float(np.dot(v1, v2) / (n1 * n2))
        c = max(-1.0, min(1.0, c))
        ang[i] = math.degrees(math.acos(c))
    return ang


def _group_indices(idxs: np.ndarray, merge_gap: int) -> List[Tuple[int, int]]:
    if len(idxs) == 0:
        return []
    idxs = np.asarray(sorted(map(int, idxs)))
    groups: List[Tuple[int, int]] = []
    s = int(idxs[0])
    prev = int(idxs[0])
    for t in idxs[1:]:
        t = int(t)
        if t <= prev + merge_gap:
            prev = t
        else:
            groups.append((s, prev))
            s, prev = t, t
    groups.append((s, prev))
    return groups


def _merge_ranges(ranges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not ranges:
        return []
    ranges = sorted((int(a), int(b)) for a, b in ranges)
    merged: List[Tuple[int, int]] = []
    for a, b in ranges:
        if not merged or a > merged[-1][1] + 1:
            merged.append((a, b))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
    return merged


def detect_turning_sections(
    points: np.ndarray, cfg: TurnConfig
) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    ang = _turn_angles(pts, cfg)

    high = np.where(ang > cfg.angle_thresh_deg)[0]
    raw_sections = _group_indices(high, cfg.merge_gap)

    pad = int(cfg.exclude_pad)
    expanded = []
    for a, b in raw_sections:
        a2 = max(0, a - pad)
        b2 = min(n - 1, b + pad)
        if a2 <= b2:
            expanded.append((a2, b2))

    turning_sections = _merge_ranges(expanded)
    return turning_sections, ang


def split_polyline_excluding_sections(
    points: np.ndarray,
    sections: List[Tuple[int, int]],
    min_points_per_piece: int,
) -> List[np.ndarray]:
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    if n == 0:
        return []
    if not sections:
        return [pts]

    sections = _merge_ranges([(max(0, a), min(n - 1, b)) for a, b in sections])

    pieces: List[np.ndarray] = []
    cur = 0
    for a, b in sections:
        if a > cur:
            piece = pts[cur:a]
            if len(piece) >= min_points_per_piece:
                pieces.append(piece)
        cur = b + 1

    if cur < n:
        piece = pts[cur:]
        if len(piece) >= min_points_per_piece:
            pieces.append(piece)

    return pieces if pieces else [pts]


def _representative_indices(
    sections: List[Tuple[int, int]], ang: np.ndarray
) -> List[int]:
    reps: List[int] = []
    n = len(ang)
    for a, b in sections:
        a = max(0, a)
        b = min(n - 1, b)
        idx = np.arange(a, b + 1, dtype=int)
        valid = idx[~np.isnan(ang[idx])]
        if len(valid) == 0:
            reps.append((a + b) // 2)
        else:
            reps.append(int(valid[np.argmax(ang[valid])]))
    return reps


def split_polyline_at_corner(
    curves: List[List[Tuple[int, int]]],
    verbose: bool = False,
) -> List[List[Tuple[int, int]]]:
    turning_angle = 50.0
    direction_gap: int = 6
    min_disp: float = 2.0
    merge_gap: int = 3
    min_points_per_piece: int = 6
    exclude_pad: int = 4

    cfg = TurnConfig(
        angle_thresh_deg=turning_angle,
        k=direction_gap,
        min_disp=min_disp,
        merge_gap=merge_gap,
        exclude_pad=exclude_pad,
        min_points_per_piece=min_points_per_piece,
    )

    collected_pieces: List[List[Tuple[int, int]]] = []
    for pi, link in enumerate(curves):
        pts = np.asarray(link, dtype=float)
        sections, ang = detect_turning_sections(pts, cfg)
        pieces = split_polyline_excluding_sections(
            pts, sections, cfg.min_points_per_piece
        )
        pieces = [p.astype(int).tolist() for p in pieces]
        collected_pieces.extend(pieces)

    return collected_pieces


@dataclass
class TrimConfig:
    g: int = 8

    principal_span: int = 50
    tail_probe: int = 18

    base_angle_thresh_deg: float = 15.0
    robust_k: float = 3.0

    mask_window: int = 7
    mask_frac: float = 0.6

    max_tail_frac: float = 0.18
    min_tail_points: int = 6
    min_keep_points: int = 12

    enable_kink_cleanup: bool = True
    kink_gap: int = 4
    kink_angle_thresh_deg: float = 40.0
    kink_search_span: int = 25
    kink_max_tail_frac: float = 0.12
    kink_min_tail_points: int = 3

    trim_start: bool = True
    trim_end: bool = True

    max_points_for_trimming: int = 30


def _dedup_consecutive(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    if len(pts) <= 1:
        return pts
    diff = np.diff(pts, axis=0)
    keep = np.ones(len(pts), dtype=bool)
    keep[1:] = np.any(np.abs(diff) > 1e-9, axis=1)
    return pts[keep]


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12
    return v / n


def _angle_deg_between(u: np.ndarray, v: np.ndarray) -> float:
    c = float(
        np.dot(u, v)
        / ((np.linalg.norm(u) + 1e-12) * (np.linalg.norm(v) + 1e-12))
    )
    c = max(-1.0, min(1.0, c))
    return float(math.degrees(math.acos(c)))


def _circular_mean(dirs: np.ndarray) -> Optional[np.ndarray]:
    if dirs.size == 0:
        return None
    m = np.mean(dirs, axis=0)
    nm = float(np.linalg.norm(m))
    if nm < 1e-9:
        return None
    return m / nm


def _robust_threshold(angles: np.ndarray, base: float, k: float) -> float:
    angles = np.asarray(angles, dtype=float)
    angles = angles[np.isfinite(angles)]
    if len(angles) == 0:
        return base
    med = float(np.median(angles))
    mad = float(np.median(np.abs(angles - med))) + 1e-9
    return max(base, med + k * mad)


def _compute_dirs_longstep(pts: np.ndarray, g: int) -> Tuple[np.ndarray, int]:
    n = len(pts)
    g = int(max(1, min(g, max(1, n - 2))))
    if n <= g:
        return np.zeros((0, 2), dtype=float), g
    v = pts[g:] - pts[:-g]
    return _normalize(v), g


def _smooth_bool_mask(mask: np.ndarray, win: int, frac: float) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    if win <= 1:
        return mask
    win = int(win)
    if win % 2 == 0:
        win += 1
    k = win // 2
    x = mask.astype(float)
    xpad = np.pad(x, (k, k), mode="edge")
    kernel = np.ones(win, dtype=float) / float(win)
    sm = np.convolve(xpad, kernel, mode="valid")
    return sm >= float(frac)


def _tail_run_suffix(
    mask: np.ndarray, max_len: int
) -> Optional[Tuple[int, int]]:
    n = len(mask)
    if n == 0 or not bool(mask[-1]):
        return None
    i = n - 1
    end = i
    while i >= 0 and bool(mask[i]):
        i -= 1
    start = i + 1
    if end - start + 1 > max_len:
        return None
    return start, end


def _tail_run_prefix(
    mask: np.ndarray, max_len: int
) -> Optional[Tuple[int, int]]:
    n = len(mask)
    if n == 0 or not bool(mask[0]):
        return None
    i = 0
    start = 0
    while i < n and bool(mask[i]):
        i += 1
    end = i - 1
    if end - start + 1 > max_len:
        return None
    return start, end


def _turn_angles_points(pts: np.ndarray, gap: int) -> np.ndarray:
    pts = np.asarray(pts, dtype=float)
    n = len(pts)
    gap = int(max(1, min(gap, max(1, n // 4))))
    ang = np.full(n, np.nan, dtype=float)
    if n < 2 * gap + 1:
        return ang

    for i in range(gap, n - gap):
        v1 = pts[i] - pts[i - gap]
        v2 = pts[i + gap] - pts[i]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-9 or n2 < 1e-9:
            continue
        c = float(np.dot(v1, v2) / (n1 * n2))
        c = max(-1.0, min(1.0, c))
        ang[i] = math.degrees(math.acos(c))
    return ang


def _micro_kink_cleanup(
    pts: np.ndarray, cfg: TrimConfig, dbg: Dict[str, Any]
) -> Tuple[np.ndarray, Dict[str, Any]]:
    pts = np.asarray(pts, dtype=float)
    n = len(pts)
    if n < cfg.min_keep_points + 2:
        return pts, dbg

    ang = _turn_angles_points(pts, cfg.kink_gap)
    span = int(min(cfg.kink_search_span, max(1, n - 1)))
    max_tail_pts = max(
        cfg.kink_min_tail_points, int(math.ceil(cfg.kink_max_tail_frac * n))
    )

    if cfg.trim_end:
        lo = max(0, n - span)
        hi = n
        window_idx = np.arange(lo, hi, dtype=int)
        valid = window_idx[np.isfinite(ang[window_idx])]
        if len(valid) > 0:
            i_star = int(valid[np.argmax(ang[valid])])
            if float(ang[i_star]) >= cfg.kink_angle_thresh_deg:
                tail_len = n - (i_star + 1)
                if cfg.kink_min_tail_points <= tail_len <= max_tail_pts:
                    dbg["kink_trim_end"] = {
                        "kink_idx": i_star,
                        "kink_angle_deg": float(ang[i_star]),
                        "tail_len": int(tail_len),
                    }
                    pts = pts[: i_star + 1]
                    n = len(pts)
                    ang = _turn_angles_points(pts, cfg.kink_gap)

    if cfg.trim_start:
        lo = 0
        hi = min(n, span)
        window_idx = np.arange(lo, hi, dtype=int)
        valid = window_idx[np.isfinite(ang[window_idx])]
        if len(valid) > 0:
            i_star = int(valid[np.argmax(ang[valid])])
            if float(ang[i_star]) >= cfg.kink_angle_thresh_deg:
                head_len = i_star
                if cfg.kink_min_tail_points <= head_len <= max_tail_pts:
                    dbg["kink_trim_start"] = {
                        "kink_idx": i_star,
                        "kink_angle_deg": float(ang[i_star]),
                        "head_len": int(head_len),
                    }
                    pts = pts[i_star:]
    return pts, dbg


def trim_terminal_deviation(
    points_xy: np.ndarray, cfg: TrimConfig
) -> Tuple[np.ndarray, Dict[str, Any]]:
    pts = _dedup_consecutive(np.asarray(points_xy, dtype=float))
    n = len(pts)
    dbg: Dict[str, Any] = {
        "trim_start": False,
        "trim_end": False,
        "start_cut": 0,
        "end_cut": n,
    }

    if n < max(cfg.min_keep_points, 2 * cfg.g + 3):
        return pts, dbg

    dirs, g = _compute_dirs_longstep(pts, cfg.g)
    m = len(dirs)
    if m < 10:
        return pts, dbg

    max_tail_dir_len = max(1, int(cfg.max_tail_frac * m))
    start_cut = 0
    end_cut = n

    if cfg.trim_end:
        band_end = m - 1 - cfg.tail_probe
        band_start = max(0, band_end - cfg.principal_span + 1)
        if band_end >= band_start:
            principal_end = _circular_mean(dirs[band_start : band_end + 1])
            if principal_end is not None:
                angles = np.array(
                    [_angle_deg_between(d, principal_end) for d in dirs],
                    dtype=float,
                )
                thresh = _robust_threshold(
                    angles[band_start : band_end + 1],
                    cfg.base_angle_thresh_deg,
                    cfg.robust_k,
                )

                dev = angles > thresh
                dev_s = _smooth_bool_mask(dev, cfg.mask_window, cfg.mask_frac)

                run = _tail_run_suffix(dev_s, max_tail_dir_len)
                if run is not None:
                    a, b = run
                    cut = a
                    if (
                        n - cut
                    ) >= cfg.min_tail_points and cut >= cfg.min_keep_points:
                        end_cut = min(end_cut, cut)
                        dbg.update(
                            {
                                "trim_end": True,
                                "end_thresh_deg": float(thresh),
                                "end_run_dir_idx": (int(a), int(b)),
                                "end_cut_point_idx": int(cut),
                            }
                        )

    if cfg.trim_start:
        band_start = min(cfg.tail_probe, m - 1)
        band_end = min(m - 1, band_start + cfg.principal_span - 1)
        if band_end >= band_start:
            principal_start = _circular_mean(dirs[band_start : band_end + 1])
            if principal_start is not None:
                angles = np.array(
                    [_angle_deg_between(d, principal_start) for d in dirs],
                    dtype=float,
                )
                thresh = _robust_threshold(
                    angles[band_start : band_end + 1],
                    cfg.base_angle_thresh_deg,
                    cfg.robust_k,
                )

                dev = angles > thresh
                dev_s = _smooth_bool_mask(dev, cfg.mask_window, cfg.mask_frac)

                run = _tail_run_prefix(dev_s, max_tail_dir_len)
                if run is not None:
                    a, b = run
                    cut = b + g
                    if (
                        cut >= cfg.min_tail_points
                        and (n - cut) >= cfg.min_keep_points
                    ):
                        start_cut = max(start_cut, cut)
                        dbg.update(
                            {
                                "trim_start": True,
                                "start_thresh_deg": float(thresh),
                                "start_run_dir_idx": (int(a), int(b)),
                                "start_cut_point_idx": int(cut),
                            }
                        )

    if end_cut <= start_cut + 1:
        return pts, dbg

    start_trim_len = start_cut
    end_trim_len = n - end_cut

    if start_trim_len > cfg.max_points_for_trimming:
        start_cut = 0

    if end_trim_len > cfg.max_points_for_trimming:
        end_cut = n

    if start_cut == 0 and end_cut == n:
        dbg.update(
            {
                "start_cut": 0,
                "end_cut": n,
                "n_in": n,
                "n_out": n,
                "g_used": int(g),
            }
        )
        dbg["n_final"] = n
        return pts, dbg

    trimmed = pts[int(start_cut) : int(end_cut)]
    dbg.update(
        {
            "start_cut": int(start_cut),
            "end_cut": int(end_cut),
            "n_in": int(n),
            "n_out": int(len(trimmed)),
            "g_used": int(g),
        }
    )

    if cfg.enable_kink_cleanup and len(trimmed) >= cfg.min_keep_points:
        trimmed2, dbg2 = _micro_kink_cleanup(trimmed, cfg, dbg)
        dbg = dbg2
        trimmed = trimmed2

    dbg["n_final"] = int(len(trimmed))
    return trimmed, dbg


def trim_link_terminals(
    curves: List[List[Tuple[int, int]]],
) -> List[List[Tuple[int, int]]]:
    cfg = TrimConfig()
    trimmed_curves = []
    for pts_list in curves:
        pts = np.asarray(pts_list, dtype=float)

        trimmed, _ = trim_terminal_deviation(pts, cfg)
        trimmed_curves.append(trimmed.astype(int).tolist())
    return trimmed_curves
