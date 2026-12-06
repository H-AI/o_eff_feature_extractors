import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import numpy.typing as npt
from scipy.spatial import cKDTree

INIT_SUBSAMPLE_STEP = 10


DEFAULT_K_TANGENT = 6
DEFAULT_BRIDGE_SCALE = 0.6
DEFAULT_MIN_BRIDGE_INTERIOR_POINTS = 3
DEFAULT_USE_MUTUAL_NN = True


@dataclass
class MergeProfile2D:
    gap_factor: float = 0.0
    max_gap_xy: float = 30.0
    max_angle_deg: float = 16.0
    max_tangent_angle_deg: float = 20.0

    long_max_gap_xy: float = 65.0
    long_max_angle_deg: float = 13.0
    long_max_tangent_angle_deg: float = 12.0

    k_tan: int = 6
    angle_free_xy: float = 0.0
    angle_ramp_xy: float = 10.0
    max_angle_close_deg: float = 25.0

    elong_max_gap_xy: float = 135.0
    elong_max_angle_deg: float = 6.0
    elong_max_tangent_angle_deg: float = 9.0

    self_closed_gap: float = 3.0
    self_closed_gap_long: float = 9.0
    long_num_nodes: int = 50


@dataclass
class MergeProfile:
    name: str = "standard"
    merge_2d: MergeProfile2D = field(default_factory=MergeProfile2D)


def links_3d_tolist(
    links_3d: List[npt.NDArray], reudce_digital_precision: bool = True
) -> List[List[Tuple[float, float, float]]]:
    link_3d_list: List[List[Tuple[float, float, float]]] = []
    for curve_xyz in links_3d:
        if not isinstance(curve_xyz, np.ndarray):
            curve_xyz = np.asarray(curve_xyz, dtype=float)
        assert curve_xyz.shape[1] == 3, "Each link must have shape (N, 3)"
        if reudce_digital_precision:
            curve_xyz = np.round(curve_xyz, decimals=3)
        link_3d_list.append([tuple(point) for point in curve_xyz.tolist()])
    return link_3d_list


def subsample_links_3d(
    links_3d: List[List[Tuple[float, float, float]]], step: int = 2
) -> List[List[Tuple[float, float, float]]]:
    subsampled_links: List[List[Tuple[float, float, float]]] = []
    for curve_xyz in links_3d:
        if len(curve_xyz) > step + 1:
            subsampled_links.append(curve_xyz[::step])
        elif len(curve_xyz) > 5:
            subsampled_links.append(curve_xyz[::2])
        else:
            subsampled_links.append(curve_xyz)
    return subsampled_links


def _unit(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < eps:
        return np.zeros_like(v)
    return v / n


def _angle_deg_xy(a: np.ndarray, b: np.ndarray) -> float:
    a2 = np.asarray(a[:2], dtype=float)
    b2 = np.asarray(b[:2], dtype=float)
    na = float(np.linalg.norm(a2))
    nb = float(np.linalg.norm(b2))
    if na == 0.0 or nb == 0.0:
        return 180.0
    c = float(np.clip(np.dot(a2, b2) / (na * nb), -1.0, 1.0))
    return math.degrees(math.acos(c))


def _median_step_xy(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    d = np.linalg.norm(points[1:, :2] - points[:-1, :2], axis=1)
    return float(np.median(d)) if len(d) else 0.0


def _local_step_xy(points: np.ndarray, end: str, window: int = 5) -> float:
    n = len(points)
    if n < 2:
        return 1.0
    if end == "start":
        seg = points[: min(window + 1, n), :2]
    else:
        seg = points[max(0, n - window - 1) :, :2]
    d = np.linalg.norm(seg[1:] - seg[:-1], axis=1)
    return float(np.mean(d)) if len(d) else 1.0


def _pca_direction(seg: np.ndarray) -> np.ndarray:
    seg_2d = seg[:, :2]
    finite_mask = np.isfinite(seg_2d).all(axis=1)
    if not finite_mask.any():
        return np.array([1.0, 0.0, 0.0], dtype=float)

    seg_2d_clean = seg_2d[finite_mask]
    if len(seg_2d_clean) < 2:
        return np.array([1.0, 0.0, 0.0], dtype=float)

    X = seg_2d_clean - seg_2d_clean.mean(axis=0, keepdims=True)
    if np.allclose(X, 0.0):
        v_2d = seg_2d_clean[-1] - seg_2d_clean[0]
        v_unit_2d = _unit(v_2d)
        return np.array([v_unit_2d[0], v_unit_2d[1], 0.0], dtype=float)

    try:
        _, _, Vt = np.linalg.svd(X, full_matrices=False)
        v_unit_2d = _unit(Vt[0])
    except np.linalg.LinAlgError:
        v_2d = seg_2d_clean[-1] - seg_2d_clean[0]
        v_unit_2d = _unit(v_2d)
    return np.array([v_unit_2d[0], v_unit_2d[1], 0.0], dtype=float)


def _endpoint_tangent(
    points: np.ndarray, which: str, k: int = 6
) -> np.ndarray:
    n = len(points)
    if n < 2:
        return np.array([1.0, 0.0, 0.0], dtype=float)

    k = min(k, n)
    if which == "start":
        seg = points[:k]
        d = _pca_direction(seg)
        pt_start = points[0, :2]
        pt_end = points[k - 1, :2]
    elif which == "end":
        seg = points[n - k :]
        d = _pca_direction(seg)
        pt_start = points[n - k, :2]
        pt_end = points[-1, :2]
    else:
        raise ValueError("which must be 'start' or 'end'")

    if np.isfinite(pt_start).all() and np.isfinite(pt_end).all():
        chord_2d = pt_end - pt_start
        chord = np.array([chord_2d[0], chord_2d[1], 0.0], dtype=float)
    else:
        chord = d.copy()
    if np.dot(d, chord) < 0:
        d = -d
    return _unit(d)


def _endpoint_point(points: np.ndarray, which: str) -> np.ndarray:
    return points[0] if which == "start" else points[-1]


def _other_end(end: str) -> str:
    return "end" if end == "start" else "start"


def _hermite_bridge(
    P0: np.ndarray,
    P1: np.ndarray,
    T0: np.ndarray,
    T1: np.ndarray,
    n_interior: int,
    mscale: float,
    step0: float,
    step1: float,
    max_mult: float = 5.0,
) -> np.ndarray:
    if n_interior <= 0:
        return np.zeros((0, 3), dtype=float)

    P0_2d = P0[:2]
    P1_2d = P1[:2]
    T0_2d = T0[:2]
    T1_2d = T1[:2]

    if not (np.isfinite(P0_2d).all() and np.isfinite(P1_2d).all()):
        return np.zeros((0, 3), dtype=float)

    v_2d = P1_2d - P0_2d
    dist = float(np.linalg.norm(v_2d))
    if dist == 0.0:
        return np.zeros((0, 3), dtype=float)

    m0_mag = min(dist * mscale, step0 * max_mult)
    m1_mag = min(dist * mscale, step1 * max_mult)

    m0_2d = _unit(T0_2d) * m0_mag
    m1_2d = _unit(T1_2d) * m1_mag

    ts = np.linspace(0.0, 1.0, n_interior + 2, dtype=float)[1:-1]
    out = np.empty((len(ts), 3), dtype=float)

    for i, t in enumerate(ts):
        h00 = 2 * t**3 - 3 * t**2 + 1
        h10 = t**3 - 2 * t**2 + t
        h01 = -2 * t**3 + 3 * t**2
        h11 = t**3 - t**2

        xy = h00 * P0_2d + h10 * m0_2d + h01 * P1_2d + h11 * m1_2d
        out[i] = np.array([xy[0], xy[1], 0.0], dtype=float)

    return out


@dataclass(frozen=True)
class Endpoint:
    curve_id: str
    end: str


@dataclass
class CandidateEdge:
    a: Endpoint
    b: Endpoint
    cost: float
    dxy: float
    ang_a: float
    ang_b: float
    ang_t: float


def _directed_metrics(
    A: np.ndarray,
    ae: str,
    B: np.ndarray,
    be: str,
    k_tan: int,
) -> Tuple[float, float, float, float, float]:
    Pa = _endpoint_point(A, ae)
    Pb = _endpoint_point(B, be)
    v = Pb - Pa

    tA = _endpoint_tangent(A, "end" if ae == "end" else "start", k=k_tan)
    if ae == "start":
        tA = -tA

    tB = _endpoint_tangent(B, "start" if be == "start" else "end", k=k_tan)
    if be == "end":
        tB = -tB

    dxy = float(np.linalg.norm(v[:2]))
    angA = _angle_deg_xy(tA, v)
    angB = _angle_deg_xy(tB, v)
    angT = _angle_deg_xy(tA, tB)

    return dxy, dxy, angA, angB, angT


def _sym_candidate(
    curves: Dict[str, np.ndarray],
    a: str,
    ae: str,
    b: str,
    be: str,
    base_step_xy: float,
    profile: Optional[MergeProfile] = None,
) -> Optional[CandidateEdge]:
    if profile is None:
        profile = MergeProfile()

    p = profile.merge_2d
    gap_factor = p.gap_factor
    max_gap_xy = p.max_gap_xy
    max_angle_deg = p.max_angle_deg
    max_tangent_angle_deg = p.max_tangent_angle_deg
    long_max_gap_xy = p.long_max_gap_xy
    long_max_angle_deg = p.long_max_angle_deg
    long_max_tangent_angle_deg = p.long_max_tangent_angle_deg
    extra_long_max_gap_xy = p.elong_max_gap_xy
    extra_long_max_angle_deg = p.elong_max_angle_deg
    extra_long_max_tangent_angle_deg = p.elong_max_tangent_angle_deg
    k_tan = p.k_tan
    angle_free_xy = p.angle_free_xy
    angle_ramp_xy = p.angle_ramp_xy
    max_angle_close_deg = p.max_angle_close_deg

    A = curves[a]
    B = curves[b]

    _, dxy1, angA1, angB1, angT1 = _directed_metrics(A, ae, B, be, k_tan)
    _, dxy2, angA2, angB2, angT2 = _directed_metrics(B, be, A, ae, k_tan)

    if (dxy2, angA2 + angB2, angT2) < (dxy1, angA1 + angB1, angT1):
        dxy, angA, angB, angT = dxy2, angA2, angB2, angT2
    else:
        dxy, angA, angB, angT = dxy1, angA1, angB1, angT1

    max_gap = (
        max_gap_xy if max_gap_xy is not None else (base_step_xy * gap_factor)
    )
    if dxy > extra_long_max_gap_xy:
        return None
    if dxy > long_max_gap_xy:
        max_angle_deg = extra_long_max_angle_deg
        max_tangent_angle_deg = extra_long_max_tangent_angle_deg
    elif dxy > max_gap:
        max_angle_deg = long_max_angle_deg
        max_tangent_angle_deg = long_max_tangent_angle_deg

    if angle_ramp_xy <= angle_free_xy:
        angle_ramp_xy = angle_free_xy + 1e-6

    if dxy <= angle_free_xy:
        w = 0.0
    elif dxy >= angle_ramp_xy:
        w = 1.0
    else:
        w = (dxy - angle_free_xy) / (angle_ramp_xy - angle_free_xy)

    eff_max_angle = w * max_angle_deg + (1.0 - w) * max_angle_close_deg
    if angT > max_tangent_angle_deg:
        return None

    if w > 0.0:
        if angA > eff_max_angle or angB > eff_max_angle:
            return None

    cost = (
        (dxy / max_gap)
        + 0.5 * w * ((angA + angB) / max(eff_max_angle, 1e-6))
        + 0.2 * (angT / max(max_tangent_angle_deg, 1e-6))
    )

    return CandidateEdge(
        a=Endpoint(a, ae),
        b=Endpoint(b, be),
        cost=float(cost),
        dxy=float(dxy),
        ang_a=float(angA),
        ang_b=float(angB),
        ang_t=float(angT),
    )


def _select_edges_iterative_mnn(  # noqa: C901
    candidates: List["CandidateEdge"],
    *,
    tie_eps: float = 1e-12,
    fallback_global_best: bool = True,
) -> List["CandidateEdge"]:
    def ek(ept: "Endpoint") -> Tuple[str, str]:
        return (ept.curve_id, ept.end)

    remaining = list(candidates)
    selected: List["CandidateEdge"] = []
    used: Set[Tuple[str, str]] = set()

    while remaining:
        best_edge: Dict[Tuple[str, str], "CandidateEdge"] = {}
        best_cost: Dict[Tuple[str, str], float] = {}
        best_partner: Dict[Tuple[str, str], Tuple[str, str]] = {}

        for e in remaining:
            u = ek(e.a)
            v = ek(e.b)
            c = float(e.cost)

            if u in used or v in used:
                continue

            if (u not in best_cost) or (c < best_cost[u] - tie_eps):
                best_cost[u] = c
                best_edge[u] = e
                best_partner[u] = v

            if (v not in best_cost) or (c < best_cost[v] - tie_eps):
                best_cost[v] = c
                best_edge[v] = e
                best_partner[v] = u

        mutual_edges = []
        seen_pairs = set()
        for u, v in best_partner.items():
            if u in used or v in used:
                continue
            if best_partner.get(v, None) != u:
                continue

            pair = (u, v) if u < v else (v, u)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)

            best_uv = None
            best_uv_cost = float("inf")
            for e in remaining:
                eu, ev = ek(e.a), ek(e.b)
                if (eu == u and ev == v) or (eu == v and ev == u):
                    if e.cost < best_uv_cost:
                        best_uv_cost = e.cost
                        best_uv = e
            if best_uv is not None:
                mutual_edges.append(best_uv)

        if not mutual_edges:
            if not fallback_global_best:
                break

            best = None
            for e in remaining:
                u, v = ek(e.a), ek(e.b)
                if u in used or v in used:
                    continue
                if best is None or e.cost < best.cost:
                    best = e
            if best is None:
                break
            mutual_edges = [best]

        mutual_edges.sort(key=lambda e: e.cost)
        for e in mutual_edges:
            u, v = ek(e.a), ek(e.b)
            if u in used or v in used:
                continue
            selected.append(e)
            used.add(u)
            used.add(v)

        remaining = [
            e
            for e in remaining
            if (ek(e.a) not in used) and (ek(e.b) not in used)
        ]

    return selected


def connect_broken_polylines(  # noqa: C901
    polylines: Dict[str, List[Tuple[float, float, float]]],
    profile: Optional[MergeProfile] = None,
) -> Tuple[Dict[str, List[Tuple[float, float, float]]], List[CandidateEdge]]:
    if profile is None:
        profile = MergeProfile()
    k_tangent = DEFAULT_K_TANGENT
    bridge_scale = DEFAULT_BRIDGE_SCALE
    min_bridge_interior_points = DEFAULT_MIN_BRIDGE_INTERIOR_POINTS
    use_mutual_nn = DEFAULT_USE_MUTUAL_NN

    curves_np: Dict[str, np.ndarray] = {}
    valid_ids: List[str] = []
    invalid_ids: List[str] = []

    for cid, pts in polylines.items():
        arr = np.array(pts, dtype=float)
        curves_np[cid] = arr
        valid_ids.append(cid)

        if len(arr) < profile.merge_2d.long_num_nodes:
            self_closure_threshold = profile.merge_2d.self_closed_gap
        else:
            self_closure_threshold = profile.merge_2d.self_closed_gap_long
        if np.linalg.norm(arr[0, :2] - arr[-1, :2]) < self_closure_threshold:
            invalid_ids.append(cid)
            if cid in valid_ids:
                valid_ids.remove(cid)

    if not valid_ids:
        return polylines, []

    steps = [
        _median_step_xy(curves_np[cid])
        for cid in valid_ids
        if len(curves_np[cid]) >= 2
    ]
    base_step_xy = float(np.median(steps)) if steps else 1.0

    ep_cid: List[str] = []
    ep_end_label: List[str] = []
    ep_xy_list: List[np.ndarray] = []
    for cid in valid_ids:
        arr = curves_np[cid]

        for end in ("start", "end"):
            pos = arr[0, :2] if end == "start" else arr[-1, :2]
            if not np.isfinite(pos).all():
                continue
            ep_cid.append(cid)
            ep_end_label.append(end)
            ep_xy_list.append(pos.copy())

    search_radius = float(profile.merge_2d.elong_max_gap_xy)

    candidates: List[CandidateEdge] = []
    if ep_xy_list:
        ep_xy_arr = np.array(ep_xy_list, dtype=float)
        tree = cKDTree(ep_xy_arr)
        nearby_pairs = tree.query_pairs(r=search_radius)

        for ep_i, ep_j in nearby_pairs:
            if ep_cid[ep_i] == ep_cid[ep_j]:
                continue
            edge = _sym_candidate(
                curves_np,
                ep_cid[ep_i],
                ep_end_label[ep_i],
                ep_cid[ep_j],
                ep_end_label[ep_j],
                base_step_xy=base_step_xy,
                profile=profile,
            )
            if edge is not None:
                candidates.append(edge)

    if use_mutual_nn:
        selected_edges = _select_edges_iterative_mnn(
            candidates,
            tie_eps=1e-12,
            fallback_global_best=True,
        )
    else:
        candidates.sort(key=lambda e: e.cost)
        used_endpoints = set()
        selected_edges = []
        for e in candidates:
            n1 = (e.a.curve_id, e.a.end)
            n2 = (e.b.curve_id, e.b.end)
            if n1 in used_endpoints or n2 in used_endpoints:
                continue
            used_endpoints.add(n1)
            used_endpoints.add(n2)
            selected_edges.append(e)

    adj = defaultdict(dict)
    for e in selected_edges:
        a, b = e.a, e.b
        adj[a.curve_id][a.end] = (b.curve_id, b.end)
        adj[b.curve_id][b.end] = (a.curve_id, a.end)

    def oriented_points(points: np.ndarray, entry_end: str) -> np.ndarray:
        return points if entry_end == "start" else points[::-1].copy()

    visited = set()
    chains: List[List[Tuple[str, str, np.ndarray]]] = []

    for cid in valid_ids:
        if cid in visited:
            continue

        comp = set()
        dq = deque([cid])
        while dq:
            u = dq.popleft()
            if u in comp:
                continue
            comp.add(u)
            for _, (v, _) in adj.get(u, {}).items():
                if v not in comp:
                    dq.append(v)

        start_curve = None
        start_entry = None
        for u in comp:
            conns = adj.get(u, {})
            if len(conns) < 2:
                if "start" not in conns:
                    start_curve, start_entry = u, "start"
                    break
                if "end" not in conns:
                    start_curve, start_entry = u, "end"
                    break
        if start_curve is None:
            start_curve, start_entry = next(iter(comp)), "start"

        chain = []
        cur = start_curve
        entry = start_entry
        while True:
            if cur in visited:
                break
            op = oriented_points(curves_np[cur], entry)
            chain.append((cur, entry, op))
            visited.add(cur)

            exit_orig = _other_end(entry)
            if exit_orig in adj.get(cur, {}):
                nxt, nxt_end = adj[cur][exit_orig]
                if nxt in visited:
                    break
                cur, entry = nxt, nxt_end
            else:
                break

        chains.append(chain)

    merged: Dict[str, np.ndarray] = {}

    def merge_chain(chain: List[Tuple[str, str, np.ndarray]]) -> np.ndarray:
        out = None
        for _, __, op in chain:
            if out is None:
                out = op.copy()
                continue

            P0 = out[-1]
            P1 = op[0]
            gap_xy = float(np.linalg.norm((P1 - P0)[:2]))

            if gap_xy > 1e-8:
                n_interior = max(
                    min_bridge_interior_points,
                    int(math.ceil(gap_xy / max(base_step_xy, 1e-6))),
                )
                T0 = _endpoint_tangent(out, "end", k=k_tangent)
                T1 = _endpoint_tangent(op, "start", k=k_tangent)
                step0 = _local_step_xy(out, "end", window=5)
                step1 = _local_step_xy(op, "start", window=5)
                bridge = _hermite_bridge(
                    P0,
                    P1,
                    T0,
                    T1,
                    n_interior=n_interior,
                    mscale=bridge_scale,
                    step0=step0,
                    step1=step1,
                )
            else:
                bridge = np.zeros((0, 3), dtype=float)

            out = np.vstack([out, bridge, op[1:]])
        return out if out is not None else np.zeros((0, 3), dtype=float)

    for chain in chains:
        if len(chain) == 1:
            cid, entry, op = chain[0]
            merged[cid] = op
        else:
            name = "+".join([cid for cid, _, _ in chain])

            merged[name] = merge_chain(chain)

    for cid in invalid_ids:
        merged[cid] = curves_np[cid]

    merged_out: Dict[str, List[Tuple[float, float, float]]] = {
        cid: [tuple(point) for point in merged[cid].astype(float).tolist()]
        for cid in merged
    }
    return merged_out, selected_edges


def _round_link(
    curve: List[Tuple[float, float, float]],
) -> List[Tuple[float, float, float]]:
    return [tuple(round(coord, 3) for coord in point) for point in curve]


def prepare_links_for_2d_merge(
    link_groups_3d: List[List[npt.NDArray[np.float64]]],
) -> List[List[Tuple[float, float, float]]]:
    prepared_links: List[List[Tuple[float, float, float]]] = []

    for links_3d in link_groups_3d:
        if len(links_3d) == 0:
            continue
        links = links_3d_tolist(links_3d)
        subsampled = subsample_links_3d(links, step=INIT_SUBSAMPLE_STEP)
        if len(links) > 1:
            subsampled.sort(key=lambda c: -len(c))
            subsampled = [_round_link(curve) for curve in subsampled]
        prepared_links.extend(subsampled)

    prepared_links.sort(key=lambda c: -len(c))
    prepared_links = [_round_link(curve) for curve in prepared_links]

    return prepared_links


MIN_LINK_LENGTH_POST_MERGE = 10


def merge_links_2d(
    links_3d: List[List[Tuple[float, float, float]]],
    verbose: bool = False,
    profile: Optional[MergeProfile] = None,
) -> List[List[Tuple[float, float, float]]]:
    polylines_3d = {}
    for ii, it in enumerate(links_3d):
        polylines_3d[f"curve_{ii}"] = it
    merged, edges = connect_broken_polylines(polylines_3d, profile=profile)
    merged_links = list(merged.values())
    min_length = MIN_LINK_LENGTH_POST_MERGE
    final_links = [
        curve_3d for curve_3d in merged_links if len(curve_3d) >= min_length
    ]
    for curve_3d in final_links:
        z_values = [pt[2] for pt in curve_3d]
        nan_mask = np.isnan(z_values)

        if np.all(nan_mask):
            curve_3d[:] = [(pt[0], pt[1], 0.0) for pt in curve_3d]

        elif np.any(nan_mask):
            valid_indices = np.where(~nan_mask)[0]
            if len(valid_indices) > 0:
                z_array = np.array(z_values, dtype=float)
                z_array[nan_mask] = np.interp(
                    np.where(nan_mask)[0],
                    valid_indices,
                    z_array[valid_indices],
                )
                curve_3d[:] = [
                    (pt[0], pt[1], z_array[i]) for i, pt in enumerate(curve_3d)
                ]

    return final_links
