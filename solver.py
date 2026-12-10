"""
CVRP Solver & Independent Validator
===================================
Pure from-scratch Capacitated Vehicle Routing Problem (CVRP) solver using:
- Standard TSPLIB/CVRPLIB .vrp parser (any filename, arbitrary node IDs, EUC_2D)
- Exact integer EUC_2D distance matrix: floor(sqrt(dx^2 + dy^2) + 0.5)
- Independent validator against original input data
- Construction heuristics: Clarke-Wright Savings (default), Sweep, Nearest Neighbour
- Delta-evaluated local search with K-nearest-neighbour candidate lists:
  intra-route 2-opt, intra-route Or-opt (1,2,3), inter-route relocate, swap,
  2-opt* (tail exchange), and (2,1)/(2,2) segment exchanges
- Numba-accelerated Ruin-and-Recreate (SISRs-style adjacent string removals +
  randomized blink greedy insertion) with Simulated Annealing cooling,
  route-dissolution kicks, and stagnation restarts under a strict monotonic deadline.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from numba import njit, objmode


class VRPParseError(ValueError):
    """Raised when an input .vrp file is malformed or unsupported."""


@dataclass(frozen=True)
class VRPInstance:
    """Parsed single-depot CVRP instance."""

    name: str
    dimension: int
    capacity: int
    edge_weight_type: str
    node_ids: np.ndarray  # int64[N], index 0 is depot
    coords: np.ndarray  # float64[N, 2], index 0 is depot
    demands: np.ndarray  # int64[N], demands[0] == 0
    depot_id: int
    id_to_idx: dict[int, int]


def parse_vrp_text(text: str, name_fallback: str = "uploaded_instance") -> VRPInstance:
    """Parse a standard single-depot EUC_2D CVRP .vrp text into a VRPInstance."""
    if not text or not text.strip():
        raise VRPParseError("Input .vrp content is empty.")

    lines = text.splitlines()
    headers: dict[str, str] = {}
    raw_coords: dict[int, tuple[float, float]] = {}
    raw_demands: dict[int, int] = {}
    depot_ids: list[int] = []

    section: str | None = None
    saw_eof = False

    for line_no, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            continue

        upper = line.upper()
        if upper == "EOF":
            saw_eof = True
            break

        if upper.startswith("NODE_COORD_SECTION"):
            section = "NODE_COORD_SECTION"
            continue
        if upper.startswith("DEMAND_SECTION"):
            section = "DEMAND_SECTION"
            continue
        if upper.startswith("DEPOT_SECTION"):
            section = "DEPOT_SECTION"
            continue
        if upper.startswith("DISPLAY_DATA_SECTION") or upper.startswith("EDGE_WEIGHT_SECTION"):
            raise VRPParseError(f"Unsupported section '{line}' on line {line_no}.")

        if section is None:
            if ":" in line:
                key, val = line.split(":", 1)
                headers[key.strip().upper()] = val.strip()
            else:
                parts = line.split(None, 1)
                if len(parts) == 2:
                    headers[parts[0].strip().upper()] = parts[1].strip()
                else:
                    raise VRPParseError(f"Malformed header line {line_no}: '{line}'.")
        elif section == "NODE_COORD_SECTION":
            parts = line.split()
            if len(parts) < 3:
                raise VRPParseError(f"Malformed coordinate line {line_no}: '{line}'.")
            try:
                nid = int(parts[0])
                x = float(parts[1])
                y = float(parts[2])
            except ValueError as exc:
                raise VRPParseError(f"Non-numeric coordinate on line {line_no}: '{line}'.") from exc
            if not (math.isfinite(x) and math.isfinite(y)):
                raise VRPParseError(f"Non-finite coordinate on line {line_no}.")
            if nid in raw_coords:
                raise VRPParseError(f"Duplicate node ID {nid} in NODE_COORD_SECTION (line {line_no}).")
            raw_coords[nid] = (x, y)
        elif section == "DEMAND_SECTION":
            parts = line.split()
            if len(parts) < 2:
                raise VRPParseError(f"Malformed demand line {line_no}: '{line}'.")
            try:
                nid = int(parts[0])
                dem = int(round(float(parts[1])))
                if abs(float(parts[1]) - dem) > 1e-9:
                    raise VRPParseError(f"Non-integer demand on line {line_no}: '{parts[1]}'.")
            except ValueError as exc:
                raise VRPParseError(f"Non-numeric demand on line {line_no}: '{line}'.") from exc
            if dem < 0:
                raise VRPParseError(f"Negative demand ({dem}) for node {nid} on line {line_no}.")
            if nid in raw_demands:
                raise VRPParseError(f"Duplicate node ID {nid} in DEMAND_SECTION (line {line_no}).")
            raw_demands[nid] = dem
        elif section == "DEPOT_SECTION":
            for tok in line.split():
                try:
                    val = int(tok)
                except ValueError as exc:
                    raise VRPParseError(f"Non-integer depot ID on line {line_no}: '{tok}'.") from exc
                if val == -1:
                    section = "AFTER_DEPOT"
                    break
                depot_ids.append(val)

    # Validate headers
    vrp_type = headers.get("TYPE", "").upper()
    if vrp_type and vrp_type != "CVRP":
        raise VRPParseError(f"Unsupported problem TYPE '{vrp_type}'. Only 'CVRP' is supported.")

    ewt = headers.get("EDGE_WEIGHT_TYPE", "").upper()
    if ewt != "EUC_2D":
        raise VRPParseError(f"Unsupported or missing EDGE_WEIGHT_TYPE '{ewt}'. Only 'EUC_2D' is supported.")

    if "DIMENSION" not in headers:
        raise VRPParseError("Missing required DIMENSION header.")
    try:
        dimension = int(headers["DIMENSION"])
    except ValueError as exc:
        raise VRPParseError(f"Invalid DIMENSION '{headers['DIMENSION']}'.") from exc
    if dimension < 2:
        raise VRPParseError(f"DIMENSION must be >= 2 (got {dimension}).")

    if "CAPACITY" not in headers:
        raise VRPParseError("Missing required CAPACITY header.")
    try:
        capacity = int(headers["CAPACITY"])
    except ValueError as exc:
        raise VRPParseError(f"Invalid CAPACITY '{headers['CAPACITY']}'.") from exc
    if capacity <= 0:
        raise VRPParseError(f"CAPACITY must be > 0 (got {capacity}).")

    if not raw_coords:
        raise VRPParseError("Missing NODE_COORD_SECTION or no coordinates found.")
    if not raw_demands:
        raise VRPParseError("Missing DEMAND_SECTION or no demands found.")
    if len(raw_coords) != dimension:
        raise VRPParseError(
            f"NODE_COORD_SECTION has {len(raw_coords)} nodes, expected DIMENSION={dimension}."
        )
    if len(raw_demands) != dimension:
        raise VRPParseError(
            f"DEMAND_SECTION has {len(raw_demands)} nodes, expected DIMENSION={dimension}."
        )
    if set(raw_coords.keys()) != set(raw_demands.keys()):
        raise VRPParseError("Node IDs in NODE_COORD_SECTION and DEMAND_SECTION do not match.")

    if len(depot_ids) != 1:
        raise VRPParseError(f"Expected exactly 1 depot in DEPOT_SECTION, found {len(depot_ids)}.")
    depot_id = depot_ids[0]
    if depot_id not in raw_coords:
        raise VRPParseError(f"Depot ID {depot_id} not found in NODE_COORD_SECTION.")
    if raw_demands[depot_id] != 0:
        raise VRPParseError(f"Depot {depot_id} must have demand 0 (got {raw_demands[depot_id]}).")

    # Order nodes so index 0 is the depot and 1..N-1 are customers in input order
    ordered_ids = [depot_id] + [nid for nid in raw_coords.keys() if nid != depot_id]
    node_ids = np.array(ordered_ids, dtype=np.int64)
    coords = np.array([raw_coords[nid] for nid in ordered_ids], dtype=np.float64)
    demands = np.array([raw_demands[nid] for nid in ordered_ids], dtype=np.int64)
    id_to_idx = {nid: idx for idx, nid in enumerate(ordered_ids)}

    name = headers.get("NAME", "").strip() or name_fallback
    return VRPInstance(
        name=name,
        dimension=dimension,
        capacity=capacity,
        edge_weight_type=ewt,
        node_ids=node_ids,
        coords=coords,
        demands=demands,
        depot_id=depot_id,
        id_to_idx=id_to_idx,
    )


def parse_vrp_file(path: str) -> VRPInstance:
    """Read and parse a .vrp file from disk."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    return parse_vrp_text(text, name_fallback=path)


def compute_distance_matrix(coords: np.ndarray) -> np.ndarray:
    """Exact TSPLIB EUC_2D integer distance matrix: floor(sqrt(dx^2 + dy^2) + 0.5)."""
    dx = coords[:, 0:1] - coords[:, 0:1].T
    dy = coords[:, 1:2] - coords[:, 1:2].T
    dist = np.floor(np.sqrt(dx * dx + dy * dy) + 0.5).astype(np.int64)
    np.fill_diagonal(dist, 0)
    return dist


def build_knn(dist_mat: np.ndarray, k: int = 35) -> np.ndarray:
    """Build K-nearest customer candidate list for each node 0..N-1."""
    n = dist_mat.shape[0]
    k_eff = min(k, max(0, n - 2))
    knn = np.zeros((n, k_eff), dtype=np.int32)
    if k_eff == 0:
        return knn
    for i in range(n):
        # Candidates are customers 1..N-1 excluding i
        row = dist_mat[i, 1:].astype(np.int64).copy()
        if i >= 1:
            row[i - 1] = np.iinfo(np.int64).max
        order = np.argsort(row, kind="mergesort")[:k_eff]
        knn[i] = (order + 1).astype(np.int32)
    return knn


def effective_demands(demands: np.ndarray, demand_multiplier: float) -> np.ndarray:
    """Scale customer demands cleanly to integer values while keeping depot demand 0."""
    if abs(demand_multiplier - 1.0) < 1e-12:
        return demands.copy()
    scaled = np.ceil(demands.astype(np.float64) * demand_multiplier - 1e-9).astype(np.int64)
    scaled[0] = 0
    return scaled


def validate_routes(
    instance: VRPInstance,
    routes: list[list[int]],
    reported_distance: int | None = None,
    capacity_override: int | None = None,
    demand_multiplier: float = 1.0,
    max_vehicles: int | None = None,
) -> dict[str, Any]:
    """
    Independent route validator that recomputes everything directly from original
    VRPInstance coordinates, node IDs, demands, and capacity.
    """
    errors: list[str] = []
    cap = int(capacity_override if capacity_override is not None else instance.capacity)
    eff_dem = effective_demands(instance.demands, demand_multiplier)
    depot_id = int(instance.depot_id)
    expected_customers = set(int(nid) for nid in instance.node_ids[1:])

    if cap <= 0:
        errors.append(f"Effective capacity must be > 0 (got {cap}).")

    if not isinstance(routes, list) or (len(expected_customers) > 0 and len(routes) == 0):
        errors.append("Routes list is empty.")
        return {
            "is_feasible": False,
            "total_distance": 0,
            "num_vehicles": 0,
            "errors": errors,
            "route_details": [],
        }

    visited: list[int] = []
    duplicates: set[int] = set()
    seen: set[int] = set()
    total_distance = 0
    route_details: list[dict[str, Any]] = []

    for r_idx, route in enumerate(routes, start=1):
        if not isinstance(route, (list, tuple)) or len(route) < 3:
            errors.append(f"Route {r_idx} is empty or has fewer than 3 nodes (must start/end at depot with >=1 customer).")
            continue
        if int(route[0]) != depot_id or int(route[-1]) != depot_id:
            errors.append(f"Route {r_idx} must start and end at depot {depot_id} (got {route[0]} -> {route[-1]}).")

        route_load = 0
        route_dist = 0
        for pos in range(len(route) - 1):
            u_id = int(route[pos])
            v_id = int(route[pos + 1])
            if u_id not in instance.id_to_idx:
                errors.append(f"Route {r_idx} contains unknown node ID {u_id}.")
                continue
            if v_id not in instance.id_to_idx:
                errors.append(f"Route {r_idx} contains unknown node ID {v_id}.")
                continue
            u_idx = instance.id_to_idx[u_id]
            v_idx = instance.id_to_idx[v_id]
            dx = float(instance.coords[u_idx, 0] - instance.coords[v_idx, 0])
            dy = float(instance.coords[u_idx, 1] - instance.coords[v_idx, 1])
            edge_d = int(math.floor(math.hypot(dx, dy) + 0.5))
            route_dist += edge_d

        for nid_raw in route[1:-1]:
            nid = int(nid_raw)
            if nid == depot_id:
                errors.append(f"Route {r_idx} visits depot {depot_id} in the middle of the route.")
                continue
            if nid not in instance.id_to_idx:
                errors.append(f"Route {r_idx} visits unknown customer ID {nid}.")
                continue
            idx = instance.id_to_idx[nid]
            route_load += int(eff_dem[idx])
            visited.append(nid)
            if nid in seen:
                duplicates.add(nid)
            seen.add(nid)

        if route_load > cap:
            errors.append(f"Route {r_idx} load {route_load} exceeds capacity {cap}.")

        total_distance += route_dist
        route_details.append(
            {
                "vehicle": r_idx,
                "stops": max(0, len(route) - 2),
                "distance": route_dist,
                "load": route_load,
                "capacity": cap,
                "utilization_pct": (100.0 * route_load / cap) if cap > 0 else 0.0,
                "sequence": [int(x) for x in route],
            }
        )

    if duplicates:
        errors.append(f"Duplicate customer visits detected ({len(duplicates)}): {sorted(duplicates)[:10]}")

    missing = expected_customers - seen
    if missing:
        errors.append(f"Missing customer visits ({len(missing)}): {sorted(missing)[:10]}")

    if max_vehicles is not None and len(routes) > max_vehicles:
        errors.append(f"Vehicles used ({len(routes)}) exceeds max fleet size ({max_vehicles}).")

    if reported_distance is not None and int(reported_distance) != total_distance:
        errors.append(
            f"Reported distance ({reported_distance}) does not match independently recomputed distance ({total_distance})."
        )

    return {
        "is_feasible": len(errors) == 0,
        "total_distance": int(total_distance),
        "num_vehicles": len(routes),
        "errors": errors,
        "route_details": route_details,
    }


# ---------------------------------------------------------------------------
# Numba-accelerated Solution State & Search Kernels
# ---------------------------------------------------------------------------

@njit(cache=True)
def _build_state_from_routes(
    routes_flat: np.ndarray,
    route_starts: np.ndarray,
    route_lens: np.ndarray,
    n_init_routes: int,
    n: int,
    dist_mat: np.ndarray,
    demands: np.ndarray,
):
    """Initialize linked-list route arrays from flat integer routes."""
    nxt = np.zeros(n, dtype=np.int32)
    prv = np.zeros(n, dtype=np.int32)
    r_of = np.full(n, -1, dtype=np.int32)
    r_head = np.zeros(n, dtype=np.int32)
    r_tail = np.zeros(n, dtype=np.int32)
    r_load = np.zeros(n, dtype=np.int64)
    r_dist = np.zeros(n, dtype=np.int64)
    r_len = np.zeros(n, dtype=np.int32)

    total_dist = np.int64(0)
    n_active = np.int32(0)

    for r in range(n_init_routes):
        length = route_lens[r]
        if length <= 0:
            continue
        start = route_starts[r]
        head = routes_flat[start]
        tail = routes_flat[start + length - 1]
        r_head[r] = head
        r_tail[r] = tail
        r_len[r] = length
        n_active += 1

        load = np.int64(0)
        d = np.int64(dist_mat[0, head])
        for k in range(length):
            c = routes_flat[start + k]
            r_of[c] = r
            load += demands[c]
            if k > 0:
                p = routes_flat[start + k - 1]
                prv[c] = p
                nxt[p] = c
                d += dist_mat[p, c]
            else:
                prv[c] = 0
            if k == length - 1:
                nxt[c] = 0
                d += dist_mat[c, 0]
        r_load[r] = load
        r_dist[r] = d
        total_dist += d

    return nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, total_dist, n_active


@njit(cache=True)
def _remove_customer(
    c: int,
    nxt: np.ndarray,
    prv: np.ndarray,
    r_of: np.ndarray,
    r_head: np.ndarray,
    r_tail: np.ndarray,
    r_load: np.ndarray,
    r_dist: np.ndarray,
    r_len: np.ndarray,
    dist_mat: np.ndarray,
    demands: np.ndarray,
) -> tuple[np.int64, int]:
    """Remove customer c from its route in O(1). Returns (delta_dist, route_became_empty)."""
    r = r_of[c]
    p = prv[c]
    q = nxt[c]
    delta = dist_mat[p, q] - dist_mat[p, c] - dist_mat[c, q]

    if p != 0:
        nxt[p] = q
    else:
        r_head[r] = q

    if q != 0:
        prv[q] = p
    else:
        r_tail[r] = p

    r_load[r] -= demands[c]
    r_dist[r] += delta
    r_len[r] -= 1
    r_of[c] = -1
    nxt[c] = 0
    prv[c] = 0
    became_empty = 1 if r_len[r] == 0 else 0
    return delta, became_empty


@njit(cache=True)
def _insert_after(
    c: int,
    r: int,
    after_c: int,
    nxt: np.ndarray,
    prv: np.ndarray,
    r_of: np.ndarray,
    r_head: np.ndarray,
    r_tail: np.ndarray,
    r_load: np.ndarray,
    r_dist: np.ndarray,
    r_len: np.ndarray,
    dist_mat: np.ndarray,
    demands: np.ndarray,
) -> tuple[np.int64, int]:
    """Insert customer c into route r after after_c (0 = head) in O(1)."""
    was_empty = 1 if r_len[r] == 0 else 0
    if was_empty == 1:
        r_head[r] = c
        r_tail[r] = c
        prv[c] = 0
        nxt[c] = 0
        delta = dist_mat[0, c] + dist_mat[c, 0]
    else:
        q = r_head[r] if after_c == 0 else nxt[after_c]
        delta = dist_mat[after_c, c] + dist_mat[c, q] - dist_mat[after_c, q]
        prv[c] = after_c
        nxt[c] = q
        if after_c != 0:
            nxt[after_c] = c
        else:
            r_head[r] = c
        if q != 0:
            prv[q] = c
        else:
            r_tail[r] = c

    r_of[c] = r
    r_load[r] += demands[c]
    r_dist[r] += delta
    r_len[r] += 1
    return delta, was_empty


@njit(cache=True)
def _reverse_segment(
    r: int,
    u: int,
    v: int,
    nxt: np.ndarray,
    prv: np.ndarray,
    r_head: np.ndarray,
    r_tail: np.ndarray,
    r_dist: np.ndarray,
    dist_mat: np.ndarray,
) -> np.int64:
    """Reverse segment [u..v] within route r (u precedes v). Returns delta_dist."""
    pu = prv[u]
    nv = nxt[v]
    delta = dist_mat[pu, v] + dist_mat[u, nv] - dist_mat[pu, u] - dist_mat[v, nv]

    # Walk from u to v and swap nxt/prv pointers
    curr = u
    while curr != nv:
        old_n = nxt[curr]
        old_p = prv[curr]
        nxt[curr] = old_p
        prv[curr] = old_n
        curr = old_n

    # Fix boundary connections
    prv[v] = pu
    nxt[u] = nv
    if pu != 0:
        nxt[pu] = v
    else:
        r_head[r] = v
    if nv != 0:
        prv[nv] = u
    else:
        r_tail[r] = u

    r_dist[r] += delta
    return delta


@njit
def _local_search(
    nxt: np.ndarray,
    prv: np.ndarray,
    r_of: np.ndarray,
    r_head: np.ndarray,
    r_tail: np.ndarray,
    r_load: np.ndarray,
    r_dist: np.ndarray,
    r_len: np.ndarray,
    total_dist: np.int64,
    n_active: int,
    dist_mat: np.ndarray,
    demands: np.ndarray,
    knn: np.ndarray,
    cap: np.int64,
    fixed_cost: np.float64,
    cost_per_dist: np.float64,
    dirty: np.ndarray,
    deadline: float,
) -> tuple[np.int64, int]:
    """
    Fast delta-evaluated local search with dirty-route flags and KNN candidate lists.
    Operators:
    - Intra-route 2-opt & Or-opt (lengths 1, 2, 3)
    - Inter-route Relocate, Swap, 2-opt* (tail exchange), (2,1) and (2,2) segment exchanges
    """
    n = dist_mat.shape[0]
    k_nn = knn.shape[1]
    seq_buf = np.empty(n, dtype=np.int32)
    pref_load = np.empty(n, dtype=np.int64)
    route_nodes = np.empty(n, dtype=np.int32)
    empty_bonus = fixed_cost / max(cost_per_dist, 1e-9)

    for _pass in range(200):
        with objmode(now="float64"):
            now = time.monotonic()
        if now >= deadline:
            break

        improved = False

        # 1. Intra-route 2-opt & Or-opt on dirty routes
        for r in range(n):
            if r_len[r] <= 2 or dirty[r] == 0:
                continue

            # 1a. Intra-route 2-opt (first-improvement loop per route)
            changed_r = True
            while changed_r:
                changed_r = False
                cnt = 0
                c = r_head[r]
                while c != 0:
                    route_nodes[cnt] = c
                    cnt += 1
                    c = nxt[c]

                for i in range(cnt - 1):
                    u = route_nodes[i]
                    pu = prv[u]
                    for j in range(i + 1, cnt):
                        v = route_nodes[j]
                        nv = nxt[v]
                        delta = dist_mat[pu, v] + dist_mat[u, nv] - dist_mat[pu, u] - dist_mat[v, nv]
                        if delta < 0:
                            _reverse_segment(r, u, v, nxt, prv, r_head, r_tail, r_dist, dist_mat)
                            total_dist += delta
                            improved = True
                            changed_r = True
                            break
                    if changed_r:
                        break

            # 1b. Intra-route Or-opt (chain lengths 1, 2, 3)
            changed_or = True
            while changed_or and r_len[r] >= 3:
                changed_or = False
                cnt = 0
                c = r_head[r]
                while c != 0:
                    route_nodes[cnt] = c
                    cnt += 1
                    c = nxt[c]

                for seg_len in (1, 2, 3):
                    if cnt <= seg_len + 1:
                        continue
                    for i in range(cnt - seg_len + 1):
                        u1 = route_nodes[i]
                        u2 = route_nodes[i + seg_len - 1]
                        pu = prv[u1]
                        nu = nxt[u2]
                        rem_delta = dist_mat[pu, nu] - dist_mat[pu, u1] - dist_mat[u2, nu]

                        # Try inserting after every node not in [u1..u2] and not pu
                        best_d = np.int64(0)
                        best_after = -1
                        # Check after 0 (head)
                        if pu != 0:
                            q = r_head[r]
                            d_ins = dist_mat[0, u1] + dist_mat[u2, q] - dist_mat[0, q]
                            if rem_delta + d_ins < best_d:
                                best_d = rem_delta + d_ins
                                best_after = 0
                        for j in range(cnt):
                            if i - 1 <= j <= i + seg_len - 1:
                                continue
                            a = route_nodes[j]
                            q = nxt[a]
                            d_ins = dist_mat[a, u1] + dist_mat[u2, q] - dist_mat[a, q]
                            if rem_delta + d_ins < best_d:
                                best_d = rem_delta + d_ins
                                best_after = a

                        if best_after != -1:
                            # Detach [u1..u2]
                            if pu != 0:
                                nxt[pu] = nu
                            else:
                                r_head[r] = nu
                            if nu != 0:
                                prv[nu] = pu
                            else:
                                r_tail[r] = pu
                            # Re-insert after best_after
                            q = r_head[r] if best_after == 0 else nxt[best_after]
                            prv[u1] = best_after
                            nxt[u2] = q
                            if best_after != 0:
                                nxt[best_after] = u1
                            else:
                                r_head[r] = u1
                            if q != 0:
                                prv[q] = u2
                            else:
                                r_tail[r] = u2
                            r_dist[r] += best_d
                            total_dist += best_d
                            improved = True
                            changed_or = True
                            break
                    if changed_or:
                        break

        # 2. Inter-route moves guided by KNN candidate lists
        for r1 in range(n):
            if r_len[r1] == 0 or dirty[r1] == 0:
                continue

            # Snapshot nodes in r1
            cnt1 = 0
            c = r_head[r1]
            while c != 0:
                seq_buf[cnt1] = c
                cnt1 += 1
                c = nxt[c]

            r1_improved = False
            for idx1 in range(cnt1):
                u = seq_buf[idx1]
                if r_of[u] != r1:
                    continue
                pu = prv[u]
                nu = nxt[u]
                dem_u = demands[u]
                rem_u_delta = dist_mat[pu, nu] - dist_mat[pu, u] - dist_mat[u, nu]

                for k in range(k_nn):
                    v = knn[u, k]
                    r2 = r_of[v]
                    if r2 < 0 or r2 == r1:
                        continue

                    # 2a. Inter-route Relocate: move u into r2 (after v or before v)
                    if r_load[r2] + dem_u <= cap:
                        # After v
                        nv = nxt[v]
                        d_rel = rem_u_delta + dist_mat[v, u] + dist_mat[u, nv] - dist_mat[v, nv]
                        # Bonus if r1 becomes empty
                        eff_d = float(d_rel) - (empty_bonus if r_len[r1] == 1 else 0.0)
                        if eff_d < -1e-6:
                            d1, emp = _remove_customer(u, nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, dist_mat, demands)
                            d2, _ = _insert_after(u, r2, v, nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, dist_mat, demands)
                            total_dist += d1 + d2
                            n_active -= emp
                            dirty[r1] = 1
                            dirty[r2] = 1
                            improved = True
                            r1_improved = True
                            break

                        # Before v (after prv[v])
                        pv = prv[v]
                        d_rel2 = rem_u_delta + dist_mat[pv, u] + dist_mat[u, v] - dist_mat[pv, v]
                        eff_d2 = float(d_rel2) - (empty_bonus if r_len[r1] == 1 else 0.0)
                        if eff_d2 < -1e-6:
                            d1, emp = _remove_customer(u, nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, dist_mat, demands)
                            d2, _ = _insert_after(u, r2, pv, nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, dist_mat, demands)
                            total_dist += d1 + d2
                            n_active -= emp
                            dirty[r1] = 1
                            dirty[r2] = 1
                            improved = True
                            r1_improved = True
                            break

                    # 2b. Inter-route Swap (1-1): swap u (in r1) and v (in r2)
                    dem_v = demands[v]
                    if r_load[r1] - dem_u + dem_v <= cap and r_load[r2] - dem_v + dem_u <= cap:
                        pv = prv[v]
                        nv = nxt[v]
                        d_swap = (
                            (dist_mat[pu, v] + dist_mat[v, nu] - dist_mat[pu, u] - dist_mat[u, nu])
                            + (dist_mat[pv, u] + dist_mat[u, nv] - dist_mat[pv, v] - dist_mat[v, nv])
                        )
                        if d_swap < 0:
                            # Remove both and re-insert
                            d_rm1, _ = _remove_customer(u, nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, dist_mat, demands)
                            d_rm2, _ = _remove_customer(v, nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, dist_mat, demands)
                            d_in1, _ = _insert_after(v, r1, pu, nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, dist_mat, demands)
                            d_in2, _ = _insert_after(u, r2, pv, nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, dist_mat, demands)
                            total_dist += d_rm1 + d_rm2 + d_in1 + d_in2
                            dirty[r1] = 1
                            dirty[r2] = 1
                            improved = True
                            r1_improved = True
                            break

                    # 2c. Inter-route (2,1) exchange: swap (u, nu) in r1 with v in r2
                    if nu != 0:
                        nnu = nxt[nu]
                        dem_u2 = dem_u + demands[nu]
                        if r_load[r1] - dem_u2 + dem_v <= cap and r_load[r2] - dem_v + dem_u2 <= cap:
                            pv = prv[v]
                            nv = nxt[v]
                            d_21 = (
                                (dist_mat[pu, v] + dist_mat[v, nnu] - dist_mat[pu, u] - dist_mat[nu, nnu])
                                + (dist_mat[pv, u] + dist_mat[nu, nv] - dist_mat[pv, v] - dist_mat[v, nv])
                                + dist_mat[u, nu] - dist_mat[u, nu]  # internal (u,nu) edge preserved
                            )
                            if d_21 < 0:
                                d_rm1, _ = _remove_customer(u, nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, dist_mat, demands)
                                d_rm2, _ = _remove_customer(nu, nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, dist_mat, demands)
                                d_rm3, _ = _remove_customer(v, nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, dist_mat, demands)
                                d_in1, _ = _insert_after(v, r1, pu, nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, dist_mat, demands)
                                d_in2, _ = _insert_after(u, r2, pv, nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, dist_mat, demands)
                                d_in3, _ = _insert_after(nu, r2, u, nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, dist_mat, demands)
                                total_dist += d_rm1 + d_rm2 + d_rm3 + d_in1 + d_in2 + d_in3
                                dirty[r1] = 1
                                dirty[r2] = 1
                                improved = True
                                r1_improved = True
                                break

                        # 2d. Inter-route (2,2) exchange: swap (u, nu) in r1 with (v, nv) in r2
                        nv = nxt[v]
                        if nv != 0:
                            nnv = nxt[nv]
                            pv = prv[v]
                            dem_v2 = dem_v + demands[nv]
                            if r_load[r1] - dem_u2 + dem_v2 <= cap and r_load[r2] - dem_v2 + dem_u2 <= cap:
                                d_22 = (
                                    (dist_mat[pu, v] + dist_mat[nv, nnu] - dist_mat[pu, u] - dist_mat[nu, nnu])
                                    + (dist_mat[pv, u] + dist_mat[nu, nnv] - dist_mat[pv, v] - dist_mat[nv, nnv])
                                )
                                if d_22 < 0:
                                    d_rm1, _ = _remove_customer(u, nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, dist_mat, demands)
                                    d_rm2, _ = _remove_customer(nu, nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, dist_mat, demands)
                                    d_rm3, _ = _remove_customer(v, nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, dist_mat, demands)
                                    d_rm4, _ = _remove_customer(nv, nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, dist_mat, demands)
                                    d_in1, _ = _insert_after(v, r1, pu, nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, dist_mat, demands)
                                    d_in2, _ = _insert_after(nv, r1, v, nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, dist_mat, demands)
                                    d_in3, _ = _insert_after(u, r2, pv, nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, dist_mat, demands)
                                    d_in4, _ = _insert_after(nu, r2, u, nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, dist_mat, demands)
                                    total_dist += d_rm1 + d_rm2 + d_rm3 + d_rm4 + d_in1 + d_in2 + d_in3 + d_in4
                                    dirty[r1] = 1
                                    dirty[r2] = 1
                                    improved = True
                                    r1_improved = True
                                    break

                    # 2e. Inter-route 2-opt* (tail exchange after u in r1 and after v in r2)
                    if nu != 0 and nxt[v] != 0:
                        # Compute prefix load up to u in r1 and up to v in r2
                        p1 = np.int64(0)
                        x = r_head[r1]
                        while x != 0:
                            p1 += demands[x]
                            if x == u:
                                break
                            x = nxt[x]
                        p2 = np.int64(0)
                        y = r_head[r2]
                        while y != 0:
                            p2 += demands[y]
                            if y == v:
                                break
                            y = nxt[y]
                        t1 = r_load[r1] - p1
                        t2 = r_load[r2] - p2
                        if p1 + t2 <= cap and p2 + t1 <= cap:
                            nv = nxt[v]
                            d_2opt_star = (
                                dist_mat[u, nv] + dist_mat[v, nu] - dist_mat[u, nu] - dist_mat[v, nv]
                            )
                            if d_2opt_star < 0:
                                # Swap tails: u -> nv..tail2, v -> nu..tail1
                                tail1 = r_tail[r1]
                                tail2 = r_tail[r2]
                                nxt[u] = nv
                                prv[nv] = u
                                nxt[v] = nu
                                prv[nu] = v
                                r_tail[r1] = tail2
                                r_tail[r2] = tail1
                                r_load[r1] = p1 + t2
                                r_load[r2] = p2 + t1

                                # Recompute r_of, r_len, r_dist for r1 and r2
                                for rr_idx in range(2):
                                    rr = np.int32(r1) if rr_idx == 0 else r2
                                    ln = np.int32(0)
                                    dd = np.int64(0)
                                    prev_c = np.int32(0)
                                    cc = r_head[rr]
                                    while cc != 0:
                                        r_of[cc] = rr
                                        dd += dist_mat[prev_c, cc]
                                        ln += 1
                                        prev_c = cc
                                        cc = nxt[cc]
                                    dd += dist_mat[prev_c, 0]
                                    r_len[rr] = ln
                                    r_dist[rr] = dd

                                total_dist += d_2opt_star
                                dirty[r1] = 1
                                dirty[r2] = 1
                                improved = True
                                r1_improved = True
                                break

                if r1_improved:
                    break

            if not r1_improved:
                dirty[r1] = 0

        if not improved:
            break

    return total_dist, n_active


@njit(cache=True)
def _ruin_and_recreate(
    nxt: np.ndarray,
    prv: np.ndarray,
    r_of: np.ndarray,
    r_head: np.ndarray,
    r_tail: np.ndarray,
    r_load: np.ndarray,
    r_dist: np.ndarray,
    r_len: np.ndarray,
    total_dist: np.int64,
    n_active: int,
    dist_mat: np.ndarray,
    demands: np.ndarray,
    knn: np.ndarray,
    cap: np.int64,
    max_vehicles_eff: int,
    fixed_cost: np.float64,
    cost_per_dist: np.float64,
    ruin_strength: float,
    rng_state: np.ndarray,
    dirty: np.ndarray,
    dissolve_mode: int,
) -> tuple[np.int64, int]:
    """
    SISRs-inspired adjacent string removal (or route-dissolution kick) +
    randomized blink greedy insertion.
    """
    n = dist_mat.shape[0]
    k_nn = knn.shape[1]
    removed = np.empty(n, dtype=np.int32)
    n_rem = 0
    ruined_route = np.zeros(n, dtype=np.uint8)

    if dissolve_mode > 0:
        # Dissolve 1 or 2 shortest/random active routes
        n_to_dissolve = min(dissolve_mode, max(1, n_active - 1))
        for _ in range(n_to_dissolve):
            best_r = -1
            best_score = np.int64(10**12)
            for r in range(n):
                if r_len[r] > 0 and ruined_route[r] == 0:
                    # Slight randomness + prefer smaller routes
                    jitter = int(np.random.randint(0, 6))
                    sc = r_len[r] + jitter
                    if sc < best_score:
                        best_score = sc
                        best_r = r
            if best_r == -1:
                break
            ruined_route[best_r] = 1
            dirty[best_r] = 1
            c = r_head[best_r]
            while c != 0:
                nc = nxt[c]
                d_rm, emp = _remove_customer(c, nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, dist_mat, demands)
                total_dist += d_rm
                n_active -= emp
                removed[n_rem] = c
                n_rem += 1
                c = nc
    else:
        # Adjacent string removals across k_routes nearby routes
        seed = np.random.randint(1, n)
        max_k_routes = max(2, min(n_active, int(2 + ruin_strength * 5)))
        k_routes = np.random.randint(2, max_k_routes + 1)
        max_str_len = max(3, int(6 + ruin_strength * 12))

        # Candidate list starting with seed then knn[seed]
        for step in range(k_nn + 1):
            if k_routes <= 0:
                break
            c_target = seed if step == 0 else knn[seed, step - 1]
            r = r_of[c_target]
            if r < 0 or ruined_route[r] == 1:
                continue
            ruined_route[r] = 1
            dirty[r] = 1
            k_routes -= 1

            r_l = r_len[r]
            str_len = min(r_l, np.random.randint(1, max_str_len + 1))
            # Walk backward a random amount so string is centered near c_target
            back = np.random.randint(0, str_len)
            start_c = c_target
            for _ in range(back):
                if prv[start_c] != 0:
                    start_c = prv[start_c]
                else:
                    break

            # Remove str_len nodes forward (if hit tail, walk backward from original)
            curr = start_c
            removed_here = 0
            while curr != 0 and removed_here < str_len:
                nc = nxt[curr]
                d_rm, emp = _remove_customer(curr, nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, dist_mat, demands)
                total_dist += d_rm
                n_active -= emp
                removed[n_rem] = curr
                n_rem += 1
                removed_here += 1
                curr = nc

    if n_rem == 0:
        return total_dist, n_active

    # Order removed customers: 0=random, 1=demand desc, 2=dist from depot desc, 3=dist from depot asc
    ord_mode = np.random.randint(0, 4)
    if ord_mode == 0:
        for i in range(n_rem - 1, 0, -1):
            j = np.random.randint(0, i + 1)
            tmp = removed[i]
            removed[i] = removed[j]
            removed[j] = tmp
    else:
        keys = np.empty(n_rem, dtype=np.int64)
        for i in range(n_rem):
            c = removed[i]
            if ord_mode == 1:
                keys[i] = -demands[c]
            elif ord_mode == 2:
                keys[i] = -dist_mat[0, c]
            else:
                keys[i] = dist_mat[0, c]
        order = np.argsort(keys)
        sorted_rem = np.empty(n_rem, dtype=np.int32)
        for i in range(n_rem):
            sorted_rem[i] = removed[order[i]]
        for i in range(n_rem):
            removed[i] = sorted_rem[i]

    # Blink greedy insertion
    p_blink = 0.015
    empty_penalty = fixed_cost / max(cost_per_dist, 1e-9)

    for i in range(n_rem):
        u = removed[i]
        dem_u = demands[u]
        best_cost = 1e18
        best_r = -1
        best_after = 0
        first_empty_r = -1

        for r in range(n):
            if r_len[r] == 0:
                if first_empty_r == -1:
                    first_empty_r = r
                continue
            if r_load[r] + dem_u > cap:
                continue

            # Try head (after 0)
            q = r_head[r]
            delta = float(dist_mat[0, u] + dist_mat[u, q] - dist_mat[0, q])
            if delta < best_cost:
                if best_r == -1 or np.random.random() >= p_blink:
                    best_cost = delta
                    best_r = r
                    best_after = 0

            # Try after each node in route r
            c = q
            while c != 0:
                nc = nxt[c]
                delta = float(dist_mat[c, u] + dist_mat[u, nc] - dist_mat[c, nc])
                if delta < best_cost:
                    if best_r == -1 or np.random.random() >= p_blink:
                        best_cost = delta
                        best_r = r
                        best_after = c
                c = nc

        # Consider opening a new route
        if first_empty_r != -1:
            new_route_cost = float(dist_mat[0, u] + dist_mat[u, 0]) + empty_penalty
            if n_active >= max_vehicles_eff:
                new_route_cost += 1e9  # heavy penalty if exceeding max_vehicles
            if best_r == -1 or new_route_cost < best_cost:
                best_r = first_empty_r
                best_after = 0

        d_in, was_emp = _insert_after(u, best_r, best_after, nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, dist_mat, demands)
        total_dist += d_in
        n_active += was_emp
        dirty[best_r] = 1

    return total_dist, n_active


@njit
def _run_metaheuristic_numba(
    routes_flat: np.ndarray,
    route_starts: np.ndarray,
    route_lens: np.ndarray,
    n_init_routes: int,
    dist_mat: np.ndarray,
    demands: np.ndarray,
    knn: np.ndarray,
    cap: np.int64,
    max_vehicles_eff: int,
    fixed_cost: np.float64,
    cost_per_dist: np.float64,
    t_start: float,
    deadline: float,
    seed: int,
):
    """
    Main Numba search loop:
    1. Initial local search polish on construction solution.
    2. Ruin-and-recreate + fast local search + SA acceptance + kicks & restarts.
    3. Enforces monotonic deadline inside the loop.
    Returns best arrays + trace arrays + iteration count + best_time.
    """
    np.random.seed(seed)
    n = dist_mat.shape[0]
    time_limit = max(0.001, deadline - t_start)

    nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len, total_dist, n_active = _build_state_from_routes(
        routes_flat, route_starts, route_lens, n_init_routes, n, dist_mat, demands
    )

    dirty = np.ones(n, dtype=np.uint8)
    total_dist, n_active = _local_search(
        nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len,
        total_dist, n_active, dist_mat, demands, knn, cap,
        fixed_cost, cost_per_dist, dirty, deadline,
    )

    # Best state snapshot
    best_nxt = nxt.copy()
    best_prv = prv.copy()
    best_r_of = r_of.copy()
    best_r_head = r_head.copy()
    best_r_tail = r_tail.copy()
    best_r_load = r_load.copy()
    best_r_dist = r_dist.copy()
    best_r_len = r_len.copy()
    best_dist = total_dist
    best_n_active = n_active

    def _obj(td: np.int64, na: int) -> float:
        pen = 1e9 * max(0, na - max_vehicles_eff)
        return cost_per_dist * float(td) + fixed_cost * float(na) + pen

    best_obj = _obj(best_dist, best_n_active)
    cur_obj = best_obj

    with objmode(now="float64"):
        now = time.monotonic()
    best_time = now - t_start

    # Trace buffers (max 5000 entries)
    max_trace = 5000
    trace_t = np.zeros(max_trace, dtype=np.float64)
    trace_d = np.zeros(max_trace, dtype=np.int64)
    trace_v = np.zeros(max_trace, dtype=np.int32)
    trace_stage = np.zeros(max_trace, dtype=np.int32)  # 1=LS, 2=R&R, 3=Kick/Restart
    n_trace = 0
    if n_trace < max_trace:
        trace_t[n_trace] = best_time
        trace_d[n_trace] = best_dist
        trace_v[n_trace] = best_n_active
        trace_stage[n_trace] = 1
        n_trace += 1

    T_start = max(5.0, 0.015 * float(best_dist) / max(1, n - 1)) * max(cost_per_dist, 1.0)
    T_end = 0.25 * max(cost_per_dist, 1.0)

    # Backup arrays for SA rejection
    bak_nxt = nxt.copy()
    bak_prv = prv.copy()
    bak_r_of = r_of.copy()
    bak_r_head = r_head.copy()
    bak_r_tail = r_tail.copy()
    bak_r_load = r_load.copy()
    bak_r_dist = r_dist.copy()
    bak_r_len = r_len.copy()
    rng_state = np.zeros(1, dtype=np.int64)

    iters = 0
    stagnation = 0
    stagnation_limit = 350

    while True:
        with objmode(now="float64"):
            now = time.monotonic()
        if now >= deadline:
            break

        iters += 1
        elapsed = now - t_start
        prog = min(1.0, elapsed / time_limit)
        T = T_start * ((T_end / T_start) ** prog)

        # Save current state
        bak_nxt[:] = nxt
        bak_prv[:] = prv
        bak_r_of[:] = r_of
        bak_r_head[:] = r_head
        bak_r_tail[:] = r_tail
        bak_r_load[:] = r_load
        bak_r_dist[:] = r_dist
        bak_r_len[:] = r_len
        bak_dist = total_dist
        bak_n_active = n_active

        stage_code = 2
        dissolve_mode = 0
        ruin_strength = 0.3 + 0.5 * (1.0 - prog)

        if stagnation >= stagnation_limit:
            stage_code = 3
            if (iters % (2 * stagnation_limit)) < stagnation_limit:
                # Route-dissolution kick
                dissolve_mode = 2 if n_active > 3 else 1
            else:
                # Restart from best with stronger ruin
                nxt[:] = best_nxt
                prv[:] = best_prv
                r_of[:] = best_r_of
                r_head[:] = best_r_head
                r_tail[:] = best_r_tail
                r_load[:] = best_r_load
                r_dist[:] = best_r_dist
                r_len[:] = best_r_len
                total_dist = best_dist
                n_active = best_n_active
                cur_obj = best_obj
                ruin_strength = 0.85
            stagnation = 0

        dirty[:] = 0
        total_dist, n_active = _ruin_and_recreate(
            nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len,
            total_dist, n_active, dist_mat, demands, knn, cap,
            max_vehicles_eff, fixed_cost, cost_per_dist,
            ruin_strength, rng_state, dirty, dissolve_mode,
        )

        # Fast local search on dirty routes
        total_dist, n_active = _local_search(
            nxt, prv, r_of, r_head, r_tail, r_load, r_dist, r_len,
            total_dist, n_active, dist_mat, demands, knn, cap,
            fixed_cost, cost_per_dist, dirty, deadline,
        )

        new_obj = _obj(total_dist, n_active)
        delta_obj = new_obj - cur_obj

        if new_obj < best_obj - 1e-6:
            best_obj = new_obj
            best_dist = total_dist
            best_n_active = n_active
            best_nxt[:] = nxt
            best_prv[:] = prv
            best_r_of[:] = r_of
            best_r_head[:] = r_head
            best_r_tail[:] = r_tail
            best_r_load[:] = r_load
            best_r_dist[:] = r_dist
            best_r_len[:] = r_len
            with objmode(now2="float64"):
                now2 = time.monotonic()
            best_time = now2 - t_start
            cur_obj = new_obj
            stagnation = 0
            if n_trace < max_trace:
                trace_t[n_trace] = best_time
                trace_d[n_trace] = best_dist
                trace_v[n_trace] = best_n_active
                trace_stage[n_trace] = stage_code
                n_trace += 1
        elif delta_obj <= 0.0 or (T > 1e-9 and np.random.random() < math.exp(-delta_obj / T)):
            cur_obj = new_obj
            stagnation += 1
        else:
            # Revert to backup
            nxt[:] = bak_nxt
            prv[:] = bak_prv
            r_of[:] = bak_r_of
            r_head[:] = bak_r_head
            r_tail[:] = bak_r_tail
            r_load[:] = bak_r_load
            r_dist[:] = bak_r_dist
            r_len[:] = bak_r_len
            total_dist = bak_dist
            n_active = bak_n_active
            stagnation += 1

    return (
        best_nxt, best_r_head, best_r_len, best_dist, best_n_active,
        best_time, iters, trace_t[:n_trace], trace_d[:n_trace], trace_v[:n_trace], trace_stage[:n_trace]
    )


# ---------------------------------------------------------------------------
# Construction Heuristics
# ---------------------------------------------------------------------------

def _construct_clarke_wright(dist_mat: np.ndarray, demands: np.ndarray, cap: int) -> list[list[int]]:
    """Parallel Clarke-Wright Savings algorithm."""
    n = dist_mat.shape[0]
    if n <= 1:
        return []

    # Vectorized savings calculation for i < j in 1..n-1
    idx_i, idx_j = np.triu_indices(n - 1, k=1)
    ci = idx_i + 1
    cj = idx_j + 1
    savings = dist_mat[0, ci] + dist_mat[0, cj] - dist_mat[ci, cj]
    order = np.argsort(-savings, kind="mergesort")

    route_of = np.arange(n, dtype=np.int32)  # route_of[c] = c initially (1-customer routes)
    routes: dict[int, list[int]] = {c: [c] for c in range(1, n)}
    r_load = {c: int(demands[c]) for c in range(1, n)}

    for idx in order:
        if savings[idx] <= 0:
            break
        u = int(ci[idx])
        v = int(cj[idx])
        ru = int(route_of[u])
        rv = int(route_of[v])
        if ru == rv:
            continue
        if r_load[ru] + r_load[rv] > cap:
            continue

        lu = routes[ru]
        lv = routes[rv]
        u_start, u_end = (lu[0] == u), (lu[-1] == u)
        v_start, v_end = (lv[0] == v), (lv[-1] == v)

        if not ((u_start or u_end) and (v_start or v_end)):
            continue

        if u_start:
            lu.reverse()
        if v_end:
            lv.reverse()

        merged = lu + lv
        routes[ru] = merged
        r_load[ru] += r_load[rv]
        for node in lv:
            route_of[node] = ru
        del routes[rv]
        del r_load[rv]

    return list(routes.values())


def _construct_sweep(coords: np.ndarray, demands: np.ndarray, cap: int) -> list[list[int]]:
    """Polar-angle Sweep construction around the depot."""
    n = coords.shape[0]
    if n <= 1:
        return []
    dx = coords[1:, 0] - coords[0, 0]
    dy = coords[1:, 1] - coords[0, 1]
    angles = np.arctan2(dy, dx)
    order = np.argsort(angles, kind="mergesort") + 1

    routes: list[list[int]] = []
    cur: list[int] = []
    load = 0
    for c in order:
        c_int = int(c)
        d = int(demands[c_int])
        if cur and load + d > cap:
            routes.append(cur)
            cur = [c_int]
            load = d
        else:
            cur.append(c_int)
            load += d
    if cur:
        routes.append(cur)
    return routes


def _construct_nearest_neighbour(dist_mat: np.ndarray, demands: np.ndarray, cap: int) -> list[list[int]]:
    """Greedy Nearest Neighbour construction."""
    n = dist_mat.shape[0]
    if n <= 1:
        return []
    unvisited = np.ones(n, dtype=bool)
    unvisited[0] = False
    routes: list[list[int]] = []

    while np.any(unvisited):
        cur_route: list[int] = []
        load = 0
        curr = 0
        while True:
            rem_cap = cap - load
            # Find nearest unvisited feasible customer
            mask = unvisited & (demands <= rem_cap)
            if not np.any(mask):
                break
            dists = np.where(mask, dist_mat[curr], np.iinfo(np.int64).max)
            nxt_c = int(np.argmin(dists))
            cur_route.append(nxt_c)
            unvisited[nxt_c] = False
            load += int(demands[nxt_c])
            curr = nxt_c
        if cur_route:
            routes.append(cur_route)
        else:
            break
    return routes


def _extract_routes(
    best_nxt: np.ndarray,
    best_r_head: np.ndarray,
    best_r_len: np.ndarray,
    node_ids: np.ndarray,
) -> list[list[int]]:
    """Convert Numba linked-list state into external node-ID routes with depot at both ends."""
    depot_id = int(node_ids[0])
    routes: list[list[int]] = []
    for r in range(len(best_r_len)):
        if best_r_len[r] <= 0:
            continue
        seq = [depot_id]
        c = int(best_r_head[r])
        while c != 0:
            seq.append(int(node_ids[c]))
            c = int(best_nxt[c])
        seq.append(depot_id)
        routes.append(seq)
    return routes


# ---------------------------------------------------------------------------
# Public Solver API & CLI
# ---------------------------------------------------------------------------

def solve_vrp(
    instance: VRPInstance | str,
    time_limit: float = 30.0,
    seed: int = 42,
    construction: str = "clarke_wright",
    capacity_override: int | None = None,
    demand_multiplier: float = 1.0,
    max_vehicles: int | None = None,
    fixed_cost: float = 0.0,
    cost_per_dist: float = 1.0,
) -> dict[str, Any]:
    """
    Solve a CVRP instance from scratch within `time_limit` seconds (monotonic clock).
    Returns complete routes, validation result, convergence trace, and timing evidence.
    """
    if isinstance(instance, str):
        inst = parse_vrp_file(instance)
    else:
        inst = instance

    t_start = time.monotonic()
    deadline = t_start + float(time_limit)

    cap = int(capacity_override if capacity_override is not None else inst.capacity)
    eff_dem = effective_demands(inst.demands, demand_multiplier)

    if cap <= 0 or (inst.dimension > 1 and int(np.max(eff_dem[1:])) > cap):
        elapsed = time.monotonic() - t_start
        return {
            "instance_name": inst.name,
            "is_feasible": False,
            "total_distance": 0,
            "num_vehicles": 0,
            "routes": [],
            "route_details": [],
            "elapsed_seconds": elapsed,
            "best_found_at": elapsed,
            "first_feasible_distance": None,
            "first_feasible_time": None,
            "iterations": 0,
            "convergence_trace": [],
            "validation": {
                "is_feasible": False,
                "errors": [
                    f"Infeasible parameters: max customer demand ({int(np.max(eff_dem[1:]))}) exceeds effective capacity ({cap})."
                ],
            },
            "settings": {
                "time_limit": time_limit,
                "seed": seed,
                "construction": construction,
                "capacity": cap,
                "demand_multiplier": demand_multiplier,
                "max_vehicles": max_vehicles,
                "fixed_cost": fixed_cost,
                "cost_per_dist": cost_per_dist,
            },
            "total_cost": None,
        }

    # 1. Exact integer distance matrix + KNN candidate list
    dist_mat = compute_distance_matrix(inst.coords)
    knn = build_knn(dist_mat, k=35)

    # 2. Construction baseline
    c_key = construction.lower().strip()
    if c_key in ("clarke_wright", "cw", "clarke-wright"):
        init_routes = _construct_clarke_wright(dist_mat, eff_dem, cap)
        c_label = "clarke_wright"
    elif c_key == "sweep":
        init_routes = _construct_sweep(inst.coords, eff_dem, cap)
        c_label = "sweep"
    elif c_key in ("nearest_neighbour", "nn", "nearest-neighbour"):
        init_routes = _construct_nearest_neighbour(dist_mat, eff_dem, cap)
        c_label = "nearest_neighbour"
    else:
        raise ValueError(f"Unknown construction method '{construction}'.")

    first_feasible_time = time.monotonic() - t_start
    first_feasible_dist = 0
    for r in init_routes:
        d = int(dist_mat[0, r[0]])
        for k in range(len(r) - 1):
            d += int(dist_mat[r[k], r[k + 1]])
        d += int(dist_mat[r[-1], 0])
        first_feasible_dist += d

    # Pack initial routes into flat arrays for Numba
    n = inst.dimension
    routes_flat = np.zeros(n, dtype=np.int32)
    route_starts = np.zeros(n, dtype=np.int32)
    route_lens = np.zeros(n, dtype=np.int32)
    pos = 0
    for r_i, r in enumerate(init_routes):
        route_starts[r_i] = pos
        route_lens[r_i] = len(r)
        for node in r:
            routes_flat[pos] = node
            pos += 1

    max_veh_eff = int(max_vehicles) if max_vehicles is not None else n

    (
        best_nxt,
        best_r_head,
        best_r_len,
        best_dist,
        best_n_active,
        best_time,
        iters,
        trace_t,
        trace_d,
        trace_v,
        trace_stage,
    ) = _run_metaheuristic_numba(
        routes_flat,
        route_starts,
        route_lens,
        len(init_routes),
        dist_mat,
        eff_dem,
        knn,
        np.int64(cap),
        max_veh_eff,
        np.float64(fixed_cost),
        np.float64(cost_per_dist),
        t_start,
        deadline,
        int(seed),
    )

    elapsed = time.monotonic() - t_start
    final_routes = _extract_routes(best_nxt, best_r_head, best_r_len, inst.node_ids)

    # Independent validation
    val = validate_routes(
        inst,
        final_routes,
        reported_distance=int(best_dist),
        capacity_override=cap,
        demand_multiplier=demand_multiplier,
        max_vehicles=max_vehicles,
    )

    stage_names = {1: "Local Search", 2: "Ruin & Recreate", 3: "Kick / Restart"}
    trace = [
        {
            "time": round(float(first_feasible_time), 4),
            "distance": int(first_feasible_dist),
            "vehicles": len(init_routes),
            "stage": f"Construction ({c_label})",
        }
    ]
    for i in range(len(trace_t)):
        trace.append(
            {
                "time": round(float(trace_t[i]), 4),
                "distance": int(trace_d[i]),
                "vehicles": int(trace_v[i]),
                "stage": stage_names.get(int(trace_stage[i]), "Search"),
            }
        )

    total_cost = float(cost_per_dist) * val["total_distance"] + float(fixed_cost) * val["num_vehicles"]

    return {
        "instance_name": inst.name,
        "is_feasible": val["is_feasible"],
        "total_distance": val["total_distance"],
        "num_vehicles": val["num_vehicles"],
        "routes": final_routes,
        "route_details": val["route_details"],
        "elapsed_seconds": round(elapsed, 4),
        "best_found_at": round(float(best_time), 4),
        "first_feasible_distance": int(first_feasible_dist),
        "first_feasible_time": round(float(first_feasible_time), 4),
        "iterations": int(iters),
        "convergence_trace": trace,
        "validation": val,
        "settings": {
            "time_limit": time_limit,
            "seed": seed,
            "construction": c_label,
            "capacity": cap,
            "demand_multiplier": demand_multiplier,
            "max_vehicles": max_vehicles,
            "fixed_cost": fixed_cost,
            "cost_per_dist": cost_per_dist,
        },
        "total_cost": round(total_cost, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CVRP Solver CLI")
    parser.add_argument("vrp_path", help="Path to .vrp instance file")
    parser.add_argument("--time-limit", type=float, default=30.0, help="Optimization time limit in seconds (default: 30)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument(
        "--construction",
        choices=["clarke_wright", "sweep", "nearest_neighbour"],
        default="clarke_wright",
        help="Construction heuristic",
    )
    parser.add_argument("--capacity", type=int, default=None, help="Optional capacity override")
    parser.add_argument("--demand-multiplier", type=float, default=1.0, help="Optional demand multiplier")
    parser.add_argument("--max-vehicles", type=int, default=None, help="Optional max fleet size")
    parser.add_argument("--fixed-cost", type=float, default=0.0, help="Fixed cost per vehicle")
    parser.add_argument("--cost-per-dist", type=float, default=1.0, help="Cost per distance unit")
    parser.add_argument("--json", action="store_true", help="Output full result as JSON")
    args = parser.parse_args()

    result = solve_vrp(
        args.vrp_path,
        time_limit=args.time_limit,
        seed=args.seed,
        construction=args.construction,
        capacity_override=args.capacity,
        demand_multiplier=args.demand_multiplier,
        max_vehicles=args.max_vehicles,
        fixed_cost=args.fixed_cost,
        cost_per_dist=args.cost_per_dist,
    )

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"Instance: {result['instance_name']} | Feasible: {result['is_feasible']} | "
            f"Distance: {result['total_distance']} | Vehicles: {result['num_vehicles']} | "
            f"Elapsed: {result['elapsed_seconds']}s | Best at: {result['best_found_at']}s | "
            f"First feasible: {result['first_feasible_distance']} | Iterations: {result['iterations']}"
        )
        if not result["is_feasible"]:
            print("Validation errors:", result["validation"]["errors"], file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
