"""Global Heterosynaptic Bit-Budget Allocator (Convex-Hull Lagrangian / LP)."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
from typing import Sequence


@dataclass
class AllocationUnit:
    """One quantizable unit (e.g., an MoE expert or attention module)."""

    name: str
    num_params: int
    distortions: dict[str, float]  # mode -> weighted error Tr((W-W_hat) H (W-W_hat)^T)
    costs_bits: dict[str, float]   # mode -> exact total bits including scales/EoRA
    locked_mode: str | None = None


@dataclass
class AllocationResult:
    """Result of global bit allocation across all units."""

    chosen_modes: dict[str, str]
    total_params: int
    total_bits: float
    total_distortion: float
    achieved_bpw: float
    mode_counts: dict[str, int]


def _lower_convex_hull(
    options: list[tuple[str, float, float]],
) -> list[tuple[str, float, float]]:
    """Filter (mode, cost_bits, distortion) to its lower convex hull (decreasing D, increasing C)."""
    # Sort by increasing cost; for equal cost keep lowest distortion
    options = sorted(options, key=lambda x: (x[1], x[2]))
    dedup: list[tuple[str, float, float]] = []
    for m, c, d in options:
        if not dedup or c > dedup[-1][1]:
            if not dedup or d < dedup[-1][2]:
                dedup.append((m, c, d))

    hull: list[tuple[str, float, float]] = []
    for pt in dedup:
        while len(hull) >= 2:
            _, c1, d1 = hull[-2]
            _, c2, d2 = hull[-1]
            _, c3, d3 = pt
            # Slope (d1 - d2)/(c2 - c1) must be strictly greater than (d2 - d3)/(c3 - c2)
            # Equivalently, (d1 - d2)*(c3 - c2) <= (d2 - d3)*(c2 - c1) means middle point is dominated
            if (d1 - d2) * (c3 - c2) <= (d2 - d3) * (c2 - c1):
                hull.pop()
            else:
                break
        hull.append(pt)
    return hull


def solve_global_allocation(
    units: Sequence[AllocationUnit],
    target_avg_bpw: float,
) -> AllocationResult:
    """Solve global constrained distortion minimization under a target BPW budget.

    Uses exact lower-convex-hull Lagrangian greedy stepping over marginal
    distortion reduction per bit (Delta D / Delta bits). Scales to >10,240
    experts in milliseconds while respecting locked units.
    """
    if not units:
        raise ValueError("units must be non-empty")

    total_params = sum(u.num_params for u in units)
    budget_bits = float(target_avg_bpw) * float(total_params)

    chosen_modes: dict[str, str] = {}
    used_bits = 0.0
    total_dist = 0.0

    unit_hulls: list[tuple[AllocationUnit, list[tuple[str, float, float]]]] = []
    unit_idx: list[int] = []
    heap: list[tuple[float, int]] = []  # (-slope, unit_pos)

    for u in units:
        if u.locked_mode is not None:
            if u.locked_mode not in u.costs_bits:
                raise ValueError(f"Locked mode {u.locked_mode!r} missing from unit {u.name!r}")
            chosen_modes[u.name] = u.locked_mode
            used_bits += u.costs_bits[u.locked_mode]
            total_dist += u.distortions[u.locked_mode]
        else:
            opts = [(m, u.costs_bits[m], u.distortions[m]) for m in u.costs_bits]
            hull = _lower_convex_hull(opts)
            pos = len(unit_hulls)
            unit_hulls.append((u, hull))
            unit_idx.append(0)
            m0, c0, d0 = hull[0]
            chosen_modes[u.name] = m0
            used_bits += c0
            total_dist += d0
            if len(hull) > 1:
                _, c1, d1 = hull[1]
                slope = (d0 - d1) / max(c1 - c0, 1e-12)
                heapq.heappush(heap, (-slope, pos))

    if used_bits > budget_bits + 1e-6:
        min_bpw = used_bits / float(total_params)
        raise ValueError(
            f"Target BPW {target_avg_bpw:.4f} is infeasible; minimum feasible BPW is {min_bpw:.4f}"
        )

    # Greedily advance highest-gain-per-bit steps that fit remaining budget
    while heap:
        neg_slope, pos = heapq.heappop(heap)
        u, hull = unit_hulls[pos]
        cur = unit_idx[pos]
        nxt = cur + 1
        _, c_cur, d_cur = hull[cur]
        m_nxt, c_nxt, d_nxt = hull[nxt]
        delta_bits = c_nxt - c_cur

        if used_bits + delta_bits <= budget_bits + 1e-6:
            used_bits += delta_bits
            total_dist += (d_nxt - d_cur)
            unit_idx[pos] = nxt
            chosen_modes[u.name] = m_nxt
            if nxt + 1 < len(hull):
                _, c_after, d_after = hull[nxt + 1]
                next_slope = (d_nxt - d_after) / max(c_after - c_nxt, 1e-12)
                heapq.heappush(heap, (-next_slope, pos))

    mode_counts: dict[str, int] = {}
    for m in chosen_modes.values():
        mode_counts[m] = mode_counts.get(m, 0) + 1

    return AllocationResult(
        chosen_modes=chosen_modes,
        total_params=total_params,
        total_bits=used_bits,
        total_distortion=total_dist,
        achieved_bpw=used_bits / float(total_params),
        mode_counts=mode_counts,
    )
