"""Operator-split mixing of the liquid for the effective-conductivity mode (WP25).

The explicit step limit is proportional to ``1 / k_liquid``. The calibrated effective
conductivity is thousands of W/(m K), so the solver conducts with a bounded ``k_step`` and the
excess ``k_x = k_eff - k_step`` is applied after the step as a relaxation of every liquid cell
towards the heat-capacity-weighted mean ``T_m``:

    T <- T_m + (T - T_m) exp(-dt / tau),    tau = H^2 (rho c_p) / (pi^2 k_x)

``tau`` is the decay time of the slowest mode of diffusion with conductivity ``k_x`` and no-flux
boundaries over the liquid height ``H``. The update is exact in time, stable for any ``dt`` and
conserves ``sum C T`` to round-off. No heat crosses the boundary of the liquid.

The kernel is one reduction and one point-wise update. It is serial: the liquid cells form a
few long contiguous runs of the flat array, over which the loops vectorize, and the whole pass
is cheaper than waking the threads.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from thermosim.core.types import F64, I64


def liquid_runs(liq_flat: I64) -> tuple[I64, I64, I64]:
    """Contiguous runs of the (sorted) flat indices of the liquid cells.

    Returns:
        For each run: the first flat index, the first compact index and the length.
    """
    breaks = np.flatnonzero(np.diff(liq_flat) != 1) + 1
    comp = np.concatenate([[0], breaks]).astype(np.int64)[: liq_flat.size]
    length = np.diff(np.append(comp, liq_flat.size)).astype(np.int64)
    return liq_flat[comp].astype(np.int64), comp, length


# "reassoc" lets the sums vectorize; the result is still the same on every run.
@njit(cache=True, nogil=True, fastmath={"reassoc", "contract"})
def _run_sums(T: F64, cap: F64, T_ref: float) -> tuple[float, float]:
    heat = 0.0
    total = 0.0
    for i in range(T.size):
        heat += cap[i] * (T[i] - T_ref)
        total += cap[i]
    return heat, total


@njit(cache=True, nogil=True)
def relax(T: F64, cap: F64, start: I64, comp: I64, length: I64, removed: float) -> None:
    """Remove the fraction ``removed`` of every liquid cell's deviation from the mean, in place.

    Args:
        T: flat (full grid) temperatures, K; only the cells in the runs are touched.
        cap: heat capacity of each liquid cell, J/K (compact order).
        start, comp, length: the runs of `liquid_runs` (at least one).
        removed: ``1 - exp(-dt / tau)``.
    """
    T_ref = T[start[0]]  # sum differences, not absolute temperatures: less round-off
    heat = 0.0
    total = 0.0
    for r in range(start.size):
        s, c, n = start[r], comp[r], length[r]
        h, w = _run_sums(T[s : s + n], cap[c : c + n], T_ref)
        heat += h
        total += w
    T_mean = T_ref + heat / total
    for r in range(start.size):
        t = T[start[r] : start[r] + length[r]]
        for i in range(t.size):
            t[i] -= removed * (t[i] - T_mean)
