"""Operator-split mixing of the effective-conductivity mode (WP25)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from thermosim.solver import ThermalSolver
from thermosim.solver.mixing import liquid_runs
from thermosim.testing.synthetic import box_domain, uniform_coefficients


def _setup(uniform: float | None = None):  # type: ignore[no-untyped-def]
    """A solver and a state with random temperatures and heat capacities, after one step."""
    rng = np.random.default_rng(3)
    domain = box_domain(6, 5, 8, 0.01)
    solver = ThermalSolver(domain)
    coeffs = uniform_coefficients(domain)
    coeffs.rho_c_liquid = rng.uniform(3.0e6, 4.5e6, domain.grid.shape)
    state = solver.initial_state(300.0, 300.0, 293.15)
    solver.step(state, coeffs, 0.5 * solver.stable_dt(coeffs))
    liq = domain.grid.is_liquid
    state.T_liquid[liq] = 320.0 if uniform is None else uniform
    if uniform is None:
        state.T_liquid[liq] += rng.uniform(-20.0, 20.0, int(liq.sum()))
    cap = (coeffs.rho_c_liquid * domain.grid.volume)[liq]
    return solver, state, liq, cap, float(cap.sum() / domain.grid.volume[liq].sum())


def test_mixing_conserves_energy_to_round_off() -> None:
    solver, state, liq, cap, _ = _setup()
    before = float(np.sum(cap * state.T_liquid[liq]))
    t = state.t
    for _ in range(100):
        solver.mix_liquid(state, 0.7, 5000.0, 0.08)
    assert float(np.sum(cap * state.T_liquid[liq])) == pytest.approx(before, rel=1e-13)
    assert state.t == t


def test_mixing_a_uniform_field_does_nothing() -> None:
    solver, state, liq, _, _ = _setup(uniform=333.3)
    solver.mix_liquid(state, 1.0, 5000.0, 0.08)
    assert np.all(state.T_liquid[liq] == 333.3)


@pytest.mark.parametrize("k_mix", [0.0, -5.0])
def test_no_excess_conductivity_no_mixing(k_mix: float) -> None:
    solver, state, _, _, _ = _setup()
    before = state.T_liquid.copy()
    solver.mix_liquid(state, 1.0, k_mix, 0.08)
    assert np.array_equal(state.T_liquid, before)


def test_mixing_relaxes_towards_the_weighted_mean_with_tau() -> None:
    solver, state, liq, cap, rho_c = _setup()
    before = state.T_liquid[liq].copy()
    mean = float(np.sum(cap * before) / cap.sum())
    k_mix, height, dt = 2000.0, 0.08, 1.3
    tau = height**2 * rho_c / (math.pi**2 * k_mix)
    solver.mix_liquid(state, dt, k_mix, height)
    expected = mean + (before - mean) * math.exp(-dt / tau)
    assert state.T_liquid[liq] == pytest.approx(expected, rel=1e-13)


def test_liquid_runs_cover_every_cell_once() -> None:
    flat = np.array([2, 3, 4, 7, 9, 10], dtype=np.int64)
    start, comp, length = liquid_runs(flat)
    assert start.tolist() == [2, 7, 9]
    assert comp.tolist() == [0, 3, 4]
    assert length.tolist() == [3, 1, 2]
