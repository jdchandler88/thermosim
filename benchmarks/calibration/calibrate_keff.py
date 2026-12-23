"""Calibration runs for the effective-conductivity closure against flow mode (WP23).

    uv run python benchmarks/calibration/calibrate_keff.py --list
    uv run python benchmarks/calibration/calibrate_keff.py --mode flow --out results
    uv run python benchmarks/calibration/calibrate_keff.py --mode keff --tag after --out results
    uv run python benchmarks/calibration/calibrate_keff.py --table results --tags before,after

Cases run one at a time in this process. Each case writes ``<out>/<case>__<tag>.json`` (time to
target and histories at 30 s spacing) as soon as it finishes, and an existing file is skipped, so
an interrupted session can be resumed. Cell size 20 mm, no intermediate snapshots. The tag is
``flow`` in flow mode, otherwise ``--tag`` (default ``keff``). ``--coeff`` overrides
``correlations.K_EFF_C`` for trial fits.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from thermosim.config.io import example_scenarios
from thermosim.config.schema import Burner, Element, Scenario
from thermosim.physics import correlations as cr
from thermosim.sim.model import Model
from thermosim.sources.commands import ScheduleCommand

CELL_M = 0.02
RECORD_S = 30.0


def _propane(volume_l: float, power: float) -> Scenario:
    sc = example_scenarios()["kettle_propane_40L"].model_copy(deep=True)
    sc.liquid.volume_m3 = volume_l * 1e-3
    assert isinstance(sc.heat_source, Burner)
    sc.heat_source.rated_power_W *= power
    if volume_l < 30:  # keep the centre probe (not the target) under the 0.20 m fill at 20 L
        sc.probes[0].position_m = (0.0, 0.0, 0.10)
    return sc


def _electric(volume_l: float, power: float) -> Scenario:
    sc = example_scenarios()["kettle_electric_insulated"].model_copy(deep=True)
    sc.liquid.volume_m3 = volume_l * 1e-3
    assert isinstance(sc.heat_source, Element)
    sc.heat_source.rated_power_W *= power
    if volume_l < 20:  # keep the element legs under the surface (fill 0.22 m at 18 L)
        for i in (0, 3):
            x, y, _ = sc.heat_source.path_m[i]
            sc.heat_source.path_m[i] = (x, y, 0.20)
    return sc


CASES: dict[str, Callable[[], Scenario]] = {
    **{
        f"burner_{v}L_p{int(100 * p)}": (lambda v=v, p=p: _propane(v, p))  # type: ignore[misc]
        for v in (20, 30, 40)
        for p in (1.0, 0.6)
    },
    **{
        f"element_{v}L_p{int(100 * p)}": (lambda v=v, p=p: _electric(v, p))  # type: ignore[misc]
        for v in (18, 25, 35)
        for p in (1.0, 0.5)
    },
    "small_pot": lambda: example_scenarios()["small_pot_stove"].model_copy(deep=True),
}


def run_case(sc: Scenario, mode: str, cell_m: float) -> dict[str, Any]:
    sc.simulation.cell_size_m = cell_m
    sc.simulation.snapshot_interval_s = sc.simulation.max_sim_time_s
    sc.model.liquid_transport = "flow" if mode == "flow" else "effective_conductivity"
    m = Model(sc, ScheduleCommand(sc))
    grid = m.domain.grid
    vol = grid.volume
    layer_vol = vol.sum(axis=(0, 1))
    wet = layer_vol > 0
    surf, surf_a = grid.surface_cells, grid.surface_area
    hist: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    while m.stop_reason is None:
        m.advance(m.state.t + RECORD_S)
        T = m.state.T_liquid
        layers = (T * vol).sum(axis=(0, 1))[wet] / layer_vol[wet] - 273.15
        s = m.recorder.samples[-1]
        c = m._cache.coeffs
        assert c is not None
        hist.append(
            {
                "t": round(m.state.t, 2),
                "mean": s.T_mean - 273.15,
                "surface": float(np.dot(T.reshape(-1)[surf], surf_a) / surf_a.sum()) - 273.15,
                "layers": [round(float(x), 2) for x in layers],
                "probes": {k: v - 273.15 for k, v in s.probes.items()},
                "shell_mean": s.T_shell_mean - 273.15,
                "k_liquid": float(c.k_liquid.max()),
                "flows": {k: float(v) for k, v in vars(s.cumulative).items()},
            }
        )
    res = m.build_result(time.perf_counter() - t0)
    s = res.summary
    return {
        "mode": mode,
        "cell_m": cell_m,
        "time_to_target_s": s.time_to_target_s,
        "stop": s.stop_reason.value,
        "energy_balance": s.energy_balance_rel_error,
        "wall_s": time.perf_counter() - t0,
        "peak_rss_MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "history": hist,
    }


def table(out: Path, tags: list[str]) -> None:
    def ttt(case: str, tag: str) -> float | None:
        f = out / f"{case}__{tag}.json"
        return json.loads(f.read_text())["time_to_target_s"] if f.exists() else None

    head = "| case | flow s |" + "".join(f" {t} s | {t} err |" for t in tags)
    print(head)
    print("|---|" + "---|" * (1 + 2 * len(tags)))
    for case in CASES:
        ref = ttt(case, "flow")
        row = f"| {case} | {ref:.0f} |" if ref else f"| {case} | - |"
        for tag in tags:
            v = ttt(case, tag)
            row += f" {v:.0f} | {100 * (v / ref - 1):+.1f}% |" if v and ref else " - | - |"
        print(row)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--mode", choices=("flow", "keff"), default="keff")
    ap.add_argument("--tag", default="keff")
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--cell-size", type=float, default=CELL_M)
    ap.add_argument("--coeff", type=float, help="override correlations.K_EFF_C")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--table", type=Path)
    ap.add_argument("--tags", default="keff")
    args = ap.parse_args()
    if args.list:
        print("\n".join(CASES))
        return
    if args.table:
        table(args.table, args.tags.split(","))
        return
    if args.coeff is not None:
        cr.K_EFF_C = args.coeff
    args.out.mkdir(parents=True, exist_ok=True)
    tag = "flow" if args.mode == "flow" else args.tag
    for name in args.cases.split(","):
        path = args.out / f"{name}__{tag}.json"
        if path.exists():
            continue
        r = run_case(CASES[name](), args.mode, args.cell_size)
        path.write_text(json.dumps(r))
        print(
            f"{name} {tag}: ttt={r['time_to_target_s']} {r['stop']} wall={r['wall_s']:.0f}s "
            f"rss={r['peak_rss_MB']:.0f}MB ebal={r['energy_balance']:.1e}",
            flush=True,
        )


if __name__ == "__main__":
    main()
