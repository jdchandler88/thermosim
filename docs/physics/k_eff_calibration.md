# Calibration of the effective conductivity (WP23, WP25)

WP23 fitted the constant with `k_eff` conducted explicitly. WP25 then removed `k_eff` from the
time-step limit and refitted it: **`K_EFF_C` is now 5.0**. The current numbers are in "Mixing
split (WP25)" below; the sections before it are the WP23 record, including its run-time cost,
which no longer applies.

## WP23 result

    k_eff = k_mol * max(1, scale * C * Ra^(1/3)),   C = K_EFF_C = 2.0   (was 0.1)
    Ra    = g beta |T_hot - T_bulk| H^3 / (nu alpha)

Only `C` changed. The exponent, `T_hot` (heat-source temperature, capped at the boiling point
+ 30 K), `T_bulk` (mean liquid temperature) and `H` (fill height) are unchanged, and so is
`sim/coefficients.py`.

Across the 13 cases below the time to target of effective-conductivity mode is within **-2.9% to
+2.5%** of flow mode (before: -23.4% to -0.4%).

**The price is run time.** The solver is explicit, so its time step is proportional to
`1 / k_eff`, and `k_eff` is now about 20 times larger. See "Run-time cost".

## Method

Script: [`benchmarks/calibration/calibrate_keff.py`](../../benchmarks/calibration/calibrate_keff.py)
(one case at a time, 20 mm cells, about 0.45 GB peak memory, resumable).

    uv run python benchmarks/calibration/calibrate_keff.py --mode flow --out results
    uv run python benchmarks/calibration/calibrate_keff.py --mode keff --tag before --coeff 0.1 --out results
    uv run python benchmarks/calibration/calibrate_keff.py --mode keff --tag after --out results
    uv run python benchmarks/calibration/calibrate_keff.py --table results --tags before,after

Flow mode (`model.liquid_transport = "flow"`, default Smagorinsky 0.1) is the reference. The
matrix varies the example scenarios:

* `burner_*`: propane kettle (0.36 m, open, wind 2 m/s, target: mean 99 C), 20 / 30 / 40 L,
  100% and 60% of the rated power;
* `element_*`: insulated electric kettle (0.32 m, half lid, U element 5 cm above the base,
  target: probe 1 cm from the wall at z = 0.10 m reads 99 C), 18 / 25 / 35 L, 100% and 50%
  (at 18 L the element legs end at z = 0.20 m instead of 0.25 m);
* `small_pot`: the small-pot example, unchanged (a check case).

## Errors before and after

Time to target in seconds at 20 mm; error = effective / flow - 1.

| case | flow | before (C=0.1) | error | after (C=2) | error |
|---|---|---|---|---|---|
| burner_20L_p100 | 1481 | 1361 | -8.1% | 1462 | -1.3% |
| burner_20L_p60 | 3265 | 2660 | -18.5% | 3189 | -2.3% |
| burner_30L_p100 | 2243 | 2052 | -8.5% | 2213 | -1.4% |
| burner_30L_p60 | 5156 | 4084 | -20.8% | 5038 | -2.3% |
| burner_40L_p100 | 3030 | 2763 | -8.8% | 2989 | -1.3% |
| burner_40L_p60 | 7331 | 5614 | -23.4% | 7188 | -2.0% |
| element_18L_p100 | 1102 | 1062 | -3.7% | 1129 | +2.5% |
| element_18L_p50 | 2334 | 2256 | -3.4% | 2370 | +1.5% |
| element_25L_p100 | 1567 | 1434 | -8.5% | 1557 | -0.7% |
| element_25L_p50 | 3310 | 3062 | -7.5% | 3268 | -1.3% |
| element_35L_p100 | 2221 | 1868 | -15.9% | 2156 | -2.9% |
| element_35L_p50 | 4627 | 4092 | -11.6% | 4537 | -2.0% |
| small_pot | 1283 | 1278 | -0.4% | 1282 | -0.1% |

## Why the old closure heated too fast

State at 75% of the flow-mode time to target (temperatures in C; "surface" is the area mean of
the top cells, "bottom" the mean of the lowest cell layer, evaporation is the cumulative loss):

| case | model | mean | surface | bottom | evaporation (MJ) |
|---|---|---|---|---|---|
| burner_40L_p100 | flow | 84.3 | 85.3 | 84.2 | 1.28 |
| | C=0.1 | 87.4 | 75.6 | 104.9 | 0.79 |
| | C=2 | 84.8 | 84.2 | 85.7 | 1.19 |
| burner_40L_p60 | flow | 92.2 | 92.0 | 92.7 | 4.56 |
| | C=0.1 | 98.1 | 87.4 | 110.7 | 3.58 |
| | C=2 | 92.6 | 92.0 | 93.3 | 4.47 |
| element_25L_p100 | flow | 79.9 | 88.0 | 52.9 | 0.11 |
| | C=0.1 | 80.3 | 72.5 | 85.3 | 0.05 |
| | C=2 | 80.0 | 79.2 | 80.6 | 0.07 |

* **Stratification the wrong way round, hence a cold surface (main cause).** Conduction with a
  finite `k_eff` leaves the liquid hottest next to the source and coldest at the top. Real
  buoyancy does the opposite: hot liquid rises, so the surface is at or above the mean. With
  C=0.1 the surface was 10-15 K too cold, so evaporation (which rises steeply with temperature)
  was far too small. The effect is largest at low power, where evaporation takes a larger share
  of the input.
* **Element cases, target probe.** The closure conducts heat downward as easily as upward, so the
  liquid below and around the element was hot, and the probe at z = 0.10 m read about 6 K above
  the mean. It reached the target early. In flow mode that probe is within 1 K of the mean.
* **Cold liquid below an element** is real in flow mode (bottom layer 53 C against a mean of 80 C)
  and a uniform conductivity cannot reproduce it. A large `k_eff` removes the pool altogether,
  which is why the small fills end up slightly slow (+2.5%) rather than exact.
* **The `T_hot` definition** is not the cause: it only enters through `Ra^(1/3)`, which changes
  `k_eff` weakly.

## Why one constant and no new exponent

Trial values of `C` (worst error over the cases run):

| C | 0.1 | 0.3 | 1 | 2 |
|---|---|---|---|---|
| burner cases | -23.4% | -13.1% | -4.7% | -2.3% |
| element cases | -15.9% | -7.9% | -4.0% | -2.9% / +2.5% |

Partial runs at C=10 (practically well mixed) gave -0.8% for the burners and -1.8% to +3.0% for
the elements, so the result is flat above C of about 2. C=2 is about the smallest value that
meets the 3% goal, and therefore the cheapest. A different Ra exponent would not help: for the
40 L burner `k_eff` is nearly the same at 100% and 60% power (4081 and 3934 W/(m K) at C=1) while
the errors differ by more than a factor of two, because the sensitivity comes from the losses
and not from the closure.

## Run-time cost (WP23, before the split)

Wall time per simulated second on the 4-core development VM (measured around t = 300 s; timings
on this machine vary by about 30%):

| example | dx | C=0.1 | C=2 |
|---|---|---|---|
| propane kettle 40 L | 10 mm | 0.012 s | 0.085 s |
| propane kettle 40 L | 5 mm | 0.095 s | 1.0 s |
| electric kettle 25 L | 10 mm | 0.011 s | 0.041 s |
| electric kettle 25 L | 5 mm | 0.065 s | 0.41 s |
| small pot 5 L | 10 mm | 0.004 s | 0.007 s |
| small pot 5 L | 5 mm | 0.017 s | 0.09 s |

A 45-minute heat-up of the 40 L kettle goes from about 4 to about 45 minutes of wall time at
5 mm (the examples' default cell size), and from about 0.5 to 4 minutes at 10 mm. **Requirement
R2 (under 5 minutes at 5 mm) is missed by a wide margin.** Until the solver changes, use 10 or
20 mm cells for effective-conductivity runs (the burner time to target is insensitive to the
cell size), or set `model.k_eff_scale` below 1 to trade accuracy for speed (`0.5` gives the C=1
row above; `0.05` restores the old model).

At C=2 the 40 L burner time to target is 2989 s at both 20 and 10 mm. The slow grid-convergence
test now runs with `k_eff_scale = 0.05` (the old conductivity), because at the default its 5 mm
level would take about an hour.

## Mixing split (WP25)

### Scheme

`k_eff` (with `C = K_EFF_C = 5.0`) is divided into two parts at every coefficient refresh:

    k_step = k_mol * max(1, min(scale, 0.1 / C) * C * Ra^(1/3))    # at most the pre-WP23 closure
    k_x    = k_eff - k_step

The explicit solver conducts with `k_step` (uniform, as before). After each step the liquid is
relaxed towards its heat-capacity-weighted mean,

    T <- T_m + (T - T_m) * exp(-dt / tau),    tau = H^2 (rho c_p) / (pi^2 k_x)

(`thermosim/solver/mixing.py`). It uses the solver's own cell heat capacities, so energy is
conserved to round-off, it is stable for any `dt`, and nothing crosses the liquid boundary. Flow
mode is unchanged. `coefficients.K_STEP_C = math.inf` turns the split off for comparisons.

* **Why a cap independent of `scale`.** The time step then does not depend on `K_EFF_C` or, above
  `scale = 0.02`, on `k_eff_scale`. Forcing a well-mixed liquid (`k_eff_scale = 100`) is free.
* **Why a global mean.** Real convection here exchanges liquid across the whole vessel (plume up,
  return flow down the walls). A vertical-only or column-wise relaxation cannot carry heat
  radially from the columns above a burner footprint. The global mean met the target, so no
  variant was built.
* **Differences from conducting all of `k_eff`.** Diffusion damps short wavelengths faster than
  long ones; the relaxation damps all at the rate of the longest. Gradients next to the walls,
  base and surface are therefore those of `k_step`, somewhat damped, and larger than with WP23.
  With `C = 2` this left the surface about 2 K below the mean at low burner power (0.6 K with
  WP23), so evaporation was too small and three cases got worse (40 L at 60%: -5.1%). A larger
  `C` (shorter `tau`) repairs this at no cost in run time; `C = 5` was chosen. Raising the cap
  instead also helps but costs run time.

### Errors against flow mode

20 mm cells; flow times are the WP23 reference runs. WP23 is `C = 2` without the split, WP25 is
`C = 5` with it.

| case | flow s | WP23 s | error | WP25 s | error |
|---|---|---|---|---|---|
| burner_20L_p100 | 1481 | 1462 | -1.3% | 1467 | -0.9% |
| burner_20L_p60 | 3265 | 3189 | -2.3% | 3215 | -1.5% |
| burner_30L_p100 | 2243 | 2213 | -1.3% | 2217 | -1.2% |
| burner_30L_p60 | 5156 | 5038 | -2.3% | 5050 | -2.1% |
| burner_40L_p100 | 3030 | 2989 | -1.4% | 2992 | -1.2% |
| burner_40L_p60 | 7331 | 7188 | -2.0% | 7156 | -2.4% |
| element_18L_p100 | 1102 | 1129 | +2.5% | 1139 | +3.4% |
| element_18L_p50 | 2334 | 2370 | +1.5% | 2383 | +2.1% |
| element_25L_p100 | 1567 | 1557 | -0.6% | 1574 | +0.4% |
| element_25L_p50 | 3310 | 3268 | -1.3% | 3295 | -0.5% |
| element_35L_p100 | 2221 | 2156 | -2.9% | 2190 | -1.4% |
| element_35L_p50 | 4627 | 4537 | -1.9% | 4590 | -0.8% |
| small_pot | 1283 | 1282 | -0.1% | 1282 | -0.0% |

All are within -2.4% to +3.4%. The 40 L burner gives 2992 s at 20 mm and 2986 s at 10 and 5 mm.
Run-time measurements are in `benchmarks/RESULTS.md`.

## Validity range and limitations

* Calibrated for water and SG 1.050 wort, 5-40 L, fills of 0.13-0.44 m, 2.5-6.2 kW into the
  liquid, bottom burner or a U element near the base, heating to 90-99 C.
* The reference is the flow solver, not measurements, and inherits its limits: no boiling (wall
  and element cells reach about 120 C), no surface motion, a wall film correlation.
* **Element cases depend on the reference grid.** One spot check (element_18L_p100 at 10 mm):
  flow takes 1000 s against 1102 s at 20 mm, because the finer grid keeps the stratification
  sharper and the target probe, above the element, heats sooner. The mean temperature reaches
  60 and 80 C at the same times on both grids. Against the 10 mm flow run the closure is +13%
  (C=2; 1127 s) and +4% (C=0.1; 1041 s). So the element calibration holds against the 20 mm
  reference only; probe readings in element setups are uncertain by about 10% in time.
* A uniform `k_eff` cannot reproduce the cold pool under an element or any top-bottom
  stratification. Do not use effective-conductivity mode to study temperature differences in
  the liquid; use flow mode.
* Elements high above the base, side elements, ring burners, very viscous or very deep vessels
  and cooling runs were not calibrated.
* `k_eff_scale = 100` still serves as "well mixed" in `docs/validation.md`; with the split it
  costs no run time.
