# Changelog

## Unreleased

- Add `assess_sample_points` (`anyfatigue.timeseries`): rainflow damage from stress histories that are
  ready, for example hot-spot stresses read from a solid model. Same steps and result as
  `assess_time_series`.
- A load block is refused when a case time is not a finite real number, when the times it does have are
  out of order (also when another case has none), or when its record is endless. Before, a NaN between good
  times was ignored, one missing time switched off the order check, and an endless record gave zero damage.
- Changed result: `assess_time_series` takes the exact record length when the first and last case times have
  different number types (for example `float` beside `np.float32`). NumPy could round both to the shorter type and
  give a wrong length, and damage follows one over the length. With clock times near 1.7e9 s, a 65 s record was
  taken as 128 s: usage 0.704 (pass) is now 1.387 (fail). For ordinary times the change is small: up to about
  0.001 % in damage with `np.float32` and up to about 2.4 % with `np.float16`, up or down, in our examples. `Decimal`
  times are subtracted exactly too, no longer rounded to the active decimal precision. When all times are of one
  Python or NumPy float type, this changes nothing.
- Add the `fatigue` provider for the `anyxmcp` host (`anyfatigue.mcp_provider`): S-N curves,
  allowable cycles, Miner damage and the simplified Weibull method.
- Add opt-in fixed-plane normal-master/global-shear-range shell fatigue, explicit gamma and
  directional S-N assignments, weld-normal baseline, directional damage reports and saved
  definition/CLI integration. Preserve the scalar default and extraction methods.
- Guard the scalar GUI against silently discarding multidirectional settings.
- See `docs/MULTIDIRECTIONAL.md` for the method subset, source editions and verification limits.

## 0.1.0 (unreleased)

First implementation.

* S-N curves from DNV-RP-C203 (April 2010) Tables 2-1 to 2-3 (in air, seawater with
  cathodic protection, free corrosion), thickness correction, SCF, custom curves.
* Simplified Weibull fatigue (DNV-RP-C203 section 5, D.13-1) from one load case per
  condition; reproduces ANYstructure's `CalcFatigue`.
* Rainflow time-series fatigue from a series of quasi-static load cases, using
  ANYtimeseries for counting; optional non-welded mean-stress reduction (2.5.1).
* Stress locations: elements, lines of nodes, interpolated points; direct or DNV hot-spot
  (method A and B) read-out; weld-direction resolution and DNV effective hot-spot range.
* ANYfem adapter for linear-static results (in-process); stress exchange file (`.npz`)
  and stress-history CSV for use without ANYfem.
* Reader for saved ANYfem projects (`.anyres.h5` sidecars): lazy, global surface stresses,
  patch-recovered nodal stresses with unqualified-node fallback, times from the project's load
  cases; available in the GUI, the CLI (`--anyfem`) and the API.
* Results, reports, the CLI and the GUI state that the S-N data are from the April 2010
  edition and that a newer one (2024-10, amended 2025-10) has not been checked.
* MPL-2.0 licence.
* Qt GUI (`run_gui.py`) in ANYfem's workbench style, command line, saved analysis files,
  CSV / JSON / Markdown reports.
