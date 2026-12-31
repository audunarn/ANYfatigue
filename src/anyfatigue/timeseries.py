"""Quasi-static time-series fatigue by rainflow counting.

ANYfem solves a *series* of load cases (a wave, a sea state, a stepped
operation) that together form a quasi-static load history.  Each step has a
stress tensor at every sample point; the chosen :class:`StressMeasure` reduces it
to one signed stress history per point and surface.  That history is rainflow
counted (ANYtimeseries), each cycle is entered into the S-N curve and the
damage of the record is extrapolated to the share of the design life that the
record represents::

    D_block = (T_exposure / T_record) * sum(n_i / N_i)
    T_exposure = exposure_fraction * design_life

Blocks are independent records (for example sea states of a scatter diagram);
their damages add (Palmgren-Miner).  ``T_record`` is ``duration_s`` when given,
otherwise the span of the case times, last minus first.

The record is treated as non-repeating: its first and last samples start and
close half cycles.  For a record that genuinely repeats, close it (append the
first sample) so that its half cycles pair up.

:func:`assess_time_series` reads the stress histories from a stress source (a
shell mesh); :func:`assess_sample_points` takes histories that are ready, for
example hot-spot stresses read from a solid model.  Everything after the
read-out is the same code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from decimal import Decimal
from fractions import Fraction
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import __version__
from .damage import SECONDS_PER_YEAR, miner_damage, non_welded_mean_stress_factor
from .errors import InputError
from .extract import SamplePoint, extract
from .measures import StressMeasure, plane_basis
from .model import StressSource
from .multidirectional import (
    METHOD_ID, METHOD_SOURCE, METHOD_WARNINGS, MultidirectionalSettings,
    _assess_multidirectional_point,
)
from .rainflow import CycleTable, count_rainflow_cycles, rainflow_backend_version
from .results import AssessmentResult, PartResult, PointResult
from .sn_curves import STANDARD_EDITION, SNCurve, edition_warnings

__all__ = ["LoadBlock", "TimeSeriesSettings", "assess_sample_points", "assess_time_series"]

MEAN_STRESS = ("none", "non_welded")


@dataclass(frozen=True)
class LoadBlock:
    """An ordered series of load cases and the share of life it represents."""

    name: str
    cases: Tuple[str, ...]
    exposure_fraction: float = 1.0
    duration_s: Optional[float] = None

    def __post_init__(self) -> None:
        if not self.name:
            raise InputError("a load block needs a name")
        cases = tuple(str(c) for c in self.cases)
        if len(cases) < 2:
            raise InputError(f"block {self.name!r}: a time series needs at least two load cases")
        object.__setattr__(self, "cases", cases)
        if not (math.isfinite(self.exposure_fraction) and 0.0 <= self.exposure_fraction <= 1.0):
            raise InputError(f"block {self.name!r}: exposure fraction must be in [0, 1]")
        if self.duration_s is not None and not (
            math.isfinite(self.duration_s) and self.duration_s > 0.0
        ):
            raise InputError(f"block {self.name!r}: duration must be positive")

    def to_dict(self) -> dict:
        return {
            "name": self.name, "cases": list(self.cases),
            "exposure_fraction": self.exposure_fraction, "duration_s": self.duration_s,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LoadBlock":
        return cls(**data)


@dataclass(frozen=True)
class TimeSeriesSettings:
    curve: SNCurve
    thickness_mm: float
    design_life_years: float
    dff: float
    blocks: Tuple[LoadBlock, ...]
    scf: float = 1.0
    measure: StressMeasure = StressMeasure("normal_to_weld")
    mean_stress: str = "none"
    multidirectional: Optional[MultidirectionalSettings] = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.thickness_mm) and self.thickness_mm > 0.0):
            raise InputError("thickness must be positive (mm)")
        if not (math.isfinite(self.design_life_years) and self.design_life_years > 0.0):
            raise InputError("design life must be positive (years)")
        if not (math.isfinite(self.dff) and self.dff > 0.0):
            raise InputError("design fatigue factor must be positive")
        if not (math.isfinite(self.scf) and self.scf > 0.0):
            raise InputError("SCF must be positive")
        if self.mean_stress not in MEAN_STRESS:
            raise InputError(f"mean_stress must be one of {MEAN_STRESS}")
        blocks = tuple(self.blocks)
        if not blocks:
            raise InputError("at least one load block is required")
        names = [b.name for b in blocks]
        if len(set(names)) != len(names):
            raise InputError("load block names must be unique")
        if sum(b.exposure_fraction for b in blocks) > 1.0 + 1e-9:
            raise InputError("the block exposure fractions add up to more than 1")
        if self.measure.kind == "dnv_effective":
            raise InputError(
                "the DNV effective hot-spot stress is defined for stress ranges; "
                "it cannot be used for a signed time history"
            )
        if self.multidirectional is not None:
            md = self.multidirectional
            if not isinstance(md, MultidirectionalSettings):
                raise InputError("multidirectional must be MultidirectionalSettings")
            if self.mean_stress != "none" or self.measure != StressMeasure("normal_to_weld"):
                raise InputError("multidirectional fatigue requires normal_to_weld and mean_stress='none'")
            if md.planes[0].curve != self.curve:
                raise InputError("the zero-degree plane curve must equal the baseline curve")
        object.__setattr__(self, "blocks", blocks)

    def to_dict(self) -> dict:
        return {
            "curve": self.curve.to_dict(), "thickness_mm": self.thickness_mm,
            "design_life_years": self.design_life_years, "dff": self.dff,
            "scf": self.scf, "measure": self.measure.to_text(),
            "mean_stress": self.mean_stress,
            "blocks": [b.to_dict() for b in self.blocks],
            **({"multidirectional": self.multidirectional.to_dict()}
               if self.multidirectional is not None else {}),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TimeSeriesSettings":
        body = dict(data)
        md = body.pop("multidirectional", None)
        return cls(
            multidirectional=MultidirectionalSettings.from_dict(md) if md is not None else None,
            curve=SNCurve.from_dict(body.pop("curve")),
            blocks=tuple(LoadBlock.from_dict(b) for b in body.pop("blocks")),
            measure=StressMeasure.parse(body.pop("measure")),
            **body,
        )


_ARRAYS = (np.ndarray, np.memmap)  # exactly these: another array type may carry units or missing values
_NUMPY_NUMBERS = {np.dtype(code).type for code in "bBhHiIlLqQefdg"}  # NumPy's own, not types other packages register
_NUMBERS = {int, float, Decimal, Fraction} | _NUMPY_NUMBERS


def _refuse_other_than_numbers(value: Any, what: str) -> None:
    """Only NumPy arrays, lists and tuples of real numbers without missing entries are read.

    NumPy drops the masks inside a list, imaginary parts, time units, and what another array type (dask, xarray,
    pint) knows about missing values or units.  So each value must be known to be a plain number.
    """

    if isinstance(value, np.ma.MaskedArray):
        raise InputError(f"{what}: masked arrays may have missing (masked) values or units; give plain arrays")
    if type(value) in _ARRAYS and value.dtype != object:
        if value.dtype.type not in _NUMPY_NUMBERS:
            raise InputError(f"{what} must be finite real numbers, not {value.dtype} values")
    elif type(value) in (*_ARRAYS, list, tuple):
        for v in value.flat if type(value) in _ARRAYS else value:
            _refuse_other_than_numbers(v, what)
    elif type(value) not in _NUMBERS:
        raise InputError(f"{what} must be NumPy arrays or lists of finite real numbers, not {type(value).__name__}")


def _real(value: Any, what: str) -> np.ndarray:
    """``value`` as an array of finite floats."""

    try:
        _refuse_other_than_numbers(value, what)
    except RecursionError:
        raise InputError(f"{what} are nested too deeply") from None
    try:
        with np.errstate(invalid="ignore", over="ignore"):
            a = np.array(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise InputError(f"{what} must be finite real numbers ({error})") from None
    if not np.all(np.isfinite(a)):
        raise InputError(f"{what} must be finite")
    return a


def _time(value: Any, where: str) -> Any:
    """``value`` itself once it is one finite real number, taken out of a zero-dimensional array."""

    if _real(value, f"{where}: a case time").ndim:
        raise InputError(f"{where}: a case time must be one number")
    while isinstance(value, np.ndarray) and value.ndim == 0:
        value = value[()]
    if type(value) not in _NUMBERS:
        raise InputError(f"{where}: a case time must be one number")
    return value


def _exact(value: Any) -> Fraction:
    value = value.item() if isinstance(value, np.integer) else value
    return Fraction(*value.as_integer_ratio())


def _span(first: Any, last: Any) -> float:
    """``last - first``: in their own type for two NumPy floats of one type, else exact and rounded once."""

    if isinstance(first, np.floating) and type(first) is type(last):
        with np.errstate(over="ignore"):
            native = float(last - first)
        if math.isfinite(native):
            return native
    try:
        return float(_exact(last) - _exact(first))
    except OverflowError:
        return math.inf


def _span_as_before(first: Any, last: Any) -> Optional[float]:
    """``last - first`` of the times just as they were given, as the shell route has always taken it, so that no earlier result changes.

    Known limit: for times of different types (``float`` beside ``np.float32``) NumPy may round to the shorter
    type.  ``None`` when the plain difference is no positive finite number: then :func:`_span` gives it exactly.
    """

    try:
        with np.errstate(all="ignore"):
            plain = float(last - first)
    except (TypeError, ArithmeticError):
        return None
    return plain if math.isfinite(plain) and plain > 0.0 else None


def _block_geometry(block: LoadBlock, case_index: Callable[[str], int], case_times: Sequence[Optional[float]],
                    span_first: Callable[[Any, Any], Optional[float]] = lambda first, last: None):
    """Rows, times (or ``None``) and record duration of a block; only its own load cases are looked at.

    The times these cases do have must be finite and increasing, also when ``duration_s`` is given or other
    cases have none.  The duration must come out finite and positive: an endless record would carry no damage.
    """

    rows = [case_index(c) for c in block.cases]
    if len(set(rows)) != len(rows):
        raise InputError(f"block {block.name!r}: a load case appears twice")
    times = [None if case_times[r] is None else _time(case_times[r], f"block {block.name!r}") for r in rows]
    have_times = all(t is not None for t in times)
    known = [_exact(t) for t in times if t is not None]
    if any(b <= a for a, b in zip(known, known[1:])):
        raise InputError(
            f"block {block.name!r}: load cases must be in strictly increasing time order"
        )
    floats = [float(t) for t in times if t is not None]  # as they are kept in the result
    if any(b <= a for a, b in zip(floats, floats[1:])):
        raise InputError(f"block {block.name!r}: the case times are too close together for their size; give them "
                         "relative to the start of the record")
    if block.duration_s is not None:
        duration = float(block.duration_s)
    elif have_times:
        duration = span_first(case_times[rows[0]], case_times[rows[-1]])
        if duration is None:
            duration = _span(times[0], times[-1])
    else:
        raise InputError(
            f"block {block.name!r}: give duration_s, or provide case times so the "
            "duration of the record is known"
        )
    if not (math.isfinite(duration) and duration > 0.0):
        raise InputError(f"block {block.name!r}: the duration of the record must be finite and positive")
    return rows, (np.asarray(times, dtype=float) if have_times else None), duration


def assess_time_series(
    source: StressSource,
    locations: Sequence,
    settings: TimeSeriesSettings,
    *,
    keep_series: bool = True,
) -> AssessmentResult:
    """Rainflow fatigue damage at every sample point of ``locations``."""

    if not locations:
        raise InputError("at least one stress location is required")
    geometry = {b.name: _block_geometry(b, source.case_index, source.case_times, _span_as_before) for b in settings.blocks}
    points = [p for location in locations for p in extract(source, location)]
    return _assess_points(points, settings, geometry, keep_series,
                          lambda: _provenance(source.nodal_origin, source.provenance, source.case_labels))


def assess_sample_points(
    points: Sequence[SamplePoint],
    case_labels: Sequence[str],
    settings: TimeSeriesSettings,
    *,
    case_times: Optional[Sequence[Optional[float]]] = None,
    stress_origin: str = "ready stress histories",
    provenance: Optional[Mapping[str, object]] = None,
    keep_series: bool = True,
) -> AssessmentResult:
    """Rainflow fatigue damage at points whose stress histories are ready.

    For stresses that do not come from a shell :class:`StressSource`, such as hot-spot stresses read from a
    solid model.  Each point's ``tensors`` holds one row per name in ``case_labels`` (MPa, global axes, order
    ``xx, yy, zz, xy, yz, xz``) and must already be the stress that enters the S-N curve: no read-out or
    extrapolation is done here.  ``case_times`` gives one time in seconds or ``None`` per name; without it every
    block needs ``duration_s``.  Damage, checks, warnings and result are those of :func:`assess_time_series`.
    ``stress_origin`` and ``provenance`` say in the result where the stresses came from.

    Refused with a typed error: no points, names that are not distinct, a point with another number of rows,
    any stress that is not finite (also in cases no block uses), a normal or weld direction that spans no plane.
    """

    for name, value in (("case_labels", case_labels), ("case_times", () if case_times is None else case_times)):
        if type(value) not in (list, tuple) and (type(value) not in _ARRAYS or value.ndim != 1):
            raise InputError(f"{name} must be a list, tuple or NumPy array with one entry per load case, not "
                             f"{type(value).__name__}")
    labels = tuple(str(c) for c in case_labels)
    for time in case_times if case_times is not None else ():
        if time is not None:  # also the times no block uses
            _time(time, "case_times")
    if len(set(labels)) != len(labels):
        raise InputError("the load cases need distinct names")
    times = (None,) * len(labels) if case_times is None else tuple(case_times)
    if len(times) != len(labels):
        raise InputError(f"{len(times)} case times for {len(labels)} load cases")
    points = tuple(_checked_point(p, len(labels)) for p in points)
    if not points:
        raise InputError("at least one sample point is required")
    rows = {name: k for k, name in enumerate(labels)}

    def case_index(label: str) -> int:
        if label not in rows:
            raise InputError(f"no load case {label!r}; available: {', '.join(labels)}")
        return rows[label]

    geometry = {b.name: _block_geometry(b, case_index, times) for b in settings.blocks}
    return _assess_points(points, settings, geometry, keep_series,
                          lambda: _provenance(stress_origin, provenance or {}, labels))


def _checked_point(point: SamplePoint, n_cases: int) -> SamplePoint:
    """The point with float arrays, or a typed refusal."""

    def array(value, what, shape):
        a = _real(value, f"{point.label}: the {what}")
        if a.shape != shape:
            raise InputError(f"{point.label}: the {what} must have shape {shape}, not {a.shape}")
        return a

    weld = None if point.weld_direction is None else array(point.weld_direction, "weld direction", (3,))
    checked = replace(point, xyz=array(point.xyz, "position", (3,)), normal=array(point.normal, "normal", (3,)),
                      weld_direction=weld, tensors=array(point.tensors, "stress history", (n_cases, 6)))
    # refuses a zero normal and a weld direction along the normal; the rest is overflow
    with np.errstate(all="ignore"):
        axes = [v for v in plane_basis(checked.normal, weld) if v is not None]
    if not all(abs(float(v @ v) - 1.0) <= 1.0e-9 for v in axes):
        raise InputError(f"{point.label}: the normal and weld direction must give unit directions")
    return checked


def _assess_points(points, settings: TimeSeriesSettings, geometry, keep_series,
                   describe: Callable[[], dict]) -> AssessmentResult:
    results = [_assess_point(p, settings, geometry, keep_series) for p in points]
    warnings = list(edition_warnings(settings.curve))
    provenance = describe()
    if settings.multidirectional is not None:
        warnings.extend(METHOD_WARNINGS)
        for plane in settings.multidirectional.planes:
            warnings.extend(w for w in edition_warnings(plane.curve) if w not in warnings)
        provenance.update(multidirectional_method=METHOD_ID, multidirectional_source=METHOD_SOURCE,
                          accumulation="maximum fixed-plane damage after summing load blocks")
    covered = sum(b.exposure_fraction for b in settings.blocks)
    if covered < 1.0 - 1e-9:
        warnings.append(
            f"the load blocks represent {covered:.1%} of the design life; the rest is "
            "assumed to cause no damage"
        )
    return AssessmentResult(
        method="time_series",
        points=tuple(results),
        settings=settings.to_dict(),
        provenance=provenance,
        warnings=tuple(warnings),
    )


def _assess_point(point: SamplePoint, settings: TimeSeriesSettings, geometry, keep_series) -> PointResult:
    if settings.multidirectional is not None:
        if point.weld_direction is None:
            raise InputError(f"{point.label}: multidirectional fatigue requires a fixed weld direction")
        baseline = _assess_point(point, replace(settings, multidirectional=None), geometry, False)
        return _assess_multidirectional_point(point, settings, geometry, keep_series, baseline.damage)
    measure = settings.measure
    if measure.needs_weld_direction and point.weld_direction is None:
        raise InputError(
            f"{point.label}: the stress measure {measure.to_text()!r} needs a weld "
            "direction; give one on the location (or use 'principal_abs_max')"
        )
    design_seconds = settings.design_life_years * SECONDS_PER_YEAR
    parts = []
    total = 0.0
    for block in settings.blocks:
        rows, times, duration = geometry[block.name]
        series = measure.signed_series(point.tensors[rows], point.normal, point.weld_direction)
        cycles = count_rainflow_cycles(series, endpoints=True)
        ranges = cycles.ranges
        mean_factor = 1.0
        if settings.mean_stress == "non_welded" and len(cycles):
            factors = non_welded_mean_stress_factor(cycles.maxima, cycles.minima)
            ranges = ranges * factors
            mean_factor = float(np.average(factors, weights=cycles.counts))
            # keep the table that the damage was computed from
            cycles = CycleTable(ranges=ranges, means=cycles.means, counts=cycles.counts)
        scale = block.exposure_fraction * design_seconds / duration
        damage = miner_damage(
            ranges, cycles.counts, settings.curve,
            scf=settings.scf, thickness_mm=settings.thickness_mm, scale=scale,
        ).total
        total += damage
        parts.append(PartResult(
            name=block.name,
            damage=damage,
            values={
                "cycles_in_record": cycles.total_cycles,
                "max_range_mpa": float(ranges.max()) if ranges.size else 0.0,
                "record_duration_s": duration,
                "exposure_scale": scale,
                "mean_stress_factor": mean_factor,
                "stress_max_mpa": float(series.max()),
                "stress_min_mpa": float(series.min()),
            },
            cycles=cycles,
            series=series if keep_series else None,
            series_times=times if keep_series else None,
        ))
    life = math.inf if total <= 0.0 else settings.design_life_years / total
    usage = total * settings.dff
    return PointResult(
        label=point.label, kind=point.kind, surface=point.surface,
        xyz=tuple(float(v) for v in point.xyz), chainage=point.chainage,
        damage=total, life_years=life, usage=usage, passed=usage <= 1.0,
        parts=tuple(parts), notes=point.notes,
    )


def _provenance(stress_origin: str, source_provenance, case_labels) -> dict:
    return {
        "anyfatigue_version": __version__,
        "standard": STANDARD_EDITION,
        "method": "rainflow counting (ASTM E1049-85 5.4.4 via ANYtimeseries) and Palmgren-Miner",
        "rainflow_backend": f"anytimes {rainflow_backend_version()}",
        "stress_unit": "MPa",
        "nodal_stress": stress_origin,
        "source": dict(source_provenance),
        "cases": list(case_labels),
    }
