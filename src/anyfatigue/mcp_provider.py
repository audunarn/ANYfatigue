"""ANYfatigue operations for the ``anyxmcp`` provider contract, version 1.

Exposes the built-in DNV-RP-C203 (April 2010) S-N curves, allowable cycles,
Palmgren-Miner damage of a stress-range histogram and the simplified (Weibull)
method, each through this package's public functions.  Stresses are in MPa,
thickness in mm; environment, thickness, SCF and design fatigue factor are
always explicit arguments.

This module is transport-neutral data plus a session object: it imports no MCP
or LLM library and nothing of the host.  Numerical modules are imported only
when an operation runs.
"""

from __future__ import annotations

import math
import sys
from typing import Any, Mapping

_ENVIRONMENTS = ("air", "seawater_cp", "free_corrosion")


class ProviderError(ValueError):
    """A typed refusal."""

    def __init__(self, code: str, message: str, path: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.path = path


def _number(description: str, **bounds: float) -> dict:
    return {"type": "number", "description": description, **bounds}


def _numbers(description: str) -> dict:
    return {"type": "array", "items": {"type": "number", "minimum": 0}, "minItems": 1,
            "maxItems": 10000, "description": description}


def _schema(properties: dict, required: tuple = ()) -> dict:
    return {"type": "object", "additionalProperties": False, "properties": properties,
            "required": list(required)}


_ENVIRONMENT = {"type": "string", "enum": list(_ENVIRONMENTS),
                "description": "Table 2-1 air, 2-2 seawater with cathodic protection, 2-3 free corrosion"}
_DETAIL = {
    "curve": {"type": "string", "description": "DNV curve name, e.g. D, E, F3, W3, T"},
    "environment": _ENVIRONMENT,
    "thickness_mm": _number("plate thickness for the thickness factor, mm", exclusiveMinimum=0),
    "scf": _number("stress concentration factor applied to the ranges; 1 = none", exclusiveMinimum=0),
}
_DFF = _number("design fatigue factor; passes if damage x dff <= 1", exclusiveMinimum=0)
_PAGE = {
    "limit": {"type": "integer", "minimum": 1, "maximum": 500, "description": "rows returned, default 50"},
    "offset": {"type": "integer", "minimum": 0, "description": "rows skipped, default 0"},
}

_OPERATIONS = (
    {"name": "curves", "effect": "read",
     "summary": "List DNV-RP-C203 (2010) S-N curves with m, log a, knee, thickness exponent and t_ref",
     "input_schema": _schema({"environment": _ENVIRONMENT, **_PAGE}, ("environment",))},
    {"name": "allowable", "effect": "read",
     "summary": "Cycles to failure for a stress range (MPa), or the allowable range for a number of cycles",
     "input_schema": _schema({
         **_DETAIL,
         "stress_range_mpa": _number("applied stress range before SCF and thickness, MPa; give this or cycles",
                                     minimum=0),
         "cycles": _number("number of cycles; gives the allowable applied stress range", exclusiveMinimum=0),
     }, tuple(_DETAIL))},
    {"name": "miner", "effect": "read",
     "summary": "Miner damage of a stress-range histogram (ranges in MPa with cycle counts)",
     "input_schema": _schema({
         **_DETAIL, "dff": _DFF,
         "ranges_mpa": _numbers("stress ranges (peak to peak, before SCF and thickness), MPa"),
         "counts": _numbers("cycles at each range, same length as ranges_mpa"),
         "exposure_scale": _number("factor on the counts (exposure time / record time); 1 = as given",
                                   minimum=0),
         **_PAGE,
     }, (*_DETAIL, "dff", "ranges_mpa", "counts", "exposure_scale"))},
    {"name": "weibull", "effect": "read",
     "summary": "DNV simplified damage for a Weibull long-term stress-range distribution (one condition)",
     "input_schema": _schema({
         **_DETAIL, "dff": _DFF,
         "shape_h": _number("Weibull shape parameter h", exclusiveMinimum=0),
         "n_cycles": _number("stress cycles in the period (time in condition, s / zero-crossing period, s)",
                             minimum=0),
         "range_at_n0_mpa": _number("largest stress range in n0 cycles, MPa; give with n0", minimum=0),
         "n0": _number("number of cycles belonging to range_at_n0_mpa", exclusiveMinimum=1),
         "scale_q_mpa": _number("Weibull scale q, MPa; instead of range_at_n0_mpa and n0", minimum=0),
     }, (*_DETAIL, "dff", "shape_h", "n_cycles"))},
)

_GUIDE = (
    "DNV-RP-C203 fatigue. Stress ranges are peak-to-peak in MPa (N/mm2), not Pa and not amplitudes; "
    "thickness in mm. Curve data are the April 2010 edition; newer editions are not checked (see "
    "warnings). SCF and the thickness factor multiply the applied range: do not pre-apply them. "
    "Steps: fatigue.curves, then fatigue.allowable, fatigue.miner (histogram) or fatigue.weibull "
    "(simplified method). Damages of several load conditions add; apply the design fatigue factor to "
    "the sum. Not here: stress extraction from models, hot-spot read-out, rainflow counting, "
    "multidirectional fatigue, custom curves, mean-stress effects. Values that overflow or underflow "
    "float64 are refused (NOT_REPRESENTABLE), never reported as zero damage."
)


def _check(name: str, schema: Mapping[str, Any], arguments: Any) -> dict:
    if not isinstance(arguments, Mapping):
        raise ProviderError("BAD_ARGUMENTS", "arguments must be an object")
    properties = schema["properties"]
    unknown = sorted(set(arguments) - set(properties))
    if unknown:
        raise ProviderError("BAD_ARGUMENTS", f"{name}: unknown argument(s) {', '.join(unknown)}")
    missing = [key for key in schema["required"] if key not in arguments]
    if missing:
        raise ProviderError("BAD_ARGUMENTS", f"{name}: missing argument(s) {', '.join(missing)}")
    for key, value in arguments.items():
        _value(f"$.{key}", properties[key], value)
    return dict(arguments)


def _value(path: str, spec: Mapping[str, Any], value: Any) -> None:
    kind = spec["type"]
    if kind == "string":
        ok = isinstance(value, str)
    elif kind == "array":
        ok = isinstance(value, list) and spec["minItems"] <= len(value) <= spec["maxItems"]
        if ok:
            for index, item in enumerate(value):
                _value(f"{path}[{index}]", spec["items"], item)
    else:
        types = int if kind == "integer" else (int, float)
        ok = isinstance(value, types) and not isinstance(value, bool)
        if ok:
            try:
                ok = math.isfinite(value)
            except OverflowError:  # an integer beyond float64
                ok = False
    if ok and "enum" in spec:
        ok = value in spec["enum"]
    if ok and "minimum" in spec:
        ok = value >= spec["minimum"]
    if ok and "maximum" in spec:
        ok = value <= spec["maximum"]
    if ok and "exclusiveMinimum" in spec:
        ok = value > spec["exclusiveMinimum"]
    if not ok:
        raise ProviderError("BAD_ARGUMENTS", f"{path}: invalid value {str(value)[:80]!r}", path)


def _page(rows: list, arguments: Mapping[str, Any]) -> dict:
    limit, offset = arguments.get("limit", 50), arguments.get("offset", 0)
    return {"total": len(rows), "offset": offset, "limit": limit, "items": rows[offset:offset + limit]}


def _finite(value: float) -> float | None:
    """``None`` for an unlimited number of cycles."""

    return float(value) if math.isfinite(value) else None


def _carried(value: float, what: str, *, zero: bool = False) -> float:
    """``value`` if float64 carries it: finite, and not underflowed unless ``zero`` is true."""

    value = float(value)
    if math.isfinite(value) and (zero and value == 0.0 or value >= sys.float_info.min):
        return value
    raise ProviderError("NOT_REPRESENTABLE",
                        f"{what} overflows or underflows float64 ({value!r}); "
                        "check the units and magnitudes of the arguments")


def _verdict(damage: float, dff: float) -> dict:
    """The owner's design check, only on a damage and usage that were not lost."""

    from .damage import design_check

    damage = _carried(damage, "the damage", zero=True)
    check = design_check(damage, dff)
    _carried(check["usage"], "damage x dff", zero=damage == 0.0)
    return check


def _curve_row(curve: Any) -> dict:
    row = curve.to_dict()
    row["t_ref_mm"] = curve.t_ref_mm
    row["knee_range_mpa"] = curve.stress_switch
    return row


def _detail(arguments: Mapping[str, Any]) -> tuple[Any, dict]:
    """The curve and the record of the values used with it."""

    from .sn_curves import edition_warnings, get_curve

    curve = get_curve(arguments["curve"], arguments["environment"])
    scf, thickness = float(arguments["scf"]), float(arguments["thickness_mm"])
    used = {
        "curve": curve.name, "environment": curve.environment, "source": curve.source,
        "scf": scf, "thickness_mm": thickness, "t_ref_mm": curve.t_ref_mm,
        "thickness_factor": curve.thickness_factor(thickness, scf),
        "warnings": list(edition_warnings(curve)),
    }
    return curve, used


class _Session:
    def call(self, name: str, arguments: Mapping[str, Any]) -> dict:
        schema = next((item["input_schema"] for item in _OPERATIONS if item["name"] == name), None)
        if schema is None:
            raise ProviderError("UNKNOWN_OPERATION", f"no operation {name!r}")
        return getattr(self, "_" + name)(_check(name, schema, arguments))

    def close(self) -> None:
        pass

    def _curves(self, arguments: dict) -> dict:
        from .sn_curves import curve_names, edition_warnings, get_curve

        curves = [get_curve(name, arguments["environment"]) for name in curve_names()]
        return {
            **_page([_curve_row(curve) for curve in curves], arguments),
            "units": {"stress": "MPa", "thickness": "mm",
                      "log_a": "log10 of a in N = a * range_mpa**-m"},
            "warnings": list(dict.fromkeys(w for curve in curves for w in edition_warnings(curve))),
        }

    def _allowable(self, arguments: dict) -> dict:
        if ("stress_range_mpa" in arguments) == ("cycles" in arguments):
            raise ProviderError("BAD_ARGUMENTS", "give exactly one of stress_range_mpa and cycles")
        curve, used = _detail(arguments)
        scf, thickness = used["scf"], used["thickness_mm"]
        requested = {}
        if "cycles" in arguments:
            requested = {"requested_cycles": float(arguments["cycles"])}
            applied = _carried(curve.allowable_range(requested["requested_cycles"], scf=scf,
                                                     thickness_mm=thickness), "the allowable range")
        else:
            applied = float(arguments["stress_range_mpa"])
        effective, cycles = 0.0, None  # only a zero range never fails: these curves have no fatigue limit
        if applied > 0.0:
            effective = _carried(curve.effective_range(applied, scf=scf, thickness_mm=thickness),
                                 "the effective range")
            # From the returned range: the rounded branches do not meet exactly at the knee.
            cycles = _carried(curve.cycles_to_failure(effective), "cycles to failure")
            wanted = requested.get("requested_cycles", 0.0)
            if cycles < wanted * (1.0 - 1e-9):
                # The rounded branches do not meet at the knee.  With m >= 3 this
                # factor is enough on either branch.
                applied *= (cycles / wanted) ** (1.0 / 3.0)
                effective = _carried(curve.effective_range(applied, scf=scf, thickness_mm=thickness),
                                     "the effective range")
                cycles = _carried(curve.cycles_to_failure(effective), "cycles to failure")
                requested["note"] = ("lowered slightly so that the requested life is reached: the rounded curve "
                                     "constants do not meet exactly at the knee")
        return {**used, **requested, "stress_range_mpa": applied, "effective_range_mpa": effective,
                "cycles_to_failure": cycles, "unlimited": cycles is None}

    def _miner(self, arguments: dict) -> dict:
        from .damage import miner_damage

        ranges, counts = arguments["ranges_mpa"], arguments["counts"]
        curve, used = _detail(arguments)
        scale = float(arguments["exposure_scale"])
        result = miner_damage(ranges, counts, curve, scf=used["scf"],
                              thickness_mm=used["thickness_mm"], scale=scale)
        for index, (r, c, e, n, d) in enumerate(zip(
                ranges, counts, result.effective_ranges, result.cycles_to_failure, result.per_cycle)):
            counted = c > 0 and scale > 0
            if counted:
                _carried(scale * float(c), f"count x exposure_scale of bin {index}")
            if r > 0:
                _carried(e, f"the effective range of bin {index}")
                _carried(n, f"cycles to failure of bin {index}")
                if counted:
                    _carried(d, f"the damage of bin {index}")
        check = _verdict(result.total, float(arguments["dff"]))
        rows = [
            {"range_mpa": float(r), "count": float(c), "effective_range_mpa": float(e) if r > 0 else 0.0,
             "cycles_to_failure": _finite(n), "damage": float(d)}
            for r, c, e, n, d in zip(ranges, counts, result.effective_ranges,
                                     result.cycles_to_failure, result.per_cycle)
        ]
        return {**used, "exposure_scale": scale, **check, "bins": _page(rows, arguments)}

    def _weibull(self, arguments: dict) -> dict:
        from .damage import weibull_damage, weibull_scale

        from_range = "range_at_n0_mpa" in arguments or "n0" in arguments
        if from_range == ("scale_q_mpa" in arguments) or (
                from_range and not ("range_at_n0_mpa" in arguments and "n0" in arguments)):
            raise ProviderError("BAD_ARGUMENTS", "give either scale_q_mpa, or both range_at_n0_mpa and n0")
        curve, used = _detail(arguments)
        shape = float(arguments["shape_h"])
        cycles = float(arguments["n_cycles"])
        try:
            if from_range:
                largest = float(arguments["range_at_n0_mpa"])
                q = _carried(weibull_scale(largest, shape, float(arguments["n0"])),
                             "the Weibull scale q", zero=largest == 0.0)
            else:
                q = float(arguments["scale_q_mpa"])
            effective = 0.0
            if q > 0.0:
                effective = _carried(curve.effective_range(q, scf=used["scf"], thickness_mm=used["thickness_mm"]),
                                     "the effective Weibull scale")
            damage = weibull_damage(curve, scale_q=q, shape_h=shape, n_cycles=cycles,
                                    scf=used["scf"], thickness_mm=used["thickness_mm"])
        except (OverflowError, ZeroDivisionError) as error:
            raise ProviderError("NOT_REPRESENTABLE",
                                f"the Weibull calculation overflows float64 ({error})") from error
        if q > 0.0 and cycles > 0.0:
            _carried(damage, "the damage")
        return {**used, "shape_h": shape, "n_cycles": cycles, "scale_q_mpa": q,
                "effective_scale_q_mpa": effective, **_verdict(damage, float(arguments["dff"]))}


class _Provider:
    contract = 1
    domain = "fatigue"
    summary = "DNV-RP-C203 S-N curves, Miner damage and simplified (Weibull) fatigue"
    guide = _GUIDE
    operations = _OPERATIONS

    @property
    def version(self) -> str:
        from . import __version__

        return __version__

    def open(self, context: Mapping[str, Any]) -> _Session:
        return _Session()


def provider() -> _Provider:
    return _Provider()
