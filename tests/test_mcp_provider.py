"""The ``fatigue`` provider, called directly."""

from __future__ import annotations

import math

import pytest

from anyfatigue.damage import miner_damage, weibull_damage
from anyfatigue.mcp_provider import provider
from anyfatigue.sn_curves import get_curve

DETAIL = {"curve": "D", "environment": "air", "thickness_mm": 25.0, "scf": 1.0}


def call(name, **arguments):
    return provider().open({}).call(name, arguments)


def test_curves_are_paged_and_carry_parameters():
    page = call("curves", environment="air", limit=2, offset=5)
    assert page["total"] == 15 and [row["name"] for row in page["items"]] == ["D", "E"]
    assert page["items"][0]["log_a1"] == 12.164 and page["items"][0]["n_switch"] == 1.0e7
    assert page["warnings"]


def test_allowable_cycles_match_hand_calculation_and_invert():
    # DNV-RP-C203 Table 2-1, D in air: log N = 12.164 - 3 log(100) = 6.164.
    made = call("allowable", **DETAIL, stress_range_mpa=100.0)
    assert made["cycles_to_failure"] == pytest.approx(10.0 ** 6.164)
    back = call("allowable", **DETAIL, cycles=made["cycles_to_failure"])
    assert back["stress_range_mpa"] == pytest.approx(100.0)
    zero = call("allowable", **DETAIL, stress_range_mpa=0)
    assert zero["cycles_to_failure"] is None and zero["unlimited"]


def test_miner_matches_owner_function():
    ranges, counts = [120.0, 60.0, 0.0], [1.0e4, 2.0e6, 5.0]
    made = call("miner", **{**DETAIL, "thickness_mm": 40.0, "scf": 1.2}, dff=3, ranges_mpa=ranges,
                counts=counts, exposure_scale=2.0, limit=2)
    owner = miner_damage(ranges, counts, get_curve("D", "air"), scf=1.2, thickness_mm=40.0, scale=2.0)
    assert made["damage"] == owner.total and made["usage"] == 3 * owner.total
    assert made["thickness_factor"] == pytest.approx((40.0 / 25.0) ** 0.2)
    assert made["bins"]["total"] == 3 and len(made["bins"]["items"]) == 2


def test_weibull_matches_owner_function():
    made = call("weibull", **DETAIL, dff=2.0, shape_h=1.0, n_cycles=1.0e8,
                range_at_n0_mpa=150.0, n0=1.0e4)
    q = 150.0 / math.log(1.0e4)
    assert made["scale_q_mpa"] == pytest.approx(q)
    assert made["damage"] == weibull_damage(get_curve("D", "air"), scale_q=made["scale_q_mpa"],
                                            shape_h=1.0, n_cycles=1.0e8, thickness_mm=25.0)
    assert made["passed"] is (made["usage"] <= 1.0)


@pytest.mark.parametrize("name, arguments, code", [
    ("allowable", {**DETAIL, "stress_range_mpa": 1.0, "surprise": 1}, "BAD_ARGUMENTS"),
    ("allowable", {**DETAIL, "scf": True, "stress_range_mpa": 1.0}, "BAD_ARGUMENTS"),
    ("allowable", {**DETAIL}, "BAD_ARGUMENTS"),
    ("weibull", {**DETAIL, "dff": 1, "shape_h": 1, "n_cycles": 1, "n0": 100}, "BAD_ARGUMENTS"),
    ("curves", {}, "BAD_ARGUMENTS"),
])
def test_refusals(name, arguments, code):
    with pytest.raises(ValueError) as caught:
        provider().open({}).call(name, arguments)
    assert caught.value.code == code


def test_owner_refusal_passes_through():
    with pytest.raises(ValueError, match="unknown S-N curve"):
        call("allowable", **{**DETAIL, "curve": "Z"}, stress_range_mpa=1.0)


def test_conforms_to_the_host():
    check = pytest.importorskip("anyxmcp.check")
    assert check.check_target("fatigue", "anyfatigue.mcp_provider:provider") == []


# ------------------------------------------------- values float64 cannot carry
BINS = {**DETAIL, "dff": 1, "exposure_scale": 1}
WEIBULL = {**DETAIL, "dff": 1, "shape_h": 1.0, "n_cycles": 1.0e8, "scale_q_mpa": 10.0}


@pytest.mark.parametrize("name, arguments", [
    # log10(true damage) = 184: the cycle count overflows, so does scale * count.
    ("miner", {**BINS, "ranges_mpa": [1e-80], "counts": [1e300], "exposure_scale": 1e300}),
    ("miner", {**BINS, "ranges_mpa": [1e-80], "counts": [1.0]}),       # N overflows
    ("miner", {**BINS, "ranges_mpa": [100.0], "counts": [1e-320]}),    # count underflows
    ("miner", {**BINS, "ranges_mpa": [1e-30], "counts": [1e-200]}),    # damage underflows
    ("miner", {**BINS, "ranges_mpa": [1e200], "counts": [0.0]}),       # 0 / 0
    ("miner", {**BINS, "ranges_mpa": [100.0, 100.0], "counts": [1e308, 1e308],
               "exposure_scale": 1e6}),
    ("miner", {**BINS, "ranges_mpa": [100.0], "counts": [1e10], "dff": 1e308}),
    ("miner", {**BINS, "scf": 1e-200, "ranges_mpa": [1e-200], "counts": [1.0]}),
    ("allowable", {**DETAIL, "stress_range_mpa": 1e-80}),
    ("allowable", {**DETAIL, "stress_range_mpa": 1e200}),
    ("allowable", {**DETAIL, "scf": 1e-200, "stress_range_mpa": 1e-200}),
    ("allowable", {**DETAIL, "scf": 1e-320, "cycles": 1e6}),
    ("weibull", {**WEIBULL, "scale_q_mpa": 1e-80, "n_cycles": 1e300}),
    ("weibull", {**WEIBULL, "scf": 1e-200, "scale_q_mpa": 1e-200}),
    ("weibull", {**WEIBULL, "shape_h": 1e-3}),                          # gamma overflows
    ("weibull", {**DETAIL, "dff": 1, "shape_h": 1e-4, "n_cycles": 1.0,
                 "range_at_n0_mpa": 100.0, "n0": 1e8}),                 # q underflows
    ("weibull", {**DETAIL, "dff": 1, "shape_h": 1e-4, "n_cycles": 1.0,
                 "range_at_n0_mpa": 100.0, "n0": 2.0}),                 # q divides by zero
    ("weibull", {**WEIBULL, "dff": 1e308, "n_cycles": 1e20}),
    ("allowable", {**DETAIL, "stress_range_mpa": 10**400}),
])
def test_unrepresentable_results_are_refused(name, arguments):
    with pytest.raises(ValueError) as caught:
        call(name, **arguments)
    assert getattr(caught.value, "code", None) in ("NOT_REPRESENTABLE", "BAD_ARGUMENTS")


def test_true_zeros_are_not_refused():
    made = call("miner", **BINS, ranges_mpa=[0.0, 100.0], counts=[10.0, 0.0])
    assert made["damage"] == 0.0 and made["passed"]
    assert call("miner", **{**BINS, "exposure_scale": 0}, ranges_mpa=[100.0], counts=[1.0])["damage"] == 0.0
    assert call("weibull", **{**WEIBULL, "scale_q_mpa": 0})["damage"] == 0.0
    assert call("weibull", **{**WEIBULL, "n_cycles": 0})["damage"] == 0.0


@pytest.mark.parametrize("cycles", [1.0e4, 9999900.0, 10000100.0, 1.0e9])
def test_cycles_to_failure_belongs_to_the_returned_range(cycles):
    detail = {**DETAIL, "curve": "F1"}
    made = call("allowable", **detail, cycles=cycles)
    again = call("allowable", **detail, stress_range_mpa=made["stress_range_mpa"])
    assert made["cycles_to_failure"] == again["cycles_to_failure"]
    assert made["requested_cycles"] == cycles and not made["unlimited"]


@pytest.mark.parametrize("ranges", [[0.0], [0.0, 80.0]])
def test_an_overflowing_count_is_refused_also_at_zero_range(ranges):
    with pytest.raises(ValueError) as caught:
        call("miner", curve="D", environment="air", thickness_mm=25, scf=1, dff=1, ranges_mpa=ranges,
             counts=[1e300, 1.0][:len(ranges)], exposure_scale=1e300)
    assert caught.value.code == "NOT_REPRESENTABLE"


def test_a_zero_range_stays_zero_with_any_factor():
    made = call("allowable", curve="D", environment="air", thickness_mm=100, scf=1.7e308, stress_range_mpa=0)
    assert made["effective_range_mpa"] == 0.0 and made["unlimited"] is True


def test_a_range_lowered_at_the_knee_says_so():
    detail = dict(curve="F1", environment="air", thickness_mm=25, scf=1)
    assert "lowered" in call("allowable", **detail, cycles=10000100)["note"]
    assert "note" not in call("allowable", **detail, cycles=1e6)


def test_a_zero_weibull_scale_stays_zero_with_any_factor():
    made = call("weibull", curve="D", environment="air", thickness_mm=100, scf=1.7e308, scale_q_mpa=0,
                n_cycles=0, shape_h=1, dff=1)
    assert made["effective_scale_q_mpa"] == 0.0 and made["damage"] == 0.0


@pytest.mark.parametrize("curve", ["B1", "C", "D", "E", "F", "F1", "F3", "G", "W1", "W3"])
@pytest.mark.parametrize("cycles", [1.0e6, 9.99e6, 1.0e7, 10000100.0, 1.001e7, 1.0e9])
def test_the_allowable_range_passes_miner_at_the_requested_life(curve, cycles):
    detail = dict(curve=curve, environment="air", thickness_mm=40, scf=1.2)
    applied = call("allowable", **detail, cycles=cycles)["stress_range_mpa"]
    made = call("miner", **detail, dff=1, ranges_mpa=[applied], counts=[cycles], exposure_scale=1)
    assert made["usage"] <= 1.0 + 1e-9 and made["usage"] > 0.97
