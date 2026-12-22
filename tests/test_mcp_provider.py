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
    check = pytest.importorskip("anymcp.check")
    assert check.check_target("fatigue", "anyfatigue.mcp_provider:provider") == []
