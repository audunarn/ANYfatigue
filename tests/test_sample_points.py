"""Rainflow damage from ready stress histories, with no stress source or mesh behind them."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from anyfatigue import sn_curves as sn
from anyfatigue.errors import FatigueError, InputError
from anyfatigue.extract import ElementLocation, SamplePoint, extract
from anyfatigue.multidirectional import MultidirectionalSettings
from anyfatigue.timeseries import LoadBlock, TimeSeriesSettings, assess_sample_points, assess_time_series
from helpers import plate_mesh, source_from_fields, tensor_field

LABELS = ("A", "B", "C", "D")
TIMES = (0.0, 1.0, 2.5, 4.0)
VALUES = np.array([[0.0, 5.0, 0.0, 3.0, 0.0, 0.0], [80.0, -10.0, 0.0, 7.0, 0.0, 0.0],
                   [-40.0, 20.0, 0.0, -9.0, 0.0, 0.0], [10.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
D = sn.get_curve("D", "air")


def point(tensors=VALUES, **changes):
    base = dict(label="toe 0", kind="point", surface="top", xyz=np.array([0.1, 0.2, 0.3]),
                normal=np.array([0.0, 0.0, 1.0]), weld_direction=np.array([0.0, 1.0, 0.0]),
                tensors=np.asarray(tensors, dtype=float))
    return SamplePoint(**{**base, **changes})


def settings(cases=LABELS, duration=None, **changes):
    base = dict(curve=D, thickness_mm=25.0, design_life_years=20.0, dff=3.0,
                blocks=(LoadBlock("sea", tuple(cases), duration_s=duration),))
    return TimeSeriesSettings(**{**base, **changes})


def source(times=TIMES):
    fields = [tensor_field(np.vstack([row, 0.1 * row, -0.2 * row])) for row in VALUES]
    return source_from_fields(plate_mesh(2, 2), fields, labels=LABELS, times=times)


ROTATING = MultidirectionalSettings.uniform(D, gamma=1.2, gamma_basis="test", curve_basis="test", step_deg=30.0)


@pytest.mark.parametrize("changes", [
    {}, {"mean_stress": "non_welded"}, {"scf": 1.3}, {"multidirectional": ROTATING},
    {"blocks": (LoadBlock("a", LABELS, 0.25), LoadBlock("b", ("A", "B", "D"), 0.5, 9.0))},
])
def test_same_result_as_the_route_from_a_stress_source(changes):
    location = ElementLocation((1, 2), surfaces=("top", "bottom"), weld_direction=(0.0, 1.0, 0.0), name="plate")
    stress, chosen = source(), settings(**changes)
    want = assess_time_series(stress, [location], chosen)
    got = assess_sample_points(extract(stress, location), stress.case_labels, chosen, case_times=stress.case_times)
    assert len(got.points) == 4 and got.method == want.method
    assert got.settings == want.settings and got.warnings == want.warnings
    for a, b in zip(got.points, want.points):
        assert (a.label, a.damage, a.life_years, a.usage, a.passed, a.surface, a.xyz) == (
            b.label, b.damage, b.life_years, b.usage, b.passed, b.surface, b.xyz)
        assert [p.values for p in a.parts] == [p.values for p in b.parts]
        assert all(np.array_equal(p.series, q.series) and np.array_equal(p.series_times, q.series_times)
                   for p, q in zip(a.parts, b.parts))


def test_hand_calculation():
    # 0 -> 100 -> 0: two half cycles of 100 MPa in a record of 10 s
    tensors = np.zeros((3, 6))
    tensors[1, 0] = 100.0
    got = assess_sample_points([point(tensors)], ("a", "b", "c"), settings(("a", "b", "c"), 10.0))
    expected = 20.0 * 365.0 * 86400.0 / 10.0 / D.cycles_to_failure(100.0)
    assert got.points[0].damage == pytest.approx(expected, rel=1e-12)


def test_provenance_says_where_the_stresses_came_from():
    got = assess_sample_points([point()], LABELS, settings(), case_times=TIMES, stress_origin="solid submodel",
                               provenance={"mesh": "abc"}, keep_series=False)
    assert got.provenance["nodal_stress"] == "solid submodel"
    assert got.provenance["source"] == {"mesh": "abc"} and got.provenance["cases"] == list(LABELS)
    assert got.points[0].parts[0].series is None
    plain = assess_sample_points([point()], LABELS, settings(), case_times=TIMES)
    assert plain.provenance["nodal_stress"] == "ready stress histories"


@pytest.mark.parametrize("cases", [("A", "A", "C"), ("C", "B", "A"), ("A", "X", "C")])
def test_cases_are_picked_by_name_and_time_order(cases):
    with pytest.raises(FatigueError):
        assess_sample_points([point()], LABELS, settings(cases), case_times=TIMES)


def test_only_the_frames_of_the_block_need_a_time():
    ref = assess_sample_points([point()], LABELS, settings(("A", "C")), case_times=TIMES).points[0].damage
    got = assess_sample_points([point()], LABELS, settings(("A", "C")), case_times=(0.0, None, 2.5, None))
    assert got.points[0].damage == ref > 0.0
    timed = assess_sample_points([point()], LABELS, settings(duration=8.0), case_times=TIMES).points[0].damage
    for times in (None, (None,) * 4, (0.0, None, 2.5, None)):
        assert assess_sample_points([point()], LABELS, settings(duration=8.0), case_times=times
                                    ).points[0].damage == timed
    with pytest.raises(InputError, match="duration"):
        assess_sample_points([point()], LABELS, settings(), case_times=(0.0, None, 2.5, 4.0))


BAD_TIMES = [((0.0, float("nan"), 2.0, 3.0), None), ((0.0, float("nan"), 2.0, 3.0), 10.0),
             ((None, float("inf"), 2.0, 3.0), 10.0), ((-1.7e308, 0.0, 1.0, 1.7e308), None),
             ((0.0, 1.0, 2.0, float("inf")), None)]


@pytest.mark.parametrize("times,duration", BAD_TIMES + [
    ((0.0, 1.0, 2.0, 10 ** 400), None), ((0.0, "soon", 2.0, 3.0), 10.0), ((0.0, 1j, 2.0, 3.0), 10.0),
    ((0.0, [1.0, 2.0], 2.0, 3.0), 10.0)])
def test_an_unusable_time_is_refused(times, duration):
    with pytest.raises(InputError, match="time|duration"):
        assess_sample_points([point()], LABELS, settings(duration=duration), case_times=times)


@pytest.mark.parametrize("times,duration", BAD_TIMES)
def test_an_unusable_time_is_refused_from_a_stress_source_too(times, duration):
    # a NaN between good times passed the order check; an overflowing span gave an endless record, so no damage
    location = ElementLocation((1,), weld_direction=(0.0, 1.0, 0.0))
    with pytest.raises(InputError, match="time|duration"):
        assess_time_series(source(times), [location], settings(duration=duration))


@pytest.mark.parametrize("changes,match", [
    ({"tensors": np.full((4, 6), np.nan)}, "finite"), ({"tensors": np.zeros((3, 6))}, "shape"),
    ({"tensors": np.zeros((4, 3, 3))}, "shape"), ({"normal": np.zeros(3)}, "normal"),
    ({"normal": np.array([0.0, np.nan, 1.0])}, "normal"), ({"weld_direction": None}, "weld direction"),
    ({"weld_direction": np.array([0.0, 0.0, 1.0])}, "weld direction"), ({"xyz": np.array([0.0, 0.0])}, "position")])
def test_a_point_that_cannot_be_assessed_is_refused(changes, match):
    with pytest.raises(FatigueError, match=match):
        assess_sample_points([dataclasses.replace(point(), **changes)], LABELS, settings(), case_times=TIMES)


def test_a_non_finite_stress_outside_the_block_is_refused_too():
    tensors = VALUES.copy()
    tensors[1, 2] = np.inf  # frame B, component zz: neither in the block nor in the measure
    with pytest.raises(InputError, match="finite"):
        assess_sample_points([point(tensors)], LABELS, settings(("A", "C")), case_times=TIMES)


@pytest.mark.parametrize("points,labels,times", [
    ([], LABELS, TIMES), ([point()], ("A", "A", "C", "D"), TIMES), ([point()], LABELS, TIMES[:3])])
def test_inconsistent_input_is_refused(points, labels, times):
    with pytest.raises(InputError):
        assess_sample_points(points, labels, settings(), case_times=times)
