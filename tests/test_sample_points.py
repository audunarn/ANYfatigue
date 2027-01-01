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


def masked(row, column=slice(None)):
    a = np.ma.array(VALUES.copy(), mask=np.zeros(VALUES.shape, dtype=bool))
    a.data[row] = 0.0
    a[row, column] = np.ma.masked
    return a


@pytest.mark.parametrize("changes", [
    {"tensors": masked(1)}, {"tensors": VALUES * 1j}, {"tensors": VALUES.astype(str)},
    {"normal": np.ma.masked_equal([0.0, 0.0, 1.0], 0.0)}, {"weld_direction": np.array([0.0, 1j, 0.0])}])
def test_missing_or_complex_values_are_refused_not_read_as_zero(changes):
    with pytest.raises(InputError):
        assess_sample_points([dataclasses.replace(point(), **changes)], LABELS, settings(), case_times=TIMES)


@pytest.mark.parametrize("bad", [np.complex128(1 + 2j), np.complex128(complex(1, float("nan"))), np.ma.masked, "1.0",
                                 np.array(1 + 0j)])
def test_a_complex_or_masked_time_is_refused(bad):
    with pytest.raises(InputError, match="time"):
        assess_sample_points([point()], LABELS, settings(duration=4.0), case_times=(0.0, bad, 2.5, 4.0))


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_the_record_length_is_taken_from_the_times_as_they_are_given(dtype):
    # float32 times subtracted as float32, as always: converting first changes the last digits of the damage
    stress = source()
    stress.case_times = tuple(dtype(t) for t in (0.2, 1.0, 2.5, 4.1))
    location = ElementLocation((1,), weld_direction=(0.0, 1.0, 0.0))
    part, = assess_time_series(stress, [location], settings()).points[0].parts
    assert part.values["record_duration_s"] == float(dtype(4.1) - dtype(0.2)) != float(dtype(4.1)) - float(dtype(0.2))


def test_known_times_out_of_order_are_refused_also_when_one_is_missing():
    with pytest.raises(InputError, match="increasing"):
        assess_sample_points([point()], LABELS, settings(duration=4.0), case_times=(0.0, 3.0, 2.0, None))


def test_a_missing_weld_direction_is_reported_before_a_missing_rainflow_package(monkeypatch):
    from anyfatigue import timeseries
    from anyfatigue.errors import MissingDependencyError

    def missing(*_args, **_kwargs):
        raise MissingDependencyError("no rainflow package")

    monkeypatch.setattr(timeseries, "rainflow_backend_version", missing)
    monkeypatch.setattr(timeseries, "count_rainflow_cycles", missing)
    with pytest.raises(InputError, match="weld"):
        assess_time_series(source(), [ElementLocation((1,))], settings())


@pytest.mark.parametrize("labels,times", [(LABELS, 4.0), ("ABCD", TIMES), (5, TIMES), (LABELS, "0123")])
def test_labels_and_times_must_be_lists(labels, times):
    with pytest.raises(InputError):
        assess_sample_points([point()], labels, settings(), case_times=times)


@pytest.mark.parametrize("changes", [{"normal": np.array([0.0, 0.0, 1e200])}, {"normal": np.array([0.0, 0.0, 1e-200])},
                                     {"weld_direction": np.array([0.0, 1e200, 0.0])}])
def test_directions_that_cannot_be_made_unit_length_are_refused(changes):
    with pytest.raises(InputError):
        assess_sample_points([dataclasses.replace(point(), **changes)], LABELS, settings(), case_times=TIMES)


# -- review round 2 -----------------------------------------------------------------------------
def objects(value):
    a = np.zeros((4, 6), dtype=object)
    a[1, 0] = value
    return a


@pytest.mark.parametrize("tensors", [list(masked(1, 0)), [list(r) for r in masked(1, 0)], objects(np.complex128(80j)),
                                     objects(80j), objects("80"), objects(None), objects(np.array(80j))])
def test_missing_and_complex_values_inside_lists_and_object_arrays_are_refused(tensors):
    with pytest.raises(InputError):
        assess_sample_points([dataclasses.replace(point(), tensors=tensors)], LABELS, settings(), case_times=TIMES)


def test_an_object_array_of_real_numbers_is_ordinary():
    want = assess_sample_points([point()], LABELS, settings(), case_times=TIMES).points[0].damage
    got = assess_sample_points([dataclasses.replace(point(), tensors=VALUES.astype(object))], LABELS, settings(),
                               case_times=TIMES).points[0].damage
    assert got == want


def test_times_of_mixed_precision_are_subtracted_in_full_precision():
    from decimal import Decimal
    start = 1700000063.0
    for times, length in (((start, start + 17, start + 37, np.float32(1700000128.0)), 65.0),
                          ((Decimal("0.2"), 1.0, 2.5, 4.1), 4.1 - 0.2)):
        got = assess_sample_points([point()], LABELS, settings(), case_times=times)
        assert got.points[0].parts[0].values["record_duration_s"] == length


@pytest.mark.parametrize("times", [dict(enumerate(TIMES)), set(TIMES), np.array(4.0), np.array([TIMES]),
                                   (0.0, np.array(1 + 0j, dtype=object), 2.5, 4.0)])
def test_times_in_no_certain_order_or_shape_are_refused(times):
    with pytest.raises(InputError):
        assess_sample_points([point()], LABELS, settings(duration=4.0), case_times=times)


# -- review round 3 -----------------------------------------------------------------------------
def test_masks_in_any_container_are_refused():
    from collections import UserList, deque
    objects_ = np.empty(4, dtype=object)
    objects_[:] = list(masked(1, 0))
    for tensors in (deque(masked(1, 0)), UserList(masked(1, 0)), objects_, memoryview(masked(1, 0))):
        with pytest.raises(InputError, match="masked|memoryview|deque|UserList"):
            assess_sample_points([dataclasses.replace(point(), tensors=tensors)], LABELS, settings(), case_times=TIMES)


def record(*times):
    result = assess_sample_points([point()], LABELS, settings(), case_times=times)
    return result.points[0].parts[0].values["record_duration_s"]


def test_the_record_length_is_exact_for_times_of_any_type():
    from decimal import Decimal
    from fractions import Fraction
    late = 1700000000.000001
    first = Decimal("1700000000.000000110")
    assert record(first, 1700000000.0000002, 1700000000.0000005, late) == float(Fraction(late) - Fraction(first))
    assert record(np.array(Decimal("0.2"), dtype=object), np.array(1.0), 2, np.array(4.1)) == \
        float(Fraction(4.1) - Fraction("0.2"))
    assert record(*np.array([-60, 0, 50, 90], dtype=np.int8)) == 150.0
    assert record(0, 1, 10**15, 10**15 + 1) == 1e15 + 1


@pytest.mark.parametrize("wrap", [lambda t: np.timedelta64(t, "ns"), lambda t: np.datetime64(t, "ns"),
                                  lambda t: np.array(np.timedelta64(t, "ns"), dtype=object), lambda t: bool(t)])
def test_times_that_are_not_plain_numbers_are_refused(wrap):
    with pytest.raises(InputError, match="time"):
        assess_sample_points([point()], LABELS, settings(duration=3.0), case_times=tuple(map(wrap, (0, 1, 2, 3))))


# -- review round 4 -----------------------------------------------------------------------------
class Lazy:
    """Like a dask or xarray array: gives plain values to NumPy and forgets what was missing."""

    ndim, shape = 2, (4, 6)

    def __array__(self, dtype=None, copy=None):
        return np.asarray(VALUES, dtype=dtype)

    def __iter__(self):
        return iter(VALUES)


def test_only_numpy_arrays_and_lists_are_taken_as_stress_histories():
    with pytest.raises(InputError, match="Lazy"):
        assess_sample_points([dataclasses.replace(point(), tensors=Lazy())], LABELS, settings(), case_times=TIMES)
    for plain in (VALUES.tolist(), list(VALUES), tuple(map(tuple, VALUES))):
        got = assess_sample_points([dataclasses.replace(point(), tensors=plain)], LABELS, settings(), case_times=TIMES)
        assert got.points[0].damage == assess_sample_points([point()], LABELS, settings(),
                                                            case_times=TIMES).points[0].damage


def test_times_closer_than_the_kept_history_can_tell_apart_are_refused_with_the_remedy():
    from decimal import Decimal
    start, step = Decimal("1700000000.00000011"), Decimal("1e-8")
    with pytest.raises(InputError, match="relative to the start"):
        record(*(start + k * step for k in range(4)))
    assert record(*(k * step for k in range(4))) == 3e-8
    with pytest.raises(InputError, match="strictly increasing"):
        record(start, start + 2 * step, start + step, start + 1)


def test_a_wide_float_time_is_subtracted_exactly():
    wide = np.longdouble("1700000000.000000110")
    from fractions import Fraction
    assert record(wide, 1700000000.0000002, 1700000000.0000005, 1700000001.0) == \
        float(Fraction(1700000001.0) - Fraction(*wide.as_integer_ratio()))


def test_a_half_precision_record_longer_than_half_precision_can_hold():
    with np.errstate(over="raise"):
        assert record(*np.array([-40000, 0, 100, 40000], dtype=np.float16)) == 80000.0


# -- review round 5 -----------------------------------------------------------------------------
class LazyNumber:
    """Like one element of a dask or xarray array, or a pint quantity."""

    ndim, shape, magnitude = 0, (), 2.0

    def __array__(self, dtype=None, copy=None):
        return np.asarray(2.0, dtype=dtype)

    def __float__(self):
        return 2.0

    def as_integer_ratio(self):
        return 2, 1


def test_numbers_of_other_libraries_are_refused_not_read():
    rows = [list(r) for r in VALUES]
    rows[1][0] = LazyNumber()
    with pytest.raises(InputError, match="LazyNumber"):
        assess_sample_points([dataclasses.replace(point(), tensors=rows)], LABELS, settings(), case_times=TIMES)
    for times in ((0.0, 1.0, LazyNumber(), 4.0), (0.0, LazyNumber(), None, 4.0)):
        with pytest.raises(InputError, match="LazyNumber"):
            assess_sample_points([point()], LABELS, settings(duration=4.0), case_times=times)


# -- review round 6 -----------------------------------------------------------------------------
class Gigapascal(np.ndarray):
    unit = "GPa"


def test_only_plain_containers_of_times_are_read():
    from array import array
    from collections import deque
    hidden = np.ma.array(TIMES, mask=[0, 0, 0, 1])
    for times in (memoryview(hidden), hidden, deque(TIMES), array("d", TIMES), iter(TIMES)):
        with pytest.raises(InputError, match="case_times"):
            assess_sample_points([point()], LABELS, settings(), case_times=times)
    assert assess_sample_points([point()], np.array(LABELS), settings(), case_times=np.array(TIMES)).points[0].damage > 0


def test_values_with_units_signalling_nans_and_endless_nesting_are_refused():
    signalling = VALUES.astype(np.float32)
    signalling[1, 0] = np.array([0x7F800001], dtype=np.uint32).view(np.float32)[0]
    nested = []
    nested.append(nested)
    for tensors in ((VALUES / 1000).view(Gigapascal), signalling, nested):
        with np.errstate(invalid="raise"), pytest.raises(InputError):
            assess_sample_points([dataclasses.replace(point(), tensors=tensors)], LABELS, settings(), case_times=TIMES)


def test_a_time_wrapped_twice_is_still_one_number():
    wrapped = np.empty((), dtype=object)
    wrapped[()] = np.array(1.0)
    assert record(0.0, wrapped, 2.5, 4.0) == 4.0


# -- review round 7 -----------------------------------------------------------------------------
def test_wrappers_and_number_types_that_can_carry_units_are_refused():
    class GPa(float):
        unit = "GPa"

    class NumpyGPa(np.float64):
        unit = "GPa"

    class Histories(list):
        unit = "GPa"

    small = VALUES / 1000
    for tensors in (np.ma.masked_invalid(small.view(Gigapascal)), np.ma.array(small), Histories(small.tolist()),
                    [[GPa(v) for v in row] for row in small], [[NumpyGPa(v) for v in row] for row in small]):
        with pytest.raises(InputError):
            assess_sample_points([dataclasses.replace(point(), tensors=tensors)], LABELS, settings(), case_times=TIMES)
    with pytest.raises(InputError):
        assess_sample_points([point()], LABELS, settings(), case_times=np.ma.array(np.array(TIMES).view(Gigapascal)))


def test_a_foreign_time_and_an_unusable_time_no_block_uses_are_refused():
    class Foreign:
        _mask = None

    wrapped = np.empty((), dtype=object)
    wrapped[()] = np.array([1.0])

    for bad in (Foreign(), "later", float("nan"), [1.0, 2.0], wrapped):
        with pytest.raises(InputError, match="time"):
            assess_sample_points([point()], LABELS, settings(cases=("A", "C")), case_times=(0.0, bad, 2.5, 4.0))


def test_a_vanishing_direction_is_refused_also_when_numpy_raises():
    with np.errstate(all="raise"), pytest.raises(InputError):
        assess_sample_points([dataclasses.replace(point(), normal=np.array([0.0, 0.0, 1e-170]))], LABELS, settings(),
                             case_times=TIMES)


# -- review round 9 -----------------------------------------------------------------------------
def test_number_types_that_other_packages_register_with_numpy_are_refused():
    import subprocess
    import sys

    code = """
import numpy as np
class GPa(np.float64):
    unit = "GPa"
np.sctypeDict["gpa"] = GPa
from anyfatigue import timeseries
from anyfatigue.errors import InputError
timeseries._real([np.float32(1), np.longlong(2), np.intc(3), 4, 5.0], "values")
timeseries._real(np.arange(3, dtype=np.uint16), "values")
try:
    timeseries._real([GPa(1.0)], "values")
except InputError:
    print("refused")
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert done.stdout.strip() == "refused", done.stderr


def shell_length(*times):
    stress = source()
    stress.case_times = times
    location = ElementLocation((1,), weld_direction=(0.0, 1.0, 0.0))
    return assess_time_series(stress, [location], settings()).points[0].parts[0].values["record_duration_s"]


def test_the_shell_route_takes_the_exact_record_length():
    from fractions import Fraction
    start = 1700000063.0
    assert shell_length(start, start + 17, start + 37, np.float32(1700000128.0)) == 65.0  # was 128
    assert shell_length(0.1, 1.0, 2.5, np.float32(4.1)) == float(Fraction(float(np.float32(4.1))) - Fraction(0.1))
    assert shell_length(0.2, 1.0, 2.5, 4.1) == 4.1 - 0.2
    from decimal import Decimal, localcontext
    with localcontext() as context:
        context.prec = 2
        assert shell_length(*(Decimal(t) for t in ("0.123", "1", "2.5", "4.567"))) == 4.444  # was 4.4
    same = np.array([0.2, 1.0, 2.5, 4.1], dtype=np.float32)
    assert shell_length(*same) == float(same[-1] - same[0])


def test_the_shell_route_is_exact_where_the_plain_difference_fails():
    from decimal import Decimal
    assert shell_length(*np.array([-60, 0, 50, 90], dtype=np.int8)) == 150.0
    assert shell_length(Decimal("0.5"), 1.0, 2.5, 4.0) == 3.5
    with np.errstate(over="raise"):
        assert shell_length(*np.array([-40000, 0, 100, 40000], dtype=np.float16)) == 80000.0
