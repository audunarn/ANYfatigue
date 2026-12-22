"""Stored shell samples are averaged by equal shape, with each row's own bits."""
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from anyfatigue.anyfem_artifacts import ArtifactStressSource
from anyfatigue.errors import ExtractionError


def reader(tmp_path, values, shapes, by_frame=None):
    file = Path(tmp_path) / "samples.anyres.h5"
    with h5py.File(file, "w") as handle:
        handle.create_dataset("fields/k/values", data=values)
    source = ArtifactStressSource.__new__(ArtifactStressSource)
    source._file = file
    source._frame_runs = (slice(0, len(values)),)
    source._frame_ids = tuple(range(len(values)))
    source._cancelled = None
    source._field_shapes = {"k": tuple(values.shape)}
    source._sample_shapes = {"k": (shapes, by_frame)}
    source.mesh = SimpleNamespace(element_ids=np.arange(1, values.shape[1] + 1))
    return source


def read(source, count):
    with h5py.File(source._file, "r") as handle:
        return source._read(handle, "k", np.arange(count), mean_last=True)


def cases():
    # Magnitudes that cancel make any other summation order visible.
    rng = np.random.default_rng(5)
    values = rng.normal(size=(3, 60, 12, 3)) * 10. ** rng.integers(-8, 9, size=(3, 60, 12, 3))
    choices = ([], [1], [7], [12], [12, 1], [1, 3], [4, 3], [12, 3])
    shapes = {str(eid): choices[eid % len(choices)] for eid in range(1, 61)}
    return values, shapes


@pytest.mark.parametrize("per_frame", [False, True])
def test_grouped_means_equal_the_mean_of_every_row(tmp_path, per_frame):
    values, shapes = cases()
    frames = [shapes] * 3
    if per_frame:
        frames = [{str(eid): shapes[str((eid + shift) % 60 + 1)] for eid in range(1, 61)} for shift in range(3)]
    source = reader(tmp_path, values, None if per_frame else shapes,
                    {str(i): one for i, one in enumerate(frames)} if per_frame else None)
    expected = np.empty((3, 60))
    for frame, own in enumerate(frames):
        for slot in range(60):
            native = tuple(own[str(slot + 1)])
            native += (1,) * (2 - len(native))
            expected[frame, slot] = values[(frame, slot, *map(slice, native))].mean()
    assert read(source, 60).tobytes() == expected.tobytes()


@pytest.mark.parametrize("bad", [[13], [0], [-1], [2., 1], [True], [12, 3, 1], ["2"]])
def test_an_invalid_sample_shape_is_still_refused(tmp_path, bad):
    values, shapes = cases()
    shapes["31"] = bad
    with pytest.raises((ExtractionError, TypeError), match="shell 31|not supported"):
        read(reader(tmp_path, values, shapes), 60)


def test_uniform_shapes_do_not_average_shell_by_shell(tmp_path, monkeypatch):
    import anyfatigue.anyfem_artifacts as module

    values = np.random.default_rng(1).normal(size=(4, 500, 4))
    shapes = {str(eid): [4] for eid in range(1, 501)}
    source = reader(tmp_path, values, shapes)
    lookups = []

    class Counted(dict):
        def __getitem__(self, key):
            lookups.append(key)
            return dict.__getitem__(self, key)

    source._sample_shapes = {"k": (Counted(shapes), None)}
    assert np.array_equal(read(source, 500), values.mean(axis=2))
    assert len(lookups) == 500  # once per shell, not once per shell and frame
