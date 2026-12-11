"""flightdata.state.dtw against the fastdtw package it replaces: bitwise the same."""

import importlib

import numpy as np
import pytest
from scipy.spatial.distance import euclidean

from flightdata.state import dtw

# the pure-Python module Alignment.align used (the root test dependency group installs
# fastdtw); `import fastdtw.fastdtw as x` would bind the function the package re-exports
fastdtw_pkg = importlib.import_module("fastdtw.fastdtw")


def _series(rng, n, k=3):
    # a smooth signal with noise, like body rates, plus exact repeats to make ties
    t = np.linspace(0, 6, n)[:, None]
    x = np.sin(t * rng.uniform(0.5, 2, k)) + rng.normal(scale=0.1, size=(n, k))
    x[rng.integers(0, n, n // 10)] = x[0]
    return x


@pytest.mark.parametrize("n, m", [(1, 1), (2, 5), (12, 12), (40, 25), (150, 230), (301, 160)])
@pytest.mark.parametrize("radius", [1, 3, 10, 1000])
def test_fastdtw_matches_package(n, m, radius):
    rng = np.random.default_rng(n * 1000 + m + radius)
    x, y = _series(rng, n), _series(rng, m)
    expected_dist, expected_path = fastdtw_pkg.fastdtw(x, y, radius=radius, dist=euclidean)
    dist, path = dtw.fastdtw(x, y, radius=radius)
    assert np.float64(dist).tobytes() == np.float64(expected_dist).tobytes()
    assert path == expected_path


def test_dtw_matches_package():
    rng = np.random.default_rng(7)
    x, y = _series(rng, 30), _series(rng, 45)
    expected_dist, expected_path = fastdtw_pkg.dtw(x, y, dist=euclidean)
    dist, path = dtw.dtw(x, y)
    assert np.float64(dist).tobytes() == np.float64(expected_dist).tobytes()
    assert path == expected_path


def test_ties_take_above_then_left_then_diagonal():
    # identical rows give equal cumulative distances in several directions
    x = np.zeros((4, 3))
    y = np.zeros((6, 3))
    assert dtw.dtw(x, y) == fastdtw_pkg.dtw(x, y, dist=euclidean)
