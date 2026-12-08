"""The least-squares zero-slip wind (flightdata.environment.wind_estimate) on synthetic
flights where the airspeed lies exactly along the body x axis."""

import itertools
import json
from pathlib import Path

import geometry as g
import numpy as np
import pytest

from flightdata import State, WindSums

DT = 0.04
WIND = np.array([4.0, -1.5, 0.0])  # along the box, away from the pilot, up


def blend(values: list, n_leg: int, n_turn: int) -> np.ndarray:
    values = [np.atleast_1d(np.asarray(v, float)) for v in values]
    parts = []
    for a, b in itertools.pairwise(values):
        parts.append(np.tile(a, (n_leg, 1)))
        w = (1 - np.cos(np.linspace(0, np.pi, n_turn, endpoint=False))) / 2
        parts.append(a + w[:, None] * (b - a))
    parts.append(np.tile(values[-1], (n_leg, 1)))
    return np.concatenate(parts)


def synthetic_state(legs: list[tuple[float, float]], leg_s: float = 8.0) -> State:
    """Straight legs of (heading, climb) in degrees at 30 m/s through WIND, joined by
    2 s blends. Body x is along the airspeed; body z points down, or towards the
    pilot on vertical lines."""
    heading = np.radians(blend([h for h, _ in legs], int(leg_s / DT), int(2 / DT))[:, 0])
    climb = np.radians(blend([c for _, c in legs], int(leg_s / DT), int(2 / DT))[:, 0])
    ref = blend(
        [[0, -1.0, 0] if abs(c) == 90 else [0, 0, -1.0] for _, c in legs],
        int(leg_s / DT),
        int(2 / DT),
    )
    n = len(heading)
    t = np.arange(n) * DT
    x = np.c_[np.cos(climb) * np.cos(heading), np.cos(climb) * np.sin(heading), np.sin(climb)]
    ground = 30.0 * x + WIND
    z = ref - np.sum(ref * x, axis=1)[:, None] * x
    z /= np.linalg.norm(z, axis=1)[:, None]
    y = np.cross(z, x)
    att = g.Quaternion.concatenate(
        [g.Quaternion.from_rotation_matrix(np.c_[x[i], y[i], z[i]]) for i in range(n)]
    )
    pos = np.r_[[np.zeros(3)], np.cumsum(ground[1:] * DT, axis=0)] + [0, 150, 100]
    return State(
        g.Time.from_t(t),
        pos=g.Point(pos),
        att=att,
        vel=att.inverse().transform_point(g.Point(ground)),
    )


# Mostly lines along the box, as in a schedule, with vertical lines and turnarounds.
SCHEDULE = [(0, 0), (0, 90), (180, 0), (180, -90), (180, 0), (90, 0), (0, 0), (0, 90), (180, 0)]


@pytest.fixture(scope="module")
def schedule() -> State:
    return synthetic_state(SCHEDULE)


def test_recovers_the_wind(schedule: State):
    sums = WindSums.from_state(schedule)
    np.testing.assert_allclose(sums.solve(), WIND[:2], atol=1e-6)
    assert 0 < sums.confidence <= 1


def test_estimate_wind(schedule: State):
    wind, confidence = schedule.estimate_wind()
    assert isinstance(wind, g.Point)
    np.testing.assert_allclose(wind.data[0], [*WIND[:2], 0], atol=1e-6)
    assert confidence == pytest.approx(WindSums.from_state(schedule).confidence)


def test_earlier_average_read_the_along_box_wind_low(schedule: State):
    """The estimate before the least squares averaged the horizontal slip, weighted by
    how horizontal it was, over every sample. Lines along the box show no along-box
    slip, so the average pulled that component towards zero."""
    vel = schedule.att.transform_point(schedule.vel).data
    X = schedule.att.transform_point(g.PX()).data
    slip = vel - np.sum(vel * X, axis=1)[:, None] * X
    conf = np.linalg.norm(slip[:, :2], axis=1) / np.linalg.norm(vel, axis=1)
    old = (slip * conf[:, None]).sum(0) / conf.sum()
    assert old[0] < 0.8 * WIND[0]


def test_sums_add_exactly(schedule: State):
    n = len(schedule)
    parts = [schedule[schedule.t[a] : schedule.t[min(b, n - 1)]] for a, b in itertools.pairwise(range(0, n + 300, 300))]
    whole = WindSums.from_state(schedule)
    pooled = WindSums.combine([WindSums.from_state(p) for p in parts])
    assert pooled.n >= whole.n  # the slices share their end samples
    np.testing.assert_allclose(pooled.solve(), whole.solve(), atol=1e-6)


def test_a_single_line_cannot_see_the_wind_along_it():
    sums = WindSums.from_state(synthetic_state([(0, 0)], leg_s=6))
    assert sums.confidence == pytest.approx(0, abs=1e-9)
    np.testing.assert_allclose(sums.solve(), [0, WIND[1]], atol=1e-6)


def test_from_estimate_gives_the_earlier_weighted_average():
    old = [(1.0, 2.0, 0.5, 100), (3.0, -1.0, 0.2, 300)]
    pooled = WindSums.combine([WindSums.from_estimate(*o) for o in old])
    w = np.array([c * n for _, _, c, n in old])
    expected = np.array([[x, y] for x, y, _, _ in old]).T @ w / w.sum()
    np.testing.assert_allclose(pooled.solve(), expected)


def test_dict_round_trip(schedule: State):
    sums = WindSums.from_state(schedule)
    assert WindSums.from_dict(sums.to_dict()) == sums


def test_empty():
    assert WindSums().confidence == 0
    np.testing.assert_array_equal(WindSums().solve(), [0, 0])


VECTORS = json.loads((Path(__file__).parents[1] / "data" / "wind_vectors.json").read_text())


@pytest.mark.parametrize("case", sorted(VECTORS))
def test_shared_vectors(case):
    """DBUpdater, ExternalAPI and the client check copies of these vectors; regenerate
    them with make_wind_vectors.py after changing the estimate."""
    parts = [s for s in (WindSums.from_output(w) for w in VECTORS[case]["manoeuvres"]) if s is not None]
    want = VECTORS[case]["flight"]
    if want is None:
        assert not parts
        return
    total = WindSums.combine(parts)
    np.testing.assert_allclose(total.solve(), [want["x"], want["y"]], atol=1e-9)
    assert total.confidence == pytest.approx(want["confidence"])
