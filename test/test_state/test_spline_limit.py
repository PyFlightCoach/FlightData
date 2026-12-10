"""Fast logs are thinned before the spline fit only when they would otherwise be refused."""

import geometry as g
import numpy as np
from pytest import raises

from flightdata.ardupilot import Field, StateData
from flightdata.state.spline_interpolation import SplineInputTooLong, SplineState


def _level_flight(rate: float, seconds: float) -> StateData:
    t = np.arange(0, seconds, 1 / rate)
    n = len(t)
    return StateData(
        Field(t, g.Quaternion.from_euler(g.P0(n))),
        Field(t, g.P0(n)),
        Field(t, g.PX(20 * t)),
        Field(t, g.PX(20, n)),
        Field(t, g.PZ(9.81, n)),
    )


def test_reduced_thins_a_fast_field_to_about_the_rate_keeping_both_ends():
    t = np.arange(0, 10, 1 / 200)
    field = Field(t, g.PX(t))

    reduced = field.reduced(25)

    assert round(reduced.freq, 6) == 25
    assert reduced.t[0] == t[0]
    assert reduced.t[-1] == t[-1]
    np.testing.assert_array_equal(reduced.data.x, reduced.t)


def test_reduced_leaves_a_field_near_the_rate_as_it_is():
    t = np.arange(0, 10, 1 / 25.1)
    field = Field(t, g.PX(t))

    assert field.reduced(25) is field


def test_reduced_smooth_averages_noise_that_would_alias():
    t = np.arange(0, 10, 1 / 200)
    field = Field(t, g.PX(np.where(np.arange(len(t)) % 2 == 0, 1.0, -1.0)))

    assert np.abs(field.reduced(25).data.x).max() == 1
    assert np.abs(field.reduced(25, smooth=True).data.x[1:-1]).max() < 0.2


def test_a_fast_log_over_the_limit_is_thinned_and_fitted():
    data = _level_flight(50, 60)
    assert len(data.att.t) > SplineState.MAX_SAMPLES

    splines = SplineState.build(data)

    np.testing.assert_allclose(splines.pos(np.array([30.0])).x, [600.0], atol=1e-3)
    np.testing.assert_allclose(splines.wvel(np.array([30.0])).x, [20.0], atol=1e-3)


def test_data_within_the_limit_is_not_thinned(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("data within the limit must be fitted as it is")

    monkeypatch.setattr(StateData, "reduced", refuse)

    SplineState.build(_level_flight(50, 40))


def test_a_window_too_long_at_any_rate_is_refused():
    with raises(SplineInputTooLong) as info:
        SplineState.build(_level_flight(50, 110))

    assert info.value.samples > SplineState.MAX_SAMPLES
    assert round(info.value.duration) == 110
