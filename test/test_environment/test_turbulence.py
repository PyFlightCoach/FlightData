"""Turbulence intensity on synthetic flights.

The synthetic flight is built so that the air-data model in
flightdata.environment.turbulence holds exactly: the airspeed's body-lateral and
body-normal components are K·f/V for a known gain K, so the gust residuals are the
injected gust. The injected gust is fractional Brownian motion along the flight
path with Hurst exponent 1/3, whose transverse structure function is
(4/3)·C2·ε^(2/3)·r^(2/3) at every separation.
"""

import importlib
import itertools

import geometry as g
import numpy as np
import pytest

from flightdata import State

turbulence = importlib.import_module("flightdata.environment.turbulence")
TurbulenceSums = turbulence.TurbulenceSums

DT = 0.04  # 25 Hz
GAIN = 1.8  # m, Ky = Kz, about an F3A aircraft
WIND = np.array([3.0, -2.0, 0.0])


def fbm(n: int, ds: float, edr: float, rng: np.random.Generator) -> np.ndarray:
    """Fractional Brownian motion with H = 1/3 by circulant embedding (Davies-Harte),
    scaled so that E[(B(s + r) − B(s))²] = (4/3)·C2·edr²·r^(2/3)."""
    H = 1 / 3
    var = 4 / 3 * turbulence.C2 * edr**2 * ds ** (2 * H)
    k = np.arange(n + 1)
    gamma = (
        0.5
        * var
        * (np.abs(k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H))
    )
    c = np.r_[gamma, gamma[-2:0:-1]]
    lam = np.clip(np.fft.fft(c).real, 0, None)
    m = len(c)
    z = rng.standard_normal(m) + 1j * rng.standard_normal(m)
    increments = np.fft.fft(np.sqrt(lam / m) * z).real[:n]
    return np.r_[0, np.cumsum(increments)]


def smooth(b: np.ndarray, ds: float, length: float = 4.0) -> np.ndarray:
    k = int(length / ds)
    return np.convolve(b, np.ones(k) / k, "same")


def legs():
    """(heading, climb angle, speed, roll reference) for each straight leg. The
    roll reference is the box-frame direction the body z axis points towards:
    down for upright, up for inverted, sideways for knife edge."""
    down, up = np.array([0, 0, -1.0]), np.array([0, 0, 1.0])
    out = []
    for i, heading in enumerate(np.radians([0, 90, 180, 270, 45, 225, 135, 315] * 2)):
        side = np.array([np.sin(heading), -np.cos(heading), 0])
        ref = [down, up, side, down][i % 4]
        out.append(
            (
                heading,
                np.radians([0, 20, 0, -20][(i // 4) % 4]),
                [28.0, 32.0, 36.0][i % 3],
                ref,
            )
        )
    return out


def blend(values: list, n_leg: int, n_turn: int) -> np.ndarray:
    """Hold each leg's value for n_leg samples, then blend smoothly to the next
    one over n_turn samples."""
    values = [np.atleast_1d(np.asarray(v, float)) for v in values]
    parts = []
    for a, b in itertools.pairwise(values):
        parts.append(np.tile(a, (n_leg, 1)))
        w = (1 - np.cos(np.linspace(0, np.pi, n_turn, endpoint=False))) / 2
        parts.append(a + w[:, None] * (b - a))
    parts.append(np.tile(values[-1], (n_leg, 1)))
    return np.concatenate(parts)


def synthetic_state(edr: float, seed: int = 0) -> State:
    rng = np.random.default_rng(seed)
    n_leg, n_turn = int(8 / DT), int(2 / DT)
    L = legs()
    heading = np.unwrap(blend([lg[0] for lg in L], n_leg, n_turn)[:, 0])
    climb = blend([lg[1] for lg in L], n_leg, n_turn)[:, 0]
    speed = blend([lg[2] for lg in L], n_leg, n_turn)[:, 0]
    ref = blend([lg[3] for lg in L], n_leg, n_turn)
    n = len(heading)
    t = np.arange(n) * DT

    air_w = (
        speed[:, None]
        * np.c_[
            np.cos(climb) * np.cos(heading),
            np.cos(climb) * np.sin(heading),
            np.sin(climb),
        ]
    )

    # frozen gust field along the distance flown, three independent components
    s = np.r_[0, np.cumsum(speed[1:] * DT)]
    ds = 0.25
    grid = np.arange(0, s[-1] + 2 * ds, ds)
    # A moving average over 4 m stands in for the aircraft's response and the EKF
    # smoothing; without it the attitude jitters more than a real aircraft's and
    # rough air leaves no steady runs. It barely changes D(r) at 15 m and above.
    gust = (
        np.stack(
            [
                np.interp(s, grid, smooth(fbm(len(grid) - 1, ds, edr, rng), ds))
                for _ in range(3)
            ],
            axis=1,
        )
        if edr > 0
        else np.zeros((n, 3))
    )

    ground_w = air_w + WIND + gust
    force_w = np.gradient(ground_w, t, axis=0) - turbulence.GRAVITY
    V = np.linalg.norm(air_w, axis=1)

    # The airspeed (relative to the moving air) is air_w. Body x is along u, so the
    # airspeed across the body is K·f/V on both axes and the gust is left over.
    u = air_w - GAIN * force_w / V[:, None]
    x = u / np.linalg.norm(u, axis=1)[:, None]
    z = ref - np.sum(ref * x, axis=1)[:, None] * x
    z /= np.linalg.norm(z, axis=1)[:, None]
    y = np.cross(z, x)
    att = g.Quaternion.concatenate(
        [g.Quaternion.from_rotation_matrix(np.c_[x[i], y[i], z[i]]) for i in range(n)]
    )
    np.testing.assert_allclose(att.transform_point(g.PX()).data, x, atol=1e-9)
    np.testing.assert_allclose(att.transform_point(g.PY()).data, y, atol=1e-9)

    pos = np.r_[[np.zeros(3)], np.cumsum(ground_w[1:] * DT, axis=0)] + [0, 150, 100]
    return State(
        g.Time.from_t(t),
        pos=g.Point(pos),
        att=att,
        vel=att.inverse().transform_point(g.Point(ground_w)),
    )


def injected_edr(st_edr: float, seed: int = 0, smoothed: bool = False) -> float:
    """The EDR of the generated gust field itself (optionally after the 4 m
    smoothing used in synthetic_state), from its structure function at the standard
    separations over many realisations."""
    rng = np.random.default_rng(seed)
    ds = 0.25
    S = np.zeros(len(turbulence.SEPARATIONS))
    N = np.zeros(len(turbulence.SEPARATIONS))
    for _ in range(20):
        b = fbm(20000, ds, st_edr, rng)
        if smoothed:
            b = smooth(b, ds)[100:-100]
        for k, r in enumerate(turbulence.SEPARATIONS):
            lag = round(r / ds)
            d = b[lag:] - b[:-lag]
            S[k] += np.sum(d**2)
            N[k] += len(d)
    return turbulence.channel_edr(S, N)


@pytest.fixture(scope="module")
def calm():
    return synthetic_state(0.0)


@pytest.fixture(scope="module")
def gusty():
    return synthetic_state(0.10, seed=3)


def test_fbm_has_the_requested_structure_function():
    assert injected_edr(0.10, seed=11) == pytest.approx(0.10, rel=0.03)


def test_fit_recovers_the_wind_and_gains_in_calm_air(calm):
    kin = turbulence.Kinematics.from_state(calm)
    fit = turbulence.fit_air_data(kin)
    np.testing.assert_allclose(fit.wind, WIND, atol=0.05)
    assert fit.lateral_gain == pytest.approx(GAIN, rel=0.02)
    assert fit.normal_gain == pytest.approx(GAIN, rel=0.02)
    np.testing.assert_allclose(fit.shear, 0, atol=1e-3)


def test_calm_flight_has_near_zero_edr(calm):
    est = TurbulenceSums.from_state(calm).estimate()
    assert est.steady_duration > turbulence.MIN_STEADY_DURATION
    assert est.edr is not None
    assert est.edr < 0.01


@pytest.mark.parametrize("edr", [0.05, 0.10, 0.20])
def test_gusty_flight_returns_the_injected_edr(edr):
    """Against the smoothed field's own EDR (about 0.93 of the nominal value). Over
    8 seeds the ratio was 0.96-1.04 for the flight value and 0.93-1.07 for each
    channel."""
    injected = injected_edr(edr, smoothed=True)
    est = TurbulenceSums.from_state(synthetic_state(edr, seed=3)).estimate()
    assert est.confidence == "high"
    assert est.lateral == pytest.approx(injected, rel=0.15)
    assert est.normal == pytest.approx(injected, rel=0.15)
    assert est.edr == pytest.approx(injected, rel=0.1)
    assert est.gust_50m == pytest.approx(6.0 * est.edr, rel=0.03)


def test_sums_from_pieces_pool_to_the_whole(gusty):
    """Manoeuvre-by-manoeuvre sums, each with its own fit, give the flight's EDR."""
    whole = TurbulenceSums.from_state(gusty).estimate()
    edges = np.linspace(gusty.t[0], gusty.t[-1] + DT, 5)
    pieces = [
        TurbulenceSums.from_state(gusty[a:b]) for a, b in itertools.pairwise(edges)
    ]
    pooled = TurbulenceSums.combine(pieces).estimate()
    assert pooled.edr == pytest.approx(whole.edr, rel=0.1)


def test_steady_runs_exclude_turns(calm):
    kin = turbulence.Kinematics.from_state(calm)
    runs = turbulence.steady_runs(kin)
    assert len(runs) == len(legs())
    for s, e in runs:
        assert 6 < (e - s) * DT <= 8.5


def test_short_flight_gets_no_value(gusty):
    est = TurbulenceSums.from_state(gusty[0:20.0]).estimate()
    assert est.edr is None
    assert est.confidence == "low"


def test_missing_velocities_are_skipped(gusty):
    vel = gusty.vel.data.copy()
    vel[100:120] = np.nan
    st = State(gusty.time, pos=gusty.pos, att=gusty.att, vel=g.Point(vel))
    est = TurbulenceSums.from_state(st).estimate()
    assert est.edr == pytest.approx(0.10, rel=0.2)


def _sums(lateral: float, normal: float, duration: float = 60.0) -> TurbulenceSums:
    r = turbulence.SEPARATIONS
    N = np.full(len(r), 1000.0)
    D = lambda edr: 4 / 3 * turbulence.C2 * edr**2 * r ** (2 / 3)
    return TurbulenceSums(D(lateral) * N, N.copy(), D(normal) * N, N.copy(), duration)


def test_estimate_from_agreeing_channels_is_their_geometric_mean():
    est = _sums(0.08, 0.10).estimate()
    assert est.lateral == pytest.approx(0.08)
    assert est.normal == pytest.approx(0.10)
    assert est.edr == pytest.approx(np.sqrt(0.08 * 0.10))
    assert est.confidence == "high"


def test_disagreeing_channels_use_the_smaller_with_low_confidence():
    est = _sums(0.06, 0.12).estimate()
    assert est.edr == pytest.approx(0.06)
    assert est.confidence == "low"


def test_normal_channel_only():
    est = _sums(0.30, 0.10).estimate(channels=("normal",))
    assert est.edr == pytest.approx(0.10)
    assert est.confidence == "low"


def test_too_little_steady_flight():
    assert _sums(0.1, 0.1, duration=20).estimate().edr is None


def test_empty_sums_have_no_value():
    est = TurbulenceSums().estimate()
    assert est.edr is None
    assert np.isnan(est.lateral)


def test_combine_adds_sums_and_durations():
    a, b = _sums(0.08, 0.10, 20), _sums(0.08, 0.10, 25)
    c = TurbulenceSums.combine([a, b])
    np.testing.assert_allclose(c.lateral_sum, a.lateral_sum + b.lateral_sum)
    np.testing.assert_allclose(c.normal_count, a.normal_count + b.normal_count)
    assert c.steady_duration == 45
    assert c.estimate().edr == pytest.approx(np.sqrt(0.08 * 0.10))


def test_combine_rejects_other_separations():
    a = _sums(0.1, 0.1)
    b = _sums(0.1, 0.1)
    b.separations = b.separations * 2
    with pytest.raises(ValueError):
        a + b


def test_dict_round_trip():
    a = _sums(0.08, 0.10, 33.0)
    b = TurbulenceSums.from_dict(a.to_dict())
    for name in (
        "lateral_sum",
        "lateral_count",
        "normal_sum",
        "normal_count",
        "separations",
    ):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert b.steady_duration == 33.0


# flight_turbulence: the whole sequence, a value for every flight with usable data


def _figures(st: State, edges) -> list[State]:
    """The State cut at the samples nearest these times, as a sequence's stored
    figures are: each ends on the sample the next one starts with."""
    t = st.t[np.clip(np.searchsorted(st.t, edges), 0, len(st) - 1)]
    return [st[a:b] for a, b in itertools.pairwise(t)]


def test_flight_value_matches_the_whole_state(gusty):
    whole = TurbulenceSums.from_state(gusty).estimate()
    est = turbulence.flight_turbulence([gusty])
    assert est.edr == pytest.approx(whole.edr)
    assert est.steady_duration == pytest.approx(whole.steady_duration)
    assert est.confidence == whole.confidence == "high"
    assert est.criteria == "standard"


def test_lines_cut_at_figure_boundaries_are_kept(gusty):
    """Figures that end in the middle of each line: per figure the halves are too
    short to count, over the whole sequence they are whole again."""
    period = 10.0  # an 8 s line and a 2 s turn
    cuts = [i * period + c for i in range(len(legs())) for c in (1.5, 6.5)]
    edges = [gusty.t[0], *cuts, gusty.t[-1]]
    figures = _figures(gusty, edges)
    per_figure = TurbulenceSums.combine([TurbulenceSums.from_state(f) for f in figures])
    whole = TurbulenceSums.from_state(gusty)
    est = turbulence.flight_turbulence(figures)
    assert per_figure.steady_duration < 0.7 * whole.steady_duration
    assert est.steady_duration == pytest.approx(whole.steady_duration, rel=0.02)
    assert est.edr == pytest.approx(whole.estimate().edr, rel=0.05)


def test_repeated_boundary_samples_are_kept_once(gusty):
    figures = _figures(gusty, np.linspace(gusty.t[0], gusty.t[-1], 6))
    kins = turbulence.Kinematics.from_states(figures)
    assert len(kins) == 1
    np.testing.assert_allclose(kins[0].t, gusty.t)


def test_a_break_between_figures_makes_two_blocks(gusty):
    """Steady runs and the force derivative do not cross a gap in time."""
    first, second = gusty[0:60.0], gusty[70.0:]
    kins = turbulence.Kinematics.from_states([second, first])  # any order
    assert len(kins) == 2
    assert kins[0].t[-1] < kins[1].t[0]
    est = turbulence.flight_turbulence([first, second])
    assert est.edr == pytest.approx(0.10, rel=0.25)


def test_a_short_flight_still_gets_a_low_confidence_value(gusty):
    short = gusty[0:20.0]
    assert TurbulenceSums.from_state(short).estimate().edr is None
    est = turbulence.flight_turbulence([short])
    assert est.edr is not None
    assert est.steady_duration < turbulence.MIN_STEADY_DURATION
    assert est.confidence == "low"
    assert est.criteria == "standard"


def test_relaxed_criteria_when_standard_gives_nothing(gusty, monkeypatch):
    """A flight where nothing passes the standard criteria (stood in for here by
    criteria nothing can meet) falls back to the relaxed ones."""
    monkeypatch.setattr(
        turbulence, "STANDARD", turbulence.SteadyCriteria(max_rate=0.0)
    )
    est = turbulence.flight_turbulence([gusty])
    assert est.criteria == "relaxed"
    assert est.confidence == "low"
    assert est.edr == pytest.approx(0.10, rel=0.25)


def test_no_data_has_no_value():
    est = turbulence.flight_turbulence([])
    assert est.edr is None
    assert est.confidence == "low"
