"""Turbulence intensity (eddy dissipation rate) from kinematic data.

The flown State's ground velocity is airspeed plus wind. Without flow sensors the
airspeed's body-lateral and body-normal components (V·β and V·α) are unknown, but
they make side force and lift, which show up in the specific force. An air-data
model fitted for each State,

    lateral: v_b = W·ŷ + shear·ŷ·h + b0 + Ky·f_y/V
    normal:  w_b = W·ẑ + shear·ẑ·h + α0·V + Kz·f_z/V

explains the mean wind and the aircraft's response. What it cannot explain is the
wind's fluctuation across the flight path: the gust. On straight, steady runs the
gust's transverse structure function at 15-50 m separation gives the eddy
dissipation rate (EDR, ε^(1/3)) through the Kolmogorov form
D_T(r) = (4/3)·C2·ε^(2/3)·r^(2/3).

The structure sums for each State (normally a manoeuvre) are kept separately, so
that the sums of a flight's manoeuvres can be added and the flight's EDR worked
out from the pooled sums. ``flight_turbulence`` works the flight's value out from
the whole sequence instead, so that straight lines are not cut at the figure
boundaries, and gives a value for every flight with any usable data. See
docs/plans/turbulence-intensity.md and docs/tasks/turbulence-missing-values.md in
FCScoreFuture.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

import geometry as g
import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from flightdata.state import State


GRAVITY = np.array([0.0, 0.0, -9.81])  # box frame, z up

SEPARATIONS = np.array([15.0, 20.0, 30.0, 40.0, 50.0])  # m
"""Separations for the structure function. Below about 15 m the aircraft's
response and EKF smoothing flatten the gust signal."""

C2 = 2.0
"""Kolmogorov structure-function constant (longitudinal); transverse is 4/3 of it."""

FIT_MAX_RATE = 3.0  # rad/s, samples used in the air-data fit
FIT_MIN_SPEED = 12.0  # m/s
MIN_AIRSPEED = 8.0  # m/s, floor on V in the force terms

STEADY_MAX_RATE = 0.35  # rad/s, after smoothing
STEADY_SMOOTHING = 0.25  # s, window for smoothing the rate
STEADY_MIN_SPEED = 15.0  # m/s
STEADY_MIN_DURATION = 2.0  # s, shorter steady runs are dropped

MIN_PAIRS = 20  # difference pairs needed at a separation
MIN_STEADY_DURATION = 30.0  # s, a flight with less steady flight gets no EDR
CHANNEL_RATIO_LIMIT = 1.6  # isotropy check between the two channels

CHANNELS = ("lateral", "normal")
Channel = Literal["lateral", "normal"]

MAX_GAP_STEPS = 3.0
"""Consecutive States further apart than this many sample steps are separate blocks
(a break in the sequence): steady runs and the force derivative do not cross a gap."""


@dataclass(frozen=True)
class SteadyCriteria:
    """What counts as straight, steady flight: the rate smoothed over
    STEADY_SMOOTHING below max_rate, the speed above min_speed, for at least
    min_duration."""

    max_rate: float = STEADY_MAX_RATE  # rad/s
    min_speed: float = STEADY_MIN_SPEED  # m/s
    min_duration: float = STEADY_MIN_DURATION  # s


STANDARD = SteadyCriteria()
RELAXED = SteadyCriteria(max_rate=0.5, min_speed=12.0, min_duration=1.0)
"""The fallback for a flight with no usable channel under STANDARD (rough flying or a
rocking airframe). On the release-comparison F3A and IMAC flights with plenty of
steady flight it reads about 8 % higher than STANDARD (10th-90th percentile ratio
1.00-1.25), so it is only used when STANDARD gives nothing."""


@dataclass
class AirDataFit:
    """The fitted air-data model for one State.

    wind: mean wind in the box frame, m/s.
    shear: horizontal wind gradient with height (x, y), 1/s, about the median height.
    lateral_offset: b0, m/s.
    lateral_gain: Ky = 2m/(ρ S CYβ), m.
    alpha0: zero-lift angle of attack, rad.
    normal_gain: Kz = 2m/(ρ S CLα), m.
    """

    wind: npt.NDArray
    shear: npt.NDArray
    lateral_offset: float
    lateral_gain: float
    alpha0: float
    normal_gain: float

    @staticmethod
    def from_parameters(x: npt.NDArray) -> AirDataFit:
        return AirDataFit(x[:3], x[3:5], x[5], x[6], x[7], x[8])

    @property
    def parameters(self) -> npt.NDArray:
        return np.r_[
            self.wind,
            self.shear,
            self.lateral_offset,
            self.lateral_gain,
            self.alpha0,
            self.normal_gain,
        ]


@dataclass
class Kinematics:
    """The arrays the fit needs, taken from a State, finite samples only."""

    t: npt.NDArray
    att: g.Quaternion
    vel: npt.NDArray  # body ground velocity (n, 3)
    force: npt.NDArray  # body specific force (n, 3)
    rate: npt.NDArray  # |ω|, rad/s
    height: npt.NDArray  # z about the median, m

    @staticmethod
    def from_state(st: State) -> Kinematics:
        return Kinematics.from_arrays(st.t, st.att.data, st.vel.data, st.rvel.data, st.z)

    @staticmethod
    def from_states(states: list[State]) -> list[Kinematics]:
        """The Kinematics of consecutive States (normally a sequence's figures) joined
        in time order, one for each block without a gap. A sample repeated where one
        State ends and the next starts (or one within half a step of it) is kept
        once."""
        # in start order, so a sample two States share is taken from the earlier one
        ordered = sorted((st for st in states if len(st) > 0), key=lambda st: st.t[0])
        parts = [(st.t, st.att.data, st.vel.data, st.rvel.data, st.z) for st in ordered]
        if not parts:
            return []
        t, att, vel, rvel, z = (np.concatenate(a) for a in zip(*parts))
        order = np.argsort(t, kind="stable")
        t, att, vel, rvel, z = t[order], att[order], vel[order], rvel[order], z[order]
        steps = np.diff(t)
        if len(steps) and np.any(steps > 0):
            # a sample within half a step of the one before is a repeat of it
            keep = np.r_[True, steps > 0.5 * np.median(steps[steps > 0])]
            t, att, vel, rvel, z = t[keep], att[keep], vel[keep], rvel[keep], z[keep]
        if len(t) < 2:
            return [Kinematics.from_arrays(t, att, vel, rvel, z)]
        steps = np.diff(t)
        cuts = np.flatnonzero(steps > MAX_GAP_STEPS * np.median(steps)) + 1
        edges = np.r_[0, cuts, len(t)]
        return [
            Kinematics.from_arrays(t[a:b], att[a:b], vel[a:b], rvel[a:b], z[a:b])
            for a, b in zip(edges[:-1], edges[1:])
        ]

    @staticmethod
    def from_arrays(t, att, vel, rvel, z) -> Kinematics:
        """From times (n), attitude quaternion data (n, 4), body ground velocity (n, 3),
        body rates (n, 3) and box z (n)."""
        ok = (
            np.all(np.isfinite(vel), axis=1)
            & np.all(np.isfinite(rvel), axis=1)
            & np.all(np.isfinite(att), axis=1)
            & np.isfinite(z)
            & np.isfinite(t)
        )
        t, vel, rvel, z = t[ok], vel[ok], rvel[ok], z[ok]
        att = g.Quaternion(att[ok])
        if len(t) < 3:
            force = np.full((len(t), 3), np.nan)
        else:
            wvel = att.transform_point(g.Point(vel)).data
            force = (
                att.inverse()
                .transform_point(g.Point(np.gradient(wvel, t, axis=0) - GRAVITY))
                .data
            )
        return Kinematics(
            t=t,
            att=att,
            vel=vel,
            force=force,
            rate=np.linalg.norm(rvel, axis=1),
            height=z - np.median(z) if len(z) else z,
        )

    def __len__(self) -> int:
        return len(self.t)

    @property
    def dt(self) -> float:
        return float(np.median(np.diff(self.t)))

    def airspeed(self, wind: npt.NDArray) -> npt.NDArray:
        """|V_b − Rᵀ W|, with a floor of MIN_AIRSPEED."""
        air = (
            self.vel
            - self.att.inverse()
            .transform_point(g.Point(np.tile(wind, (len(self), 1))))
            .data
        )
        return np.clip(np.linalg.norm(air, axis=1), MIN_AIRSPEED, None)

    def design(self, wind: npt.NDArray):
        """The lateral and normal equations for the 9 parameters of AirDataFit."""
        Y = self.att.transform_point(g.PY()).data
        Z = self.att.transform_point(g.PZ()).data
        V = self.airspeed(wind)
        h = self.height
        n = len(self)
        zero, one = np.zeros(n), np.ones(n)
        f = self.force
        Ay = np.c_[Y, Y[:, 0] * h, Y[:, 1] * h, one, f[:, 1] / V, zero, zero]
        Az = np.c_[Z, Z[:, 0] * h, Z[:, 1] * h, zero, zero, V, f[:, 2] / V]
        return Ay, self.vel[:, 1], Az, self.vel[:, 2], V


def huber_lstsq(A: npt.NDArray, b: npt.NDArray, k: float = 1.5, iterations: int = 8):
    """Iteratively reweighted least squares with Huber weights."""
    w = np.ones(len(b))
    x = np.zeros(A.shape[1])
    for _ in range(iterations):
        x, *_ = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)
        r = b - A @ x
        s = 1.4826 * np.median(np.abs(r)) + 1e-6
        u = np.abs(r) / (k * s)
        w = np.sqrt(1 / np.maximum(u, 1))  # Huber: 1 inside k·s, k·s/|r| outside
    return x


def fit_air_data(kin: Kinematics, iterations: int = 3) -> AirDataFit | None:
    """Fit the air-data model on the samples with |ω| < 3 rad/s and |V| > 12 m/s.
    The wind sets V in the force terms, so the fit is repeated with the last wind."""
    mask = (kin.rate < FIT_MAX_RATE) & (np.linalg.norm(kin.vel, axis=1) > FIT_MIN_SPEED)
    mask &= np.all(np.isfinite(kin.force), axis=1)
    if mask.sum() < 50:
        return None
    wind = np.zeros(3)
    x = None
    for _ in range(iterations):
        Ay, by, Az, bz, _ = kin.design(wind)
        A = np.r_[Ay[mask], Az[mask]]
        b = np.r_[by[mask], bz[mask]]
        x = huber_lstsq(A, b)
        wind = x[:3]
    return AirDataFit.from_parameters(x)


def gust_residuals(kin: Kinematics, fit: AirDataFit):
    """The gusts along body y and z (m/s) and the airspeed used in the model."""
    Ay, by, Az, bz, V = kin.design(fit.wind)
    x = fit.parameters
    return by - Ay @ x, bz - Az @ x, V


def steady_runs(
    kin: Kinematics, criteria: SteadyCriteria = STANDARD
) -> list[tuple[int, int]]:
    """[start, stop) index pairs of straight, steady flight (by default lasting at
    least 2 s, the rate smoothed over 0.25 s below 0.35 rad/s and the speed above
    15 m/s)."""
    if len(kin) < 2:
        return []
    dt = kin.dt
    k = max(1, round(STEADY_SMOOTHING / dt))
    k += 1 - k % 2  # odd, so the window is centred
    rate = np.convolve(kin.rate, np.ones(k) / k, mode="same")
    mask = (rate < criteria.max_rate) & (
        np.linalg.norm(kin.vel, axis=1) > criteria.min_speed
    )
    mask &= np.all(np.isfinite(kin.force), axis=1)
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    minlen = criteria.min_duration / dt
    return [(s, e) for s, e in zip(edges[::2], edges[1::2]) if e - s >= minlen]


def structure_sums(
    e: npt.NDArray,
    runs: list[tuple[int, int]],
    V: npt.NDArray,
    dt: float,
    separations: npt.NDArray = SEPARATIONS,
):
    """Sum of squared gust differences and pair counts at each separation, within
    steady runs only, with the lag in samples from each run's median airspeed."""
    S = np.zeros(len(separations))
    N = np.zeros(len(separations))
    for s, en in runs:
        v = np.median(V[s:en])
        for k, r in enumerate(separations):
            lag = round(r / (v * dt))
            if lag < 1 or en - s <= lag:
                continue
            d = e[s + lag : en] - e[s : en - lag]
            S[k] += np.sum(d**2)
            N[k] += len(d)
    return S, N


def channel_edr(
    S: npt.NDArray, N: npt.NDArray, separations: npt.NDArray = SEPARATIONS
) -> float:
    """EDR (m^(2/3)/s) from structure sums: ε^(2/3) is the geometric mean over the
    separations of D(r) / ((4/3)·C2·r^(2/3)). NaN with fewer than two usable
    separations."""
    ok = N > MIN_PAIRS
    if ok.sum() < 2:
        return np.nan
    D = S[ok] / N[ok]
    e23 = np.exp(np.mean(np.log(D / (4 / 3 * C2 * separations[ok] ** (2 / 3)))))
    return float(np.sqrt(e23))


@dataclass
class TurbulenceEstimate:
    """A flight's turbulence.

    edr: the headline EDR, m^(2/3)/s, or None if there is too little steady flight.
    lateral, normal: the EDR of each channel (NaN if not available).
    steady_duration: seconds of steady flight the sums came from.
    confidence: "high" when both channels were used and agree within ×1.6,
        otherwise "low".
    criteria: "standard", or "relaxed" when the value comes from the RELAXED
        steady criteria (flight_turbulence's last resort).
    """

    edr: float | None
    lateral: float
    normal: float
    steady_duration: float
    confidence: Literal["high", "low"]
    criteria: Literal["standard", "relaxed"] = "standard"

    @property
    def gust_50m(self) -> float | None:
        """rms change of the cross-flight-path wind over 50 m, m/s (≈ 6 × EDR)."""
        if self.edr is None:
            return None
        return float(np.sqrt(4 / 3 * C2 * 50 ** (2 / 3)) * self.edr)


@dataclass
class TurbulenceSums:
    """Gust structure sums for one State, normally a manoeuvre. Sums from several
    manoeuvres add exactly, so a flight's EDR comes from the combined sums."""

    lateral_sum: npt.NDArray = field(default_factory=lambda: np.zeros(len(SEPARATIONS)))
    lateral_count: npt.NDArray = field(
        default_factory=lambda: np.zeros(len(SEPARATIONS))
    )
    normal_sum: npt.NDArray = field(default_factory=lambda: np.zeros(len(SEPARATIONS)))
    normal_count: npt.NDArray = field(
        default_factory=lambda: np.zeros(len(SEPARATIONS))
    )
    steady_duration: float = 0.0
    separations: npt.NDArray = field(default_factory=lambda: SEPARATIONS.copy())

    @staticmethod
    def from_state(st: State) -> TurbulenceSums:
        """Fit the air-data model to the State and take the structure sums of the
        gust residuals over its steady runs. A State with too little usable flight
        gives empty sums."""
        kin = Kinematics.from_state(st)
        fit = fit_air_data(kin) if len(kin) > 2 else None
        if fit is None:
            return TurbulenceSums()
        return TurbulenceSums.from_fit(kin, fit)

    @staticmethod
    def from_fit(
        kin: Kinematics, fit: AirDataFit, criteria: SteadyCriteria = STANDARD
    ) -> TurbulenceSums:
        ey, ez, V = gust_residuals(kin, fit)
        runs = steady_runs(kin, criteria)
        dt = kin.dt
        Sy, Ny = structure_sums(ey, runs, V, dt)
        Sz, Nz = structure_sums(ez, runs, V, dt)
        return TurbulenceSums(Sy, Ny, Sz, Nz, float(sum(e - s for s, e in runs) * dt))

    def __add__(self, other: TurbulenceSums) -> TurbulenceSums:
        if not np.array_equal(self.separations, other.separations):
            raise ValueError("cannot combine sums taken at different separations")
        return TurbulenceSums(
            self.lateral_sum + other.lateral_sum,
            self.lateral_count + other.lateral_count,
            self.normal_sum + other.normal_sum,
            self.normal_count + other.normal_count,
            self.steady_duration + other.steady_duration,
            self.separations.copy(),
        )

    @staticmethod
    def combine(sums: list[TurbulenceSums]) -> TurbulenceSums:
        total = TurbulenceSums()
        for s in sums:
            total = total + s
        return total

    def channel_edr(self, channel: Channel) -> float:
        if channel == "lateral":
            return channel_edr(self.lateral_sum, self.lateral_count, self.separations)
        return channel_edr(self.normal_sum, self.normal_count, self.separations)

    def estimate(
        self,
        channels: tuple[Channel, ...] = CHANNELS,
        min_steady_duration: float = MIN_STEADY_DURATION,
    ) -> TurbulenceEstimate:
        """The flight's EDR from these sums.

        With both channels the EDR is their geometric mean; if they differ by more
        than ×1.6 the smaller is used and the confidence is low. With one channel
        (AcroWRX uses the normal channel only) the confidence is low. Less than
        min_steady_duration (30 s) of steady flight gives no value.
        """
        lateral = self.channel_edr("lateral")
        normal = self.channel_edr("normal")
        values = {"lateral": lateral, "normal": normal}
        used = [values[c] for c in channels if np.isfinite(values[c])]
        if self.steady_duration < min_steady_duration or not used:
            return TurbulenceEstimate(
                None, lateral, normal, self.steady_duration, "low"
            )
        if len(used) == 1:
            return TurbulenceEstimate(
                used[0], lateral, normal, self.steady_duration, "low"
            )
        lo, hi = min(used), max(used)
        if hi > CHANNEL_RATIO_LIMIT * lo:
            return TurbulenceEstimate(lo, lateral, normal, self.steady_duration, "low")
        return TurbulenceEstimate(
            float(np.sqrt(lo * hi)), lateral, normal, self.steady_duration, "high"
        )

    def to_dict(self) -> dict:
        return {
            "separations": self.separations.tolist(),
            "lateral_sum": self.lateral_sum.tolist(),
            "lateral_count": self.lateral_count.tolist(),
            "normal_sum": self.normal_sum.tolist(),
            "normal_count": self.normal_count.tolist(),
            "steady_duration": self.steady_duration,
        }

    @staticmethod
    def from_dict(data: dict) -> TurbulenceSums:
        return TurbulenceSums(
            np.array(data["lateral_sum"], float),
            np.array(data["lateral_count"], float),
            np.array(data["normal_sum"], float),
            np.array(data["normal_count"], float),
            float(data["steady_duration"]),
            np.array(data["separations"], float),
        )


def flight_turbulence(
    states: list[State], channels: tuple[Channel, ...] = CHANNELS
) -> TurbulenceEstimate:
    """A flight's turbulence from its flown States (normally the figures of the
    sequence), taken over the whole sequence so that lines running from one figure
    into the next are not cut.

    Every flight with usable data gets a value:

    1. STANDARD steady runs. With at least MIN_STEADY_DURATION (30 s) the confidence
       follows ``TurbulenceSums.estimate``; with less, the value is kept with low
       confidence. On the release-comparison F3A and IMAC flights 10 s of steady
       flight gives a value within -29 % to +21 % of the whole flight's (10th-90th
       percentile), 20 s within -20 % to +15 %.
    2. If no channel has a value, RELAXED steady runs, with low confidence.

    The edr is None only when neither gives a channel (no fit, or almost no data).
    """
    blocks = []
    for kin in Kinematics.from_states(states):
        fit = fit_air_data(kin) if len(kin) > 2 else None
        if fit is not None:
            blocks.append((kin, fit))

    def estimate(criteria: SteadyCriteria) -> TurbulenceEstimate:
        sums = TurbulenceSums.combine(
            [TurbulenceSums.from_fit(kin, fit, criteria) for kin, fit in blocks]
        )
        return sums.estimate(channels, min_steady_duration=0.0)

    est = estimate(STANDARD)
    if est.edr is None and blocks:
        relaxed = estimate(RELAXED)
        if relaxed.edr is not None:
            return replace(relaxed, confidence="low", criteria="relaxed")
    if est.edr is not None and est.steady_duration < MIN_STEADY_DURATION:
        return replace(est, confidence="low")
    return est
