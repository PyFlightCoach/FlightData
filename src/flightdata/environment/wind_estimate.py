"""Mean wind from kinematic data, by least squares on the zero-slip assumption.

Without flow sensors, assume the airspeed lies along the body x axis. Then the part
of the ground velocity off the body x axis (the slip) is the wind's part off that
axis:

    s_i = v_i − (v_i·x_i)·x_i = P_i·W,    P_i = I − x_i·x_iᵀ

for each sample's body x axis x_i (box frame). The horizontal wind W solves the
normal equations (Σ A_iᵀA_i)·W = Σ A_iᵀs_i, with A_i the first two columns of P_i.

A sample only sees the wind across its body x axis. On a line along the box the
along-box wind lies along the fuselage and leaves no slip, so it is the turns and
vertical lines that see it. Solving the normal equations uses each sample for what
it can see. The earlier estimate averaged the slip over all samples, which counted
the along-box lines as zero along-box wind and read that component about a third
low (docs/plans/wind-estimate-least-squares.md in FCScoreFuture).

The sums for each State (normally a manoeuvre) add exactly, so a flight's wind is
the solution of its manoeuvres' summed normal equations, as for TurbulenceSums.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import geometry as g
import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from flightdata.state import State


MAX_RATE = 3.0  # rad/s, faster rotation (snaps, spins) makes slip that is not wind
MIN_SPEED = 12.0  # m/s, slower samples (stall turns, hovering) likewise
RCOND = 1e-3
"""Directions whose share of the information is below this are not solved for: a
State that only flies along one line cannot see the wind along it."""


@dataclass
class WindSums:
    """The normal equations of the zero-slip wind fit for one State.

    xx, xy, yy: Σ AᵀA, the information on the horizontal wind (x along the box,
        y away from the pilot), per sample at most 1 in any direction.
    x, y: Σ Aᵀs, m/s.
    n: the number of samples summed.
    """

    xx: float = 0.0
    xy: float = 0.0
    yy: float = 0.0
    x: float = 0.0
    y: float = 0.0
    n: int = 0

    @staticmethod
    def from_state(st: State) -> WindSums:
        vel = st.att.transform_point(st.vel).data
        X = st.att.transform_point(g.PX()).data
        rate = np.linalg.norm(st.rvel.data, axis=1)
        ok = (
            np.all(np.isfinite(vel), axis=1)
            & np.all(np.isfinite(X), axis=1)
            & (rate < MAX_RATE)
            & (np.linalg.norm(vel, axis=1) > MIN_SPEED)
        )
        return WindSums.from_arrays(vel[ok], X[ok])

    @staticmethod
    def from_arrays(vel: npt.NDArray, X: npt.NDArray) -> WindSums:
        """From box-frame ground velocities and body x axes, (n, 3) each."""
        slip = vel - np.sum(vel * X, axis=1)[:, None] * X
        A = np.eye(3)[None, :, :2] - X[:, :, None] * X[:, None, :2]  # (n, 3, 2)
        N = np.einsum("nij,nik->jk", A, A)
        b = np.einsum("nij,ni->j", A, slip)
        return WindSums(N[0, 0], N[0, 1], N[1, 1], b[0], b[1], len(vel))

    @staticmethod
    def from_estimate(x: float, y: float, confidence: float, npoints: int) -> WindSums:
        """The sums equivalent to a stored estimate that has no sums (analyses made
        before the sums were sent): weight confidence × npoints in every direction.
        Combining only such estimates gives the earlier weighted average."""
        w = confidence * npoints
        return WindSums(w, 0.0, w, w * x, w * y, npoints)

    @staticmethod
    def from_output(wind: dict | None) -> WindSums | None:
        """The sums of one manoeuvre's wind as the analysis server sends it ({x, y,
        confidence, npoints, sums}): its sums, or for an older output without them the
        equivalent of its weighted estimate. None when it adds nothing (no samples, or
        an older estimate with no confidence). The client and ExternalAPI follow the
        same rule (tests/data/wind_vectors.json)."""
        if not wind:
            return None
        if wind.get("sums"):
            sums = WindSums.from_dict(wind["sums"])
            return sums if sums.n > 0 else None
        confidence, npoints = wind.get("confidence") or 0, wind.get("npoints") or 0
        if confidence <= 0 or npoints <= 0:
            return None
        return WindSums.from_estimate(wind["x"], wind["y"], confidence, npoints)

    def __add__(self, other: WindSums) -> WindSums:
        return WindSums(
            self.xx + other.xx,
            self.xy + other.xy,
            self.yy + other.yy,
            self.x + other.x,
            self.y + other.y,
            self.n + other.n,
        )

    @staticmethod
    def combine(sums: list[WindSums]) -> WindSums:
        return sum(sums, WindSums())

    @property
    def information(self) -> npt.NDArray:
        return np.array([[self.xx, self.xy], [self.xy, self.yy]])

    @property
    def confidence(self) -> float:
        """The information per sample in the worst-seen direction, 0 to 1: 0 when
        one horizontal component of the wind cannot be seen at all."""
        if self.n == 0:
            return 0.0
        return float(max(np.linalg.eigvalsh(self.information)[0], 0.0) / self.n)

    def solve(self) -> npt.NDArray:
        """The horizontal wind (x, y), m/s. A direction with too little information
        is left at zero."""
        if self.n == 0 or not np.any(self.information):
            return np.zeros(2)
        return np.linalg.lstsq(self.information, np.array([self.x, self.y]), rcond=RCOND)[0]

    def to_dict(self) -> dict:
        return dict(xx=self.xx, xy=self.xy, yy=self.yy, x=self.x, y=self.y, n=self.n)

    @staticmethod
    def from_dict(data: dict) -> WindSums:
        return WindSums(**{k: data[k] for k in ("xx", "xy", "yy", "x", "y", "n")})
