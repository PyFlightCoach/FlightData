from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import geometry as g
import numpy as np
import numpy.typing as npt

type BinFunc[Out] = Callable[[float | npt.NDArray[np.float64]], Out]


@dataclass
class Field[T: (g.Point, g.Quaternion)]:
    t: npt.NDArray[np.float64]
    data: T

    def slice(self, start: float, end: float) -> Field[T]:
        istart = max(0, np.searchsorted(self.t, start, side="left") - 1)
        iend = min(len(self.t), np.searchsorted(self.t, end, side="right") + 1)
        return Field(self.t[istart:iend], self.data[istart:iend])

    def reduced(self, rate: float, smooth: bool = False) -> Field[T]:
        """This field thinned to about ``rate`` Hz, keeping the first and last samples.

        Keeps every k-th sample, k the whole number nearest to the field's rate over ``rate``.
        ``smooth`` first averages over about k samples (a centred moving mean), so that noisy measurements
        (gyro, accelerometer) do not alias; it is for Points only. A field under 1.5 times
        ``rate`` (a 25.1 Hz log for 25 Hz) is returned as it is.
        """
        freq = self.freq
        if not np.isfinite(freq) or freq < 1.5 * rate:
            return self
        k = int(round(freq / rate))
        n = len(self.t)
        keep = np.unique(np.r_[np.arange(0, n, k), n - 1])
        if smooth:
            from scipy.ndimage import uniform_filter1d

            # An odd window is centred on its sample, so the mean does not shift the data in time.
            values = uniform_filter1d(self.data.data, k + 1 - k % 2, axis=0, mode="nearest")
            return Field(self.t[keep], g.Point(values[keep]))
        return Field(self.t[keep], self.data[keep])

    def to_dict(self) -> dict[str, dict]:
        return {"t": self.t, "data": self.data.to_dict()}

    @cached_property
    def freq(self) -> float:
        """Estimate the frequency of the data in Hz"""
        dt = np.diff(self.t)
        dt = dt[dt > 0]

        if len(dt) == 0:
            return np.nan

        return 1 / np.median(dt)