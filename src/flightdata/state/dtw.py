"""FastDTW with a Euclidean distance, vectorised.

A port of fastdtw 0.3.4 (Kazu Ito, MIT licence) as Alignment.align calls it:
``fastdtw(x, y, radius, dist=scipy.spatial.distance.euclidean)``. The coarsening and
window expansion are the package's own code. The dynamic programme inside a window
is evaluated one anti-diagonal at a time with numpy instead of one cell at a time in
Python, which gives the same result: every cell depends only on the cells above, to
the left and diagonally before it, all on earlier anti-diagonals.

The Rust kernel ``geometry._rs.fastdtw`` (geometry ``rust/src/dtw.rs``) runs the same
algorithm and is used when it takes the arguments. The numpy code below is the reference
and the fallback.

The results are bitwise the same as the package's:

* the cell distance is scipy's ``euclidean(u, v)``, that is
  ``sqrt(add.reduce((u - v) ** 2))`` (scipy passes ``axis=-1``, so numpy's norm is
  used, not BLAS), computed here for all cells of a window at once;
* each cell takes the first of (above, left, diagonal) whose cumulative distance is
  smallest, as Python's ``min`` does with ``key=lambda a: a[0]``.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from geometry import _rs as _geometry_rs

type Path = list[tuple[int, int]]


def fastdtw(x: npt.ArrayLike, y: npt.ArrayLike, radius: int = 1) -> tuple[float, Path]:
    """fastdtw.fastdtw(x, y, radius, dist=euclidean) for (n, k) arrays."""
    x = np.asanyarray(x, dtype="float")
    y = np.asanyarray(y, dtype="float")
    if x.ndim == y.ndim > 1 and x.shape[1] != y.shape[1]:
        raise ValueError("second dimension of x and y must be the same")
    r = _geometry_rs.fastdtw(_rows(x), _rows(y), radius)
    if r is not None:
        return np.float64(r[0]), r[1]
    return _fastdtw(x, y, radius)


def dtw(x: npt.ArrayLike, y: npt.ArrayLike) -> tuple[float, Path]:
    """fastdtw.dtw(x, y, dist=euclidean): the exact warping path."""
    x = np.asanyarray(x, dtype="float")
    y = np.asanyarray(y, dtype="float")
    r = _geometry_rs.fastdtw(_rows(x), _rows(y), None)
    if r is not None:
        return np.float64(r[0]), r[1]
    return _dtw(x, y, None)


def _rows(x: npt.NDArray) -> npt.NDArray:
    """x as (n, k) for the Rust kernel (geometry._rs.fastdtw): a 1-D series is one column."""
    return x.reshape(len(x), 1) if x.ndim == 1 else x


def _fastdtw(x: npt.NDArray, y: npt.NDArray, radius: int) -> tuple[float, Path]:
    min_time_size = radius + 2

    if len(x) < min_time_size or len(y) < min_time_size:
        return _dtw(x, y, None)

    distance, path = _fastdtw(_reduce_by_half(x), _reduce_by_half(y), radius)
    window = _expand_window(path, len(x), len(y), radius)
    return _dtw(x, y, window)


def _reduce_by_half(x: npt.NDArray) -> npt.NDArray:
    """[(x[i] + x[1 + i]) / 2 for i in range(0, len(x) - len(x) % 2, 2)]"""
    n = len(x) - len(x) % 2
    return (x[0:n:2] + x[1:n:2]) / 2


def _expand_window(path: Path, len_x: int, len_y: int, radius: int) -> Path:
    path_ = set(path)
    for i, j in path:
        for a, b in (
            (i + a, j + b)
            for a in range(-radius, radius + 1)
            for b in range(-radius, radius + 1)
        ):
            path_.add((a, b))

    window_ = set()
    for i, j in path_:
        for a, b in (
            (i * 2, j * 2),
            (i * 2, j * 2 + 1),
            (i * 2 + 1, j * 2),
            (i * 2 + 1, j * 2 + 1),
        ):
            window_.add((a, b))

    window = []
    start_j = 0
    for i in range(0, len_x):
        new_start_j = None
        for j in range(start_j, len_y):
            if (i, j) in window_:
                window.append((i, j))
                if new_start_j is None:
                    new_start_j = j
            elif new_start_j is not None:
                break
        start_j = new_start_j

    return window


def _dtw(x: npt.NDArray, y: npt.NDArray, window: Path | None) -> tuple[float, Path]:
    len_x, len_y = len(x), len(y)
    if window is None:
        ci, cj = np.divmod(np.arange(len_x * len_y), len_y)
    else:
        cells = np.array(window, dtype=np.intp).reshape(-1, 2)
        ci, cj = cells[:, 0], cells[:, 1]

    # cell distances, euclidean(x[i], y[j]) for every window cell
    diff = x[ci] - y[cj]
    if diff.ndim == 1:
        diff = diff[:, None]
    dt = np.sqrt(np.add.reduce(diff * diff, axis=-1))

    # D[i + 1, j + 1] is the cumulative distance to cell (i, j); cells outside the
    # window stay infinite, as fastdtw's defaultdict reads them
    D = np.full((len_x + 1, len_y + 1), np.inf)
    D[0, 0] = 0.0
    step = np.zeros((len_x + 1, len_y + 1), dtype=np.int8)  # 0 above, 1 left, 2 diagonal

    I, J = ci + 1, cj + 1
    order = np.argsort(I + J, kind="stable")
    I, J, dt = I[order], J[order], dt[order]
    bounds = np.flatnonzero(np.diff(I + J)) + 1
    for s, e in zip(np.r_[0, bounds], np.r_[bounds, len(I)]):
        i, j, d = I[s:e], J[s:e], dt[s:e]
        best = D[i - 1, j] + d
        choice = np.zeros(len(i), dtype=np.int8)
        left = D[i, j - 1] + d
        better = left < best
        best = np.where(better, left, best)
        choice[better] = 1
        diag = D[i - 1, j - 1] + d
        better = diag < best
        best = np.where(better, diag, best)
        choice[better] = 2
        D[i, j] = best
        step[i, j] = choice

    filled = np.zeros_like(step, dtype=bool)
    filled[I, J] = True

    path = []
    i, j = len_x, len_y
    while not (i == j == 0):
        if not filled[i, j]:  # fastdtw reads (inf,)[1] here
            raise IndexError(f"warping path reaches cell {(i - 1, j - 1)} outside the window")
        path.append((i - 1, j - 1))
        s = step[i, j]
        if s == 0:
            i = i - 1
        elif s == 1:
            j = j - 1
        else:
            i, j = i - 1, j - 1
    path.reverse()
    return D[len_x, len_y], path
