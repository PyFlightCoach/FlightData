"""Type stub of flightdata._rs, the Rust extension of flightdata (rust/py; the kernels are the
crate flightdata-core in rust/core). Written by hand: test/test_stubs.py checks it against the
extension. Research code does not import this module; `flightdata.base.table.Table` wraps it.

A kernel returns None, and its caller falls back to Python, when an array is not float64 or the
kernel does not apply (see each function). Inputs may have any strides; outputs are new C-ordered
float64 arrays.
"""
from typing import Any

import numpy as np
import numpy.typing as npt

type F64 = npt.NDArray[np.float64]
type I64 = npt.NDArray[np.int64]
type AnyArray = npt.NDArray[Any]

KERNELS_VERSION: str

# ---------------------------------------------------------------- Table

def table_splice(
    cons: list[list[AnyArray | None]],
) -> tuple[list[F64 | None], I64, float, float] | None:
    """Table.splice without the labels and extra columns: (constructs, kept rows, label start,
    label stop). cons: for each construct, the arrays of the tables (None where a table has
    none)."""
def table_slice_time(
    t: AnyArray, cons: list[AnyArray | None], kinds: list[int], start: float, stop: float
) -> tuple[list[F64 | None], int, int, bool, bool, float, float, float, float] | None:
    """Table.__getitem__ for a time slice where it uses _row_slice: (constructs, istart,
    istop, head, tail, first, last, lo, hi). kinds: the interpolation of each construct
    (0 linterp recalculating dt, 1 linterp, 2 slerp). None where Table would not use it."""
def table_interpolate(
    t: AnyArray, cons: list[AnyArray | None], kinds: list[int], x: AnyArray
) -> list[F64 | None] | None:
    """Table.interpolate(x) for every construct at once; None outside the table's time
    range."""
