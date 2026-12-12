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

# ---------------------------------------------------------------- State
#
# The operations of flightdata-core's State model (rust/core/src/state.rs) on a flightdata `State`,
# which these read without copying where its arrays are C-ordered float64 (`read_state`,
# rust/core/src/py.rs). Each gives a `StateData`: the arrays and labels of the new State, for
# `flightdata.State` to be built from. They follow Table's slicing semantics bit for bit
# (test/test_state_core.py). Options after the State: `acc` reads the acceleration (a State computes
# it from its velocity when it has none; the result never carries it); `columns` names the extra
# columns to carry through the operation; `uids` which element labels to read (None: every label of
# every group; a list: those elements of the `element` group, in that order, and no other group).

class Unsupported(ValueError):
    """The kernels do not take these inputs (no recorded row in a slice, NaN rows, times outside the
    table); the Python code does, and a caller may fall back to it."""

class StateData:
    """A State as flightdata-core computed it, for building a Python State from."""

    def __len__(self) -> int: ...
    @property
    def time(self) -> F64:
        """(n, 2): t and dt."""
    @property
    def pos(self) -> F64: ...
    @property
    def att(self) -> F64: ...
    @property
    def vel(self) -> F64: ...
    @property
    def rvel(self) -> F64: ...
    @property
    def acc(self) -> F64 | None: ...
    @property
    def extra(self) -> dict[str, F64]:
        """The extra columns by name, 1-D where they were."""
    @property
    def labels(self) -> list[tuple[str, list[tuple[str, float, float]]]]:
        """The label groups in order: (group, [(label, start, stop), ...])."""

def state_slice_time(
    fl: Any, start: float, stop: float, acc: bool = False, columns: list[str] = ..., uids: list[str] | None = None
) -> StateData:
    """fl[start:stop], a time slice: the recorded rows in it and the interpolated ends, the labels
    clipped to it."""
def state_slice_label(
    fl: Any, group: str, index: int, acc: bool = False, columns: list[str] = ..., uids: list[str] | None = None
) -> StateData:
    """The time slice of the label `index` of `group` (`fl.<group>[name]`)."""
def state_iloc_rows(
    fl: Any, rows: list[int], acc: bool = False, columns: list[str] = ..., uids: list[str] | None = None
) -> StateData:
    """fl.iloc[rows] for a list of rows (negative from the end), the labels sliced to the first and
    last."""
def state_iloc_slice(
    fl: Any, start: float | None, stop: float | None, acc: bool = False, columns: list[str] = ..., uids: list[str] | None = None
) -> StateData:
    """fl.iloc[start:stop]: whole positions select rows (the stop is kept), fractional ones a time
    slice between interpolated rows."""
def state_iloc_at(
    fl: Any, positions: list[float], acc: bool = False, columns: list[str] = ..., uids: list[str] | None = None
) -> StateData:
    """fl.iloc[positions] for a list of positions, whole or fractional."""
def state_interpolate(
    fl: Any, times: list[float], acc: bool = False, columns: list[str] = ..., uids: list[str] | None = None
) -> StateData:
    """fl.interpolate(times): every construct at the times, the labels unchanged."""
def state_at_times(
    fl: Any, times: list[float], acc: bool = False, columns: list[str] = ..., uids: list[str] | None = None
) -> StateData:
    """fl[times] for an array of times: interpolated, the labels sliced to the first and last."""
def state_splice(fls: list[Any], columns: list[str] = ..., uids: list[str] | None = None) -> StateData:
    """State.splice(fls): the rows of the States sorted by time, the first State's row at a repeated
    time, dt recalculated, the labels concatenated and clipped, the extra columns every State
    has."""
