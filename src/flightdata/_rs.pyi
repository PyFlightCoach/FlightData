"""Type stub of flightdata._rs, the Rust extension of flightdata (rust/py; the operations are the
crate flightdata-core in rust/core). Written by hand: test/test_stubs.py checks it against the
extension. Research code does not import this module; `flightdata.base.table.Table` wraps it.

Each function reads a flightdata table (a `Table` or any subclass: a `State`, an `Environment`)
without copying its float64 arrays, runs one operation of flightdata-core's table model and gives
the new table's arrays as a `TableData`. Outputs are new C-ordered float64 arrays.
"""
from typing import Any

import numpy as np
import numpy.typing as npt

type F64 = npt.NDArray[np.float64]
type I64 = npt.NDArray[np.int64]

KERNELS_VERSION: str

class Unsupported(ValueError):
    """The kernels do not take these inputs (times outside the table, NaN in a construct, tables
    whose constructs differ in width); `Table` raises the exception it always did."""

class TableLayout:
    """How a Table class is read: the attribute that holds each construct after time (the raw one,
    None until a lazy construct is computed, or the property that computes it) and how each is
    interpolated: 1 linear (points, air, attack), 2 slerp (quaternions)."""

    def __init__(self, attrs: list[str], kinds: list[int]) -> None: ...

class TableData:
    """A table as flightdata-core computed it, for building a Python table from."""

    def __len__(self) -> int: ...
    @property
    def time(self) -> F64:
        """(n, 2): t and dt."""
    @property
    def cons(self) -> list[F64 | None]:
        """The constructs after time in the layout's order, (n, width) each; None where the table
        had none or the operation dropped it (a spliced construct with a NaN row)."""
    @property
    def extra(self) -> dict[str, F64]:
        """The extra columns by name, 1-D where they were."""
    @property
    def span(self) -> tuple[float, float] | None:
        """The time range the labels are clipped to (`LabelGroups.slice`), None where the operation
        keeps them as they are (interpolation)."""
    @property
    def labels(self) -> list[tuple[str, list[tuple[str, float, float]]]]:
        """The label groups clipped to the span, if they were read (`labels=True`): (group,
        [(label, start, stop), ...]). Sublabels are not carried."""

def table_slice_time(
    table: Any, layout: TableLayout, start: float, stop: float, columns: list[str] = ..., labels: bool = False
) -> TableData:
    """table[start:stop], a time slice: the recorded rows in it and the interpolated ends; where it
    holds no recorded row, the table interpolated at its ends (ValueError where it has no time at
    all)."""
def table_iloc_rows(
    table: Any, layout: TableLayout, rows: I64, columns: list[str] = ..., labels: bool = False
) -> TableData:
    """table.iloc[rows] for a list of rows (negative from the end; IndexError out of bounds), the
    labels clipped to the first and last."""
def table_iloc_slice(
    table: Any, layout: TableLayout, start: float | None, stop: float | None, columns: list[str] = ..., labels: bool = False
) -> TableData:
    """table.iloc[start:stop]: whole positions select rows (the stop is kept), fractional ones a
    time slice between interpolated rows."""
def table_iloc_at(
    table: Any, layout: TableLayout, positions: F64, columns: list[str] = ..., labels: bool = False
) -> TableData:
    """table.iloc[positions] for positions, whole or fractional."""
def table_interpolate(
    table: Any, layout: TableLayout, times: F64, columns: list[str] = ..., labels: bool = False
) -> TableData:
    """table.interpolate(times): every construct at the times (Unsupported outside the table), the
    labels unchanged (span None)."""
def table_at_times(
    table: Any, layout: TableLayout, times: F64, columns: list[str] = ..., labels: bool = False
) -> TableData:
    """table[times] for an array of times: interpolated, the labels clipped to the first and last."""
def table_splice(
    tables: list[Any], layout: TableLayout, columns: list[str] = ..., labels: bool = False
) -> TableData:
    """Table.splice(tables): the rows sorted by time, the first table's row at a repeated time, dt
    recalculated; `columns` are the extra columns every table has; the labels clipped (span) to
    the spliced rows."""
