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

# ----------------------------------------------------------------------------- labels
#
# The operations of `Label`, `LabelGroup` and `LabelGroups` (flightdata-core's label model, rust/core/src/labels.rs).
# Each reads the Python label objects it is given (start, stop, sublabels, the key of each), runs one
# operation of the core and builds new objects of the registered classes from the result. Keys are any
# hashable. `to_iloc` and `to_t` give numpy scalars as the Python did (np.int64 where a time is a
# sample, np.float64 between samples), the others Python floats.

type Label = Any
type LabelGroup = Any
type LabelGroups = Any

def set_label_classes(label: Any, group: Any, groups: Any) -> None:
    """Register the classes labels are built from (flightdata.base.table does, once)."""
def label_slice(label: Label, lo: float, hi: float) -> Label:
    """Label.slice: clipped to [lo, hi], the sublabels too."""
def labelgroup_slice(group: LabelGroup, lo: float, hi: float) -> LabelGroup:
    """LabelGroup.slice: the labels that intersect [lo, hi], clipped, kept if still not empty."""
def labels_slice(groups: LabelGroups, lo: float, hi: float) -> LabelGroups:
    """LabelGroups.slice: every group sliced (an empty one is kept)."""
def label_copy(label: Label) -> Label:
    """Label.copy: new objects all the way down."""
def labelgroup_copy(group: LabelGroup) -> LabelGroup:
    """LabelGroup.copy."""
def labels_copy(groups: LabelGroups) -> LabelGroups:
    """LabelGroups.copy."""
def labelgroup_concat(groups: list[LabelGroup]) -> LabelGroup:
    """LabelGroup.concat: the labels by name in order of first appearance; one in several groups
    is widened (no sublabels), one in a single group is the same object."""
def labels_concat(groups: list[LabelGroups], span: tuple[float, float] | None = None) -> LabelGroups:
    """LabelGroups.concat, then LabelGroups.slice over `span` where given (Table.splice)."""
def label_to_iloc(label: Label, t: Any) -> Label:
    """Label.to_iloc: the row positions of the start and the stop (the last sample that equals it)
    in t, a Label without sublabels."""
def labelgroup_to_iloc(group: LabelGroup, t: Any) -> LabelGroup:
    """LabelGroup.to_iloc."""
def label_to_t(label: Label, t: Any) -> Label:
    """Label.to_t: the times at the row positions of the start and stop."""
def labelgroup_to_t(group: LabelGroup, t: Any) -> LabelGroup:
    """LabelGroup.to_t."""
def labelgroup_set_boundaries(group: LabelGroup, stops: Any) -> LabelGroup:
    """LabelGroup.set_boundaries: the stops of the labels (a label beyond them keeps its stop), as
    Labels without sublabels; IndexError for fewer stops than labels less one."""
def labelgroup_set_boundary(group: LabelGroup, key: Any, value: Any, min_duration: float) -> LabelGroup:
    """LabelGroup.set_boundary: ValueError where the move is refused or the name is not there,
    IndexError where an index is out of range."""
def labelgroup_step_boundary(group: LabelGroup, key: Any, steps: float, t: Any, min_len: float) -> LabelGroup:
    """LabelGroup.step_boundary: the stop of a label and the start of the next stepped by `steps`
    samples of t, as times; ValueError where either would keep fewer than `min_len` samples."""
