"""flightdata-core's State model against `flightdata.State` (FCScoreFuture
docs/plans/rust-engine.md, stage 1b): every operation of `flightdata._rs.state_*` (rust/py/src/
state.rs over rust/core/src/state.rs) gives, bit for bit, what the Python Table gives for the same
State: the constructs, the extra columns and the labels (their names, order, start and stop).

The reference is the numpy code of Table (the kernels of `_rs.table_*` are switched off), so the
semantics ported to Rust are tested against the code they replace, on a State with two label
groups and two extra columns. Operations the kernels do not take (a slice with no recorded row)
raise `Unsupported` instead.
"""
import geometry as g
import numpy as np
import pytest
from flightdata import State, _rs
from flightdata.base.table import Table

N = 120


def _bits(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


def assert_bits(a, b, what=""):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, f"{what}: shape {a.shape} != {b.shape}"
    np.testing.assert_array_equal(_bits(a), _bits(b), err_msg=what)


def make_state(seed=1, n=N) -> State:
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.uniform(0.02, 0.06, n)) + 0.5
    att = g.Quaternion.from_euler(g.Point(rng.uniform(-1, 1, (n, 3))))
    st = State(
        g.Time.from_t(t),
        g.Point(rng.uniform(-50, 50, (n, 3))),
        att,
        g.Point(rng.uniform(-5, 30, (n, 3))),
        g.Point(rng.uniform(-3, 3, (n, 3))),
    )
    element = np.array(["a"] * 30 + ["b"] * 55 + ["c"] * (n - 85))
    manoeuvre = np.array(["m1"] * 60 + ["m2"] * (n - 60))
    st = st.label(manoeuvre=manoeuvre, element=element)
    return st.with_extra(rate=rng.standard_normal(n), xy=rng.standard_normal((n, 2)))


@pytest.fixture(scope="module")
def st() -> State:
    return make_state()


@pytest.fixture
def numpy_path(monkeypatch):
    """Table's own numpy code: the Rust table kernels are switched off."""
    monkeypatch.setattr(Table, "_slice_rs", lambda self, sli: None)
    monkeypatch.setattr(Table, "_interpolate_rs", lambda self, t: None)
    monkeypatch.setattr(State, "_splice_rs", classmethod(lambda cls, sts: None), raising=False)
    monkeypatch.setattr(Table, "_splice_rs", classmethod(lambda cls, sts: None))


def assert_same(data: _rs.StateData, expect: State, extra=("rate", "xy"), what=""):
    """The StateData is the State: constructs, extra columns and labels, bit for bit."""
    assert len(data) == len(expect), what
    assert_bits(data.time, expect.time.data, f"{what} time")
    for name in ("pos", "att", "vel", "rvel"):
        assert_bits(getattr(data, name), getattr(expect, name).data, f"{what} {name}")
    assert list(data.extra) == list(extra)
    for name in extra:
        assert_bits(data.extra[name], expect.extra[name], f"{what} extra {name}")
        assert data.extra[name].ndim == expect.extra[name].ndim
    got = [(group, [(n, a, b) for n, a, b in labels]) for group, labels in data.labels]
    want = [
        (group, [(n, lab.start, lab.stop) for n, lab in lg.items()]) for group, lg in expect.labels.items()
    ]
    assert [g_[0] for g_ in got] == [w[0] for w in want], what
    for (_, gl), (_, wl) in zip(got, want, strict=True):
        assert [x[0] for x in gl] == [x[0] for x in wl], what
        assert_bits([x[1] for x in gl], [x[1] for x in wl], f"{what} label starts")
        assert_bits([x[2] for x in gl], [x[2] for x in wl], f"{what} label stops")


COLUMNS = ["rate", "xy"]


# ------------------------------------------------------------------------------ time slices

@pytest.mark.parametrize(
    "start,stop",
    [
        (0.9, 2.3),  # both ends between samples
        (2.0, 3.5),
        (0.5, 100.0),  # open at the far end
        (-1.0, 2.0),  # before the first sample
        (None, 2.2),
        (3.0, None),
        (None, None),
    ],
)
def test_time_slice(st, numpy_path, start, stop):
    lo = st.t[0] if start is None else start
    hi = st.t[-1] if stop is None else stop
    expect = st[slice(start, stop)]
    assert_same(_rs.state_slice_time(st, lo, hi, columns=COLUMNS), expect, what=f"{start}:{stop}")


def test_a_slice_with_no_recorded_row_is_unsupported(st):
    mid = (st.t[10] + st.t[11]) / 2
    with pytest.raises(_rs.Unsupported):
        _rs.state_slice_time(st, mid - 1e-6, mid + 1e-6)


def test_slice_to_a_label(st, numpy_path):
    for name in ("a", "b", "c"):
        assert_same(
            _rs.state_slice_label(st, "element", list(st.labels.element.keys()).index(name), columns=COLUMNS),
            st.element[name],
            what=name,
        )
    with pytest.raises(_rs.Unsupported, match="no element label"):
        _rs.state_slice_label(st, "element", 3)
    with pytest.raises(_rs.Unsupported, match="no other label"):
        _rs.state_slice_label(st, "other", 0)


# ------------------------------------------------------------------------------ iloc

@pytest.mark.parametrize("rows", [[0], [5], [0, -1], [3, 4, 9, 20], [-5, -1], [10, 2, 7], [N - 1]])
def test_iloc_a_list_of_rows(st, rows):
    assert_same(_rs.state_iloc_rows(st, rows, columns=COLUMNS), st.iloc[rows], what=str(rows))


def test_iloc_rows_out_of_bounds_and_empty(st):
    with pytest.raises(ValueError, match="out of bounds"):
        _rs.state_iloc_rows(st, [N])
    with pytest.raises(ValueError, match="empty selection"):
        _rs.state_iloc_rows(st, [])


@pytest.mark.parametrize(
    "start,stop",
    [(0, 10), (5, None), (None, 7), (None, None), (3, -1), (-10, None), (2, 2), (0, 0), (90, 119)],
)
def test_iloc_whole_slices(st, start, stop):
    expect = st.iloc[slice(start, stop)]
    assert_same(_rs.state_iloc_slice(st, start, stop, columns=COLUMNS), expect, what=f"{start}:{stop}")


@pytest.mark.parametrize("start,stop", [(2.5, 9.25), (None, 10.5), (3.75, None), (0.5, 118.5)])
def test_iloc_fractional_slices(st, numpy_path, start, stop):
    expect = st.iloc[slice(start, stop)]
    assert_same(_rs.state_iloc_slice(st, start, stop, columns=COLUMNS), expect, what=f"{start}:{stop}")


def test_a_fractional_slice_between_two_rows_is_unsupported(st):
    with pytest.raises(_rs.Unsupported):
        _rs.state_iloc_slice(st, 11.5, 11.75)


@pytest.mark.parametrize("positions", [[1.5], [2.5, 3.5], [0.25, 7.5, 40.125], [3.0, 4.0], [5, 9, 14.5]])
def test_iloc_at_positions(st, numpy_path, positions):
    expect = st.iloc[positions]
    assert_same(_rs.state_iloc_at(st, positions, columns=COLUMNS), expect, what=str(positions))


# ------------------------------------------------------------------------------ interpolation

@pytest.mark.parametrize("n", [1, 2, 17])
def test_interpolate_and_at_times(st, numpy_path, n):
    times = np.linspace(st.t[3] + 0.0137, st.t[90] - 0.0071, n)
    assert_same(_rs.state_interpolate(st, times.tolist(), columns=COLUMNS), st.interpolate(times), what="interpolate")
    # Table[times]: interpolated, the labels sliced to the first and last time
    assert_same(_rs.state_at_times(st, times.tolist(), columns=COLUMNS), st[times], what="at_times")


def test_interpolation_outside_the_table_is_unsupported(st):
    with pytest.raises(_rs.Unsupported):
        _rs.state_interpolate(st, [st.t[0] - 1.0, st.t[3]])
    with pytest.raises(_rs.Unsupported):
        _rs.state_interpolate(st, [float("nan")])


# ------------------------------------------------------------------------------ splice

def test_splice(st, numpy_path):
    a, b = st[st.t[5] : st.t[40]], st[st.t[30] + 0.0123 : st.t[80] + 0.01]
    assert_same(_rs.state_splice([a, b], columns=COLUMNS), State.splice([a, b]), what="overlap")
    # a repeated time keeps the first State's row
    c = st.iloc[[10, 11, 12]]
    assert_same(_rs.state_splice([st, c], columns=COLUMNS), State.splice([st, c]), what="own rows")
    # disjoint, out of order
    d, e = st[st.t[70] : st.t[90]], st[st.t[2] : st.t[20]]
    assert_same(_rs.state_splice([d, e], columns=COLUMNS), State.splice([d, e]), what="reversed")
    # three
    assert_same(_rs.state_splice([e, d, c], columns=COLUMNS), State.splice([e, d, c]), what="three")


def test_splice_carries_only_the_columns_every_state_has(st, numpy_path):
    a = st[st.t[5] : st.t[40]]
    b = st[st.t[30] : st.t[60]]
    b = b.replace(extra={"rate": b.extra["rate"]})
    data = _rs.state_splice([a, b], columns=["rate"])
    assert list(data.extra) == ["rate"]
    assert_bits(data.extra["rate"], State.splice([a, b]).extra["rate"])


def test_splice_refuses_a_nan_row(st):
    a = st[st.t[5] : st.t[40]]
    pos = a.pos.data.copy()
    pos[3, 1] = np.nan
    bad = a.replace(pos=g.Point(pos))
    with pytest.raises(_rs.Unsupported):
        _rs.state_splice([bad, st[st.t[30] : st.t[60]]])


# ------------------------------------------------------------------------------ reading

def test_the_state_is_read_without_changing_it(st):
    before = (st.pos.data.copy(), st.time.data.copy(), {k: v.copy() for k, v in st.extra.items()})
    _rs.state_slice_time(st, st.t[2], st.t[9], acc=True, columns=COLUMNS)
    assert_bits(st.pos.data, before[0])
    assert_bits(st.time.data, before[1])
    for k, v in before[2].items():
        assert_bits(st.extra[k], v)


def test_labels_by_uid(st):
    """uids reads only those elements of the `element` group, in that order: the other group is not
    read, and a missing element is a KeyError."""
    data = _rs.state_slice_time(st, st.t[0], st.t[-1], uids=["c", "a"])
    assert [(g_, [n for n, *_ in labels]) for g_, labels in data.labels] == [("element", ["c", "a"])]
    assert _rs.state_slice_time(st, st.t[0], st.t[-1], uids=[]).labels == []
    with pytest.raises(KeyError):
        _rs.state_slice_time(st, st.t[0], st.t[-1], uids=["nope"])
    with pytest.raises(KeyError):
        _rs.state_slice_time(st, st.t[0], st.t[-1], columns=["nope"])


def test_the_acceleration_is_read_when_asked_and_not_kept(st):
    data = _rs.state_slice_time(st, st.t[2], st.t[9], acc=True)
    assert data.acc is None


def test_arrays_that_are_not_c_ordered_float64_are_converted_once(st, numpy_path):
    """float32, Fortran ordered and strided constructs give the same State as the contiguous
    float64 ones."""
    expect = st[st.t[4] : st.t[40]]
    fortran = st.replace(pos=g.Point(np.asfortranarray(st.pos.data)), extra=st.extra)
    assert not fortran.pos.data.flags.c_contiguous
    assert_same(_rs.state_slice_time(fortran, st.t[4], st.t[40], columns=COLUMNS), expect)
    ints = st.replace(extra={**st.extra, "rate": np.round(st.extra["rate"] * 10).astype(np.int32)})
    got = _rs.state_slice_time(ints, st.t[4], st.t[40], columns=["rate"])
    assert got.extra["rate"].dtype == np.float64
    # time as Time.from_t builds it (columns contiguous) and as the Rust kernels return it (rows)
    assert st.time.data.flags.f_contiguous
    rowwise = st.replace(time=g.Time(np.ascontiguousarray(st.time.data)), extra=st.extra)
    assert rowwise.time.data.flags.c_contiguous
    assert_same(_rs.state_slice_time(rowwise, st.t[4], st.t[40], columns=COLUMNS), expect)


def test_wrong_shapes_are_value_errors():
    class Bad:
        time = type("T", (), {"data": np.zeros((3, 3))})()

    with pytest.raises(ValueError, match="time: expected 2 columns"):
        _rs.state_slice_time(Bad(), 0.0, 1.0)
