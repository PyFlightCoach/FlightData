"""flightdata-core's table model against the numpy code it replaced (FCScoreFuture
docs/plans/rust-engine.md, stage 1c): time slices, interpolation, splice and iloc of
`flightdata.base.table.Table` go through `flightdata._rs` (rust/py/src/table.rs over
rust/core/src/tab.rs), and give, bit for bit, what the numpy implementation gave (kept as the
reference in `numpy_reference.py`): the constructs (a lazy construct not computed stays None), the
extra columns, the labels with their sublabels, the errors.

Tables: a State with labels in two groups and two extra columns, a State with only some of its
constructs, a State backed by splines, an Environment, a Flow, a time only Table, and a Table class
mixing lazy and non-lazy constructs with extra columns.
"""
import geometry as g
import numpy as np
import pytest
from flightdata import Environment, Flow, State, Table, _rs
from flightdata.base.table import Construct, Label, LabelGroup, LabelGroups
from flightdata.base.table.table import TableError
from flightdata.flow import Attack

from . import numpy_reference as ref

N = 120


def bits(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


def assert_bits(a, b, what=""):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, f"{what}: shape {a.shape} != {b.shape}"
    np.testing.assert_array_equal(bits(a), bits(b), err_msg=what)


def label_tree(lgs: LabelGroups) -> list:
    """The labels as nested tuples: group, label, start, stop, sublabels."""
    return [
        (
            group,
            [(name, lab.start, lab.stop, label_tree(lab.sublabels)) for name, lab in lg.items()],
        )
        for group, lg in lgs.items()
    ]


def assert_same(new: Table, expect: Table, what=""):
    """The tables are the same: class, constructs (a missing lazy construct on both sides), extra
    columns and labels, bit for bit."""
    assert type(new) is type(expect), what
    assert len(new) == len(expect), what
    for con in new._constructs:
        a, b = getattr(new, con.raw_name), getattr(expect, con.raw_name)
        assert (a is None) == (b is None), f"{what}: {con.name} missing on one side"
        if a is not None:
            assert_bits(a.data, b.data, f"{what} {con.name}")
    assert list(new.extra) == list(expect.extra), what
    for k, v in expect.extra.items():
        assert_bits(new.extra[k], v, f"{what} extra {k}")
        assert new.extra[k].ndim == v.ndim, what
    assert label_tree(new.labels) == label_tree(expect.labels), what
    assert getattr(new, "splines", None) is getattr(expect, "splines", None), what


def same_outcome(new, expect, what=""):
    """new() and expect() both give the same table, or both raise the same exception type."""
    try:
        want = expect()
    except Exception as e:
        with pytest.raises(type(e)):
            new()
        return
    assert_same(new(), want, what)


# ------------------------------------------------------------------------------ the tables


def _time(rng, n):
    return g.Time.from_t(np.cumsum(rng.uniform(0.02, 0.06, n)) + 0.5)


def _labelled(tab: Table, n: int) -> Table:
    element = np.array(["a"] * 30 + ["b"] * 55 + ["c"] * (n - 85))
    manoeuvre = np.array(["m1"] * 60 + ["m2"] * (n - 60))
    return tab.label(manoeuvre=manoeuvre, element=element)


def make_state(seed=1, n=N, **kwargs) -> State:
    rng = np.random.default_rng(seed)
    att = g.Quaternion.from_euler(g.Point(rng.uniform(-1, 1, (n, 3))))
    st = State(
        _time(rng, n),
        g.Point(rng.uniform(-50, 50, (n, 3))),
        att,
        g.Point(rng.uniform(-5, 30, (n, 3))),
        g.Point(rng.uniform(-3, 3, (n, 3))),
        **kwargs,
    )
    return _labelled(st, n).with_extra(rate=rng.standard_normal(n), xy=rng.standard_normal((n, 2)))


def make_partial_state(n=N) -> State:
    """Only pos and att: vel, rvel and acc are lazy and not computed."""
    rng = np.random.default_rng(2)
    st = State(
        _time(rng, n),
        g.Point(rng.uniform(-50, 50, (n, 3))),
        g.Quaternion.from_euler(g.Point(rng.uniform(-1, 1, (n, 3)))),
    )
    return _labelled(st, n).with_extra(rate=rng.standard_normal(n))


def make_spline_state() -> State:
    return make_state(seed=3).create_splines()


def make_environment(n=N) -> Environment:
    rng = np.random.default_rng(4)
    env = Environment(
        _time(rng, n),
        g.Air(rng.uniform(9e4, 1e5, n), rng.uniform(270, 300, n), rng.uniform(1.0, 1.3, n)),
        g.Point(rng.uniform(-5, 5, (n, 3))),
    )
    return _labelled(env, n)


def make_flow(n=N) -> Flow:
    rng = np.random.default_rng(5)
    flow = Flow(
        _time(rng, n),
        g.Point(rng.uniform(5, 30, (n, 3))),
        Attack(rng.uniform(-0.3, 0.3, n), rng.uniform(-0.3, 0.3, n), rng.uniform(10, 500, n)),
    )
    return _labelled(flow, n)


def make_table(n=N) -> Table:
    rng = np.random.default_rng(6)
    return _labelled(Table(_time(rng, n)), n).with_extra(rate=rng.standard_normal(n))


class Mixed(Table):
    """A non-lazy point, a lazy air and a lazy quaternion, with extra columns."""

    _constructs = Table._constructs + [
        Construct("p", g.Point, ["x", "y", "z"]),
        Construct("atm", g.Air, ["P", "T", "rho"], lazy=True),
        Construct("q", g.Quaternion, ["rw", "rx", "ry", "rz"], lazy=True),
    ]

    def __init__(self, time, p, atm=None, q=None, labels=None, extra=None):
        self.p = p
        self._atm = atm
        self._q = q
        super().__init__(time, labels=labels, extra=extra)

    @property
    def atm(self) -> g.Air:
        if self._atm is None:
            self._atm = g.Air.iso_sea_level(len(self))
        return self._atm

    @property
    def q(self) -> g.Quaternion:
        if self._q is None:
            self._q = g.Q0(len(self))
        return self._q


def make_mixed(n=N, atm=True, q=True) -> Mixed:
    rng = np.random.default_rng(7)
    time = _time(rng, n)
    p = g.Point(rng.uniform(-5, 5, (n, 3)))
    air = g.Air(rng.uniform(9e4, 1e5, n), rng.uniform(270, 300, n), rng.uniform(1.0, 1.3, n))
    quat = g.Quaternion.from_euler(g.Point(rng.uniform(-1, 1, (n, 3))))
    m = Mixed(time, p, air if atm else None, quat if q else None)
    return _labelled(m, n).with_extra(rate=rng.standard_normal(n), xy=rng.standard_normal((n, 3)))


KINDS = {
    "state": make_state,
    "partial_state": make_partial_state,
    "spline_state": make_spline_state,
    "environment": make_environment,
    "flow": make_flow,
    "table": make_table,
    "mixed": make_mixed,
}


@pytest.fixture(params=sorted(KINDS))
def tab(request) -> Table:
    return KINDS[request.param]()


# ------------------------------------------------------------------------------ time slices


def time_slices(t: np.ndarray) -> list[slice]:
    return [
        slice(t[0], t[-1]),
        slice(None, None),
        slice(t[4] + 0.003, t[40] + 0.002),  # both ends between samples
        slice(t[4], t[40]),  # both on samples
        slice(t[4] + 0.003, t[40]),
        slice(t[4], t[40] + 0.003),
        slice(None, t[9] + 0.001),
        slice(t[9] + 0.001, None),
        slice(t[0] - 1, t[-1] + 1),  # beyond the table
        slice(t[0] - 1, t[5] + 0.001),
        slice(t[100], t[-1] + 5),
        slice(t[10] + 0.004, t[10] + 0.006),  # no recorded row: interpolated at its ends
        slice(t[10] + 0.004, t[11] - 0.004),
        slice(t[0], t[0]),  # one row
        slice(t[2] - 0.001, t[2] + 0.001),  # one row, ends between samples
        slice(t[-1], t[-1] + 1),
        slice(t[0] - 1, t[0] - 0.5),  # nothing: ValueError
        slice(t[-1] + 1, t[-1] + 2),
        slice(t[10], t[5]),  # inverted
        slice(t[3] + 0.002, t[3] + 0.001),  # inverted, between samples
    ]


def test_time_slices(tab):
    for sli in time_slices(tab.t):
        same_outcome(lambda: tab[sli], lambda: ref.getitem(tab, sli), str(sli))


def test_slice_time_is_the_time_of_the_slice(tab):
    for sli in time_slices(tab.t):
        try:
            expect = ref.slice_time(tab, sli)
        except Exception as e:
            with pytest.raises(type(e)):
                tab.slice_time(sli)
            continue
        assert_bits(tab.slice_time(sli).data, expect.data, str(sli))


def test_a_slice_with_no_recorded_row_interpolates_its_ends():
    st = make_state()
    mid = (st.t[10] + st.t[11]) / 2
    sliced = st[mid - 1e-6 : mid + 1e-6]
    assert len(sliced) == 2
    assert_same(sliced, ref.getitem(st, slice(mid - 1e-6, mid + 1e-6)))


def test_label_slices_are_the_slices_of_the_labels(tab):
    if not isinstance(tab, State) or tab.splines is not None:
        pytest.skip("a State with labels in two groups")
    names = list(tab.labels.element.keys())
    for name in names:
        assert_same(tab.element[name], ref.getitem(tab, slice(tab.labels.element[name].start, tab.labels.element[name].stop)))


def test_a_single_row_table_slices():
    one = State(g.Time.from_t(np.array([1.0])), g.P0(1), g.Q0(1), g.P0(1), g.P0(1))
    for sli in [slice(None, None), slice(0.5, 1.5), slice(1.0, 1.0), slice(1.1, 2.0)]:
        same_outcome(lambda: one[sli], lambda: ref.getitem(one, sli), str(sli))
    same_outcome(lambda: one.interpolate(1.0), lambda: ref.interpolate(one, np.array([1.0])))
    same_outcome(lambda: one.iloc[0], lambda: ref.iloc(one, 0))


# ------------------------------------------------------------------------------ interpolation


def interpolation_times(t: np.ndarray) -> list:
    rng = np.random.default_rng(8)
    return [
        t[3] + 0.0137,  # a number
        np.float64(t[7]),
        np.array(t[9] + 0.003),  # 0-d
        [t[3] + 0.001, t[9] + 0.002],  # a list
        np.linspace(t[3] + 0.0137, t[90] - 0.0071, 2),
        np.linspace(t[3] + 0.0137, t[90] - 0.0071, 17),
        np.sort(rng.uniform(t[0], t[-1], 50)),
        rng.uniform(t[0], t[-1], 20),  # not in order
        t[[3, 4, 5]],  # on samples
        np.array([t[0], t[-1]]),  # the ends
        np.array([]),
        np.array([t[0] - 1.0, t[3]]),  # outside: ExtrapolationError
        np.array([t[3], t[-1] + 0.1]),
    ]


def test_interpolate(tab):
    for times in interpolation_times(tab.t):
        same_outcome(
            lambda: tab.interpolate(times), lambda: ref.interpolate(tab, np.asarray(times, dtype=float)), str(times)
        )


def test_getitem_with_times(tab):
    """Table[times]: interpolated, the labels clipped to the first and last time."""
    for times in interpolation_times(tab.t):
        if isinstance(times, np.ndarray) and times.size == 0:
            continue  # the numpy code raised a numpy error, not a Table one
        same_outcome(lambda: tab[times], lambda: ref.getitem(tab, times), str(times))


def test_getitem_with_a_negative_time_wraps_by_the_length(tab):
    for x in (-1.5, [-2.0, 3.0]):
        same_outcome(lambda: tab[x], lambda: ref.getitem(tab, x), str(x))


def test_out_of_range_interpolation_is_an_extrapolation_error(tab):
    with pytest.raises(g.base.ExtrapolationError):
        tab.interpolate(tab.t[-1] + 1)
    with pytest.raises(g.base.ExtrapolationError):
        tab.interpolate(np.array([np.nan]))


def test_resample(tab):
    expect = ref.getitem(tab, np.linspace(tab.t[0], tab.t[-1], int((tab.t[-1] - tab.t[0]) / (1 / 25))))
    assert_same(tab.resample(), expect)


# ------------------------------------------------------------------------------ splice


def _parts(make):
    st = make()
    t = st.t
    a, b = st[t[5] : t[40]], st[t[30] + 0.0123 : t[80] + 0.01]
    return st, a, b


def test_splice(tab):
    if getattr(tab, "splines", None) is not None:
        pytest.skip("a State backed by splines splices through them (test_splice_of_a_spline_state...)")
    st, a, b = _parts(lambda: tab)
    cls = type(tab)
    for what, parts in {
        "overlap": [a, b],
        "own rows": [st, st.iloc[[10, 11, 12]]],
        "reversed": [st[st.t[70] : st.t[90]], st[st.t[2] : st.t[20]]],
        "three": [st[st.t[2] : st.t[20]], st[st.t[70] : st.t[90]], st.iloc[[10, 11, 12]]],
        "one": [a],
        "twice": [a, a],
    }.items():
        same_outcome(lambda: cls.splice(parts), lambda: ref.splice(cls, parts), what)


def test_splice_of_a_spline_state_uses_the_splines():
    st = make_spline_state()
    a, b = st[st.t[5] : st.t[40]], st[st.t[30] : st.t[80]]
    spliced = State.splice([a, b])
    assert spliced.splines is st.splines
    assert len(spliced) == 76


def test_splice_carries_only_the_columns_every_table_has():
    st = make_state()
    a, b = st[st.t[5] : st.t[40]], st[st.t[30] : st.t[60]]
    b = b.replace(extra={"rate": b.extra["rate"]})
    spliced = State.splice([a, b])
    assert list(spliced.extra) == ["rate"]
    assert_same(spliced, ref.splice(State, [a, b]))


def test_splice_drops_a_lazy_construct_a_table_lacks():
    full = make_mixed()
    no_atm = make_mixed(atm=False)
    a, b = full[full.t[5] : full.t[40]], no_atm[no_atm.t[30] : no_atm.t[80]]
    for parts in ([a, b], [b, a], [b, b]):
        spliced = Mixed.splice(parts)
        assert spliced._atm is None
        assert_same(spliced, ref.splice(Mixed, parts))
    assert_same(Mixed.splice([a, a]), ref.splice(Mixed, [a, a]))


def test_splice_refuses_a_nan_row_in_a_construct_that_is_not_lazy():
    mixed = make_mixed()
    a = mixed[mixed.t[5] : mixed.t[40]]
    p = a.p.data.copy()
    p[3, 1] = np.nan
    bad = a.replace(p=g.Point(p))
    with pytest.raises(TableError):
        Mixed.splice([bad, mixed[mixed.t[30] : mixed.t[60]]])
    with pytest.raises(TableError):
        ref.splice(Mixed, [bad, mixed[mixed.t[30] : mixed.t[60]]])


def test_splice_drops_a_lazy_construct_with_a_nan_row():
    st = make_state()
    a = st[st.t[5] : st.t[40]]
    vel = a.vel.data.copy()
    vel[3, 1] = np.nan
    bad = a.replace(vel=g.Point(vel))
    other = st[st.t[30] : st.t[60]]
    got = State.splice([bad, other])
    assert got._vel is None
    assert_same(got, ref.splice(State, [bad, other]))


def test_splice_with_no_table_is_an_error():
    with pytest.raises(ValueError):
        Mixed.splice([])


# ------------------------------------------------------------------------------ iloc


def test_iloc_rows(tab):
    for sel in [0, 5, [0], [3, 4, 9, 20], [10, 2, 7], [N - 1], np.array([1, 2, 3]), [5, 5], [-5, 3], 3.0, np.int64(7)]:
        if not isinstance(tab, State) or tab.splines is None:
            pass
        same_outcome(lambda: tab.iloc[sel], lambda: ref.iloc(tab, sel), str(sel))


def test_iloc_negative_rows_as_numpy_did():
    """A negative row selects from the end; the labels follow Python's quirk of indexing t[-1] and
    t[stop - 1] by Python's rules. The numpy code could not take the extra columns of a negative
    scalar (it gave them no row); the Rust gives the row."""
    plain = make_state().with_extra()  # no extras: the numpy code works
    plain = plain.replace(extra={})
    for sel in [[0, -1], [-5, -1], [-1], [-3, -2], -1, -7]:
        same_outcome(lambda: plain.iloc[sel], lambda: ref.iloc(plain, sel), str(sel))
    st = make_state()
    last = st.iloc[-1]
    assert len(last) == 1
    assert_bits(last.extra["rate"], st.extra["rate"][-1:])
    assert_bits(last.extra["xy"], st.extra["xy"][-1:])
    assert_bits(last.pos.data, st.pos.data[-1:])
    assert_bits(st[-1].t, last.t)


def test_iloc_slices(tab):
    for sli in [
        slice(0, 10),
        slice(5, None),
        slice(None, 7),
        slice(None, None),
        slice(2, 2),
        slice(0, 0),
        slice(90, 119),
        slice(3, -1),
        slice(-10, None),
        slice(-10, -2),
        slice(5, 3),
        slice(110, 500),  # beyond the end: numpy clips the rows, the label bounds raise
        slice(None, 500),
    ]:
        same_outcome(lambda: tab.iloc[sli], lambda: ref.iloc(tab, sli), str(sli))


def test_iloc_whole_numbers_as_floats_select_rows():
    """numpy refused a float slice of whole numbers (TypeError); the rows are the integer ones."""
    st = make_state()
    assert_same(st.iloc[3.0:8.0], ref.iloc(st, slice(3, 8)))
    assert_same(st.iloc[3.0:], ref.iloc(st, slice(3, None)))


def test_iloc_fractional_slices(tab):
    for sli in [
        slice(2.5, 9.25),
        slice(None, 10.5),
        slice(3.75, None),
        slice(0.5, 118.5),
        slice(4, 9.5),
        slice(3.5, 40),
        slice(11.25, 11.75),  # between two rows
        slice(-5.5, None),
        slice(2.5, 200.5),  # outside the table
    ]:
        same_outcome(lambda: tab.iloc[sli], lambda: ref.iloc(tab, sli), str(sli))


def test_iloc_positions(tab):
    for sel in [[1.5], [2.5, 3.5], [0.25, 7.5, 40.125], [3.0, 4.0], [5, 9, 14.5], np.array([2.5, 3.5]), 4.5, -2.5, [118.75]]:
        same_outcome(lambda: tab.iloc[sel], lambda: ref.iloc(tab, sel), str(sel))


def test_iloc_out_of_bounds_and_empty(tab):
    with pytest.raises(IndexError):
        tab.iloc[N]
    with pytest.raises(IndexError):
        tab.iloc[[1, N + 3]]
    with pytest.raises(IndexError):
        tab.iloc[-N - 1]
    with pytest.raises(ValueError):
        tab.iloc[[]]


def test_iloc_with_a_step_is_refused():
    with pytest.raises(AssertionError):
        make_state().iloc[1:5:2]


def test_getitem_zero_and_minus_one_are_iloc():
    st = make_state().replace(extra={})
    for x in (0, -1):
        same_outcome(lambda: st[x], lambda: ref.getitem(st, x))


# ------------------------------------------------------------------------------ labels


def _with_sublabels(st: State) -> State:
    """Labels with sublabels and a label group that is not a tessellation of the whole table."""
    t = st.t
    sub = LabelGroups({"leg": LabelGroup({"x": Label(t[10], t[20]), "y": Label(t[20], t[35])})})
    outer = LabelGroup({"one": Label(t[5], t[40], sub), "two": Label(t[40], t[90])})
    lone = LabelGroup({"only": Label(t[50], t[60])})
    return st.replace(labels=LabelGroups({"outer": outer, "lone": lone, "empty": LabelGroup({})}))


def test_labels_with_sublabels_are_sliced_as_python_slices_them():
    """The Table keeps its labels, sublabels included, and clips them to the range of the core's
    result: the numpy implementation's labels, exactly."""
    st = _with_sublabels(make_state())
    t = st.t
    for sli in [slice(t[8], t[30]), slice(t[0], t[-1]), slice(t[12] + 0.001, t[25] + 0.002), slice(t[60], t[80])]:
        assert_same(st[sli], ref.getitem(st, sli))
    for sel in [[3, 25], slice(6, 30), slice(12.5, 26.25)]:
        assert_same(st.iloc[sel], ref.iloc(st, sel))
    assert_same(st[np.array([t[12], t[30]])], ref.getitem(st, np.array([t[12], t[30]])))
    assert_same(st.interpolate(np.array([t[12], t[30]])), ref.interpolate(st, np.array([t[12], t[30]])))
    a, b = st[t[5] : t[40]], st[t[30] : t[80]]
    assert_same(State.splice([a, b]), ref.splice(State, [a, b]))
    sliced = st[t[8] : t[30]]
    assert list(sliced.labels.outer["one"].sublabels.lgs) == ["leg"]


def test_the_cores_own_labels_are_python_labels_without_sublabels():
    """With labels=True the core clips the labels itself (scoring does). They are the Table's
    labels clipped to the same range, names, starts and stops bit for bit; scoring reads the labels
    without their sublabels (the Table's own, with them, are tested in test_label_core.py)."""
    from flightdata.base.table.table import _layout

    st = make_state()
    t = st.t
    layout = _layout(State)
    cols = list(st.extra)

    def core_tree(data):
        return [(g_, [(n, a, b) for n, a, b in labels]) for g_, labels in data.labels]

    def py_tree(lgs):
        return [(g_, [(n, lab.start, lab.stop) for n, lab in lg.items()]) for g_, lg in lgs.items()]

    for data, expect in [
        (_rs.table_slice_time(st, layout, t[8], t[30], cols, True), st[t[8] : t[30]]),
        (_rs.table_iloc_rows(st, layout, np.array([3, 25]), cols, True), st.iloc[[3, 25]]),
        (_rs.table_at_times(st, layout, np.array([t[12], t[30]]), cols, True), st[np.array([t[12], t[30]])]),
        (_rs.table_interpolate(st, layout, np.array([t[12], t[30]]), cols, True), st.interpolate(np.array([t[12], t[30]]))),
        (_rs.table_splice([st[t[5] : t[40]], st[t[30] : t[80]]], layout, cols, True), State.splice([st[t[5] : t[40]], st[t[30] : t[80]]])),
    ]:
        assert core_tree(data) == py_tree(expect.labels)

    sub = _with_sublabels(st)
    data = _rs.table_slice_time(sub, layout, t[8], t[30], cols, True)
    assert core_tree(data) == py_tree(sub[t[8] : t[30]].labels)  # the same ranges, no sublabels


def test_labels_with_names_that_are_not_strings_are_not_read_by_the_core():
    """Scoring's reader takes label names as strings; the Table's label operations take any key
    (test_label_core.py)."""
    from flightdata.base.table.table import _layout

    st = make_state()
    odd = st.replace(labels=LabelGroups({"n": LabelGroup({1: Label(st.t[0], st.t[-1])})}))
    # the Table slices them without reading them in the core
    assert_same(odd[st.t[3] : st.t[40]], ref.getitem(odd, slice(st.t[3], st.t[40])))
    with pytest.raises(TypeError):
        _rs.table_slice_time(odd, _layout(State), st.t[3], st.t[40], [], True)


# ------------------------------------------------------------------------------ reading


def test_the_table_is_read_without_changing_it():
    st = make_state()
    before = (st.pos.data.copy(), st.time.data.copy(), {k: v.copy() for k, v in st.extra.items()})
    st[st.t[2] : st.t[9]]
    st.iloc[[1, 2]]
    st.interpolate(st.t[3] + 0.001)
    State.splice([st, st])
    assert_bits(st.pos.data, before[0])
    assert_bits(st.time.data, before[1])
    for k, v in before[2].items():
        assert_bits(st.extra[k], v)


def test_a_lazy_construct_that_is_not_computed_is_not_computed_by_slicing():
    st = make_partial_state()
    assert st._vel is None and st._rvel is None and st._acc is None
    sliced = st[st.t[4] : st.t[40]]
    assert sliced._vel is None and sliced._rvel is None and sliced._acc is None
    assert st._vel is None
    # computed on access from the sliced rows, as before
    assert len(sliced.vel) == len(sliced)
    for out in (st.iloc[3:9], st.interpolate(st.t[3] + 0.01), State.splice([st[st.t[2] : st.t[9]], st[st.t[7] : st.t[20]]])):
        assert out._vel is None


def test_arrays_that_are_not_c_ordered_float64_give_the_same_table():
    """float32, Fortran ordered and strided constructs and extra columns."""
    st = make_state()
    sli = slice(st.t[4], st.t[40] + 0.003)
    expect = ref.getitem(st, sli)
    fortran = st.replace(pos=g.Point(np.asfortranarray(st.pos.data)), extra=st.extra)
    assert not fortran.pos.data.flags.c_contiguous
    assert_same(fortran[sli], expect)
    # time as Time.from_t builds it (columns contiguous) and as the Rust kernels return it (rows)
    assert st.time.data.flags.f_contiguous
    rowwise = st.replace(time=g.Time(np.ascontiguousarray(st.time.data)), extra=st.extra)
    assert rowwise.time.data.flags.c_contiguous
    assert_same(rowwise[sli], expect)
    ints = st.replace(extra={**st.extra, "rate": np.round(st.extra["rate"] * 10).astype(np.int32)})
    got = ints[sli]
    assert got.extra["rate"].dtype == np.float64
    assert_same(got, ref.getitem(ints, sli))
    strided = st.replace(extra={**st.extra, "rate": np.repeat(st.extra["rate"], 2)[::2]})
    assert_same(strided[sli], ref.getitem(strided, sli))


def test_results_do_not_share_memory_with_the_table(tab):
    sli = tab[tab.t[5] : tab.t[20]]
    sources = {c.name: getattr(tab, c.raw_name) for c in tab._constructs if getattr(tab, c.raw_name) is not None}
    before = {n: v.data.copy() for n, v in sources.items()}
    for n in before:
        out = getattr(sli, n).data
        assert not np.shares_memory(out, sources[n].data)
        out[:] = 0
    for n, d in before.items():
        assert np.array_equal(sources[n].data, d)
    for k, v in tab.extra.items():
        assert not np.shares_memory(sli.extra[k], v)


def test_replace_keeps_splines_and_labels_of_a_sliced_state():
    sp = make_spline_state()
    new = sp[sp.t[5] : sp.t[40]]
    assert new.splines is sp.splines
    assert new.replace().splines is sp.splines
    assert_bits(new.pos.data, ref.getitem(sp, slice(sp.t[5], sp.t[40])).pos.data)


def test_results_are_c_ordered():
    st = make_state()
    for out in (st[st.t[4] : st.t[40] + 0.003], st.interpolate(np.array([st.t[3] + 0.001, st.t[9]])), st.iloc[[1, 2]]):
        for con in ("pos", "att", "vel", "rvel"):
            assert getattr(out, con).data.flags.c_contiguous, con


def test_wrong_shapes_are_value_errors():
    from flightdata.base.table.table import _TIME_ONLY

    class Bad:
        time = type("T", (), {"data": np.zeros((3, 3))})()
        extra = {}

    with pytest.raises(ValueError, match="time: expected 2 columns"):
        _rs.table_slice_time(Bad(), _TIME_ONLY, 0.0, 1.0)


def test_the_binding_refuses_what_it_cannot_take():
    from flightdata.base.table.table import _layout

    st = make_state()
    layout = _layout(State)
    with pytest.raises(_rs.Unsupported, match="interpolation"):
        _rs.table_interpolate(st, layout, np.array([st.t[0] - 1.0]))
    with pytest.raises(_rs.Unsupported):
        _rs.table_interpolate(st, layout, np.array([np.nan]))
    with pytest.raises(ValueError, match="empty selection"):
        _rs.table_iloc_rows(st, layout, np.array([], dtype=np.int64))
    with pytest.raises(KeyError):
        _rs.table_slice_time(st, layout, st.t[0], st.t[5], ["nope"])
    with pytest.raises(ValueError):
        _rs.TableLayout(["pos"], [])
    with pytest.raises(ValueError):
        _rs.TableLayout(["pos"], [7])
