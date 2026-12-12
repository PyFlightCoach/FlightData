"""flightdata-core's label model against the Python it replaced (FCScoreFuture
docs/plans/rust-engine.md, stage 1c part 2): `Label`, `LabelGroup` and `LabelGroups` slice, copy,
concat, to_iloc, to_t, set_boundaries, set_boundary and step_boundary run through `flightdata._rs`
(rust/py/src/labels.rs over rust/core/src/labels.rs) and give, bit for bit, what the Python gave
(kept as the reference in `numpy_reference.py`): the names and order of the labels, the starts and
stops, the sublabels, the numpy types of positions and times, and the exceptions.

Where the Rust differs on purpose it is tested as such: values that were Python floats or numpy
floats come back as Python floats (`to_iloc` and `to_t` give numpy scalars, as before).
`concat` still puts the Label objects of a label that is in one table in the result.
"""
import copy as _copy
import math

import numpy as np
import pytest
from flightdata.base.table import Label, LabelGroup, LabelGroups
from flightdata.base.table.table import Table  # noqa: F401  (imports the classes the way users do)

from . import numpy_reference as ref


def num(x):
    """A number as its type and bits: a float by its hex, a numpy integer by its value."""
    if isinstance(x, np.integer):
        return ("np.int", int(x))
    if isinstance(x, np.floating):
        return ("np.float", "nan" if math.isnan(x) else float(x).hex())
    if isinstance(x, bool):
        return ("bool", x)
    if isinstance(x, int):
        return ("int", x)
    return ("float", "nan" if math.isnan(x) else float(x).hex())


def values(x):
    """A number as its bits only (numpy and Python floats alike)."""
    return "nan" if math.isnan(x) else float(x).hex()


def tree(obj, typed=False):
    """A Label, LabelGroup or LabelGroups as nested tuples: class, keys in order, starts, stops
    (bits; typed: with their numpy type), sublabels."""
    n = num if typed else values
    if isinstance(obj, Label):
        return ("Label", n(obj.start), n(obj.stop), tree(obj.sublabels, typed))
    if isinstance(obj, LabelGroup):
        return ("LabelGroup", [(k, tree(v, typed)) for k, v in obj.labels.items()])
    assert isinstance(obj, LabelGroups), type(obj)
    return ("LabelGroups", [(k, tree(v, typed)) for k, v in obj.lgs.items()])


def same(new, expect, what="", typed=False):
    assert tree(new, typed) == tree(expect, typed), what
    assert type(new) is type(expect)


def outcome(new, expect, what="", typed=False):
    """new() and expect() give the same labels, or raise the same exception type (and message)."""
    try:
        want = expect()
    except Exception as e:
        with pytest.raises(type(e)) as got:
            new()
        assert type(got.value) is type(e), what
        return None
    got = new()
    same(got, want, what, typed)
    return got


def objects(obj, seen=None):
    """The ids of every Label, LabelGroup, LabelGroups in the tree."""
    seen = set() if seen is None else seen
    seen.add(id(obj))
    if isinstance(obj, Label):
        objects(obj.sublabels, seen)
    elif isinstance(obj, LabelGroup):
        for v in obj.labels.values():
            objects(v, seen)
    else:
        for v in obj.lgs.values():
            objects(v, seen)
    return seen


# ------------------------------------------------------------------------------ the labels


def make_times(rng, n=200, duplicates=False):
    t = np.cumsum(rng.uniform(0.02, 0.06, n)) + 0.5
    if duplicates:
        t[10:13] = t[10]
        t[40:42] = t[40]
        t = np.sort(t)
    return t


def tessellation(t, names, rng, sub=False, on_samples=True):
    """Labels covering t from the first sample to the last: boundaries at samples or between."""
    n = len(t)
    cuts = np.sort(rng.choice(np.arange(1, n - 1), len(names) - 1, replace=False))
    bounds = [t[0]] + [t[c] if on_samples else t[c] + 0.37 * (t[c + 1] - t[c]) for c in cuts] + [t[-1]]
    out = {}
    for name, a, b in zip(names, bounds[:-1], bounds[1:]):
        subs = None
        if sub:
            mid = a + 0.5 * (b - a)
            inner = LabelGroups(
                {
                    "leg": LabelGroup({"x": Label(a, mid), "y": Label(mid, b, LabelGroups({"d": LabelGroup({"z": Label(a, b)})}))}),
                    "empty": LabelGroup({}),
                }
            )
            subs = inner
        out[name] = Label(a, b, subs) if subs is not None else Label(a, b)
    return LabelGroup(out)


def label_groups(t, rng, sub=True, on_samples=True):
    return LabelGroups(
        {
            "element": tessellation(t, [f"e{i}" for i in range(7)], rng, sub, on_samples),
            "manoeuvre": tessellation(t, ["m0", "m1", "m2"], rng, sub, on_samples),
            "lone": LabelGroup({"only": Label(t[50], t[60])}),
            "none": LabelGroup({}),
        }
    )


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(20261212)


@pytest.fixture(scope="module")
def t(rng):
    return make_times(rng)


def ranges(t):
    """Slice ranges: inside, whole, across labels, at label ends, outside, reversed, one point."""
    return [
        (t[8], t[30]), (t[0], t[-1]), (t[12] + 0.001, t[25] + 0.002), (t[60], t[80]), (t[50], t[60]),
        (t[50] - 1e-9, t[60] + 1e-9), (t[10], t[10]), (t[30], t[8]), (-5.0, 0.0), (t[-1] + 1, t[-1] + 2),
        (-np.inf, np.inf), (t[3], np.inf), (-np.inf, t[3]), (0.0, 1e9),
    ]


# ------------------------------------------------------------------------------ slice, copy


@pytest.mark.parametrize("on_samples", [True, False])
@pytest.mark.parametrize("sub", [True, False])
def test_slice_of_labels_groups_and_label_groups(rng, t, sub, on_samples):
    lgs = label_groups(t, rng, sub, on_samples)
    for lo, hi in ranges(t):
        same(lgs.slice(lo, hi), ref.groups_slice(lgs, lo, hi), (lo, hi))
        for k, lg in lgs.items():
            same(lg.slice(lo, hi), ref.group_slice(lg, lo, hi), (k, lo, hi))
            for name, lab in lg.items():
                same(lab.slice(lo, hi), ref.label_slice(lab, lo, hi), (k, name, lo, hi))


def test_slice_gives_new_objects_and_leaves_its_input_alone(rng, t):
    lgs = label_groups(t, rng)
    before = tree(lgs)
    out = lgs.slice(t[0], t[-1])
    assert not (objects(out) & objects(lgs))
    assert tree(lgs) == before
    out.element["e0"].start = -1.0
    assert tree(lgs) == before


def test_slice_with_nan_and_signed_zero_bounds_as_python_max_and_min(rng, t):
    lgs = LabelGroups({"g": LabelGroup({"a": Label(0.0, 1.0), "b": Label(1.0, 2.0), "c": Label(-0.0, np.nan)})})
    for lo, hi in [(np.nan, 1.5), (0.5, np.nan), (-0.0, 0.0), (0.0, -0.0), (np.nan, np.nan)]:
        same(lgs.slice(lo, hi), ref.groups_slice(lgs, lo, hi), (lo, hi))
        for lab in lgs.g.values():
            same(lab.slice(lo, hi), ref.label_slice(lab, lo, hi), (lo, hi))


def test_copy_is_equal_and_shares_nothing(rng, t):
    lgs = label_groups(t, rng)
    for new, expect in [(lgs.copy(), ref.groups_copy(lgs))] + [
        (lg.copy(), ref.group_copy(lg)) for lg in lgs.values()
    ] + [(lab.copy(), ref.label_copy(lab)) for lab in lgs.element.values()]:
        same(new, expect)
    out = lgs.copy()
    assert not (objects(out) & objects(lgs))


def test_label_types_and_keys_other_than_strings_keep_working(rng, t):
    keys = {1: Label(t[0], t[10]), (2, "x"): Label(t[10], t[30]), np.str_("np"): Label(t[30], t[40]), 2.5: Label(t[40], t[-1])}
    lgs = LabelGroups({0: LabelGroup(keys), "s": LabelGroup({"a": Label(np.float64(t[1]), np.int64(3), LabelGroups({1: LabelGroup({1: Label(1, 2)})}))})})
    for lo, hi in [(t[5], t[35]), (t[0], t[-1]), (-1.0, 1.0)]:
        same(lgs.slice(lo, hi), ref.groups_slice(lgs, lo, hi))
    same(lgs.copy(), ref.groups_copy(lgs))
    same(LabelGroups.concat(lgs, lgs.slice(t[5], t[35])), ref.groups_concat(lgs, lgs.slice(t[5], t[35])))
    assert list(lgs.slice(t[5], t[35])[0].keys()) == [1, (2, "x"), np.str_("np")]
    same(lgs[0].to_iloc(t), ref.group_to_iloc(lgs[0], t), typed=True)


# ------------------------------------------------------------------------------ concat


def test_concat_of_label_groups(rng, t):
    a = label_groups(t, rng)
    b = label_groups(t, rng, on_samples=False)
    parts = [a.slice(t[0], t[100]), b.slice(t[60], t[-1]), a.slice(t[90], t[150])]
    for sets in [parts, parts[:1], [], parts[1:], [parts[0], LabelGroups({"new": LabelGroup({"n": Label(1.0, 2.0)})})]]:
        same(LabelGroups.concat(*sets), ref.groups_concat(*sets))
    groups = [p.element for p in parts]
    same(LabelGroup.concat(*groups), ref.group_concat(*groups))
    same(LabelGroup.concat(), ref.group_concat())


def test_concat_keeps_the_sublabels_of_a_label_in_one_table_and_drops_them_from_a_widened_one(rng, t):
    a = LabelGroups({"g": LabelGroup({"one": Label(0.0, 1.0, LabelGroups({"s": LabelGroup({"x": Label(0.0, 1.0)})})), "two": Label(1.0, 2.0)})})
    b = LabelGroups({"g": LabelGroup({"two": Label(1.5, 3.0, LabelGroups({"s": LabelGroup({"y": Label(2.0, 3.0)})})), "three": Label(3.0, 4.0, LabelGroups({"s": LabelGroup({"z": Label(3.0, 4.0)})}))})})
    out = LabelGroups.concat(a, b)
    assert list(out.g.keys()) == ["one", "two", "three"]
    assert list(out.g.one.sublabels.s.keys()) == ["x"]
    assert out.g.two.sublabels.lgs == {} and (out.g.two.start, out.g.two.stop) == (1.0, 3.0)
    assert list(out.g.three.sublabels.s.keys()) == ["z"]
    same(out, ref.groups_concat(a, b))


def test_concat_puts_the_label_objects_of_a_label_in_one_table_in_the_result_as_it_did(rng, t):
    a = label_groups(t, rng)
    b = label_groups(t, rng, on_samples=False)
    parts = [a.slice(t[0], t[100]), b.slice(t[60], t[-1])]
    out = LabelGroups.concat(*parts)
    expect = ref.groups_concat(*parts)
    same(out, expect)
    # the same objects the reference puts there, and new ones where it widens
    def identities(lgs):
        return {
            (g, k): [id(lab) for lab in [parts[0][g].labels.get(k), parts[1][g].labels.get(k)] if lab is not None and id(lab) in {id(l) for l in lgs[g].labels.values()}]
            for g in lgs.lgs
            for k in lgs[g].labels
        }

    assert identities(out) == identities(expect)
    assert out.element.e0 is parts[0].element.e0 and out.lone.only is parts[0].lone.only
    assert out.element is not parts[0].element and out is not parts[0]
    single = LabelGroup.concat(a.element)
    assert single is not a.element and all(single[k] is a.element[k] for k in a.element.keys())
    # with a range (what Table.splice does) the labels are new
    sliced = _rs_concat(parts, (t[10], t[90]))
    same(sliced, ref.groups_slice(ref.groups_concat(*parts), t[10], t[90]))
    assert not (objects(sliced) & objects(a))


def _rs_concat(parts, span):
    from flightdata import _rs

    return _rs.labels_concat(parts, span)


# ------------------------------------------------------------------------------ to_iloc, to_t


def time_arrays(rng):
    t = make_times(rng, 60)
    return {
        "increasing": t,
        "duplicates": make_times(rng, 60, duplicates=True),
        "int": np.arange(0, 60, dtype=np.int64),
        "decreasing": t[::-1].copy(),
        "constant": np.full(10, 1.5),
        "one": np.array([2.0]),
        "empty": np.array([]),
        "nan": np.where(np.arange(60) == 30, np.nan, t),
        "unsorted": rng.permutation(t),
        "strided": np.column_stack([t, np.ones(60)])[:, 0],
    }


def probe_labels(arr):
    arr = np.asarray(arr, dtype=float) if len(arr) else np.array([0.0, 1.0])
    lo, hi = np.nanmin(arr) if arr.size and not np.all(np.isnan(arr)) else 0.0, np.nanmax(arr) if arr.size and not np.all(np.isnan(arr)) else 1.0
    mid = 0.5 * (lo + hi)
    pts = [lo, hi, mid, lo + 0.31 * (hi - lo), lo - 1.0, hi + 1.0, np.nan, float(arr[min(3, len(arr) - 1)]), float(arr[min(3, len(arr) - 1)]) + 1e-7]
    return [Label(a, b) for a in pts for b in pts]


@pytest.mark.parametrize("kind", list(time_arrays(np.random.default_rng(1))))
def test_to_iloc_and_to_t_of_a_label(kind):
    arr = time_arrays(np.random.default_rng(1))[kind]
    for lab in probe_labels(arr):
        outcome(lambda: lab.to_iloc(arr), lambda: ref.label_to_iloc(lab, arr), (kind, lab.start, lab.stop), typed=True)
        outcome(lambda: lab.to_t(arr), lambda: ref.label_to_t(lab, arr), (kind, lab.start, lab.stop), typed=True)
    for lo in [-1.0, -0.5, 0.0, 0.25, 1.0, 2.5, 7.0, 40.0, 59.0, 59.5, 60.0, 100.0, np.nan, -70.0, np.inf]:
        lab = Label(lo, lo + 3.0)
        outcome(lambda: lab.to_t(arr), lambda: ref.label_to_t(lab, arr), (kind, lo), typed=True)


@pytest.mark.parametrize("kind", ["increasing", "duplicates", "decreasing", "unsorted", "int"])
def test_to_iloc_and_to_t_of_a_group(kind):
    arr = time_arrays(np.random.default_rng(1))[kind]
    on = np.asarray(arr, dtype=float)
    lg = LabelGroup(
        {
            k: Label(on[min(len(on) - 1, int(i * 9))], on[min(len(on) - 1, int(i * 9 + 5))], LabelGroups({"s": LabelGroup({"x": Label(1.0, 2.0)})}))
            for i, k in enumerate(["a", "b", "c"])
        }
    )
    outcome(lambda: lg.to_iloc(arr), lambda: ref.group_to_iloc(lg, arr), kind, typed=True)  # bare labels
    outcome(lambda: lg.to_iloc(arr).to_t(arr), lambda: ref.group_to_t(ref.group_to_iloc(lg, arr), arr), kind, typed=True)
    between = LabelGroup({"a": Label(on[3] + 0.5 * (on[4] - on[3]), on[9] + 0.25 * (on[10] - on[9]))})
    outcome(lambda: between.to_iloc(arr), lambda: ref.group_to_iloc(between, arr), kind, typed=True)


def test_to_iloc_numpy_types_exact_samples_are_integers_and_the_stop_is_the_last_equal_sample():
    arr = np.array([0.0, 1.0, 1.0, 1.0, 2.0, 3.0])
    out = Label(1.0, 1.0).to_iloc(arr)
    assert (out.start, out.stop) == (1, 3)
    assert isinstance(out.start, np.int64) and isinstance(out.stop, np.int64)
    out = Label(1.5, 2.5).to_iloc(arr)
    assert isinstance(out.start, np.float64) and (out.start, out.stop) == (3.5, 4.5)
    same(Label(1.0, 1.0).to_iloc(arr), ref.label_to_iloc(Label(1.0, 1.0), arr), typed=True)


def test_the_direction_of_an_array_is_the_sign_of_the_mean_of_its_differences():
    """np.sign(np.diff(arr).mean()) decides which samples a value falls between: pairwise sums."""
    rng = np.random.default_rng(7)
    for n in [2, 3, 7, 8, 9, 31, 64, 127, 128, 129, 300, 1000]:
        for scale in [1.0, 1e-9, 1e9]:
            arr = np.cumsum(rng.normal(size=n)) * scale
            for v in rng.choice(arr, 4).tolist() + [float(np.mean(arr)), float(arr.min()), float(arr.max())]:
                lab = Label(v, v)
                outcome(lambda: lab.to_iloc(arr), lambda: ref.label_to_iloc(lab, arr), (n, scale), typed=True)


def test_to_t_beyond_the_rows_is_a_value_error_and_negative_positions_count_from_the_end():
    arr = np.linspace(0, 5, 11)
    for pos in [-11.0, -10.5, -1.0, -0.5, 0.0, 9.5, 10.0, 10.5, 11.0, -12.0]:
        lab = Label(pos, pos)
        outcome(lambda: lab.to_t(arr), lambda: ref.label_to_t(lab, arr), pos, typed=True)


# ------------------------------------------------------------------------------ boundaries


def boundary_group(t, rng, on_samples=True):
    return tessellation(t, ["a", "b", "c", "d", "e"], rng, sub=True, on_samples=on_samples)


def test_set_boundaries_of_a_group(rng, t):
    lg = boundary_group(t, rng)
    n = len(lg)
    stops = lg.boundaries
    for new_stops in [
        stops, stops + 0.01, stops[:2], stops[:3], stops[:0], list(stops), tuple(stops), np.append(stops, 99.0),
        stops[: n - 1], stops.astype(np.float32), np.arange(n) * 1.0, [1, 2, 3, 4, 5], np.array([1, 2, 3, 4, 5]),
    ]:
        outcome(lambda: lg.set_boundaries(new_stops), lambda: ref.group_set_boundaries(lg, new_stops), str(new_stops))
    out = lg.set_boundaries(stops)
    assert all(not lab.sublabels.lgs for lab in out.values())  # sublabels are not carried
    outcome(lambda: LabelGroup({}).set_boundaries([1.0]), lambda: ref.group_set_boundaries(LabelGroup({}), [1.0]))
    same(lg.set_boundaries(stops[:4]), ref.group_set_boundaries(lg, stops[:4]))


@pytest.mark.parametrize("on_samples", [True, False])
def test_set_boundary_moves_a_boundary_or_refuses(rng, t, on_samples):
    lg = boundary_group(t, rng, on_samples)
    names = list(lg.keys())
    for key in names + [0, 1, 2, 3, 4, -1, -2, -5, -6, 5, 7, "missing", np.int64(1)]:
        i = names.index(key) if key in names else key
        lo = lg[i].start if isinstance(i, (int, np.integer)) and -5 <= i < 5 else t[0]
        hi = lg[i + 1].stop if isinstance(i, (int, np.integer)) and -5 <= i < 4 else t[-1]
        for value in [lo, hi, 0.5 * (lo + hi), lo + 1e-12, hi - 1e-12, t[len(t) // 2], t[len(t) // 2] + 1e-3, lo - 1.0, hi + 1.0, np.nan, np.float64(0.5 * (lo + hi))]:
            for min_duration in [0, 0.0, 0.05, 1, 3, 1e9, -1]:
                outcome(
                    lambda: lg.set_boundary(key, value, min_duration),
                    lambda: ref.group_set_boundary(lg, key, value, min_duration),
                    (key, value, min_duration),
                )


def test_a_refused_boundary_move_says_so_as_it_did(rng, t):
    lg = boundary_group(t, rng)
    with pytest.raises(ValueError, match="Cannot set boundary to 1000.0 for label b"):
        lg.set_boundary("b", 1000.0)
    with pytest.raises(ValueError, match="'x' is not in list"):
        lg.set_boundary("x", 1.0)
    with pytest.raises(IndexError):
        lg.set_boundary(4, lg.e.start + 0.01)  # the last label has no next
    with pytest.raises(IndexError):
        lg.set_boundary(4, 1000.0)
    with pytest.raises(ValueError):
        lg.set_boundary(3, 1000.0)
    with pytest.raises(ValueError, match="Cannot step boundary for label b"):
        lg.step_boundary("b", 10000, t, 3)


def test_set_boundary_of_label_groups_leaves_the_other_groups_as_they_were(rng, t):
    lgs = label_groups(t, rng)
    value = 0.5 * (lgs.element.e1.start + lgs.element.e1.stop)
    new = lgs.set_boundary("element", "e0", value, 0)
    expect = ref.groups_set_boundary(lgs, "element", "e0", value, 0)
    same(new, expect)
    assert new.manoeuvre is lgs.manoeuvre and new.lone is lgs.lone  # not copies
    same(lgs.set_boundary("nowhere", "e0", value, 0), ref.groups_set_boundary(lgs, "nowhere", "e0", value, 0))
    same(
        lgs.set_boundaries("element", lgs.element.boundaries + 0.001),
        ref.groups_set_boundaries(lgs, "element", lgs.element.boundaries + 0.001),
    )


@pytest.mark.parametrize("kind", ["increasing", "duplicates"])
def test_step_boundary(rng, kind):
    arr = make_times(np.random.default_rng(3), 300, kind == "duplicates")
    lg = tessellation(arr, ["a", "b", "c", "d", "e"], rng, sub=True, on_samples=True)
    for key in ["a", "b", "c", "e", 0, 1, 3, 4, -1, "missing"]:
        for steps in [0, 1, -1, 5, -5, 40, -40, 400, -400, 2.5, np.int64(3)]:
            for min_len in [0, 2, 3, 20]:
                outcome(
                    lambda: lg.step_boundary(key, steps, arr, min_len),
                    lambda: ref.group_step_boundary(lg, key, steps, arr, min_len),
                    (kind, key, steps, min_len),
                    typed=True,
                )
    lgs = LabelGroups({"element": lg, "other": lg.copy()})
    outcome(
        lambda: lgs.step_boundary("element", "b", 4, arr, 3),
        lambda: ref.groups_step_boundary(lgs, "element", "b", 4, arr, 3),
        typed=True,
    )
    # off the samples, and a group that starts and ends between rows
    lg2 = tessellation(arr, ["a", "b", "c"], rng, sub=False, on_samples=False)
    for steps in [0, 3, -3]:
        outcome(lambda: lg2.step_boundary("a", steps, arr, 2), lambda: ref.group_step_boundary(lg2, "a", steps, arr, 2), typed=True)


# ------------------------------------------------------------------------------ the tables


def test_table_set_boundary_and_step_label_and_set_boundaries(rng):
    from flightdata import State

    from .test_table_core import make_state

    st = make_state()
    lg = st.labels.element
    names = list(lg.keys())
    for name in names[:-1]:
        value = 0.5 * (lg[name].start + lg[name].stop) + 0.003
        got = st.set_boundary("element", name, value, 0)
        expect = st.replace(labels=ref.groups_set_boundary(st.labels, "element", name, value, 0))
        same(got.labels, expect.labels)
    same(st.set_boundaries("element", lg.boundaries).labels, ref.groups_set_boundaries(st.labels, "element", lg.boundaries))
    got = st.step_label("element", names[1], 2, 3)
    expect = st.replace(labels=ref.groups_step_boundary(st.labels, "element", names[1], 2, st.t, 3))
    same(got.labels, expect.labels, typed=True)
    assert isinstance(got, State)
