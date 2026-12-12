"""The numpy implementation of Table's time slices, interpolation, splice and iloc, and the Python
implementation of the label operations (Label, LabelGroup and LabelGroups: slice, concat, copy,
to_iloc, to_t, set_boundaries, set_boundary, step_boundary), as they were before stage 1c of
docs/plans/rust-engine.md moved them to flightdata-core, kept as the reference the tests compare
the Rust against bit for bit (rule 6: the Python code stays only here).

It works on any `flightdata` table (Table, State, Environment, ...) from outside: each function
takes the table, builds its results with the table's own constructor and geometry's own
interpolators, and never calls `flightdata._rs`.
"""
from __future__ import annotations

from numbers import Number

import geometry as g
import numpy as np
from flightdata.base.table import Label, LabelGroup, LabelGroups
from flightdata.base.table.table import default_interpolators
from geometry.utils import get_index, get_value

# ------------------------------------------------------------------------------ labels
#
# The label methods exactly as they were, as functions of the label objects (the objects and
# their other methods, `boundaries`, `keys`, `__getitem__`, are the package's own).


def label_slice(self: Label, tstart, tstop) -> Label:
    return Label(
        max(self.start, tstart),
        min(self.stop, tstop),
        groups_slice(self.sublabels, tstart, tstop) if self.sublabels.lgs else LabelGroups({}),
    )


def label_to_iloc(self: Label, t) -> Label:
    return Label(get_index(t, self.start), get_index(t, self.stop, direction="backward"))


def label_to_t(self: Label, t) -> Label:
    return Label(get_value(t, self.start), get_value(t, self.stop))


def label_copy(self: Label) -> Label:
    return Label(self.start, self.stop, groups_copy(self.sublabels))


def group_slice(self: LabelGroup, tstart, tstop) -> LabelGroup:
    out = {}
    for k, v in self.labels.items():
        if v.start <= tstop and v.stop > tstart:
            sliced = label_slice(v, tstart, tstop)
            if sliced.start < sliced.stop:
                out[k] = sliced
    return LabelGroup(out)


def group_copy(self: LabelGroup) -> LabelGroup:
    return LabelGroup({k: label_copy(v) for k, v in self.labels.items()})


def group_concat(*args) -> LabelGroup:
    new_labels = {}
    for lg in args:
        for k, v in lg.items():
            if k in new_labels:
                new_labels[k] = Label(
                    min(new_labels[k].start, v.start),
                    max(new_labels[k].stop, v.stop),
                )
            else:
                new_labels[k] = v
    return LabelGroup(new_labels)


def group_to_iloc(self: LabelGroup, t) -> LabelGroup:
    return LabelGroup({k: label_to_iloc(v, t) for k, v in self.labels.items()})


def group_to_t(self: LabelGroup, t) -> LabelGroup:
    return LabelGroup({k: label_to_t(v, t) for k, v in self.labels.items()})


def group_set_boundaries(self: LabelGroup, stops) -> LabelGroup:
    newlabels = {}
    for i, (k, v) in enumerate(self.items()):
        start = stops[i - 1] if i > 0 else v.start
        stop = stops[i] if i < len(stops) else v.stop
        newlabels[k] = Label(start, stop)
    return LabelGroup(newlabels)


def group_set_boundary(self: LabelGroup, key, value, min_duration=0) -> LabelGroup:
    index = list(self.keys()).index(key) if isinstance(key, str) else key
    if (
        index <= len(self) - 1 - min_duration
        and self[index].start + min_duration < value
        and self[index + 1].stop - min_duration >= value
    ):
        boundaries = self.boundaries
        boundaries[index] = value
        return group_set_boundaries(self, boundaries)
    else:
        raise ValueError(f"Cannot set boundary to {value} for label {key}")


def group_step_boundary(self: LabelGroup, key, steps, t, min_len) -> LabelGroup:
    from itertools import pairwise

    ilg = group_to_iloc(self, t)
    iboundaries = np.concatenate([np.array([0]), ilg.boundaries])
    lengths = [b1 - b0 for b0, b1 in pairwise(iboundaries)]
    index = list(self.keys()).index(key) if isinstance(key, str) else key

    if (
        lengths[index] + steps + 1 >= min_len
        and lengths[index + 1] - steps + 1 >= min_len
    ):
        ilg[index].stop = ilg[index].stop + steps
        if index < len(ilg) - 1:
            ilg[index + 1].start = ilg[index + 1].start + steps
        return group_to_t(ilg, t)
    else:
        raise ValueError(f"Cannot step boundary for label {key}")


def groups_slice(self: LabelGroups, tstart, tstop) -> LabelGroups:
    return LabelGroups({k: group_slice(v, tstart, tstop) for k, v in self.lgs.items()})


def groups_copy(self: LabelGroups) -> LabelGroups:
    return LabelGroups({k: group_copy(v) for k, v in self.items()})


def groups_concat(*args) -> LabelGroups:
    newlgs = {}
    for lgs in args:
        for k, v in lgs.items():
            if k not in newlgs:
                newlgs[k] = []
            newlgs[k].append(v)
    return LabelGroups({k: group_concat(*v) for k, v in newlgs.items()})


def groups_set_boundary(self: LabelGroups, group, key, new_t, min_duration) -> LabelGroups:
    return LabelGroups(
        {k: group_set_boundary(v, key, new_t, min_duration) if k == group else v for k, v in self.items()}
    )


def groups_set_boundaries(self: LabelGroups, group, boundaries) -> LabelGroups:
    return LabelGroups(
        {k: group_set_boundaries(v, boundaries) if k == group else v for k, v in self.items()}
    )


def groups_step_boundary(self: LabelGroups, group, key, steps, t, min_len) -> LabelGroups:
    return LabelGroups(
        {k: group_step_boundary(v, key, steps, t, min_len) if k == group else v for k, v in self.items()}
    )


# ------------------------------------------------------------------------------ tables


def _interpolator(tab, con: str):
    geom = getattr(tab, con)
    return geom.interpolate(tab.t, default_interpolators[geom.__class__.__name__])


def _interp_column(ts, values, t):
    t = np.atleast_1d(np.asarray(t, dtype=float))
    if values.ndim == 1:
        return np.interp(t, ts, values)
    return np.column_stack([np.interp(t, ts, values[:, i]) for i in range(values.shape[1])])


def _extra(tab, t):
    return {k: _interp_column(tab.t, v, t) for k, v in tab.extra.items()}


def interpolate(tab, t):
    """Table.interpolate: every construct by geometry's interpolator."""
    splines = getattr(tab, "splines", None)
    if splines is not None:
        return tab.__class__(
            _interpolator(tab, "time")(t),
            splines=splines,
            labels=groups_copy(tab.labels),
            **tab._extra_kwargs(_extra(tab, t)),
        )
    return tab.__class__(
        *[
            _interpolator(tab, con.name)(t) if getattr(tab, con.raw_name) is not None else None
            for con in tab._constructs
        ],
        labels=groups_copy(tab.labels),
        **tab._extra_kwargs(_extra(tab, t)),
    )


def _slice_t(tab, sli: slice):
    start = sli.start if sli.start is not None else tab.t[0]
    istart = np.searchsorted(tab.t, start, "left")
    stop = sli.stop if sli.stop is not None else tab.t[-1]
    istop = np.searchsorted(tab.t, stop, "right") - 1

    times = []
    head = start >= tab.t[0] and start <= tab.t[-1] and tab.t[istart] != start
    if head:
        times.append(_interpolator(tab, "time")(start))
    times.append(tab.time[istart : istop + 1])
    tail = stop >= tab.t[0] and stop <= tab.t[-1] and tab.t[istop] != stop
    if tail:
        times.append(_interpolator(tab, "time")(stop))
    return g.Time.concatenate(times).t, istart, istop, head, tail


def _row_slice(tab, t, istart, istop, head, tail, labels):
    constructs = []
    for con in tab._constructs:
        raw = getattr(tab, con.raw_name)
        if raw is None:
            constructs.append(None)
        elif con.name == "time":
            constructs.append(_interpolator(tab, "time")(t))
        elif head and tail:
            ends = _interpolator(tab, con.name)(t[[0, -1]])
            body = con.type(raw.data[istart : istop + 1].copy())
            constructs.append(con.type.concatenate([ends[:1], body, ends[1:]]))
        else:
            parts = []
            if head:
                parts.append(_interpolator(tab, con.name)(t[:1]))
            parts.append(con.type(raw.data[istart : istop + 1].copy()))
            if tail:
                parts.append(_interpolator(tab, con.name)(t[-1:]))
            constructs.append(parts[0] if len(parts) == 1 else con.type.concatenate(parts))
    extra = {}
    for name, values in tab.extra.items():
        parts = []
        if head:
            parts.append(_interp_column(tab.t, values, t[:1]))
        parts.append(values[istart : istop + 1].copy())
        if tail:
            parts.append(_interp_column(tab.t, values, t[-1:]))
        extra[name] = np.concatenate(parts)
    return tab.__class__(*constructs, labels=labels, **tab._extra_kwargs(extra))


def getitem(tab, sli):
    """Table.__getitem__ for a time slice, an array of times or a number."""
    if isinstance(sli, Number) and (sli == 0 or sli == -1):
        return iloc(tab, sli)

    splines = getattr(tab, "splines", None)
    if isinstance(sli, slice):
        sli, istart, istop, head, tail = _slice_t(tab, sli)
        if 0 <= istart <= istop < len(tab) and splines is None and sli[0] >= 0:
            return _row_slice(
                tab, sli, istart, istop, head, tail,
                labels=LabelGroups(groups_slice(tab.labels, np.min(sli), np.max(sli)).lgs),
            )

    if isinstance(sli, Number | np.ndarray | list):
        sli = np.array(sli)
        sli = np.where(sli < 0, len(tab) + sli, sli)
        return interpolate(tab, sli).label(groups_slice(tab.labels, np.min(sli), np.max(sli)))

    raise TypeError(f"Expected Number, slice or array, got {type(sli).__name__}")


def slice_time(tab, sli: slice) -> g.Time:
    return getitem(tab, sli).time


def splice(Cls, sts):
    """Table.splice in numpy (State.splice's non-spline branch is Table.splice)."""
    from flightdata.base.table.table import TableError, _common_extra

    data = np.vstack([st.to_numpy(False) for st in sts])
    order = data[:, 0].argsort()
    data = data[order, :]
    _, rows = np.unique(data[:, 0], return_index=True)
    start, stop = np.min(rows), np.max(rows) + 1
    labels = groups_slice(
        groups_concat(*[st.labels for st in sts]), data[start, 0], data[stop - 1, 0] + data[stop - 1, 1]
    )
    extra = {
        k: np.concatenate([st.extra[k] for st in sts])[order][rows] for k in _common_extra(sts)
    }

    _col = 0
    _cons = []
    for con in Cls._constructs:
        _data = data[:, _col : _col + len(con.cols)]
        if np.any(np.isnan(_data)):
            if not con.lazy:
                raise TableError(f"Construct {con.name} is not lazy but has NaN values in the data")
            _cons.append(None)
        else:
            _cons.append(con.type(_data[rows, :]))
        _col += len(con.cols)

    return Cls(*_cons, labels=labels, **({"extra": extra} if extra else {})).recalculate_dt()


def _int_items(tab, sli):
    if isinstance(sli, slice):
        sli = slice(sli.start, sli.stop + 1 if sli.stop else None)
        start = sli.start if sli.start is not None else 0
        stop = sli.stop if sli.stop is not None else len(tab)
    elif isinstance(sli, (list, np.ndarray)):
        sli = np.array(sli).astype(int)
        start = np.min(sli)
        stop = np.max(sli) + 1
    else:
        sli = int(sli)
        start = sli
        stop = sli + 1

    return tab.replace(
        **{
            con.name: getattr(tab, con.raw_name)[sli] if getattr(tab, con.raw_name) is not None else None
            for con in tab._constructs
        },
        labels=groups_slice(tab.labels, tab.t[start], tab.t[stop - 1] + tab.dt[stop - 1]),
        **tab._extra_kwargs(
            {k: v[sli : sli + 1] if isinstance(sli, int) else v[sli] for k, v in tab.extra.items()}
        ),
    )


def iloc(tab, sli):
    """Table.iloc[sli]."""
    if isinstance(sli, Number | np.ndarray | list):
        if np.all(np.array(sli).astype(int) == np.array(sli)):
            return _int_items(tab, sli)
        return getitem(tab, tab.time.get_value(np.array(sli)))
    elif isinstance(sli, slice):
        assert sli.step is None, "Slicing with step is not supported"
        if (sli.start is None or int(sli.start) == sli.start) and (
            sli.stop is None or int(sli.stop) == sli.stop
        ):
            return _int_items(tab, sli)
        return getitem(
            tab,
            slice(
                tab.time.get_value(sli.start) if sli.start is not None else None,
                tab.time.get_value(sli.stop) if sli.stop is not None else None,
                None,
            ),
        )
    return getitem(tab, sli)
