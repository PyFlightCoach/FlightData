"""The numpy implementation of Table's time slices, interpolation, splice and iloc, as it was
before stage 1c of docs/plans/rust-engine.md moved them to flightdata-core, kept as the
reference the tests compare the Rust against bit for bit (rule 6: numpy code stays only here).

It works on any `flightdata` table (Table, State, Environment, ...) from outside: each function
takes the table, builds its results with the table's own constructor and geometry's own
interpolators, and never calls `flightdata._rs`.
"""
from __future__ import annotations

from numbers import Number

import geometry as g
import numpy as np
from flightdata.base.table import LabelGroups
from flightdata.base.table.table import default_interpolators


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
            labels=tab.labels.copy(),
            **tab._extra_kwargs(_extra(tab, t)),
        )
    return tab.__class__(
        *[
            _interpolator(tab, con.name)(t) if getattr(tab, con.raw_name) is not None else None
            for con in tab._constructs
        ],
        labels=tab.labels.copy(),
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
                labels=LabelGroups(tab.labels.slice(np.min(sli), np.max(sli)).lgs),
            )

    if isinstance(sli, Number | np.ndarray | list):
        sli = np.array(sli)
        sli = np.where(sli < 0, len(tab) + sli, sli)
        return interpolate(tab, sli).label(tab.labels.slice(np.min(sli), np.max(sli)))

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
    labels = LabelGroups.concat(*[st.labels for st in sts]).slice(
        data[start, 0], data[stop - 1, 0] + data[stop - 1, 1]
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
        labels=tab.labels.slice(tab.t[start], tab.t[stop - 1] + tab.dt[stop - 1]),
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
