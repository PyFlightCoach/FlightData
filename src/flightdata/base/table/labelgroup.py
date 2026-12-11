from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import pairwise
from numbers import Number
from typing import Annotated, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from geometry import Time

from .label import Label


@dataclass
class LabelGroup:
    """Contains a dict of labels
    They should be tesselated, so the stop of one label is the start of the next
    """

    labels: dict[str, Label] = field(default_factory=dict)

    def __eq__(self, other: LabelGroup):
        return all(v == other[k] for k, v in self.labels.items())

    def __dict__(self):
        return self.labels

    def __iter__(self):
        return self.values()

    def __contains__(self, key: str):
        return key in self.labels

    def items(self):
        return self.labels.items()

    def values(self):
        return self.labels.values()

    def keys(self):
        return self.labels.keys()

    def update(self, fun: Callable[[Label], Label]):
        return LabelGroup({k: fun(v) for k, v in self.labels.items()})

    def __repr__(self):
        return f"LabelGroup({','.join([str(l) for l in self.keys()])})"

    def filter(self, fun: Callable[[Label], bool]):
        return LabelGroup({k: v for k, v in self.labels.items() if fun(v)})

    def __len__(self):
        return len(self.labels)

    def __getattr__(self, name):
        return self.labels[name]

    def __getitem__(self, name: str | int):
        if isinstance(name, str):
            return self.labels[name]
        elif isinstance(name, Number):
            return list(self.labels.values())[int(name)]
        elif isinstance(name, slice):
            start = self.labels[0] if name.start is None else self.labels[name.start]
            stop = self.labels[-1] if name.stop is None else self.labels[name.stop]
            return [start, stop]
        else:
            raise IndexError(
                f"Can only index labelgroup with int or str, got {name.__class__.__name__}"
            )

    def copy(self):
        return LabelGroup({k: v.copy() for k, v in self.labels.items()})

    @property
    def empty(self):
        return len(self) == 0

    @staticmethod
    def read_array(t: npt.NDArray, labels: npt.NDArray):
        if len(labels.shape) > 1:
            raise ValueError("Label data must be 1D")
        if len(labels) == len(t):
            labels = labels[:-1]
        assert len(labels) == len(t) - 1
        labels = labels.astype(object)
        change_ids = np.where(labels[:-1] != labels[1:])[0] + 1

        newlabnames = [labels[0]]
        for i, oldlabname in enumerate(labels[change_ids]):
            newlabname = oldlabname
            suffix = 1
            while newlabname in newlabnames:
                newlabname = f"{oldlabname}_{suffix}"
                suffix += 1
            newlabnames.append(newlabname)
            if newlabname != oldlabname:
                labels[
                    change_ids[i] : change_ids[i + 1]
                    if i + 1 < len(change_ids)
                    else None
                ] = newlabname

        labnames = pd.unique(labels)
        data = {}
        for i, label_name in enumerate(labnames):
            indeces = np.argwhere(labels == label_name)
            tstart = t[indeces[0]]
            tstop = t[indeces[-1] + 1]
            data[label_name] = Label(tstart[0], tstop[0])

        return LabelGroup(data)

    @staticmethod
    def concat(*args: list[LabelGroup]):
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

    def is_tesselated(self, t: npt.NDArray | None = None):
        """Check if the labels are tesselated and ordered.
        If data is passed then also check that it is covered"""
        if np.array(set(self.labels.keys())) != np.array(self.labels.keys()):
            return False
        lvs = list(self.labels.values())

        if t is not None:
            if not (lvs[0].start is None or lvs[0].start <= t[0]):
                return False
            if not (lvs[-1].stop is None or lvs[-1].stop >= t[-1]):
                return False

        for v0, v1 in pairwise(lvs):
            if v0.stop != v1.start:
                return False
        return True

    def active(self, t: float):
        return {k: v.contains(t) for k, v in self.labels.items()}

    def intersect(self, time: Time):
        """Return a subset of the labels that intersect the table"""
        return self.filter(lambda v: v.intersects(time.t[0], time.t[-1] + time.dt[-1]))

    def slice(self, tstart: float, tstop: float):
        # in one pass: the labels that intersect, sliced, and kept if still valid
        out = {}
        for k, v in self.labels.items():
            if v.start <= tstop and v.stop > tstart:  # v.intersects(tstart, tstop)
                sliced = v.slice(tstart, tstop)
                if sliced.start < sliced.stop:  # sliced.is_valid
                    out[k] = sliced
        return LabelGroup(out)

    def to_array(self, t: npt.NDArray):
        assert self.is_tesselated(t)
        return np.concatenate(
            [
                np.full(sum(v.contains(t, i == len(self.labels) - 1)), k)
                for i, (k, v) in enumerate(self.labels.items())
            ]
        )

    def scale(self, factor: float):
        return self.update(
            lambda v: Label(
                v.start * factor, v.stop * factor, v.sublabels.scale(factor)
            )
        )

    def offset(self, offset: float):
        return self.update(
            lambda v: Label(
                v.start + offset, v.stop + offset, v.sublabels.offset(offset)
            )
        )

    def transfer(
        self,
        a: npt.NDArray,
        b: npt.NDArray,
        path: Annotated[npt.NDArray[np.integer], Literal["N", 2]] | None,
    ):
        if path is None:
            return (
                self.offset(-a[0]).scale((b[-1] - b[0]) / (a[-1] - a[0])).offset(b[0])
            )
        else:
            mans = (
                pd.DataFrame(path, columns=["a", "b"])
                .set_index("a")
                .join(pd.Series(self.to_array(a), name="a"))
                .groupby(["b"])
                .last()
                .reset_index()
                .set_index("b")
            )

            # st: Self = flown.__class__(flown.data).label(**mans.to_dict(orient="list"))
            return LabelGroup.read_array(b, mans.a.values)

    #            return self.update(lambda v: v.transfer(a, b, path))
    @property
    def widths(self):
        return [v.width for v in self.labels.values()]

    @property
    def boundaries(self) -> npt.NDArray:
        return np.array([v.stop for v in self.values()])

    @property
    def boundary_dict(self) -> dict[str, float]:
        return {k: v.stop for k, v in self.items()}

    def boundary_sweep(self, key: str| int, n: int=20, min_w: float = 0.01, max_w = None):
        index = list(self.keys()).index(key)[0] if isinstance(key, str) else key

        t0 = self[index].start + min_w
        t0 = max(t0, self[index].stop - max_w) if max_w is not None else t0
        t1 = self[index+1].stop - min_w
        t1 = min(t1, self[index].stop + max_w) if max_w is not None else t1

        boundaries = self.boundaries

        bs = []
        for b in np.linspace(t0, t1, n):
            _b= boundaries.copy()    
            _b[index] = b
            bs.append(_b)
        return bs

    def int_boundary_sweep(self, key: str| int, t: npt.NDArray, min_w: int = 3, max_w: int| None = None, step: int | None = 1):
        index = list(self.keys()).index(key)[0] if isinstance(key, str) else key

        t0 = self[index].start
        t1 = self[index].stop
        t2 = self[index+1].stop

        i0 = sum(t < t0) + min_w
        if max_w is not None:
            i0 = max(i0, sum(t<t1) - max_w )
        i1 = len(t[t < t2]) - min_w
        if max_w is not None:
            i1 = min(i1, sum(t<t1) + max_w)+1

        new_ts = t[i0:i1:step]

        boundaries = np.tile(self.boundaries, (len(new_ts), 1))
        boundaries[:, index] = new_ts
        return boundaries







    def plot_boundaries(
        self,
        fig,
        t: npt.ArrayLike,
        zero_x: bool = True,
        rename: dict[str, str] | None = None,
        highlight_el: str | None = None,
        **kwargs,
    ):
        import plotly.express as px

        colors = px.colors.qualitative.Plotly
        if highlight_el is not None:
            colors = [
                "grey" if el != highlight_el else None
                for i, el in enumerate(self.keys())
            ]
        bdict: dict[str, float] = dict(start=t[0], **self.boundary_dict)
        keys = list(bdict.keys())
        rename = {k: k for k in keys} | (rename or {})
        for i, (k0, k1) in enumerate(pairwise(keys)):
            b0, b1 = bdict[k0], bdict[k1]
            fig.add_vrect(
                x0=b0 - (t[0] if zero_x else 0),
                x1=b1 - (t[0] if zero_x else 0),
                fillcolor=colors[i % len(colors)],
                **(
                    {
                        "opacity": 0.2,
                        "annotation_position": "left",
                        "annotation_textangle": 90,
                        "annotation_text": rename[k1],
                    }
                    | kwargs
                ),
            )
        return fig

    def set_boundaries(self, stops: list[float]):
        """set the start and stop times of the labels, assumes tesselated"""
        newlabels = {}
        for i, (k, v) in enumerate(self.items()):
            start = stops[i - 1] if i > 0 else v.start
            stop = stops[i] if i < len(stops) else v.stop
            newlabels[k] = Label(start, stop)
        return LabelGroup(newlabels)

    @staticmethod
    def from_boundaries(t0: Number, bdict: dict[str, Number]):
        labs = {}
        for i, (k, v) in enumerate(bdict.items()):
            labs[k] = Label(t0 if i == 0 else list(bdict.values())[i - 1], v)
        return LabelGroup(labs)

    def set_boundary(self, key: str | int, value: float, min_duration: int = 0):
        """Set the stop time of a label, and the start of the next label"""
        index = list(self.keys()).index(key) if isinstance(key, str) else key
        if (
            index <= len(self) - 1 - min_duration
            and self[index].start + min_duration < value
            and self[index + 1].stop - min_duration >= value
        ):
            boundaries = self.boundaries
            boundaries[index] = value
            return self.set_boundaries(boundaries)
        else:
            raise ValueError(f"Cannot set boundary to {value} for label {key}")

    def step_boundary(self, key: str | int, steps: int, t: npt.NDArray, min_len: int):
        """Step the stop time of a label, and the start of the next label by steps timesteps"""
        ilg = self.to_iloc(t)
        iboundaries = np.concatenate([np.array([0]), ilg.boundaries])
        lengths = [b1 - b0 for b0, b1 in pairwise(iboundaries)]
        index = list(self.keys()).index(key) if isinstance(key, str) else key
        #        new_iloc = np.where(t==self[index].stop)[0][0] + steps

        if (
            lengths[index] + steps + 1 >= min_len
            and lengths[index + 1] - steps + 1 >= min_len
        ):
            ilg[index].stop = ilg[index].stop + steps
            if index < len(ilg) - 1:
                ilg[index + 1].start = ilg[index + 1].start + steps
            return ilg.to_t(t)
        #            return self.set_boundary(key, t[new_iloc], 0)
        else:
            raise ValueError(f"Cannot step boundary for label {key}")

    def to_dict(self):
        return {k: v.to_dict() for k, v in self.labels.items()}

    def to_ellist(self):
        return [
            {"name": k, "start": v.start, "stop": v.stop} for k, v in self.labels.items()
        ]

    @staticmethod
    def from_dict(data: dict[str, dict]):
        return LabelGroup({k: Label.from_dict(v) for k, v in data.items()})

    def to_iloc(self, t: npt.NDArray):
        return self.update(lambda v: v.to_iloc(t))

    def to_t(self, t: npt.NDArray):
        return self.update(lambda v: v.to_t(t))

    def split_label(
        self,
        key: str,
        new_k: str,
        prop: float,
        pos: Literal["start", "end"],
        t: npt.NDArray,
        minl: int,
    ):
        """Split a label at the propotion prop (between 0 and 1). give the new label the key new_k.
        if prop ==0, the original label will have length minl
        if prop ==1, the new label will have length minl.
        TODO handle sublabels
        """
        new_labs = {}
        for k, v in self.items():
            if k == key:
                old_ilable = self[key].to_iloc(t)
                if pos == "start":
                    new_labs[new_k] = Label(
                        old_ilable.start, old_ilable.start + minl
                    ).to_t(t)
                    new_labs[key] = Label(
                        old_ilable.start + minl, old_ilable.stop
                    ).to_t(t)
                elif pos == "end":
                    new_labs[key] = Label(
                        old_ilable.start, old_ilable.stop - minl
                    ).to_t(t)
                    new_labs[new_k] = Label(
                        old_ilable.stop - minl, old_ilable.stop
                    ).to_t(t)
            else:
                new_labs[k] = v
        return LabelGroup(new_labs)

    def insert(self, loc: int, names: list[str]) -> LabelGroup:
        """Insert one or more zero width labels at the given location.
        function is called recursively if more than one name provided
        """

        if len(names) > 1:
            new = self.copy()
            for i, name in enumerate(names):
                new = new.insert(loc + i, [name])
            return new

        new_labels = {}
        for i, (k, v) in enumerate(self.items()):
            if i == loc:
                new_labels[names[0]] = Label(v.start, v.start)
            new_labels[k] = v
        if loc == len(self):
            new_labels[names[0]] = Label(v.stop, v.stop)
        return LabelGroup(new_labels)

    def insert_list(self, keys: list[str]):
        """update self based on the provided list of keys.
        Where missing keys are found they will be inserted with minl timesteps.
        bounding labels will be shifted to accomodate."""
        labs = list(self.keys())

        il = 0
        ii = 0
        inserts = []
        new_labs = {}
        while ii < len(keys):
            if il < len(labs) and labs[il] == keys[ii]:
                if len(inserts):
                    new_labs[il] = inserts
                inserts = []
                il += 1
                ii += 1
            else:
                inserts.append(keys[ii])
                ii += 1
        
        if len(inserts):
            new_labs[il] = inserts
        _self = self.copy()
        for loc in list(new_labs.keys())[::-1]:
            _self = _self.insert(loc, new_labs[loc])
        return _self

    def expand_one(self, name: str | Number, min_len=0):
        """make the selected label one step longer"""
        if isinstance(name, Number):
            index = name
        else:
            index = list(self.keys()).index(name)
        boundaries = self.boundaries
        widths = self.widths

        if index == 0:
            side = "stop"
        elif index == len(self) - 1:
            side = "start"
        else:
            next_space_stop = np.argwhere(np.array(widths[index + 1 :]) > min_len)
            next_space_stop = (
                next_space_stop[0][0]
                if len(next_space_stop) and len(next_space_stop[0])
                else None
            )
            next_space_start = np.argwhere(np.array(widths[:index][::-1]) > min_len)
            next_space_start = (
                next_space_start[0][0]
                if len(next_space_start) and len(next_space_start[0])
                else None
            )

            if next_space_stop is None and next_space_start is None:
                raise ValueError(f"Cannot expand label {name}")
            elif next_space_stop is None:
                side = "start"
            elif next_space_start is None:
                side = "stop"
            elif next_space_stop > 0 and next_space_start == 0:
                side = "start"
            elif next_space_start > 0 and next_space_stop == 0:
                side = "stop"
            else:
                # either next_space_stop == next_space_start
                side = (
                    "stop"
                    if widths[:index][::-1][next_space_start]
                    < widths[index + 1 :][next_space_stop]
                    else "start"
                )

        if side == "start":
            boundaries[index - 1] -= 1
        else:
            boundaries[index] += 1
        return self.set_boundaries(boundaries)

    def expand(self, minl: int = 1):
        """expand short labels to minl"""

        new = self.copy()
        while min(new.widths) < minl:
            new = new.expand_one(np.argmin(new.widths), minl)
        return new
