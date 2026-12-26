from json import load
from pathlib import Path

import geometry as g
import numpy as np
import pandas as pd
from geometry.checks import assert_almost_equal, assert_equal
from pytest import approx, fixture, mark

from flightdata import State
from flightdata.state.alignment import Alignment


@fixture
def st():
    return State(
            time=g.Time.uniform(0.4, 5),
            pos=g.PX(np.arange(5)),
            att=g.upright().tile(5),
        )

def test_basic_initialization_lazy_attributes(st: State):
    assert st._vel is None
    assert_almost_equal(st.vel, g.PX(10, 5))
    assert st._vel is not None

    assert_almost_equal(st.rvel, g.P0(5))
    assert_almost_equal(st.acc, g.PZ(-9.81, 5))

    assert np.shares_memory(st.pos.data, st.x) 

def test_to_from_numpy(st: State):   
    st2 = State.from_numpy(st.to_numpy(generate=False))
    assert_equal(st.pos, st2.pos)
    assert st._vel is None
    
    st2 = State.from_numpy(st.to_numpy(generate=True))
    assert_equal(st.pos, st2.pos)
    assert st.vel is not None


def test_from_transform():
    st = State.from_transform(g.Transformation())
    assert st.vel.x == 0

    st = State.from_transform(g.Transformation(), vel=g.PX(20))
    assert st.vel.x == 20


def test_to_from_df(st: State):
    df = st.to_dataframe()
    st2 = State.from_df(df)
    assert_equal(st.pos, st2.pos)


def test_from_old_dict():
    with Path("test/data/old_state.json").open() as fp:
        data = load(fp)

    df = pd.DataFrame.from_dict(data).set_index("t", drop=False)

    st = State.from_dict(data)

    assert len(st.manoeuvre.sql) == len(df.loc[df.manoeuvre == "sql"]) 
    assert len(st.manoeuvre.hSqL) == len(df.loc[df.manoeuvre == "hSqL"]) + 1

    assert len(st.labels) == 1
    assert len(st.labels.manoeuvre) == 2
    assert len(st.manoeuvre.sql.labels) == 1

    assert len(st.manoeuvre.hSqL.element.entry_line) == 4


def test_to_old_dict():
    st = State.from_transform(vel=g.PX(20)).extrapolate(0.5).label(element="e1")
    data = st.to_dict(True)
    assert isinstance(data, list)
    assert "t" in data[0]
    assert "element" in data[0]

def test_to_new_dict():
    st = State.from_transform(vel=g.PX(20)).extrapolate(0.5).label(element="e1")
    data = st.to_dict()
    assert isinstance(data, dict)
    assert "data" in data
    assert "labels" in data

def test_to_from_new_dict():
    st = State.from_transform(vel=g.PX(20)).extrapolate(0.5).label(element="e1")
    data = st.to_dict()
    st2 = State.from_dict(data)
    assert st.almost_equal(st2)
    assert st.labels == st2.labels

@mark.skip
def test_align():
    st0 = State.from_transform(g.Transformation(g.Euler(np.pi, 0, 0)), vel=g.PX(30)).extrapolate(2)
    st1 = st0[-1].copy(rvel=g.PY(0.5)).extrapolate(2)
    st2 = st1[-1].copy(rvel=g.P0()).extrapolate(2)
    template = State.stack([st0, st1, st2], "element",["e1", "e2", "e3"])

    st1b = st0[-1].copy(rvel=g.PY(0.5)).extrapolate(4)
    st2b = st1b[-1].copy(rvel=g.P0()).extrapolate(3)
    flown = State.stack([st0, st1b, st2b], "element", ["e1", "e2", "e3"])
    res = Alignment.align(flown.remove_labels(), template)


    assert flown.labels == res.aligned.labels

    pass


def test_align_resample():
    def line_roll_line(length: float) -> State:
        line = State.from_transform(vel=g.PX(30)).extrapolate(length / 30)
        return State.stack([line, line.superimpose_roll(np.pi), line], "element", ["l1", "l2", "l3"])

    tp = line_roll_line(30)
    fl = line_roll_line(70)
    alignment = Alignment.align(fl.remove_labels(), tp)

    assert len(alignment.aligned) == len(fl)
    aligned, flown = alignment.aligned.labels.element, fl.labels.element
    assert list(aligned.keys()) == ["l1", "l2", "l3"]
    for name, label in flown.items():
        assert aligned[name].start == approx(label.start, abs=0.081)
        assert aligned[name].stop == approx(label.stop, abs=0.081)



def test_resample():
    st = State.from_transform(vel=g.PX(30)).extrapolate(1)
    st = st.resample(0.1)
    assert len(st) == 10

def test_state_interpolate():
    with Path("test/data/st_interpolation_testing.json").open() as fp:
        st = State.from_dict(load(fp))

    inst = st.iloc[np.linspace(0, 2, 20)]

    np.testing.assert_array_almost_equal(inst.t, np.linspace(st.t[0], st.t[2], 20))


    assert_almost_equal(st.iloc[0.5].pos, (st.pos[0] + st.pos[1]) / 2)

    assert_almost_equal(st.iloc[0.5].vel, (st.vel[0] + st.vel[1]) / 2)
    assert_almost_equal(st.iloc[0.5].acc, (st.acc[0] + st.acc[1]) / 2)
    assert_almost_equal(st.iloc[0.5].rvel, (st.rvel[0] + st.rvel[1]) / 2)

    assert_almost_equal(st.iloc[0.5].wvel, (st.wvel[0] + st.wvel[1]) / 2, 0.01)
    assert_almost_equal(st.iloc[0.5].wacc, (st.wacc[0] + st.wacc[1]) / 2, 0.01)
    
    pass


def test_scale():
    st = State.from_transform(vel=g.PX(30), rvel=g.PY(0.5)).extrapolate(2).label(element="e1")
    big = st.scale(2)

    assert_almost_equal(big.pos, st.pos * 2)
    assert_almost_equal(big.vel, st.vel * 2)
    assert_almost_equal(big.rvel, st.rvel)
    assert_almost_equal(big.zero_g_acc(), st.zero_g_acc() * 2)
    assert big.labels == st.labels
    # the same as a loop flown at twice the speed
    assert_almost_equal(big.acc, State.from_transform(vel=g.PX(60), rvel=g.PY(0.5)).extrapolate(2).acc)


def test_scale_leaves_the_lazy_columns(st: State):
    big = st.scale(2)
    assert big._vel is None and big._acc is None
    assert_almost_equal(big.vel, g.PX(20, 5))


@mark.parametrize("time_col", ["t", "time_index"])
def test_from_csv(tmp_path, time_col):
    line = State.from_transform(vel=g.PX(30)).extrapolate(1)
    st = State.stack([line, line], "element", ["e1", "e2"]).over_label("manoeuvre", "m1")
    df = st.to_dataframe(False)
    df["element"] = ["e1"] * (len(line) - 1) + ["e2"] * len(line)
    df["manoeuvre"] = "m1"
    df.rename({"t": time_col}, axis=1).to_csv(tmp_path / "st.csv")

    read = State.from_csv(tmp_path / "st.csv")
    np.testing.assert_allclose(read.to_numpy(), st.to_numpy())
    assert list(read.labels.keys()) == ["manoeuvre"]
    assert read.manoeuvre.m1.labels.element == st.manoeuvre.m1.labels.element
