from flightdata import WindModel, WindModelBuilder
import numpy as np 
from geometry import Point



def test_wind_power_law_builder():
    pl = WindModelBuilder.power_law()([0.0, 5.0, 0.2])

    assert pl(300, 0.0).x==5
    assert isinstance(pl(300, 0.0), Point)

    pl_res = pl(np.random.random(100), np.random.random(100))
    assert isinstance(pl_res, Point)
    assert pl_res.count, 100


def test_wind_fit_builder():
    pl = WindModelBuilder.fit()(np.random.random(20))
    assert isinstance(pl(300, 0.0), Point)

    pl_res = pl(np.random.random(100), np.random.random(100))
    assert isinstance(pl_res, Point)
    assert pl_res.count, 100




def test_table_steady():
    w = WindModel.table([0, 100], [[1, 0, 0], [3, 2, 0]])
    p = w(np.array([-10.0, 50.0, 100.0, 500.0]))
    np.testing.assert_allclose(p.x, [1, 2, 3, 3])
    np.testing.assert_allclose(p.y, [0, 1, 2, 2])


def test_table_against_time():
    w = WindModel.table([0, 100], [[[0, 0, 0], [0, 10, 0]], [[0, 2, 0], [0, 20, 0]]], times=[0, 60])
    p = w(np.array([50.0, 50.0, 100.0]), np.array([0.0, 30.0, 120.0]))
    np.testing.assert_allclose(p.y, [5, 8, 20])


def test_table_single_height():
    p = WindModel.table([10.0], [[2, 3, 0]])(np.array([0.0, 1000.0]))
    np.testing.assert_allclose(p.x, [2, 2])
