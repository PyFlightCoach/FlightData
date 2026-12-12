//! The State operations of flightdata-core on a Python flightdata State (FCScoreFuture
//! docs/plans/rust-engine.md, stage 1b). Each function reads the State through
//! `flightdata_core::py::read_state` (borrowing its arrays), runs one operation of
//! `flightdata_core::state::StateView`, and gives the result as a `StateData`: the arrays and
//! labels of a new State, which the Python wrapper builds a State from (stage 1c). Nothing here
//! is logic; the semantics are those of `flightdata.base.table.Table` and are tested against it.
//!
//! The options after the State: `acc` reads the acceleration (a State computes it from its
//! velocity when it has none); `columns` the named extra columns (every operation carries them);
//! `uids` which element labels to read (None for every label of every group, a list for those
//! elements of the `element` group only).

use flightdata_core::py::{read_state, Labels, PyState, Request};
use flightdata_core::state::{Error, Extra, Iloc, Kind, State, StateView};
use numpy::ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

pyo3::create_exception!(
    flightdata._rs,
    Unsupported,
    PyValueError,
    "The kernels do not take these inputs (no recorded row in a slice, NaN rows, times outside the table); the Python code does."
);

/// The Python exception of a State error, by its kind.
fn err(e: Error) -> PyErr {
    match e.kind {
        Kind::Value => PyValueError::new_err(e.msg),
        Kind::Unsupported => Unsupported::new_err(e.msg),
    }
}

/// A State as `flightdata_core` computed it: the arrays and labels to build a Python State
/// from. `time` is (n, 2), t and dt; `acc` is None where the operation did not keep it.
#[pyclass(frozen, module = "flightdata._rs")]
pub struct StateData(State);

fn rows<'py, const K: usize>(py: Python<'py>, v: &[[f64; K]]) -> Bound<'py, PyArray2<f64>> {
    Array2::from_shape_vec((v.len(), K), v.as_flattened().to_vec()).expect("row-major rows").into_pyarray(py)
}

fn extra_array<'py>(py: Python<'py>, e: &Extra) -> PyResult<Bound<'py, PyAny>> {
    if e.vector {
        Ok(Array1::from(e.data.clone()).into_pyarray(py).into_any())
    } else {
        let n = e.data.len().checked_div(e.width).unwrap_or(0);
        Ok(Array2::from_shape_vec((n, e.width), e.data.clone()).expect("row-major rows").into_pyarray(py).into_any())
    }
}

#[pymethods]
impl StateData {
    fn __len__(&self) -> usize {
        self.0.len()
    }

    #[getter]
    fn time<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let t: Vec<[f64; 2]> = self.0.t.iter().zip(&self.0.dt).map(|(&t, &dt)| [t, dt]).collect();
        rows(py, &t)
    }

    #[getter]
    fn pos<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows(py, &self.0.pos)
    }

    #[getter]
    fn att<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows(py, &self.0.att)
    }

    #[getter]
    fn vel<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows(py, &self.0.vel)
    }

    #[getter]
    fn rvel<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows(py, &self.0.rvel)
    }

    #[getter]
    fn acc<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.0.acc.as_ref().map(|a| rows(py, a))
    }

    /// The extra columns by name.
    #[getter]
    fn extra<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for e in &self.0.extra {
            d.set_item(&*e.name, extra_array(py, e)?)?;
        }
        Ok(d)
    }

    /// The label groups: (group name, [(label name, start, stop), ...]) in order.
    #[getter]
    fn labels(&self) -> Vec<(String, Vec<(String, f64, f64)>)> {
        self.0
            .labels
            .iter()
            .map(|g| (g.name.to_string(), g.labels.iter().map(|l| (l.name.to_string(), l.start, l.stop)).collect()))
            .collect()
    }

    fn __repr__(&self) -> String {
        format!("StateData(len={}, groups={})", self.0.len(), self.0.labels.len())
    }
}

fn read<'py>(fl: &Bound<'py, PyAny>, acc: bool, columns: Vec<String>, uids: Option<Vec<String>>) -> PyResult<PyState<'py>> {
    let labels = match uids {
        None => Labels::All,
        Some(names) => Labels::Only { group: "element".to_string(), names },
    };
    read_state(fl, &Request { acc, extra: columns, labels })
}

fn data(state: Result<State, Error>) -> PyResult<StateData> {
    state.map(StateData).map_err(err)
}

/// self[start:stop], a time slice (see StateView::slice_t).
#[pyfunction]
#[pyo3(signature = (fl, start, stop, acc = false, columns = Vec::new(), uids = None))]
pub fn state_slice_time(
    fl: &Bound<'_, PyAny>, start: f64, stop: f64, acc: bool, columns: Vec<String>, uids: Option<Vec<String>>,
) -> PyResult<StateData> {
    data(read(fl, acc, columns, uids)?.view().slice_t(start, stop))
}

/// self.<group>[index], the time slice of a label (see StateView::slice_label).
#[pyfunction]
#[pyo3(signature = (fl, group, index, acc = false, columns = Vec::new(), uids = None))]
pub fn state_slice_label(
    fl: &Bound<'_, PyAny>, group: &str, index: usize, acc: bool, columns: Vec<String>, uids: Option<Vec<String>>,
) -> PyResult<StateData> {
    data(read(fl, acc, columns, uids)?.view().slice_label(group, index))
}

/// Table.iloc[rows] for a list of rows (see StateView::iloc_list).
#[pyfunction]
#[pyo3(signature = (fl, rows, acc = false, columns = Vec::new(), uids = None))]
pub fn state_iloc_rows(
    fl: &Bound<'_, PyAny>, rows: Vec<i64>, acc: bool, columns: Vec<String>, uids: Option<Vec<String>>,
) -> PyResult<StateData> {
    data(read(fl, acc, columns, uids)?.view().iloc_list(&rows))
}

/// Table.iloc[start:stop] (see StateView::iloc): whole positions select rows, fractional ones a
/// time slice between interpolated rows.
#[pyfunction]
#[pyo3(signature = (fl, start, stop, acc = false, columns = Vec::new(), uids = None))]
pub fn state_iloc_slice(
    fl: &Bound<'_, PyAny>, start: Option<f64>, stop: Option<f64>, acc: bool, columns: Vec<String>, uids: Option<Vec<String>>,
) -> PyResult<StateData> {
    data(read(fl, acc, columns, uids)?.view().iloc(&Iloc::Slice(start, stop)))
}

/// Table.iloc[positions] for a list of positions, whole or fractional (see StateView::iloc_at).
#[pyfunction]
#[pyo3(signature = (fl, positions, acc = false, columns = Vec::new(), uids = None))]
pub fn state_iloc_at(
    fl: &Bound<'_, PyAny>, positions: Vec<f64>, acc: bool, columns: Vec<String>, uids: Option<Vec<String>>,
) -> PyResult<StateData> {
    data(read(fl, acc, columns, uids)?.view().iloc_at(&positions))
}

/// Table.interpolate(times), the labels unchanged (see StateView::interpolate).
#[pyfunction]
#[pyo3(signature = (fl, times, acc = false, columns = Vec::new(), uids = None))]
pub fn state_interpolate(
    fl: &Bound<'_, PyAny>, times: Vec<f64>, acc: bool, columns: Vec<String>, uids: Option<Vec<String>>,
) -> PyResult<StateData> {
    data(read(fl, acc, columns, uids)?.view().interpolate(&times))
}

/// Table[times] for an array of times, the labels sliced to the first and last time (see
/// StateView::at_times).
#[pyfunction]
#[pyo3(signature = (fl, times, acc = false, columns = Vec::new(), uids = None))]
pub fn state_at_times(
    fl: &Bound<'_, PyAny>, times: Vec<f64>, acc: bool, columns: Vec<String>, uids: Option<Vec<String>>,
) -> PyResult<StateData> {
    data(read(fl, acc, columns, uids)?.view().at_times(&times))
}

/// Table.splice(states) (see State::splice).
#[pyfunction]
#[pyo3(signature = (fls, columns = Vec::new(), uids = None))]
pub fn state_splice(fls: Vec<Bound<'_, PyAny>>, columns: Vec<String>, uids: Option<Vec<String>>) -> PyResult<StateData> {
    let read_all = fls.iter().map(|fl| read(fl, false, columns.clone(), uids.clone())).collect::<PyResult<Vec<_>>>()?;
    let views: Vec<StateView> = read_all.iter().map(PyState::view).collect();
    data(State::splice(&views))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<StateData>()?;
    m.add("Unsupported", m.py().get_type::<Unsupported>())?;
    m.add_function(wrap_pyfunction!(state_slice_time, m)?)?;
    m.add_function(wrap_pyfunction!(state_slice_label, m)?)?;
    m.add_function(wrap_pyfunction!(state_iloc_rows, m)?)?;
    m.add_function(wrap_pyfunction!(state_iloc_slice, m)?)?;
    m.add_function(wrap_pyfunction!(state_iloc_at, m)?)?;
    m.add_function(wrap_pyfunction!(state_interpolate, m)?)?;
    m.add_function(wrap_pyfunction!(state_at_times, m)?)?;
    m.add_function(wrap_pyfunction!(state_splice, m)?)?;
    Ok(())
}
