//! flightdata._rs: the Python binding module of flightdata-core (FCScoreFuture
//! docs/plans/rust-engine.md, rule 2). Conversions only: numpy arrays in, numpy arrays out; the
//! kernels are in `flightdata-core`, shared with ScoringCore.
//!
//! A kernel returns `None` when an argument is not a float64 array of the expected dimensions or
//! where the kernel does not apply, and the Python caller (`flightdata.base.table.Table`) runs its
//! own code.

use numpy::{PyArray1, PyArray2};
use pyo3::prelude::*;

mod state;
mod table;

type Arr2<'py> = Bound<'py, PyArray2<f64>>;

/// Table.splice, without the labels and extra columns (see flightdata_core::table::splice).
#[pyfunction]
#[allow(clippy::type_complexity)]
fn table_splice<'py>(
    py: Python<'py>,
    cons: Vec<Vec<Option<Bound<'py, PyAny>>>>,
) -> PyResult<Option<(Vec<Option<Arr2<'py>>>, Bound<'py, PyArray1<i64>>, f64, f64)>> {
    table::splice(py, cons)
}

/// See table::slice_time.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn table_slice_time<'py>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    cons: Vec<Option<Bound<'py, PyAny>>>,
    kinds: Vec<u8>,
    start: f64,
    stop: f64,
) -> PyResult<Option<(Vec<Option<Arr2<'py>>>, usize, usize, bool, bool, f64, f64, f64, f64)>> {
    table::slice_time(py, t, cons, kinds, start, stop)
}

/// See table::interpolate.
#[pyfunction]
fn table_interpolate<'py>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    cons: Vec<Option<Bound<'py, PyAny>>>,
    kinds: Vec<u8>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Option<Vec<Option<Arr2<'py>>>>> {
    table::interpolate(py, t, cons, kinds, x)
}

#[pymodule]
fn _rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // the kernels this extension was built with; flightdata and scoring_core refuse to import
    // if another extension's differ
    m.add("KERNELS_VERSION", flightdata_core::kernels_version())?;
    m.add_function(wrap_pyfunction!(table_splice, m)?)?;
    m.add_function(wrap_pyfunction!(table_slice_time, m)?)?;
    m.add_function(wrap_pyfunction!(table_interpolate, m)?)?;
    state::register(m)?;
    Ok(())
}
