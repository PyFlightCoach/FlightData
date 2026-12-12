//! Kernels for flightdata's Table (docs/plans/rust-core.md, phase C). Each works on all the
//! constructs of a table at once, as lists of float64 (n, k) arrays, so one call replaces
//! the numpy calls a table operation made for each construct. The cores are in
//! flightdata-core (core/src/table.rs), shared with ScoringCore; these wrap numpy arrays.

use flightdata_core::table::{self as kt, Mat, Rows};
use numpy::ndarray::{Array2, ArrayView2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods};
use pyo3::prelude::*;

/// A numpy array's rows.
struct V<'a>(ArrayView2<'a, f64>);

impl Rows for V<'_> {
    fn nrows(&self) -> usize {
        self.0.nrows()
    }
    fn ncols(&self) -> usize {
        self.0.ncols()
    }
    #[inline(always)]
    fn at(&self, r: usize, c: usize) -> f64 {
        self.0[[r, c]]
    }
}

fn to_py(py: Python<'_>, m: Mat) -> Bound<'_, PyArray2<f64>> {
    let rows = m.nrows();
    Array2::from_shape_vec((rows, m.cols), m.data).expect("row-major data").into_pyarray(py)
}

/// A construct as a float64 2-D array, or None (Err(()) where it is some other array).
fn view<'a>(a: &'a Option<Bound<'_, PyAny>>) -> Result<Option<V<'a>>, ()> {
    match a {
        None => Ok(None),
        Some(a) => match a.cast::<PyArray2<f64>>() {
            // read-only view: the GIL is held and no Python code runs while it lives
            Ok(arr) => Ok(Some(V(unsafe { arr.as_array() }))),
            Err(_) => Err(()),
        },
    }
}

/// Table.splice, without the labels and extra columns (see flightdata_core::table::splice).
/// Returns None if an array is not float64 or the kernel does not apply. Otherwise
/// (constructs, keep, label_start, label_stop).
#[allow(clippy::type_complexity)]
pub fn splice<'py>(
    py: Python<'py>,
    cons: Vec<Vec<Option<Bound<'py, PyAny>>>>,
) -> PyResult<Option<(Vec<Option<Bound<'py, PyArray2<f64>>>>, Bound<'py, PyArray1<i64>>, f64, f64)>> {
    let mut views = Vec::with_capacity(cons.len());
    for con in &cons {
        let mut v = Vec::with_capacity(con.len());
        for a in con {
            match view(a) {
                Ok(x) => v.push(x),
                Err(()) => return Ok(None),
            }
        }
        views.push(v);
    }
    let Some(r) = kt::splice(&views) else { return Ok(None) };
    let out = r.cons.into_iter().map(|m| m.map(|m| to_py(py, m))).collect();
    Ok(Some((out, PyArray1::from_vec(py, r.keep), r.label_start, r.label_stop)))
}

fn time_slice(t: &Bound<'_, PyAny>) -> Option<Vec<f64>> {
    let t = t.cast::<numpy::PyArray1<f64>>().ok()?;
    Some(unsafe { t.as_array() }.iter().copied().collect())
}

/// Table.__getitem__ for a time slice, where it uses _row_slice (see
/// flightdata_core::table::slice_time). Returns None where Table would not use _row_slice or
/// the data is not float64. Otherwise (constructs, istart, istop, head, tail, first, last, lo,
/// hi): the times of the slice run from first to last (min lo, max hi, for the labels).
#[allow(clippy::type_complexity)]
pub fn slice_time<'py>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    cons: Vec<Option<Bound<'py, PyAny>>>,
    kinds: Vec<u8>,
    start: f64,
    stop: f64,
) -> PyResult<Option<(Vec<Option<Bound<'py, PyArray2<f64>>>>, usize, usize, bool, bool, f64, f64, f64, f64)>> {
    let Some(tv) = time_slice(t) else { return Ok(None) };
    let mut views = Vec::with_capacity(cons.len());
    for a in &cons {
        match view(a) {
            Ok(x) => views.push(x),
            Err(()) => return Ok(None),
        }
    }
    let Some(r) = kt::slice_time(&tv, &views, &kinds, start, stop) else { return Ok(None) };
    let out = r.cons.into_iter().map(|m| m.map(|m| to_py(py, m))).collect();
    Ok(Some((out, r.istart, r.istop, r.head, r.tail, r.first, r.last, r.lo, r.hi)))
}

/// Table.interpolate(x) for every construct at once (see flightdata_core::table::interpolate).
/// Returns None outside the table's time range, or if the data is not float64.
pub fn interpolate<'py>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    cons: Vec<Option<Bound<'py, PyAny>>>,
    kinds: Vec<u8>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Option<Vec<Option<Bound<'py, PyArray2<f64>>>>>> {
    let (Some(tv), Some(xv)) = (time_slice(t), time_slice(x)) else { return Ok(None) };
    let mut views = Vec::with_capacity(cons.len());
    for a in &cons {
        match view(a) {
            Ok(x) => views.push(x),
            Err(()) => return Ok(None),
        }
    }
    let Some(r) = kt::interpolate(&tv, &views, &kinds, &xv) else { return Ok(None) };
    Ok(Some(r.into_iter().map(|m| m.map(|m| to_py(py, m))).collect()))
}
