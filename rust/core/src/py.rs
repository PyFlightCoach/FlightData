//! Reading a Python flightdata State into a `StateView` (FCScoreFuture
//! docs/plans/rust-engine.md, rule 3). The `py` feature, off by default so that the portable
//! build of the crate has no PyO3 and no numpy; every binding module (`flightdata._rs`,
//! `scoring_core._rs`) reads a State through `read_state` and nowhere else.
//!
//! The arrays of a State are borrowed, not copied, when they are C-ordered float64, which the
//! constructs of a flightdata State are; any other array (another dtype or layout, a list) is
//! converted once. Time is the one construct stored as an (n, 2) matrix of t and dt: it is
//! borrowed when its columns are contiguous (as `Time.from_t` builds it), and de-interleaved
//! into two vectors otherwise.
//!
//! What is read: time, `pos`, `att`, `vel` and `rvel` (the properties of the State, so a
//! construct it has not loaded is computed as the Python code would), the acceleration
//! `acc` when asked, the extra columns asked for, and the labels asked for. Reading never
//! changes the State, apart from the properties caching what they compute.

use numpy::ndarray::{ArrayView2, Axis};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::state::{ExtraView, Label, LabelGroup, StateView};

/// Which labels of the State to read.
#[derive(Clone, Debug, Default)]
pub enum Labels {
    /// none (the default: most callers do not look at labels)
    #[default]
    None,
    /// every label of every group
    All,
    /// only the labels `names` of the group `group`, in that order (a flown window's element
    /// labels by uid). Nothing is read for an empty list.
    Only { group: String, names: Vec<String> },
}

/// What `read_state` reads besides time and the constructs.
#[derive(Clone, Debug, Default)]
pub struct Request {
    /// the acceleration (`State.acc`, computed from the velocity when the State has none)
    pub acc: bool,
    /// the names of the extra columns (`State.extra`)
    pub extra: Vec<String>,
    pub labels: Labels,
}

/// A float64 array that is borrowed from numpy where it can be and owned where it was copied.
enum Floats<'py> {
    /// a C-ordered 2-D array
    Borrowed(PyReadonlyArray2<'py, f64>),
    /// a contiguous 1-D array
    Borrowed1(PyReadonlyArray1<'py, f64>),
    Owned(Vec<f64>),
}

impl<'py> Floats<'py> {
    fn new(a: PyReadonlyArray2<'py, f64>) -> Self {
        if a.as_array().as_slice().is_some() {
            Floats::Borrowed(a)
        } else {
            Floats::Owned(a.as_array().iter().copied().collect())
        }
    }

    /// The values in row-major order.
    fn flat(&self) -> &[f64] {
        match self {
            Floats::Borrowed(a) => a.as_array().to_slice().unwrap_or(&[]),
            Floats::Borrowed1(a) => a.as_array().to_slice().unwrap_or(&[]),
            Floats::Owned(v) => v,
        }
    }

    /// The rows as fixed-size rows, K columns having been checked.
    fn rows<const K: usize>(&self) -> &[[f64; K]] {
        self.flat().as_chunks::<K>().0
    }
}

/// Time: t and dt as two columns.
enum TimeColumns<'py> {
    /// an (n, 2) array whose two columns are contiguous
    Borrowed(PyReadonlyArray2<'py, f64>),
    Owned(Vec<f64>, Vec<f64>),
}

impl TimeColumns<'_> {
    fn t(&self) -> &[f64] {
        match self {
            TimeColumns::Borrowed(a) => column(a.as_array(), 0),
            TimeColumns::Owned(t, _) => t,
        }
    }

    fn dt(&self) -> &[f64] {
        match self {
            TimeColumns::Borrowed(a) => column(a.as_array(), 1),
            TimeColumns::Owned(_, dt) => dt,
        }
    }
}

/// A contiguous column of a matrix (the caller has checked that it is).
fn column(a: ArrayView2<'_, f64>, c: usize) -> &[f64] {
    a.index_axis_move(Axis(1), c).to_slice().unwrap_or(&[])
}

struct ExtraColumn<'py> {
    name: String,
    width: usize,
    vector: bool,
    values: Floats<'py>,
}

/// A Python State read for a binding: it owns the borrows of the numpy arrays (and the
/// copies of any that could not be borrowed) and the labels, and gives the `StateView` of them.
pub struct PyState<'py> {
    time: TimeColumns<'py>,
    pos: Floats<'py>,
    att: Floats<'py>,
    vel: Floats<'py>,
    rvel: Floats<'py>,
    acc: Option<Floats<'py>>,
    extra: Vec<ExtraColumn<'py>>,
    labels: Vec<LabelGroup>,
}

impl PyState<'_> {
    /// The view of the State as read.
    pub fn view(&self) -> StateView<'_> {
        StateView {
            t: self.time.t(),
            dt: self.time.dt(),
            pos: self.pos.rows::<3>(),
            att: self.att.rows::<4>(),
            vel: self.vel.rows::<3>(),
            rvel: self.rvel.rows::<3>(),
            acc: self.acc.as_ref().map(|a| a.rows::<3>()),
            extra: self
                .extra
                .iter()
                .map(|e| ExtraView { name: &e.name, width: e.width, vector: e.vector, data: e.values.flat() })
                .collect(),
            labels: &self.labels,
        }
    }
}

/// A float64 matrix of an object: the array itself where it is one, else `np.asarray(obj,
/// dtype=float64)`.
fn matrix<'py>(obj: &Bound<'py, PyAny>) -> PyResult<PyReadonlyArray2<'py, f64>> {
    if let Ok(a) = obj.extract::<PyReadonlyArray2<'py, f64>>() {
        return Ok(a);
    }
    let np = obj.py().import("numpy")?;
    np.getattr("asarray")?.call1((obj, np.getattr("float64")?))?.extract()
}

/// A construct of the State: the (n, K) matrix of `state.<name>.data`.
fn construct<'py, const K: usize>(state: &Bound<'py, PyAny>, name: &str, rows: Option<usize>) -> PyResult<Floats<'py>> {
    let a = matrix(&state.getattr(name)?.getattr("data")?)?;
    let shape = a.shape();
    if shape[1] != K {
        return Err(PyValueError::new_err(format!("{name}: expected {K} columns, got {}", shape[1])));
    }
    if let Some(n) = rows {
        if shape[0] != n {
            return Err(PyValueError::new_err(format!("{name} has {} rows, time has {n}", shape[0])));
        }
    }
    Ok(Floats::new(a))
}

fn time_columns<'py>(state: &Bound<'py, PyAny>) -> PyResult<TimeColumns<'py>> {
    let a = matrix(&state.getattr("time")?.getattr("data")?)?;
    let shape = a.shape();
    if shape[1] != 2 {
        return Err(PyValueError::new_err(format!("time: expected 2 columns, got {}", shape[1])));
    }
    let view = a.as_array();
    if view.column(0).to_slice().is_some() && view.column(1).to_slice().is_some() {
        return Ok(TimeColumns::Borrowed(a));
    }
    let (t, dt) = (view.column(0).iter().copied().collect(), view.column(1).iter().copied().collect());
    Ok(TimeColumns::Owned(t, dt))
}

/// An extra column: a 1-D array (a vector) or an (n, w) matrix, one row per sample.
fn extra_column<'py>(extra: &Bound<'py, PyAny>, name: &str, n: usize) -> PyResult<ExtraColumn<'py>> {
    let mut obj = extra.get_item(name)?;
    if obj.extract::<PyReadonlyArray1<'py, f64>>().is_err() && obj.extract::<PyReadonlyArray2<'py, f64>>().is_err() {
        // another dtype, or a list: converted once
        let np = obj.py().import("numpy")?;
        obj = np.getattr("asarray")?.call1((&obj, np.getattr("float64")?))?;
    }
    let (values, width, vector) = if let Ok(v) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
        let values = if v.as_array().to_slice().is_some() {
            Floats::Borrowed1(v)
        } else {
            Floats::Owned(v.as_array().iter().copied().collect())
        };
        (values, 1, true)
    } else {
        let a = matrix(&obj)?;
        let width = a.shape()[1];
        (Floats::new(a), width, false)
    };
    if values.flat().len() != n * width {
        return Err(PyValueError::new_err(format!("extra column {name} has the wrong length, time has {n} rows")));
    }
    Ok(ExtraColumn { name: name.to_string(), width, vector, values })
}

fn read_label(name: &Bound<'_, PyAny>, label: &Bound<'_, PyAny>) -> PyResult<Label> {
    Ok(Label {
        name: name.extract::<String>()?.into(),
        start: label.getattr("start")?.extract()?,
        stop: label.getattr("stop")?.extract()?,
    })
}

fn labels(state: &Bound<'_, PyAny>, wanted: &Labels) -> PyResult<Vec<LabelGroup>> {
    let group = |name: &Bound<'_, PyAny>, lg: &Bound<'_, PyAny>, only: Option<&[String]>| -> PyResult<LabelGroup> {
        let labels = lg.getattr("labels")?;
        let labels = labels.cast::<PyDict>()?;
        let read = match only {
            None => labels.iter().map(|(k, v)| read_label(&k, &v)).collect::<PyResult<Vec<Label>>>()?,
            Some(names) => names
                .iter()
                .map(|n| match labels.get_item(n)? {
                    Some(v) => read_label(&n.into_pyobject(labels.py())?.into_any(), &v),
                    None => Err(PyKeyError::new_err(n.clone())),
                })
                .collect::<PyResult<Vec<Label>>>()?,
        };
        Ok(LabelGroup { name: name.extract::<String>()?.into(), labels: read })
    };
    match wanted {
        Labels::None => Ok(Vec::new()),
        Labels::Only { names, .. } if names.is_empty() => Ok(Vec::new()),
        Labels::All => {
            let lgs = state.getattr("labels")?.getattr("lgs")?;
            lgs.cast::<PyDict>()?.iter().map(|(k, v)| group(&k, &v, None)).collect()
        }
        Labels::Only { group: name, names } => {
            let lgs = state.getattr("labels")?.getattr("lgs")?;
            let lgs = lgs.cast::<PyDict>()?;
            let key = name.into_pyobject(lgs.py())?;
            match lgs.get_item(&key)? {
                Some(lg) => Ok(vec![group(key.as_any(), &lg, Some(names))?]),
                None => Err(PyKeyError::new_err(name.clone())),
            }
        }
    }
}

/// Read a Python flightdata State as the request says, without copying the arrays that are
/// C-ordered float64. Errors are Python's own where the State lacks something (KeyError for a
/// missing label or extra column, AttributeError) and ValueError where the arrays disagree.
pub fn read_state<'py>(state: &Bound<'py, PyAny>, request: &Request) -> PyResult<PyState<'py>> {
    let time = time_columns(state)?;
    let n = time.t().len();
    let acc = if request.acc { Some(construct::<3>(state, "acc", Some(n))?) } else { None };
    let extra = if request.extra.is_empty() {
        Vec::new()
    } else {
        let columns = state.getattr("extra")?;
        request.extra.iter().map(|name| extra_column(&columns, name, n)).collect::<PyResult<Vec<_>>>()?
    };
    Ok(PyState {
        pos: construct::<3>(state, "pos", Some(n))?,
        att: construct::<4>(state, "att", Some(n))?,
        vel: construct::<3>(state, "vel", Some(n))?,
        rvel: construct::<3>(state, "rvel", Some(n))?,
        acc,
        extra,
        labels: labels(state, &request.labels)?,
        time,
    })
}
