//! Reading a Python flightdata table into a `TabView` or a `StateView` (FCScoreFuture
//! docs/plans/rust-engine.md, rule 3). The `py` feature, off by default so that the portable
//! build of the crate has no PyO3 and no numpy; every binding module (`flightdata._rs`,
//! `scoring_core._rs`) reads a table through `read_table` or `read_state` and nowhere else.
//!
//! The arrays of a table are borrowed, not copied, when they are C-ordered float64, which the
//! constructs of a flightdata table are; any other array (another dtype or layout, a list) is
//! converted once. Time is the one construct stored as an (n, 2) matrix of t and dt: it is
//! borrowed when its columns are contiguous (as `Time.from_t` builds it), and de-interleaved
//! into two vectors otherwise.
//!
//! What is read: time, the constructs the request names (an attribute of the table each, read
//! as it is: a lazy construct a State has not computed is None, unless the attribute is the
//! property that computes it), the extra columns and the labels asked for. `read_state` reads
//! what scoring needs of a State: `pos`, `att`, `vel` and `rvel` (the properties, so a construct
//! the State has not loaded is computed as the Python code would), the acceleration `acc` when
//! asked. Reading never changes the table, apart from the properties caching what they compute.

use numpy::ndarray::{ArrayView2, Axis};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::state::{ExtraView, Label, LabelGroup, StateView};
use crate::tab::{ConView, TabView, LINEAR, SLERP};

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

/// A construct to read: the attribute of the table that holds it (a property that computes a lazy
/// construct, or the raw attribute that is None until it is computed), how it is interpolated
/// (`tab::LINEAR` or `tab::SLERP`), and the number of columns it must have, if it must.
#[derive(Clone, Debug)]
pub struct ConSpec {
    pub attr: String,
    pub kind: u8,
    pub width: Option<usize>,
}

/// What `read_table` reads besides time.
#[derive(Clone, Debug, Default)]
pub struct TableRequest {
    /// the constructs after time, in order
    pub cons: Vec<ConSpec>,
    /// the names of the extra columns (`Table.extra`)
    pub extra: Vec<String>,
    pub labels: Labels,
}

struct PyCon<'py> {
    kind: u8,
    width: usize,
    /// None where the table has not loaded the construct
    values: Option<Floats<'py>>,
}

/// A Python table read for a binding: it owns the borrows of the numpy arrays (and the copies of
/// any that could not be borrowed) and the labels, and gives the `TabView` of them.
pub struct PyTable<'py> {
    time: TimeColumns<'py>,
    cons: Vec<PyCon<'py>>,
    extra: Vec<ExtraColumn<'py>>,
    labels: Vec<LabelGroup>,
}

impl PyTable<'_> {
    /// The view of the table as read.
    pub fn view(&self) -> TabView<'_> {
        TabView {
            t: self.time.t(),
            dt: self.time.dt(),
            cons: self
                .cons
                .iter()
                .map(|c| ConView { kind: c.kind, width: c.width, data: c.values.as_ref().map(Floats::flat) })
                .collect(),
            extra: self
                .extra
                .iter()
                .map(|e| ExtraView { name: &e.name, width: e.width, vector: e.vector, data: e.values.flat() })
                .collect(),
            labels: &self.labels,
        }
    }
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

/// A Python State read for scoring: its table, as the typed `StateView` of `pos`, `att`, `vel`,
/// `rvel` and the acceleration where asked.
pub struct PyState<'py>(PyTable<'py>);

impl PyState<'_> {
    /// The view of the State as read.
    pub fn view(&self) -> StateView<'_> {
        let t = &self.0;
        let con = |i: usize| t.cons[i].values.as_ref().map_or(&[][..], Floats::flat);
        StateView {
            t: t.time.t(),
            dt: t.time.dt(),
            pos: con(0).as_chunks::<3>().0,
            att: con(1).as_chunks::<4>().0,
            vel: con(2).as_chunks::<3>().0,
            rvel: con(3).as_chunks::<3>().0,
            acc: t.cons.get(4).map(|_| con(4).as_chunks::<3>().0),
            extra: t.view().extra,
            labels: &t.labels,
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

/// A construct of a table: the (n, K) matrix of `table.<attr>.data`, or None where the attribute
/// is None.
fn construct<'py>(table: &Bound<'py, PyAny>, spec: &ConSpec, rows: usize) -> PyResult<PyCon<'py>> {
    let name = &spec.attr;
    let obj = table.getattr(name.as_str())?;
    if obj.is_none() {
        return Ok(PyCon { kind: spec.kind, width: spec.width.unwrap_or(0), values: None });
    }
    let a = matrix(&obj.getattr("data")?)?;
    let shape = a.shape();
    if let Some(k) = spec.width {
        if shape[1] != k {
            return Err(PyValueError::new_err(format!("{name}: expected {k} columns, got {}", shape[1])));
        }
    }
    if shape[0] != rows {
        return Err(PyValueError::new_err(format!("{name} has {} rows, time has {rows}", shape[0])));
    }
    Ok(PyCon { kind: spec.kind, width: shape[1], values: Some(Floats::new(a)) })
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

/// Read a Python flightdata table as the request says, without copying the arrays that are
/// C-ordered float64. Errors are Python's own where the table lacks something (KeyError for a
/// missing label or extra column, AttributeError) and ValueError where the arrays disagree.
pub fn read_table<'py>(table: &Bound<'py, PyAny>, request: &TableRequest) -> PyResult<PyTable<'py>> {
    let time = time_columns(table)?;
    let n = time.t().len();
    let cons = request.cons.iter().map(|spec| construct(table, spec, n)).collect::<PyResult<Vec<_>>>()?;
    let extra = if request.extra.is_empty() {
        Vec::new()
    } else {
        let columns = table.getattr("extra")?;
        request.extra.iter().map(|name| extra_column(&columns, name, n)).collect::<PyResult<Vec<_>>>()?
    };
    Ok(PyTable { cons, extra, labels: labels(table, &request.labels)?, time })
}

/// Read a Python flightdata State for scoring as the request says (see `read_table`): `pos`,
/// `att`, `vel` and `rvel` as properties, so a construct the State has not loaded is computed.
pub fn read_state<'py>(state: &Bound<'py, PyAny>, request: &Request) -> PyResult<PyState<'py>> {
    let spec = |attr: &str, kind, width| ConSpec { attr: attr.to_string(), kind, width: Some(width) };
    let mut cons = vec![spec("pos", LINEAR, 3), spec("att", SLERP, 4), spec("vel", LINEAR, 3), spec("rvel", LINEAR, 3)];
    if request.acc {
        cons.push(spec("acc", LINEAR, 3));
    }
    let table = read_table(state, &TableRequest { cons, extra: request.extra.clone(), labels: request.labels.clone() })?;
    Ok(PyState(table))
}
