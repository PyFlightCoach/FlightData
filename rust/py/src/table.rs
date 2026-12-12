//! The operations of flightdata-core's table model (rust/core/src/tab.rs) on a Python
//! `flightdata.Table`, for `flightdata.base.table.Table` to build its results from (FCScoreFuture
//! docs/plans/rust-engine.md, stage 1c). Each function reads the table through
//! `flightdata_core::py::read_table` (borrowing its arrays), runs one operation of
//! `flightdata_core::tab::TabView` and gives the result as a `TableData`: the arrays of a new
//! table and the time range its labels are clipped to. Nothing here is logic; the semantics are
//! those of `Table` and are tested against its numpy code.
//!
//! The arguments after the table: the `layout` (which attribute holds each construct and how it
//! is interpolated), and the names of the extra columns the table carries. `labels` reads the
//! label groups too and gives them clipped, as scoring has them (names, starts and stops: no
//! sublabels). The Python Table keeps its labels as Python objects, with their sublabels, and clips
//! them to the range with the label operations of `labels.rs` (this crate's `labels` module).

use flightdata_core::py::{read_table, ConSpec, Labels, PyTable, TableRequest};
use flightdata_core::state::{Error, Extra, Iloc, Kind};
use flightdata_core::tab::{Tab, TabView};
use numpy::ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

pyo3::create_exception!(
    flightdata._rs,
    Unsupported,
    PyValueError,
    "The kernels do not take these inputs (times outside the table, NaN in a construct); Table raises or computes it in Python."
);

/// The Python exception of a table error, by its kind.
pub(crate) fn err(e: Error) -> PyErr {
    match e.kind {
        Kind::Value => PyValueError::new_err(e.msg),
        Kind::Index => PyIndexError::new_err(e.msg),
        Kind::Unsupported => Unsupported::new_err(e.msg),
    }
}

/// How a class of Table is read: the attribute that holds each construct after time, and how it
/// is interpolated (1 linear, 2 slerp).
#[pyclass(frozen, module = "flightdata._rs")]
pub struct TableLayout {
    cons: Vec<ConSpec>,
}

#[pymethods]
impl TableLayout {
    #[new]
    fn new(attrs: Vec<String>, kinds: Vec<u8>) -> PyResult<Self> {
        if attrs.len() != kinds.len() {
            return Err(PyValueError::new_err("a kind for each attribute"));
        }
        if kinds.iter().any(|&k| k != flightdata_core::tab::LINEAR && k != flightdata_core::tab::SLERP) {
            return Err(PyValueError::new_err("an interpolation is 1 (linear) or 2 (slerp)"));
        }
        Ok(TableLayout { cons: attrs.into_iter().zip(kinds).map(|(attr, kind)| ConSpec { attr, kind, width: None }).collect() })
    }
}

/// A table as `flightdata_core` computed it: the arrays to build a Python table from (moved into
/// numpy without a copy), and the time range its labels are clipped to.
#[pyclass(frozen, module = "flightdata._rs")]
pub struct TableData {
    len: usize,
    time: Py<PyArray2<f64>>,
    cons: Vec<Option<Py<PyArray2<f64>>>>,
    extra: Py<PyDict>,
    span: Option<(f64, f64)>,
    labels: Vec<(String, Vec<(String, f64, f64)>)>,
}

fn matrix<'py>(py: Python<'py>, data: Vec<f64>, rows: usize, cols: usize) -> Bound<'py, PyArray2<f64>> {
    Array2::from_shape_vec((rows, cols), data).expect("row-major rows").into_pyarray(py)
}

fn extra_array<'py>(py: Python<'py>, e: Extra) -> Bound<'py, PyAny> {
    if e.vector {
        Array1::from(e.data).into_pyarray(py).into_any()
    } else {
        let n = e.data.len().checked_div(e.width).unwrap_or(0);
        matrix(py, e.data, n, e.width).into_any()
    }
}

impl TableData {
    fn new(py: Python<'_>, tab: Tab) -> PyResult<Self> {
        let n = tab.len();
        let time = tab.t.iter().zip(&tab.dt).flat_map(|(&t, &dt)| [t, dt]).collect();
        let extra = PyDict::new(py);
        for e in tab.extra {
            extra.set_item(&*e.name.clone(), extra_array(py, e))?;
        }
        Ok(TableData {
            len: n,
            time: matrix(py, time, n, 2).unbind(),
            cons: tab.cons.into_iter().map(|m| m.map(|m| matrix(py, m.data, n, m.cols).unbind())).collect(),
            extra: extra.unbind(),
            span: tab.span,
            labels: tab
                .labels
                .iter()
                .map(|g| (g.name.to_string(), g.labels.iter().map(|l| (l.name.to_string(), l.start, l.stop)).collect()))
                .collect(),
        })
    }
}

#[pymethods]
impl TableData {
    fn __len__(&self) -> usize {
        self.len
    }

    /// (n, 2): t and dt.
    #[getter]
    fn time<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.time.bind(py).clone()
    }

    /// The constructs after time, in the layout's order: (n, width) arrays, None where the table
    /// had none or the operation dropped it (a spliced construct with a NaN row).
    #[getter]
    fn cons<'py>(&self, py: Python<'py>) -> Vec<Option<Bound<'py, PyArray2<f64>>>> {
        self.cons.iter().map(|m| m.as_ref().map(|m| m.bind(py).clone())).collect()
    }

    /// The extra columns by name, 1-D where they were.
    #[getter]
    fn extra<'py>(&self, py: Python<'py>) -> Bound<'py, PyDict> {
        self.extra.bind(py).clone()
    }

    /// The time range the labels were clipped to (first, last), None where the operation keeps
    /// the labels as they are.
    #[getter]
    fn span(&self) -> Option<(f64, f64)> {
        self.span
    }

    /// The label groups clipped to the span, if they were read: (group, [(label, start, stop)]).
    #[getter]
    fn labels(&self) -> Vec<(String, Vec<(String, f64, f64)>)> {
        self.labels.clone()
    }

    fn __repr__(&self) -> String {
        format!("TableData(len={}, constructs={})", self.len, self.cons.len())
    }
}

fn read<'py>(table: &Bound<'py, PyAny>, layout: &Bound<'py, TableLayout>, columns: Vec<String>, labels: bool) -> PyResult<PyTable<'py>> {
    let request = TableRequest {
        cons: layout.get().cons.clone(),
        extra: columns,
        labels: if labels { Labels::All } else { Labels::None },
    };
    read_table(table, &request)
}

fn data(py: Python<'_>, tab: Result<Tab, Error>) -> PyResult<TableData> {
    TableData::new(py, tab.map_err(err)?)
}

/// self[start:stop], a time slice: the recorded rows in it and the interpolated ends; where the
/// slice holds no recorded row, the table interpolated at its ends.
#[pyfunction]
#[pyo3(signature = (table, layout, start, stop, columns = Vec::new(), labels = false))]
pub fn table_slice_time(
    table: &Bound<'_, PyAny>, layout: &Bound<'_, TableLayout>, start: f64, stop: f64, columns: Vec<String>, labels: bool,
) -> PyResult<TableData> {
    data(table.py(), read(table, layout, columns, labels)?.view().slice_t(start, stop, true))
}

/// Table.iloc[rows] for a list of rows (see TabView::iloc_list).
#[pyfunction]
#[pyo3(signature = (table, layout, rows, columns = Vec::new(), labels = false))]
pub fn table_iloc_rows(
    table: &Bound<'_, PyAny>, layout: &Bound<'_, TableLayout>, rows: PyReadonlyArray1<'_, i64>, columns: Vec<String>, labels: bool,
) -> PyResult<TableData> {
    data(table.py(), read(table, layout, columns, labels)?.view().iloc_list(&rows.as_array().to_vec()))
}

/// Table.iloc[start:stop] (see TabView::iloc): whole positions select rows, fractional ones a
/// time slice between interpolated rows.
#[pyfunction]
#[pyo3(signature = (table, layout, start, stop, columns = Vec::new(), labels = false))]
pub fn table_iloc_slice(
    table: &Bound<'_, PyAny>, layout: &Bound<'_, TableLayout>, start: Option<f64>, stop: Option<f64>, columns: Vec<String>, labels: bool,
) -> PyResult<TableData> {
    data(table.py(), read(table, layout, columns, labels)?.view().iloc(&Iloc::Slice(start, stop), true))
}

/// Table.iloc[positions] for a list of positions, whole or fractional (see TabView::iloc_at).
#[pyfunction]
#[pyo3(signature = (table, layout, positions, columns = Vec::new(), labels = false))]
pub fn table_iloc_at(
    table: &Bound<'_, PyAny>, layout: &Bound<'_, TableLayout>, positions: PyReadonlyArray1<'_, f64>, columns: Vec<String>, labels: bool,
) -> PyResult<TableData> {
    data(table.py(), read(table, layout, columns, labels)?.view().iloc_at(&positions.as_array().to_vec()))
}

/// Table.interpolate(times), the labels unchanged (see TabView::interpolate).
#[pyfunction]
#[pyo3(signature = (table, layout, times, columns = Vec::new(), labels = false))]
pub fn table_interpolate(
    table: &Bound<'_, PyAny>, layout: &Bound<'_, TableLayout>, times: PyReadonlyArray1<'_, f64>, columns: Vec<String>, labels: bool,
) -> PyResult<TableData> {
    data(table.py(), read(table, layout, columns, labels)?.view().interpolate(&times.as_array().to_vec()))
}

/// Table[times] for an array of times, the labels sliced to the first and last time (see
/// TabView::at_times).
#[pyfunction]
#[pyo3(signature = (table, layout, times, columns = Vec::new(), labels = false))]
pub fn table_at_times(
    table: &Bound<'_, PyAny>, layout: &Bound<'_, TableLayout>, times: PyReadonlyArray1<'_, f64>, columns: Vec<String>, labels: bool,
) -> PyResult<TableData> {
    data(table.py(), read(table, layout, columns, labels)?.view().at_times(&times.as_array().to_vec()))
}

/// Table.splice(tables) (see TabView::splice).
#[pyfunction]
#[pyo3(signature = (tables, layout, columns = Vec::new(), labels = false))]
pub fn table_splice(
    tables: Vec<Bound<'_, PyAny>>, layout: &Bound<'_, TableLayout>, columns: Vec<String>, labels: bool,
) -> PyResult<TableData> {
    if tables.is_empty() {
        return Err(PyValueError::new_err("no tables to splice"));
    }
    let read_all = tables.iter().map(|t| read(t, layout, columns.clone(), labels)).collect::<PyResult<Vec<_>>>()?;
    let views: Vec<TabView> = read_all.iter().map(PyTable::view).collect();
    data(layout.py(), TabView::splice(&views))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<TableLayout>()?;
    m.add_class::<TableData>()?;
    m.add("Unsupported", m.py().get_type::<Unsupported>())?;
    m.add_function(wrap_pyfunction!(table_slice_time, m)?)?;
    m.add_function(wrap_pyfunction!(table_iloc_rows, m)?)?;
    m.add_function(wrap_pyfunction!(table_iloc_slice, m)?)?;
    m.add_function(wrap_pyfunction!(table_iloc_at, m)?)?;
    m.add_function(wrap_pyfunction!(table_interpolate, m)?)?;
    m.add_function(wrap_pyfunction!(table_at_times, m)?)?;
    m.add_function(wrap_pyfunction!(table_splice, m)?)?;
    Ok(())
}
