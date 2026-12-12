//! flightdata._rs: the Python binding module of flightdata-core (FCScoreFuture
//! docs/plans/rust-engine.md, rule 2). Conversions only: a Python table in (read without
//! copying by `flightdata_core::py::read_table`), the arrays and label range of the new table
//! out; the operations are in `flightdata-core`, shared with ScoringCore.

use pyo3::prelude::*;

mod labels;
mod table;

#[pymodule]
fn _rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // the kernels this extension was built with; flightdata and scoring_core refuse to import
    // if another extension's differ
    m.add("KERNELS_VERSION", flightdata_core::kernels_version())?;
    labels::register(m)?;
    table::register(m)
}
