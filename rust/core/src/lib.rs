//! flightdata-core: the State model and the Table kernels of FlightData (FCScoreFuture
//! docs/plans/rust-engine.md). Plain Rust: no Python, no threads, files or clock, so it builds
//! for wasm32 and aarch64 (rule 11); only the optional `py` feature, which reads a Python table
//! or State, uses PyO3 and numpy. The Python binding module is the `flightdata-py` crate beside it.
//!
//! `tab` is the slicing semantics of `Table` on any table (time, constructs, extra columns,
//! labels), `state` the typed State of scoring on top of it, and `table` the kernels they are built
//! on. They follow the pandas and numpy code of `flightdata.base.table.Table`
//! operation by operation; the row maths they share with geometry is `geometry-kernels`.

pub mod labels;
pub mod state;
pub mod tab;
pub mod table;

/// Reading a Python State into a `StateView` (the `py` feature: PyO3 and numpy, so off for the
/// portable build).
#[cfg(feature = "py")]
pub mod py;

/// The version of this crate: the crate version and a hash of its sources (build.rs).
pub const VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), "+", env!("FLIGHTDATA_CORE_SOURCE_HASH"));

/// The versions of the kernel crates a binding was built with, `crate=version` joined by `;`:
/// geometry-kernels and flightdata-core. `geometry._rs`, `flightdata._rs` and `scoring_core._rs`
/// each report their own (`KERNELS_VERSION`), and importing `scoring_core` fails if a crate's
/// version differs between them (docs/plans/rust-engine.md, rule 9).
pub fn kernels_version() -> String {
    format!("geometry-kernels={};flightdata-core={}", geometry_kernels::VERSION, VERSION)
}
