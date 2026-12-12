//! flightdata-core: the Table kernels of FlightData (FCScoreFuture docs/plans/rust-engine.md).
//! Plain Rust: no Python, no threads, files or clock, so it builds for wasm32 and aarch64 (rule
//! 11). The Python binding module is the `flightdata-py` crate beside it.
//!
//! The kernels follow the pandas and numpy code of `flightdata.base.table.Table` operation by
//! operation; the row maths they share with geometry is `geometry-kernels`.

pub mod table;

/// The version of this crate: the crate version and a hash of its sources (build.rs).
pub const VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), "+", env!("FLIGHTDATA_CORE_SOURCE_HASH"));

/// The versions of the kernel crates a binding was built with, `crate=version` joined by `;`:
/// geometry-kernels and flightdata-core. `geometry._rs`, `flightdata._rs` and `scoring_core._rs`
/// each report their own (`KERNELS_VERSION`), and importing `scoring_core` fails if a crate's
/// version differs between them (docs/plans/rust-engine.md, rule 9).
pub fn kernels_version() -> String {
    format!("geometry-kernels={};flightdata-core={}", geometry_kernels::VERSION, VERSION)
}
