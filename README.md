## FlightData
This repo is contains a set of datastructures and tools for handling flight log data.

### Flight 
The Flight object represents the data logged by a flight controller. The class wraps a pandas dataframe which is indexed on a single time axis. Where data is logged at different rates for different sensors it is mapped to the closest time index. Attribute access provides individual columns or sets of columns in the groups defined in Fields. Item access subsets the data in the time axis. 

### Table
The Table is the base type for most of the datastructures. It allows attribute access to individual columns. Attribute access is also available to return basic entities subclassed from the base type in the pfc-geometry package. For example in the state object table.x provides the x position, table.pos provides a Point representing the xyz position. columns that are not represented by geometric base types are considered to be labels for the data.

### State
The State object is a table representing the position and orientation of the aircraft along with their derivatives, it can be constructed from a Flight or from scratch by extrapolating in lines or around arcs. Many tools are provided to manipulate the data. The position and attitude are in a reference frame (with Z up), the derivatives move with the aircraft in either the body, wind, stability or track (like the wind axis but with no wind) frame.  


Further documentation will be provided here: https://pfcdocumentation.readthedocs.io/pyflightcoach/flightdata.html


### Rust extension

The Table's time slices (`Table.__getitem__` with a slice, `Table.slice_time`), interpolation
(`Table.interpolate`, `Table[times]`), `Table.splice` and `Table.iloc` run in Rust, for every kind of
table (`State`, `Environment`, `Flow`, ...): `rust/` is a Cargo workspace, built by maturin as
`flightdata._rs`. `rust/core` is the crate `flightdata-core`, plain Rust with no Python (it builds
for wasm32 and aarch64) that builds on geometry's `geometry-kernels`; `rust/py` is the binding module,
conversions only, typed by `src/flightdata/_rs.pyi`. The Python Table keeps its numpy data, its
labels and its API; one call reads the table's arrays without copying them and returns the new
table's arrays and the time range its labels are clipped to. A `State` backed by splines slices only
its time in Rust, and `State.splice` of such States stays in Python. `test/numpy_reference.py` holds
the numpy code the Rust replaced, which the tests compare it with bit for bit. Importing
`flightdata` fails if `flightdata._rs` and `geometry._rs` were built from different geometry kernels
(`flightdata.kernels`): rebuild both together.

Installing from source, including `uv sync` in the workspace, needs a Rust toolchain (`rustup`,
Rust 1.85 or later), and the workspace's `pfc-geometry` checkout beside this package
(`../geometry`, the path dependency of `flightdata-core`). `uv sync` rebuilds the extension when a
file under `rust/` or in the geometry kernels changes.

### Installation

```bash
    pip install flightdata
    # or to include ardupilot dataflash log parsing capability:
    pip install flightdata[dataflash]
```

### Setup from source

```bash
    pip install .
```

