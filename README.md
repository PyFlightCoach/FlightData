## FlightData
This repo is contains a set of datastructures and tools for handling flight log data.

### Flight 
The Flight object represents the data logged by a flight controller. The class wraps a pandas dataframe which is indexed on a single time axis. Where data is logged at different rates for different sensors it is mapped to the closest time index. Attribute access provides individual columns or sets of columns in the groups defined in Fields. Item access subsets the data in the time axis. 

#### MAVLink telemetry
`Flight.from_tlog(path)` reads a MAVLink telemetry log (a Mission Planner `.tlog`), and `MavlinkListener("udpin:0.0.0.0:14550")` listens to a live stream (Mission Planner's MAVLink mirror, SITL or MAVProxy) into a growing `MavlinkRecord`, whose `flight()` is the record so far as a `Flight` (`flightdata.flight.mavlink`). Telemetry has fewer signals at lower rates than a DataFlash log; the module docstring lists what it gives. The listener only listens: it sends nothing to the vehicle.

### Table
The Table is the base type for most of the datastructures. It allows attribute access to individual columns. Attribute access is also available to return basic entities subclassed from the base type in the pfc-geometry package. For example in the state object table.x provides the x position, table.pos provides a Point representing the xyz position. columns that are not represented by geometric base types are considered to be labels for the data.

### State
The State object is a table representing the position and orientation of the aircraft along with their derivatives, it can be constructed from a Flight or from scratch by extrapolating in lines or around arcs. Many tools are provided to manipulate the data. The position and attitude are in a reference frame (with Z up), the derivatives move with the aircraft in either the body, wind, stability or track (like the wind axis but with no wind) frame.  


Further documentation will be provided here: https://pfcdocumentation.readthedocs.io/pyflightcoach/flightdata.html


### Log scripts

`collect_logs` copies the logs from a memory card (`/media/` by default, or `-f`) into a folder for each date, in the current folder or `-o` (or `$FLIGHT_LOG_DIR`). It never changes the card or overwrites a saved log. `-n` only shows what it would copy.

`flightline` writes a flight line (`.f3a`) from a log in which a switch (channel 6, or `-i`) was held on at the pilot position and then at the centre: `flightline -p 12`. `-c` takes the centre from a second log, and `-d` a heading in degrees.

Install both with `uv tool install "flightdata[dataflash] @ git+https://github.com/PyFlightCoach/FlightData.git"`.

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

