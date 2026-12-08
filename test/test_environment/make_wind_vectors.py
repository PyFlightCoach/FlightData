"""Write test/data/wind_vectors.json: manoeuvre winds as the analysis server sends them
and the flight wind FlightData combines from them. DBUpdater, ExternalAPI and the client
keep copies and check their own combination against it. Run from the FlightData folder:

    python test/test_environment/make_wind_vectors.py
"""

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from test_wind_estimate import synthetic_state  # noqa: E402

from flightdata import WindSums  # noqa: E402


def output(st) -> dict:
    sums = WindSums.from_state(st)
    x, y = sums.solve()
    return dict(x=float(x), y=float(y), confidence=sums.confidence, npoints=len(st), sums=sums.to_dict())


def expected(winds: list[dict]) -> dict | None:
    parts = [s for s in (WindSums.from_output(w) for w in winds) if s is not None]
    if not parts:
        return None
    total = WindSums.combine(parts)
    x, y = (float(v) for v in total.solve())
    return dict(
        x=x,
        y=y,
        speed_ms=math.hypot(x, y),
        direction_deg=math.degrees(math.atan2(y, x)) % 360,
        confidence=total.confidence,
    )


along = output(synthetic_state([(0, 0)], leg_s=6))  # sees only the wind across the box
vertical = output(synthetic_state([(0, 0), (0, 90), (180, 0)], leg_s=3))
turn = output(synthetic_state([(0, 0), (180, 0)], leg_s=3))
older = [
    dict(x=3.1, y=-1.2, confidence=0.4, npoints=400),
    dict(x=2.5, y=-0.8, confidence=0.3, npoints=300),
    dict(x=9.0, y=9.0, confidence=0.0, npoints=100),  # no confidence: left out
]

cases = {
    "sums": [along, vertical, turn],
    "one_line": [along],
    "mixed": [along, turn, older[0]],
    "older": older,
    "none": [older[2], dict(x=0.0, y=0.0, confidence=0.0, npoints=0)],
}
vectors = {k: dict(manoeuvres=v, flight=expected(v)) for k, v in cases.items()}
(HERE.parent / "data" / "wind_vectors.json").write_text(json.dumps(vectors, indent=1) + "\n")
print({k: v["flight"] for k, v in vectors.items()})
