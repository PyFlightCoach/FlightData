"""Which Rust kernels the extensions were built with (docs/plans/rust-engine.md, rule 9).

`geometry._rs`, `flightdata._rs` and `scoring_core._rs` each link their own copy of the kernel
crates (geometry-kernels, flightdata-core) and each reports what it was built with as
`KERNELS_VERSION`: `crate=version` items joined by `;`, a version being the crate's version and a
hash of its sources. Two extensions that report different versions of a crate they share would give
different bits for the same State, so importing `flightdata` (against geometry) and
`scoring_core` (against both) fails if they differ.
"""
from geometry import _rs as _geometry_rs

from . import _rs


def parse(report: str) -> dict[str, str]:
    """`geometry-kernels=0.1.0+ab12;flightdata-core=0.1.0+cd34` as {crate: version}."""
    return dict(item.split("=", 1) for item in report.split(";") if item)


def disagreements(own: str, other: str) -> dict[str, tuple[str | None, str]]:
    """The crates `other` reports that `own` was not built with the same version of:
    {crate: (own version or None, other version)}."""
    mine = parse(own)
    return {crate: (mine.get(crate), v) for crate, v in parse(other).items() if mine.get(crate) != v}


def check_kernels_version() -> None:
    """Raise an ImportError if flightdata._rs and geometry._rs were built from different
    geometry-kernels. Rebuild both (`uv sync --all-packages --locked --group test`) when it does."""
    bad = disagreements(_rs.KERNELS_VERSION, _geometry_rs.KERNELS_VERSION)
    if bad:
        detail = "; ".join(f"{crate}: flightdata._rs {own}, geometry._rs {other}" for crate, (own, other) in bad.items())
        raise ImportError(
            f"flightdata._rs and geometry._rs were built from different kernels ({detail}). "
            "Rebuild pfc-geometry and flightdata together (uv sync --all-packages --locked --group test)."
        )
