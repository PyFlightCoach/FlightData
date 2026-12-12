"""The core crate stays free of Python (FCScoreFuture docs/plans/rust-engine.md, rule 11).

rust/core (flightdata-core) is the Table kernels and must build for wasm32 and aarch64; rust/py is
the Python binding module. This checks the core's manifest and sources without building anything;
the full check, a build for both targets, is scripts/check_rust_portable.py in the workspace root.
"""
import tomllib
from pathlib import Path

CORE = Path(__file__).resolve().parent.parent / "rust" / "core"
FORBIDDEN = ("pyo3", "numpy")


def test_core_depends_on_no_python_crate():
    manifest = tomllib.loads((CORE / "Cargo.toml").read_text())
    sections = [manifest.get("dependencies", {})]
    sections += [t.get("dependencies", {}) for t in manifest.get("target", {}).values()]
    deps = {name for section in sections for name in section}
    assert not [d for d in deps if d.startswith(FORBIDDEN)], deps


def test_core_sources_use_no_python_crate():
    used = [
        (path.name, line.strip())
        for path in sorted((CORE / "src").rglob("*.rs"))
        for line in path.read_text().splitlines()
        if any(f"{name}::" in line for name in FORBIDDEN) and not line.lstrip().startswith("//")
    ]
    assert not used, used


def test_core_is_publishable_with_versioned_path_dependencies():
    """crates.io wants a version, a license and a description, and a version on every path
    dependency (decision D1)."""
    package = tomllib.loads((CORE / "Cargo.toml").read_text())
    meta = package["package"]
    assert meta.get("publish") is not False
    assert meta["version"] and meta["license"] and meta["description"]
    for name, dep in package["dependencies"].items():
        assert isinstance(dep, dict) and "path" in dep and dep.get("version"), name
