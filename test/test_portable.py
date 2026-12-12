"""The core crate stays free of Python (FCScoreFuture docs/plans/rust-engine.md, rule 11).

rust/core (flightdata-core) is the State model and the Table kernels and must build for wasm32 and
aarch64; rust/py is the Python binding module. The one place the core meets Python is `src/py.rs`,
the function that reads a Python State (rule 3), behind the optional `py` feature: PyO3 and numpy
are optional dependencies enabled only by that feature, which is not a default one, and only
`py.rs` uses them. This checks the core's manifest and sources without building anything; the full
check, a build for both targets without the feature, is scripts/check_rust_portable.py in the
workspace root.
"""
import tomllib
from pathlib import Path

CORE = Path(__file__).resolve().parent.parent / "rust" / "core"
FORBIDDEN = ("pyo3", "numpy")
PY_MODULE = "py.rs"


def _manifest():
    return tomllib.loads((CORE / "Cargo.toml").read_text())


def _dependencies(manifest) -> dict:
    sections = [manifest.get("dependencies", {})]
    sections += [t.get("dependencies", {}) for t in manifest.get("target", {}).values()]
    return {name: dep for section in sections for name, dep in section.items()}


def test_core_depends_on_no_python_crate_unless_optional_behind_the_py_feature():
    manifest = _manifest()
    python_deps = {n: d for n, d in _dependencies(manifest).items() if n.startswith(FORBIDDEN)}
    assert python_deps, "the py feature has nothing to enable"
    assert all(isinstance(d, dict) and d.get("optional") is True for d in python_deps.values()), python_deps
    features = manifest.get("features", {})
    assert "py" in features and "default" not in features, features
    enabled_by = {f for f, members in features.items() for m in members if m.removeprefix("dep:") in python_deps}
    assert enabled_by == {"py"}, enabled_by


def test_core_sources_use_no_python_crate_outside_the_py_module():
    used = [
        (path.name, line.strip())
        for path in sorted((CORE / "src").rglob("*.rs"))
        if path.name != PY_MODULE
        for line in path.read_text().splitlines()
        if any(f"{name}::" in line for name in FORBIDDEN) and not line.lstrip().startswith("//")
    ]
    assert not used, used
    # and the module is compiled only with the feature
    lib = (CORE / "src" / "lib.rs").read_text()
    assert '#[cfg(feature = "py")]\npub mod py;' in lib


def test_core_is_publishable_with_versioned_path_dependencies():
    """crates.io wants a version, a license and a description, and a version on every path
    dependency (decision D1)."""
    package = _manifest()
    meta = package["package"]
    assert meta.get("publish") is not False
    assert meta["version"] and meta["license"] and meta["description"]
    for name, dep in package["dependencies"].items():
        if isinstance(dep, dict) and "path" in dep:
            assert dep.get("version"), name
