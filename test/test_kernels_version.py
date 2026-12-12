"""flightdata and geometry each link their own copy of geometry-kernels; importing flightdata fails
if the two extensions were built from different kernels (FCScoreFuture docs/plans/rust-engine.md,
rule 9). The reports are `crate=version` items from the kernels' build.rs."""
import subprocess
import sys

import pytest
from flightdata import _rs, kernels
from geometry import _rs as geometry_rs


def test_both_extensions_report_the_same_geometry_kernels():
    assert kernels.parse(_rs.KERNELS_VERSION)["geometry-kernels"] == kernels.parse(geometry_rs.KERNELS_VERSION)["geometry-kernels"]
    assert kernels.disagreements(_rs.KERNELS_VERSION, geometry_rs.KERNELS_VERSION) == {}


def test_parse():
    assert kernels.parse("a=0.1.0+ab;b=1.0.0+cd") == {"a": "0.1.0+ab", "b": "1.0.0+cd"}


def test_disagreements_name_the_crate_and_both_versions():
    assert kernels.disagreements("a=1;b=2", "a=1") == {}
    assert kernels.disagreements("a=1", "a=2") == {"a": ("1", "2")}
    assert kernels.disagreements("b=1", "a=2") == {"a": (None, "2")}


def test_check_passes_when_the_versions_agree():
    kernels.check_kernels_version()


def test_check_raises_an_import_error_when_they_differ(monkeypatch):
    monkeypatch.setattr(geometry_rs, "KERNELS_VERSION", "geometry-kernels=0.1.0+0000000000000000")
    with pytest.raises(ImportError, match="geometry-kernels") as e:
        kernels.check_kernels_version()
    assert "0.1.0+0000000000000000" in str(e.value)
    assert "Rebuild" in str(e.value)


def test_a_fresh_interpreter_refuses_to_import_flightdata():
    """The real import path: geometry's extension reports other kernels before flightdata is first
    imported."""
    code = (
        "import geometry._rs as g\n"
        "g.KERNELS_VERSION = 'geometry-kernels=0.1.0+0000000000000000'\n"
        "import flightdata\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert r.returncode != 0
    assert "ImportError" in r.stderr
    assert "geometry-kernels" in r.stderr
