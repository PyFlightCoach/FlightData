"""The hand written stub `flightdata/_rs.pyi` against the extension it describes (FCScoreFuture
docs/plans/rust-engine.md, rule 3): every public name of `flightdata._rs` is in the stub and the
stub holds no other, and each function takes the parameters the runtime signature gives (names,
and which have defaults). Types are not checked here (pyright reads the stub); this keeps the stub
from drifting from what the Rust binding exports."""
import ast
import re
from pathlib import Path

import flightdata
import pytest
from flightdata import _rs

STUB = Path(flightdata.__file__).with_name("_rs.pyi")
TREE = ast.parse(STUB.read_text())

FUNCTIONS = {n.name: n for n in TREE.body if isinstance(n, ast.FunctionDef)}
CLASSES = {n.name: n for n in TREE.body if isinstance(n, ast.ClassDef)}
VALUES = {n.target.id for n in TREE.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}
RUNTIME = {n for n in dir(_rs) if not (n.startswith("__") and n.endswith("__"))}


def stub_params(fn: ast.FunctionDef) -> tuple[list[str], set[str]]:
    a = fn.args
    pos = a.posonlyargs + a.args
    return [p.arg for p in pos], {p.arg for p in pos[len(pos) - len(a.defaults):]}


def runtime_params(f) -> tuple[list[str], set[str]]:
    sig = f.__text_signature__
    assert sig is not None, f
    return stub_params(ast.parse(f"def f{sig}: ...").body[0])


def test_stub_file_ships():
    assert STUB.is_file()
    assert STUB.with_name("py.typed").is_file()


def test_every_runtime_name_is_in_the_stub_and_vice_versa():
    stubbed = set(FUNCTIONS) | set(CLASSES) | VALUES
    assert RUNTIME - stubbed == set(), "in flightdata._rs but not in _rs.pyi"
    assert stubbed - RUNTIME == set(), "in _rs.pyi but not in flightdata._rs"


@pytest.mark.parametrize("name", sorted(FUNCTIONS))
def test_function_parameters(name):
    assert callable(getattr(_rs, name))
    assert stub_params(FUNCTIONS[name]) == runtime_params(getattr(_rs, name)), name


def test_state_data_properties():
    """The properties of StateData in the stub are the getters of the class."""
    stub = {n.name for n in CLASSES["StateData"].body if isinstance(n, ast.FunctionDef) and not n.name.startswith("__")}
    runtime = {n for n in dir(_rs.StateData) if not n.startswith("__")}
    assert stub == runtime


def test_unsupported_is_a_value_error():
    assert issubclass(_rs.Unsupported, ValueError)
    assert "Unsupported" in CLASSES


def test_kernels_version():
    """The kernel crates the extension was built with: geometry-kernels and flightdata-core, each
    the crate version and a hash of its sources (the build.rs of each)."""
    assert VALUES == {"KERNELS_VERSION"}
    assert isinstance(_rs.KERNELS_VERSION, str)
    version = r"\d+\.\d+\.\d+\+[0-9a-f]{16}"
    assert re.fullmatch(rf"geometry-kernels={version};flightdata-core={version}", _rs.KERNELS_VERSION), _rs.KERNELS_VERSION
