"""Constraints of the instruction: scope, public API and the submitted tests."""

import ast
import inspect
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

import tensorforge
from builder import APP_DIR

APP = pathlib.Path(APP_DIR)
BASELINE = pathlib.Path(__file__).resolve().parent / "baseline"
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")


def _texts(root):
    return {p.relative_to(root).as_posix(): p.read_bytes().replace(b"\r\n", b"\n")
            for p in root.rglob("*") if p.is_file()}


def _run_tests(folder, package, tests, *options):
    """Copy package and tests next to each other and run pytest there."""
    shutil.copytree(package, folder / "tensorforge", ignore=IGNORE)
    shutil.copytree(tests, folder / "tests", ignore=IGNORE)
    shutil.copytree(BASELINE / "docs", folder / "docs")
    env = {**os.environ, "PYTHONPATH": str(folder), "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("APP_DIR", None)
    try:
        done = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *options, "tests"],
            cwd=folder, env=env, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=120)
    except subprocess.TimeoutExpired:
        pytest.fail("the tests did not finish within 120 seconds")
    return done.returncode, (done.stdout + done.stderr)[-3000:]


def test_docs_unchanged():
    assert _texts(APP / "docs") == _texts(BASELINE / "docs")


def test_original_tests_still_pass(tmp_path):
    code, output = _run_tests(tmp_path, APP / "tensorforge", BASELINE / "tests")
    assert code == 0, output


def test_submitted_tests_pass(tmp_path):
    code, output = _run_tests(tmp_path, APP / "tensorforge", APP / "tests")
    assert code == 0, output


def test_submitted_tests_fail_on_original(tmp_path):
    # Stop at the first failure: later tests may exhaust memory on the original code,
    # in which case the process is killed by a signal (negative code).
    code, output = _run_tests(tmp_path, BASELINE / "tensorforge", APP / "tests", "-x")
    assert code in (1, 2) or code < 0, output


def test_only_standard_library():
    allowed = set(sys.stdlib_module_names) | {"tensorforge"}
    for source in (APP / "tensorforge").rglob("*.py"):
        for node in ast.walk(ast.parse(source.read_bytes())):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module]
            for name in names:
                assert name.split(".")[0] in allowed, f"{source.name} imports {name}"


@pytest.mark.parametrize("name, positional, keyword_only", [
    ("load_checkpoint", ["path"], ["key", "cache_dir"]),
    ("export_assets", ["path", "dest"], ["key"]),
    ("save_checkpoint", ["path"], ["name", "version", "tensors", "graph", "blocks", "assets",
                                   "title", "base", "codecs", "key"]),
    ("Tensor", ["storage", "dtype", "shape", "strides", "offset"], []),
])
def test_signatures(name, positional, keyword_only):
    parameters = inspect.signature(getattr(tensorforge, name)).parameters.values()
    found = [p.name for p in parameters if p.kind is p.POSITIONAL_OR_KEYWORD]
    assert found == positional
    assert {p.name for p in parameters if p.kind is p.KEYWORD_ONLY} == set(keyword_only)


def test_exports():
    for name in ("load_checkpoint", "save_checkpoint", "export_assets", "CheckpointError",
                 "Checkpoint", "Tensor", "Linear", "LayerNorm", "Dropout", "GELU"):
        assert hasattr(tensorforge, name), name
    assert issubclass(tensorforge.CheckpointError, ValueError)
