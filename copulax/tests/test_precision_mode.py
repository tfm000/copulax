"""Tests of the precision mode of the test run and of ``run_isolated``.

The suite runs in float64 unless ``COPULAX_TEST_PRECISION`` asks for
float32.  ``_precision.py`` reads that variable, ``conftest.py`` sets
``jax_enable_x64`` from it, deselects the tests of the other mode and stops
the run when a test module has changed the flag while it was collected, and
``_isolated.py`` runs a snippet in a fresh interpreter at a chosen
precision.

Two tests start a pytest run in a child process, because what they check is
the behaviour of a whole run: the exit code, the message and the fact that no
test was started.  Each child run selects one test of this module that starts
no child run itself, so a run that failed to stop can never start another
generation of runs.  The child runs inherit whatever xdist variables the
worker they are started from has, and both must pass from a serial run and
from a run under ``-n 2``.

Nothing in this module carries ``slow`` or ``heavy``: each test costs
seconds, and the module is part of the light tier.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from copulax.tests._isolated import REPO_ROOT, run_isolated

SNIPPET = "import jax.numpy as jnp\nresult = {'dtype': str(jnp.asarray(1.0).dtype)}"

#: The one test a child run selects.  It reads the flag and starts no child
#: run, so a child run that does not stop at collection ends in a plain pass
#: instead of starting runs of its own.
_CHILD_TARGET = "copulax/tests/test_precision_mode.py::test_float64_mode_has_x64_on"

#: Precision of every child run, and the value of ``jax_enable_x64`` it must
#: have when its collection ends.
_CHILD_PRECISION = "float64"
_CHILD_X64 = _CHILD_PRECISION == "float64"

#: Seconds a child run may take before the test fails.
_CHILD_TIMEOUT = 120.0

#: What the output of a run that was stopped because a test module changed
#: ``jax_enable_x64`` during collection must contain.
_STOP_MESSAGE = "a test module changed jax_enable_x64 during collection"


def _run_child_pytest(
    environment: dict[str, str], arguments: list[str]
) -> subprocess.CompletedProcess[str]:
    """Run a pytest session over ``_CHILD_TARGET`` in a child process.

    The child starts from the repository root, whatever the directory of
    this run is, with ``JAX_ENABLE_X64`` removed from its environment, and
    with its standard error merged into its standard output.

    Parameters
    ----------
    environment : dict of str to str
        Variables set in the child's environment, over a copy of this
        process's own.
    arguments : list of str
        Command-line arguments appended after ``-m "not slow" -q``.

    Returns
    -------
    subprocess.CompletedProcess
        The finished child run, with its combined output in ``stdout``.
    """
    child_environment = {
        name: value for name, value in os.environ.items() if name != "JAX_ENABLE_X64"
    }
    child_environment["PYTHONIOENCODING"] = "utf-8"
    child_environment.update(environment)
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            _CHILD_TARGET,
            "-m",
            "not slow",
            "-q",
            "-p",
            "no:cacheprovider",
            *arguments,
        ],
        cwd=REPO_ROOT,
        env=child_environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=_CHILD_TIMEOUT,
        check=False,
    )


def _write_flip_plugin(directory: Path, marker: Path) -> str:
    """Write a pytest plugin that changes ``jax_enable_x64`` during collection.

    The plugin sets the flag to the opposite of ``_CHILD_X64`` as each test
    module starts to be collected, which is what a test module that switches
    the precision at import time does.  It also appends the node id of every
    test that starts to ``marker``.

    Parameters
    ----------
    directory : pathlib.Path
        Directory the plugin module is written to; it must be on the child's
        ``PYTHONPATH``.
    marker : pathlib.Path
        File the plugin appends to; it exists only if a test was started.

    Returns
    -------
    str
        The module name to pass to ``-p``.
    """
    name = "flip_x64_plugin"
    source = textwrap.dedent(
        f"""\
        import jax
        import pytest

        FLIPPED_X64 = {not _CHILD_X64!r}
        MARKER = {str(marker)!r}


        def pytest_collectstart(collector):
            if isinstance(collector, pytest.Module):
                jax.config.update("jax_enable_x64", FLIPPED_X64)


        def pytest_runtest_logstart(nodeid, location):
            with open(MARKER, "a", encoding="utf-8") as handle:
                handle.write(nodeid + "\\n")
        """
    )
    (directory / f"{name}.py").write_text(source, encoding="utf-8")
    return name


def test_float64_mode_has_x64_on():
    """The default run has ``jax_enable_x64`` on and float64 as the default dtype."""
    assert jax.config.jax_enable_x64 is True
    assert jnp.asarray(1.0).dtype == jnp.float64


@pytest.mark.float32
def test_float32_mode_has_x64_off():
    """A float32 run has ``jax_enable_x64`` off and float32 as the default dtype."""
    assert jax.config.jax_enable_x64 is False
    assert jnp.asarray(1.0).dtype == jnp.float32


def test_run_isolated_sets_precision():
    """A snippet sees the precision it was asked for, whatever this run uses."""
    assert run_isolated(SNIPPET, x64=False) == {"dtype": "float32"}
    assert run_isolated(SNIPPET, x64=True) == {"dtype": "float64"}


def test_run_isolated_reports_failure():
    """A snippet that raises makes ``run_isolated`` raise with the traceback."""
    with pytest.raises(RuntimeError, match="ZeroDivisionError"):
        run_isolated("1 / 0", x64=True)


@pytest.mark.parametrize(
    "extra_arguments",
    [
        pytest.param([], id="serial"),
        pytest.param(["-n", "2", "--dist", "loadscope"], id="xdist"),
    ],
)
def test_flag_change_during_collection_stops_the_session(tmp_path, extra_arguments):
    """A module that changes the flag while collected ends the run with code 3.

    The run must stop with the message, in a serial run and under xdist
    alike, and must not start a test.
    """
    marker = tmp_path / "started_tests.txt"
    plugin = _write_flip_plugin(tmp_path, marker)
    python_path = os.pathsep.join(
        part for part in (str(tmp_path), os.environ.get("PYTHONPATH")) if part
    )

    result = _run_child_pytest(
        {"COPULAX_TEST_PRECISION": _CHILD_PRECISION, "PYTHONPATH": python_path},
        ["-p", plugin, *extra_arguments],
    )

    assert result.returncode == pytest.ExitCode.INTERNAL_ERROR, result.stdout
    assert _STOP_MESSAGE in result.stdout, result.stdout
    assert not marker.exists(), (
        f"a test was started after the flag changed:\n{result.stdout}"
    )


def test_unknown_precision_is_a_usage_error():
    """A precision that is neither float64 nor float32 ends the run with code 4."""
    result = _run_child_pytest({"COPULAX_TEST_PRECISION": "float16"}, [])

    assert result.returncode == pytest.ExitCode.USAGE_ERROR, result.stdout
    assert "COPULAX_TEST_PRECISION" in result.stdout, result.stdout
    assert "float16" in result.stdout, result.stdout
