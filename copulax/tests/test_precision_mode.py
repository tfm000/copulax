"""Tests of the precision mode of the test run and of ``run_isolated``.

The suite runs in float64 unless ``COPULAX_TEST_PRECISION`` asks for
float32.  ``_precision.py`` reads that variable.  ``conftest.py`` refuses
to load if a copulax module other than the few it lists was imported before
it, sets ``jax_enable_x64`` from the variable, deselects the tests of the
other mode, stops the run when a test module has changed the flag while it
was collected, and makes a test after which the flag is no longer the run's
an error.  ``_isolated.py`` runs a snippet in a fresh interpreter at a
chosen precision.

Some tests start a pytest run in a child process, because what they check
is the behaviour of a whole run: the exit code, the message, which tests
were selected and whether any was started.  A child run selects only
``test_float64_mode_has_x64_on``, ``test_float32_mode_has_x64_off`` or both,
and neither starts a child run itself, so a run that failed to stop can
never start another generation of runs.  The child runs inherit whatever
xdist variables the worker they are started from has, and they must pass
from a serial run and from a run under ``-n 2``.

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

from copulax.tests._isolated import REPO_ROOT, child_environment, run_isolated
from copulax.tests._precision import X64

SNIPPET = "import jax.numpy as jnp\nresult = {'dtype': str(jnp.asarray(1.0).dtype)}"

#: The test a child run selects by default.  It reads the flag and starts no
#: child run, so a child run that does not stop at collection ends in a plain
#: pass instead of starting runs of its own.
_CHILD_TARGET = "copulax/tests/test_precision_mode.py::test_float64_mode_has_x64_on"

#: The test a child run in float32 mode keeps.  It too starts no child run.
_CHILD_TARGET_FLOAT32 = (
    "copulax/tests/test_precision_mode.py::test_float32_mode_has_x64_off"
)

#: Precision of the child runs that are to stop at collection, and the value
#: of ``jax_enable_x64`` it must have when their collection ends.
_CHILD_PRECISION = "float64"
_CHILD_X64 = _CHILD_PRECISION == "float64"

#: Seconds a child run may take before the test fails.
_CHILD_TIMEOUT = 120.0

#: What the output of a run that was stopped because a test module changed
#: ``jax_enable_x64`` during collection must contain.
_STOP_MESSAGE = "a test module changed jax_enable_x64 during collection"


def _run_child_pytest(
    environment: dict[str, str],
    arguments: list[str],
    targets: tuple[str, ...] = (_CHILD_TARGET,),
) -> subprocess.CompletedProcess[str]:
    """Run a pytest session over ``targets`` in a child process.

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
    targets : tuple of str, optional
        Node ids the child run selects: ``_CHILD_TARGET``,
        ``_CHILD_TARGET_FLOAT32`` or both.  Default is ``_CHILD_TARGET``.

    Returns
    -------
    subprocess.CompletedProcess
        The finished child run, with its combined output in ``stdout``.
    """
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            *targets,
            "-m",
            "not slow",
            "-q",
            "-p",
            "no:cacheprovider",
            *arguments,
        ],
        cwd=REPO_ROOT,
        env=child_environment(environment),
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


@pytest.mark.parametrize(
    ("value", "kept", "dropped"),
    [
        pytest.param("float32", _CHILD_TARGET_FLOAT32, _CHILD_TARGET, id="float32"),
        pytest.param("", _CHILD_TARGET, _CHILD_TARGET_FLOAT32, id="empty"),
    ],
)
def test_precision_value_selects_its_tests(value, kept, dropped):
    """A run keeps the tests of its own precision and deselects the others.

    ``float32`` keeps only the test marked ``float32``; an empty value means
    the default, float64, and keeps only the unmarked test.  The kept test
    asserts the flag and the default dtype of its mode, so it passes only if
    the run's precision is the one its value names.
    """
    result = _run_child_pytest(
        {"COPULAX_TEST_PRECISION": value},
        ["-rA"],
        targets=(_CHILD_TARGET, _CHILD_TARGET_FLOAT32),
    )

    assert result.returncode == pytest.ExitCode.OK, result.stdout
    assert "1 passed, 1 deselected" in result.stdout, result.stdout
    assert f"PASSED {kept}" in result.stdout, result.stdout
    assert dropped not in result.stdout, result.stdout


def test_run_isolated_ignores_what_the_snippet_prints():
    """Output on stdout is never read as the result, and is shown on failure."""
    noisy = "print({'dtype': 'printed'})\nresult = {'dtype': 'assigned'}"
    assert run_isolated(noisy, x64=True) == {"dtype": "assigned"}

    with pytest.raises(RuntimeError, match=r"stdout of the snippet:\n.*printed"):
        run_isolated("print('printed')\n1 / 0", x64=True)


def test_run_isolated_reports_a_missing_result():
    """A snippet that never assigns ``result`` makes ``run_isolated`` raise.

    A snippet that runs to its end without the name fails inside the child
    interpreter; one that leaves early with exit code 0 ends the child
    without a result file, which ``run_isolated`` reports itself.
    """
    with pytest.raises(RuntimeError, match="the snippet did not assign `result`"):
        run_isolated("value = 1", x64=True)
    with pytest.raises(RuntimeError, match="ended without assigning `result`"):
        run_isolated("raise SystemExit(0)", x64=True)


def test_run_isolated_rejects_a_result_that_is_not_a_dict():
    """A ``result`` that is not a ``dict`` makes ``run_isolated`` raise."""
    with pytest.raises(RuntimeError, match="must be a dict, not list"):
        run_isolated("result = [1, 2]", x64=True)


def test_run_isolated_times_out():
    """A snippet still running at the timeout is killed and the timeout raised."""
    with pytest.raises(subprocess.TimeoutExpired):
        run_isolated("import time\ntime.sleep(60)", x64=True, timeout=1.0)


def test_a_test_that_restores_the_flag_passes():
    """Switching the flag inside a test is allowed if the test restores it.

    The per-test check in ``conftest.py`` reads the flag after the test, so
    only a flag that is still switched then is an error. The test switches the
    flag away from the run's value, :data:`X64`, and restores that value.
    """
    jax.config.update("jax_enable_x64", not X64)
    try:
        expected = jnp.float32 if X64 else jnp.float64
        assert jnp.asarray(1.0).dtype == expected
    finally:
        jax.config.update("jax_enable_x64", X64)


def test_a_test_that_leaves_the_flag_switched_is_an_error(tmp_path):
    """A flag left switched after a test is an error of that test.

    A plugin switches the flag after the selected test has run and does not
    restore it.  The child run must report the test as passed and then as an
    error at teardown, naming it and both values of the flag.
    """
    plugin = "keep_flag_switched_plugin"
    (tmp_path / f"{plugin}.py").write_text(
        textwrap.dedent(
            f"""\
            import jax
            import pytest


            @pytest.hookimpl(trylast=True)
            def pytest_runtest_call(item):
                jax.config.update("jax_enable_x64", {not _CHILD_X64!r})
            """
        ),
        encoding="utf-8",
    )
    python_path = os.pathsep.join(
        part for part in (str(tmp_path), os.environ.get("PYTHONPATH")) if part
    )

    result = _run_child_pytest(
        {"COPULAX_TEST_PRECISION": _CHILD_PRECISION, "PYTHONPATH": python_path},
        ["-p", plugin],
    )

    assert result.returncode == pytest.ExitCode.TESTS_FAILED, result.stdout
    assert "1 passed, 1 error" in result.stdout, result.stdout
    assert (
        f"{_CHILD_TARGET} left jax_enable_x64={not _CHILD_X64}, but this run's "
        f"precision ({_CHILD_PRECISION}) needs jax_enable_x64={_CHILD_X64}"
    ) in result.stdout, result.stdout


def test_a_copulax_module_imported_before_the_flag_stops_the_run(tmp_path):
    """A library module loaded before ``conftest.py`` sets the flag stops the run.

    A plugin imports ``copulax._src.special``, which builds arrays at import,
    before the conftest is loaded.  The conftest must refuse to load, naming
    the module, and the run must end with the usage-error code before any
    test is collected.
    """
    plugin = "early_copulax_import_plugin"
    (tmp_path / f"{plugin}.py").write_text(
        "import copulax._src.special\n", encoding="utf-8"
    )
    python_path = os.pathsep.join(
        part for part in (str(tmp_path), os.environ.get("PYTHONPATH")) if part
    )

    result = _run_child_pytest(
        {"COPULAX_TEST_PRECISION": _CHILD_PRECISION, "PYTHONPATH": python_path},
        ["-p", plugin],
    )

    assert result.returncode == pytest.ExitCode.USAGE_ERROR, result.stdout
    assert "imported before conftest.py set jax_enable_x64" in result.stdout, (
        result.stdout
    )
    assert "copulax._src.special" in result.stdout, result.stdout
