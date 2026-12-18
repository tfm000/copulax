"""Run a code snippet in a fresh Python interpreter at a chosen precision.

Some checks cannot be made inside the test process.  ``conftest.py`` has
already fixed ``jax_enable_x64`` there, and ``copulax`` and ``jax.numpy``
are already imported, so a test cannot see what a process that never enabled
x64 does, nor what depends on the order of "import ``copulax``" and "enable
x64".  :func:`run_isolated` starts a new interpreter, sets the flag as the
first thing it does, and only then runs the snippet.  The snippet decides
whether and when it imports ``copulax`` and whether it changes the flag
afterwards.
"""

import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

__all__ = ["REPO_ROOT", "child_environment", "run_isolated"]

#: Root of the repository, found from this file's location so that it does
#: not depend on the directory a run was started from.  Child processes start
#: here, so ``import copulax`` resolves to the same package as in the run
#: that started them.
REPO_ROOT = Path(__file__).resolve().parents[2]

#: The program the child interpreter runs.  It sets the flag, runs the
#: snippet in a namespace of its own and writes the snippet's ``result`` to a
#: file: the snippet's own output on stdout can therefore never be mistaken
#: for the result.  It imports ``jax`` but not ``copulax``, so the flag is set
#: before the snippet can import the library.
_DRIVER = """\
import json
import sys

import jax

x64, snippet_path, result_path = sys.argv[1:]
jax.config.update("jax_enable_x64", x64 == "1")

namespace = {"__name__": "__main__"}
with open(snippet_path, encoding="utf-8") as handle:
    source = handle.read()
exec(compile(source, snippet_path, "exec"), namespace)

if "result" not in namespace:
    raise RuntimeError("the snippet did not assign `result`")
with open(result_path, "w", encoding="utf-8") as handle:
    json.dump(namespace["result"], handle)
"""


def child_environment(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return the environment a child interpreter of the test suite starts with.

    A copy of this process's environment without ``JAX_ENABLE_X64``, so the
    child's precision is the one it sets itself and not one inherited by
    accident, and with ``PYTHONIOENCODING`` set to ``utf-8``, so its output
    decodes the same way on every platform.  ``extra`` is applied last and
    may override either.

    Parameters
    ----------
    extra : mapping of str to str, optional
        Variables to set over the copy.  Default is none.

    Returns
    -------
    dict of str to str
        A new dictionary; this process's environment is not changed.
    """
    environment = {
        name: value for name, value in os.environ.items() if name != "JAX_ENABLE_X64"
    }
    environment["PYTHONIOENCODING"] = "utf-8"
    if extra is not None:
        environment.update(extra)
    return environment


def run_isolated(code: str, *, x64: bool, timeout: float = 600.0) -> dict[str, object]:
    """Run ``code`` in a fresh interpreter and return the ``result`` it assigns.

    The interpreter is started from the repository root, in the environment
    :func:`child_environment` builds, so ``JAX_ENABLE_X64`` is not in it, and
    ``jax_enable_x64`` is set to ``x64`` before the first line of ``code``
    runs, so the snippet starts with the precision it was asked for,
    whatever the environment of this process says.
    A check of import order passes ``x64=False`` and enables x64 inside the
    snippet, after ``import copulax``.

    Parameters
    ----------
    code : str
        Source of the snippet.  It must assign a JSON-serialisable ``dict`` to
        the name ``result``.  Anything it prints to stdout is not part of the
        result; it is shown only in the error raised if the snippet fails.
    x64 : bool
        Value ``jax_enable_x64`` has when the snippet starts.
    timeout : float, optional
        Seconds the interpreter may run.  Default is ``600.0``.

    Returns
    -------
    dict of str to object
        The snippet's ``result``, after a round trip through JSON: tuples
        come back as lists, and ``nan`` and ``inf`` survive.

    Raises
    ------
    RuntimeError
        If the interpreter exits with a non-zero code, which is what a
        snippet that raises does, in which case the message carries its
        stderr (and its stdout, when it printed any).  Also if it ends
        without assigning ``result``, or assigns something that is not a
        ``dict``.  A ``result`` that JSON cannot serialise makes the
        interpreter exit with a ``TypeError`` and is reported the same way.
    subprocess.TimeoutExpired
        If the interpreter is still running after ``timeout`` seconds.  It is
        killed first, and the exception is not turned into a
        :class:`RuntimeError`.

    Examples
    --------
    >>> run_isolated(
    ...     "import jax.numpy as jnp\\nresult = {'dtype': str(jnp.ones(1).dtype)}",
    ...     x64=False,
    ... )
    {'dtype': 'float32'}
    """
    environment = child_environment()

    with tempfile.TemporaryDirectory() as scratch:
        snippet_path = Path(scratch) / "snippet.py"
        result_path = Path(scratch) / "result.json"
        snippet_path.write_text(code, encoding="utf-8")

        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                _DRIVER,
                "1" if x64 else "0",
                str(snippet_path),
                str(result_path),
            ],
            cwd=REPO_ROOT,
            env=environment,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        if completed.returncode != 0:
            report = (
                f"the snippet failed in its own interpreter "
                f"(exit code {completed.returncode}):\n{completed.stderr}"
            )
            if completed.stdout:
                report += f"\nstdout of the snippet:\n{completed.stdout}"
            raise RuntimeError(report)
        if not result_path.exists():
            raise RuntimeError(
                "the snippet ended without assigning `result`; its stderr was:\n"
                f"{completed.stderr}"
            )
        result = json.loads(result_path.read_text(encoding="utf-8"))

    if not isinstance(result, dict):
        raise RuntimeError(
            f"the snippet's `result` must be a dict, not {type(result).__name__}"
        )
    return result
