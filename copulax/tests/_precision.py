"""The floating-point precision a test run uses.

A test run uses one precision from its first line to its last, chosen
through the environment variable named by :data:`PRECISION_ENV`:

``float64``
    The default, and what an unset or empty variable means.
    ``jax_enable_x64`` is on, as the suite has always run.
``float32``
    ``jax_enable_x64`` is off, which is JAX's own default.  Only the tests
    marked ``float32`` run; every unmarked test is deselected.

Any other value ends the run with a :class:`pytest.UsageError`, so a typo
such as ``float-32`` cannot quietly select the default.

This module only reads the environment.  It imports neither ``jax`` nor
``copulax`` itself, so ``conftest.py`` can read :data:`X64` and set the flag
before anything that depends on it runs.  ``conftest.py`` also does the rest:
before it sets the flag it stops the run if a copulax module other than the
few it lists has been imported already, since such a module may have built
its arrays in the wrong precision; it sets the flag, deselects the tests of
the other mode and stops the run if a test module changes the flag while it
is collected; and after each test it reads the flag again, reports a test
that leaves the flag changed as an error of that test and sets the flag back.
"""

import os

import pytest

__all__ = ["PRECISIONS", "PRECISION_ENV", "TEST_PRECISION", "X64"]

#: Name of the environment variable that selects the precision of the run.
PRECISION_ENV = "COPULAX_TEST_PRECISION"

#: The values :data:`PRECISION_ENV` accepts.  The first is the default.
PRECISIONS = ("float64", "float32")


def _read_precision() -> str:
    """Read the precision of this run from the environment.

    Returns
    -------
    str
        ``"float64"`` when :data:`PRECISION_ENV` is unset or empty, otherwise
        its value, which is ``"float64"`` or ``"float32"``.

    Raises
    ------
    pytest.UsageError
        If the variable holds any other value.  The message names the
        variable, the value received and the two allowed values.
    """
    value = os.environ.get(PRECISION_ENV, "")
    if value == "":
        return PRECISIONS[0]
    if value not in PRECISIONS:
        raise pytest.UsageError(
            f"{PRECISION_ENV}={value!r} is not a test precision; "
            f"set it to {PRECISIONS[0]!r} (the default) or {PRECISIONS[1]!r}."
        )
    return value


#: Precision of this run: ``"float64"`` or ``"float32"``.
TEST_PRECISION: str = _read_precision()

#: Value ``jax_enable_x64`` must have throughout this run.
X64: bool = TEST_PRECISION == "float64"
