"""A repeated call of the univariate fitter compiles nothing.

``univariate_fitter`` and ``batch_univariate_fitter`` hand a tuple of branch
functions to a compiled core as a static argument, and ``jax.jit`` compares a
static argument that is a function by identity.  A tuple built afresh on every
call therefore never matches the cache, and every call compiles the whole
graph again, at about two seconds a call.  These tests count the compilations
of a call from the log records JAX writes under ``jax.log_compiles`` and ask
for none on a second call with the same options and the same input shape, for
none on a call with other data of that shape, and for a compilation, and the
right answer, on a call with a new shape.

They also check that the largest parameter count, which pads every branch's
parameter array to one length, is not computed when the library is imported.
"""

import logging
from collections.abc import Callable
from typing import Any

import jax
import numpy as np
import pytest
from jax import Array

from copulax.tests._isolated import run_isolated
from copulax.univariate import batch_univariate_fitter, univariate_fitter

# Measured cost, not category: a test here compiles the fitter's graph, which
# takes about two seconds, more than once, so none of them is light.
pytestmark = pytest.mark.heavy

#: The fragment of a log record's message that marks one finished XLA
#: compilation, the rule of the survey's probe: ``jax.log_compiles`` makes JAX
#: write "Finished XLA compilation of <name> in <time> sec" for each one.
_COMPILATION_MARKER = "Finished XLA compilation"


class _CompilationCounter(logging.Handler):
    """A logging handler that counts the records of finished XLA compilations."""

    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.count = 0

    def emit(self, record: logging.LogRecord) -> None:
        if _COMPILATION_MARKER in record.getMessage():
            self.count += 1


def _run_counting(fn: Callable[[], Any]) -> tuple[int, Any]:
    """Call ``fn`` and count the XLA compilations it triggers.

    A handler is attached to the ``jax`` logger and ``jax.log_compiles`` is on
    while ``fn`` runs; the handler and the logger's level are put back
    afterwards, whether or not ``fn`` raises.

    Parameters
    ----------
    fn : callable
        A function of no arguments.

    Returns
    -------
    tuple of (int, object)
        The number of compilations that finished during the call, and what
        ``fn`` returned.
    """
    counter = _CompilationCounter()
    logger = logging.getLogger("jax")
    level = logger.level
    logger.addHandler(counter)
    logger.setLevel(logging.DEBUG)
    try:
        with jax.log_compiles():
            result = fn()
    finally:
        logger.removeHandler(counter)
        logger.setLevel(level)
    return counter.count, result


def _compiles(fn: Callable[[], Any]) -> int:
    """Return the number of XLA compilations that a call of ``fn`` triggers.

    Parameters
    ----------
    fn : callable
        A function of no arguments.

    Returns
    -------
    int
        The number of compilations that finished during the call.
    """
    return _run_counting(fn)[0]


def _draws(seed: int, shape: tuple[int, ...]) -> Array:
    """Return standard normal draws of ``shape`` from ``jax.random.key(seed)``."""
    return jax.random.normal(jax.random.key(seed), shape)


def _flatten(result: tuple) -> tuple[tuple[str, ...], tuple[np.ndarray, ...]]:
    """List every array of one ``univariate_fitter`` result, in order.

    Parameters
    ----------
    result : tuple
        What ``univariate_fitter`` returned: the index of the best fit and the
        tuple of fitted results.

    Returns
    -------
    tuple of (tuple of str, tuple of numpy.ndarray)
        A label for each array (the distribution's name and the field) and the
        arrays themselves: the metric, each parameter and, when the call had a
        goodness-of-fit test, its statistic and p-value.
    """
    _best, fitted = result
    labels: list[str] = []
    arrays: list[np.ndarray] = []
    for entry in fitted:
        name = entry["dist"].name
        labels.append(f"{name}/metric")
        arrays.append(np.asarray(entry["metric"]))
        for key, value in entry["params"].items():
            labels.append(f"{name}/params/{key}")
            arrays.append(np.asarray(value))
        if "gof" in entry:
            for key, value in entry["gof"].items():
                labels.append(f"{name}/gof/{key}")
                arrays.append(np.asarray(value))
    return tuple(labels), tuple(arrays)


def _identical(
    first: tuple[tuple[str, ...], tuple[np.ndarray, ...]],
    second: tuple[tuple[str, ...], tuple[np.ndarray, ...]],
) -> bool:
    """Whether two flattened fitter results hold the same arrays, bit for bit.

    Parameters
    ----------
    first, second : tuple
        Results of :func:`_flatten`.

    Returns
    -------
    bool
        ``True`` when the labels are the same and every pair of arrays is
        ``np.array_equal`` (a NaN in both counts as equal).
    """
    if first[0] != second[0]:
        return False
    return all(
        np.array_equal(a, b, equal_nan=True)
        for a, b in zip(first[1], second[1], strict=True)
    )


def _call_form(form: str) -> Callable[[], Any]:
    """Return a call of the fitter in one of the three forms the tests cover.

    Parameters
    ----------
    form : {"default", "ks", "batch"}
        ``"default"`` is ``univariate_fitter`` with its default options and
        ``"ks"`` the same with ``gof_test="ks"``, both on 200 standard normal
        draws; ``"batch"`` is ``batch_univariate_fitter`` with its default
        options on three series of 200 standard normal draws, which that
        function takes as an array of shape ``(n, d) = (200, 3)``.

    Returns
    -------
    callable
        A function of no arguments that makes the call.
    """
    if form == "default":
        x = _draws(0, (200,))
        return lambda: univariate_fitter(x)
    if form == "ks":
        x = _draws(0, (200,))
        return lambda: univariate_fitter(x, gof_test="ks")
    if form == "batch":
        series = _draws(0, (200, 3))
        return lambda: batch_univariate_fitter(series)
    raise ValueError(f"unknown call form: {form}")


@pytest.mark.parametrize("form", ["default", "ks", "batch"])
def test_second_identical_call_compiles_nothing(form: str) -> None:
    """A second call with the same options and input shape compiles nothing.

    The first call may compile (or not, if an earlier test of this process made
    the same graph); the second must find the graph in ``jax.jit``'s cache.
    """
    call = _call_form(form)
    call()
    compiled = _compiles(lambda: call())
    assert compiled == 0, f"the second identical {form} call compiled {compiled}"


def test_other_data_of_the_same_shape_reuses_the_graph() -> None:
    """Other data of the same shape reuses the graph and gets its own answer.

    The second sample must give a different result, so the reused graph is not
    returning the first call's output; a further call on the first sample must
    return the first call's arrays bit for bit, so nothing is carried between
    calls.
    """
    x1 = _draws(0, (200,))
    x2 = _draws(1, (200,))

    first = _flatten(univariate_fitter(x1))

    compiled, result_2 = _run_counting(lambda: univariate_fitter(x2))
    assert compiled == 0, f"a call on other data of the same shape compiled {compiled}"
    assert not _identical(first, _flatten(result_2)), (
        "the call on other data returned the first call's arrays"
    )

    again = _flatten(univariate_fitter(x1))
    assert _identical(first, again), "a further call on the first sample changed"


def test_new_shape_compiles_and_is_right() -> None:
    """A new input shape compiles once, and the new graph is then reused.

    After a call at n = 200, a call at n = 250 needs a graph of its own; a
    second call at n = 250 must find it, and return the first call's arrays
    bit for bit.  No other test of this file uses n = 250, so the first call
    below compiles whatever order the tests run in.
    """
    univariate_fitter(_draws(0, (200,)))
    x = _draws(0, (250,))

    compiled_first, first = _run_counting(lambda: univariate_fitter(x))
    assert compiled_first >= 1, "a call at a new shape compiled nothing"

    compiled_second, second = _run_counting(lambda: univariate_fitter(x))
    assert compiled_second == 0, (
        f"the second call at n = 250 compiled {compiled_second}"
    )
    assert _identical(_flatten(first), _flatten(second)), (
        "the second call at n = 250 returned other arrays than the first"
    )


#: Source of the snippet of ``test_max_params_is_not_computed_at_import``: the
#: fitter module's cache of the largest parameter count before and after its
#: first use, with the value and the largest count found from the registry.
_MAX_PARAMS_SNIPPET = """\
import importlib

import copulax

fitter = importlib.import_module("copulax._src.univariate.univariate_fitter")
registry = importlib.import_module("copulax._src.univariate._registry")

cached_at_import = fitter._max_params.cache_info().currsize
value = fitter._max_params()
result = {
    "cached_at_import": cached_at_import,
    "value": value,
    "cached_after_use": fitter._max_params.cache_info().currsize,
    "expected": max(len(dist.example_params()) for dist in registry._registry),
}
"""


def test_max_params_is_not_computed_at_import() -> None:
    """The largest parameter count is found on first use, not at import.

    It is read in a fresh interpreter, so that nothing an earlier test did can
    have filled the cache: after ``import copulax`` the cache of
    ``_max_params`` is empty, and its value, once asked for, is the largest
    number of parameters that a registered family's ``example_params`` lists.
    """
    result = run_isolated(_MAX_PARAMS_SNIPPET, x64=True)
    assert result["cached_at_import"] == 0, (
        "the largest parameter count was computed while the library was imported"
    )
    assert result["value"] == result["expected"]
    assert result["cached_after_use"] == 1
