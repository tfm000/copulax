"""A repeated call of the univariate fitter compiles nothing.

``univariate_fitter`` and ``batch_univariate_fitter`` hand a tuple of branch
functions to a compiled core as a static argument, and ``jax.jit`` compares a
static argument that is a function by identity.  A tuple built afresh on every
call therefore never matches the cache, and every call compiles the whole
graph again, at about two seconds a call.  These tests count the compilations
of a call from the log records JAX writes under ``jax.log_compiles`` and ask
for none on a second call with the same options and the same input shape, for
none on a call with other data of that shape or another significance level,
for no new fitting graph on a call with other distributions, and for a
compilation, and the right answer, on a call with a new shape, a new metric
or a new goodness-of-fit test.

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
from copulax.univariate import (
    batch_univariate_fitter,
    cvm_test,
    normal,
    univariate_fitter,
)

# Measured cost, not category: a test here compiles the fitter's graph, which
# takes about two seconds, more than once, so none of them is light.
pytestmark = pytest.mark.heavy

#: The fragment of a log record's message that marks one finished XLA
#: compilation, the rule of the survey's probe: ``jax.log_compiles`` makes JAX
#: write "Finished XLA compilation of <name> in <time> sec" for each one.
_COMPILATION_MARKER = "Finished XLA compilation"

#: The fragments of the messages that name the fitter's two compiled cores:
#: JAX names a jitted function ``jit(<name>)`` in its compilation records.
_CORE_MARKERS = {
    "single": "jit(_jit_core)",
    "batch": "jit(_batched_jit_core)",
}


class _CompilationCounter(logging.Handler):
    """A logging handler that keeps the messages of finished XLA compilations."""

    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if _COMPILATION_MARKER in message:
            self.messages.append(message)


def _run_recording(fn: Callable[[], Any]) -> tuple[list[str], Any]:
    """Call ``fn`` and keep the message of each XLA compilation it triggers.

    A handler is attached to the ``jax`` logger and ``jax.log_compiles`` is on
    while ``fn`` runs.  The logger's level is set to WARNING, the level at
    which ``jax.log_compiles`` makes JAX write its compilation records, so
    that no record of a lower level is made meanwhile.  The handler and the
    logger's level are put back afterwards, whether or not ``fn`` raises.

    Parameters
    ----------
    fn : callable
        A function of no arguments.

    Returns
    -------
    tuple of (list of str, object)
        The messages of the compilations that finished during the call, each
        naming the compiled function, and what ``fn`` returned.
    """
    counter = _CompilationCounter()
    logger = logging.getLogger("jax")
    level = logger.level
    logger.addHandler(counter)
    logger.setLevel(logging.WARNING)
    try:
        with jax.log_compiles():
            result = fn()
    finally:
        logger.removeHandler(counter)
        logger.setLevel(level)
    return counter.messages, result


def _run_counting(fn: Callable[[], Any]) -> tuple[int, Any]:
    """Call ``fn`` and count the XLA compilations it triggers.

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
    messages, result = _run_recording(fn)
    return len(messages), result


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
    below compiles whatever order the tests run in.  Nor does any other test
    of the suite call the fitter with its default options at n = 250
    (``test_fitter.py`` uses 30, 200, 300, 500 and 1,000); one that did, on the
    same worker and before this test, would make the first call find the
    graph and this test fail.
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


#: The tolerance of a value the compiled fitter returns against the same
#: quantity evaluated eagerly from the parameters it returned.  The formula is
#: the same and only the order and fusion of the operations differ, which
#: move a value by a few units in its last place: measured on these data, 0
#: for the AIC, 2.3e-16 relative for the Cramér-von Mises statistic and 1.1e-16
#: for its p-value.  A graph computing another metric misses by far more: the
#: AIC and the BIC of a fit differ by k (ln n - 2), 3.3 per parameter at
#: n = 200, about 0.6 % of these AICs.
_EAGER_TOLERANCE = 1e-12


@pytest.mark.parametrize("form", ["single", "batch"])
@pytest.mark.parametrize("selection", ["normal", "all"])
def test_new_distributions_reuse_the_fitting_graph(form: str, selection: str) -> None:
    """A call with other *distributions* compiles no new fitting graph.

    After the default call of its form, a call with ``distributions=[normal]``
    or ``distributions="all"`` must not compile the form's core,
    ``_jit_core`` or ``_batched_jit_core``: the records that name it are
    counted.  It may compile a few small array operations outside the core
    on first use (the index array of a new number of families, and the
    like), which is what the docstrings of both fitters say.  The call must
    return fits of the families it asked for: with ``[normal]``, one normal
    fit per column.
    """
    distributions = [normal] if selection == "normal" else "all"
    if form == "single":
        x = _draws(0, (200,))
        univariate_fitter(x)
        messages, (_best, fitted) = _run_recording(
            lambda: univariate_fitter(x, distributions=distributions)
        )
        columns = [fitted]
    else:
        series = _draws(0, (200, 3))
        batch_univariate_fitter(series)
        messages, results = _run_recording(
            lambda: batch_univariate_fitter(series, distributions=distributions)
        )
        columns = [fitted for _best, fitted in results]
        assert len(columns) == 3
    core = [message for message in messages if _CORE_MARKERS[form] in message]
    assert core == [], (
        f"a {form} call with distributions={selection!r} compiled the fitting "
        f"graph: {core}"
    )
    for fitted in columns:
        names = [entry["dist"].name for entry in fitted]
        if selection == "normal":
            assert names == [normal.name], names
        else:
            assert normal.name in names, names


def test_new_significance_level_compiles_nothing() -> None:
    """With ``gof_test="ks"``, a new *significance_level* compiles nothing at all.

    The level reaches the compiled graph as an array, so after a call at the
    default level a call at another one must find the graph and compile no
    operation, not even a small one.  The level must also be used: it is set
    halfway between the two smallest p-values of the first call's fits, so
    that the second call must drop the fit with the smallest p-value and
    return the others, in the first call's order and with its arrays.
    """
    x = _draws(0, (200,))
    _best, first = univariate_fitter(x, gof_test="ks")
    p_values = sorted(float(entry["gof"]["p_value"]) for entry in first)
    assert len(p_values) >= 2 and p_values[0] < p_values[1], p_values
    level = 0.5 * (p_values[0] + p_values[1])

    compiled, second = _run_counting(
        lambda: univariate_fitter(x, gof_test="ks", significance_level=level)
    )
    assert compiled == 0, f"a call at a new significance level compiled {compiled}"
    kept = tuple(entry for entry in first if float(entry["gof"]["p_value"]) >= level)
    assert len(kept) == len(first) - 1
    assert _identical(_flatten(second), _flatten((0, kept))), (
        "the call at the new level did not return the first call's fits that pass it"
    )


def test_new_metric_compiles_once_and_is_right() -> None:
    """A new metric compiles its own graph once, and that graph computes it.

    After the default call (``metric="bic"``), a call with ``metric="aic"``
    must compile, and a second one must compile nothing and return the
    first's arrays bit for bit.  A cache keyed on too little would serve the
    BIC graph again, so each fit's metric must differ from its BIC and equal
    its AIC evaluated eagerly from the parameters the call returned,
    ``dist.aic(x=x, params=params)``, to the relative tolerance
    :data:`_EAGER_TOLERANCE`.  The same families must be returned as by the
    default call.  No other test of the suite calls the fitter with
    ``metric="aic"`` at n = 200 (``test_fitter.py`` uses it at n = 500); one
    that did, on the same worker and before this test, would make the first
    aic call find the graph and this test fail.
    """
    x = _draws(0, (200,))
    _best, bic = univariate_fitter(x)
    compiled_first, first = _run_counting(lambda: univariate_fitter(x, metric="aic"))
    assert compiled_first >= 1, "a call with a new metric compiled nothing"
    compiled_second, second = _run_counting(lambda: univariate_fitter(x, metric="aic"))
    assert compiled_second == 0, f"the second aic call compiled {compiled_second}"
    assert _identical(_flatten(first), _flatten(second)), (
        "the second aic call returned other arrays than the first"
    )

    bic_metric = {entry["dist"].name: float(entry["metric"]) for entry in bic}
    _best, fitted = first
    assert {entry["dist"].name for entry in fitted} == set(bic_metric)
    for entry in fitted:
        dist, params = entry["dist"], entry["params"]
        value = float(entry["metric"])
        eager = float(dist.aic(x=x, params=params))
        np.testing.assert_allclose(
            value, eager, rtol=_EAGER_TOLERANCE, atol=0, err_msg=dist.name
        )
        assert abs(value - bic_metric[dist.name]) > 1.0, (
            f"{dist.name}: the aic call returned {value}, its BIC is "
            f"{bic_metric[dist.name]}"
        )


def test_new_gof_test_compiles_once_and_is_right() -> None:
    """A new goodness-of-fit test compiles its own graph once, and that graph runs it.

    After the default call (no test), a call with ``gof_test="cvm"`` must
    compile, and a second one must compile nothing and return the first's
    arrays bit for bit.  Every fit it returns must carry the Cramér-von Mises
    statistic and p-value of its parameters, as ``cvm_test`` gives them
    eagerly, to the tolerance :data:`_EAGER_TOLERANCE` (relative for the
    statistic, absolute for the p-value), and a p-value of at least the
    default level 0.05.  No other test of the suite calls the fitter with
    ``gof_test="cvm"``.
    """
    x = _draws(0, (200,))
    univariate_fitter(x)
    compiled_first, first = _run_counting(lambda: univariate_fitter(x, gof_test="cvm"))
    assert compiled_first >= 1, "a call with a new test compiled nothing"
    compiled_second, second = _run_counting(
        lambda: univariate_fitter(x, gof_test="cvm")
    )
    assert compiled_second == 0, f"the second cvm call compiled {compiled_second}"
    assert _identical(_flatten(first), _flatten(second)), (
        "the second cvm call returned other arrays than the first"
    )

    _best, fitted = first
    assert fitted, "no fit passed the Cramér-von Mises test"
    for entry in fitted:
        dist, params, gof = entry["dist"], entry["params"], entry["gof"]
        assert set(gof) == {"statistic", "p_value"}
        eager = cvm_test(x=x, dist=dist, params=params)
        np.testing.assert_allclose(
            float(gof["statistic"]),
            float(eager["statistic"]),
            rtol=_EAGER_TOLERANCE,
            atol=0,
            err_msg=dist.name,
        )
        np.testing.assert_allclose(
            float(gof["p_value"]),
            float(eager["p_value"]),
            rtol=0,
            atol=_EAGER_TOLERANCE,
            err_msg=dist.name,
        )
        assert float(gof["p_value"]) >= 0.05, dist.name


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
