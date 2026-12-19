"""Kendall's tau: the same values, exact counts and memory linear in the sample.

``Correlation._kendall_pair_vectorized`` returns Kendall's tau-a of two
columns: the sum of ``sign(x_i - x_j) * sign(y_i - y_j)`` over the pairs
``i < j``, times ``2 / (n (n - 1))``.  A pair tied in either column adds
nothing to the sum and stays in the denominator.  The tests here hold four
things.

* The values.  ``_tau_a_pairwise``, a verbatim copy of the library's earlier
  computation, which built ``n × n`` arrays of differences, is the record of
  the values the function returns.  The function must return the same bits,
  in the same dtype, on continuous, tied, constant, missing and infinite
  data, on integer and single-precision input, for one observation, inside
  ``jax.vmap`` and ``jax.jit``, and through ``corr`` for 2, 3 and 5 columns,
  in both precisions.  Unsigned integer input, where the record's
  differences wrap, must give the exact tau-a instead.
* The counts.  The statistic is built from five integers: the number of
  pairs, the pairs tied in x, in y and in both, and the discordant pairs.
  ``Correlation._kendall_counts`` must return the counts a brute-force
  count over all pairs gives, and, with x64 off above ``n = 65,536``, limb
  sums that combine to the exact counts.
* The cost.  No step of the traced computation may hold an array of more
  than twice the sample's padded length, and at ``n = 100,000`` the whole
  interpreter must stay below 1 GiB of resident memory while the value
  equals an exact reference built from ``scipy.stats.kendalltau``.
* Single precision above ``n = 65,536``, where the number of pairs no longer
  fits a 32-bit integer: no count may wrap, the value must equal the exact
  reference to a few roundings, and ``S`` must be rounded to single
  precision once, so that identical columns give exactly 1 and reversed
  ones exactly -1 where the earlier two-step rounding did not.
"""

import importlib.util
import math
from collections.abc import Iterator
from itertools import combinations
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array, jit
from jax.extend.core import ClosedJaxpr, Jaxpr
from scipy import stats as sp_stats

from copulax._src.multivariate._shape import _corr
from copulax.multivariate import corr
from copulax.tests._isolated import run_isolated


@jit
def _tau_a_pairwise(x_col: Array, y_col: Array) -> Array:
    """Return Kendall's tau-a by the pairwise form: the record of the values.

    The body is a verbatim copy of the one ``_kendall_pair_vectorized`` had
    while it built ``n × n`` arrays of pairwise differences, and it is
    jitted as that function is.  Its values, its dtype (the promotion of the
    input's dtype with the default float dtype, which the float mask brings
    in) and its result on missing and infinite data are what the function
    must keep.  Any NaN or infinite value in either column gives NaN: the
    diagonal of the differences then holds ``nan`` or ``inf - inf``, and the
    zero of the mask does not remove a NaN.  One observation gives
    ``0 / 0``, also NaN.

    It asks for several arrays of ``n * n`` elements, so it is only ever
    called here at ``n`` of at most a thousand.

    Parameters
    ----------
    x_col, y_col : Array
        The two columns, of shape ``(n,)``.

    Returns
    -------
    Array
        Kendall's tau-a, a scalar.
    """
    n = x_col.shape[0]
    # (n,) -> (n,1) - (1,n) = (n,n) pairwise differences
    dx = x_col[:, None] - x_col[None, :]
    dy = y_col[:, None] - y_col[None, :]
    concordance = jnp.sign(dx) * jnp.sign(dy)
    # zero out lower triangle + diagonal, sum upper triangle
    mask = jnp.triu(jnp.ones((n, n)), k=1)
    return (concordance * mask).sum() * 2.0 / (n * (n - 1))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

#: The data sets compared with the record.  ``minus_inf_in_y`` adds the other
#: sign of infinity in the other column to the single ``+inf`` of
#: ``one_inf_in_x``.
DATA_SETS = (
    "continuous",
    "ties_in_x_only",
    "ties_in_y_only",
    "ties_in_both",
    "constant_column",
    "nan_in_x",
    "nan_in_y",
    "one_inf_in_x",
    "two_inf_in_x",
    "minus_inf_in_y",
    "integer_dtype",
    "float32_input",
)

#: The sample sizes of the comparison: the two smallest samples with a pair,
#: a short sample, a power of two (no padding, eight merge passes), one just
#: above it, and a thousand.
SIZES = (2, 3, 10, 256, 257, 1000)

#: Every data set at every size, and one observation, where both forms give NaN.
CASES = [(name, n) for name in DATA_SETS for n in SIZES] + [("continuous", 1)]
CASE_IDS = [f"{name}-n{n}" for name, n in CASES]

#: The data sets of the counts test: those without a missing or infinite value,
#: for which every count is defined.
COUNT_DATA_SETS = (
    "continuous",
    "ties_in_x_only",
    "ties_in_y_only",
    "ties_in_both",
    "constant_column",
    "integer_dtype",
)
COUNT_CASES = [(name, n) for name in COUNT_DATA_SETS for n in (2, 3, 257, 1000)]
COUNT_CASE_IDS = [f"{name}-n{n}" for name, n in COUNT_CASES]


def _default_dtype(kind: type) -> np.dtype:
    """Return the dtype JAX gives ``kind`` in this run: 64 bits with x64 on, else 32."""
    return np.dtype(jax.dtypes.canonicalize_dtype(kind))


def _data(name: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the two columns of the data set ``name`` at sample size ``n``.

    The base sample is ``x`` and ``y = 0.6 x + 0.8 z`` for independent
    standard normal ``x`` and ``z``, drawn from a seed fixed by ``n``, so that
    tau is far from zero.  The tied sets round a column to integers and set
    its last value equal to its first, so that even a sample of two holds a
    tie; ``ties_in_both`` and ``integer_dtype`` hold the integers 0 to 4 in
    both columns, the first as floats and the second as integers.  A missing
    or infinite value sits in the middle of its column, and the two infinite
    values of ``two_inf_in_x`` at its ends.

    Parameters
    ----------
    name : str
        One of :data:`DATA_SETS`.
    n : int
        The sample size.

    Returns
    -------
    tuple of numpy.ndarray
        The columns ``x`` and ``y``, of shape ``(n,)``: integers for
        ``integer_dtype``, single precision for ``float32_input``, and floats
        of the run's default dtype otherwise, the dtypes JAX keeps them in.

    Raises
    ------
    ValueError
        If ``name`` is not a data set.
    """
    if name not in DATA_SETS:
        raise ValueError(f"unknown data set {name!r}")
    rng = np.random.default_rng((20261219, n))
    z = rng.standard_normal((n, 2))
    x = z[:, 0].copy()
    y = 0.6 * z[:, 0] + 0.8 * z[:, 1]
    first, middle, last = 0, n // 2, n - 1
    if name == "ties_in_x_only":
        x = np.round(x)
        x[last] = x[first]
    elif name == "ties_in_y_only":
        y = np.round(y)
        y[last] = y[first]
    elif name in ("ties_in_both", "integer_dtype"):
        x = np.clip(np.round(x + 2.0), 0.0, 4.0)
        y = np.clip(np.round(y + 2.0), 0.0, 4.0)
        x[last] = x[first]
        y[last] = y[first]
    elif name == "constant_column":
        x = np.full(n, 1.5)
    elif name == "nan_in_x":
        x[middle] = np.nan
    elif name == "nan_in_y":
        y[middle] = np.nan
    elif name == "one_inf_in_x":
        x[middle] = np.inf
    elif name == "two_inf_in_x":
        x[first] = np.inf
        x[last] = np.inf
    elif name == "minus_inf_in_y":
        y[middle] = -np.inf

    if name == "integer_dtype":
        dtype = _default_dtype(np.int64)
    elif name == "float32_input":
        dtype = np.dtype(np.float32)
    else:
        dtype = _default_dtype(np.float64)
    return x.astype(dtype), y.astype(dtype)


#: The kinds of long sample: correlated and tie-free, correlated and tied in
#: both columns, and every pair discordant.
LONG_KINDS = ("tie_free", "tied", "reversed")


def _long_sample(n: int, kind: str, dtype: type) -> np.ndarray:
    """Return a long sample of two columns of the given kind.

    Kendall's tau depends on the data only through the order within each
    column.  The tie-free sample is therefore the ranks, 0 to ``n - 1``, of
    a correlated normal sample, which no precision can tie for ``n`` below
    ``2**24``; the tied sample is that normal sample rounded to one decimal,
    about ninety distinct values in each column; the reversed sample is a
    random order of the ranks against the ranks reversed, so that every pair
    is discordant and the number of discordant pairs is the number of pairs.

    Parameters
    ----------
    n : int
        The sample size.
    kind : str
        One of :data:`LONG_KINDS`.
    dtype : type
        The dtype of the result.

    Returns
    -------
    numpy.ndarray
        The sample, of shape ``(n, 2)``.

    Raises
    ------
    ValueError
        If ``kind`` is not a kind of long sample.
    """
    if kind not in LONG_KINDS:
        raise ValueError(f"unknown kind of long sample {kind!r}")
    rng = np.random.default_rng((20261219, n, LONG_KINDS.index(kind)))
    z = rng.standard_normal((n, 2))
    sample = np.stack([z[:, 0], 0.6 * z[:, 0] + 0.8 * z[:, 1]], axis=1)
    if kind == "tied":
        sample = np.round(sample, 1)
    elif kind == "tie_free":
        sample = np.argsort(np.argsort(sample, axis=0), axis=0).astype(np.float64)
    else:
        ranks = rng.permutation(n).astype(np.float64)
        sample = np.stack([ranks, (n - 1) - ranks], axis=1)
    return sample.astype(dtype)


# ---------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------


def _tied_pairs(*columns: np.ndarray) -> int:
    """Return the number of pairs of rows equal in every one of ``columns``.

    Parameters
    ----------
    *columns : numpy.ndarray
        Columns of one length ``n``, without a missing value.

    Returns
    -------
    int
        The sum of ``t (t - 1) / 2`` over the groups of equal rows, ``t`` the
        size of a group.
    """
    rows = np.stack([np.asarray(column) for column in columns], axis=1)
    _, sizes = np.unique(rows, axis=0, return_counts=True)
    return sum(int(t) * (int(t) - 1) // 2 for t in sizes)


def _exact_counts(x: np.ndarray, y: np.ndarray) -> tuple[int, int, int, int, int]:
    """Return the five counts of Kendall's tau exactly, without visiting the pairs.

    The ties are counted with ``numpy.unique``: ``n1``, ``n2`` and ``n3`` the
    pairs tied in ``x``, in ``y`` and in both, and ``n0`` is the number of
    pairs.  ``scipy.stats.kendalltau`` gives tau-b,
    ``S / sqrt((n0 - n1) (n0 - n2))``, with ``S`` the number of concordant
    minus discordant pairs.  ``S`` is an integer, so it is recovered as the
    nearest integer of tau-b times that root: the relative error of a few
    roundings on ``|S|`` below ``5 * 10**9`` is far below one half.  Two
    checks guard the recovery: the product must lie within ``0.01`` of its
    integer, and the integer must have the parity of ``n0 - n1 - n2 + n3``,
    as ``S`` equals that sum minus twice the number of discordant pairs,
    which gives the discordant pairs.

    Parameters
    ----------
    x, y : numpy.ndarray
        The two columns, of shape ``(n,)``, ``n`` at least 2, without a
        missing or infinite value.  They are compared in double precision,
        into which every single-precision and every integer value below
        ``2**53`` converts exactly.

    Returns
    -------
    tuple of int
        ``(n0, n1, n2, n3, discordant)``, as :func:`_pair_counts` returns
        them.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = x.size
    n0 = n * (n - 1) // 2
    n1, n2, n3 = _tied_pairs(x), _tied_pairs(y), _tied_pairs(x, y)
    if n1 == n0 or n2 == n0:
        # A constant column: every pair is tied in it and S is zero.
        s = 0
    else:
        tau_b = float(sp_stats.kendalltau(x, y).statistic)
        s_float = tau_b * math.sqrt(n0 - n1) * math.sqrt(n0 - n2)
        s = round(s_float)
        assert abs(s_float - s) < 0.01, (
            f"tau-b times its root, {s_float}, is no integer"
        )
    untied = n0 - n1 - n2 + n3
    assert (untied - s) % 2 == 0, f"S = {s} has the wrong parity"
    return n0, n1, n2, n3, (untied - s) // 2


def _tau_a_exact(x: np.ndarray, y: np.ndarray) -> float:
    """Return Kendall's tau-a in double precision, correct to its last rounding.

    It is ``S / n0`` from the exact counts of :func:`_exact_counts`, a
    quotient of integers that Python rounds correctly.

    Parameters
    ----------
    x, y : numpy.ndarray
        The two columns, of shape ``(n,)``, ``n`` at least 2, without a
        missing or infinite value.

    Returns
    -------
    float
        Kendall's tau-a.
    """
    n0, n1, n2, n3, discordant = _exact_counts(x, y)
    return (n0 - n1 - n2 + n3 - 2 * discordant) / n0


def _pair_counts(x: np.ndarray, y: np.ndarray) -> tuple[int, int, int, int, int]:
    """Return the five counts of Kendall's tau by visiting every pair.

    Parameters
    ----------
    x, y : numpy.ndarray
        The two columns, of shape ``(n,)``, without a missing value.

    Returns
    -------
    tuple of int
        ``(n0, n1, n2, n3, discordant)``: the number of pairs, the pairs
        tied in ``x``, in ``y`` and in both, and the pairs ordered one way in
        ``x`` and the other in ``y``.
    """
    x, y = np.asarray(x), np.asarray(y)
    i, j = np.triu_indices(x.size, k=1)
    sign_x = (x[i] > x[j]).astype(np.int64) - (x[i] < x[j]).astype(np.int64)
    sign_y = (y[i] > y[j]).astype(np.int64) - (y[i] < y[j]).astype(np.int64)
    tied_x, tied_y = sign_x == 0, sign_y == 0
    counts = (
        int(i.size),
        int(np.sum(tied_x)),
        int(np.sum(tied_y)),
        int(np.sum(tied_x & tied_y)),
        int(np.sum(sign_x * sign_y < 0)),
    )
    n0, n1, n2, n3, discordant = counts
    # The identity the statistic is built on, checked on the pairs themselves.
    assert int(np.sum(sign_x * sign_y)) == n0 - n1 - n2 + n3 - 2 * discordant
    return counts


# ---------------------------------------------------------------------------
# Nested jaxprs
# ---------------------------------------------------------------------------


def _nested_jaxprs(value: Any) -> Iterator[Jaxpr]:
    """Yield the jaxprs held by one parameter of an equation.

    A ``jit`` call, ``custom_jvp_call`` and ``custom_vjp_call`` hold a closed
    jaxpr, ``while`` holds two, ``scan`` one, and ``cond`` a tuple of them.

    Parameters
    ----------
    value : object
        The value of one entry of an equation's ``params``.

    Yields
    ------
    jax.extend.core.Jaxpr
        Each jaxpr inside ``value``.
    """
    if isinstance(value, ClosedJaxpr):
        yield value.jaxpr
    elif isinstance(value, Jaxpr):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _nested_jaxprs(item)


def _walk(jaxpr: Jaxpr, depth: int = 0) -> Iterator[tuple[int, str, tuple[int, ...]]]:
    """Yield the depth, the origin and the shape of every value ``jaxpr`` makes.

    The values are the constants of ``jaxpr`` and the outputs of each of its
    equations, and then, recursively, those of every jaxpr nested in an
    equation, one level deeper.

    Parameters
    ----------
    jaxpr : jax.extend.core.Jaxpr
        The jaxpr to walk.
    depth : int, optional
        The nesting depth of ``jaxpr``.  Default is 0.

    Yields
    ------
    tuple of (int, str, tuple of int)
        The depth, ``"constant"`` or the name of the primitive, and the shape.
    """
    for var in jaxpr.constvars:
        yield depth, "constant", tuple(getattr(var.aval, "shape", ()))
    for eqn in jaxpr.eqns:
        for var in eqn.outvars:
            yield depth, eqn.primitive.name, tuple(getattr(var.aval, "shape", ()))
        for value in eqn.params.values():
            for nested in _nested_jaxprs(value):
                yield from _walk(nested, depth + 1)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_no_quadratic_intermediate() -> None:
    """No value of the traced computation holds more than twice the padded length.

    The merge pads the sample to the next power of two, 512 at ``n = 300``,
    so a computation whose memory is linear in ``n`` holds no value of more
    than ``2 * 512`` elements.  The bound sees a quadratic step well below
    ``n * n``: a search that compared every element of a block with every
    element of its partner (``jnp.searchsorted`` with
    ``method="compare_all"``) would hold ``512 * b / 2`` elements in the pass
    with blocks of ``b``, 2,048 already at ``b = 8``.

    The pair function is jitted, so its jaxpr is a single call whose body
    holds the work; the walk descends into it and into every loop, branch
    and custom-derivative body below it, and a walk that never left the top
    level fails rather than passing on nothing.
    """
    n = 300
    padded = 1 << (n - 1).bit_length()
    assert padded == 512
    x, y = (jnp.asarray(column) for column in _data("continuous", n))
    closed = jax.make_jaxpr(_corr._kendall_pair_vectorized)(x, y)
    values = list(_walk(closed.jaxpr))
    assert max(depth for depth, _, _ in values) >= 1, (
        "the walk did not enter the jitted body of the pair function"
    )
    too_large = [
        (depth, origin, shape)
        for depth, origin, shape in values
        if math.prod(shape) > 2 * padded
    ]
    assert not too_large, (
        f"values of more than 2 * {padded} elements at n = {n} "
        f"(depth, primitive, shape): {too_large}"
    )


def _assert_equals_record(name: str, n: int) -> None:
    """Assert that the pair function returns the record's value, bit for bit.

    The two results must have the same dtype, the record's dtype must be the
    promotion of the input's dtype with the default float dtype, and the
    values must be equal, NaN to NaN; a value that is not NaN must also have
    the same bytes, which tells a negative zero from a positive one.

    Parameters
    ----------
    name : str
        One of :data:`DATA_SETS`.
    n : int
        The sample size.
    """
    x, y = (jnp.asarray(column) for column in _data(name, n))
    new = np.asarray(_corr._kendall_pair_vectorized(x, y))
    record = np.asarray(_tau_a_pairwise(x, y))
    assert record.dtype == jnp.promote_types(x.dtype, _default_dtype(np.float64))
    assert new.shape == record.shape == ()
    assert new.dtype == record.dtype, f"dtype {new.dtype}, the record's {record.dtype}"
    assert np.array_equal(new, record, equal_nan=True), (
        f"{name} at n = {n}: {new!r}, the record {record!r}"
    )
    if not np.isnan(record):
        assert new.tobytes() == record.tobytes(), (
            f"{name} at n = {n}: {new!r} and the record {record!r} differ in bytes"
        )
    if n == 1:
        assert np.isnan(record) and np.isnan(new)


@pytest.mark.parametrize(("name", "n"), CASES, ids=CASE_IDS)
def test_equals_todays_values(name: str, n: int) -> None:
    """The pair function returns the record's bits on every data set and size."""
    _assert_equals_record(name, n)


@pytest.mark.float32
@pytest.mark.parametrize(("name", "n"), CASES, ids=CASE_IDS)
def test_equals_todays_values_single_precision(name: str, n: int) -> None:
    """The same comparison with x64 off: every count and every value 32 bits."""
    _assert_equals_record(name, n)


def _assert_vmap_and_jit_agree() -> None:
    """Assert that three pairs mapped at once give the bits of three single calls.

    The third pair holds a NaN, which must make its own value NaN and leave
    the other two alone.  The mapped call is made both as it is and jitted.
    """
    n = 257
    pairs = [_data(name, n) for name in ("continuous", "ties_in_both", "nan_in_x")]
    xs = jnp.asarray(np.stack([x for x, _ in pairs]))
    ys = jnp.asarray(np.stack([y for _, y in pairs]))
    pair = _corr._kendall_pair_vectorized
    singles = np.stack(
        [np.asarray(pair(jnp.asarray(x), jnp.asarray(y))) for x, y in pairs]
    )
    assert np.isfinite(singles[:2]).all() and np.isnan(singles[2])
    for label, mapped in (
        ("vmap", jax.vmap(pair)(xs, ys)),
        ("jit of vmap", jax.jit(jax.vmap(pair))(xs, ys)),
    ):
        values = np.asarray(mapped)
        assert values.dtype == singles.dtype, label
        assert np.array_equal(values, singles, equal_nan=True), (
            f"{label}: {values!r}, the single calls {singles!r}"
        )
        assert values[:2].tobytes() == singles[:2].tobytes(), label


def test_vmap_and_jit_agree() -> None:
    """Three pairs mapped at once give the bits of the three single calls."""
    _assert_vmap_and_jit_agree()


@pytest.mark.float32
def test_vmap_and_jit_agree_single_precision() -> None:
    """The same with x64 off, where the elliptical copulas' fits call it jitted."""
    _assert_vmap_and_jit_agree()


def _assert_corr_kendall_eager_and_jit(d: int) -> None:
    """Assert that ``corr(x, "kendall")`` is the same eagerly and jitted.

    The columns are cumulative sums of normals, so every pair is correlated,
    and the first column is rounded to integers, so that its pairs are tied.
    Each entry off the diagonal, on either side of it, has the bits of the
    record for its two columns.

    Parameters
    ----------
    d : int
        The number of columns.
    """
    n = 257
    rng = np.random.default_rng((20261219, d))
    sample = np.cumsum(rng.standard_normal((n, d)), axis=1)
    sample[:, 0] = np.round(sample[:, 0])
    data = jnp.asarray(sample.astype(_default_dtype(np.float64)))
    eager = np.asarray(corr(data, method="kendall"))
    jitted = np.asarray(jax.jit(corr, static_argnames="method")(data, method="kendall"))
    assert eager.dtype == jitted.dtype
    assert eager.tobytes() == jitted.tobytes(), f"eager {eager!r}, jitted {jitted!r}"
    for i, j in combinations(range(d), 2):
        record = np.asarray(_tau_a_pairwise(data[:, i], data[:, j]))
        assert eager.dtype == record.dtype
        assert eager[i, j].tobytes() == record.tobytes(), (i, j, eager[i, j], record)
        assert eager[j, i].tobytes() == record.tobytes(), (j, i, eager[j, i], record)


@pytest.mark.parametrize("d", [2, 3, 5])
def test_corr_kendall_eager_and_jit(d: int) -> None:
    """``corr(x, "kendall")`` is the same eagerly and jitted, and holds the record."""
    _assert_corr_kendall_eager_and_jit(d)


@pytest.mark.float32
@pytest.mark.parametrize("d", [2, 3, 5])
def test_corr_kendall_eager_and_jit_single_precision(d: int) -> None:
    """The same with x64 off: every value 32 bits, eagerly and jitted."""
    _assert_corr_kendall_eager_and_jit(d)


def _assert_unsigned_is_exact(n: int) -> None:
    """Assert that tau of unsigned integer columns is the exact tau-a.

    The columns are those of ``integer_dtype``, the integers 0 to 4 with
    ties in both, as unsigned 32-bit integers.  The record subtracts them, and
    a difference below zero wraps to a large positive number, so the record
    counts many discordant pairs as concordant: it is far from the exact
    value, and the function, which only compares, must not follow it.  The
    counts are exact and the value comes from one conversion and one product
    with the rounded reciprocal of the constant divisor, so it must lie
    within four machine epsilons of the exact tau-a.

    Parameters
    ----------
    n : int
        The sample size.
    """
    x, y = (column.astype(np.uint32) for column in _data("integer_dtype", n))
    columns = (jnp.asarray(x), jnp.asarray(y))
    assert columns[0].dtype == np.uint32
    value = np.asarray(_corr._kendall_pair_vectorized(*columns))
    expected_dtype = jnp.promote_types(np.uint32, _default_dtype(np.float64))
    assert value.dtype == expected_dtype
    exact = _tau_a_exact(x, y)
    tolerance = 4 * np.finfo(expected_dtype).eps
    error = abs(float(value) - exact)
    assert error <= tolerance, (
        f"unsigned at n = {n}: tau {float(value)!r}, exact {exact!r}, error {error:.3g}"
    )
    record = float(np.asarray(_tau_a_pairwise(*columns)))
    assert abs(record - exact) > 0.05, (
        f"the record {record!r} does not wrap on these data (exact {exact!r})"
    )


@pytest.mark.parametrize("n", [10, 257])
def test_unsigned_input_is_exact(n: int) -> None:
    """Unsigned integer input gives the exact tau-a, where the record wraps."""
    _assert_unsigned_is_exact(n)


@pytest.mark.float32
@pytest.mark.parametrize("n", [10, 257])
def test_unsigned_input_is_exact_single_precision(n: int) -> None:
    """The same with x64 off, where the value is single precision."""
    _assert_unsigned_is_exact(n)


def _assert_counts(name: str, n: int) -> None:
    """Assert that ``_kendall_counts`` returns the brute-force counts as integers.

    Parameters
    ----------
    name : str
        One of :data:`COUNT_DATA_SETS`.
    n : int
        The sample size.
    """
    x, y = _data(name, n)
    counts = _corr._kendall_counts(jnp.asarray(x), jnp.asarray(y))
    assert len(counts) == 5
    for count in counts:
        assert np.issubdtype(np.asarray(count).dtype, np.integer), counts
        assert np.asarray(count).shape == ()
    assert tuple(int(count) for count in counts) == _pair_counts(x, y)


@pytest.mark.parametrize(("name", "n"), COUNT_CASES, ids=COUNT_CASE_IDS)
def test_tie_counts(name: str, n: int) -> None:
    """The pairs, the three kinds of tie and the discordant pairs are exact."""
    _assert_counts(name, n)


@pytest.mark.float32
@pytest.mark.parametrize(("name", "n"), COUNT_CASES, ids=COUNT_CASE_IDS)
def test_tie_counts_single_precision(name: str, n: int) -> None:
    """The same counts with x64 off, where they are 32-bit integers."""
    _assert_counts(name, n)


#: The sample size of the long-sample test.
LONG_N = 100_000

#: The peak resident memory the long-sample interpreter must stay below: 1 GiB.
PEAK_LIMIT_BYTES = 2**30

#: Source of the long-sample snippet, after a first line that assigns ``path``:
#: it reads the sample, computes Kendall's tau through ``corr`` and reports the
#: value, its dtype and the interpreter's peak resident memory in bytes, or -1
#: where the ``resource`` module does not exist (Windows).
_LONG_SAMPLE_SNIPPET = """\
import sys

import jax.numpy as jnp
import numpy as np

from copulax.multivariate import corr

try:
    import resource
except ImportError:  # Windows has no resource module.
    resource = None

sample = np.load(path)
value = corr(jnp.asarray(sample), method="kendall")[0, 1]
result = {"value": float(value), "dtype": str(value.dtype)}
if resource is None:
    result["peak_bytes"] = -1
else:
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # ru_maxrss is in bytes on macOS and in kilobytes on Linux.
    result["peak_bytes"] = peak if sys.platform == "darwin" else peak * 1024
"""


def _assert_ties(sample: np.ndarray, kind: str) -> None:
    """Assert that a long sample is tied in both columns only if it is ``tied``.

    Parameters
    ----------
    sample : numpy.ndarray
        The sample, of shape ``(n, 2)``.
    kind : str
        One of :data:`LONG_KINDS`.
    """
    ties = (_tied_pairs(sample[:, 0]), _tied_pairs(sample[:, 1]))
    if kind == "tied":
        assert min(ties) > 0, ties
    else:
        assert ties == (0, 0), ties


@pytest.mark.parametrize("kind", ["tie_free", "tied"])
def test_long_sample(kind: str, tmp_path: Path) -> None:
    """At n = 100,000 the value is exact and the interpreter stays below 1 GiB.

    The value is computed in a fresh interpreter with x64 on, so that its peak
    resident memory is that of importing the library and of this one call.
    Every count is exact and the value comes from one conversion, one product
    and one division (which the compiler carries out as a product with the
    rounded reciprocal of its constant divisor), so it must lie within four
    machine epsilons of the exact tau-a.  The peak is read from
    ``resource.getrusage``; where that module does not exist (Windows) the
    interpreter reports -1 and only the value is checked.
    """
    sample = _long_sample(LONG_N, kind, np.float64)
    _assert_ties(sample, kind)
    path = tmp_path / "sample.npy"
    np.save(path, sample)
    result = run_isolated(f"path = {str(path)!r}\n" + _LONG_SAMPLE_SNIPPET, x64=True)

    exact = _tau_a_exact(sample[:, 0], sample[:, 1])
    assert result["dtype"] == "float64"
    error = abs(result["value"] - exact)
    assert error <= 4 * np.finfo(np.float64).eps, (
        f"tau {result['value']!r}, exact {exact!r}, error {error:.3g}"
    )
    if importlib.util.find_spec("resource") is None:
        assert result["peak_bytes"] == -1
    else:
        assert 0 < result["peak_bytes"] < PEAK_LIMIT_BYTES, (
            f"peak resident memory {result['peak_bytes'] / 2**20:.0f} MiB"
        )


def _assert_single_precision(n: int, kind: str) -> None:
    """Assert that tau of a long single-precision sample is the exact one.

    The value is computed through ``corr`` with x64 off.  The counts are
    integers and are summed exactly; what rounds is their combination in
    single precision, the conversion of ``n (n - 1)`` and the division: a few
    roundings, each by at most half an epsilon of a quantity no larger than
    the number of pairs, so the value must lie within eight machine epsilons
    of the exact tau-a.

    Parameters
    ----------
    n : int
        The sample size.
    kind : str
        One of :data:`LONG_KINDS`.
    """
    sample = _long_sample(n, kind, np.float32)
    _assert_ties(sample, kind)
    value = np.asarray(corr(jnp.asarray(sample), method="kendall")[0, 1])
    exact = _tau_a_exact(sample[:, 0], sample[:, 1])
    if kind == "reversed":
        assert exact == -1.0
    assert value.dtype == np.float32
    error = abs(float(value) - exact)
    assert error <= 8 * np.finfo(np.float32).eps, (
        f"{kind} at n = {n}: tau {float(value)!r}, exact {exact!r}, error {error:.3g}"
    )


@pytest.mark.float32
@pytest.mark.parametrize("kind", LONG_KINDS)
def test_single_precision_above_65536(kind: str) -> None:
    """With x64 off and n = 70,000 no count wraps and the value is exact enough.

    The number of pairs, 2,449,965,000, passes the largest 32-bit integer, and
    in the reversed sample so does the number of discordant pairs.
    """
    _assert_single_precision(70_000, kind)


@pytest.mark.float32
@pytest.mark.parametrize("kind", LONG_KINDS)
def test_single_precision_between_46342_and_65536(kind: str) -> None:
    """With x64 off and n = 60,000 nothing past a 32-bit integer is formed.

    The number of pairs, 1,799,970,000, fits a 32-bit integer, and so does
    every count.  Twice the number of discordant pairs of the reversed sample
    and ``n (n - 1)``, both 3,599,940,000, do not: neither may be formed as a
    32-bit integer, where the first would wrap and the second cannot be
    passed to a computation at all.
    """
    _assert_single_precision(60_000, kind)


@pytest.mark.float32
@pytest.mark.parametrize("kind", LONG_KINDS)
def test_limb_counts_are_exact(kind: str) -> None:
    """With x64 off and n = 70,000 the limb sums combine to the exact counts.

    The number of pairs passes the largest 32-bit integer, so each count
    arrives as its limb sums, 32-bit integers, low limb first.  Combined in
    Python integers they must equal the counts of :func:`_exact_counts`,
    which an off-by-a-few count would miss in the value (one pair moves
    tau by ``2 / (n (n - 1))``, about ``4e-10``).  The structure of the
    samples fixes some counts as well: the tie-free and reversed samples have
    no tie, and in the reversed sample every pair is discordant.
    """
    n = 70_000
    layout = _corr._kendall_limbs(n)
    assert layout is not None
    width, number = layout
    sample = _long_sample(n, kind, np.float32)
    x, y = sample[:, 0], sample[:, 1]
    sums = _corr._kendall_counts(jnp.asarray(x), jnp.asarray(y))
    assert len(sums) == 5
    combined = []
    for count in sums:
        limbs = np.asarray(count)
        assert limbs.dtype == np.int32 and limbs.shape == (number,), limbs
        combined.append(sum(int(limb) << (width * k) for k, limb in enumerate(limbs)))
    exact = _exact_counts(x, y)
    assert tuple(combined) == exact, f"{kind}: limb counts {combined}, exact {exact}"
    n0, n1, n2, n3, discordant = exact
    assert n0 == n * (n - 1) // 2 > np.iinfo(np.int32).max
    if kind == "tied":
        assert min(n1, n2, n3) > 0
    else:
        assert n1 == n2 == n3 == 0
    if kind == "reversed":
        assert discordant == n0


#: The sample size of the single-rounding test: with x64 off the counts are
#: summed in two limbs of 12 bits, and the top digit of the number of pairs,
#: 19,531,201, passes 2**24, so that converting it to single precision rounds.
ROUNDING_N = 400_000

#: The number of discordant pairs of the ``swapped`` sample of the
#: single-rounding test, one at which the earlier two-step rounding gave
#: another tau than the single rounding.
ROUNDING_SWAPS = 20_001


def _two_step_s(n: int, discordant: int) -> np.float32:
    """Return the float ``S`` of the earlier two-step rounding, for tie-free data.

    The earlier code converted the top base-``2**width`` digit of ``S`` to
    single precision, which rounds once it passes ``2**24``, scaled it and
    added the low digit, which rounds again.  On data without ties the
    digits of ``S = n0 - 2 D`` are those of ``n0`` minus twice those of ``D``.

    Parameters
    ----------
    n : int
        The sample size, at which the counts have two limbs.
    discordant : int
        The number of discordant pairs ``D``.

    Returns
    -------
    numpy.float32
        ``S`` as the earlier code formed it.
    """
    layout = _corr._kendall_limbs(n)
    assert layout is not None
    width, number = layout
    assert number == 2
    mask = (1 << width) - 1
    n0 = n * (n - 1) // 2
    top = (n0 >> width) - 2 * (discordant >> width)
    low = (n0 & mask) - 2 * (discordant & mask)
    return np.float32(top) * np.float32(1 << width) + np.float32(low)


@pytest.mark.float32
@pytest.mark.parametrize("kind", ["identical", "reversed", "swapped"])
def test_single_precision_rounds_s_once(kind: str) -> None:
    """With x64 off and n = 400,000, ``S`` is rounded to single precision once.

    The columns are the integers 0 to ``n - 1``, which single precision holds
    exactly: ``y`` equal to ``x`` (every pair concordant), reversed (every
    pair discordant), or ``x`` with ``ROUNDING_SWAPS`` disjoint neighbours
    swapped (that many discordant pairs).  No pair is tied, so ``S`` is known
    from the structure, and the value must have the bits of the jitted
    ending ``s * 2.0 / (n (n - 1))`` applied to ``S`` rounded once to single
    precision.  The data are chosen so that the earlier two-step rounding
    gives another value through the same ending; for identical columns it
    gave ``1 - 2**-23``, and the value must now be exactly 1, and exactly -1
    for reversed ones.
    """
    n = ROUNDING_N
    n0 = n * (n - 1) // 2
    x = np.arange(n, dtype=np.float32)
    if kind == "identical":
        y, discordant = x.copy(), 0
    elif kind == "reversed":
        y, discordant = (n - 1) - x, n0
    else:
        y, discordant = x.copy(), ROUNDING_SWAPS
        first = 2 * np.arange(discordant)
        y[first], y[first + 1] = x[first + 1], x[first]
    assert _tied_pairs(x) == _tied_pairs(y) == 0
    s = n0 - 2 * discordant

    divisor = float(n * (n - 1))
    ending = jax.jit(lambda value: value * 2.0 / divisor)
    # |S| < 2**53: the integer converts to a double exactly, and to single
    # precision with one rounding
    expected = np.asarray(ending(jnp.asarray(np.float32(s))))
    earlier = np.asarray(ending(jnp.asarray(_two_step_s(n, discordant))))
    assert earlier != expected, "the earlier rounding gives the same value here"

    tau = np.asarray(_corr._kendall_pair_vectorized(jnp.asarray(x), jnp.asarray(y)))
    assert tau.dtype == np.float32
    assert tau.tobytes() == expected.tobytes(), (
        f"{kind}: tau {float(tau)!r}, S rounded once gives {float(expected)!r}, "
        f"the earlier rounding {float(earlier)!r}"
    )
    assert abs(float(tau)) <= 1.0
    if kind == "identical":
        assert float(tau) == 1.0
    elif kind == "reversed":
        assert float(tau) == -1.0
