"""The monotone cubic interpolation held in the library returns interpax's values.

``copulax._src._monotone_interp`` holds a copy of the monotone cubic Hermite
interpolation of interpax 0.3.14 (``Interpolator1D(x, f, method="monotonic",
extrap=True)``), which the Chebyshev-cubic ppf uses to invert the cdf on its
grid of knots.  The copy is made unchanged in its arithmetic, so its values
must be interpax's to the last bit.  interpax is no longer a dependency, so
interpax's values are pinned here: four small cases were evaluated with
interpax 0.3.14 on 19 December 2026, in each precision, and every value was
written down with ``float.hex()``.  The recording platform was macOS 26.5.2
(``macOS-26.5.2-arm64-arm-64bit-Mach-O``) on arm64, Python 3.13.14, jax
0.10.2 and jaxlib 0.10.2.  The values are that platform's bits, and a
difference on another platform (on x86-64, for example, where the batched
``matmul`` and ``einsum`` may round differently) is to be measured against
interpax 0.3.14 there before it is read as a regression.  The cases are those
the library's quantile grid meets:

* ``increasing``: 8 increasing knots, 12 queries between them;
* ``ties``: two tied intervals, one inside and one at the right end, as the
  grid has where the cdf rounds to 1, with queries on, beside and beyond the
  ties;
* ``nan``: a NaN at the fifth of 8 knots, carried to every later knot by
  ``jax.lax.cummax`` as in the library, with queries below and above it and
  a NaN query;
* ``outside``: 6 queries beyond the end knots on both sides, extrapolated by
  the end cubics; the data are not monotone, so every branch of the end-slope
  rule is reached.

Each case is evaluated inside ``jax.jit``, as the library calls the
interpolation from a traced function, and by a call on its own; interpax gave
the same values both ways.  The comparison is ``np.array_equal`` with
``equal_nan=True``, after the dtype and the shape are checked.  The float64
test runs in the default session and the float32 test in the session
``COPULAX_TEST_PRECISION=float32`` selects.

Two properties of the interpolant are checked as well, in each precision: it
returns ``f`` at every distinct knot, and it is non-decreasing between the
knots of non-decreasing data.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import copulax._src._monotone_interp as monotone_interp
import copulax._src.univariate._ppf as ppf
from copulax._src._monotone_interp import monotone_cubic_interpolate

NAN = float("nan")

#: The four cases, as float64 literals; each precision rounds them last.
#: ``cummax`` marks the case whose knots pass through ``jax.lax.cummax``.
CASES: dict[str, dict] = {
    "increasing": dict(
        x=[0.0, 0.07, 0.19, 0.3, 0.52, 0.66, 0.87, 1.0],
        f=[-2.5, -2.3, -0.45, 0.0, 0.2, 0.95, 1.7, 4.2],
        xq=[0.01, 0.05, 0.1, 0.15, 0.25, 0.33, 0.47, 0.58, 0.7, 0.8, 0.93, 0.99],
    ),
    "ties": dict(
        x=[0.0, 0.1, 0.3, 0.3, 0.5, 0.8, 1.0, 1.0],
        f=[-4.0, -2.0, -1.0, -0.5, 0.0, 1.0, 2.0, 3.0],
        xq=[0.25, 0.299, 0.3, 0.301, 0.35, 0.95, 0.999, 1.0, 1.001, 1.2],
    ),
    "nan": dict(
        x=[0.0, 0.1, 0.2, 0.35, NAN, 0.6, 0.8, 1.0],
        f=[-3.0, -1.5, -0.7, -0.2, 0.3, 0.9, 1.6, 2.5],
        xq=[0.05, 0.15, 0.25, 0.34, 0.5, 0.9, NAN],
        cummax=True,
    ),
    "outside": dict(
        x=[0.0, 0.15, 0.3, 0.45, 0.55, 0.7, 0.85, 1.0],
        f=[1.0, 2.0, 2.6, 2.6, 3.0, 3.4, 1.0, 1.1],
        xq=[-0.5, -0.1, -0.01, 1.01, 1.1, 1.5],
    ),
}

#: interpax 0.3.14's values of the four cases in double precision.
EXPECTED_FLOAT64: dict[str, tuple[str, ...]] = {
    "increasing": (
        "-0x1.3f4b67e8fec2ap+1",
        "-0x1.3169eefaa2137p+1",
        "-0x1.f86439f169fddp+0",
        "-0x1.00d2253471250p+0",
        "-0x1.1c1d42e552419p-3",
        "0x1.490928e3322c4p-5",
        "0x1.1c37714ee9754p-3",
        "0x1.daa1fb2a12897p-2",
        "0x1.188a07ce701b6p+0",
        "0x1.6002736aaaa14p+0",
        "0x1.4538646fc0edbp+1",
        "0x1.f94909bb0577cp+1",
    ),
    "ties": (
        "-0x1.136db6db6db6ep+0",
        "-0x1.00021aab20e80p+0",
        "-0x1.0000000000000p-1",
        "-0x1.fff9e4b630581p-2",
        "-0x1.cb2b78c13521dp-2",
        "0x1.e1bacf914c1bap+0",
        "0x1.fffc6c480ab1dp+0",
        "0x1.0000000000000p+1",
        "0x1.0000000000000p+1",
        "0x1.0000000000000p+1",
    ),
    "nan": (
        "-0x1.13187ca92ebf7p+1",
        "-0x1.07b14c0bc6d70p+0",
        "-0x1.d9f3a4bbac12ep-2",
        "-0x1.a07b01da2d45fp-3",
        "nan",
        "nan",
        "nan",
    ),
    "outside": (
        "-0x1.684bda12f6851p+1",
        "0x1.2f684bda12f65p-3",
        "0x1.d6b4ccebde717p-1",
        "0x1.1f11a4a4df204p+0",
        "0x1.7684bda12f689p+0",
        "0x1.24629b7f0d468p+3",
    ),
}

#: interpax 0.3.14's values of the four cases in single precision (each a
#: float32 value, written as the double it equals).
EXPECTED_FLOAT32: dict[str, tuple[str, ...]] = {
    "increasing": (
        "-0x1.3f4b680000000p+1",
        "-0x1.3169f00000000p+1",
        "-0x1.f8643a0000000p+0",
        "-0x1.00d2220000000p+0",
        "-0x1.1c1d480000000p-3",
        "0x1.49092a0000000p-5",
        "0x1.1c37760000000p-3",
        "0x1.daa1f00000000p-2",
        "0x1.188a040000000p+0",
        "0x1.6002740000000p+0",
        "0x1.4538660000000p+1",
        "0x1.f9490a0000000p+1",
    ),
    "ties": (
        "-0x1.136db80000000p+0",
        "-0x1.00021a0000000p+0",
        "-0x1.0000000000000p-1",
        "-0x1.fff9e60000000p-2",
        "-0x1.cb2b7a0000000p-2",
        "0x1.e1bace0000000p+0",
        "0x1.fffc6a0000000p+0",
        "0x1.0000000000000p+1",
        "0x1.0000000000000p+1",
        "0x1.0000000000000p+1",
    ),
    "nan": (
        "-0x1.13187c0000000p+1",
        "-0x1.07b14c0000000p+0",
        "-0x1.d9f3a40000000p-2",
        "-0x1.a07b0e0000000p-3",
        "nan",
        "nan",
        "nan",
    ),
    "outside": (
        "-0x1.684bc40000000p+1",
        "0x1.2f68480000000p-3",
        "0x1.d6b4ce0000000p-1",
        "0x1.1f11a40000000p+0",
        "0x1.7684c40000000p+0",
        "0x1.2462a60000000p+3",
    ),
}

#: The two ways a case is evaluated: inside ``jax.jit``, as the library's
#: traced ppf calls the interpolation, and by a call on its own.
ROUTES: dict[str, Callable] = {
    "jit": jax.jit(monotone_cubic_interpolate),
    "eager": monotone_cubic_interpolate,
}

PINNED = [(case, route) for case in CASES for route in ROUTES]


def _case_arrays(name: str, dtype: np.dtype) -> tuple[jax.Array, ...]:
    """Return the queries, knots and values of a case in ``dtype``.

    The literals are made in float64 and rounded to ``dtype`` last, as the
    reference values were.  The knots of the ``nan`` case pass through
    ``jax.lax.cummax``, which carries the NaN of the fifth knot to the
    last four.

    Parameters
    ----------
    name : str
        A key of :data:`CASES`.
    dtype : numpy.dtype
        ``float64`` or ``float32``.

    Returns
    -------
    tuple[jax.Array, ...]
        ``(xq, x, f)``.
    """
    case = CASES[name]
    x = jnp.asarray(np.asarray(case["x"], dtype=np.float64).astype(dtype))
    if case.get("cummax"):
        x = jax.lax.cummax(x)
        assert np.all(np.isfinite(np.asarray(x[:4]))), "first four knots finite"
        assert np.all(np.isnan(np.asarray(x[4:]))), "last four knots NaN"
    f = jnp.asarray(np.asarray(case["f"], dtype=np.float64).astype(dtype))
    xq = jnp.asarray(np.asarray(case["xq"], dtype=np.float64).astype(dtype))
    return xq, x, f


def _check_pinned(name: str, route: str, expected: tuple[str, ...], dtype) -> None:
    """Fail unless a case evaluates to interpax's values, bit for bit.

    ``np.array_equal`` with ``equal_nan=True`` compares the values, so a NaN
    matches a NaN and any other difference, in the last bit included, fails.
    The dtype and the shape are checked on their own, since
    ``np.array_equal`` ignores the dtype.

    Parameters
    ----------
    name : str
        A key of :data:`CASES`.
    route : str
        A key of :data:`ROUTES`.
    expected : tuple[str, ...]
        interpax's values as ``float.hex()`` strings.
    dtype : numpy.dtype
        The dtype of the run.
    """
    xq, x, f = _case_arrays(name, dtype)
    ours = np.asarray(ROUTES[route](xq, x, f))
    theirs = np.array([float.fromhex(h) for h in expected]).astype(dtype)
    assert ours.dtype == dtype, f"{name} ({route}): dtype {ours.dtype}, not {dtype}"
    assert ours.shape == theirs.shape == xq.shape, (
        f"{name} ({route}): shape {ours.shape}, expected {theirs.shape}"
    )
    if not np.array_equal(ours, theirs, equal_nan=True):
        differ = ~((ours == theirs) | (np.isnan(ours) & np.isnan(theirs)))
        raise AssertionError(
            f"{name} ({route}): {int(differ.sum())} of {ours.size} values differ "
            f"from interpax 0.3.14's: at {np.flatnonzero(differ).tolist()}, "
            f"{[float(v).hex() for v in ours[differ]]} instead of "
            f"{[float(v).hex() for v in theirs[differ]]}"
        )


@pytest.mark.parametrize("name, route", PINNED, ids=[f"{c}-{r}" for c, r in PINNED])
def test_pinned_cases_equal_interpax_float64(name: str, route: str) -> None:
    """The four cases return interpax 0.3.14's values in double precision."""
    assert jax.config.jax_enable_x64, "this test needs the float64 session"
    _check_pinned(name, route, EXPECTED_FLOAT64[name], np.dtype("float64"))


@pytest.mark.float32
@pytest.mark.parametrize("name, route", PINNED, ids=[f"{c}-{r}" for c, r in PINNED])
def test_pinned_cases_equal_interpax_float32(name: str, route: str) -> None:
    """The four cases return interpax 0.3.14's values in single precision."""
    assert not jax.config.jax_enable_x64, "this test needs the float32 session"
    _check_pinned(name, route, EXPECTED_FLOAT32[name], np.dtype("float32"))


def _non_decreasing_data(dtype: np.dtype) -> tuple[np.ndarray, np.ndarray]:
    """Return 40 strictly increasing knots and non-decreasing values on them.

    Every third step of the values is zero and every seventh, from the sixth,
    is 25 times larger than the rest, so flat stretches meet steep rises: the
    data on which a cubic spline without the monotone slopes overshoots.  The
    numbers are made in float64 with a fixed seed and rounded to ``dtype``
    last; rounding keeps the knots increasing (their gaps are 0.05 or more)
    and the values non-decreasing (rounding is monotone).

    Parameters
    ----------
    dtype : numpy.dtype
        ``float64`` or ``float32``.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        The knots ``x`` and the values ``f``, each of shape ``(40,)``.
    """
    rng = np.random.default_rng(20261219)
    x = np.cumsum(rng.uniform(0.05, 1.0, size=40))
    steps = rng.exponential(1.0, size=39)
    steps[::3] = 0.0
    steps[5::7] *= 25.0
    f = np.concatenate([[-3.0], -3.0 + np.cumsum(steps)])
    x, f = x.astype(dtype), f.astype(dtype)
    assert np.all(np.diff(x) > 0) and np.all(np.diff(f) >= 0)
    return x, f


def _check_knots(dtype: np.dtype) -> None:
    """Fail unless the interpolant returns ``f`` at every knot of distinct knots.

    At every knot but the last the query falls at the start of an interval,
    ``t = 0``, where the cubic is ``f`` of that knot.  At the last knot the
    query ends the last interval with ``t = (x[-1] - x[-2]) * (1 / (x[-1] -
    x[-2]))``, which can miss 1 by a rounding, and the cubic's four terms
    are summed in floating point; the tolerance, 16 units in the last place
    of the largest value, covers both and is far below any real departure.

    Parameters
    ----------
    dtype : numpy.dtype
        The dtype of the run.
    """
    x, f = _non_decreasing_data(dtype)
    out = np.asarray(jax.jit(monotone_cubic_interpolate)(x, x, f))
    assert out.dtype == dtype and out.shape == f.shape
    tol = 16 * np.finfo(dtype).eps * np.max(np.abs(f))
    np.testing.assert_allclose(out, f, rtol=0, atol=tol)


def _check_non_decreasing(dtype: np.dtype) -> None:
    """Fail unless the interpolant of non-decreasing data is non-decreasing.

    1,000 evenly spaced queries from the first knot to the last are evaluated
    in order, and each value must be at least the one before it and lie
    between the first and the last of ``f``.  The slack, 8 units in the last
    place of the largest value, allows for the rounding of the cubic's terms
    between two close queries in one interval; an overshoot of the kind the
    monotone slopes prevent is many orders of magnitude larger.

    Parameters
    ----------
    dtype : numpy.dtype
        The dtype of the run.
    """
    x, f = _non_decreasing_data(dtype)
    xq = np.linspace(x[0], x[-1], 1000).astype(dtype)
    out = np.asarray(jax.jit(monotone_cubic_interpolate)(xq, x, f))
    assert out.dtype == dtype and out.shape == (1000,)
    assert np.all(np.isfinite(out))
    slack = 8 * np.finfo(dtype).eps * np.max(np.abs(f))
    steps = np.diff(out)
    assert np.all(steps >= -slack), (
        f"the interpolant decreases by {-steps.min():.3e} (slack {slack:.3e})"
    )
    assert np.all(out >= f[0] - slack) and np.all(out <= f[-1] + slack)


def test_returns_f_at_every_distinct_knot_float64() -> None:
    """The interpolant passes through its knots in double precision."""
    assert jax.config.jax_enable_x64, "this test needs the float64 session"
    _check_knots(np.dtype("float64"))


@pytest.mark.float32
def test_returns_f_at_every_distinct_knot_float32() -> None:
    """The interpolant passes through its knots in single precision."""
    assert not jax.config.jax_enable_x64, "this test needs the float32 session"
    _check_knots(np.dtype("float32"))


def test_non_decreasing_on_non_decreasing_data_float64() -> None:
    """The interpolant of non-decreasing data is non-decreasing, double precision."""
    assert jax.config.jax_enable_x64, "this test needs the float64 session"
    _check_non_decreasing(np.dtype("float64"))


@pytest.mark.float32
def test_non_decreasing_on_non_decreasing_data_float32() -> None:
    """The interpolant of non-decreasing data is non-decreasing, single precision."""
    assert not jax.config.jax_enable_x64, "this test needs the float32 session"
    _check_non_decreasing(np.dtype("float32"))


def test_the_hermite_matrix_is_held_as_a_numpy_integer_array() -> None:
    """``A_CUBIC`` is interpax's matrix, a NumPy integer array, not a JAX array.

    The module makes no JAX array when it is imported; the matrix becomes one
    where it is used, inside the jitted evaluation.
    """
    a = monotone_interp.A_CUBIC
    assert type(a) is np.ndarray
    assert np.issubdtype(a.dtype, np.integer)
    np.testing.assert_array_equal(
        a, [[1, 0, 0, 0], [0, 0, 1, 0], [-3, 3, -2, -1], [2, -2, 1, 1]]
    )


def test_the_library_calls_the_in_house_interpolation() -> None:
    """The cubic ppf calls the in-house function and no longer imports interpax."""
    assert getattr(ppf, "monotone_cubic_interpolate", None) is (
        monotone_cubic_interpolate
    )
    assert not hasattr(ppf, "Interpolator1D")
