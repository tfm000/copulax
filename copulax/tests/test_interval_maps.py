"""The eight interval maps held in the library equal quadax's, bit for bit.

``copulax._src._interval_maps`` holds copies of the four forward maps and the
four inverse maps of ``quadax.utils`` (quadax 0.2.13), which carry a point of
a finite or infinite interval to ``[-1, 1]`` and back.  The copies are made
unchanged, so every value the library computes through them must stay what it
was when it called quadax; this file is the proof, with ``quadax.utils`` of
the installed quadax as the reference.

For each of the four forward maps, with its derivative ``w = dx/dt``, and each
of the four inverse maps, the in-house function and quadax's are called on
the same inputs through the routes the library meets them by, and the two
results must be the same array (``np.array_equal`` with ``equal_nan=True``,
with equal shape and dtype):

* eagerly, by direct index into the list;
* through ``jax.lax.switch`` on an int32 index, as ``_ppf._tspace_to_x`` and
  ``_cdf._forward_map`` call them, with the index a constant, a traced
  argument under ``jax.jit`` and the bitmask of the bounds;
* under ``jax.jit``, ``jax.vmap`` and ``jax.jit(jax.vmap(...))``;
* under ``jax.vmap(jax.grad(...))``, which differentiates ``x`` of each
  forward map and ``t`` of each inverse map.

The inputs are 2,000 values of ``t`` that reach to about ``1.5e-7`` from each
end of ``[-1, 1]``, and five pairs of bounds that cover the four dispatch
indices.  Every function is called on every pair of bounds, including the
ones it is not meant for, so the NaN and infinite results of a mismatched
pair are compared too.

The float64 test runs in the default session and the float32 test in the
session ``COPULAX_TEST_PRECISION=float32`` selects; both run the same checks.

quadax is imported when a test first needs it (``_quadax_maps``), not when this
file is collected, so under a quadax release without these maps only the tests
that compare with quadax fail, each with the ``ImportError``, and
``test_the_library_holds_the_in_house_lists`` and the rest of the suite still
run.
"""

import functools
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

import copulax._src._interval_maps as interval_maps
import copulax._src.timeseries._residuals._standardise as standardise
import copulax._src.univariate._cdf as cdf
import copulax._src.univariate._ppf as ppf

#: Five pairs of bounds, one or more for each dispatch index: both finite
#: (the unit interval and one apart from zero), ``a = -inf``, ``b = +inf``
#: and both infinite.
BOUNDS = [
    (0.0, 1.0),
    (2.0, 10.0),
    (-np.inf, 3.0),
    (0.0, np.inf),
    (-np.inf, np.inf),
]

#: How many values of ``t`` each comparison uses.
N_T = 2000

#: The ends the values of ``t`` reach: ``1 - |t|`` takes each of these, and the
#: smallest, ``1.5e-7``, is the closest approach to ``+-1``.
END_GAPS = np.array(
    [1e-6, 5e-7, 3e-7, 2e-7, 1.5e-7, 9e-7, 9.99e-7, 1.0001e-6, 2e-6, 5e-6]
)


def _t_values(dtype: np.dtype) -> np.ndarray:
    """Return the 2,000 values of ``t`` the comparisons use, in ``dtype``.

    1,980 points spread evenly over the open interval ``(-1, 1)``, then the
    ten ends of :data:`END_GAPS` at each side of it.  The values are made in
    float64 and rounded to ``dtype`` last, so the float32 set is the rounding
    of the float64 one.

    Parameters
    ----------
    dtype : numpy.dtype
        The dtype of the result, ``float64`` or ``float32``.

    Returns
    -------
    numpy.ndarray
        Shape ``(2000,)``, every element strictly inside ``(-1, 1)``.
    """
    bulk = np.linspace(-1.0, 1.0, 1982)[1:-1]
    ends = 1.0 - END_GAPS
    t = np.concatenate([bulk, ends, -ends]).astype(dtype)
    return t[np.abs(t) < 1]


def _quadax_maps() -> tuple[list[Callable], list[Callable]]:
    """Return the forward and the inverse maps of the installed quadax.

    quadax is imported here, on first use, and not at the top of the module.
    A quadax release that no longer has ``MAPFUNS`` or ``MAPFUNS_INV`` in
    ``quadax.utils`` then makes the tests that compare with quadax fail one by
    one with the ``ImportError``, as they must, while the rest of this file and
    of the suite is collected and run.

    Returns
    -------
    tuple[list[Callable], list[Callable]]
        ``quadax.utils.MAPFUNS`` and ``quadax.utils.MAPFUNS_INV``.

    Raises
    ------
    ImportError
        If the installed quadax has no such names in ``quadax.utils``.
    """
    from quadax.utils import MAPFUNS, MAPFUNS_INV

    return MAPFUNS, MAPFUNS_INV


def _bitmask(a: jax.Array, b: jax.Array) -> jax.Array:
    """Return the dispatch index of the bounds as the library computes it.

    ``0`` both finite, ``1`` ``a = -inf``, ``2`` ``b = +inf``, ``3`` both
    infinite: the expression of ``quadax.utils.map_interval``,
    ``_ppf._support_bitmask`` and ``_cdf._piecewise_cdf_tspace``.
    """
    return jnp.isinf(a).astype(jnp.int32) + 2 * jnp.isinf(b).astype(jnp.int32)


@functools.cache
def _routes(source: str) -> dict[str, Callable]:
    """Build every route of a list of maps, once per source and precision.

    The same code builds the routes of the in-house lists and of quadax's, so
    the two sides of a comparison differ only in the functions they call.  The
    bounds ``a`` and ``b`` are arguments of every route, so each route
    compiles once whatever the bounds are.

    Parameters
    ----------
    source : str
        ``"in-house"`` for ``copulax._src._interval_maps`` or ``"quadax"``
        for ``quadax.utils``.

    Returns
    -------
    dict[str, Callable]
        Each value takes ``(k, t, a, b)`` for a forward route and
        ``(k, x, a, b)`` for an inverse one, with ``k`` the index of the map
        in its list.  A forward route returns the stacked ``(x, w)``; an
        inverse route returns ``t``; a ``grad`` route returns the derivative
        of the first output with respect to the point.
    """
    if source == "in-house":
        fwd: Sequence[Callable] = interval_maps.MAPFUNS
        inv: Sequence[Callable] = interval_maps.MAPFUNS_INV
    else:
        fwd, inv = _quadax_maps()
    fwd, inv = list(fwd), list(inv)

    def stacked(f: Callable) -> Callable:
        """Return ``f`` with its pair ``(x, w)`` stacked into one array."""
        return lambda t, a, b: jnp.stack(f(t, a, b))

    def x_of(f: Callable) -> Callable:
        """Return ``f`` reduced to the point it maps, its first output."""
        return lambda t, a, b: f(t, a, b)[0]

    def over_t(f: Callable) -> Callable:
        """Return ``f`` mapped over a vector ``t`` with the bounds shared."""
        return jax.vmap(f, in_axes=(0, None, None))

    def switch_fwd(i, t, a, b):
        """Return the stacked ``(x, w)`` of ``lax.switch`` on the index ``i``."""
        return jnp.stack(lax.switch(i, fwd, t, a, b))

    def switch_inv(i, x, a, b):
        """Return ``t`` of ``lax.switch`` on the index ``i``."""
        return lax.switch(i, inv, x, a, b)

    def switch_fwd_x(i, t, a, b):
        """Return the ``x`` of ``lax.switch`` on the index ``i``."""
        return lax.switch(i, fwd, t, a, b)[0]

    def idx(k) -> jax.Array:
        """Return ``k`` as the int32 array the library switches on."""
        return jnp.asarray(k, dtype=jnp.int32)

    jit_switch_fwd = jax.jit(switch_fwd)
    jit_switch_inv = jax.jit(switch_inv)
    jit_vmap_switch_fwd = jax.jit(jax.vmap(switch_fwd, in_axes=(None, 0, None, None)))
    jit_vmap_switch_inv = jax.jit(jax.vmap(switch_inv, in_axes=(None, 0, None, None)))
    jit_grad_switch_fwd = jax.jit(
        jax.vmap(jax.grad(switch_fwd_x, argnums=1), in_axes=(None, 0, None, None))
    )
    jit_fwd = [jax.jit(stacked(f)) for f in fwd]
    jit_inv = [jax.jit(f) for f in inv]
    jit_vmap_fwd = [jax.jit(over_t(stacked(f))) for f in fwd]
    jit_vmap_inv = [jax.jit(over_t(f)) for f in inv]
    jit_grad_fwd = [jax.jit(over_t(jax.grad(x_of(f)))) for f in fwd]
    jit_grad_inv = [jax.jit(over_t(jax.grad(f))) for f in inv]

    return {
        # forward maps: x and w stacked, shape (2, n)
        "fwd eager direct": lambda k, t, a, b: jnp.stack(fwd[k](t, a, b)),
        "fwd eager switch(int32)": lambda k, t, a, b: jnp.stack(
            lax.switch(idx(k), fwd, t, a, b)
        ),
        "fwd eager switch(bitmask)": lambda k, t, a, b: jnp.stack(
            lax.switch(_bitmask(a, b), fwd, t, a, b)
        ),
        "fwd jit direct": lambda k, t, a, b: jit_fwd[k](t, a, b),
        "fwd jit switch(traced int32)": lambda k, t, a, b: jit_switch_fwd(
            idx(k), t, a, b
        ),
        "fwd eager vmap": lambda k, t, a, b: over_t(stacked(fwd[k]))(t, a, b),
        "fwd jit(vmap)": lambda k, t, a, b: jit_vmap_fwd[k](t, a, b),
        "fwd vmap(switch)": lambda k, t, a, b: jax.vmap(
            lambda tt: switch_fwd(idx(k), tt, a, b)
        )(t),
        "fwd jit(vmap(switch))": lambda k, t, a, b: jit_vmap_switch_fwd(
            idx(k), t, a, b
        ),
        # derivative of x with respect to t, shape (n,)
        "fwd vmap(grad x)": lambda k, t, a, b: over_t(jax.grad(x_of(fwd[k])))(t, a, b),
        "fwd jit(vmap(grad x))": lambda k, t, a, b: jit_grad_fwd[k](t, a, b),
        "fwd jit(vmap(grad x)) via switch": lambda k, t, a, b: jit_grad_switch_fwd(
            idx(k), t, a, b
        ),
        # inverse maps, shape (n,)
        "inv eager direct": lambda k, x, a, b: inv[k](x, a, b),
        "inv eager switch(int32)": lambda k, x, a, b: lax.switch(idx(k), inv, x, a, b),
        "inv eager switch(bitmask)": lambda k, x, a, b: lax.switch(
            _bitmask(a, b), inv, x, a, b
        ),
        "inv jit direct": lambda k, x, a, b: jit_inv[k](x, a, b),
        "inv jit switch(traced int32)": lambda k, x, a, b: jit_switch_inv(
            idx(k), x, a, b
        ),
        "inv eager vmap": lambda k, x, a, b: over_t(inv[k])(x, a, b),
        "inv jit(vmap)": lambda k, x, a, b: jit_vmap_inv[k](x, a, b),
        "inv jit(vmap(switch))": lambda k, x, a, b: jit_vmap_switch_inv(
            idx(k), x, a, b
        ),
        "inv vmap(grad t)": lambda k, x, a, b: over_t(jax.grad(inv[k]))(x, a, b),
        "inv jit(vmap(grad t))": lambda k, x, a, b: jit_grad_inv[k](x, a, b),
    }


def _assert_same(label: str, ours, theirs, dtype) -> None:
    """Fail unless two results are the same array of the expected dtype.

    ``np.array_equal`` with ``equal_nan=True`` compares the values, so a NaN
    matches a NaN and any other difference, in the last bit included, fails.
    Shape and dtype are compared on their own because ``np.array_equal``
    ignores the dtype.

    Parameters
    ----------
    label : str
        Names the route and the map in the failure message.
    ours, theirs : array-like
        The in-house result and quadax's.
    dtype : numpy.dtype
        The dtype both must have, the dtype of the run.
    """
    ours, theirs = np.asarray(ours), np.asarray(theirs)
    assert ours.dtype == theirs.dtype == dtype, (
        f"{label}: dtypes {ours.dtype} (in-house) and {theirs.dtype} (quadax), "
        f"expected {dtype}"
    )
    assert ours.shape == theirs.shape, (
        f"{label}: shapes {ours.shape} (in-house) and {theirs.shape} (quadax)"
    )
    if not np.array_equal(ours, theirs, equal_nan=True):
        both = np.isfinite(ours) & np.isfinite(theirs)
        gap = np.max(np.abs(ours[both] - theirs[both])) if both.any() else 0.0
        mismatched = int(
            np.sum(~((ours == theirs) | (np.isnan(ours) & np.isnan(theirs))))
        )
        raise AssertionError(
            f"{label}: {mismatched} of {ours.size} elements differ from "
            f"quadax's; largest finite gap {gap:.3e}"
        )


def _check_bounds(lo: float, hi: float, dtype: np.dtype) -> None:
    """Compare every map of the library with quadax's on one pair of bounds.

    Parameters
    ----------
    lo, hi : float
        The bounds ``a`` and ``b``, infinite where the interval is.
    dtype : numpy.dtype
        The dtype of the run: ``float64`` in the default session, ``float32``
        in the single-precision one.
    """
    t = jnp.asarray(_t_values(dtype))
    assert t.dtype == dtype
    assert t.shape == (N_T,)
    # The inputs reach to about 1.5e-7 from each end, and no further.
    gap = float(1.0 - jnp.max(jnp.abs(t)))
    assert 1.0e-7 <= gap <= 2.0e-7, f"closest approach to +-1 is {gap:.3e}"

    a = jnp.asarray(lo, dtype=dtype)
    b = jnp.asarray(hi, dtype=dtype)
    ours_routes, theirs_routes = _routes("in-house"), _routes("quadax")
    k_match = int(_bitmask(a, b))

    # The inverse maps are compared on the images of the forward map that
    # matches the bounds, which are finite for every t, and on the bounds.
    x_images = _quadax_maps()[0][k_match](t, a, b)[0]
    assert bool(jnp.all(jnp.isfinite(x_images))), "forward images are not finite"
    x = jnp.concatenate([x_images, jnp.stack([a, b])])
    assert x.dtype == dtype

    for name, ours in ours_routes.items():
        theirs = theirs_routes[name]
        point = t if name.startswith("fwd") else x
        for k in range(4):
            if name.endswith("switch(bitmask)") and k != k_match:
                # the bitmask chooses the map, so only its own index is called
                continue
            label = f"{name} [map {k}, bounds ({lo}, {hi})]"
            _assert_same(label, ours(k, point, a, b), theirs(k, point, a, b), dtype)


@pytest.mark.parametrize("lo, hi", BOUNDS, ids=[f"({lo},{hi})" for lo, hi in BOUNDS])
def test_maps_equal_quadax_bit_for_bit_float64(lo: float, hi: float) -> None:
    """The eight maps return quadax's arrays in double precision."""
    assert jax.config.jax_enable_x64, "this test needs the float64 session"
    _check_bounds(lo, hi, np.dtype("float64"))


@pytest.mark.float32
@pytest.mark.parametrize("lo, hi", BOUNDS, ids=[f"({lo},{hi})" for lo, hi in BOUNDS])
def test_maps_equal_quadax_bit_for_bit_float32(lo: float, hi: float) -> None:
    """The eight maps return quadax's arrays in single precision."""
    assert not jax.config.jax_enable_x64, "this test needs the float32 session"
    _check_bounds(lo, hi, np.dtype("float32"))


def test_the_lists_have_quadaxs_layout() -> None:
    """Each list holds four functions in quadax's order, under quadax's names.

    The library indexes the lists by the bitmask of the support, so a changed
    order would send a support to the wrong map.  The names are quadax's, and
    each function is defined in the library's own module.
    """
    quadax_fwd, quadax_inv = _quadax_maps()
    for ours, theirs in [
        (interval_maps.MAPFUNS, quadax_fwd),
        (interval_maps.MAPFUNS_INV, quadax_inv),
    ]:
        assert isinstance(ours, list) and len(ours) == len(theirs) == 4
        assert [f.__name__ for f in ours] == [f.__name__ for f in theirs]
        assert [f.__doc__ for f in ours] == [f.__doc__ for f in theirs]
        assert all(f.__module__ == interval_maps.__name__ for f in ours)
        assert ours is not theirs


def test_the_library_holds_the_in_house_lists() -> None:
    """``_ppf``, ``_cdf`` and ``_standardise`` call the in-house lists."""
    assert ppf.MAPFUNS is interval_maps.MAPFUNS
    assert cdf.MAPFUNS is interval_maps.MAPFUNS
    assert cdf.MAPFUNS_INV is interval_maps.MAPFUNS_INV
    assert standardise.MAPFUNS is interval_maps.MAPFUNS
