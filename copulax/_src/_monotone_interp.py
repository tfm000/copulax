r"""The monotone cubic interpolation of interpax, held in the library.

The Chebyshev-cubic ppf (``_cubic_ppf_solve`` of
:py:mod:`copulax._src.univariate._ppf`) inverts the cdf on a grid of knots:
it evaluates the cdf at ``nodes`` points :math:`x_i` and interpolates the
pairs :math:`(F(x_i), x_i)` at the requested quantiles.
:py:func:`monotone_cubic_interpolate` is that interpolation.  It is the
piecewise cubic Hermite interpolant through the knots ``(x, f)`` whose slope
at each knot is chosen so that the interpolant is monotone wherever the data
are: zero where the neighbouring secants differ in sign or one of them is
zero, and otherwise the weighted harmonic mean of the two secants
(Fritsch and Carlson, 1980; Fritsch and Butland, 1984); the end slopes are
one-sided three-point estimates limited to keep the shape, as in Moler's
``pchiptx`` (*Numerical Computing with MATLAB*, section 3.6).  Queries beyond
the end knots are extrapolated by the cubics of the end intervals, which need
not be monotone there.

The behaviour the quantile grid meets, all of it interpax's:

* a tied interval, ``x[k] == x[k + 1]`` (the grid has them where the cdf
  rounds to 0 or to 1), has secant 0, so the slopes at its two knots are 0;
  a query equal to a tied knot inside the grid returns ``f`` of the last
  knot of the tie; a tied end interval has width 0, so ``t = 0`` on it and
  there is no extrapolation beyond it: a query below a tied first interval
  returns ``f[0]``, and a query at or above a tied last interval ``f[-2]``;
* the grid's ``jax.lax.cummax`` carries a NaN knot to every later knot, and
  the value is then NaN at every query at or above the last finite knot;
* a NaN query returns NaN.

The code is copied from interpax 0.3.14:

* :py:func:`_monotone_slopes`: ``_monotonic`` of ``interpax/_fd_derivs.py``
  (lines 327 to 388), with its inner function ``_edge_case`` as
  :py:func:`_edge_case`;
* :py:func:`_safediv`: ``safediv`` of ``interpax/_fd_derivs.py`` (lines 427
  to 443);
* :py:func:`_hermite_eval`: the cubic branch of ``interp1d`` of
  ``interpax/_spline.py`` (lines 569 to 592), with the value branch of
  ``_get_t_der`` (lines 1138 to 1151, ``derivative = 0``);
* :data:`A_CUBIC`: ``interpax/_coefs.py``, lines 158 to 163.

What differs from the source changes no value:

* Only the path the library takes is kept: one-dimensional ``f``, so the
  reshape of ``x`` and ``f`` to columns, the moves of ``axis`` and the
  complex branch are gone and arrays are indexed directly (``f[i - 1]`` for
  ``jnp.take(f, i - 1, axis)``); the value of the interpolant, so the
  run-time ``lax.switch`` over five derivative orders in ``_get_t_der`` is
  its first branch; extrapolation on, so the run-time ``lax.cond`` of
  ``_extrap``, whose taken branch returns its input unchanged, is gone; and
  the shape-preserving end slopes, so the ``lax.cond`` on ``zero_slope`` is
  its ``slope_nonzero`` branch.  The entry conversions of ``interp1d``
  (``asarray_inexact`` and the promotion of ``x``, ``xq`` and ``f`` to one
  dtype) are left out: the library's knots, values and queries are already
  arrays of the session's default float dtype.
* ``safediv``'s defaults ``fill=jnp.array(0)`` and ``threshold=jnp.array(0)``,
  JAX arrays that interpax makes when it is imported, are the Python literal
  ``0``.  Both are weakly typed, so they promote alike.
* Every ``def`` line carries type annotations, which the repository's type
  checker requires, and each function has a docstring.

What is kept as it is, because the values the library computes through this
interpolation are held to the last bit:

* the order of the operations in every expression: the cubic is evaluated as
  the sum of its four monomial terms, ``t**2`` and ``t**3`` as integer
  powers, through ``jnp.vectorize(jnp.matmul)`` and ``jnp.einsum`` (the same
  cubic in Horner form moves values by up to 8.7 units in the last place);
* ``hk = 1 / hki``, recomputed for the end slopes, where ``1 / (1 / h)`` need
  not be ``h`` and is infinite on a tied end interval;
* :data:`A_CUBIC` as a NumPy integer array, which becomes a JAX array where
  it is used: ``jnp.vectorize`` converts it inside the compiled evaluation,
  and JAX's promotion of an integer array with a floating one computes the
  product in the dtype of the values, as in interpax.  Converting it to the
  session's default float dtype instead would give the same bits for values
  of that dtype, which the library's always are, but would raise
  single-precision values in a double-precision session to double, which
  interpax does not;
* a ``jax.jit`` boundary around each half, the slopes and the evaluation, as
  interpax compiles ``_monotonic`` and ``interp1d`` each on its own: the same
  operations run one by one differ from interpax's by one unit in the last
  place in a call on its own.

The module makes no JAX array when it is imported.  interpax is distributed
under the MIT licence reproduced in the attribution block at the bottom of
this file.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

#: The matrix that turns ``[f0, f1, fx0 * dx, fx1 * dx]`` on an interval of
#: width ``dx`` (the values and the slopes at its two knots) into the
#: coefficients of ``1, t, t**2, t**3`` of the cubic Hermite interpolant in
#: ``t = (xq - x0) / dx``.  A NumPy integer array, so that importing the
#: module makes no JAX array.
A_CUBIC = np.array(
    [
        [1, 0, 0, 0],
        [0, 0, 1, 0],
        [-3, 3, -2, -1],
        [2, -2, 1, 1],
    ]
)


def _safediv(
    a: ArrayLike, b: ArrayLike, fill: ArrayLike = 0, threshold: ArrayLike = 0
) -> Array:
    """Divide a/b with guards for division by zero.

    Parameters
    ----------
    a, b : ndarray
        Numerator and denominator.
    fill : float, ndarray, optional
        Value to return where b is zero.
    threshold : float >= 0
        How small is b allowed to be.

    Returns
    -------
    ndarray
        ``a / b`` where ``|b| > threshold``, and ``fill`` elsewhere.
    """
    mask = jnp.abs(b) <= threshold
    num = jnp.where(mask, fill, a)
    den = jnp.where(mask, 1, b)
    return num / den


def _edge_case(h0: Array, h1: Array, m0: Array, m1: Array) -> Array:
    """Return the slope at an end knot, limited to keep the data's shape.

    The one-sided three-point estimate from the widths ``h0`` (the end
    interval) and ``h1`` (its neighbour) and their secants ``m0`` and ``m1``;
    it is 0 where its sign differs from ``m0``'s, and ``3 * m0`` where the
    secants differ in sign and the estimate exceeds three times ``|m0|``
    (Moler, *Numerical Computing with MATLAB*, section 3.6, ``pchiptx``).

    Parameters
    ----------
    h0, h1 : Array
        Widths of the end interval and of the interval next to it.
    m0, m1 : Array
        Secants of the end interval and of the interval next to it.

    Returns
    -------
    Array
        The slope at the end knot.
    """
    # one-sided three-point estimate for the derivative
    d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)

    # try to preserve shape
    mask = jnp.sign(d) != jnp.sign(m0)
    mask2 = (jnp.sign(m0) != jnp.sign(m1)) & (jnp.abs(d) > 3.0 * jnp.abs(m0))
    mmm = (~mask) & mask2

    d = jnp.where(mask, 0.0, d)
    d = jnp.where(mmm, 3.0 * m0, d)
    return d


@jax.jit
def _monotone_slopes(x: Array, f: Array) -> Array:
    """Return the slope of the monotone cubic interpolant at every knot.

    Parameters
    ----------
    x : Array
        The knots, shape ``(n,)``, non-decreasing.
    f : Array
        The values at the knots, shape ``(n,)``.

    Returns
    -------
    Array
        The slopes, shape ``(n,)``: at an interior knot 0 where the secants
        on either side differ in sign or one is zero, and otherwise their
        weighted harmonic mean; at the end knots the limited one-sided
        estimate of :py:func:`_edge_case`.
    """
    hk = x[1:] - x[:-1]
    df = jnp.diff(f, axis=0)
    hki = jnp.where(hk == 0, 0, 1 / hk)

    mk = hki * df

    smk = jnp.sign(mk)
    condition = (smk[1:] != smk[:-1]) | (mk[1:] == 0) | (mk[:-1] == 0)

    w1 = 2 * hk[1:] + hk[:-1]
    w2 = hk[1:] + 2 * hk[:-1]

    whmean = _safediv(_safediv(w1, mk[:-1]) + _safediv(w2, mk[1:]), w1 + w2)

    dk = jnp.where(condition, 0, _safediv(jnp.array(1.0), whmean))

    # special case endpoints, as suggested in
    # Cleve Moler, Numerical Computing with MATLAB, Chap 3.6 (pchiptx.m)
    hk = 1 / hki
    d0 = _edge_case(hk[0], hk[1], mk[0], mk[1])[None]
    d1 = _edge_case(hk[-1], hk[-2], mk[-1], mk[-2])[None]

    return jnp.concatenate([d0, dk, d1])


@jax.jit
def _hermite_eval(xq: Array, x: Array, f: Array, fx: Array) -> Array:
    """Evaluate the cubic Hermite interpolant with knot slopes ``fx`` at ``xq``.

    Parameters
    ----------
    xq : Array
        The queries, shape ``(m,)``.
    x : Array
        The knots, shape ``(n,)``, non-decreasing.
    f : Array
        The values at the knots, shape ``(n,)``.
    fx : Array
        The slopes at the knots, shape ``(n,)``.

    Returns
    -------
    Array
        The interpolant at ``xq``, shape ``(m,)``.  A query below the first
        knot or above the last is evaluated on the cubic of the end interval.
    """
    i = jnp.clip(jnp.searchsorted(x, xq, side="right"), 1, len(x) - 1)

    dx = x[i] - x[i - 1]
    delta = xq - x[i - 1]
    dxi = jnp.where(dx == 0, 0, 1 / dx)
    t = delta * dxi

    f0 = f[i - 1]
    f1 = f[i]
    fx0 = fx[i - 1] * dx
    fx1 = fx[i] * dx

    F = jnp.stack([f0, f1, fx0, fx1], axis=0).T
    coef = jnp.vectorize(jnp.matmul, signature="(n,n),(n)->(n)")(A_CUBIC, F).T
    ttx = jnp.array([jnp.ones_like(t), t, t**2, t**3]).T * dxi[:, None] ** 0
    fq = jnp.einsum("ji...,ij->i...", coef, ttx)
    return fq


def monotone_cubic_interpolate(xq: ArrayLike, x: ArrayLike, f: ArrayLike) -> Array:
    r"""Evaluate the monotone cubic interpolant through ``(x, f)`` at ``xq``.

    The piecewise cubic Hermite interpolant whose slopes at the knots keep
    it monotone wherever the data are (see the module docstring for the
    slope rule), extrapolated beyond the end knots by the cubics of the end
    intervals.  Its values equal those of interpax 0.3.14's
    ``Interpolator1D(x=x, f=f, method="monotonic", extrap=True)(xq)`` bit
    for bit, in double and in single precision, for knots, values and
    queries of one floating dtype; the library's ppf calls it so.

    Parameters
    ----------
    xq : ArrayLike
        The query points, a scalar or an array of shape ``(m,)``.
    x : ArrayLike
        The knots, shape ``(n,)``, non-decreasing; equal neighbours (tied
        knots) are allowed.
    f : ArrayLike
        The values at the knots, shape ``(n,)``.

    Returns
    -------
    Array
        The interpolant at ``xq``, of the shape of ``xq``.  Between the
        knots of non-decreasing (non-increasing) data it is non-decreasing
        (non-increasing), and it passes through every knot that is not
        tied.  At a tied knot inside the grid it takes the value of the
        tie's last knot.  Beyond the end knots it follows the cubic of the
        end interval, which need not be monotone there; if that interval is
        tied (of width 0) the value is constant instead, ``f[0]`` below the
        first knot and ``f[-2]`` at and above the last.  When the knots end
        in NaN, as ``jax.lax.cummax`` leaves them after a NaN, every query
        at or above the last finite knot gives NaN; a NaN query gives NaN.

    Raises
    ------
    ValueError
        If ``x`` is not one-dimensional, ``f`` does not have the shape of
        ``x``, or ``xq`` has more than one dimension.  The checks read
        shapes only, so they hold under ``jax.jit``.
    """
    xq_arr, x_arr, f_arr = jnp.asarray(xq), jnp.asarray(x), jnp.asarray(f)
    if x_arr.ndim != 1 or f_arr.shape != x_arr.shape:
        raise ValueError(
            "x and f must be one-dimensional arrays of equal length; got shapes "
            f"{x_arr.shape} and {f_arr.shape}"
        )
    if xq_arr.ndim > 1:
        raise ValueError(
            f"xq must be a scalar or a one-dimensional array; got shape {xq_arr.shape}"
        )
    fx = _monotone_slopes(x_arr, f_arr)
    fq = _hermite_eval(jnp.atleast_1d(xq_arr), x_arr, f_arr, fx)
    return fq.reshape(xq_arr.shape)


__all__ = ["monotone_cubic_interpolate"]


# =====================================================================
# Attribution
# =====================================================================
# The functions and the matrix above are copied from interpax 0.3.14
# (``interpax/_fd_derivs.py``, ``interpax/_spline.py`` and
# ``interpax/_coefs.py``), reduced to the path the library takes as the
# module docstring describes.  interpax is distributed under the MIT
# licence reproduced below; its condition that the copyright notice and
# the permission notice be included in all copies or substantial
# portions of the Software is met here.
#
# MIT License
#
# Copyright (c) 2020 Daniel Dudt, Rory Conlin, Dario Panici, Egemen Kolemen
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
