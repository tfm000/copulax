"""Forward-mode derivatives of the numerically integrated cdfs.

The cdfs of ``gh``, ``skewed_t``, ``gig`` and ``nig`` are computed by a
fixed-node Gauss-Legendre rule, and their derivatives come from a rule of
their own: ``F'(x) = f(x)`` in ``x``, and in each parameter the forward-mode
derivative of the same Gauss-Legendre rule that gives the value, with a NaN
replaced by zero. The rule is a forward-mode rule, so ``jax.jvp`` and
``jax.jacfwd`` work on ``cdf`` and ``logcdf``, and reverse mode
(``jax.grad``, ``jax.jacrev``) is derived from it by transposition.

Forward and reverse mode then form the same terms, so their Jacobians must be
the same array. Each comparison asks for ``np.array_equal`` first; should the
two ever differ in the last bits (an operation of one mode rounded in another
order), they must agree within four units of the working precision, relative,
and the largest difference is printed. When this file was written every
comparison was bit-identical and none needed the bound.

The forward-mode cases take more than five seconds (the Jacobians are taken
eagerly and under ``jax.jit``, and each compilation is long), so the file is
marked ``heavy``.

The checks run at ``example_params()`` of each family and at the nine points
that the family's default ``ppf`` returns for the levels ``QUANTILES``:
``1e-6``, ``0.01``, ``0.1``, ``0.25``, ``0.5``, ``0.75``, ``0.9``, ``0.99``
and ``1 - 1e-6``. That ``ppf`` clips q to ``[1e-5, 1 - 1e-5]`` before it
interpolates (known defect D-4a-14b), so the two outer points are the ``1e-5``
and ``1 - 1e-5`` quantiles, not the ``1e-6`` ones. The nine points have cdf
values of about ``1e-5``, ``0.01``, ``0.1``, ``0.25``, ``0.5``, ``0.75``,
``0.9``, ``0.99`` and ``1 - 1e-5``, each within ``1e-5`` of its level, since
the interpolated ``ppf`` is not exact:

* the Jacobians of ``cdf`` in ``x`` and in every parameter, by ``jax.jacfwd``
  and by ``jax.jacrev``, eagerly and under ``jax.jit``, are finite and equal;
* ``jax.jvp`` with a unit tangent in one point of ``x`` or in one parameter
  returns the matching column of the forward Jacobian;
* the Jacobians of ``logcdf`` by the two modes are equal in the same way;
* the parameter derivative at the five inner points is the central finite
  difference of the plain cdf (a check that the derivative is that of the
  value returned, not a check of its accuracy);
* the value returned under differentiation is the plain cdf, bit for bit;
* the Hessian of ``gig``'s cdf in its parameters is symmetric.

The quantile functions of these families still carry reverse-mode rules only;
the last test records that ``jax.jacfwd`` of ``ppf`` raises ``TypeError``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from copulax.univariate import gh, gig, nig, skewed_t

pytestmark = pytest.mark.heavy

DISTRIBUTIONS = (gh, skewed_t, gig, nig)
IDS = tuple(dist.name for dist in DISTRIBUTIONS)

# The levels given to the default ppf to find the points at which the
# Jacobians are taken: both far tails, the shoulders and the centre. That ppf
# clips q to [1e-5, 1 - 1e-5] (D-4a-14b), so the two outer points are the
# 1e-5 and 1 - 1e-5 quantiles, not the 1e-6 ones.
QUANTILES = (1e-6, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0 - 1e-6)

# Forward and reverse mode form the same terms; should an operation of one
# mode be rounded in another order, the two may differ by a few units in the
# last place, and by no more than this many.
ULP_BOUND = 4

# The five inner points of QUANTILES (cdf values 0.1 to 0.9), where a central
# difference of the plain cdf resolves the parameter derivative.
INNER = slice(2, 7)

# Relative step of those central differences: h = FD_STEP * max(|theta|, 1).
# Their truncation error, of order h**2, is near 1e-10 relative, and their
# rounding error near eps / h.
FD_STEP = 1e-5

# Relative agreement asked of the derivative and the central difference.
FD_RTOL = 1e-7

# The three points of the Hessian check (cdf values 0.1, 0.5 and 0.9).
HESSIAN_POINTS = (2, 4, 6)

# Largest absolute asymmetry allowed in that Hessian, whose entries are of
# order 1e-2 to 1: about 4,500 times the float64 spacing at 1 (eps, 2.2e-16),
# or 9,000 times the rounding of a float64 entry of 1 (eps / 2, 1.1e-16).
HESSIAN_ATOL = 1e-12


def _points(dist) -> tuple[dict, jnp.ndarray]:
    """Return the family's example parameters and the nine evaluation points."""
    params = dist.example_params()
    x = dist.ppf(jnp.asarray(QUANTILES), params)
    assert np.all(np.isfinite(np.asarray(x))), f"{dist.name}: ppf gave {x}"
    return params, x


def _assert_same(actual, expected, what: str) -> None:
    """Assert two finite arrays are equal, or within ULP_BOUND eps relative.

    Bit identity is asked for first. When it does not hold, the largest
    relative difference is printed, so a run shows which comparisons needed
    the bound.
    """
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape, (what, actual.shape, expected.shape)
    assert actual.dtype == expected.dtype, (what, actual.dtype, expected.dtype)
    assert np.all(np.isfinite(actual)), f"{what}: forward mode gave {actual}"
    assert np.all(np.isfinite(expected)), f"{what}: reverse mode gave {expected}"
    if np.array_equal(actual, expected):
        return
    eps = np.finfo(actual.dtype).eps
    scale = np.maximum(np.abs(actual), np.abs(expected))
    diff = np.abs(actual - expected)
    relative = np.max(np.where(scale > 0, diff / np.where(scale > 0, scale, 1), 0))
    print(
        f"{what}: not bit-identical; largest relative difference "
        f"{relative:.3e} ({relative / eps:.2f} eps)"
    )
    assert np.all(diff <= ULP_BOUND * eps * scale), (
        f"{what}: largest relative difference {relative:.3e} exceeds {ULP_BOUND} eps"
    )


def _assert_same_tree(actual: dict, expected: dict, what: str) -> None:
    """Apply ``_assert_same`` to each parameter of two Jacobian dicts."""
    assert set(actual) == set(expected), (what, set(actual), set(expected))
    for key in expected:
        _assert_same(actual[key], expected[key], f"{what}[{key}]")


@pytest.mark.parametrize("dist", DISTRIBUTIONS, ids=IDS)
def test_forward_mode_runs_and_equals_reverse_mode(dist):
    """``jacfwd`` and ``jvp`` of ``cdf`` run and equal ``jacrev``, in x and in theta."""
    params, x = _points(dist)

    def cdf_of_x(x_):
        return dist.cdf(x_, params)

    def cdf_of_params(params_):
        return dist.cdf(x, params_)

    # Eagerly.
    jac_x_fwd = jax.jacfwd(cdf_of_x)(x)
    jac_x_rev = jax.jacrev(cdf_of_x)(x)
    _assert_same(jac_x_fwd, jac_x_rev, f"{dist.name} d cdf / d x")
    jac_p_fwd = jax.jacfwd(cdf_of_params)(params)
    jac_p_rev = jax.jacrev(cdf_of_params)(params)
    _assert_same_tree(jac_p_fwd, jac_p_rev, f"{dist.name} d cdf / d theta")

    # Under jax.jit.
    _assert_same(
        jax.jit(jax.jacfwd(cdf_of_x))(x),
        jax.jit(jax.jacrev(cdf_of_x))(x),
        f"{dist.name} jit d cdf / d x",
    )
    _assert_same_tree(
        jax.jit(jax.jacfwd(cdf_of_params))(params),
        jax.jit(jax.jacrev(cdf_of_params))(params),
        f"{dist.name} jit d cdf / d theta",
    )

    # jax.jvp with a unit tangent in one point of x returns that column.
    for j in range(x.shape[0]):
        unit = jnp.zeros_like(x).at[j].set(1.0)
        _, tangent = jax.jvp(cdf_of_x, (x,), (unit,))
        _assert_same(tangent, jac_x_fwd[:, j], f"{dist.name} jvp in x[{j}]")

    # jax.jvp with a unit tangent in one parameter returns that column.
    for key in params:
        unit_params = {
            k: jnp.ones_like(v) if k == key else jnp.zeros_like(v)
            for k, v in params.items()
        }
        _, tangent = jax.jvp(cdf_of_params, (params,), (unit_params,))
        _assert_same(tangent, jac_p_fwd[key], f"{dist.name} jvp in {key}")


@pytest.mark.parametrize("dist", DISTRIBUTIONS, ids=IDS)
def test_logcdf_forward_mode(dist):
    """``jacfwd`` of ``logcdf`` equals ``jacrev``, in x and in theta."""
    params, x = _points(dist)

    def logcdf_of_x(x_):
        return dist.logcdf(x_, params)

    def logcdf_of_params(params_):
        return dist.logcdf(x, params_)

    _assert_same(
        jax.jacfwd(logcdf_of_x)(x),
        jax.jacrev(logcdf_of_x)(x),
        f"{dist.name} d logcdf / d x",
    )
    _assert_same_tree(
        jax.jacfwd(logcdf_of_params)(params),
        jax.jacrev(logcdf_of_params)(params),
        f"{dist.name} d logcdf / d theta",
    )


@pytest.mark.parametrize("dist", DISTRIBUTIONS, ids=IDS)
def test_derivative_is_the_rules_own(dist):
    """The parameter derivative of ``cdf`` matches a central difference of its value.

    At the five inner points, the forward-mode derivative in each parameter
    must equal the central finite difference of the plain cdf (called without
    differentiation) to ``FD_RTOL`` relative. This is a check of the code, not
    of accuracy: its result is consistent with the derivative being taken from
    the same rule as the value (and so being only as accurate as that value),
    but at this tolerance it does not tell that rule from the previous one,
    whose parameter derivatives came from adaptive quadrature and pass it as
    well. The test that tells the two apart is
    ``test_value_under_differentiation_is_the_plain_value``: it asks for the
    plain cdf, bit for bit, as the value returned under differentiation, which
    the previous rule did not give. The accuracy of both against independent
    references is measured outside the test suite.

    A derivative that vanishes by symmetry (``gh`` at its symmetric example
    parameters, at the median) has no relative error to speak of, and a central
    difference resolves it only to its own rounding error; the bound therefore
    adds that rounding error, ``10 eps / h``, to the relative term.
    """
    params, x = _points(dist)
    x = x[INNER]
    jac = jax.jacfwd(lambda params_: dist.cdf(x, params_))(params)
    eps = np.finfo(np.asarray(x).dtype).eps
    for key, value in params.items():
        h = FD_STEP * max(abs(float(value)), 1.0)
        up = {**params, key: value + h}
        down = {**params, key: value - h}
        fd = (np.asarray(dist.cdf(x, up)) - np.asarray(dist.cdf(x, down))) / (2 * h)
        ad = np.asarray(jac[key])
        assert np.all(np.isfinite(ad)), f"{dist.name} d cdf / d {key}: {ad}"
        diff = np.abs(ad - fd)
        bound = FD_RTOL * np.abs(fd) + 10 * eps / h
        assert np.all(diff <= bound), (
            f"{dist.name} d cdf / d {key}: derivative {ad}, central difference "
            f"{fd}, largest excess {np.max(diff - bound):.3e}"
        )


@pytest.mark.parametrize("dist", DISTRIBUTIONS, ids=IDS)
def test_value_under_differentiation_is_the_plain_value(dist):
    """The value returned while differentiating ``cdf`` is the plain cdf, bit for bit.

    ``jax.value_and_grad`` of the summed cdf returns the same value as the
    summed plain cdf, and the primal outputs of ``jax.vjp`` and ``jax.jvp`` are
    the plain cdf at each of the nine points. Both sums are taken by JAX: a
    NumPy sum adds in another order and can differ in the last bit.
    """
    params, x = _points(dist)

    def cdf_of_params(params_):
        return dist.cdf(x, params_)

    plain_jax = cdf_of_params(params)
    plain = np.asarray(plain_jax)
    plain_sum = np.asarray(plain_jax.sum())
    value, _ = jax.value_and_grad(lambda params_: cdf_of_params(params_).sum())(params)
    assert np.array_equal(np.asarray(value), plain_sum), (
        f"{dist.name}: value_and_grad gave {value!r}, the plain cdf sums to "
        f"{plain_sum!r}"
    )
    vjp_primal, _ = jax.vjp(cdf_of_params, params)
    assert np.array_equal(np.asarray(vjp_primal), plain), (
        f"{dist.name}: vjp primal minus plain cdf {np.asarray(vjp_primal) - plain}"
    )
    ones = jax.tree_util.tree_map(jnp.ones_like, params)
    jvp_primal, _ = jax.jvp(cdf_of_params, (params,), (ones,))
    assert np.array_equal(np.asarray(jvp_primal), plain), (
        f"{dist.name}: jvp primal minus plain cdf {np.asarray(jvp_primal) - plain}"
    )


def test_gig_hessian_is_symmetric():
    """``jax.hessian`` of ``gig``'s cdf in its parameters is finite and symmetric.

    At the three points whose cdf values are 0.1, 0.5 and 0.9, the mixed
    second derivatives taken in the two orders agree to ``HESSIAN_ATOL``.
    """
    params, x = _points(gig)
    x = x[jnp.asarray(HESSIAN_POINTS)]
    hessian = jax.hessian(lambda params_: gig.cdf(x, params_))(params)
    for a in params:
        for b in params:
            h_ab = np.asarray(hessian[a][b])
            h_ba = np.asarray(hessian[b][a])
            assert h_ab.shape == (len(HESSIAN_POINTS),), (a, b, h_ab.shape)
            assert np.all(np.isfinite(h_ab)), f"d2 cdf / d {a} d {b}: {h_ab}"
            assert np.max(np.abs(h_ab - h_ba)) <= HESSIAN_ATOL, (
                f"d2 cdf / d {a} d {b} = {h_ab}, d2 cdf / d {b} d {a} = {h_ba}"
            )


@pytest.mark.parametrize("dist", DISTRIBUTIONS, ids=IDS)
def test_ppf_forward_mode_is_not_yet_supported(dist):
    """``jax.jacfwd`` of ``ppf`` raises ``TypeError``: its rule is reverse-mode only.

    The quantile functions of these families carry ``jax.custom_vjp`` rules
    (the implicit-function derivative of ``F(x; theta) = q``), which forward
    mode cannot apply. When the quantile rules are rewritten as forward-mode
    rules, this test is to be replaced by one that checks ``jax.jacfwd`` of
    ``ppf`` against ``jax.jacrev``.
    """
    params = dist.example_params()
    q = jnp.asarray(QUANTILES)
    with pytest.raises(TypeError):
        jax.jacfwd(lambda q_: dist.ppf(q_, params))(q)
