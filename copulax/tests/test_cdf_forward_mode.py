"""Forward-mode derivatives of the numerically integrated cdfs.

The cdfs of ``gh``, ``skewed_t``, ``gig`` and ``nig`` are computed by
quadrature, and their derivatives come from a rule of their own rather than
from differentiating the quadrature: ``F'(x) = f(x)`` in ``x``, and in each
parameter the derivative of the adaptive integral at each point, with a NaN
replaced by zero. The rule is a forward-mode rule, so ``jax.jvp`` and
``jax.jacfwd`` work on ``cdf`` and ``logcdf``, and reverse mode
(``jax.grad``, ``jax.jacrev``) is derived from it by transposition.

Forward and reverse mode then form the same terms, so their Jacobians must be
the same array. Each comparison asks for ``np.array_equal`` first; should the
two ever differ in the last bits (an operation of one mode rounded in another
order), they must agree within four units of the working precision, relative,
and the largest difference is printed. When this file was written every
comparison was bit-identical and none needed the bound.

Every case takes more than five seconds (the Jacobians are taken eagerly and
under ``jax.jit``, each through nine adaptive integrals per parameter), so
the file is marked ``heavy``.

The checks run at ``example_params()`` of each family and at the nine points
whose cdf values are ``1e-6``, ``0.01``, ``0.1``, ``0.25``, ``0.5``, ``0.75``,
``0.9``, ``0.99`` and ``1 - 1e-6``, found with the family's ``ppf``:

* the Jacobians of ``cdf`` in ``x`` and in every parameter, by ``jax.jacfwd``
  and by ``jax.jacrev``, eagerly and under ``jax.jit``, are finite and equal;
* ``jax.jvp`` with a unit tangent in one point of ``x`` or in one parameter
  returns the matching column of the forward Jacobian;
* the Jacobians of ``logcdf`` by the two modes are equal in the same way.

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

# The cdf values at which the Jacobians are taken: both far tails, the
# shoulders and the centre.
QUANTILES = (1e-6, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0 - 1e-6)

# Forward and reverse mode form the same terms; should an operation of one
# mode be rounded in another order, the two may differ by a few units in the
# last place, and by no more than this many.
ULP_BOUND = 4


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
def test_ppf_forward_mode_is_not_yet_supported(dist):
    """``jax.jacfwd`` of ``ppf`` raises ``TypeError``: its rule is reverse-mode only.

    The quantile functions of these families carry ``jax.custom_vjp`` rules
    (the implicit-function derivative of ``F(x; theta) = q``), which forward
    mode cannot apply. The quantile rules are rewritten as forward-mode rules
    in a later step of M1, and this test is then replaced by one that checks
    ``jax.jacfwd`` of ``ppf`` against ``jax.jacrev``.
    """
    params = dist.example_params()
    q = jnp.asarray(QUANTILES)
    with pytest.raises(TypeError):
        jax.jacfwd(lambda q_: dist.ppf(q_, params))(q)
