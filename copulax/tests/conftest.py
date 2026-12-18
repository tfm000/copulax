"""Shared test fixtures, scipy parameter mappings, and assertion helpers
for the CopulAX rigorous test suite.

Design philosophy: every mathematical claim the library makes is
independently verified against scipy or a mathematical identity.
"""

import importlib
import os
import sys
from collections.abc import Iterator
from types import ModuleType
from typing import TYPE_CHECKING, Any

import jax

from copulax.tests._precision import TEST_PRECISION, X64

#: The copulax modules that are in ``sys.modules`` when the flag is set below,
#: and may be.  pytest imports the packages ``copulax`` and ``copulax.tests``
#: to import this file; ``copulax/__init__.py`` imports ``load`` from
#: ``copulax._src._serialization`` and ``get_random_key`` from
#: ``copulax._src._utils``, neither of which builds an array at import; and
#: this file has just imported ``_precision``, which imports neither ``jax``
#: nor any other copulax module.
_LOADED_BEFORE_THE_FLAG = frozenset(
    {
        "copulax",
        "copulax._src",
        "copulax._src._serialization",
        "copulax._src._utils",
        "copulax.tests",
        "copulax.tests._precision",
        __name__,
    }
)

# Several library modules build arrays when they are imported, in the
# precision JAX has at that moment (in December 2026: ``special``,
# ``univariate._cdf``, ``timeseries._mackinnon``, ``timeseries._unit_root``,
# ``timeseries._residuals._standardise`` and ``timeseries._se`` under
# ``copulax._src``).  Imported before the flag is set, they would keep
# float32 constants in a float64 run, and nothing would say so.  Stop the
# run instead, naming the modules.
_imported_too_early = sorted(
    name
    for name in sys.modules
    if (name == "copulax" or name.startswith("copulax."))
    and name not in _LOADED_BEFORE_THE_FLAG
)
if _imported_too_early:
    raise RuntimeError(
        "copulax modules were imported before conftest.py set jax_enable_x64, "
        "so an array they built at import may have the wrong precision: "
        f"{', '.join(_imported_too_early)}.  Import nothing from copulax ahead "
        "of this conftest (in a plugin given with -p, a sitecustomize or a "
        "conftest.py above copulax/tests/)."
    )

# Set the run's precision BEFORE the test modules are imported or anything is
# traced: float64 unless COPULAX_TEST_PRECISION says float32 (see
# _precision.py).  Must be at module level, not in a fixture, to ensure all
# JIT-compiled functions trace with that precision from the start.
jax.config.update("jax_enable_x64", X64)

import jax.numpy as jnp
import numpy as np
import pytest
import scipy.special
import scipy.stats
from quadax import quadgk

from copulax.tests._timeseries_helpers import STANDARD, series, shared_fit
from copulax.univariate import normal, student_t

if TYPE_CHECKING:
    from copulax.tests._xdist_scopes import FitScopeScheduling

# ---------------------------------------------------------------------------
# Session-wide JAX configuration
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True, scope="session")
def _apply_precision():
    """Ensure the run's precision is in force (belt-and-suspenders)."""
    jax.config.update("jax_enable_x64", X64)
    yield


@pytest.fixture(autouse=True)
def _precision_unchanged(request: pytest.FixtureRequest) -> Iterator[None]:
    """Fail a test after which ``jax_enable_x64`` no longer holds the run's precision.

    :func:`pytest_collection_finish` checks the flag once, when collection
    ends; this fixture checks it again after every test.  It is autouse and
    function-scoped, so pytest sets it up before the test's own
    function-scoped fixtures and tears it down after them: a test or fixture
    that switches the flag and restores it before it ends passes, and one
    that leaves it switched, or a fixture of wider scope that switched it,
    is caught after the test it affected.

    The test is then reported as an error at teardown, with a message that
    names it and both values, and the flag is set back to the run's
    precision first, so the tests after it run in the precision the run
    claims and are not reported as errors of their own.

    Parameters
    ----------
    request : pytest.FixtureRequest
        The request of the test being checked; read for its node id.

    Yields
    ------
    None
        Control returns to the test; the check runs when it is over.
    """
    yield
    x64_after = bool(jax.config.jax_enable_x64)
    if x64_after != X64:
        jax.config.update("jax_enable_x64", X64)
        pytest.fail(
            f"{request.node.nodeid} left jax_enable_x64={x64_after}, but this "
            f"run's precision ({TEST_PRECISION}) needs jax_enable_x64={X64}: the "
            "test or one of its fixtures changed the flag and did not restore "
            "it.  The flag has been set back for the tests that follow.",
            pytrace=False,
        )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Deselect the tests that do not belong to this run's precision mode.

    A float64 run (the default) deselects the tests marked ``float32``; a
    float32 run deselects every test that is not marked ``float32``.  The
    deselected tests are reported through ``pytest_deselected``, so they
    appear in pytest's own deselected count like tests removed by ``-m`` or
    ``-k``.

    Parameters
    ----------
    config : pytest.Config
        The configuration of the process, whose hook reports the deselected
        tests.
    items : list of pytest.Item
        The collected tests.  Filtered in place.
    """
    float32_run = not X64
    kept: list[pytest.Item] = []
    deselected: list[pytest.Item] = []
    for item in items:
        marked = item.get_closest_marker("float32") is not None
        (kept if marked == float32_run else deselected).append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept


@pytest.hookimpl(tryfirst=True)
def pytest_collection_finish(session: pytest.Session) -> None:
    """Stop the run if a test module changed ``jax_enable_x64`` while collected.

    Every test module is imported during collection, and the flag must hold
    the run's precision when that import is over: a module that switches it
    (to enable x64 for itself, say) would give the modules collected after it
    a different precision from the one the run claims to use.  The run ends
    with exit status 3 and the message below, before any test is reported
    or started, and ``--collect-only`` is covered too.

    The hook is a ``tryfirst`` implementation of ``pytest_collection_finish``,
    the first point at which collection is complete and the first thing that
    runs there, so it comes before the terminal reporter lists the collected
    tests and before an xdist worker sends its tests to the controller.

    It raises instead of calling ``pytest.exit`` because of xdist.  Under
    ``-n`` the test modules are imported, and this check runs, in the
    workers; the message of ``pytest.exit`` in a worker never reaches the
    controller, which then only reports that it has no workers left, while an
    exception raised in a worker is forwarded to the controller as an
    internal error together with its text.  An internal error is exit status
    3, in a serial run as well.

    Parameters
    ----------
    session : pytest.Session
        The session whose collection has finished.  Unused: the check reads
        the process-wide flag.

    Raises
    ------
    RuntimeError
        If ``jax_enable_x64`` differs from the run's precision.
    """
    if bool(jax.config.jax_enable_x64) != X64:
        raise RuntimeError("a test module changed jax_enable_x64 during collection")


# ---------------------------------------------------------------------------
# PRNG key fixture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def rng_key():
    return jax.random.PRNGKey(42)


# ---------------------------------------------------------------------------
# Third-party oracle availability (strict oracle mode)
# ---------------------------------------------------------------------------

#: Environment variable that switches oracle imports from "skip when
#: missing" to "fail when missing".  Set in every CI leg that runs the
#: test suite, so a leg whose environment silently lost ``statsmodels``
#: or ``arch`` reports red instead of quietly dropping the
#: cross-validation coverage those packages provide.
STRICT_ORACLES_ENV = "COPULAX_STRICT_ORACLES"

#: Values of :data:`STRICT_ORACLES_ENV` that mean "not strict".  Any
#: other non-empty value enables strict mode, so a typo'd truthy value
#: (``"yes"``, ``"True"``, ``"2"``) errs towards enforcement rather than
#: towards silently skipping.
_FALSY_ENV_VALUES = frozenset({"", "0", "false", "no", "off"})


def strict_oracles_enabled() -> bool:
    """Whether third-party oracle imports are mandatory.

    Returns
    -------
    bool
        ``True`` when the ``COPULAX_STRICT_ORACLES`` environment
        variable is set to anything other than ``""``, ``"0"``,
        ``"false"``, ``"no"`` or ``"off"`` (case-insensitive).
    """
    return (
        os.environ.get(STRICT_ORACLES_ENV, "").strip().lower() not in _FALSY_ENV_VALUES
    )


def require_oracle(modname: str) -> ModuleType:
    """Import a third-party oracle package used for cross-validation.

    Drop-in replacement for ``pytest.importorskip`` at every
    ``statsmodels`` / ``arch`` call site.  Outside strict mode the
    semantics are unchanged (a missing oracle skips the dependent
    tests); under strict mode a missing oracle is a hard failure, so an
    environment that lost its dev extras cannot silently erase the
    independent verification those packages provide.

    Parameters
    ----------
    modname : str
        Fully-qualified module path to import, e.g. ``"arch"`` or
        ``"statsmodels.tsa.stattools"``.

    Returns
    -------
    ModuleType
        The imported module.

    Raises
    ------
    Failed
        If the module cannot be imported and strict oracle mode is
        active (see :func:`strict_oracles_enabled`).
    Skipped
        If the module cannot be imported and strict oracle mode is
        inactive.
    """
    try:
        return importlib.import_module(modname)
    except ImportError as exc:
        reason = f"{modname!r} could not be imported ({exc})"

    if strict_oracles_enabled():
        pytest.fail(
            f"oracle package missing under strict mode "
            f"({STRICT_ORACLES_ENV} is set): {reason}. Cross-validation "
            f"oracles are mandatory in this configuration -- install the "
            f"dev extras (pip install '.[dev]') or unset "
            f"{STRICT_ORACLES_ENV} to restore skip-on-missing behaviour.",
            pytrace=False,
        )
    pytest.skip(f"oracle unavailable: {reason}", allow_module_level=True)


# ---------------------------------------------------------------------------
# Scipy parameter mapping infrastructure
# ---------------------------------------------------------------------------


def _copulax_to_scipy_normal(params):
    return scipy.stats.norm(loc=float(params["mu"]), scale=float(params["sigma"]))


def _copulax_to_scipy_student_t(params):
    return scipy.stats.t(
        df=float(params["nu"]), loc=float(params["mu"]), scale=float(params["sigma"])
    )


def _copulax_to_scipy_gamma(params):
    # CopulAX Gamma uses rate parameterization: f(x) propto x^{a-1} exp(-b*x)
    # scipy.stats.gamma uses shape/scale: f(x) propto x^{a-1} exp(-x/scale)
    # so scale = 1/beta
    return scipy.stats.gamma(
        a=float(params["alpha"]), scale=1.0 / float(params["beta"])
    )


def _copulax_to_scipy_exponential(params):
    # CopulAX Exponential is rate-parameterised: f(x) = lamb * exp(-lamb * x).
    # scipy.stats.expon uses scale = 1/lamb.
    return scipy.stats.expon(scale=1.0 / float(params["lamb"]))


def _copulax_to_scipy_lognormal(params):
    # CopulAX: X = exp(mu + sigma*Z), Z ~ N(0,1)
    # scipy.stats.lognorm: s=sigma (shape), scale=exp(mu)
    return scipy.stats.lognorm(
        s=float(params["sigma"]), scale=np.exp(float(params["mu"]))
    )


def _copulax_to_scipy_uniform(params):
    a, b = float(params["a"]), float(params["b"])
    return scipy.stats.uniform(loc=a, scale=b - a)


def _copulax_to_scipy_ig(params):
    # CopulAX IG (Inverse Gamma): f(x) propto x^{-alpha-1} exp(-beta/x)
    # scipy.stats.invgamma: a=alpha, scale=beta
    return scipy.stats.invgamma(a=float(params["alpha"]), scale=float(params["beta"]))


def _copulax_to_scipy_gen_normal(params):
    # CopulAX GenNormal: params (mu, alpha, beta) where alpha=scale, beta=shape
    # scipy.stats.gennorm: beta=shape, loc=mu, scale=alpha
    return scipy.stats.gennorm(
        beta=float(params["beta"]),
        loc=float(params["mu"]),
        scale=float(params["alpha"]),
    )


def _copulax_to_scipy_gig(params):
    # CopulAX GIG: lamb, chi, psi
    # scipy.stats.geninvgauss: p=lamb, b=sqrt(chi*psi), scale=sqrt(chi/psi)
    lam = float(params["lamb"])
    chi = float(params["chi"])
    psi = float(params["psi"])
    b = np.sqrt(chi * psi)
    scale = np.sqrt(chi / psi)
    return scipy.stats.geninvgauss(p=lam, b=b, loc=0, scale=scale)


def _copulax_to_scipy_wald(params):
    # CopulAX Wald (Inverse Gaussian):
    #     f(x) = sqrt(lamb/(2*pi*x^3)) * exp(-lamb*(x-mu)^2/(2*mu^2*x))
    # scipy.stats.invgauss uses f(x, mu_sp) with a scale param;
    # mapping: mu_sp = mu/lamb, scale = lamb
    mu_cx = float(params["mu"])
    lamb_cx = float(params["lamb"])
    return scipy.stats.invgauss(mu=mu_cx / lamb_cx, scale=lamb_cx)


def _copulax_to_scipy_nig(params):
    # CopulAX NIG: mu (loc), alpha (tail), beta (asymmetry), delta (scale)
    # scipy.stats.norminvgauss(a, b, loc, scale) with a=alpha*delta, b=beta*delta
    mu = float(params["mu"])
    alpha = float(params["alpha"])
    beta = float(params["beta"])
    delta = float(params["delta"])
    return scipy.stats.norminvgauss(
        a=alpha * delta, b=beta * delta, loc=mu, scale=delta
    )


def _copulax_to_scipy_gh(params):
    # CopulAX GH: lamb, chi, psi, mu, sigma, gamma (McNeil 2005)
    # scipy genhyperbolic: p, a, b, loc, scale
    # Mapping for univariate:
    #   p = lamb
    #   delta = sigma * sqrt(chi)
    #   alpha = sqrt(psi + gamma^2/sigma^2) / sigma  (but need alpha*delta form)
    #   a = alpha * delta = sqrt(chi) * sqrt(psi + gamma^2/sigma^2)
    #         = sqrt(chi * psi + chi * gamma^2 / sigma^2)
    #   b = (gamma / sigma^2) * delta = gamma * sqrt(chi) / sigma
    #   loc = mu
    #   scale = delta = sigma * sqrt(chi)
    lam = float(params["lamb"])
    chi = float(params["chi"])
    psi = float(params["psi"])
    mu = float(params["mu"])
    sigma = float(params["sigma"])
    gamma = float(params["gamma"])

    delta = sigma * np.sqrt(chi)
    a = np.sqrt(chi * psi + chi * gamma**2 / sigma**2)
    b = gamma * np.sqrt(chi) / sigma
    return scipy.stats.genhyperbolic(p=lam, a=a, b=b, loc=mu, scale=delta)


# Central registry: CopulAX distribution name -> converter function
SCIPY_MAP = {
    "Normal": _copulax_to_scipy_normal,
    "Student-T": _copulax_to_scipy_student_t,
    "Gamma": _copulax_to_scipy_gamma,
    "Exponential": _copulax_to_scipy_exponential,
    "LogNormal": _copulax_to_scipy_lognormal,
    "Uniform": _copulax_to_scipy_uniform,
    "IG": _copulax_to_scipy_ig,
    "Gen-Normal": _copulax_to_scipy_gen_normal,
    "GIG": _copulax_to_scipy_gig,
    "GH": _copulax_to_scipy_gh,
    "NIG": _copulax_to_scipy_nig,
    "Wald": _copulax_to_scipy_wald,
}


def get_scipy_dist(dist, params):
    """Convert a CopulAX distribution + params to a frozen scipy dist.

    Returns None if no scipy equivalent is available.
    """
    converter = SCIPY_MAP.get(dist.name)
    if converter is None:
        return None
    return converter(params)


# ---------------------------------------------------------------------------
# Test point generation
# ---------------------------------------------------------------------------


def gen_test_points(dist, params, n=50):
    """Generate *n* test points spread across the distribution's support.

    Uses quantiles from the scipy equivalent when available, otherwise
    linspace within the support with a small margin.
    """
    support = np.array(dist._support(params)).flatten()
    lo, hi = float(support[0]), float(support[1])

    sp = get_scipy_dist(dist, params)
    if sp is not None:
        q = np.linspace(0.005, 0.995, n)
        pts = sp.ppf(q)
        # Filter out any non-finite values
        pts = pts[np.isfinite(pts)]
        if len(pts) >= n // 2:
            return jnp.array(pts)

    # Fallback: linspace within support
    if np.isinf(lo):
        lo = -50.0
    if np.isinf(hi):
        hi = 50.0
    margin = (hi - lo) * 0.01
    return jnp.linspace(lo + margin, hi - margin, n)


# ---------------------------------------------------------------------------
# Assertion helpers
# ---------------------------------------------------------------------------


def assert_scipy_logpdf_match(dist, params, x, rtol=1e-6, atol=1e-10):
    """Assert CopulAX logpdf matches scipy logpdf at test points *x*.

    Raises pytest.skip if no scipy equivalent exists.
    """
    sp = get_scipy_dist(dist, params)
    if sp is None:
        pytest.skip(f"No scipy equivalent for {dist.name}")

    cx_vals = np.asarray(dist.logpdf(x=jnp.array(x), params=params)).flatten()
    sp_vals = sp.logpdf(np.asarray(x).flatten())

    # Only compare where both are finite (skip tails where both are -inf)
    mask = np.isfinite(sp_vals) & np.isfinite(cx_vals)
    if mask.sum() == 0:
        pytest.skip("No finite comparison points")

    np.testing.assert_allclose(
        cx_vals[mask],
        sp_vals[mask],
        rtol=rtol,
        atol=atol,
        err_msg=f"{dist.name} logpdf mismatch vs scipy",
    )


def assert_scipy_cdf_match(dist, params, x, rtol=1e-5, atol=1e-10):
    """Assert CopulAX CDF matches scipy CDF at test points *x*."""
    sp = get_scipy_dist(dist, params)
    if sp is None:
        pytest.skip(f"No scipy equivalent for {dist.name}")

    cx_vals = np.asarray(dist.cdf(x=jnp.array(x), params=params)).flatten()
    sp_vals = sp.cdf(np.asarray(x).flatten())

    mask = np.isfinite(sp_vals) & np.isfinite(cx_vals)
    if mask.sum() == 0:
        pytest.skip("No finite comparison points")

    np.testing.assert_allclose(
        cx_vals[mask],
        sp_vals[mask],
        rtol=rtol,
        atol=atol,
        err_msg=f"{dist.name} CDF mismatch vs scipy",
    )


def assert_pdf_integrates_to_one(dist, params, rtol=1e-3):
    """Verify that the PDF integrates to ~1 over the support via quadrature."""
    support = np.array(dist._support(params)).flatten()
    lo, hi = float(support[0]), float(support[1])

    def pdf_func(x_val):
        val = dist.pdf(x=jnp.array(x_val), params=params)
        return val.flatten()[0]

    result, _ = quadgk(pdf_func, interval=(lo, hi))
    np.testing.assert_allclose(
        float(result),
        1.0,
        rtol=rtol,
        err_msg=f"{dist.name} PDF integrates to {float(result)}, not 1.0",
    )


def assert_inverse_consistency(
    dist, params, rtol=1e-3, n_points=20, maxiter=50, brent=True, nodes=100
):
    """Assert CDF(PPF(q)) ≈ q for quantiles in (0.05, 0.95).

    Defaults to ``brent=True`` (the machine-epsilon path) so inverse
    consistency can be checked at tight tolerances independent of
    cubic-spline discretisation.  Pass ``brent=False`` to verify the
    cubic path instead — use ``nodes`` to set the spline grid size.
    """
    q = jnp.linspace(0.05, 0.95, n_points)
    x = dist.ppf(q=q, params=params, brent=brent, nodes=nodes, maxiter=maxiter)
    q_recovered = dist.cdf(x=x, params=params).flatten()
    q_np = np.asarray(q)
    qr_np = np.asarray(q_recovered)

    mask = np.isfinite(qr_np) & np.isfinite(q_np)
    np.testing.assert_allclose(
        qr_np[mask], q_np[mask], rtol=rtol, err_msg=f"{dist.name} CDF(PPF(q)) != q"
    )


def assert_stats_match_scipy(dist, params, rtol=1e-5):
    """Assert stats() mean and variance match scipy equivalents."""
    sp = get_scipy_dist(dist, params)
    if sp is None:
        pytest.skip(f"No scipy equivalent for {dist.name}")

    cx_stats = dist.stats(params=params)
    sp_mean = sp.mean()
    sp_var = sp.var()

    if np.isfinite(sp_mean):
        np.testing.assert_allclose(
            float(cx_stats["mean"]),
            sp_mean,
            rtol=rtol,
            err_msg=f"{dist.name} mean mismatch",
        )

    if np.isfinite(sp_var) and sp_var > 0:
        np.testing.assert_allclose(
            float(cx_stats["variance"]),
            sp_var,
            rtol=rtol,
            err_msg=f"{dist.name} variance mismatch",
        )


# ---------------------------------------------------------------------------
# Generic helpers (ported from existing helpers.py)
# ---------------------------------------------------------------------------


def no_nans(output):
    return not np.any(np.isnan(np.asarray(output)))


def is_finite(output):
    return np.all(np.isfinite(np.asarray(output)))


def is_positive(output):
    return np.all(np.asarray(output) >= 0)


# ---------------------------------------------------------------------------
# Shared time-series series and fits
#
# The single home for every frozen series and every tiered fit that TWO
# OR MORE of the nine ``test_timeseries_*.py`` modules consume.  A module
# that is the only consumer of a series or a fit keeps its own fixture;
# the moment a second module wants the same thing, it belongs here.
#
# These fixtures are thin wrappers over
# ``copulax/tests/_timeseries_helpers.py``, which owns the frozen-corpus
# loader (:func:`series`), the process-wide fit registry
# (:func:`shared_fit`) and the tier definitions.  This module supplies
# only the pytest surface: what the fixture is called and which
# ``(series, model, tier)`` it names.
#
# Why function scope, and why no ``scope="module"`` / ``scope="session"``
# ----------------------------------------------------------------------
# The memoisation already happens one layer down and is *process*-wide:
# :func:`series` caches each converted array by name, and
# :func:`shared_fit` caches each fitted model under its full
# ``(tier, model signature, series, tag, data digest, fit arguments)``
# key.  A fixture
# body here is therefore a dict lookup.  Adding a pytest-level scope on
# top would not save the fit — it would only add a *second*, narrower
# cache whose lifetime is a module or a session, which is precisely the
# sharing boundary the registry exists to remove.  Function scope keeps
# one authority for "has this been computed yet".
#
# The values handed out are safe to share: frozen jax arrays and frozen
# equinox PyTrees that every consumer only reads.
# ``_timeseries_helpers.assert_snapshot_intact`` is the tripwire that
# keeps that true, and
# ``test_timeseries_variance.py::TestSharedRegistryCrossModule`` pins the
# cross-module identity these fixtures depend on.
#
# Import cost
# -----------
# ``_timeseries_helpers`` (and through it the frozen corpus and the
# rugarch reference data) is imported eagerly at the top of this file.
# Measured on 18 December 2026 in fresh interpreters, after 64-bit mode
# and the imports above it: 2.8 ms and 3.7 MiB of resident-set growth
# (median of 7) when the bytecode of the two data modules is cached, and
# about 94 ms and 66 MiB (median of 5) when it is not, which happens once,
# at the first import after a checkout or after a data module changes.
# That is not worth deferring.  ``copulax.timeseries`` is NOT — it costs a
# measured 118 ms / 36 MB, and pytest loads this conftest for the whole
# test tree, including univariate-only sessions that never touch a
# time-series fixture.  The three fit fixtures below therefore import
# their model class in the fixture body.  ``copulax.univariate`` is
# eager because every test module in the tree imports it anyway, so it
# is free here.
# ---------------------------------------------------------------------------

#: AR(1), phi = 0.5, n = 500.  Consumed by ``test_timeseries_diagnostics``
#: (shape / JIT / plot / p-value-range / unit-root checks) and
#: ``test_timeseries_plotting`` (the joint ArmaGarch plot fits).
SERIES_AR1_P050_N500_S42 = "ar1_p050_n500_s42"

#: AR(1), phi = 0.6, n = 500.  Consumed by ``test_timeseries_diagnostics``
#: and ``test_timeseries_plotting``.
SERIES_AR1_P060_N500_S42 = "ar1_p060_n500_s42"

#: GARCH(1, 1), n = 500.  Consumed by ``test_timeseries_plotting`` and
#: ``test_timeseries_variance``.
SERIES_GARCH11_N500_S2 = "garch11_n500_s2"

#: GARCH(1, 1), n = 1000.  Consumed by ``test_timeseries_diagnostics``
#: and ``test_timeseries_variance``.
SERIES_GARCH11_N1000_S42 = "garch11_n1000_s42"

#: GARCH(1, 1), n = 1500.  Consumed by ``test_timeseries_diagnostics``
#: and ``test_timeseries_summary``.
SERIES_GARCH11_N1500_S42 = "garch11_n1500_s42"

#: GARCH(1, 1), n = 2000.  Consumed by ``test_timeseries_summary`` and
#: ``test_timeseries_variance``.
SERIES_GARCH11_N2000_S2 = "garch11_n2000_s2"


@pytest.fixture
def ar1_p050_n500_s42():
    """Frozen AR(1) series, phi = 0.5, n = 500.

    Returns
    -------
    jax.Array
        The series ``ar1_p050_n500_s42``, shape ``(500,)``.
    """
    return series(SERIES_AR1_P050_N500_S42)


@pytest.fixture
def ar1_p060_n500_s42():
    """Frozen AR(1) series, phi = 0.6, n = 500.

    Returns
    -------
    jax.Array
        The series ``ar1_p060_n500_s42``, shape ``(500,)``.
    """
    return series(SERIES_AR1_P060_N500_S42)


@pytest.fixture
def garch11_n500_s2():
    """Frozen GARCH(1, 1) innovation series, n = 500.

    Returns
    -------
    jax.Array
        The series ``garch11_n500_s2``, shape ``(500,)``.
    """
    return series(SERIES_GARCH11_N500_S2)


@pytest.fixture
def garch11_n1000_s42():
    """Frozen GARCH(1, 1) innovation series, n = 1000.

    Returns
    -------
    jax.Array
        The series ``garch11_n1000_s42``, shape ``(1000,)``.
    """
    return series(SERIES_GARCH11_N1000_S42)


@pytest.fixture
def garch11_n1500_s42():
    """Frozen GARCH(1, 1) innovation series, n = 1500.

    Returns
    -------
    jax.Array
        The series ``garch11_n1500_s42``, shape ``(1500,)``.
    """
    return series(SERIES_GARCH11_N1500_S42)


@pytest.fixture
def garch11_n2000_s2():
    """Frozen GARCH(1, 1) innovation series, n = 2000.

    Returns
    -------
    jax.Array
        The series ``garch11_n2000_s2``, shape ``(2000,)``.
    """
    return series(SERIES_GARCH11_N2000_S2)


@pytest.fixture
def ar1_p060_n500_s42_normal_fit_standard():
    """``AR(p=1)`` with Normal residuals on ``ar1_p060_n500_s42``, STANDARD.

    Consumed by ``test_timeseries_diagnostics`` (ARMA residual
    diagnostics) and ``test_timeseries_plotting`` (the mean-model plot
    surface).  Neither asserts on the location of the optimum, so the
    STANDARD budget applies.

    Returns
    -------
    copulax.timeseries.AR
        The fitted model — the registry's shared instance.
    """
    from copulax.timeseries import AR

    return shared_fit(
        AR(p=1, residual_dist=normal),
        SERIES_AR1_P060_N500_S42,
        tier=STANDARD,
    )


@pytest.fixture
def garch11_n500_s2_normal_fit_standard():
    """``GARCH(1, 1)`` with Normal residuals on ``garch11_n500_s2``, STANDARD.

    The most-shared fit in the family: ``test_timeseries_plotting`` uses
    it for the variance plot surface, ``test_timeseries_variance`` for
    the NumPy recursion reference and for the cross-module registry
    identity probe.

    Returns
    -------
    copulax.timeseries.GARCH
        The fitted model — the registry's shared instance.
    """
    from copulax.timeseries import GARCH

    return shared_fit(
        GARCH(p=1, q=1, residual_dist=normal),
        SERIES_GARCH11_N500_S2,
        tier=STANDARD,
    )


@pytest.fixture
def garch11_n2000_s2_student_t_fit_standard():
    """``GARCH(1, 1)`` with Student-T residuals on ``garch11_n2000_s2``.

    STANDARD tier.  Consumed by ``test_timeseries_summary`` (the
    residual-law standard-error keys) and ``test_timeseries_variance``
    (the residual-law swap smoke test).  Both are structural checks, so
    they share one fit.

    Note that ``test_timeseries_summary`` separately fits the same model
    and series at the PRECISION tier for its AD-vs-FD Hessian check.
    That is a different registry key and a different optimum, so it
    stays a single-module fit in that module.

    Returns
    -------
    copulax.timeseries.GARCH
        The fitted model — the registry's shared instance.
    """
    from copulax.timeseries import GARCH

    return shared_fit(
        GARCH(p=1, q=1, residual_dist=student_t),
        SERIES_GARCH11_N2000_S2,
        tier=STANDARD,
    )


@pytest.fixture
def arch_module():
    """The ``arch`` package, for GARCH-family cross-validation.

    Consumed by ``test_timeseries_variance`` (four cross-validation
    classes), ``test_timeseries_standard_errors`` and
    ``test_timeseries_summary``.  Skips the requesting test when ``arch``
    is unavailable, or fails it under strict oracle mode — see
    :func:`require_oracle`.

    Returns
    -------
    ModuleType
        The imported ``arch`` module.
    """
    return require_oracle("arch")


# ---------------------------------------------------------------------------
# End-of-session reporting
# ---------------------------------------------------------------------------

#: Prefix of the one-line shared-fit-registry report below.  Distinctive
#: enough to grep out of a CI leg log without matching anything else the
#: suite prints.
FIT_REGISTRY_REPORT_PREFIX = "[fit-registry]"


def pytest_sessionfinish(
    session: pytest.Session,
    exitstatus: int | pytest.ExitCode,
) -> None:
    """Emit this process's shared-fit-registry key count, once.

    This is the repository's only end-of-session hook, and the construct
    is what the job requires: the registry is complete only after the last
    test in the process has run, and no fixture — not even a
    session-scoped one — is called at that moment, so there is no
    fixture-shaped way to observe the number this line reports.  It
    fires for every run that collects from ``copulax/tests/`` (the
    directory this conftest governs), which is every invocation the
    project documents.

    What the number means
    ---------------------
    :func:`copulax.tests._timeseries_helpers.shared_fit` collapses every
    identical fit request to one computation, so the key count is the
    number of DISTINCT model fits the process actually paid for.
    Recording it on every run reduces "did that test edit change the
    real fitting workload?" to a diff of one line, with none of the
    wall-clock noise a timing comparison carries.

    Per-process semantics: never sum these across workers
    -----------------------------------------------------
    The registry is a module-level dict, so under ``pytest-xdist`` every
    worker process owns a separate one and can only report its own
    share; a fit two workers both need is computed twice and counted
    once on each.  The line therefore names its emitter:

    * ``worker=serial`` — no xdist.  The count IS the suite's total
      number of distinct fits, and this is the figure the phase's
      invariant artefact records.
    * ``worker=gw<N>`` — one xdist worker's own registry.  Summing these
      does NOT give a suite total: the sum over-counts by exactly the
      cross-worker duplication the registry exists to remove, so a
      distributed run's lines are per-worker diagnostics only.
    * ``worker=controller`` — the xdist controller, which schedules
      tests but runs none, so its registry is legitimately empty.  It is
      reported rather than suppressed so that every process in a run
      accounts for itself.

    Parameters
    ----------
    session : pytest.Session
        The finished session.  Read only for the resolved worker count,
        which is what distinguishes a serial run from an xdist
        controller.
    exitstatus : int or pytest.ExitCode
        The session's exit status.  Unused: the count is a workload
        record, reported whether the run passed or failed.  Declared
        because it is part of the ``pytest_sessionfinish`` hook
        specification.
    """
    # ``_timeseries_helpers`` is already imported at module scope (see the
    # import-cost note above), so this costs a ``sys.modules`` lookup and
    # keeps the reporting path's single dependency stated where it is used.
    from copulax.tests._timeseries_helpers import registry_keys

    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if worker is None:
        # xdist sets that variable in workers only, so its absence alone
        # cannot tell a serial run from the controller of a distributed
        # one; the requested process count is what separates them.
        worker = (
            "controller"
            if getattr(session.config.option, "numprocesses", None)
            else "serial"
        )

    # stderr rather than the terminal reporter: it survives pytest's output
    # capture in both serial and worker processes, and it is the stream CI
    # leg logs collect alongside the test report.
    print(
        f"{FIT_REGISTRY_REPORT_PREFIX} worker={worker} "
        f"unique-fits={len(registry_keys())}",
        file=sys.stderr,
    )


# ---------------------------------------------------------------------------
# xdist scheduling
# ---------------------------------------------------------------------------


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_make_scheduler(
    config: pytest.Config, log: Any
) -> "FitScopeScheduling | None":
    """Keep the tests that share an ARMA-GARCH matrix fit on one xdist worker.

    ``--dist loadscope`` stays the mode the suite is run with; what changes
    is the unit of work it distributes.  Under xdist's own rule that unit is
    a test class, so every worker that runs a class of the matrix module
    repeats the fit of each label the class uses.
    :class:`copulax.tests._xdist_scopes.FitScopeScheduling` groups the tests
    of one label instead; that module holds the rule and the reasoning.

    The hook specification belongs to ``pytest-xdist``, so the hook is
    declared optional and the scheduler is imported only once the hook runs.
    A run without xdist never calls it, and this conftest still loads.

    xdist calls the hook in the controller, which collects no tests and so
    loads only its initial conftests.  The hook therefore takes effect only
    when this file is one of them: when ``copulax/tests/`` or a path inside
    it is on the command line, as in every invocation the project documents
    and every CI leg.  In a run started without a path from the repository
    root (a bare ``pytest -n 4 --dist loadscope``), or with ``--pyargs``,
    only the workers load this file; the hook is never called, xdist builds
    its own ``--dist loadscope`` scheduler, nothing fails, and the tests of
    one matrix label can again be fitted on several workers.

    Parameters
    ----------
    config : pytest.Config
        The controller's configuration.  Read only for the ``--dist`` mode.
    log : Any
        xdist's log producer, handed on to the scheduler unchanged.

    Returns
    -------
    FitScopeScheduling or None
        The grouping scheduler when ``--dist loadscope`` was requested.
        ``None`` for every other mode, which leaves xdist to build its own
        scheduler for that mode.
    """
    if config.getoption("dist") != "loadscope":
        return None
    from copulax.tests._xdist_scopes import FitScopeScheduling

    return FitScopeScheduling(config, log)
