"""Known defects of the library, and a failing test for each one that a test can serve.

The status audit of December 2026 found defects that are fixed during the 4.0.0 work.
This module is their register inside the test suite: every defect has an identifier and
a value that says where the defect is and, in one sentence, what is wrong. A defect that
a test can serve has exactly one test that asserts the correct behaviour. Such a test
fails today, so it carries :func:`known_defect`, which marks it as an expected failure.

The convention:

* The test of a defect is a top-level function of this module named ``test_<id>_…``,
  with the id in lower case and its hyphens as underscores, as in ``test_d_4a_1a_…``
  for ``D-4a-1a``.
* The commit that fixes a defect removes the mark from its test and moves the
  identifier from ``KNOWN_DEFECTS`` to ``FIXED``. The mark is strict: a test that starts
  to pass fails the suite until that is done.
* A known-defect test fails through ``assert`` only. Any other exception is a real
  failure, so that an expected failure cannot hide a test that is itself broken. A test
  of "this call must raise" therefore asserts :func:`raised`. A test of "this call must
  not raise" asserts ``not raised(...)``, and every call of :func:`raised` names the
  exception class it is about, so that an exception of another class inside the call
  stays a real failure.
* No other test module marks expected failures; ``ALLOWED`` lists the exceptions.
* Every defect the audit registered is a key of exactly one of ``KNOWN_DEFECTS``,
  ``UNDECIDED``, ``NO_TEST`` and ``FIXED``. A defect that no test can serve is in
  ``NO_TEST``, and its value also says why; one whose correct behaviour is still an
  open question is in ``UNDECIDED``, and its value also asks the question.
"""

import re
from collections.abc import Callable
from itertools import combinations
from pathlib import Path
from typing import TypeVar

import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats

from copulax._src._distributions import Univariate
from copulax.univariate import student_t

_Test = TypeVar("_Test", bound=Callable[..., object])

# id -> where the defect is, then a colon and one sentence on what is wrong. A defect
# that has a test in this module.
KNOWN_DEFECTS: dict[str, str] = {
    # Univariate families and shared numerics
    "D-4a-1a": (
        "default `ppf` (cubic grid, 100 nodes) of student_t, wald, asym_gen_normal, "
        "gh, gig, nig, skewed_t: Interpolated quantile is wrong unless location ≈ 0 "
        "and scale ≈ 1."
    ),
    "D-4a-10a": "`gamma.fit`: A fit on data scaled by 100 returns its starting values.",
    "D-4a-10b": "`gig.fit`: A fit on data scaled by 1000 returns its starting values.",
    "D-4a-11": (
        "`skewed_t.fit` default (em): On exactly symmetric data the fit returns "
        "ν=1e7, σ=1.3e-4."
    ),
    "D-4a-12a": (
        "`skewed_t.logpdf` ν-derivative at exactly γ=0 (root cause B7-4): The autodiff "
        "ν-derivative is wrong at γ=0."
    ),
    "D-4a-12b": (
        "`skewed_t.cdf` ν-derivative at γ=0: The cdf gradient in ν has the wrong sign."
    ),
    "D-4a-13": (
        "`gig.cdf` parameter gradients: In float32 the gradients in λ and χ are "
        "exactly 0."
    ),
    "D-4a-14a": (
        "`ppf(..., brent=True)` of every family (also default `ppf` for size<3): "
        "A q outside [1e-5, 1−1e-5] silently returns the 1e-5 or 1−1e-5 quantile."
    ),
    "D-4a-14b": (
        "default `ppf` (interpolation) of the numerical families: The clamp of "
        "D-4a-14a on the default path; removing it exposes a wrong tail interpolant."
    ),
    "D-4a-16a": "`wald.rvs` in float32: Returns zeros and negatives.",
    "D-4a-16b": (
        "`asym_gen_normal.stats` skewness in float32: Catastrophic cancellation."
    ),
    "D-4b-9a": "`gh.fit` default (em): The default iteration budget stalls.",
    "D-4b-9b": "`skewed_t.fit` default (em): The default budget stalls.",
    "D-4b-9c": "`gig.fit` default: The default budget stalls.",
    "D-4b-10": (
        "`student_t.fit` default (`ldmle`) for ν ≤ 4: The moment-targeted fit is "
        "unstable for ν ≤ 4."
    ),
    "B2-1": (
        "tails of the default `ppf` interpolant at location 0, scale 1: Interpolated "
        "tails are inaccurate even at standard parameters."
    ),
    "B2-2": (
        "`_T_EPS = 1e-6` bracket of `ppf`: Real-line quantiles stop near ±6.4e5; this "
        "shows only once the `_EPS` clamp is removed."
    ),
    "B2-3": (
        "`skewed_t.cdf`, upper tail: The cdf is high by a constant 5.23e-11 for "
        "x ≥ 248."
    ),
    "B2-4": "`gamma.ppf`, lower tail: ppf(1e-20) returns 2.2e-308.",
    "B2-5": "`ig.ppf` (inverse gamma): ppf(1e-20) returns 0.0.",
    "B2-6": (
        "`gen_normal.ppf` tails: Returns −inf below about 1e-16 in x64 (q ≤ 1e-8 in "
        "float32)."
    ),
    "B2-7": (
        "`jax.grad` of `gen_normal.ppf` at q=0.5: NaN at the median: on the default "
        "path for q and the parameters, on the Brent path for α."
    ),
    "B3-2": (
        "`gig.logpdf` with x64 enabled after import: Import-time constants stay at "
        "float32 accuracy."
    ),
    "B3-3": (
        "`gig.cdf` with x64 enabled after import: Import-time constants stay at "
        "float32 accuracy."
    ),
    "B3-4": "`skewed_t.cdf` with x64 enabled after import: The cdf shifts by 2.3e-8.",
    "A3-1": (
        "`copulax.special.stdtr` and `student_t.cdf`, ν-derivative: The autodiff "
        "ν-derivative of the t cdf is hard-coded to 0; the ppf's ν-derivative is also "
        "0, through the implicit-function rule."
    ),
    "B3-1": (
        "`copulax.special.log_kv` with x64 enabled after import: Import-time constants "
        "stay at float32 accuracy."
    ),
    "B7-4": (
        "`copulax.special.log_kv` order-derivative at small argument: The Bessel "
        "order-derivative is wrong at small argument. It is the root cause of "
        "D-4a-12a/b, B7-5 and B7-6."
    ),
    # Copulas
    "D-4a-1b": (
        "joint `rvs` of every copula (marginal ppf with brent=False, nodes=100): "
        "Copula sampling inherits the default-ppf error in its margins."
    ),
    "D-4a-3a": (
        "`frank_copula.fit_copula`, θ>0: The Frank fit is inaccurate for positive "
        "dependence."
    ),
    "D-4a-3b": (
        "`frank_copula.fit_copula`, θ<0: Any negative dependence is fitted as −100."
    ),
    "D-4a-4a": (
        "`frank_copula.copula_rvs`, large θ: The sampler produces too little "
        "dependence at large θ."
    ),
    "D-4a-4b": (
        "`frank_copula.copula_rvs`, θ<0: Negative θ produces positive dependence."
    ),
    "D-4a-5b": (
        "`student_t_copula.fit_copula` (fc_mle), ν: The fitted ν is not the likelihood "
        "maximiser; it stays at or near the moment start."
    ),
    "D-4a-5c": "`student_t_copula.fit_copula`, ν box: A box caps ν near 10.",
    "D-4a-6a": (
        "`skewed_t_copula.fit_copula` default (fc_mle), P from the Kendall inversion "
        "sin(πτ/2): The default fit never estimates P, and the inversion is biased "
        "under skewness."
    ),
    "D-4a-7a": (
        "`copula_logpdf`, joint `logpdf` and fits of the Gaussian, Student-t, GH and "
        "skewed-t copulas: The density is clipped in the tails (u is clipped to "
        "[1e-4, 1−1e-4])."
    ),
    "D-4a-7b": (
        "joint `rvs` of every copula: Every margin is truncated at its 1e-4 quantiles, "
        "with point masses at the bounds."
    ),
    "D-4a-8a": (
        "`aic`/`bic` of gaussian_copula: Elliptical copula AIC/BIC count zero copula "
        "parameters."
    ),
    "D-4a-8b": (
        "`aic`/`bic` of every copula, including the Archimedean ones: Marginal "
        "parameters are never counted."
    ),
    "D-4a-9": (
        "`gumbel_copula.fit_copula`: Returns θ<1, outside Gumbel's parameter space, "
        "with no warning."
    ),
    "D-4b-1": (
        "`amh_copula.copula_rvs`, θ<0: The sampler for θ<0 does not produce the AMH "
        "copula."
    ),
    "D-4b-2a": "`frank_copula.copula_cdf`, large θ: The cdf exceeds 1 or overflows.",
    "D-4b-2b": "`frank_copula.copula_logpdf`, large θ: The density breaks at large θ.",
    "A3-2": (
        "ν-gradient of the `student_t_copula` log-likelihood (grad of summed "
        "`copula_logpdf`): The copula log-likelihood's ν-gradient has the wrong sign, "
        "because the quantile-transport term is missing."
    ),
    "B2-8": "`amh_copula.fit_copula`: Returns θ = 1.009, outside [−1, 1).",
    "B2-9": (
        "`joe_copula.copula_logpdf`, deep lower tail: Returns +inf at (1e-10, 1e-10)."
    ),
    "B2-10": (
        "`copula_logpdf` of frank_copula and amh_copula with an exact-0 coordinate: "
        "Returns NaN where the density is finite."
    ),
    "B7-6": (
        "`skewed_t_copula` log-likelihood ν-gradient at γ=0 (the fc_mle start): Wrong; "
        "the root cause is B7-4."
    ),
    "B7-7": (
        "`skewed_t_copula.fit_copula()` default (fc_mle, Adam rate 0.01, 200 "
        "iterations): The default stays near its start, ends far below the maximum, "
        "and takes about 4.4 minutes."
    ),
    "B7-8": (
        "`gh_copula` parameterisation: Not identified: the density is unchanged under "
        "(χ, ψ, γ) → (χ/k, kψ, √k·γ)."
    ),
    # Multivariate, time series, other
    "D-4a-2": (
        "`mvt_skewed_t.fit` default (em): The default fit forces det Σ to the sample "
        "covariance's determinant and ends far below the maximum."
    ),
    "D-4a-17": (
        '`mvt_student_t.fit(method="mle")`: Raises, although the 3.0.0 changelog '
        "advertises it."
    ),
    "D-4b-12": (
        "pairwise Kendall's τ behind the `*kendall` estimators: No tie correction "
        "(tau-a)."
    ),
    "D-4b-13": (
        '`stats()["skewness"]` of mvt_skewed_t and mvt_gh: Returns γ, not the skewness.'
    ),
    "D-4b-14": (
        'multivariate `fit` at d=1: d=1 fits crash ("Argument to jax.numpy.tril must '
        'be at least 2D").'
    ),
    "B1-1": (
        "`logpdf` of mvt_normal, mvt_student_t, mvt_skewed_t, mvt_gh: A Σ that is not "
        "positive-definite (negative-definite or indefinite) gives a finite density."
    ),
    "B1-2": (
        "`logpdf` of mvt_normal, mvt_student_t, mvt_skewed_t and mvt_gh, with a "
        "non-symmetric Σ: A non-symmetric Σ gives a finite density."
    ),
    "B1-3": (
        "`rvs` of mvt_normal, mvt_student_t, mvt_skewed_t and mvt_gh, with a "
        "non-symmetric Σ: Sampling silently uses the lower triangle."
    ),
    "B1-4": (
        "denoising behind the `rm_*` estimators: The test `> 0` lets numerically zero "
        "eigenvalues through."
    ),
    "B1-5": (
        "`mvt_normal.fit` (default `pearson`) on exactly collinear data: Returns a "
        "singular Σ (minimum eigenvalue 7.6e-16) with a finite logpdf of +14.54."
    ),
    "B7-5": (
        "`mvt_skewed_t.logpdf` ν-derivative at γ=0: Wrong; the root cause is B7-4. Any "
        "gradient-based skewed-t fit sitting at γ = 0 exactly is affected."
    ),
    "D-4a-18a": (
        "`EGARCH.forecast`, analytical h=1: The forecast swaps α and γ relative to the "
        "fit."
    ),
    "D-4a-18b": (
        '`EGARCH.rvs` and `EGARCH.forecast(method="simulation")`: Simulation swaps '
        "α and γ."
    ),
    "D-4a-18c": (
        "`ArmaGarch(var_model=EGARCH).forecast`: The joint-model forecast swaps "
        "α and γ."
    ),
    "D-4a-18d": (
        "`ArmaGarch(var_model=EGARCH).rvs`: Joint-model simulation swaps α and γ."
    ),
    "D-4a-19": (
        "`ArmaGarch.fit`, ARMA(0,0) + GARCH(1,1): The joint fit depends on the series "
        "level, and every fit reports converged=True."
    ),
    "D-4a-20": (
        "`ARMA.fit().standard_errors_`: Negative variances are clamped to a standard "
        "error of exactly 0, with no warning."
    ),
    "D-4a-21": (
        "`ARMA(p=0, q=1).fit`: About 5-7% of fits end at θ=±0.999999 with "
        "log-likelihood −inf; most report converged."
    ),
    "D-4a-22": (
        '`GARCH.fit(init="sample")`: Reports converged while 42 and 73 log-likelihood '
        "units short (2 of 3 seeds)."
    ),
    "D-4a-23": (
        "`n_params`, `aic` and `bic` of "
        "`ArmaGarch((1, 1), IGARCH, (1, 1), residual_dist=normal)`: Counts 6 "
        "parameters, not 5 (β=1−α is not free), so AIC is 2 too high."
    ),
    "D-4a-24": (
        "GARCH `standard_errors_` when x64 is enabled after `import copulax`: Standard "
        "errors become NaN on return-scale data."
    ),
    "D-4a-25": (
        "fit warning text of the time-series models: The warning points to "
        "`copulax.timeseries.DataScaler`, which does not exist."
    ),
    "D-4b-4": (
        "squared-residual Ljung-Box (McLeod-Li) in the ARMA diagnostics: Subtracts p+q "
        "degrees of freedom and rejects 23.5% of the time at a nominal 5%."
    ),
    "D-4b-5": (
        "`IGARCH` standard errors: Standard errors ignore the α+β=1 constraint (18% "
        "too large on ω)."
    ),
    "D-4b-6a": (
        '`ARMA.forecast` "variance", analytical (per step) vs simulation (cumulative): '
        "The same key means per-step variance in one method and cumulative variance in "
        "the other."
    ),
    "D-4b-6b": (
        '`ArmaGarch.forecast` "variance", analytical vs simulation: The split of '
        "D-4b-6a in the joint model."
    ),
    "D-4b-7": (
        "save/load of fitted time-series models: Save/load drops the convergence "
        "fields."
    ),
    "D-4b-8": (
        "residual shape parameters in ARMA, GARCH and joint fits: Shape parameters are "
        "optimised unconstrained."
    ),
    "D-4a-15": (
        "`rvs(key=None)` inside `lax.fori_loop`: Default keys repeat: identical draws "
        "on every iteration."
    ),
    "D-4b-15": (
        "`copulax.load()`: Imports any module named in the file and binds any "
        "callable, with no allow-list."
    ),
    "D-5-1": (
        "parameter dicts of every family (e.g. `normal.logpdf`): Extra keys are "
        "silently ignored, so Student-t parameters are accepted by `normal`."
    ),
}

# id -> as in KNOWN_DEFECTS, followed by the open question. A defect whose correct
# behaviour is a project decision still to be taken, so no test can assert it yet.
UNDECIDED: dict[str, str] = {}

# The reason shared by the defects of the copula fit methods that 4.0.0 replaces.
_REPLACED_FIT_METHODS = (
    "4.0.0 replaces the fit methods `mle`, `ecme`, `ecme_double_gamma` and "
    "`ecme_outer_gamma` of the GH and skewed-t copulas by one exact maximum likelihood "
    "fit, so a test of their accuracy would be deleted, not turned green."
)

# id -> as in KNOWN_DEFECTS, followed by "Not tested:" and why no test serves the
# defect. A defect that a test cannot serve.
NO_TEST: dict[str, str] = {
    "D-4a-6b": (
        '`skewed_t_copula.fit_copula(method="ecme")`: ECME, which uses the fixed-x '
        "objective, ends far from the truth and below the maximum. Not tested: "
        + _REPLACED_FIT_METHODS
    ),
    "D-4b-3": (
        '`fit_copula(method="ecme_outer_gamma")` Σ update (skewed-t and GH): The Σ '
        "update is not the M-step. Not tested: " + _REPLACED_FIT_METHODS
    ),
    "B7-1": (
        '`skewed_t_copula.fit_copula(method="ecme_double_gamma")`: The fixed-x fit '
        "stops short of the maximum and gets worse with more iterations. Not tested: "
        + _REPLACED_FIT_METHODS
    ),
    "B7-2": (
        '`skewed_t_copula.fit_copula(method="mle")` (fixed-x): Drops the '
        "quantile-transport term and misses the maximum. Not tested: "
        + _REPLACED_FIT_METHODS
    ),
    "B7-3": (
        '`skewed_t_copula.fit_copula(method="ecme_outer_gamma")`: The fit collapses to '
        "ρ = 1. Not tested: " + _REPLACED_FIT_METHODS
    ),
    "B7-9": (
        "`gh_copula.fit_copula` with mle, ecme, ecme_double_gamma and "
        "ecme_outer_gamma: All four fixed-x methods end below a trivial start. "
        "Not tested: " + _REPLACED_FIT_METHODS
    ),
    "B2-11": (
        "multivariate copula fits meeting a NaN objective: A fit that meets NaN "
        "silently returns its starting value. Not tested: no input triggers it at this "
        "commit. It moves to `KNOWN_DEFECTS` if one is found."
    ),
}

# id -> the value it had in KNOWN_DEFECTS. A defect that has been fixed; its test no
# longer carries the mark.
FIXED: dict[str, str] = {}

# The number of defects the status audit of December 2026 registered. Each is a key of
# exactly one of the four tables above.
REGISTER_ROWS = 89

# path under copulax/tests, in POSIX form -> the reason. The test files other than this
# module that may contain the word "xfail"; an entry is removed once its file no longer
# does.
ALLOWED: dict[str, str] = {
    "test_export.py": (
        "74 parametrised cases fail because a call without a key goes through a "
        "run-time callback that cannot be exported. They stay marked until 4.0.0 makes "
        "un-keyed sampling inside a transformation an error."
    ),
}

# id -> the functions that carry it, filled when the module is imported.
_CARRIERS: dict[str, list[Callable[..., object]]] = {}


def known_defect(defect_id: str) -> Callable[[_Test], _Test]:
    """Mark a test as the one test of a known defect.

    Parameters
    ----------
    defect_id : str
        A key of ``KNOWN_DEFECTS``.

    Returns
    -------
    Callable
        A decorator. It records the function it decorates under ``defect_id`` and
        marks it as a strict expected failure that only an ``AssertionError``
        satisfies.

    Raises
    ------
    KeyError
        If ``defect_id`` is not a key of ``KNOWN_DEFECTS``.
    """
    if defect_id not in KNOWN_DEFECTS:
        raise KeyError(f"{defect_id!r} is not a key of KNOWN_DEFECTS")
    reason = f"{defect_id}: {KNOWN_DEFECTS[defect_id]}"
    mark = pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)

    def decorate(test: _Test) -> _Test:
        _CARRIERS.setdefault(defect_id, []).append(test)
        return mark(test)

    return decorate


def raised(fn: Callable[[], object], exc: type[BaseException]) -> bool:
    """Report whether calling ``fn`` raises ``exc``.

    A known-defect test asserts the result, so that it fails through ``assert`` while
    the defect is present: ``assert raised(...)`` where the call must raise, and
    ``assert not raised(...)`` where it must not. ``exc`` has no default, and the class
    it names decides what the test can hide. A test of "this call must not raise" names
    exactly the class the library raises today, so that any other exception inside the
    call, such as the ``TypeError`` of a wrong signature or the ``AttributeError`` of a
    misspelt name, is a real failure and not an expected one. A test of "this call must
    raise" names the class the fixed library is to raise where that is known, and
    ``Exception``, written out, where it is not.

    Parameters
    ----------
    fn : Callable
        Called with no arguments.
    exc : type of BaseException
        The exception that counts. An exception of another type propagates.

    Returns
    -------
    bool
        True when ``fn()`` raised ``exc``, False when it returned.
    """
    try:
        fn()
    except exc:
        return True
    return False


# ---------------------------------------------------------------------------
# The rules that keep the register honest
# ---------------------------------------------------------------------------

# The four tables, by name.
_TABLES: dict[str, dict[str, str]] = {
    "KNOWN_DEFECTS": KNOWN_DEFECTS,
    "UNDECIDED": UNDECIDED,
    "NO_TEST": NO_TEST,
    "FIXED": FIXED,
}

# The form of an id: the prefix of its part of the audit, a row number and an optional
# letter.
_ID_FORM = re.compile(r"^(A3|B[1-9]|D-4a|D-4b|D-5|N)-[0-9]+[a-d]?$")


def test_every_defect_has_exactly_one_test():
    """Each key of ``KNOWN_DEFECTS`` has exactly one test, one that pytest collects.

    The test of a defect is a function defined in this module, and its own name is the
    only global of the module whose name begins with ``test`` and that is bound to it.
    That name is ``test_``, then the id in lower case with its hyphens as underscores,
    then one more underscore, and the function is the test of no other id. No id
    outside ``KNOWN_DEFECTS`` has a test.
    """

    def name_of(test: Callable[..., object]) -> str:
        """The carrier's qualified name, with its module if that is not this one."""
        qualname = getattr(test, "__qualname__", repr(test))
        module = getattr(test, "__module__", None)
        return qualname if module == __name__ else f"{module}.{qualname}"

    module_globals = globals()
    problems: list[str] = []
    # id(function) -> its name and the ids it carries.
    carried: dict[int, tuple[str, list[str]]] = {}
    for defect_id in sorted(KNOWN_DEFECTS.keys() | _CARRIERS.keys()):
        tests = _CARRIERS.get(defect_id, [])
        names = [name_of(test) for test in tests]
        if defect_id not in KNOWN_DEFECTS:
            problems.append(
                f"{defect_id}: carried by {', '.join(names)}, but not a key of "
                "KNOWN_DEFECTS"
            )
        elif not tests:
            problems.append(f"{defect_id}: no test")
        elif len(tests) > 1:
            problems.append(f"{defect_id}: {len(tests)} tests: {', '.join(names)}")
        prefix = "test_" + defect_id.lower().replace("-", "_") + "_"
        for test in tests:
            name = name_of(test)
            _, ids = carried.setdefault(id(test), (name, []))
            ids.append(defect_id)
            short_name = getattr(test, "__name__", "")
            # pytest collects every function bound to a global of this module whose
            # name begins with "test". The carrier must be defined in this module, and
            # its own name must be the only such global bound to it.
            defined_here = getattr(test, "__module__", None) == __name__
            bound_names = [
                global_name
                for global_name, value in module_globals.items()
                if global_name.startswith("test") and value is test
            ]
            if not (defined_here and bound_names == [short_name]):
                problems.append(
                    f"{defect_id}: {name} is not a function of this module bound to "
                    "exactly one global whose name begins with test, its own name; "
                    "define it once, in this module, at the top level, under one name"
                )
            if not short_name.startswith(prefix):
                problems.append(
                    f"{defect_id}: {name} does not begin with {prefix}; rename it so "
                    "that it does"
                )
    for name, ids in carried.values():
        distinct = sorted(set(ids))
        if len(distinct) > 1:
            problems.append(
                f"{', '.join(distinct)}: {name} is the test of {len(distinct)} ids; "
                "give each id a test of its own"
            )
    assert not problems, (
        f"{len(problems)} problem(s). Each key of KNOWN_DEFECTS needs exactly one test "
        "in this module that carries known_defect(id); the id of a fixed defect moves "
        "to FIXED:\n" + "\n".join(problems)
    )


def test_the_four_tables_partition_the_register():
    """The four tables are pairwise disjoint and hold ``REGISTER_ROWS`` ids together."""
    problems = [
        f"{defect_id}: in {first} and in {second}"
        for (first, a), (second, b) in combinations(_TABLES.items(), 2)
        for defect_id in sorted(a.keys() & b.keys())
    ]
    held = sum(len(table) for table in _TABLES.values())
    if held != REGISTER_ROWS:
        problems.append(
            f"the four tables hold {held} ids; the register has {REGISTER_ROWS} rows"
        )
    assert not problems, (
        f"{len(problems)} problem(s). Every defect of the register is a key of exactly "
        "one of KNOWN_DEFECTS, UNDECIDED, NO_TEST and FIXED:\n" + "\n".join(problems)
    )


def test_expected_failure_marks_live_only_here():
    """Only the files of ``ALLOWED`` contain the word ``xfail``, and each still does."""
    this_module = Path(__file__).resolve()
    tests = this_module.parent
    containing = {
        path.relative_to(tests).as_posix()
        for path in tests.rglob("*.py")
        if path != this_module and "xfail" in path.read_text(encoding="utf-8")
    }
    problems = [
        f"{name}: contains the word 'xfail' and is not a key of ALLOWED"
        for name in sorted(containing - ALLOWED.keys())
    ]
    for name in sorted(ALLOWED):
        path = tests / name
        if not path.is_file():
            problems.append(
                f"ALLOWED lists {name}, which is not a file under copulax/tests"
            )
        elif "xfail" not in path.read_text(encoding="utf-8"):
            problems.append(
                f"ALLOWED lists {name}, which no longer contains the word 'xfail'"
            )
    assert not problems, (
        f"{len(problems)} problem(s). A test marks an expected failure through "
        "known_defect in this module. Another test file may contain the word 'xfail' "
        "only as a key of ALLOWED, with the reason, and leaves ALLOWED once it no "
        "longer does:\n" + "\n".join(problems)
    )


def test_known_defect_rejects_an_unknown_id():
    """``known_defect`` of an id that is not a key of ``KNOWN_DEFECTS`` raises."""
    assert raised(lambda: known_defect("no-such-id"), KeyError)


def test_the_mark_is_strict_and_satisfied_by_assertions_only():
    """``known_defect`` adds one strict ``xfail`` mark that only assertions satisfy."""
    # An id of no register's form, so it can never be a real one: the test needs no
    # defect in the table, and still passes once the last defect is fixed.
    defect_id = "test-of-the-mark"
    carriers_before = {key: list(tests) for key, tests in _CARRIERS.items()}

    def carrier() -> None:
        """Stand in for the test of a defect; never called."""

    try:
        KNOWN_DEFECTS[defect_id] = "a stand-in, for the time of this test only."
        marked = known_defect(defect_id)(carrier)
        marks: list[pytest.Mark] = vars(marked)["pytestmark"]
        assert [mark.name for mark in marks] == ["xfail"]
        options = marks[0].kwargs
        assert options.get("strict") is True
        assert options.get("raises") is AssertionError
        assert str(options.get("reason")).startswith(defect_id)
    finally:
        # Neither the id nor the local function belongs to the register: remove both,
        # so that neither ever counts, whatever order the tests run in.
        KNOWN_DEFECTS.pop(defect_id, None)
        _CARRIERS.clear()
        _CARRIERS.update(carriers_before)


def test_raised_reports_only_the_named_exception():
    """``raised`` is true for the named exception, false on return; others propagate.

    The class has no default: a call of ``raised`` without it is a ``TypeError``.
    """
    assert raised(lambda: 1 / 0, ZeroDivisionError) is True
    assert raised(lambda: None, ZeroDivisionError) is False

    def naming_another_type() -> bool:
        return raised(lambda: 1 / 0, KeyError)

    # The ZeroDivisionError must leave raised(..., KeyError); the first assertion shows
    # that raised(..., ZeroDivisionError) then reports it.
    assert raised(naming_another_type, ZeroDivisionError) is True

    with pytest.raises(TypeError, match="'exc'"):
        raised(lambda: None)  # type: ignore[call-arg]


def test_ids_and_sentences_are_well_formed():
    """Every key of the four tables is an id, and every value one non-empty line."""
    problems: list[str] = []
    for name, table in _TABLES.items():
        for key, value in table.items():
            if not (isinstance(key, str) and _ID_FORM.fullmatch(key)):
                problems.append(f"{name}: {key!r} is not an id of the register's form")
            if not (isinstance(value, str) and value.strip()):
                problems.append(f"{name}[{key!r}]: the value is not a non-empty string")
            elif value.splitlines() != [value]:
                # splitlines knows every line boundary, \r and the Unicode ones too.
                problems.append(f"{name}[{key!r}]: the value has a line break")
    assert not problems, (
        f"{len(problems)} problem(s). A key is an id of the register, such as "
        "'D-4a-1a', 'B2-11' or 'N-1', and a value is one non-empty line:\n"
        + "\n".join(problems)
    )


# ---------------------------------------------------------------------------
# Univariate families and shared numerics
# ---------------------------------------------------------------------------


def _default_path_quantile(dist: Univariate, q: float, params: dict) -> float:
    """Return the quantile of the default ``ppf`` path at one probability.

    The default path (``brent=False``) interpolates a cubic spline built on a fixed
    grid, but it falls back to root-finding when fewer than three probabilities are
    asked for. The probability is therefore asked for three times, which keeps the
    call on the interpolated path; the spline does not depend on the probabilities
    asked for, so the three answers are equal.

    Parameters
    ----------
    dist : Univariate
        The family whose quantile is wanted.
    q : float
        The probability.
    params : dict
        The parameters of the family.

    Returns
    -------
    float
        The quantile the default path returns at ``q``.
    """
    return float(dist.ppf(jnp.full(3, q), params=params)[0])


@known_defect("D-4a-1a")
@pytest.mark.parametrize(
    ("nu", "mu", "sigma", "q"),
    [
        pytest.param(4.0, 0.0005, 0.01, 0.99, id="t4-return-scale-q0.99"),
        pytest.param(6.0, 150.0, 3.0, 0.5, id="t6-price-level-median"),
    ],
)
def test_d_4a_1a_quantile_off_unit_scale(nu, mu, sigma, q):
    """The default quantile of a Student-t law away from location 0 and scale 1.

    D-4a-1a: the default ``ppf`` builds its interpolant in a way that is accurate
    only near location 0 and scale 1. The correct value is the quantile of the
    t law, from ``scipy.stats.t.ppf``: 0.0379695 for t(ν = 4, μ = 0.0005, σ = 0.01)
    at q = 0.99, where the library returns 0.0464, and 150, the median by symmetry,
    for t(ν = 6, μ = 150, σ = 3), where the library returns 224. Relative tolerance
    1e-3, the accuracy the default path has at location 0 and scale 1: there it is
    within 3e-5 of the t quantile at q = 0.99, and a quantile at location μ and
    scale σ is μ + σ times the standard one.
    """
    params = {"nu": nu, "mu": mu, "sigma": sigma}
    expected = scipy.stats.t.ppf(q, nu, loc=mu, scale=sigma)
    observed = _default_path_quantile(student_t, q, params)
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=1e-3,
        err_msg=f"default ppf of t({nu}, {mu}, {sigma}) at q = {q}",
    )
