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
  stays a real failure. Only the library call stands inside the function handed to
  :func:`raised`; its arguments are built before it, so that an exception raised
  while building them never counts as the library's.
* A known-defect test fails on every platform, precision and dependency set the suite
  runs on, because its failure follows from the arithmetic of the defect and not from
  how one machine compiled or how far one solver stepped. A marked test that passes
  anywhere fails that run, since the mark is strict.
* No other test module marks expected failures; ``ALLOWED`` lists the exceptions.
* Every defect the audit registered is a key of exactly one of ``KNOWN_DEFECTS``,
  ``UNDECIDED``, ``NO_TEST`` and ``FIXED``. A defect that no test can serve is in
  ``NO_TEST``, and its value also says why; one whose correct behaviour is still an
  open question is in ``UNDECIDED``, and its value also asks the question.
"""

import importlib
import importlib.util
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import textwrap
import uuid
import warnings
import zipfile
from collections.abc import Callable, Iterator
from functools import cache, partial
from itertools import combinations
from pathlib import Path
from typing import TypeVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quadax
import scipy.optimize
import scipy.signal
import scipy.special
import scipy.stats

from copulax import load
from copulax._src._distributions import Univariate
from copulax._src.optimize import brent
from copulax._src.timeseries._joint import ArmaGarchTerminalState
from copulax._src.timeseries._variance import EGARCHTerminalState
from copulax._src.timeseries._warnings import ConvergenceWarning, DataScaleWarning
from copulax.copulas import (
    amh_copula,
    clayton_copula,
    frank_copula,
    gaussian_copula,
    gh_copula,
    gumbel_copula,
    independence_copula,
    joe_copula,
    skewed_t_copula,
    student_t_copula,
)
from copulax.multivariate import (
    corr,
    cov,
    mvt_gh,
    mvt_normal,
    mvt_skewed_t,
    mvt_student_t,
)
from copulax.preprocessing import DataScaler
from copulax.special import igammacinv, igammainv, kv, log_kv, stdtr, trigamma
from copulax.tests._isolated import run_isolated
from copulax.tests._r_reference.arma_garch_reference_data import RUGARCH_REFERENCE
from copulax.tests._r_reference.garch_standalone_reference_data import (
    GARCH_STANDALONE_REFERENCE,
)
from copulax.timeseries import (
    AR,
    ARMA,
    EGARCH,
    GARCH,
    GARCH_M,
    GJR_GARCH,
    IGARCH,
    MA,
    QGARCH,
    TGARCH,
    ArmaGarch,
    acf,
    adf,
    arch_lm,
    kpss,
    ljung_box,
    pacf,
    plot_acf,
    plot_pacf,
)
from copulax.univariate import (
    asym_gen_normal,
    batch_univariate_fitter,
    exponential,
    gamma,
    gen_normal,
    gh,
    gig,
    ig,
    lognormal,
    nig,
    normal,
    skewed_t,
    student_t,
    uniform,
    univariate_fitter,
    wald,
)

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
        "`ppf(..., brent=True)` of every family (also default `ppf` for size<3 in the "
        "families without a closed-form quantile): A q outside [1e-5, 1−1e-5] "
        "silently returns the 1e-5 or 1−1e-5 quantile."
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
        "The root-finding path of `ppf`: Quantiles come back as wrong finite numbers: "
        "beyond ±6.4e5 they lie outside the `_T_EPS = 1e-6` bracket (today, within the "
        "`_EPS` clamp, for the Student-t law at ν = 0.5, where q = 1e-5, 3e-5 and 1e-4 "
        "come back with the wrong sign in float64 and as the bracket's end, "
        "−664,006.5, in float32, and q = 3e-4 as −1,291,920.9 for −1,142,768, and at "
        "ν = 5 and σ = 1e6, where the quartiles ∓726,686.8 come back 1.5 % off), and "
        "inside it the solver's sign test loses the root when a product of residuals "
        "underflows (once the clamp is removed)."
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
        "path for q and β, on the Brent path for μ, α and β."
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
        "dependence at large θ, and its margins are not uniform."
    ),
    "D-4a-4b": (
        "`frank_copula.copula_rvs`, θ<0: Negative θ produces positive dependence, and "
        "the margins are not uniform."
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
        "`joe_copula.copula_logpdf`, deep lower tail: Returns −inf at (1e-10, 1e-10)."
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
        "`gh_copula.fit_copula`: The copula is unchanged under (χ, ψ, γ) → "
        "(χ/k, kψ, √k·γ), and the fit returns a member with E[W] ≠ 1 (1.430 at its "
        "start, 4.403 after the default 200 steps on a sample of 200), where the "
        "project decided on 19 December 2026 that every fit returns the six "
        "parameters (λ, χ, ψ, μ, Σ, γ) of the member with E[W] = 1."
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
        "non-symmetric Σ: Sampling silently uses the symmetric part (Σ + Σᵀ)/2."
    ),
    "B1-4": (
        "denoising behind the `rm_*` estimators: The test `> 0` lets every "
        "eigenvalue between zero and the floor δ through."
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
        "level."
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
        "The simulation returns the cumulative variance of the series, where the "
        "per-step variance of the innovation, as in the analytical method, is correct."
    ),
    "D-4b-6b": (
        '`ArmaGarch.forecast` "variance", analytical vs simulation: The split of '
        "D-4b-6a in the joint model; the per-step variance of the innovation is "
        "correct."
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
    # Further defects across the library
    "N-1": (
        '`GARCH_M.loglikelihood` (default `init="backcast"`): At fixed parameters, '
        "adding a constant to the series and to μ changes the log-likelihood."
    ),
    "N-2": (
        "`load` of a saved time-series model: The ADF and KPSS critical values are "
        "written to the file but not read back."
    ),
    "N-3": (
        "`mvt_normal.fit`, and the `fit` of exponential, lognormal, normal, uniform "
        'and wald: A method the family does not list, such as `method="em"`, is '
        "accepted and ignored, with no error."
    ),
    "N-4": (
        "`clayton_copula.fit_copula` (cause as D-4a-9): On negatively dependent data "
        "it returns θ<0, outside the documented parameter space θ>0, with no warning."
    ),
    "N-5": (
        "`clayton_copula.copula_cdf` at θ<0: Where u^−θ + v^−θ < 1 it returns a finite "
        "value that is neither the copula's nor NaN, −0.8 at θ=−1."
    ),
    "N-6": (
        "`skewed_t.stats` and `skewed_t.cdf` at γ=0: For 1<ν≤2 the mean, variance "
        "and standard deviation are NaN instead of μ, +∞ and +∞, and the cdf, built "
        "on that mean, has every parameter derivative exactly 0 and a value off by "
        "5.5e-6 at ν=1.5; for 2<ν≤4 the variance and standard deviation are NaN "
        "instead of σ²ν/(ν−2) and its root, while the mean is right for ν>2."
    ),
    "N-7": (
        "`GJR_GARCH.stats`, Student-t residuals with ν near 2: κ = E[z²·1{z<0}] falls "
        "below its exact value ½ (0.4979 at ν=2.5), so the persistence and the "
        "unconditional variance are wrong."
    ),
    "N-8": (
        "`TGARCH.stats` `unconditional_variance` and `unconditional_sigma`: The "
        "variance returned is the square of the mean of σ, ω/(1−E[A]), below E[σ²] "
        "and finite where that is infinite, and `unconditional_sigma`, that mean, is "
        "still returned, and passed on by `ArmaGarch.stats()` as "
        "`var_unconditional_sigma`, though the project decided on 19 December 2026 "
        "that `stats()` does not return it."
    ),
    "N-9": (
        '`fit` of `student_t` (method "mle"), `ig` and `asym_gen_normal` (cause as '
        "D-4a-10a): On data scaled by 0.01 it returns its starting values, with no "
        "warning."
    ),
    "N-10": (
        "`plot_acf` and `plot_pacf` for a series of shape (n, 1): The band is drawn "
        "for a sample of size 1, ±1.96, instead of ±1.96/√n."
    ),
    "N-11": (
        "`ppf(..., brent=True)` inside [1e-5, 1−1e-5]: Quantiles are wrong, negative "
        "for the gamma law at small q, and up to 471σ off and not monotone for "
        "normal(50, 0.2)."
    ),
    "N-12": (
        "`pdf` and `logpdf` of gamma, gh, ig, lognormal, nig, skewed_t and wald at the "
        "ends of the support, and lognormal `logcdf` below it: Return NaN instead of "
        "the limit."
    ),
    "N-13": (
        "`gen_normal.cdf` at x=μ: The automatic derivatives in μ, α and β are NaN."
    ),
    "N-14": (
        "`gen_normal.logpdf` at x=μ with β<1: The automatic derivative in α is NaN."
    ),
    "N-15": (
        "`gen_normal.stats` skewness, Archimedean `example_params` θ and the empty "
        "root moduli of AR, MA and ArmaGarch `stats` in 64-bit mode: Their dtype is "
        "float32."
    ),
    "N-16": "`copulax.special.trigamma` at x=+∞: Returns NaN instead of 0.",
    "N-17": (
        "`copulax.special.kv` and `log_kv` at x=+∞ for orders 15 and 40: Return NaN "
        "instead of 0 and −∞."
    ),
    "N-18": (
        "`copulax.special.igammainv` and `igammacinv` with p outside [0, 1] or a "
        "negative shape: Return 0 or +∞ at p = −0.1 and 1.1, and 3.0e307 at a = −1 for "
        "p = 0.5, instead of NaN."
    ),
    "N-19": (
        "`copulax.special.stdtr` with df=0: Returns 0 or 1, and NaN at t=0, instead of "
        "NaN."
    ),
    "N-20": (
        '`adf(..., regression="ct")` in float32: The statistic is NaN where the '
        "64-bit one is finite."
    ),
    "N-21": (
        "`student_t.stats` at 1<ν≤2: The variance and standard deviation are NaN "
        "instead of +∞."
    ),
    "N-22": (
        "`mvt_student_t.stats` at 2<ν≤3: The skewness is 0, although the third moment "
        "does not exist."
    ),
    "N-23": (
        "`import copulax` from an unpacked source archive, whose `copulax.egg-info` "
        "holds `SOURCES.txt` only: `__version__` is None, and from Python 3.12 the "
        "version lookup warns, which ends the import under `-W error`."
    ),
    # Defects across the library, continued
    "N-24": (
        '`fit(init="sample")` of GJR_GARCH, GARCH_M and ArmaGarch with GARCH (cause as '
        "D-4a-22): Reports converged while short of the default fit, by 43 to 74 "
        "log-likelihood units (GJR_GARCH, GARCH_M) and by 0.9 and 44.7 (ArmaGarch, "
        "with gradients of about half the criterion); the test holds GJR_GARCH and "
        "GARCH_M."
    ),
    "N-25": (
        '`loglikelihood(y, init="zero")` of EGARCH and of ArmaGarch with EGARCH: '
        "Returns −inf on ordinary data: the start log(1e-12) makes the first "
        "standardised residual of order 1e5 and the next variance overflow."
    ),
    "N-26": (
        "`brent`, the root-finder of `ppf(..., brent=True)` and of several fits, in "
        "float32: The derivative of a root is 0, or another wrong value where the "
        "two evaluations of its slope are compiled differently (±0.394 for the root "
        "of v² − c at c = 2), because the slope is a central difference of step "
        "1e-8, below the spacing of float32 numbers."
    ),
    "N-27": (
        '`gen_normal.fit` (default method "mle"): One pass of an alternating scheme '
        "(β at the median, then μ, then α) is returned as the maximum likelihood "
        "estimate; it ends up to 0.13 below the maximum over 200 normal samples of "
        "500, and 0.232 below on another such sample."
    ),
    "N-28": (
        '`gen_normal.fit(method="mom")`: Documented as a closed-form method of '
        "moments, it returns the median for μ and β from the likelihood's score, so "
        "the fitted mean, variance and kurtosis are not the sample's."
    ),
    "N-29": (
        '`mvt_gh.fit` and `mvt_skewed_t.fit` with `method="em"`, the default: The '
        "`cov_method` argument, documented as used for the start of both methods, has "
        "no effect under `em`, which starts from Pearson's covariance whatever is "
        "passed, and `mvt_skewed_t` starts γ at 0.25·σ̂ times the marginal skewness, "
        "where the project decided on 19 December 2026 that the EM start takes its "
        "covariance from `cov_method` and has γ = 0."
    ),
    "N-30": (
        '`fit_copula(u, corr_method="kendall")` of the elliptical copulas: The fitted '
        "correlation matrix is Kendall's τ itself, not sin(πτ/2), 0.319 where the "
        "correlation is 0.5."
    ),
    "N-31": (
        '`skewed_t.fit(method="mle")`: The default budget (`lr=0.1`, `maxiter=100`) '
        "stops far below the maximum, 33.8 below it and 32.5 below the law's own "
        "parameters on a sample of 500 of the law."
    ),
    "N-32": (
        '`mvt_gh.fit` (default method "em"): The default budget ends below the '
        "`ldmle` fit of the same data, so short of the maximum: by 0.604 on a sample "
        "of 500 in two dimensions."
    ),
    "N-33": (
        '`nig.fit` (default method "em"): Stops short of the maximum, by 0.220 and '
        "0.799 on two samples of 500 of the law; on the second, 1,000 iterations "
        "still end 0.787 below."
    ),
    "N-34": (
        '`asym_gen_normal.fit` (default method "mle"): It stops 0.7 and 1.07 '
        "log-likelihood units below the maximum on two samples of the family's own "
        "law, with no warning."
    ),
    "N-35": (
        '`mvt_normal.fit` (method "mle"): The covariance is the sample covariance with '
        "divisor n−1, n/(n−1) times the maximum likelihood estimate."
    ),
    "N-36": (
        '`mvt_student_t.fit` and `fit(method="ldmle")` of `mvt_gh` and `mvt_skewed_t`: '
        "The covariance of the fitted law equals the sample covariance with divisor "
        "n−1, not n."
    ),
    "N-37": (
        '`nig.fit(method="mom")`: The variance of the fitted law equals the sample '
        "variance with divisor n−1, where the fit's other moments use divisor n."
    ),
    "N-38": (
        "`fit_copula` of the elliptical and normal-mixture copulas, default "
        '`corr_method="rm_pp_kendall"`, with few observations per variable: The fitted '
        "matrix keeps eigenvalues near 1e-5, and the copula gives its own sample a "
        "log-density far below that of the independence copula, with no signal."
    ),
    "N-39": (
        "`copulax.special.log_kv` at large argument, x64 enabled before import: The "
        "four-term large-argument series is off by 1e-8 to 3e-6 at (v, x) = (1.6, 50), "
        "(3.2, 50) and (10, 500)."
    ),
    "N-40": (
        "`skewed_t.cdf`, far upper tail: The value at a point changes with the other "
        "points of the same call (by 2.3e-12 at x=248 when x=32.34 is added)."
    ),
    "N-41": (
        "`gen_normal.cdf`, lower tail: 0.5·(1 − P(1/β, |z|^β)) cancels, so the cdf is "
        "4e-3 off at x=−5.5 and exactly 0 from x=−5.92 down (β=2), where it is not 0."
    ),
    "N-42": (
        "`copula_logpdf`, `copula_cdf` and `copula_rvs` of frank_copula and amh_copula "
        "at θ<0 in three dimensions: Below θ=−ln 2 (Frank) and θ=√3−2 (AMH), where "
        "neither is a copula, finite values and draws with no signal; between that "
        "bound and 0, draws that are not the copula's."
    ),
    "N-43": (
        "The standardised skewed-t innovation law of the time-series models: Shape "
        "parameters for which no law of mean 0 and variance 1 exists (ν≤2, or γ≠0 and "
        "ν≤4) give a finite log-likelihood, through floors at 1e-12."
    ),
    "N-44": (
        "`mvt_skewed_t.stats` with heavy tails: At γ=0 the covariance is NaN for "
        "2<ν≤4 and the mean NaN for 1<ν≤2, instead of ν/(ν−2)·Σ and μ; at γ=(0.5, 0), "
        "ν=3 the variance of the second component is NaN instead of 3·Σ₂₂."
    ),
    "N-45": (
        '`EGARCH.stats()["unconditional_variance"]`: Returns exp(ω/(1−Σβ)), the '
        "geometric mean exp(E[log σ²]), which is below E[σ²], and finite where E[σ²] "
        "is infinite (Student-t innovations)."
    ),
    "N-46": (
        "`skewed_t.cdf` with γ<0 and heavy tails: The cdf is too low and does not "
        "reach 1; at γ=−0.5, F(50) is 1.3e-3 (ν=1.5), 7.9e-7 (ν=2) and 1.0e-8 (ν=2.5) "
        "below 1."
    ),
    "N-47": (
        '`cov(x, method="kendall")`: Returns D·τ̂·D (D the sample standard '
        "deviations), whose correlations are Kendall's τ̂ itself, the covariance "
        "matrix of no elliptical law with that τ; on a normal sample of 500 a "
        "correlation is 0.405 where sin(πτ̂/2) is 0.594."
    ),
    "N-48": (
        '`cov(x, method="spearman")`, `mvt_normal.fit(x, sigma_method="spearman")` '
        'and `gaussian_copula.fit_copula(u, corr_method="spearman")` or `"pearson"` '
        "(on pseudo-observations the same number), and `corr`: "
        "Spearman's ρ̂_S is taken as the linear correlation, where for normal "
        "dependence the estimate is 2·sin(πρ̂_S/6), up to 0.0181 away, and `corr` has "
        'no method "pp_spearman" (with its "rm_" and "laloux_" variants) that applies '
        "that inversion, which the project decided on 19 December 2026 to add."
    ),
    # More defects across the library
    "N-49": (
        "`GARCH.fit` on a series far from unit scale: Reports converged True 0.85 "
        "log-likelihood units below the maximum on a series of variance 1.04 times "
        "1,000², where the fit of the unscaled series, mapped to that scale, "
        "attains it."
    ),
    "N-50": (
        "`ARMA`, `GARCH` and `ArmaGarch` and the models built on them, with a "
        "fractional order: The order is truncated without a signal, so p=1.7 builds "
        "and fits a model of order 1, where `fit` refuses `n_starts=1.5`."
    ),
    "N-51": (
        "`GARCH.standard_errors(eps, init=...)`, a method that all the variance models "
        'share: Every name but "sample" gives the values of the backcast start, so '
        'init="squared" returns 0.0507476 for ω where rugarch\'s standard error on '
        "that start is 0.0509037, and a misspelt name returns values where "
        "`loglikelihood` raises."
    ),
    "N-52": (
        '`fit(eps, init="sample")` of `GJR_GARCH`, `EGARCH`, `TGARCH`, `QGARCH` and '
        "`GARCH_M`, and `fit` of every variance model: The five take the pre-sample "
        "state of the recursion from `init` as well as the optimiser's start, so the "
        "stored log-likelihood is up to 0.045 away from `loglikelihood(eps)`, and no "
        "`fit` has the separate argument `backcast` for the pre-sample variance that "
        "the project decided on 19 December 2026 to add."
    ),
    "N-53": (
        '`mvt_normal.fit(x, sigma_method="pp_kendall")` and '
        '`mvt_student_t.fit(x, cov_method="pp_kendall")`: Σ is the estimator\'s matrix '
        "with no repair, so on 30 draws of 25 independent standard normals its "
        "smallest eigenvalue is −0.111 (−0.108 for the Student-t), where the GH and "
        "skewed-t fits repair the same matrix to a smallest eigenvalue of 1e-5."
    ),
    "N-54": (
        "`mvt_student_t.fit` in float32 on data whose mean marginal excess kurtosis is "
        "below 0.0708: Returns ν = inf and a Σ of NaN, so logpdf is NaN at every "
        "observation, as on 120 draws of 3 standard normals (kurtosis −0.33), where "
        "float64 gives ν = 109.6 on the same values."
    ),
    "N-55": (
        "`gumbel_copula.copula_rvs` near independence: The stable frailty overflows to "
        "inf, which puts the row at the upper corner (every coordinate 1 − 1e-7), 173 "
        "rows of 200,000 at θ = 1.001 in float64 and 137 at θ = 1.05 in float32, so "
        "the joint upper tail at q = 0.01 holds 199 rows where the copula gives 22.7."
    ),
    "N-56": (
        "`clayton_copula.copula_logpdf` near independence: Its derivative in θ is lost "
        "to rounding below θ ≈ 1e-6, so for 50 points the gradient of the summed "
        "log-density is 2.6285 at θ = 1e-8 and 155,626 at θ = 1e-10, where both are "
        "3.2361 to within 1e-6."
    ),
    "N-57": (
        "`student_t_copula.fit_copula` on one observation: Σ is NaN, since one "
        "observation defines no correlation, but ν is 101.25, the midpoint of the "
        "moment start's bracket [2.5, 200] and above the optimiser's own bound of "
        "10.00005, where it should be NaN as well, or the fit should refuse."
    ),
    "N-58": (
        "`gamma.fit` on a sample with one far outlier: The fit stops at its step "
        "budget far below the maximum, so on 999 draws of shape 3 and rate 2 with the "
        "value 1e4 added it ends 234.2 below (shape 0.616, rate 0.0554, where the "
        "maximum is at 0.309 and 0.0269), and reaches the maximum with 1,000 steps."
    ),
    "N-59": (
        "`ig.fit` on a sample with one far outlier: The fit stops at its step budget "
        "far below the maximum, so on 999 draws of α 4 and β 2 with the value 1e4 "
        "added it ends 178.6 below (α 7.44, β 3.75, where the maximum is at 3.63 and "
        "1.83), and comes within 0.0004 of it with 1,000 steps."
    ),
    "N-60": (
        '`asym_gen_normal.stats()["mode"]`: It is ζ, the median, for every κ, where '
        "the mode is ζ + α(1 − exp(−κ²))/κ, so at ζ = 0, α = 1, κ = −0.5 it gives 0 "
        "where the mode is −0.44240."
    ),
    "N-61": (
        "`exponential.cdf` near 0: It is computed as 1 − exp(−λx), which cancels, so "
        "at λ = 1 it gives 9.99978e-13 at x = 1e-12 in float64 (relative error "
        "2.2e-5), and 0 at x = 1e-8 in float32 where the value is 1e-8, so that "
        "logcdf is −inf there."
    ),
    "N-62": (
        "`gen_normal.stats()` in float32 at small β: The gamma functions in its "
        "variance and kurtosis overflow, so the kurtosis is +inf at β = 0.14 and NaN "
        "at β = 0.1, the fit's lower bound, where it is 44,204.5 and 2.8235e6, and the "
        "variance is +inf at β = 0.08 where it is 1.648e34."
    ),
    "N-63": (
        "`ppf` of `exponential`, `gamma`, `ig` and `gen_normal` at a probability "
        "outside [0, 1]: Their closed-form quantiles skip the library's own rule that "
        "such a q gives NaN, so at q = −0.1 they return −0.0953, 0, 0 and −inf, and at "
        "q = 1.1 gamma, ig and gen_normal return +inf."
    ),
    "N-64": (
        "`asym_gen_normal.logpdf` and `cdf` at κ = 0, where the law is normal: Every "
        "derivative in ζ, α and κ is NaN, so at x = (−1.5, 0.3, 2.0) with ζ = 0 and "
        "α = 1 the gradient of the summed log-density is NaN where it is "
        "(0.8, 3.34, −1.526)."
    ),
    "N-65": (
        "`copulax.special.log_kv` for x below 1e-30: The argument is raised to 1e-30 "
        "before evaluation, so log K_1(1e-40) is 69.078 where it is 92.103 and "
        "log K_0(1e-300) is 4.237 where it is 6.538."
    ),
    "N-66": (
        "`copulax.special.log_kv` at small argument for orders from 10 to 15: The "
        "64-node quadrature just above the small-argument threshold is off by up to "
        "2.4e-7 relative, so log K_14.5(2e-4) is 156.719517 where it is 156.719554."
    ),
    "N-67": (
        "`copulax.special.igammainv` and `gamma.ppf` far in the lower tail at a large "
        "shape: The Halley iteration stops short and its value is returned, so at "
        "a = 100 and p = 1e-100 both give 2.7521 where the quantile is 3.9508."
    ),
    "N-68": (
        "`copulax.special.trigamma` at negative arguments below about −7: It returns "
        "6.24e8 at −10.7 and −0.0625 at −15.5, where ψ′ is 14.990 and 9.807, and the "
        "documented domain is x > 0, so the answer should be NaN or the true value."
    ),
    "N-69": (
        '`gig.stats()["variance"]` at large χψ: It is E[X²] − E[X]², which cancels, so '
        "at λ = 1/2 and χ = ψ = 1e7 it is 1.28 % low, at χ = ψ = 1e9 it is 0 where it "
        "is 1e-9, and in float32 it is 3.8 % high at χ = ψ = 1e3 and 0 at 1e4; the "
        "gh variance inherits it through Var(W)·γ²."
    ),
    "N-70": (
        '`DataScaler(method="zscore")` on a constant column whose mean is not exact: '
        "The standard deviation is a rounding residue, not 0, so the clamp of a zero "
        "scale to 1 does not act and the column is scaled to ±1 where it should be 0, "
        "as for the constant 7.0 (ten copies of 0.11, of 0.027 and of 123456.789 give "
        "−1.0 in every row)."
    ),
    "N-71": (
        '`DataScaler(method="zscore")` differentiated through `fit` with a constant '
        "column: The derivative of the standard deviation at 0 is infinite, so the "
        "gradient is NaN for that column, where the docstring promises that the clamp "
        "of a zero scale keeps autograd free of NaN."
    ),
    "N-72": (
        "`copulax.timeseries.ljung_box` with degrees of freedom of 0 or fewer, as "
        "lags − p − q gives for ARMA(p, q) residuals when lags ≤ p + q: They are "
        "raised to 1, so a p-value from χ²(1) is returned for a test with no reference "
        "law, where it should be NaN or a refusal."
    ),
    "N-75": (
        "`gh.fit` and `mvt_gh.fit`: The law is unchanged under (χ, ψ, γ, σ) → "
        "(cχ, ψ/c, γ/c, σ/√c), with Σ/c for `mvt_gh`, and the fits return a member "
        "with E[W] ≠ 1 (1.354 for the default fit of `gh` on a sample of 500), where "
        "the project decided on 19 December 2026 that every fit returns the six "
        "parameters (λ, χ, ψ, μ, σ or Σ, γ) of the member with E[W] = 1."
    ),
    "N-76": (
        "`n_params`, and `aic` and `bic` on a series, of the time-series models with "
        "GH innovations: The standardised GH law is unchanged under (χ, ψ, γ) → "
        "(cχ, ψ/c, γ/c), so its four shape keys identify three parameters, but every "
        "model counts four, so GARCH(1, 1) and ARMA(1, 0) count 7 parameters where "
        "they have 6 and their AIC is 2 too large."
    ),
    "N-77": (
        '`nig.fit(method="mle")` at its default budget of 100 steps: It stops short of '
        "the maximum, by 0.012 and 0.765 on the two samples of N-33, and 1,000 steps "
        "reach both maximums."
    ),
    "N-78": (
        "`copulax.timeseries.kpss` with a statistic outside its four tabulated "
        "critical values: The p-value extends the outermost segment of its "
        "log-linear interpolation and is clipped to [1e-4, 0.99], so in the level "
        "case 500 standard normals with statistic 0.1129 get 0.405 and an AR(1) "
        "series with statistic 1.170 gets 9.11e-4, where arch's p-value, "
        "interpolated in the quantiles of the simulated statistic, is 0.526 and "
        "9.72e-4, and in the trend case the statistics 0.0558 and 0.3224 get 0.507 "
        "and 8.74e-4 where arch gives 0.498 and 9.98e-4."
    ),
    "N-79": (
        "`copulax.special.log_kv` at an argument below 1e-8 for orders below 1e-4: "
        "The branch returns log K_0, the value at order 0, so log K_v(1e-9) for "
        "v = 9e-5 is 3.0368357 where it is 3.0368363."
    ),
    "N-80": (
        "`gh.aic`, `gh.bic`, `mvt_gh.aic` and `mvt_gh.bic`: The law is unchanged under "
        "(χ, ψ, γ, σ) → (cχ, ψ/c, γ/c, σ/√c), with Σ/c for `mvt_gh`, so it has 5 free "
        "parameters, and 2 + 2d + d(d + 1)/2 in d dimensions, but the count takes 6 "
        "and 3 + 2d + d(d + 1)/2, so each AIC is 2 too large and each BIC log n too "
        "large."
    ),
    "N-81": (
        '`GARCH_M.forecast(method="simulation")` "variance": Is the variance of the '
        "simulated values y_{T+h}, E[σ²_{T+h}] + λ_m² Var(σ²_{T+h}), where it is "
        "E[σ²_{T+h}] as in the analytical method, so at λ_m = 0.5 it is 1.923 at "
        "h = 20 where it is 1.751; D-4b-6a and D-4b-6b are the same convention in "
        "`ARMA` and `ArmaGarch`."
    ),
    "N-82": (
        '`arch_lm` and `adf(..., regression="ct")` far from unit scale, and '
        '`kpss(..., regression="ct")`, `adf(..., regression="c")` and `arch_lm` in '
        "float32 at ordinary sizes: The statistic and its p-value are NaN, because the "
        "solve refuses a Gram matrix of the raw columns whose condition number exceeds "
        "0.1/eps, where the statistic does not depend on the scale of the series "
        "(`arch_lm` of 500 standard normals times 5e-5 is NaN where it is 7.5291245); "
        "the one repair, an `ols_fit` free of the scale of its columns, covers that "
        "solve and the floor under the total sum of squares in R², through which the "
        "same series times 1e-10 gives 494.99994 when the solve alone is repaired."
    ),
    "N-83": (
        "`kpss` on a constant series and at tiny scale: The long-run variance in the "
        "denominator is floored at 1e-30, so on a constant series, where the statistic "
        "is 0/0, it returns a finite number (0 in the level case; with a trend a "
        "statistic made of rounding residue), and below the floor the statistic, which "
        "does not depend on the scale, shrinks: `kpss` of 500 standard normals times "
        "1e-16 is 0.0010206 where it is 0.10854576."
    ),
    "N-84": (
        "`univariate_fitter` and `batch_univariate_fitter` with `gof_test`: The filter "
        "compares with `significance_level` the p-value of a law fixed in advance, "
        "while the parameters are fitted to the same sample, and no argument "
        "`n_bootstrap` gives the parametric-bootstrap p-values that the project "
        "decided on 19 December 2026 to offer. Today, and at that argument's default "
        "0, which keeps today's p-values, the normal family is kept at 0.05 for 200 "
        "uniform draws whose p-value with the parameters estimated is 0.0005 "
        "(Kolmogorov; 0.00005 for Cramér-von Mises)."
    ),
    "N-85": (
        "`acf`, `pacf` and `ljung_box` on a constant series and at tiny scale: γ̂(0) "
        "in the denominator of `acf` is floored at 1e-30, so on a constant series, "
        "where each statistic is 0/0, they return finite numbers (`acf` 0 at every "
        "lag, lag 0 included; `pacf` 0 beyond lag 0; `ljung_box` 0 with p-value 1), "
        "and below the floor the statistic, which does not depend on the scale, "
        "shrinks: `ljung_box` of the squares of 500 standard normals times 1e-8 is "
        "0.0072078 where it is 10.511156."
    ),
    "N-86": (
        "The root-finding path of `ppf`: Quantiles of large magnitude are resolved "
        "only to the spacing of the tangents of the angles the working precision "
        "holds, so the Student-t quantile at ν = 0.5 and q = 4e-4, −642,807, which "
        "lies inside the bracket, comes back in float32 as −664,006.5, and at ν = 5 "
        "and σ = 1000 the quantiles at q = 0.01 and 0.001 come back 1.3e-4 and "
        "1.8e-4 off in float32 and 1.6e-13 and 8.4e-14 off in float64, 11.8 to 46 "
        "times the tolerance of all but the last one or two digits."
    ),
    "N-87": (
        "`copulax.special.log_kv` at small argument for orders from 0.125 to 3: The "
        "small-argument series and the 64-node quadrature miss float64 precision below "
        "x ≈ 0.1, by up to 3.1e-7 in log K_v(x), so log K_0.25(5e-6) is 3.8175406874 "
        "where it is 3.8175403818."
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
REGISTER_ROWS = 174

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
    """Each key of ``KNOWN_DEFECTS`` has exactly one test, which no mark skips.

    The test of a defect is a function defined in this module with ``def``, not
    ``async def``, and without ``__test__ = False``, and its own name is the only
    global of the module whose name begins with ``test`` and that is bound to it:
    a function that pytest collects. That name is ``test_``, then the id in lower
    case with its hyphens as underscores, then one more underscore, and the function
    is the test of no other id. Its marks hold one ``xfail``, the one that
    :func:`known_defect` adds, and no ``skip`` or ``skipif``. No id outside
    ``KNOWN_DEFECTS`` has a test.

    What this rule cannot see shows in the tally of every run of the module: a test
    that skips itself from its body, one of whose parameter cases carries a skip
    mark of its own (``pytest.param(..., marks=pytest.mark.skip)``, which sits inside
    the ``parametrize`` mark and not among the function's marks this rule reads), or
    whose parameter list is empty, counts as skipped, and a carrier that pytest does
    not collect for another reason, such as a fixture, is missing from the count of
    expected failures.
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
            # pytest collects a function bound to a global of this module whose name
            # begins with "test", unless it is a coroutine function or its __test__
            # is false. The carrier must be such a function, defined in this module,
            # and its own name must be the only such global bound to it. A name
            # without the prefix is reported alone: renaming it is the first fix.
            collected = (
                inspect.isfunction(test)
                and not inspect.iscoroutinefunction(test)
                and bool(getattr(test, "__test__", True))
            )
            defined_here = getattr(test, "__module__", None) == __name__
            bound_names = [
                global_name
                for global_name, value in module_globals.items()
                if global_name.startswith("test") and value is test
            ]
            if not short_name.startswith(prefix):
                problems.append(
                    f"{defect_id}: {name} does not begin with {prefix}; rename it so "
                    "that it does"
                )
            elif not (collected and defined_here and bound_names == [short_name]):
                problems.append(
                    f"{defect_id}: {name} is not a function that pytest collects, "
                    "defined in this module and bound to exactly one global whose "
                    "name begins with test, its own name; define it once with def, "
                    "in this module, at the top level, under one name, and leave its "
                    "__test__ unset"
                )
            marks = [mark.name for mark in getattr(test, "pytestmark", [])]
            if marks.count("xfail") != 1 or {"skip", "skipif"} & set(marks):
                problems.append(
                    f"{defect_id}: {name} carries the marks {marks}; its one xfail "
                    "mark is the one known_defect adds, and no skip or skipif mark "
                    "may hide it"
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
    """Only the files of ``ALLOWED`` contain the word ``xfail``, and each still does.

    No other test file names :func:`known_defect` either, as a whole word: a file
    that imports or applies it marks expected failures without the word ``xfail``,
    and a file that only mentions it is refused as well. The name of this module,
    ``test_known_defects.py``, does not hold the name as a whole word (``test_``
    comes before it and ``s`` after it), so a file may refer to the module by its
    file name. A name built at run time, such as a ``getattr`` with a computed
    string, is not seen; since :func:`known_defect` records its carrier when the
    carrier's file is imported, the placement check of
    :func:`test_every_defect_has_exactly_one_test` then refuses such a carrier in any
    session that both collects the carrier's file and runs that check, and a run of
    the carrier's file alone refuses nothing. The files read are those under
    ``copulax/tests`` in the working tree, the files a run of the suite collects
    from, whether git tracks them or not.
    """
    this_module = Path(__file__).resolve()
    tests = this_module.parent
    texts = {
        path.relative_to(tests).as_posix(): path.read_text(encoding="utf-8")
        for path in tests.rglob("*.py")
        if path != this_module
    }
    containing = {name for name, text in texts.items() if "xfail" in text}
    problems = [
        f"{name}: contains the word 'xfail' and is not a key of ALLOWED"
        for name in sorted(containing - ALLOWED.keys())
    ]
    problems += [
        f"{name}: names 'known_defect'; the test of a known defect is a function of "
        "this module"
        for name, text in sorted(texts.items())
        if re.search(r"\bknown_defect\b", text)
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
        "longer does; it never names 'known_defect':\n" + "\n".join(problems)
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


def _require(condition: bool, message: str) -> None:
    """Raise ``RuntimeError`` when a precondition of a test does not hold.

    A known-defect test fails through ``assert`` only, and its expected failure is the
    assertion of the correct behaviour. Preconditions, such as a finite reference
    value or 64-bit mode in a fresh interpreter, are checked here instead, so that a
    test whose reference or set-up is broken fails for real and does not pass as the
    expected failure.

    Parameters
    ----------
    condition : bool
        The precondition.
    message : str
        What is wrong when it does not hold.

    Raises
    ------
    RuntimeError
        If ``condition`` is false.
    """
    if not condition:
        raise RuntimeError(message)


def _require_finite(reference: float | np.ndarray, name: str) -> None:
    """Raise ``RuntimeError`` unless every value of a reference is finite.

    Every reference value that enters an assertion of this group passes through
    here first. A NaN reference makes ``numpy.testing.assert_allclose`` and the
    comparisons fail with ``AssertionError``, which the mark would take for the
    defect; through :func:`_require` it is a real failure instead.

    Parameters
    ----------
    reference : float or numpy.ndarray
        The reference value or values.
    name : str
        What the reference is, for the message.

    Raises
    ------
    RuntimeError
        If a value of ``reference`` is NaN or infinite.
    """
    finite = bool(np.all(np.isfinite(reference)))
    _require(finite, f"{name} is not finite: {reference!r}")


def _first(value: object) -> float:
    """Return the first element of an array, in row-major order, as a float.

    The tests read scalars from the library's results, whose shapes differ from
    function to function: ``()``, ``(1,)`` or ``(1, 1)``. This reads each the same
    way, waiting for a JAX array to be computed.

    Parameters
    ----------
    value : array_like
        A NumPy or JAX array, or anything ``numpy.asarray`` accepts, with at least
        one element.

    Returns
    -------
    float
        Its first element.
    """
    return float(np.ravel(np.asarray(value))[0])


# The name under which the Student-t, GH and skewed-t fits of rows D-4a-17, D-4b-14,
# N-32, N-36 and N-75 offer their moment-constrained maximum likelihood fit (the one
# method of ``mvt_student_t.fit``). The fits' rename to "mom-mle" changes the code of
# these tests at this line only; their docstrings name today's method.
_GH_MOMENT_CONSTRAINED_FIT = "ldmle"


def _agrees_to_precision(
    observed: float | np.ndarray,
    reference: float | np.ndarray,
    condition: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Whether values agree with their references to the working precision.

    A value x agrees with its reference x_ref when

        |x − x_ref| ≤ 32 · max(1, κ) · eps · |x_ref|,

    where eps is the machine epsilon of the precision the session computes in
    (2.220446e-16 in float64, 1.1920929e-07 in float32) and κ is the relative
    condition number of the quantity with respect to its input: the factor by which
    a relative change of the input changes the value. For a quantile x = F⁻¹(q) it
    is κ = q / (|x|·f(x)). In words, the value agrees with the reference in all but
    the last one or two digits of the precision, and more only where the problem
    itself magnifies rounding. κ is computed in float64 from the reference law,
    never from the library under test. A NaN or infinite value never agrees.

    Parameters
    ----------
    observed : float or numpy.ndarray
        The values the library returns.
    reference : float or numpy.ndarray
        Their references, of the same shape.
    condition : float or numpy.ndarray
        κ of each value, of the same shape or a scalar.

    Returns
    -------
    agree : numpy.ndarray of bool
        Whether each value agrees with its reference.
    tolerance : numpy.ndarray
        The relative tolerance 32 · max(1, κ) · eps of each value.

    Raises
    ------
    RuntimeError
        If a reference or a condition number is not finite, or a condition number
        is negative: the comparison would then fail as the defect does, so it is a
        real failure instead.
    """
    reference = np.asarray(reference, dtype=float)
    condition = np.asarray(condition, dtype=float)
    _require_finite(reference, "the reference")
    _require_finite(condition, "the condition number")
    _require(bool(np.all(condition >= 0.0)), f"a negative κ: {condition!r}")
    eps = float(np.finfo(jax.dtypes.canonicalize_dtype(np.float64)).eps)
    tolerance = 32.0 * np.maximum(1.0, condition) * eps
    error = np.abs(np.asarray(observed, dtype=float) - reference)
    return error <= tolerance * np.abs(reference), tolerance


def _default_path_quantile(dist: Univariate, q: float, params: dict) -> float:
    """Return the quantile of the default ``ppf`` path at one probability.

    The default path (``brent=False``) inverts the cdf through a monotonic cubic
    spline built on a fixed Chebyshev grid, but for a family without a closed-form
    quantile it takes Brent's method when fewer than three probabilities are asked
    for. The probability is therefore asked
    for three times, which keeps the call on the interpolated path; the spline does
    not depend on the probabilities asked for, so the three answers are equal.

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
    return _first(dist.ppf(jnp.full(3, q), params=params))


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
    _require_finite(expected, "scipy's quantile")
    observed = _default_path_quantile(student_t, q, params)
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=1e-3,
        err_msg=f"default ppf of t({nu}, {mu}, {sigma}) at q = {q}",
    )


def _gamma_mle(x: np.ndarray) -> tuple[float, float]:
    """Return the maximum likelihood estimate of a gamma sample, as (shape, rate).

    With the rate profiled out, the shape α solves the score equation
    log α − ψ(α) = log x̄ − mean(log x), whose left side decreases from +∞ to 0; the
    rate is then α / x̄.

    Parameters
    ----------
    x : numpy.ndarray
        A sample of positive values.

    Returns
    -------
    tuple of float
        The shape and the rate.
    """
    target = np.log(np.mean(x)) - np.mean(np.log(x))
    shape = scipy.optimize.brentq(
        lambda a: np.log(a) - scipy.special.digamma(a) - target,
        1e-6,
        1e6,
        xtol=1e-14,
        rtol=1e-15,
    )
    return shape, shape / np.mean(x)


@known_defect("D-4a-10a")
@pytest.mark.heavy
def test_d_4a_10a_gamma_fit_scaled_data():
    """The gamma fit of a sample scaled by 100.

    D-4a-10a: ``gamma.fit`` returns its starting values (the method-of-moments
    estimate) when the data are scaled by 100. The correct value follows from the
    exact map of the maximum likelihood estimate under x → s·x: the shape is
    unchanged and the rate is divided by s. The expected values are therefore the
    maximum likelihood estimate of the unscaled sample (5,000 draws of a gamma law
    of shape 3 and rate 2), solved from its score equation, with the rate divided
    by 100. Relative tolerance 1e-3: the library's fit of the unscaled sample is
    within 2.4e-5 of that estimate, relative, and the starting values it returns at
    scale 100 are 1.26e-2 away from it, relative, in both parameters.
    """
    rng = np.random.default_rng(2)
    x = scipy.stats.gamma.rvs(3.0, scale=0.5, size=5000, random_state=rng)
    shape, rate = _gamma_mle(x)
    expected = np.array([shape, rate / 100.0])
    _require_finite(expected, "the maximum likelihood estimate")
    fitted = gamma.fit(jnp.asarray(100.0 * x)).params
    observed = np.array([float(fitted["alpha"]), float(fitted["beta"])])
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=1e-3,
        err_msg="gamma fit of the sample scaled by 100, as (shape, rate)",
    )


@known_defect("D-4a-10b")
@pytest.mark.heavy
def test_d_4a_10b_gig_fit_scaled_data():
    """The GIG fit of a sample scaled by 1000, against the fit of the sample itself.

    D-4a-10b: ``gig.fit`` returns its starting values when the data are scaled by
    1000. The correct value is the exact map of the fit under x → s·x: λ is
    unchanged, χ is multiplied by s and ψ is divided by s, so (λ, χ/s, ψ·s) of the
    fit of the scaled sample equals (λ, χ, ψ) of the fit of the sample itself
    (5,000 draws of GIG(λ = −0.5, χ = 1, ψ = 1)). The reference is that fit and not
    the maximum likelihood estimate, because the default fit falls short of the
    maximum at scale 1 as well, which is D-4b-9c. Tolerance 1e-2, relative and
    absolute (λ is near 0): the map is exact, the margin allows for an optimiser
    that stops at slightly different points on the two scales, and the starting
    values returned today differ from the reference by more than 0.4 in every
    coordinate.

    Since the reference is itself a fit of the library, it is first tied to a value
    from outside the library: its log-likelihood on the sample, computed with
    ``scipy.stats.geninvgauss``, must be at least that of the parameters the sample
    was drawn from minus 100. Today the reference is 18.9 below the truth, and the
    starting values returned at scale 1000, mapped back, are 1762.5 below it. A
    reference that has itself collapsed to its starting values therefore ends the
    test as a real failure; it cannot make the test pass and so lift the mark.
    """
    rng = np.random.default_rng(4)
    x = scipy.stats.geninvgauss.rvs(-0.5, 1.0, scale=1.0, size=5000, random_state=rng)
    base = {k: float(v) for k, v in gig.fit(jnp.asarray(x)).params.items()}
    scaled = gig.fit(jnp.asarray(1000.0 * x)).params
    loglik_base = float(np.sum(_gig_logpdf(x, **base)))
    loglik_truth = float(np.sum(_gig_logpdf(x, -0.5, 1.0, 1.0)))
    _require(
        loglik_base >= loglik_truth - 100.0,
        f"the reference fit {base} has log-likelihood {loglik_base!r}, more than 100 "
        f"below {loglik_truth!r}, that of the parameters the sample was drawn from",
    )
    observed = np.array(
        [
            float(scaled["lamb"]),
            float(scaled["chi"]) / 1000.0,
            float(scaled["psi"]) * 1000.0,
        ]
    )
    expected = np.array([base["lamb"], base["chi"], base["psi"]])
    _require_finite(expected, "the reference fit")
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=1e-2,
        atol=1e-2,
        err_msg=(
            "(λ, χ/1000, ψ·1000) of the GIG fit of the sample scaled by 1000, "
            "against (λ, χ, ψ) of the fit of the sample"
        ),
    )


def _skewed_t_logpdf(
    x: np.ndarray, nu: float, mu: float, sigma: float, gamma: float
) -> np.ndarray:
    """Return the skewed-t log-density in closed form, computed with NumPy and scipy.

    The law is the normal mean-variance mixture X = μ + Wγ + √W σZ with W inverse
    gamma (ν/2, ν/2), whose density in the parametrisation of McNeil, Frey and
    Embrechts (2005) is, with d = 1, s = (ν + 1)/2, z = (x − μ)/σ and
    a = |γ|/σ · √(ν + z²),

        f(x) = t_ν(z)/σ · a^s K_s(a) / (2^(s − 1) Γ(s)) · exp(zγ/σ),

    where t_ν is the Student-t density. The middle factor is 1 at a = 0, so γ = 0
    gives the Student-t law. Where ``scipy.special.kve`` overflows, the factor is
    taken from its small-argument expansion 1 − a²/(4(s − 1)) if a² < 1e-12 (s − 1),
    where the expansion is exact to working precision, and is NaN otherwise, so the
    function never returns a value it has not computed.

    Parameters
    ----------
    x : numpy.ndarray
        The points.
    nu, mu, sigma, gamma : float
        The parameters, as the library names them.

    Returns
    -------
    numpy.ndarray
        The log-density at each point.
    """
    z = (np.asarray(x, dtype=float) - mu) / sigma
    s = 0.5 * (nu + 1.0)
    log_t = (
        scipy.special.gammaln(s)
        - scipy.special.gammaln(0.5 * nu)
        - 0.5 * np.log(np.pi * nu)
        - np.log(sigma)
        - s * np.log1p(z * z / nu)
    )
    a = abs(gamma) / sigma * np.sqrt(nu + z * z)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        log_factor = (
            s * np.log(a)
            + np.log(scipy.special.kve(s, a))
            - a
            - (s - 1.0) * np.log(2.0)
            - scipy.special.gammaln(s)
        )
        small = a * a < 1e-12 * max(s - 1.0, 0.0)
        expansion = np.where(small, -a * a / (4.0 * (s - 1.0)), np.nan)
        fallback = np.where(a == 0.0, 0.0, expansion)
    log_factor = np.where(np.isfinite(log_factor), log_factor, fallback)
    return log_t + log_factor + z * gamma / sigma


@known_defect("D-4a-11")
@pytest.mark.heavy
def test_d_4a_11_skewed_t_symmetric_data():
    """The default skewed-t fit of an exactly symmetric sample.

    D-4a-11: on a sample that is exactly symmetric about 0 (1,500 draws of a t law
    with 5 degrees of freedom and their negatives), the default fit (``em``)
    returns ν ≈ 1e7 and σ ≈ 1.3e-4, a degenerate law. The correct fit is the
    Student-t maximum likelihood estimate of the same data: γ̂ = 0 by symmetry,
    and the skewed-t law with γ = 0 is the Student-t law. The maximum comes from
    ``scipy.stats.t.fit`` (ν 4.26, σ 0.976; a second optimiser raises its
    log-likelihood by 4e-9), and the fit is scored with the closed-form skewed-t
    log-density. Tolerance 0.01 log-likelihood units: a fit that close to the
    maximum is equal to it for every statistical purpose. A fit that avoids the
    collapse must also reach the maximum, which the default fit does not always do
    within its iteration budget (D-4b-9b). Today the fit returns γ = 7.06e-28 and a
    log-likelihood of −2.2991e10, against the maximum −4922.378. The closed-form
    log-density is not finite at a collapsed fit whose γ is not that small, and the
    assertion counts a non-finite log-likelihood as a failure of the fit.
    """
    rng = np.random.default_rng(5)
    half = scipy.stats.t.rvs(5.0, size=1500, random_state=rng)
    x = np.concatenate([half, -half])
    nu, mu, sigma = (float(v) for v in scipy.stats.t.fit(x, 5.0, loc=0.0, scale=1.0))
    maximum = float(np.sum(scipy.stats.t.logpdf(x, nu, loc=mu, scale=sigma)))
    _require_finite(maximum, "the Student-t maximum")
    fitted = {k: float(v) for k, v in skewed_t.fit(jnp.asarray(x)).params.items()}
    loglik = float(np.sum(_skewed_t_logpdf(x, **fitted)))
    # The assertion itself handles a non-finite log-likelihood.
    assert np.isfinite(loglik) and loglik >= maximum - 0.01, (
        f"default skewed-t fit {fitted} has log-likelihood {loglik!r}; the "
        f"Student-t maximum is {maximum!r} at ν {nu!r}, σ {sigma!r}"
    )


@known_defect("D-4a-12a")
def test_d_4a_12a_logpdf_nu_derivative():
    """The ν-derivative of the skewed-t log-density at γ = 0.

    D-4a-12a: at exactly γ = 0 the automatic derivative of ``skewed_t.logpdf`` in
    ν is wrong; its root cause is the Bessel order-derivative of B7-4. At γ = 0 the
    skewed-t law is the Student-t law for every ν, so the derivative equals that of
    the Student-t log-density,

        ∂/∂ν log t_ν(x) = ½[ψ((ν + 1)/2) − ψ(ν/2) − 1/ν − log(1 + x²/ν)
                           + (ν + 1)x² / (ν(ν + x²))],

    written out here with scipy's digamma. Summed over x = −1.5, 0.3, 2.0 at ν = 5,
    μ = 0, σ = 1 it is +0.0043291 (a central finite difference of scipy's t
    log-density agrees to 2e-11), where the library returns −0.598. Absolute
    tolerance 1e-6: the closed form is exact, and the margin allows a derivative
    that is computed numerically.
    """
    nu = 5.0
    x = np.array([-1.5, 0.3, 2.0])
    expected = 0.5 * np.sum(
        scipy.special.digamma((nu + 1.0) / 2.0)
        - scipy.special.digamma(nu / 2.0)
        - 1.0 / nu
        - np.log1p(x * x / nu)
        + (nu + 1.0) * x * x / (nu * (nu + x * x))
    )
    _require_finite(expected, "the closed form")

    def summed_logpdf(n):
        params = {"nu": n, "mu": 0.0, "sigma": 1.0, "gamma": 0.0}
        return jnp.sum(skewed_t.logpdf(jnp.asarray(x), params=params))

    observed = float(jax.grad(summed_logpdf)(jnp.asarray(nu)))
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=0,
        atol=1e-6,
        err_msg="∂/∂ν of the summed skewed-t log-density at γ = 0, ν = 5",
    )


@known_defect("D-4a-12b")
def test_d_4a_12b_cdf_nu_derivative():
    """The ν-derivative of the skewed-t cdf at γ = 0.

    D-4a-12b: at γ = 0 the automatic derivative of ``skewed_t.cdf`` in ν has the
    wrong sign. At γ = 0 the law is the Student-t law, so the derivative equals
    ∂/∂ν of the t cdf, taken here as a central finite difference of
    ``scipy.stats.t.cdf`` with step 1e-5 (steps of 1e-4 and 1e-5 agree to 4e-12):
    +0.0077067 at x = 0.7, ν = 3, μ = 0, σ = 1, where the library returns −0.0046.
    The library's own t cdf cannot serve as the reference, since its ν-derivative is
    0 (A3-1). Absolute tolerance 1e-6: at γ = 1e-6, away from the defect, the
    library's value is within 8e-8 of this one.
    """
    nu, x, step = 3.0, 0.7, 1e-5
    upper = scipy.stats.t.cdf(x, nu + step)
    lower = scipy.stats.t.cdf(x, nu - step)
    expected = (upper - lower) / (2.0 * step)
    _require_finite(expected, "scipy's finite difference")

    def cdf(n):
        params = {"nu": n, "mu": 0.0, "sigma": 1.0, "gamma": 0.0}
        return jnp.sum(skewed_t.cdf(jnp.asarray([x]), params=params))

    observed = float(jax.grad(cdf)(jnp.asarray(nu)))
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=0,
        atol=1e-6,
        err_msg="∂/∂ν of the skewed-t cdf at x = 0.7, γ = 0, ν = 3",
    )


@known_defect("D-4a-13")
@pytest.mark.float32
def test_d_4a_13_gig_cdf_gradients_float32():
    """The λ- and χ-derivatives of the GIG cdf in float32.

    D-4a-13: in float32 the automatic derivatives of ``gig.cdf`` in λ and χ are
    exactly 0. The reference is a central finite difference, step 1e-4, of
    ``scipy.stats.geninvgauss.cdf`` in float64, the law GIG(λ, χ, ψ) being
    geninvgauss(λ, √(χψ), scale √(χ/ψ)). For GIG(λ = 1, χ = 2, ψ = 3) at
    x = 1.0, 1.5, 2.5 it gives λ-derivatives −0.2264, −0.2099, −0.0884 and
    χ-derivatives −0.1199, −0.0922, −0.0311 (steps of 1e-3 and 1e-4 agree to 2e-8,
    and the library's derivatives in 64-bit mode agree to 1e-9). Absolute tolerance
    1e-4: in float32 the ψ-derivative of the same cdf is within 6e-8 of its
    reference today, and the margin allows an order derivative of the Bessel
    function that is less accurate in single precision.

    SciPy integrates the density numerically for this cdf, at the default tolerance
    of its quadrature, 1.5e-8, and is far more accurate here than that promises. An
    error of that size would move a difference at step 1e-4 by up to 1.5e-4, beyond
    the tolerance, so the test requires the differences at steps 1e-3 and 1e-4 to
    agree to 1e-6. An error of about 1e-8 that changes from one parameter value to
    the next, as that of an adaptive quadrature does, makes them disagree by about
    1e-4 (an error that changes smoothly moves the derivatives by far less than the
    tolerance), and an oracle that has lost its accuracy then fails the test as an
    error.
    """
    lamb, chi, psi, step = 1.0, 2.0, 3.0, 1e-4
    points = np.array([1.0, 1.5, 2.5])

    def reference_cdf(lamb_: float, chi_: float) -> np.ndarray:
        return scipy.stats.geninvgauss.cdf(
            points, lamb_, np.sqrt(chi_ * psi), scale=np.sqrt(chi_ / psi)
        )

    def central_differences(step_: float) -> np.ndarray:
        return np.stack(
            [
                (reference_cdf(lamb + step_, chi) - reference_cdf(lamb - step_, chi))
                / (2.0 * step_),
                (reference_cdf(lamb, chi + step_) - reference_cdf(lamb, chi - step_))
                / (2.0 * step_),
            ]
        )

    expected = central_differences(step)
    _require_finite(expected, "scipy's finite differences")
    coarse = central_differences(1e-3)
    _require_finite(coarse, "scipy's finite differences at step 1e-3")
    disagreement = float(np.max(np.abs(expected - coarse)))
    _require(
        disagreement <= 1e-6,
        f"scipy's finite differences at steps 1e-4 and 1e-3 disagree by "
        f"{disagreement!r}, above 1e-6",
    )

    def cdf(lamb_, chi_):
        params = {"lamb": lamb_, "chi": chi_, "psi": jnp.asarray(psi)}
        return jnp.ravel(gig.cdf(jnp.asarray(points), params=params))

    jacobian = jax.jacrev(cdf, argnums=(0, 1))(jnp.asarray(lamb), jnp.asarray(chi))
    observed = np.stack([np.asarray(jacobian[0]), np.asarray(jacobian[1])])
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=0,
        atol=1e-4,
        err_msg=(
            "rows: ∂F/∂λ and ∂F/∂χ of the GIG(1, 2, 3) cdf in float32; "
            "columns: x = 1.0, 1.5, 2.5"
        ),
    )


def _brent_quantile(dist: Univariate, q: float, params: dict) -> float:
    """Return the quantile of the Brent ``ppf`` path at one probability.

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
        The quantile that ``ppf(..., brent=True)`` returns at ``q``.
    """
    return _first(dist.ppf(jnp.asarray([q]), params=params, brent=True))


@known_defect("D-4a-14a")
@pytest.mark.parametrize(
    ("dist", "params", "reference", "q"),
    [
        pytest.param(
            student_t,
            {"nu": 2.5, "mu": 0.0, "sigma": 1.0},
            scipy.stats.t(2.5),
            1e-8,
            id="t2.5-q1e-8",
        ),
        pytest.param(
            student_t,
            {"nu": 2.5, "mu": 0.0, "sigma": 1.0},
            scipy.stats.t(2.5),
            1e-6,
            id="t2.5-q1e-6",
        ),
        pytest.param(
            normal,
            {"mu": 0.0, "sigma": 1.0},
            scipy.stats.norm(),
            1e-8,
            id="normal-q1e-8",
        ),
    ],
)
def test_d_4a_14a_brent_quantile_beyond_clamp(dist, params, reference, q):
    """Quantiles beyond 1e-5 on the Brent path.

    D-4a-14a: ``ppf(..., brent=True)`` (which the default ``ppf`` of a family
    without a closed-form quantile also takes for fewer than three probabilities)
    clamps q to [1e-5, 1 − 1e-5], so a probability further out silently returns
    the quantile at 1e-5. The
    correct values are scipy's quantiles: −1389.2276 at q = 1e-8 and −220.1734 at
    q = 1e-6 for the Student-t law with ν = 2.5, where the library returns
    −87.643 (the quantile at 1e-5) for both, and −5.6120 at q = 1e-8 for the
    standard normal law, where the library returns −4.2649. Tolerance: the
    precision rule of ``_agrees_to_precision``, with κ = q/(|x|·f(x)) from scipy's
    density, 0.40 for the Student-t law and 0.031 for the normal law, so 7.1e-15
    relative: the quantile in all but the last one or two digits of float64. scipy's
    values equal −√(ν(1/b − 1)), b = I⁻¹(ν/2, ½; 2q), and √2 times
    −(P⁻¹(½, 2q))^{1/2} (``gammainccinv``) to 1.3e-16 relative. A repair that
    removes the clamp but keeps the map x = tan(πt/2) of the Brent path cannot meet
    it at the two Student-t quantiles: the tangents of float64 angles there lie
    3.1e-13 and 4.9e-14 apart relative, and the nearest lies 5.7 and 2.4 times the
    tolerance from the quantile (N-86), so this test also asks for that repair.
    """
    observed = _brent_quantile(dist, q, params)
    expected = float(reference.ppf(q))
    _require_finite(expected, "scipy's quantile")
    condition = q / (abs(expected) * float(reference.pdf(expected)))
    agree, tolerance = _agrees_to_precision(observed, expected, condition)
    assert bool(agree), (
        f"ppf(brent=True) of {dist.name} {params} at q = {q}: observed {observed!r}, "
        f"not within {float(tolerance):.3g} of {expected!r}"
    )


@known_defect("D-4a-14b")
def test_d_4a_14b_default_quantile_beyond_clamp():
    """A quantile beyond 1e-5 on the default path.

    D-4a-14b: the default ``ppf`` clamps q to [1e-5, 1 − 1e-5] as the Brent path
    does (D-4a-14a), and its interpolant is not accurate in the tails beyond that
    range. The correct value is scipy's quantile of the Student-t law with
    ν = 2.5 at q = 1e-8, −1389.2276, where the library returns −86.833. Relative
    tolerance 1e-2: this test's 1e-2 only separates the tail value from today's;
    the final accuracy of the default path is the one B2-1's test holds.
    """
    params = {"nu": 2.5, "mu": 0.0, "sigma": 1.0}
    observed = _default_path_quantile(student_t, 1e-8, params)
    expected = scipy.stats.t.ppf(1e-8, 2.5)
    _require_finite(expected, "scipy's quantile")
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=1e-2,
        err_msg="default ppf of t(2.5) at q = 1e-8",
    )


@known_defect("D-4a-16a")
@pytest.mark.float32
@pytest.mark.parametrize("mu", [1e3, 1e4], ids=["mu1e3", "mu1e4"])
def test_d_4a_16a_wald_draws_float32(mu):
    """Wald draws in float32 at a large ratio of mean to shape.

    D-4a-16a: in float32, ``wald.rvs`` returns zeros and negative values when μ/λ
    is large. A Wald (inverse Gaussian) law is supported on (0, ∞), so every draw
    must be positive. 200,000 draws with λ = 1 and key 0: today μ = 1e3 gives 2,794
    zeros and 102 negative values, and μ = 1e4 gives 57,347 zeros and 9,488
    negative values.
    """
    params = {"mu": jnp.asarray(mu), "lamb": jnp.asarray(1.0)}
    key = jax.random.PRNGKey(0)
    draws = np.asarray(wald.rvs(size=(200_000,), params=params, key=key))
    _require(draws.shape == (200_000,), f"wald.rvs gave shape {draws.shape}")
    assert np.all(draws > 0), (
        f"μ = {mu}, λ = 1: {int(np.sum(draws == 0))} zeros, "
        f"{int(np.sum(draws < 0))} negative values and "
        f"{int(np.sum(~np.isfinite(draws)))} non-finite values among 200,000 "
        f"draws; smallest {float(np.min(draws))!r}"
    )


@known_defect("D-4a-16b")
@pytest.mark.float32
def test_d_4a_16b_agn_skewness_float32():
    """The skewness of the asymmetric generalised normal law in float32.

    D-4a-16b: in float32, ``asym_gen_normal.stats`` loses the skewness to
    catastrophic cancellation when κ is small. The law is X = ζ + α(1 − e^(−κZ))/κ
    with Z standard normal, a decreasing (κ > 0) or increasing (κ < 0) affine map of
    the lognormal variable e^(−κZ), so its skewness is that of the lognormal law
    with log-variance κ², signed by κ:

        skewness = −sign(κ) (w + 2) √e,  w = exp(κ²), e = expm1(κ²).

    At ζ = 0, α = 1, κ = −0.001 this is +0.0030000018 (NumPy, float64), where the
    library returns +128. Relative tolerance 1e-4: the same formula evaluated in
    float32 is within 5e-8 of it, and the margin allows another formulation that
    avoids the cancellation.
    """
    kappa = -0.001
    params = {
        "zeta": jnp.asarray(0.0),
        "alpha": jnp.asarray(1.0),
        "kappa": jnp.asarray(kappa),
    }
    w = np.exp(kappa * kappa)
    e = np.expm1(kappa * kappa)
    expected = -np.sign(kappa) * (w + 2.0) * np.sqrt(e)
    _require_finite(expected, "the closed form")
    observed = float(asym_gen_normal.stats(params=params)["skewness"])
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=1e-4,
        err_msg="skewness of the asymmetric generalised normal law, κ = −0.001",
    )


def _gh_logpdf(
    x: np.ndarray,
    lamb: float,
    chi: float,
    psi: float,
    mu: float,
    sigma: float,
    gamma: float,
) -> np.ndarray:
    """Return the GH log-density, computed with ``scipy.stats.genhyperbolic``.

    The library's parameters (λ, χ, ψ, μ, σ, γ), those of McNeil, Frey and
    Embrechts (2005), are the classical (λ, α, β, δ, μ) with α = √(ψ + γ²/σ²)/σ,
    β = γ/σ² and δ = σ√χ, and scipy's standardised form takes p = λ, a = αδ,
    b = βδ, loc = μ and scale = δ, so a = √(χψ + χγ²/σ²) and b = γ√χ/σ.

    Parameters
    ----------
    x : numpy.ndarray
        The points.
    lamb, chi, psi, mu, sigma, gamma : float
        The parameters, as the library names them.

    Returns
    -------
    numpy.ndarray
        The log-density at each point.
    """
    a = np.sqrt(chi * psi + chi * gamma**2 / sigma**2)
    b = gamma * np.sqrt(chi) / sigma
    return scipy.stats.genhyperbolic.logpdf(
        x, lamb, a, b, loc=mu, scale=sigma * np.sqrt(chi)
    )


def _gig_logpdf(x: np.ndarray, lamb: float, chi: float, psi: float) -> np.ndarray:
    """Return the GIG log-density, computed with ``scipy.stats.geninvgauss``.

    The law GIG(λ, χ, ψ), with density proportional to x^(λ − 1) exp(−(χ/x + ψx)/2),
    is geninvgauss(λ, √(χψ), scale √(χ/ψ)).

    Parameters
    ----------
    x : numpy.ndarray
        The points.
    lamb, chi, psi : float
        The parameters, as the library names them.

    Returns
    -------
    numpy.ndarray
        The log-density at each point.
    """
    return scipy.stats.geninvgauss.logpdf(
        x, lamb, np.sqrt(chi * psi), scale=np.sqrt(chi / psi)
    )


@known_defect("D-4b-9a")
@pytest.mark.heavy
def test_d_4b_9a_gh_fit_stalls():
    """The default GH fit ends below the likelihood of the true parameters.

    D-4b-9a: the default fit (``em``) of ``gh`` stalls within its iteration budget.
    A maximum likelihood fit has, on any sample, a log-likelihood at least that of
    the true parameters; with a margin of 0.5 for the stopping rule of an
    optimiser, LL(fit) ≥ LL(truth) − 0.5. The sample is 2,000 draws of
    GH(λ = −2.5, χ = 3, ψ = 0.5, μ = 0.1, σ = 1, γ = −0.4) from ``gh.rvs`` with key
    1003, and both log-likelihoods come from ``scipy.stats.genhyperbolic``. Today the
    fit ends 3.465 below the truth, at a log-likelihood of −2579.22.
    """
    truth = {
        "lamb": -2.5,
        "chi": 3.0,
        "psi": 0.5,
        "mu": 0.1,
        "sigma": 1.0,
        "gamma": -0.4,
    }
    sample = gh.rvs(size=(2000,), params=truth, key=jax.random.PRNGKey(1003))
    x = np.asarray(sample, dtype=float).ravel()
    loglik_truth = float(np.sum(_gh_logpdf(x, **truth)))
    _require_finite(loglik_truth, "the log-likelihood of the truth")
    fitted = {k: float(v) for k, v in gh.fit(sample).params.items()}
    loglik_fit = float(np.sum(_gh_logpdf(x, **fitted)))
    # The assertion itself handles a non-finite log-likelihood.
    assert np.isfinite(loglik_fit) and loglik_fit >= loglik_truth - 0.5, (
        f"default GH fit {fitted}: log-likelihood {loglik_fit!r}, "
        f"{loglik_fit - loglik_truth:+.4f} from that of the true parameters"
    )


@known_defect("D-4b-9b")
@pytest.mark.heavy
def test_d_4b_9b_skewed_t_fit_stalls():
    """The default skewed-t fit ends below the likelihood of the true parameters.

    D-4b-9b: the default fit (``em``) of ``skewed_t`` stalls within its iteration
    budget. The criterion is that of D-4b-9a, LL(fit) ≥ LL(truth) − 0.5. The sample
    is 2,000 draws of the skewed-t law with ν = 6, μ = 0, σ = 1, γ = −0.5 from
    ``skewed_t.rvs`` with key 1003, and both log-likelihoods come from the closed
    form of ``_skewed_t_logpdf``. Today the fit ends 3.875 below the truth, at a
    log-likelihood of −3290.40.
    """
    truth = {"nu": 6.0, "mu": 0.0, "sigma": 1.0, "gamma": -0.5}
    sample = skewed_t.rvs(size=(2000,), params=truth, key=jax.random.PRNGKey(1003))
    x = np.asarray(sample, dtype=float).ravel()
    loglik_truth = float(np.sum(_skewed_t_logpdf(x, **truth)))
    _require_finite(loglik_truth, "the log-likelihood of the truth")
    fitted = {k: float(v) for k, v in skewed_t.fit(sample).params.items()}
    loglik_fit = float(np.sum(_skewed_t_logpdf(x, **fitted)))
    # The assertion itself handles a non-finite log-likelihood.
    assert np.isfinite(loglik_fit) and loglik_fit >= loglik_truth - 0.5, (
        f"default skewed-t fit {fitted}: log-likelihood {loglik_fit!r}, "
        f"{loglik_fit - loglik_truth:+.4f} from that of the true parameters"
    )


@known_defect("D-4b-9c")
@pytest.mark.heavy
def test_d_4b_9c_gig_fit_stalls():
    """The default GIG fit ends below the likelihood of the true parameters.

    D-4b-9c: the default fit of ``gig`` stalls within its iteration budget. The
    criterion is that of D-4b-9a, LL(fit) ≥ LL(truth) − 0.5. The sample is 2,000
    draws of GIG(λ = −0.5, χ = 2, ψ = 3) from ``gig.rvs`` with key 1008, and both
    log-likelihoods come from ``scipy.stats.geninvgauss``. Today the fit ends 3.585
    below the truth, at a log-likelihood of −1061.10.
    """
    truth = {"lamb": -0.5, "chi": 2.0, "psi": 3.0}
    sample = gig.rvs(size=(2000,), params=truth, key=jax.random.PRNGKey(1008))
    x = np.asarray(sample, dtype=float).ravel()
    loglik_truth = float(np.sum(_gig_logpdf(x, **truth)))
    _require_finite(loglik_truth, "the log-likelihood of the truth")
    fitted = {k: float(v) for k, v in gig.fit(sample).params.items()}
    loglik_fit = float(np.sum(_gig_logpdf(x, **fitted)))
    # The assertion itself handles a non-finite log-likelihood.
    assert np.isfinite(loglik_fit) and loglik_fit >= loglik_truth - 0.5, (
        f"default GIG fit {fitted}: log-likelihood {loglik_fit!r}, "
        f"{loglik_fit - loglik_truth:+.4f} from that of the true parameters"
    )


@known_defect("D-4b-10")
@pytest.mark.heavy
@pytest.mark.parametrize(
    ("key", "outlier"),
    [
        pytest.param(0, False, id="key0"),
        pytest.param(1, False, id="key1"),
        pytest.param(2, False, id="key2"),
        pytest.param(3, False, id="key3"),
        pytest.param(4, False, id="key4"),
        pytest.param(0, True, id="key0-outlier"),
    ],
)
def test_d_4b_10_student_t_default_fit(key, outlier):
    """The default Student-t fit against the likelihood maximum.

    D-4b-10: the default ``student_t.fit`` (``ldmle``) targets moments, which is
    unstable for ν ≤ 4, and stops short of the likelihood maximum. By the project's
    decision of 3 December 2026 the default fit is full maximum likelihood, so its
    log-likelihood is within 0.01 of the maximum. The samples are 3,000 draws of
    t(ν = 4, μ = 0, σ = 1) from ``student_t.rvs`` with keys 0 to 4, and the first of
    them with its first value replaced by 1e4. The maximum is that of
    ``scipy.stats.t.fit`` started at (ν = 4, the median, scale 1), whose
    log-likelihood a second optimiser (Nelder-Mead) raises by less than 1e-7; on the
    sample with the outlier it is −5101.20 at ν = 3.36, σ = 0.967. Today the default
    fit ends between 0.13 (key 2, 12.7 times the tolerance) and 0.64 (key 1) below
    the maximum on the five samples, and 7578 below it, at ν = 2.03 and σ = 23.7, on
    the sample with the outlier.
    """
    params = {"nu": 4.0, "mu": 0.0, "sigma": 1.0}
    sample = student_t.rvs(size=(3000,), params=params, key=jax.random.PRNGKey(key))
    if outlier:
        sample = sample.at[0].set(1e4)
    x = np.asarray(sample, dtype=float).ravel()
    reference = scipy.stats.t.fit(x, 4.0, loc=float(np.median(x)), scale=1.0)
    nu, loc, scale = (float(v) for v in reference)
    maximum = float(np.sum(scipy.stats.t.logpdf(x, nu, loc=loc, scale=scale)))
    _require_finite(maximum, "the Student-t maximum")
    fitted = {k: float(v) for k, v in student_t.fit(sample).params.items()}
    loglik = float(
        np.sum(
            scipy.stats.t.logpdf(
                x, fitted["nu"], loc=fitted["mu"], scale=fitted["sigma"]
            )
        )
    )
    assert loglik >= maximum - 0.01, (
        f"default Student-t fit {fitted}: log-likelihood {loglik!r}, "
        f"{loglik - maximum:+.4f} from the maximum {maximum!r} at ν {nu!r}, "
        f"μ {loc!r}, σ {scale!r}"
    )


@known_defect("B2-1")
def test_b2_1_default_quantile_tails():
    """The default quantiles of seven families at standard parameters, and at ν = 0.5.

    B2-1: the tails of the default ``ppf`` interpolant are inaccurate even at
    location 0 and scale 1. Correct: on the default path every entry agrees with its
    reference within the precision rule of ``_agrees_to_precision``: the relative
    error is at most 32·max(1, c)·eps, with eps = 2.22e-16 and c = q/(|x|·f(x))
    the condition number of the quantile x at q, from the reference law's density
    (``_gh_logpdf``, ``_gig_logpdf``, ``_skewed_t_logpdf`` and scipy's). In words,
    the quantile in all but the last one or two digits of float64, and more only
    where the problem itself magnifies rounding: c is below 0.41 at the lower
    entries, so their tolerance is 7.1e-15, and from 136 to 4.4e7 at the upper
    ones, a tolerance from 9.7e-13 to 3.2e-7. The entries are at q = 1e-8, 1e-5,
    1e-3, 1 − 1e-3, 1 − 1e-5 and 1 − 1e-8 (the float64 numbers, the upper three
    computed as 1.0 − 1e-3 and so on) for the seven families below; the
    requirement is the whole table of 42 entries. References: scipy's t
    quantiles; the closed form x = ζ − α·expm1(−κz)/κ with z = Φ⁻¹(q) for the
    asymmetric generalised normal law; for the other five, values written out with
    their methods. Each is confirmed by an independent computation within a tenth
    of its tolerance: the tail probability at the reference, by quadax.quadgk and
    quadax.quadts of the normal mean-variance mixture over its mixing law (GH,
    NIG, skewed-t) or of the density (GIG, Wald), within 0.05 of the tolerance in
    units of x; the inverse of the incomplete beta function for the t law and the
    normal cdf at Φ⁻¹ of the inverse map for the asymmetric generalised normal law,
    within 0.016. scipy's upper-tail quantiles of its GH, NIG and GIG
    distributions are not used: at 1 − 1e-8 they are off by 1.5e-9, 5.5e-7 and
    1.8e-5; nor are its lower-tail quantiles of the NIG and GIG laws, off by up to
    5.2e-10 and 1.8e-12.

    The Student-t law at ν = 0.5 (μ = 0, σ = 1) is held to the same requirement, at
    the six probabilities and at u = 1494/1501 = 0.995336, so that a repair that is
    right at standard parameters only does not pass: 49 entries in all. The default
    path, the cubic interpolant that serves every call of three probabilities or
    more, returns 205,232.6 at u where the quantile is 4,728.962, a factor of 43;
    at that ν it puts the Student-t copula's log-density, summed over 1,500
    pseudo-observations (ranks over 1,501 of 1,500 draws of the copula at ν = 8,
    key 2, correlations 0.5, 0.2 and 0.3), at −2545.008 at their own correlation,
    where SciPy gives −2223.431. References at ν = 0.5: scipy's t quantiles, tied
    first to the inverse of the regularised incomplete beta function,
    t = ±√(ν(1/x − 1)) with x = I⁻¹(ν/2, ½; 2·min(q, 1 − q)), within the same rule
    (they agree to 2.2e-16 relative). c is 2.0 at the lower entries, 427 at u and
    up to 2.0e8 at 1 − 1e-8.

    Today no entry meets the requirement; at standard parameters the errors run
    from 4.6e-6 (asymmetric generalised normal at 1e-3) to 0.95 (skewed-t at
    1 − 1e-8), and at ν = 0.5 from 0.9993 (at 1e-5 and 1 − 1e-5) to 42.4 (at u).
    Four of the entries at ν = 0.5, those at 1e-8 and 1e-5 and their upper twins
    (quantiles ±1.03e15 and ±1.03e9), lie beyond the reach of both solvers. Both
    work with t in [−1 + 1e-6, 1 − 1e-6] and x(t) = tan(πt/2), so x runs from
    −636,619.77 to 636,619.77, where the tail probability of this law is still
    4.0e-4, and the default path returns ±679,531.18 at all four. Those four fail
    because neither solver reaches them, not because of the interpolant, so a better
    interpolant alone does not meet them: the repair must also widen that domain.
    They are within the project's decision, which sets the requirement for q from
    1e-8 to 1 − 1e-8 with no restriction on the parameters.
    """
    q = np.array([1e-8, 1e-5, 1e-3, 1.0 - 1e-3, 1.0 - 1e-5, 1.0 - 1e-8])
    lower, upper = q[:3], 1.0 - q[3:]  # 1 − q is exact for the upper three
    z = np.concatenate([scipy.special.ndtri(lower), -scipy.special.ndtri(upper)])
    zeta, alpha, kappa = 0.0, 1.0, -0.5
    cases = {
        "student_t": (
            student_t,
            {"nu": 2.5, "mu": 0.0, "sigma": 1.0},
            np.concatenate(
                [scipy.stats.t.ppf(lower, 2.5), scipy.stats.t.isf(upper, 2.5)]
            ),
            lambda x: scipy.stats.t.pdf(x, 2.5),
        ),
        # Lower three: scipy.stats.genhyperbolic(p=0, a=1, b=0).ppf. Upper three:
        # the upper-tail integral of the normal variance mixture over its GIG
        # mixing law, by quadax.quadgk, inverted by bisection; by symmetry they
        # equal −ppf at 1 − q, which agrees to 2e-16.
        "gh": (
            gh,
            {
                "lamb": 0.0,
                "chi": 1.0,
                "psi": 1.0,
                "mu": 0.0,
                "sigma": 1.0,
                "gamma": 0.0,
            },
            np.array(
                [
                    -15.745851591489494,
                    -9.30622131281278,
                    -5.181687482620561,
                    5.181687482620559,
                    9.306221312816945,
                    15.74585158674045,
                ]
            ),
            lambda x: np.exp(_gh_logpdf(x, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0)),
        ),
        # Lower three: the lower-tail integral of the normal mean-variance mixture
        # over its GIG(−1/2, 1, 4) mixing law, by quadax.quadgk, inverted by
        # Newton's method from scipy.stats.norminvgauss(a=2.5, b=1.5).ppf, which is
        # off by 2.7e-10, 5.2e-10 and 4.5e-13 relative; quadax.quadts of the same
        # integral puts each within 1.1e-16 relative of its quantile. Upper three:
        # the upper-tail integral of the same mixture, by quadax.quadgk, inverted
        # by bisection; at 1 − 1e-8 the same integral by the trapezoid rule in
        # log w agrees to 1e-13, and at 1 − 1e-3 and 1 − 1e-5 −ppf of the
        # reflected law (β = −1.5) at 1 − q agrees to 3e-11.
        "nig": (
            nig,
            {"mu": 0.0, "alpha": 2.5, "beta": 1.5, "delta": 1.0},
            np.array(
                [
                    -4.025485430465444,
                    -2.4235642668628086,
                    -1.3647036926503275,
                    5.482573583215737,
                    9.434499296024772,
                    15.675704530436391,
                ]
            ),
            lambda x: scipy.stats.norminvgauss.pdf(x, 2.5, 1.5),
        ),
        # Lower three: the lower-tail integral of the density by quadax.quadgk,
        # inverted by Newton's method from scipy.stats.geninvgauss(p=1, b=1).ppf,
        # which is off by 6.7e-16, 4.8e-14 and 1.8e-12 relative; quadax.quadts of
        # the same integral puts each within 4.5e-17 relative of its quantile.
        # Upper three: the upper-tail integral of the density by quadax.quadgk,
        # inverted by bisection; 1/ppf of GIG(−1, 1, 1), the law of 1/X, at 1 − q
        # agrees to 3e-13.
        "gig": (
            gig,
            {"lamb": 1.0, "chi": 1.0, "psi": 1.0},
            np.array(
                [
                    0.04047330378713873,
                    0.0758966635683814,
                    0.15583319803802717,
                    14.770478644308497,
                    24.0024972520509,
                    37.831501851326294,
                ]
            ),
            lambda x: np.exp(_gig_logpdf(x, 1.0, 1.0, 1.0)),
        ),
        # The tail integrals of the normal mean-variance mixture over its inverse
        # gamma (2.25, 2.25) mixing law, by quadax.quadgk, inverted by bisection;
        # the same integrals by the trapezoid rule in log w put every value within
        # 3e-13 relative of its quantile.
        "skewed_t": (
            skewed_t,
            {"nu": 4.5, "mu": 0.0, "sigma": 1.0, "gamma": 1.0},
            np.array(
                [
                    -6.556151600312193,
                    -3.823083248844343,
                    -2.1031444861262614,
                    32.3442178506742,
                    248.03844829747283,
                    5335.129791950865,
                ]
            ),
            lambda x: np.exp(_skewed_t_logpdf(x, 4.5, 0.0, 1.0, 1.0)),
        ),
        # scipy.stats.invgauss(mu=1).ppf for the lower three and .isf at 1 − q for
        # the upper three; the tail integrals of the density by quadax.quadgk
        # agree to 3e-15.
        "wald": (
            wald,
            {"mu": 1.0, "lamb": 1.0},
            np.array(
                [
                    0.028768610661444375,
                    0.046764044067085134,
                    0.07921847779047665,
                    8.354864929140094,
                    15.901152273620012,
                    28.152081737526515,
                ]
            ),
            lambda x: scipy.stats.invgauss.pdf(x, 1.0),
        ),
        "asym_gen_normal": (
            asym_gen_normal,
            {"zeta": zeta, "alpha": alpha, "kappa": kappa},
            zeta - alpha * np.expm1(-kappa * z) / kappa,
            # z = −log1p(−κ(x − ζ)/α)/κ inverts the map, and dx/dz = α − κ(x − ζ).
            lambda x: (
                scipy.stats.norm.pdf(-np.log1p(-kappa * (x - zeta) / alpha) / kappa)
                / (alpha - kappa * (x - zeta))
            ),
        ),
    }
    checks = [
        (name, dist, params, q, expected, density(expected))
        for name, (dist, params, expected, density) in cases.items()
    ]
    small_nu = np.append(q, 1494.0 / 1501.0)
    small_nu_reference = np.concatenate(
        [
            scipy.stats.t.ppf(lower, 0.5),
            scipy.stats.t.isf(upper, 0.5),
            scipy.stats.t.ppf(small_nu[-1:], 0.5),
        ]
    )
    tail = np.minimum(small_nu, 1.0 - small_nu)
    tail[3:6] = upper  # 1 − q is exact for the upper three
    beta = scipy.special.betaincinv(0.25, 0.5, 2.0 * tail)
    second = np.sign(small_nu - 0.5) * np.sqrt(0.5 * (1.0 / beta - 1.0))
    small_nu_density = scipy.stats.t.pdf(small_nu_reference, 0.5)
    small_nu_condition = small_nu / (np.abs(small_nu_reference) * small_nu_density)
    _require(
        bool(
            np.all(
                _agrees_to_precision(second, small_nu_reference, small_nu_condition)[0]
            )
        ),
        f"scipy's t quantiles at ν = 0.5 {small_nu_reference.tolist()} against the "
        f"inverse of the incomplete beta function {second.tolist()}",
    )
    checks.append(
        (
            "student_t at ν = 0.5",
            student_t,
            {"nu": 0.5, "mu": 0.0, "sigma": 1.0},
            small_nu,
            small_nu_reference,
            small_nu_density,
        )
    )
    failures = []
    for name, dist, params, probabilities, expected, density in checks:
        _require_finite(expected, f"the {name} references")
        condition = probabilities / (np.abs(expected) * density)
        observed = np.asarray(
            dist.ppf(jnp.asarray(probabilities), params=params), dtype=float
        ).ravel()
        agree, tolerance = _agrees_to_precision(observed, expected, condition)
        error = np.abs(observed / expected - 1.0)
        rows = zip(
            probabilities.tolist(),
            observed.tolist(),
            expected.tolist(),
            error.tolist(),
            tolerance.tolist(),
            agree.tolist(),
            strict=True,
        )
        for p, obs, exp, err, tol, ok in rows:
            if not ok:
                failures.append(
                    f"{name} at q = {p!r}: observed {obs!r}, expected {exp!r}, "
                    f"relative error {err:.2e}, tolerance {tol:.2e}"
                )
    entries = sum(len(check[3]) for check in checks)
    assert not failures, (
        f"{len(failures)} of {entries} entries are not within 32·max(1, c)·eps "
        "relative of their reference:\n" + "\n".join(failures)
    )


@known_defect("B2-2")
@pytest.mark.parametrize(
    ("dist", "params", "reference", "q"),
    [
        pytest.param(
            student_t,
            {"nu": 2.5, "mu": 0.0, "sigma": 1.0},
            scipy.stats.t(2.5),
            1e-20,
            id="t2.5-q1e-20",
        ),
        pytest.param(
            normal,
            {"mu": 0.0, "sigma": 1.0},
            scipy.stats.norm(),
            1e-300,
            id="normal-q1e-300",
        ),
        pytest.param(
            gen_normal,
            {"mu": 0.0, "alpha": 1.0, "beta": 2.0},
            scipy.stats.gennorm(2.0),
            1e-300,
            id="gen-normal-q1e-300",
        ),
        pytest.param(
            student_t,
            {"nu": 0.5, "mu": 0.0, "sigma": 1.0},
            scipy.stats.t(0.5),
            1e-5,
            id="t0.5-q1e-5",
        ),
        pytest.param(
            student_t,
            {"nu": 0.5, "mu": 0.0, "sigma": 1.0},
            scipy.stats.t(0.5),
            3e-5,
            id="t0.5-q3e-5",
        ),
        pytest.param(
            student_t,
            {"nu": 0.5, "mu": 0.0, "sigma": 1.0},
            scipy.stats.t(0.5),
            1e-4,
            id="t0.5-q1e-4",
        ),
        pytest.param(
            student_t,
            {"nu": 0.5, "mu": 0.0, "sigma": 1.0},
            scipy.stats.t(0.5),
            3e-4,
            id="t0.5-q3e-4",
        ),
        pytest.param(
            student_t,
            {"nu": 5.0, "mu": 0.0, "sigma": 1e6},
            scipy.stats.t(5.0, loc=0.0, scale=1e6),
            0.25,
            id="t5-s1e6-q0.25",
        ),
        pytest.param(
            student_t,
            {"nu": 5.0, "mu": 0.0, "sigma": 1e6},
            scipy.stats.t(5.0, loc=0.0, scale=1e6),
            0.75,
            id="t5-s1e6-q0.75",
        ),
        pytest.param(
            student_t,
            {"nu": 0.5, "mu": 0.0, "sigma": 1.0},
            scipy.stats.t(0.5),
            1e-5,
            id="float32-t0.5-q1e-5",
            marks=pytest.mark.float32,
        ),
        pytest.param(
            student_t,
            {"nu": 0.5, "mu": 0.0, "sigma": 1.0},
            scipy.stats.t(0.5),
            3e-5,
            id="float32-t0.5-q3e-5",
            marks=pytest.mark.float32,
        ),
        pytest.param(
            student_t,
            {"nu": 0.5, "mu": 0.0, "sigma": 1.0},
            scipy.stats.t(0.5),
            1e-4,
            id="float32-t0.5-q1e-4",
            marks=pytest.mark.float32,
        ),
    ],
)
def test_b2_2_quantile_beyond_solver_reach(dist, params, reference, q):
    """Quantiles beyond the reach of the root-finder.

    B2-2: by the project's decision of 3 December 2026, where the solver cannot
    reach, ``ppf`` returns NaN or the true value, never a wrong finite number.
    Asserted on the Brent path (``brent=True``, which the default ``ppf`` of a
    family without a closed-form quantile also takes for fewer than three
    probabilities) as: NaN, or scipy's quantile within the precision rule of
    ``_agrees_to_precision``, |x − x_ref| ≤ 32·max(1, κ)·eps·|x_ref| with
    κ = q / (|x_ref|·f(x_ref)) from scipy's density (the quantile in all but the
    last one or two digits of the precision). The quantiles are −8.76544e7 for the
    Student-t law with ν = 2.5 at q = 1e-20 (κ = 0.40), −37.0471 for the standard
    normal law and −26.1963 for the generalised normal law with β = 2 (μ = 0,
    α = 1) at q = 1e-300 (κ = 7.3e-4 for both), −1.02849e9, −1.14277e8,
    −1.02849e7 and −1.142768e6 for the Student-t law with ν = 0.5 (μ = 0, σ = 1)
    at q = 1e-5, 3e-5, 1e-4 and 3e-4 (κ = 2.00), and ∓726,686.84 for the
    Student-t law with ν = 5 (μ = 0, σ = 1e6) at q = 0.25 and 0.75 (κ = 1.22 and
    3.67); so the tolerance is between 7.1e-15 and 2.6e-14 relative in float64.
    Each agrees with an independent computation within a tenth of its tolerance:
    for the Student-t law σ·sign(q − ½)·√(ν(1/b − 1)) with
    b = I⁻¹(ν/2, ½; 2·min(q, 1 − q)) the inverse of the regularised incomplete
    beta function, and for the other two −(P⁻¹(½, 2q))^{1/2}, times √2 for the
    normal law, with P⁻¹ the inverse of the regularised upper incomplete gamma
    function (``scipy.special.gammainccinv``).

    The two cases at ν = 5 and σ = 1e6 accept the true value only, never NaN: their
    probabilities, 0.25 and 0.75, are quartiles, ordinary quantiles of the law, and
    by the project's decision of 18 December 2026 every value agrees with its
    reference to working precision, so a NaN there is a wrong answer. Every other
    case lies in the far tail and accepts NaN or the true value.

    The first three cases show once the clip is removed. Today the library returns
    −87.643, −4.2649 and −3.0157 for them, the quantiles at q = 1e-5, because the
    Brent path clips q to [1e-5, 1 − 1e-5] before it solves (D-4a-14a). Without the
    clip it would still return a wrong finite number in each case. It solves
    F(x(t)) = q for t in [−1 + 1e-6, 1 − 1e-6] with x(t) = tan(πt/2), so x runs
    from −636,619.77 to 636,619.77, and:

    * Student-t, ν = 2.5: the cdf at x = −636,619.77 is already 2.2e-15, above q,
      so the quantile lies beyond the bracket and F(x(t)) − q has the same sign at
      both of its ends. The iteration stays at the lower end, and the solver's
      final implicit-function step moves it to −1,061,020.93, whose cdf is 6.2e-16.
    * Standard normal: the quantile lies inside the bracket, and F(x(t)) − q
      changes sign, from −1e-300 at the lower end, where the cdf is 0, to +1. But
      the iteration detects a change of sign through the product of two residuals,
      and when one residual is −1e-300 and the other is below about 2e-8 that
      product is below the smallest normal float64 and is taken as 0. The root
      drops out of the bracket when the residual 2.1e-92 at x = −20.35 meets the
      residual −1e-300 at x = −40.73, and the iteration ends at −636,619.77.
    * Generalised normal: the same happens between x = −5.03 and x = −10.15, and
      the iteration ends at −636,619.77 too. Besides, the library's cdf of this
      law is exactly 0 below x = −5.9216, where the true value is 2.8e-17, so a
      test of sign that did not underflow would end there, not at −26.1963.

    The three cases at ν = 0.5 show today, inside the clip (q = 1e-5 is its edge).
    In float64 the value returned has the wrong sign: +669,973.17, +748,347.72 and
    +1,267,173.97. The cdf at the lower end of the bracket is 4.0194e-4, above each
    q, so each quantile lies beyond the bracket, 16 to 1,600 times farther out than
    −636,619.77, and F(x(t)) − q is positive at both ends. The iteration stays at the
    lower end, t = −1 + 1e-6, and the final implicit-function step subtracts the
    residual over its central-difference slope, 200.97: to first order
    2e-6 · (1 − q / 4.0194e-4), here 1.950e-6, 1.851e-6 and 1.502e-6. That carries
    t past −1, by 9.50e-7, 8.51e-7 and 5.02e-7, and at t = −1 the map tan(πt/2)
    passes its pole, so x turns large and positive. The step is finite and shorter
    than the bracket, so the solver keeps it, and it passes the pole by at least
    5e-7, a first-order margin that no rounding moves (the spacing of float64 near
    −1 is 1.1e-16). A value of the wrong sign is more than |x_ref| from the
    quantile, so the assertion fails on every machine whatever the magnitude.

    Case t0.5-q3e-4 has q between 2.01e-4, half the cdf at the bracket's end, and
    4.0194e-4, so the same step stops short of the pole: the value has the right
    sign and is wrong, −1,291,920.91 where the quantile is −1,142,767.95, relative
    0.131, 9.2e12 times the tolerance. The cases at ν = 5 and σ = 1e6 lie beyond
    the bracket for a reason of scale alone: their quartiles, ∓726,686.84, are
    outside ±636,619.77, where the cdf is 0.2762 and 0.7238. The path returns
    ∓737,590.49, relative 0.015, 1.7e12 and 5.7e11 times the tolerance.

    The cases whose ids begin with ``float32-`` assert the first three points at
    ν = 0.5, with the same reference and rule, in a float32 session, where the
    tolerance is 32·2·eps = 7.6e-6 relative; their ``float32`` mark keeps them out
    of every float64 session. In float32 the lower end of the bracket
    is t = −0.99999899, where x = −664,006.5 and the cdf is 3.9356e-4, above each q,
    so the iteration again stays there. The slope's step t ± 1e-8 rounds to t, since
    half the spacing of float32 numbers near −1 is 2.98e-8, so the slope is exactly
    0, the correction drawn from it is set to 0 (N-26), and the path returns the
    bracket's end, −664,006.5: wrong, of the right sign, relative errors 0.99935,
    0.99419 and 0.93544. This holds on every machine, because each step is an exact
    rounding or a comparison with a wide margin (3.9356e-4 against q ≤ 1e-4; 1e-8
    against 2.98e-8), and any value whose magnitude is at most that of the bracket's
    end lies at least 93 % from each of the three quantiles. A repair passes these
    cases with NaN or the true value: scipy's quantile at the probability float32
    holds differs from the reference by 5.1e-8 relative, 0.007 of the tolerance.
    """
    observed = _brent_quantile(dist, q, params)
    expected = float(reference.ppf(q))
    _require_finite(expected, "scipy's quantile")
    condition = q / (abs(expected) * float(reference.pdf(expected)))
    agree, tolerance = _agrees_to_precision(observed, expected, condition)
    nan_accepted = q not in (0.25, 0.75)
    accepted = "neither NaN nor" if nan_accepted else "not"
    assert (nan_accepted and np.isnan(observed)) or bool(agree), (
        f"ppf(brent=True) of {dist.name} {params} at q = {q!r}: observed "
        f"{observed!r}, {accepted} within {float(tolerance):.3g} of {expected!r}"
    )


@known_defect("B2-3")
def test_b2_3_skewed_t_upper_tail_cdf():
    """The skewed-t cdf in the far upper tail.

    B2-3: ``skewed_t.cdf`` is high by a constant 5.23e-11 for x ≥ 248. The correct
    value at the quantile x_q of the law is q. The points are the quantiles at
    q = 1 − 1e-5, 1 − 1e-6 and 1 − 1e-8 of the skewed-t law with ν = 4.5, μ = 0,
    σ = 1, γ = 1, values of the status audit of December 2026 from the upper-tail
    integral of the normal mean-variance mixture over its inverse gamma
    (2.25, 2.25) mixing law, by quadax.quadgk, inverted by bisection; the same
    integral by the trapezoid rule in log w gives tail probabilities within 6e-13
    relative of 1 − q at these points, so F(x_q) − q is below 1e-17 in absolute
    value. Each point is evaluated on its own. Absolute tolerance 1e-12: at
    q = 1 − 1e-3 (x = 32.34) the library's cdf is within 1.4e-15 of q.
    """
    params = {"nu": 4.5, "mu": 0.0, "sigma": 1.0, "gamma": 1.0}
    points = [248.03844829747283, 689.4321482190837, 5335.129791950865]
    q = np.array([1.0 - 1e-5, 1.0 - 1e-6, 1.0 - 1e-8])
    _require_finite(q, "the probabilities of the quantiles")
    observed = np.array(
        [_first(skewed_t.cdf(jnp.asarray([x]), params=params)) for x in points]
    )
    np.testing.assert_allclose(
        observed - q,
        0.0,
        rtol=0,
        atol=1e-12,
        err_msg=(
            "F(x_q) − q of the skewed-t cdf at the quantiles for "
            "q = 1 − 1e-5, 1 − 1e-6 and 1 − 1e-8"
        ),
    )


@known_defect("B2-4")
def test_b2_4_gamma_lower_tail_quantile():
    """The lower-tail quantiles of the gamma law.

    B2-4: ``gamma.ppf`` returns 2.2e-308, the smallest normal float64, at
    q = 1e-20 and q = 1e-17. For shape α = 1 and rate β = 1, the exponential law,
    the quantile is −log(1 − q), which is q to working precision; the reference is
    that closed form, computed as ``-np.log1p(-q)``. Tolerance: the precision rule
    of ``_agrees_to_precision``, with κ = q/(|x|·f(x)) = q/(x·(1 − q)) = 1.00 from
    the closed form's density f(x) = exp(−x) = 1 − q, so 7.1e-15 relative: the
    quantile in all but the last one or two digits of float64.
    """
    q = np.array([1e-20, 1e-17])
    params = {"alpha": 1.0, "beta": 1.0}
    observed = np.asarray(gamma.ppf(jnp.asarray(q), params=params), dtype=float)
    expected = -np.log1p(-q)
    _require_finite(expected, "the closed-form quantiles")
    condition = q / (np.abs(expected) * (1.0 - q))
    agree, tolerance = _agrees_to_precision(observed.ravel(), expected, condition)
    assert bool(np.all(agree)), (
        f"gamma(α = 1, β = 1) ppf at q = 1e-20 and 1e-17: observed "
        f"{observed.ravel().tolist()}, expected "
        f"{expected.tolist()}, relative tolerance {tolerance.tolist()}"
    )


@known_defect("B2-5")
def test_b2_5_ig_lower_tail_quantile():
    """The lower-tail quantiles of the inverse gamma law.

    B2-5: ``ig.ppf`` returns 0.0 at q = 1e-20 and q = 1e-300. For shape α = 1 and
    scale β = 1 the cdf is exp(−β/x), so the quantile is β/(−log q): 0.0217147 at
    1e-20 and 0.00144765 at 1e-300; the reference is ``scipy.stats.invgamma.ppf``,
    which agrees with that closed form to the last digit. Tolerance: the precision
    rule of ``_agrees_to_precision``, with κ = q/(|x|·f(x)) = 1/(−log q), 0.022 and
    0.0014, from scipy's density, so 7.1e-15 relative: the quantile in all but the
    last one or two digits of float64.
    """
    q = np.array([1e-20, 1e-300])
    params = {"alpha": 1.0, "beta": 1.0}
    observed = np.asarray(ig.ppf(jnp.asarray(q), params=params), dtype=float)
    expected = scipy.stats.invgamma.ppf(q, 1.0, scale=1.0)
    _require_finite(expected, "scipy's quantiles")
    condition = q / (
        np.abs(expected) * scipy.stats.invgamma.pdf(expected, 1.0, scale=1.0)
    )
    agree, tolerance = _agrees_to_precision(observed.ravel(), expected, condition)
    assert bool(np.all(agree)), (
        f"inverse gamma (α = 1, β = 1) ppf at q = 1e-20 and 1e-300: observed "
        f"{observed.ravel().tolist()}, expected "
        f"{expected.tolist()}, relative tolerance {tolerance.tolist()}"
    )


@known_defect("B2-6")
def test_b2_6_gen_normal_tail_quantile():
    """The lower-tail quantiles of the generalised normal law.

    B2-6: ``gen_normal.ppf`` returns −inf below about q = 1e-16 in float64. The
    correct value is finite: the quantile of the law, from
    ``scipy.stats.gennorm.ppf``, −6.00602 at q = 1e-17 and −6.54946 at q = 1e-20
    for μ = 0, α = 1, β = 2, equal to the last digit to −(P⁻¹(½, 2q))^{1/2} with
    P⁻¹ the inverse of the regularised upper incomplete gamma function. Tolerance:
    the precision rule of ``_agrees_to_precision``, with κ = q/(|x|·f(x)), 0.014
    and 0.012, from scipy's density, so 7.1e-15 relative: the quantile in all but
    the last one or two digits of float64.
    """
    q = np.array([1e-17, 1e-20])
    params = {"mu": 0.0, "alpha": 1.0, "beta": 2.0}
    observed = np.asarray(gen_normal.ppf(jnp.asarray(q), params=params), dtype=float)
    expected = scipy.stats.gennorm.ppf(q, 2.0, loc=0.0, scale=1.0)
    _require_finite(expected, "scipy's quantiles")
    condition = q / (
        np.abs(expected) * scipy.stats.gennorm.pdf(expected, 2.0, loc=0.0, scale=1.0)
    )
    agree, tolerance = _agrees_to_precision(observed.ravel(), expected, condition)
    assert bool(np.all(agree)), (
        f"gen_normal(μ = 0, α = 1, β = 2) ppf at q = 1e-17 and 1e-20: observed "
        f"{observed.ravel().tolist()}, expected "
        f"{expected.tolist()}, relative tolerance {tolerance.tolist()}"
    )


@known_defect("B2-7")
@pytest.mark.parametrize(
    ("brent", "variable"),
    [
        pytest.param(False, "q", id="default-path-dq"),
        pytest.param(False, "beta", id="default-path-dbeta"),
        pytest.param(True, "mu", id="brent-path-dmu"),
        pytest.param(True, "alpha", id="brent-path-dalpha"),
        pytest.param(True, "beta", id="brent-path-dbeta"),
    ],
)
def test_b2_7_gen_normal_median_gradient(brent, variable):
    """Derivatives of the generalised normal quantile at the median.

    B2-7: ``jax.grad`` of ``gen_normal.ppf`` at q = 0.5 is NaN: in q and β on the
    default path, and in μ, α and β on the Brent path. The law has density
    f(x) = β/(2αΓ(1/β)) · exp(−(|x − μ|/α)^β), so at the median μ the derivative
    in q is 1/f(μ) = 2αΓ(1/β)/β, √π for μ = 0, α = 1, β = 2. The quantile is
    μ + α·g(q, β), where g is the quantile of the law with μ = 0 and α = 1, and
    g(0.5, β) = 0 for every β because that law is symmetric about 0; so at the
    median the derivative in μ is 1 and those in α and β are 0. Tolerances: relative
    1e-6 for the derivatives in q and μ, absolute 1e-9 for those in α and β, whose
    exact value is 0. The three other derivatives, in μ and α on the default path
    and in q on the Brent path, are correct today.

    The three Brent-path cases have their cause in row N-13: the backward rule of the
    Brent quantile (``_ift_ppf_bwd`` in ``copulax/_src/univariate/_ppf.py``) takes the
    parameter derivatives from those of the cdf at the solution, and at q = ½ the
    solution is μ, where the cdf's derivatives are NaN. With the cdf given finite
    derivatives at x = μ in memory, and nothing else changed (the library's value
    away from μ, and at μ the first-order form ½ + f(μ)(x − μ), whose derivatives
    there are −f(μ), 0 and 0), the three Brent-path cases pass, as do the three cases
    of N-13's test, and the two default-path cases still fail by assertion; without
    the change all eight fail. So these three pass when N-13 is corrected and the two
    default-path cases do not, and whoever corrects N-13 leaves this row with passing
    and failing cases under one mark.
    """
    point = {"q": 0.5, "mu": 0.0, "alpha": 1.0, "beta": 2.0}

    def quantile(value):
        args = {**point, variable: value}
        params = {name: jnp.asarray(args[name]) for name in ("mu", "alpha", "beta")}
        q = jnp.asarray(args["q"])
        return jnp.sum(gen_normal.ppf(q, params=params, brent=brent))

    observed = float(jax.grad(quantile)(jnp.asarray(point[variable])))
    alpha, beta = point["alpha"], point["beta"]
    expected = {
        "q": 2.0 * alpha * scipy.special.gamma(1.0 / beta) / beta,
        "mu": 1.0,
        "alpha": 0.0,
        "beta": 0.0,
    }[variable]
    _require_finite(expected, "the closed form")
    symbol = {"q": "q", "mu": "μ", "alpha": "α", "beta": "β"}[variable]
    path = "Brent" if brent else "default"
    message = f"∂x/∂{symbol} of gen_normal.ppf at q = 0.5 on the {path} path"
    if expected == 0.0:
        np.testing.assert_allclose(observed, 0.0, rtol=0, atol=1e-9, err_msg=message)
    else:
        np.testing.assert_allclose(observed, expected, rtol=1e-6, err_msg=message)


def _snippet(imports: str, body: str, *, enable_x64_after_import: bool) -> str:
    """Return the source of a snippet for ``run_isolated``.

    The snippet runs ``imports``, which import the library and define any other
    names the body uses, then, if asked, enables 64-bit mode, then runs ``body``,
    which assigns ``result``. Run with ``x64=False`` and
    ``enable_x64_after_import=True`` it is a program that turns 64-bit mode on only
    after ``import copulax``; run with ``x64=True`` and
    ``enable_x64_after_import=False`` it is one that turns it on first. The snippet
    catches nothing: if the library raises, ``run_isolated`` raises
    ``RuntimeError``, a real failure of the test and not its expected one.

    Parameters
    ----------
    imports : str
        Source that imports the library and defines any other names the body uses.
    body : str
        Source that computes and assigns ``result``.
    enable_x64_after_import : bool
        Whether 64-bit mode is enabled between ``imports`` and ``body``.

    Returns
    -------
    str
        The source of the snippet.
    """
    enable = 'import jax\njax.config.update("jax_enable_x64", True)\n'
    middle = enable if enable_x64_after_import else ""
    return textwrap.dedent(imports) + middle + textwrap.dedent(body)


#: Body of the snippets of B3-2 and B3-3: the GIG function named by ``FUNCTION``,
#: evaluated on a grid, with the grid and the dtype of the values, in ``result``.
_GIG_GRID_BODY = """\
import jax.numpy as jnp
import numpy as np

x = jnp.linspace(0.2, 6.0, 30)
params = {"lamb": jnp.array(1.0), "chi": jnp.array(2.0), "psi": jnp.array(3.0)}
values = getattr(gig, FUNCTION)(x, params)
result = {
    "x": np.asarray(x, dtype=float).tolist(),
    "dtype": str(values.dtype),
    "values": np.asarray(values, dtype=float).ravel().tolist(),
}
"""


@known_defect("B3-2")
def test_b3_2_gig_logpdf_import_order():
    """The GIG log-density when 64-bit mode is enabled after ``import copulax``.

    B3-2: constants computed when the library is imported stay at float32
    accuracy if 64-bit mode is enabled afterwards, and ``gig.logpdf`` carries
    their error. The correct value is the log-density in float64, from
    ``scipy.stats.geninvgauss``; for GIG(λ = 1, χ = 2, ψ = 3) on 30 points from
    0.2 to 6 the library is within 1.8e-15 of it when 64-bit mode is enabled first,
    and 4.2e-9 away when it is enabled after the import. Absolute tolerance 1e-12.
    """
    code = _snippet(
        "import copulax\nfrom copulax.univariate import gig\nFUNCTION = 'logpdf'\n",
        _GIG_GRID_BODY,
        enable_x64_after_import=True,
    )
    result = run_isolated(code, x64=False)
    _require(result["dtype"] == "float64", f"gig.logpdf gave {result['dtype']}")
    x = np.asarray(result["x"])
    expected = _gig_logpdf(x, 1.0, 2.0, 3.0)
    _require_finite(expected, "scipy's log-density")
    error = np.max(np.abs(np.asarray(result["values"]) - expected))
    assert error <= 1e-12, (
        f"gig.logpdf with 64-bit mode enabled after import is {error:.3e} from "
        "scipy's log-density"
    )


@known_defect("B3-3")
def test_b3_3_gig_cdf_import_order():
    """The GIG cdf when 64-bit mode is enabled after ``import copulax``.

    B3-3: as in B3-2, constants computed at import stay at float32 accuracy if
    64-bit mode is enabled afterwards, and ``gig.cdf`` carries their error. The
    correct value is the cdf in float64, from ``scipy.stats.geninvgauss``; for
    GIG(λ = 1, χ = 2, ψ = 3) on 30 points from 0.2 to 6 the library is within
    7.21e-14 of it when 64-bit mode is enabled first, and 8.9e-9 away when it is
    enabled after the import. Absolute tolerance 1e-11.

    SciPy integrates the density numerically for this cdf, at the default tolerance
    of its quadrature, 1.5e-8, far looser than the test's. The test therefore ties
    scipy's values to a second integral of the closed-form density,
    ``quadax.quadgk`` from 0 to each point at tolerances 1e-15, in the test's own
    process: they agree to 7.17e-14 and must agree to 1e-12, so that an oracle that
    has lost its accuracy fails the test as an error. The two figures are close
    because both are SciPy's error: with 64-bit mode enabled first, the library is
    within 5.6e-16 of that integral (a run of 19 December 2026).
    """
    code = _snippet(
        "import copulax\nfrom copulax.univariate import gig\nFUNCTION = 'cdf'\n",
        _GIG_GRID_BODY,
        enable_x64_after_import=True,
    )
    result = run_isolated(code, x64=False)
    _require(result["dtype"] == "float64", f"gig.cdf gave {result['dtype']}")
    x = np.asarray(result["x"])
    lamb, chi, psi = 1.0, 2.0, 3.0
    law = scipy.stats.geninvgauss(lamb, np.sqrt(chi * psi), scale=np.sqrt(chi / psi))
    expected = law.cdf(x)
    _require_finite(expected, "scipy's cdf")
    constant = (psi / chi) ** (0.5 * lamb) / (
        2.0 * scipy.special.kv(lamb, np.sqrt(chi * psi))
    )

    def density(t: jax.Array) -> jax.Array:
        return constant * t ** (lamb - 1.0) * jnp.exp(-0.5 * (chi / t + psi * t))

    integral = np.array(
        [
            float(
                quadax.quadgk(
                    density, jnp.asarray([0.0, point]), epsabs=1e-15, epsrel=1e-15
                )[0]
            )
            for point in x
        ]
    )
    _require_finite(integral, "the integral of the density")
    oracle_error = float(np.max(np.abs(expected - integral)))
    _require(
        oracle_error <= 1e-12,
        f"scipy's cdf is {oracle_error!r} from the integral of the density, above "
        "1e-12",
    )
    error = np.max(np.abs(np.asarray(result["values"]) - expected))
    assert error <= 1e-11, (
        f"gig.cdf with 64-bit mode enabled after import is {error:.3e} from scipy's cdf"
    )


@known_defect("B3-4")
def test_b3_4_skewed_t_cdf_import_order():
    """The skewed-t cdf when 64-bit mode is enabled after ``import copulax``.

    B3-4: the cdf of ``skewed_t`` shifts by 2.3e-8 when 64-bit mode is enabled
    after the library is imported. The correct values are those of a process that
    enables 64-bit mode first, which the test computes in a second fresh
    interpreter, for ν = 6, μ = 0, σ = 1, γ = 0.5 on 41 points from −4 to 4.
    Absolute tolerance 1e-12: two such processes compute the same numbers.
    """
    imports = "import copulax\nfrom copulax.univariate import skewed_t\n"
    body = """\
import jax.numpy as jnp
import numpy as np

x = jnp.linspace(-4.0, 4.0, 41)
params = {
    "nu": jnp.array(6.0),
    "mu": jnp.array(0.0),
    "sigma": jnp.array(1.0),
    "gamma": jnp.array(0.5),
}
values = skewed_t.cdf(x, params)
result = {
    "dtype": str(values.dtype),
    "values": np.asarray(values, dtype=float).ravel().tolist(),
}
"""
    after = run_isolated(
        _snippet(imports, body, enable_x64_after_import=True), x64=False
    )
    first = run_isolated(
        _snippet(imports, body, enable_x64_after_import=False), x64=True
    )
    for name, run in (("after import", after), ("first", first)):
        _require(
            run["dtype"] == "float64",
            f"skewed_t.cdf with 64-bit mode enabled {name} gave {run['dtype']}",
        )
    expected = np.asarray(first["values"])
    _require_finite(expected, "the values with 64-bit mode enabled first")
    shift = np.max(np.abs(np.asarray(after["values"]) - expected))
    assert shift <= 1e-12, (
        f"skewed_t.cdf with 64-bit mode enabled after import differs by {shift:.3e} "
        "from the values with 64-bit mode enabled first"
    )


@known_defect("A3-1")
@pytest.mark.parametrize("case", ["student_t.cdf", "stdtr", "student_t.ppf"])
def test_a3_1_student_t_nu_derivative(case):
    """The ν-derivative of the Student-t cdf and quantile.

    A3-1: the automatic derivative of ``copulax.special.stdtr`` in its degrees of
    freedom is fixed at 0, so the ν-derivative of ``student_t.cdf`` is 0, and so is
    that of ``student_t.ppf``, which comes from the cdf's through the
    implicit-function rule. The correct values are central finite differences,
    step 1e-5, of scipy's t cdf and quantile: ∂F/∂ν = 0.0202742 at x = 1.5 for
    ν = 2.5 (steps of 1e-4 and 1e-5 agree to 2e-9 relative), and ∂x/∂ν = 128.971 at
    q = 1e-5 on the Brent path (agreeing to 2e-8 with −(∂F/∂ν)/f at the
    quantile). The library returns 0 in all three cases. Relative tolerance 1e-6.
    """
    nu, step = 2.5, 1e-5
    if case == "student_t.ppf":
        upper = scipy.stats.t.ppf(1e-5, nu + step)
        lower = scipy.stats.t.ppf(1e-5, nu - step)

        def value(n):
            params = {"nu": n, "mu": 0.0, "sigma": 1.0}
            return jnp.sum(
                student_t.ppf(jnp.asarray([1e-5]), params=params, brent=True)
            )

    else:
        upper = scipy.stats.t.cdf(1.5, nu + step)
        lower = scipy.stats.t.cdf(1.5, nu - step)

        if case == "stdtr":

            def value(n):
                return stdtr(n, jnp.asarray(1.5))

        else:

            def value(n):
                params = {"nu": n, "mu": 0.0, "sigma": 1.0}
                return jnp.sum(student_t.cdf(jnp.asarray([1.5]), params=params))

    expected = (upper - lower) / (2.0 * step)
    _require_finite(expected, "scipy's finite difference")
    observed = float(jax.grad(value)(jnp.asarray(nu)))
    np.testing.assert_allclose(
        observed, expected, rtol=1e-6, err_msg=f"∂/∂ν of {case} at ν = 2.5"
    )


@known_defect("B3-1")
def test_b3_1_log_kv_x64_after_import():
    """The log Bessel function when 64-bit mode is enabled after ``import copulax``.

    B3-1: constants computed when ``copulax.special`` is imported stay at float32
    accuracy if 64-bit mode is enabled afterwards. The correct value is
    log K_ν(z) in float64, from ``scipy.special.kv``; for ν = 0.7 on 25 points of
    z from 0.3 to 30, ``log_kv`` has a relative error of 1.7e-15 when 64-bit mode
    is enabled first and 4.2e-9 when it is enabled after the import. Relative
    tolerance 1e-12.
    """
    body = """\
import jax.numpy as jnp
import numpy as np

z = np.linspace(0.3, 30.0, 25)
values = log_kv(jnp.array(0.7), jnp.asarray(z))
result = {
    "z": z.tolist(),
    "dtype": str(values.dtype),
    "values": np.asarray(values, dtype=float).ravel().tolist(),
}
"""
    code = _snippet(
        "import copulax\nfrom copulax.special import log_kv\n",
        body,
        enable_x64_after_import=True,
    )
    result = run_isolated(code, x64=False)
    _require(result["dtype"] == "float64", f"log_kv gave {result['dtype']}")
    expected = np.log(scipy.special.kv(0.7, np.asarray(result["z"])))
    _require_finite(expected, "scipy's log K")
    error = np.max(np.abs(np.asarray(result["values"]) / expected - 1.0))
    assert error <= 1e-12, (
        f"log_kv with 64-bit mode enabled after import has relative error "
        f"{error:.3e} against scipy"
    )


@known_defect("B7-4")
@pytest.mark.parametrize("order", [2.75, 5.0], ids=["s2.75", "s5"])
def test_b7_4_log_kv_order_derivative(order):
    """The order-derivative of the log Bessel function at a small argument.

    B7-4: the automatic derivative of ``copulax.special.log_kv`` in its order is
    wrong at small arguments; it is the root cause of D-4a-12a and D-4a-12b. As
    r → 0, K_s(r) = ½Γ(s)(2/r)^s (1 + O(r²)) for s > 1, so
    d/ds[log K_s(r) + s·log r] → ψ(s) + log 2, which at r = 1e-12 holds to far
    below the tolerance: 1.5120482 at s = 2.75 and 2.1992648 at s = 5 (a central
    finite difference of the same expression with ``scipy.special.kve`` agrees to
    1e-8). The library is off by −0.288 and −0.802. Absolute tolerance 1e-6.
    """
    r = 1e-12

    def shifted_log_kv(s):
        return log_kv(s, jnp.asarray(r)) + s * jnp.log(r)

    observed = float(jax.grad(shifted_log_kv)(jnp.asarray(order)))
    expected = scipy.special.digamma(order) + np.log(2.0)
    _require_finite(expected, "ψ(s) + log 2")
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=0,
        atol=1e-6,
        err_msg=f"d/ds[log K_s(1e-12) + s log 1e-12] at s = {order}",
    )


# ---------------------------------------------------------------------------
# Copulas
# ---------------------------------------------------------------------------

# A bivariate correlation matrix with off-diagonal 0.5.
_RHO_HALF = [[1.0, 0.5], [0.5, 1.0]]

# The level of the Kolmogorov-Smirnov tests of this group: 2Φ(−4), the probability
# that a normal statistic falls more than four standard errors from its mean.
_KS_LEVEL = float(2.0 * scipy.stats.norm.sf(4.0))

# One parameter set for each of the ten copulas of the library, at d = 2. Each keeps
# the copula's own sampler where it is correct, so that a test of the joint draws
# sees only what it tests: Frank at θ = 2 (D-4a-4a is at large θ and D-4a-4b at
# θ < 0) and AMH at θ = 0.5 (D-4b-1 is at θ < 0).
_EVERY_COPULA = [
    pytest.param(
        gaussian_copula,
        {"mu": [[0.0], [0.0]], "sigma": _RHO_HALF},
        id="gaussian",
    ),
    pytest.param(
        student_t_copula,
        {"nu": 4.0, "mu": [[0.0], [0.0]], "sigma": _RHO_HALF},
        id="student-t",
    ),
    # The GH and skewed-t copulas reach their margins through cdfs that are
    # integrated numerically, so every case that evaluates the density of either or
    # draws from it is heavy: here, and on these two copulas in D-4a-7a, B7-6 and
    # B7-8. The ten such cases take about 55 s and 4.6 GB in one process, more than
    # the rest of the module's light tests together.
    pytest.param(
        gh_copula,
        {
            "lamb": -0.5,
            "chi": 2.0,
            "psi": 1.5,
            "mu": [[0.0], [0.0]],
            "gamma": [[0.5], [-0.3]],
            "sigma": _RHO_HALF,
        },
        id="gh",
        marks=pytest.mark.heavy,
    ),
    pytest.param(
        skewed_t_copula,
        {
            "nu": 6.0,
            "mu": [[0.0], [0.0]],
            "gamma": [[0.7], [-0.4]],
            "sigma": _RHO_HALF,
        },
        id="skewed-t",
        marks=pytest.mark.heavy,
    ),
    pytest.param(clayton_copula, {"theta": 2.0}, id="clayton"),
    pytest.param(frank_copula, {"theta": 2.0}, id="frank"),
    pytest.param(gumbel_copula, {"theta": 2.0}, id="gumbel"),
    pytest.param(joe_copula, {"theta": 2.0}, id="joe"),
    pytest.param(amh_copula, {"theta": 0.5}, id="amh"),
    pytest.param(independence_copula, {}, id="independence"),
]


@known_defect("D-4a-1b")
@pytest.mark.parametrize(("copula", "copula_params"), _EVERY_COPULA)
def test_d_4a_1b_joint_draws_margins(copula, copula_params):
    """The margins of joint draws, with Student-t margins at return scale.

    D-4a-1b: ``rvs`` maps the copula's uniform draws to the margins through the
    default quantile (``brent=False``, 100 nodes), so the margins inherit the error
    of D-4a-1a away from location 0 and scale 1. The correct behaviour is that every
    margin follows its law, whatever the copula, which is what makes it a copula
    model: here t(ν = 4, μ = 0.0005, σ = 0.01) on both margins, whose 99% quantile
    is 0.0379695 (``scipy.stats.t.ppf``) where the default quantile returns 0.0464.
    Each case draws 2,000 points with key 1 and tests each margin against that law
    with ``scipy.stats.kstest``. The level is 2Φ(−4) = 6.3e-5, the false-alarm
    probability of a four-standard-error tolerance, which bounds D near 0.051 at
    this size. Today D (first margin, second margin) is 0.113, 0.101 for the
    Gaussian copula; 0.090, 0.108 for the Student-t; 0.105, 0.109 for the GH;
    0.095, 0.107 for the skewed-t; 0.101, 0.088 for Clayton; 0.118, 0.086 for Frank;
    0.090, 0.083 for Gumbel; 0.106, 0.099 for Joe; 0.098, 0.091 for AMH; and
    0.113, 0.090 for the independence copula, every p-value below 3e-12. The same
    draws taken with ``brent=True`` give D at most 0.031 and p-values of at least
    0.047 in every case. Each copula's parameters keep its own sampler where it is
    correct, so that only the margins are under test: Frank at θ = 2 (D-4a-4a is at
    large θ and D-4a-4b at θ < 0) and AMH at θ = 0.5 (D-4b-1 is at θ < 0). The
    draws are clipped to [1e-4, 1 − 1e-4] before the margins are applied (D-4a-7b).
    The clip changes only the draws whose copula draw lies beyond it, at most two of
    the 2,000 in any margin here, so it moves the empirical cdf, and D with it, by at
    most 1e-3; the same copula draws mapped by the same quantile without the clip
    give the same D in every case, so the clip does not decide this test.
    """
    marginal = {
        "nu": jnp.asarray(4.0),
        "mu": jnp.asarray(5e-4),
        "sigma": jnp.asarray(0.01),
    }
    params = {
        "copula": {k: jnp.asarray(v) for k, v in copula_params.items()},
        "marginals": ((student_t, marginal), (student_t, marginal)),
    }
    x = np.asarray(copula.rvs(size=2000, params=params, key=jax.random.PRNGKey(1)))
    _require(x.shape == (2000, 2), f"draws of shape {x.shape}")
    law = scipy.stats.t(4.0, loc=5e-4, scale=0.01)
    _require_finite(law.cdf(x), "the t cdf at the draws")
    tests = [scipy.stats.kstest(x[:, j], law.cdf) for j in range(2)]
    statistics = [round(float(t.statistic), 4) for t in tests]
    pvalues = [float(t.pvalue) for t in tests]
    assert min(pvalues) >= _KS_LEVEL, (
        f"{copula.name}: margins of rvs against t(4, 0.0005, 0.01): D {statistics}, "
        f"p-values {pvalues}, level {_KS_LEVEL:.2e}"
    )


def _debye1(x: float) -> float:
    """Return the first Debye function D₁(x) = (1/x)∫₀ˣ t/(eᵗ − 1) dt for x > 0.

    Expanding 1/(eᵗ − 1) = Σₖ e^{−kt} and integrating term by term gives the closed
    form D₁(x) = (1/x)[π²/6 + x·log(1 − e^{−x}) − Li₂(e^{−x})], where the
    dilogarithm is Li₂(z) = ``scipy.special.spence(1 − z)``.

    Parameters
    ----------
    x : float
        A positive argument.

    Returns
    -------
    float
        D₁(x).
    """
    z = -np.expm1(-x)
    return float((np.pi**2 / 6.0 + x * np.log(z) - scipy.special.spence(z)) / x)


def _frank_tau(theta: float) -> float:
    """Return Kendall's τ of the Frank copula at θ ≠ 0.

    For θ > 0, τ(θ) = 1 − (4/θ)(1 − D₁(θ)) (Genest 1987). The Debye function
    satisfies D₁(−x) = D₁(x) + x/2, under which the same formula gives
    τ(−θ) = −τ(θ), so τ is computed from |θ| and given the sign of θ.

    Parameters
    ----------
    theta : float
        The Frank parameter, nonzero.

    Returns
    -------
    float
        Kendall's τ.
    """
    magnitude = abs(theta)
    return float(np.sign(theta) * (1.0 - 4.0 / magnitude * (1.0 - _debye1(magnitude))))


def _frank_theta_from_tau(tau: float) -> float:
    """Return the Frank parameter whose Kendall's τ is ``tau``, exactly.

    τ(θ) is odd and increasing in θ, so |θ| solves τ(|θ|) = |τ|, found by
    ``scipy.optimize.brentq`` to machine precision, and θ takes the sign of τ.

    Parameters
    ----------
    tau : float
        Kendall's τ, nonzero and inside (−1, 1).

    Returns
    -------
    float
        θ with τ(θ) = ``tau``.
    """
    root = scipy.optimize.brentq(
        lambda t: _frank_tau(t) - abs(tau), 1e-6, 1e3, xtol=1e-14, rtol=1e-15
    )
    return float(np.sign(tau) * root)


def _frank_sample(theta: float, size: int, seed: int) -> np.ndarray:
    """Draw from the bivariate Frank copula by conditional inversion, in NumPy.

    With U and W independent and uniform, V solves ∂C(U, V)/∂U = W, which for the
    Frank copula gives V = −(1/θ)·log(1 + W(e^{−θ} − 1)/(W + (1 − W)e^{−θU})) for
    every θ ≠ 0. It is evaluated in the equivalent form
    −(1/θ)·[log((1 − W)e^{−θU} + We^{−θ}) − log(W + (1 − W)e^{−θU})], each logarithm
    of a sum through ``numpy.logaddexp``, because at large θ the sum
    1 + W(e^{−θ} − 1)/(W + (1 − W)e^{−θU}) cancels: at θ = 40 the direct form
    returns draws that are not finite.

    Parameters
    ----------
    theta : float
        The Frank parameter, nonzero.
    size : int
        The number of pairs.
    seed : int
        The seed of ``numpy.random.default_rng``.

    Returns
    -------
    numpy.ndarray
        The pairs (U, V), of shape ``(size, 2)``.
    """
    rng = np.random.default_rng(seed)
    u = rng.uniform(size=size)
    w = rng.uniform(size=size)
    log_w = np.log(w)
    log_rest = np.log1p(-w) - theta * u
    top = np.logaddexp(log_rest, log_w - theta)
    bottom = np.logaddexp(log_w, log_rest)
    v = -(top - bottom) / theta
    return np.column_stack([u, v])


def _frank_fit_against_inversion(theta: float) -> tuple[float, float, float]:
    """Fit the Frank copula to a sample and invert the sample's Kendall's τ exactly.

    The sample is 3,000 pairs of :func:`_frank_sample` with seed 21. Kendall's τ is
    taken from ``scipy.stats.kendalltau``, which computes τ-b; on a sample without
    ties that equals the τ-a the library computes.

    Parameters
    ----------
    theta : float
        The Frank parameter the sample is drawn from.

    Returns
    -------
    tuple of float
        The sample τ, the exact inversion of it, and the fitted θ.
    """
    u = _frank_sample(theta, 3000, 21)
    _require(
        all(np.unique(u[:, j]).size == 3000 for j in range(2)), "the sample has ties"
    )
    tau = float(scipy.stats.kendalltau(u[:, 0], u[:, 1]).statistic)
    _require(tau * theta > 0, f"sample τ {tau!r} differs in sign from θ {theta!r}")
    expected = _frank_theta_from_tau(tau)
    _require_finite(expected, "the exact inversion of the sample τ")
    observed = float(frank_copula.fit_copula(jnp.asarray(u))["copula"]["theta"])
    return tau, expected, observed


@known_defect("D-4a-3a")
@pytest.mark.heavy
@pytest.mark.parametrize("theta", [0.5, 5.0], ids=["theta0.5", "theta5"])
def test_d_4a_3a_frank_fit_positive_dependence(theta):
    """The Frank fit of positively dependent samples, against the exact inversion.

    D-4a-3a: ``frank_copula.fit_copula`` inverts the sample Kendall's τ through
    τ(θ) = 1 − (4/θ)(1 − D₁(θ)), but its series for the Debye function D₁ stops
    after 50 terms. The correct value is the exact inversion of the sample τ: the θ
    with τ(θ) equal to it, with D₁ from its closed form (see :func:`_debye1`). The
    samples are 3,000 pairs drawn by conditional inversion in NumPy, seed 21, from
    the Frank copula at θ = 0.5 (sample τ 0.070861, exact inversion 0.640356, the
    library 1.172244) and at θ = 5 (sample τ 0.470184, exact inversion 5.219082,
    the library 5.266598). Relative tolerance 1e-5: the inversion is the root of a
    smooth increasing function, which a root finder resolves far below that, and
    the library is 0.83 and 9.1e-3 off in relative terms today.
    """
    tau, expected, observed = _frank_fit_against_inversion(theta)
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=1e-5,
        err_msg=f"Frank fit of a sample from θ = {theta}, sample τ {tau:.6f}",
    )


@known_defect("D-4a-3b")
@pytest.mark.heavy
@pytest.mark.parametrize("theta", [-2.0, -5.0], ids=["theta-2", "theta-5"])
def test_d_4a_3b_frank_fit_negative_dependence(theta):
    """The Frank fit of negatively dependent samples, against the exact inversion.

    D-4a-3b: for a negative sample Kendall's τ, ``frank_copula.fit_copula`` solves
    τ(θ) = τ̂ on [−100, −0.1] with D₁(|θ|) in place of D₁(θ). Without the reflection
    D₁(−x) = D₁(x) + x/2 the equation has no root there, and the fit returns −100.
    The correct value is the exact inversion of the sample τ, as in D-4a-3a, which
    is negative: τ is odd in θ. The samples are 3,000 pairs drawn by conditional
    inversion in NumPy, seed 21, from the Frank copula at θ = −2 (sample τ
    −0.201290, exact inversion −1.873712) and at θ = −5 (sample τ −0.452089, exact
    inversion −4.926978); the library returns −100 for both. Relative tolerance
    1e-5, as in D-4a-3a.
    """
    tau, expected, observed = _frank_fit_against_inversion(theta)
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=1e-5,
        err_msg=f"Frank fit of a sample from θ = {theta}, sample τ {tau:.6f}",
    )


def _kendall_se_bound(tau: float, n: int) -> float:
    """Return an upper bound on the standard error of the sample Kendall's τ.

    The sample τ-a of continuous data is a U-statistic of degree m = 2 whose kernel,
    the sign of (X₁ − X₂)(Y₁ − Y₂), has variance ζ₂ = 1 − τ². Its variance is
    [4(n − 2)ζ₁ + 2ζ₂]/(n(n − 1)), where ζ₁ is the variance of the kernel's
    conditional mean given one observation, and ζ₁ ≤ ζ₂/2 (Hoeffding 1948), so the
    variance is at most 2ζ₂/n = 2(1 − τ²)/n whatever the law: the bound
    Var(Uₙ) ≤ (m/n)·ζ_m of a U-statistic of degree m (Serfling 1980, section
    5.2.1).

    Parameters
    ----------
    tau : float
        The population Kendall's τ.
    n : int
        The sample size.

    Returns
    -------
    float
        √(2(1 − τ²)/n).
    """
    return float(np.sqrt(2.0 * (1.0 - tau**2) / n))


def _frank_draws_statistics(
    theta: float,
) -> tuple[float, float, float, list[float], list[float]]:
    """Return what D-4a-4a and D-4a-4b test of 5,000 draws of the Frank copula.

    The draws are ``frank_copula.copula_rvs`` with key 0. Their sample Kendall's τ
    comes from ``scipy.stats.kendalltau`` and τ(θ) from :func:`_frank_tau`; the
    tolerance on τ is four times :func:`_kendall_se_bound` at τ(θ); and each margin
    is tested against the uniform law by ``scipy.stats.kstest``.

    Parameters
    ----------
    theta : float
        The Frank parameter.

    Returns
    -------
    tuple
        The sample τ, τ(θ), the tolerance, the Kolmogorov-Smirnov D of the two
        margins (to four digits) and their two p-values.
    """
    u = frank_copula.copula_rvs(
        size=5000,
        params={"copula": {"theta": jnp.asarray(theta)}},
        key=jax.random.PRNGKey(0),
        dim=2,
    )
    u = np.asarray(u)
    _require(u.shape == (5000, 2), f"draws of shape {u.shape}")
    _require_finite(u, "the Frank draws")
    expected = _frank_tau(theta)
    _require_finite(expected, "Kendall's τ of the Frank copula")
    observed = float(scipy.stats.kendalltau(u[:, 0], u[:, 1]).statistic)
    tolerance = 4.0 * _kendall_se_bound(expected, u.shape[0])
    tests = [scipy.stats.kstest(u[:, j], "uniform") for j in range(2)]
    statistics = [round(float(t.statistic), 4) for t in tests]
    pvalues = [float(t.pvalue) for t in tests]
    return observed, expected, tolerance, statistics, pvalues


@known_defect("D-4a-4a")
@pytest.mark.parametrize("theta", [10.0, 40.0], ids=["theta10", "theta40"])
def test_d_4a_4a_frank_draws_large_theta(theta):
    """The draws of the Frank copula at large θ: their Kendall's τ and margins.

    D-4a-4a: ``frank_copula.copula_rvs`` (the Marshall-Olkin algorithm) sets each
    coordinate to ψ(E/V), with ψ the inverse of the generator φ, E standard
    exponential and V the frailty, which it draws from the logarithmic law with
    p = 1 − e^{−θ}, cut after 500 terms and renormalised. A coordinate then has the
    cdf E[exp(−φ(u)V)], which is u only when V has the uncut law: at θ = 10 and 40
    the cut leaves out 32% and 83% of that law's mass, and the cdf comes as far as
    0.265 and 0.776 from u. The draws are also less dependent than the copula. The
    correct draws are those of the Frank copula: uniform margins and Kendall's τ
    equal to τ(θ) = 1 − (4/θ)(1 − D₁(θ)) (Genest 1987), with D₁ from its closed
    form, 0.665777 at θ = 10 and 0.904112 at θ = 40. Each case draws 5,000 pairs
    with key 0 (:func:`_frank_draws_statistics`) and asks for both: the sample τ
    within four times the bound on its standard error of :func:`_kendall_se_bound`,
    0.0597 at θ = 10 and 0.0342 at θ = 40, of τ(θ), and each margin uniform by
    ``scipy.stats.kstest`` at the level 2Φ(−4) = 6.3e-5. The tolerance on τ is 14
    and 29 times the standard error of the sample τ at this size, 0.0044 and
    0.0012: the square root of the variance [4(n − 2)ζ₁ + 2ζ₂]/(n(n − 1)) that
    :func:`_kendall_se_bound` states, at n = 5,000, with ζ₂ = 1 − τ(θ)² and
    ζ₁ = Var(4C(U, V) − 2U − 2V), C the copula's cdf. ζ₁ is the sample variance of
    4C(U, V) − 2U − 2V over 4,000,000 draws (U, V) of :func:`_frank_sample` with
    seed 0, with C evaluated in a form without cancellation. Today the sample τ is
    0.5290 at θ = 10 and 0.5292 at θ = 40, 0.137 and 0.375 from τ(θ), and the
    Kolmogorov-Smirnov D of the two margins is 0.258 and 0.259 at θ = 10 and 0.775
    and 0.774 at θ = 40, where no draw is above 0.33, every p-value below 1e-290.
    Draws of :func:`_frank_sample` with seed 0 pass at both θ: sample τ 0.6642 and
    0.9038, p-values of 0.72 or more.
    """
    tau, expected, tolerance, statistics, pvalues = _frank_draws_statistics(theta)
    assert abs(tau - expected) <= tolerance and min(pvalues) >= _KS_LEVEL, (
        f"Frank draws at θ = {theta}: sample τ {tau:.4f}, τ(θ) {expected:.6f}, "
        f"tolerance {tolerance:.4f}; uniform margins: Kolmogorov-Smirnov D "
        f"{statistics}, p-values {pvalues}, level {_KS_LEVEL:.2e}"
    )


@known_defect("D-4a-4b")
@pytest.mark.parametrize("theta", [-1.0, -5.0], ids=["theta-1", "theta-5"])
def test_d_4a_4b_frank_draws_negative_theta(theta):
    """The draws of the Frank copula at negative θ: their Kendall's τ and margins.

    D-4a-4b: ``frank_copula.copula_rvs`` sets each coordinate to ψ(E/V), with ψ the
    inverse of the generator φ at θ and E standard exponential, but builds the
    frailty V from |θ|: it draws V from the logarithmic law with p = 1 − e^{−|θ|}.
    A coordinate then has the cdf E[exp(−φ(u)V)], which comes as far as 0.240 and
    0.725 from u at θ = −1 and −5, and a negative θ produces positive dependence.
    The correct draws are those of the Frank copula: uniform margins and Kendall's
    τ equal to τ(θ), which is negative for θ < 0: τ(θ) = −τ(|θ|), −0.110019 at
    θ = −1 and −0.456701 at θ = −5 (see :func:`_frank_tau`). Each case draws 5,000
    pairs with key 0 (:func:`_frank_draws_statistics`) and asks for both, as in
    D-4a-4a. The tolerance on τ is 0.0795 at θ = −1 and 0.0712 at θ = −5, 8.6 and
    10.2 times the standard error of the sample τ at this size, 0.0093 and 0.0070,
    computed as in D-4a-4a. At θ = −1 the tolerance is below |τ(θ)|, so independent
    draws fail as well.
    Today the sample τ is +0.1044 at θ = −1 and +0.4645 at θ = −5, 0.214 and 0.921
    from τ(θ), and the Kolmogorov-Smirnov D of the two margins is 0.241 and 0.239 at
    θ = −1 and 0.725 and 0.729 at θ = −5, every p-value below 1e-250. Draws of
    :func:`_frank_sample` with seed 0 pass at both θ: sample τ −0.1212 and −0.4659,
    p-values of 0.55 or more.
    """
    tau, expected, tolerance, statistics, pvalues = _frank_draws_statistics(theta)
    assert abs(tau - expected) <= tolerance and min(pvalues) >= _KS_LEVEL, (
        f"Frank draws at θ = {theta}: sample τ {tau:.4f}, τ(θ) {expected:.6f}, "
        f"tolerance {tolerance:.4f}; uniform margins: Kolmogorov-Smirnov D "
        f"{statistics}, p-values {pvalues}, level {_KS_LEVEL:.2e}"
    )


# The correlation matrix of the three-dimensional Student-t copula samples.
_RHO_THREE = [[1.0, 0.5, 0.2], [0.5, 1.0, 0.3], [0.2, 0.3, 1.0]]


def _t_copula_pseudo_observations(
    nu: float, correlation: list, size: int, key: int
) -> np.ndarray:
    """Draw a Student-t copula sample and return its pseudo-observations.

    The draws are ``student_t_copula.copula_rvs`` with ``jax.random.PRNGKey(key)``;
    the pseudo-observations are their ranks divided by ``size + 1``, column by
    column.

    Parameters
    ----------
    nu : float
        The degrees of freedom.
    correlation : list
        The correlation matrix, as nested lists.
    size : int
        The number of draws.
    key : int
        The seed of the key.

    Returns
    -------
    numpy.ndarray
        The pseudo-observations, of shape ``(size, d)``.
    """
    d = len(correlation)
    params = {
        "copula": {
            "nu": jnp.asarray(nu),
            "mu": jnp.zeros((d, 1)),
            "sigma": jnp.asarray(correlation),
        }
    }
    draws = student_t_copula.copula_rvs(
        size=size, params=params, key=jax.random.PRNGKey(key)
    )
    draws = np.asarray(draws)
    _require(draws.shape == (size, d), f"draws of shape {draws.shape}")
    ranks = [scipy.stats.rankdata(draws[:, j]) for j in range(d)]
    return np.column_stack(ranks) / (size + 1.0)


def _kendall_correlation(u: np.ndarray) -> np.ndarray:
    """Return the correlation matrix sin(πτ/2) of the pairwise sample Kendall's τ.

    Parameters
    ----------
    u : numpy.ndarray
        A sample of shape ``(n, d)``.

    Returns
    -------
    numpy.ndarray
        The ``(d, d)`` matrix, with τ from ``scipy.stats.kendalltau``.
    """
    d = u.shape[1]
    correlation = np.eye(d)
    for i, j in combinations(range(d), 2):
        tau = scipy.stats.kendalltau(u[:, i], u[:, j]).statistic
        correlation[i, j] = correlation[j, i] = np.sin(0.5 * np.pi * tau)
    return correlation


def _t_copula_loglik(nu: float, u: np.ndarray, correlation: np.ndarray) -> float:
    """Return the Student-t copula log-likelihood of a sample, from SciPy.

    The copula log-density is log f_ν,P(x) − Σⱼ log t_ν(xⱼ) at xⱼ = t_ν⁻¹(uⱼ), with
    the multivariate density from ``scipy.stats.multivariate_t`` and the univariate
    quantile and density from ``scipy.stats.t``.

    Parameters
    ----------
    nu : float
        The degrees of freedom.
    u : numpy.ndarray
        The sample, of shape ``(n, d)``, inside the open unit cube.
    correlation : numpy.ndarray
        The correlation matrix P.

    Returns
    -------
    float
        The sum of the copula log-density over the sample.
    """
    x = scipy.stats.t.ppf(u, nu)
    joint = scipy.stats.multivariate_t(
        loc=np.zeros(u.shape[1]), shape=correlation, df=nu
    ).logpdf(x)
    return float(np.sum(joint - scipy.stats.t.logpdf(x, nu).sum(axis=1)))


def _t_copula_profile_maximum(
    u: np.ndarray, correlation: np.ndarray
) -> tuple[float, float]:
    """Return the maximiser and the maximum of the Student-t copula profile in ν.

    The log-likelihood is :func:`_t_copula_loglik` at the given correlation. It is
    evaluated on 60 values of ν spaced evenly in log from 1.5 to 200, and the best
    of them is refined between its two neighbours by
    ``scipy.optimize.minimize_scalar`` (bounded, ``xatol`` 1e-7).

    Parameters
    ----------
    u : numpy.ndarray
        The sample, of shape ``(n, d)``.
    correlation : numpy.ndarray
        The correlation matrix P, held fixed.

    Returns
    -------
    tuple of float
        The maximising ν and the maximum log-likelihood.
    """
    grid = np.geomspace(1.5, 200.0, 60)
    values = [_t_copula_loglik(nu, u, correlation) for nu in grid]
    best = int(np.argmax(values))
    _require(0 < best < grid.size - 1, f"the maximum is at the end ν = {grid[best]}")
    result = scipy.optimize.minimize_scalar(
        lambda nu: -_t_copula_loglik(nu, u, correlation),
        bounds=(grid[best - 1], grid[best + 1]),
        method="bounded",
        options={"xatol": 1e-7},
    )
    return float(result.x), -float(result.fun)


def _t_copula_fit_and_profile(
    nu: float, correlation: list, size: int, key: int
) -> tuple[np.ndarray, float, np.ndarray, float, float]:
    """Fit the Student-t copula to a sample and maximise its profile in ν, by SciPy.

    The sample is :func:`_t_copula_pseudo_observations`. The profile is taken at the
    correlation matrix the fit returns, and that matrix is first tied to the Kendall
    inversion of the sample computed with SciPy (:func:`_kendall_correlation`): the
    two must agree to 0.05. The Kendall inversion the fit uses today is within
    1e-15 of it, and the joint maximum likelihood estimate of P within 0.0004 and
    0.0030 on the two samples of D-4a-5b and 0.0104 on that of D-4a-5c: the largest
    absolute difference of an entry, with the joint maximum of
    :func:`_t_copula_loglik` over ν and the correlations found by Nelder-Mead
    (SciPy).

    Parameters
    ----------
    nu : float
        The degrees of freedom the sample is drawn from.
    correlation : list
        The correlation matrix the sample is drawn from.
    size : int
        The number of draws.
    key : int
        The seed of the key.

    Returns
    -------
    tuple
        The sample, the fitted ν, the fitted P, and the maximising ν and maximum of
        the profile log-likelihood at the fitted P.
    """
    u = _t_copula_pseudo_observations(nu, correlation, size, key)
    fitted = student_t_copula.fit_copula(jnp.asarray(u))["copula"]
    nu_hat = float(fitted["nu"])
    p_hat = np.asarray(fitted["sigma"], dtype=float)
    gap = float(np.max(np.abs(p_hat - _kendall_correlation(u))))
    _require(gap <= 0.05, f"the fitted P is {gap!r} from the Kendall inversion")
    nu_star, maximum = _t_copula_profile_maximum(u, p_hat)
    _require_finite(np.array([nu_star, maximum]), "the profile maximum")
    return u, nu_hat, p_hat, nu_star, maximum


@known_defect("D-4a-5b")
@pytest.mark.heavy
@pytest.mark.parametrize(
    ("nu", "correlation", "size", "key"),
    [
        pytest.param(4.0, _RHO_HALF, 2000, 2, id="d2-nu4"),
        pytest.param(8.0, _RHO_THREE, 1500, 2, id="d3-nu8"),
    ],
)
def test_d_4a_5b_t_copula_fitted_nu(nu, correlation, size, key):
    """The fitted ν of the Student-t copula, against the maximiser of its likelihood.

    D-4a-5b: the default fit (``fc_mle``) holds P at the Kendall inversion and
    optimises ν from a moment start with a gradient of the wrong sign (A3-2), so ν
    stays at its start. The correct value is the maximiser over ν of the exact
    copula log-likelihood at the fitted P, from SciPy (see
    :func:`_t_copula_profile_maximum`). The samples are ranks of
    ``student_t_copula.copula_rvs`` draws: 2,000 bivariate draws with ν = 4 and
    off-diagonal 0.5, key 2, where the maximiser is ν = 3.7711 and the fit returns
    its start 3.4161, 0.506 below the maximum; and 1,500 three-dimensional draws
    with ν = 8 and off-diagonals (0.5, 0.2, 0.3), key 2, where the maximiser is
    6.6292 and the fit returns its start 6.0199, 0.321 below. Relative tolerance
    1e-2: the library's own log-likelihood, with its interpolated quantile, peaks
    within 1.5e-3 of the SciPy maximiser on both samples, and the fit is 9.4% and
    9.2% off today.
    """
    _, nu_hat, _, nu_star, _ = _t_copula_fit_and_profile(nu, correlation, size, key)
    np.testing.assert_allclose(
        nu_hat,
        nu_star,
        rtol=1e-2,
        err_msg=f"fitted ν of the Student-t copula, sample of ν = {nu}, key {key}",
    )


@known_defect("D-4a-5c")
@pytest.mark.heavy
def test_d_4a_5c_t_copula_nu_box():
    """The Student-t copula fit on data whose likelihood peaks above ν = 10.

    D-4a-5c: the fit confines ν to raw values in [−10, 10] with
    ν = softplus(raw) + 1e-6, so no iterate passes ν = 10.000046, while its start
    is clipped to [2.5, 200] only. The correct behaviour is that the reachable ν
    includes the maximum: on data with true ν = 15, the fit's log-likelihood is
    within 0.01 of the maximum of the profile in ν at the fitted P, both from SciPy
    (see :func:`_t_copula_profile_maximum`). The sample is the ranks of 1,500
    three-dimensional ``student_t_copula.copula_rvs`` draws with ν = 15 and
    off-diagonals (0.5, 0.2, 0.3), key 3. The profile peaks at ν = 14.6586 with
    log-likelihood 293.7564. The fit returns its start, ν = 10.9381, 0.8476 below:
    the start lies above the box's edge, every later iterate is projected into the
    box, where the log-likelihood is lower (1.5684 below at the edge,
    ν = 10.000046), and the solver returns its best iterate. This holds whatever
    the gradient: at the start the library's ν-gradient has the right sign, and
    with a central difference in its place the fit still returns its start. With
    the box widened to [−10, 30], the library's gradient, whose sign is wrong
    between ν = 11.505 and the maximum (A3-2), stops the fit there, 0.5547 below;
    with the box widened and the gradient corrected, the fit's default 200 steps of
    rate 0.01 end at ν = 12.561, 0.2085 below, and 2,000 steps reach the maximum.
    The test therefore passes only once the box and the gradient are both corrected
    and the fit takes the steps it needs. Tolerance 0.01: the profile is flat at its
    maximum, and the library's own log-likelihood, with its interpolated quantile,
    peaks at ν = 14.679, whose SciPy log-likelihood is within 1e-4 of the maximum.
    """
    u, nu_hat, p_hat, nu_star, maximum = _t_copula_fit_and_profile(
        15.0, _RHO_THREE, 1500, 3
    )
    loglik = _t_copula_loglik(nu_hat, u, p_hat)
    assert loglik >= maximum - 0.01, (
        f"Student-t copula fit: ν {nu_hat:.6f} with log-likelihood {loglik:.4f}, "
        f"{loglik - maximum:+.4f} from the maximum {maximum:.4f} at ν {nu_star:.4f}"
    )


def _skewed_t_copula_sample(
    nu: float, gamma: list, rho: float, size: int, seed: int
) -> np.ndarray:
    """Draw pseudo-observations of the bivariate skewed-t copula, in NumPy.

    X = γW + √W·Z, with W ~ InvGamma(ν/2, ν/2) and Z ~ N(0, P), P the correlation
    matrix with off-diagonal ρ, is the skewed-t law of McNeil, Frey and Embrechts
    (2005) with location 0, and its copula is the skewed-t copula with parameters
    (ν, γ, P). The pseudo-observations are the ranks of X divided by ``size + 1``,
    column by column.

    Parameters
    ----------
    nu : float
        The degrees of freedom.
    gamma : list
        The two skewness parameters.
    rho : float
        The off-diagonal of P.
    size : int
        The number of draws.
    seed : int
        The seed of ``numpy.random.default_rng``.

    Returns
    -------
    numpy.ndarray
        The pseudo-observations, of shape ``(size, 2)``.
    """
    rng = np.random.default_rng(seed)
    w = 1.0 / rng.gamma(shape=0.5 * nu, scale=2.0 / nu, size=size)
    chol = np.linalg.cholesky(np.array([[1.0, rho], [rho, 1.0]]))
    z = rng.standard_normal((size, 2)) @ chol.T
    x = np.asarray(gamma) * w[:, None] + np.sqrt(w)[:, None] * z
    ranks = [scipy.stats.rankdata(x[:, j]) for j in range(2)]
    return np.column_stack(ranks) / (size + 1.0)


#: Body of the snippet of D-4a-6a: the default skewed-t copula fit of the sample that
#: ``SAMPLE`` draws with the generating correlation ``RHO``, with the fitted
#: correlation in ``result``.
_SKEWED_T_COPULA_FIT_BODY = """\
import jax.numpy as jnp
import numpy as np

u = SAMPLE(6.0, [0.7, -0.4], RHO, 1500, 2026)
fitted = skewed_t_copula.fit_copula(jnp.asarray(u))["copula"]
result = {"rho": float(np.asarray(fitted["sigma"])[0, 1])}
"""


def _skewed_t_copula_fit_snippet(rho: float) -> str:
    """Return the source of the snippet of D-4a-6a for ``run_isolated``.

    The snippet draws the test's sample with :func:`_skewed_t_copula_sample` at the
    generating correlation ``rho``, fits it with ``skewed_t_copula.fit_copula`` and
    its defaults, and assigns the fitted correlation to ``result``
    (``_SKEWED_T_COPULA_FIT_BODY``). The helper's module and name are taken from the
    function object, so that renaming the helper without this reference leaves an
    undefined name here, and moving it needs no edit.

    Parameters
    ----------
    rho : float
        The correlation the sample is drawn from.

    Returns
    -------
    str
        The source of the snippet, to run with ``x64=True``.
    """
    imports = (
        "from copulax.copulas import skewed_t_copula\n"
        f"from {_skewed_t_copula_sample.__module__} import "
        f"{_skewed_t_copula_sample.__name__} as SAMPLE\n"
        f"RHO = {float(rho)!r}\n"
    )
    return _snippet(imports, _SKEWED_T_COPULA_FIT_BODY, enable_x64_after_import=False)


@known_defect("D-4a-6a")
@pytest.mark.heavy
@pytest.mark.slow
def test_d_4a_6a_skewed_t_copula_correlation():
    """The correlation the default skewed-t copula fit returns on a skewed sample.

    D-4a-6a: the default fit (``fc_mle``) sets P to the Kendall inversion
    sin(πτ/2) and never estimates it, and under skewness that inversion is
    biased: at ν = 6, γ = (0.7, −0.4) and ρ = 0.5 the copula's Kendall's τ is
    about 0.198, which inverts to 0.306 (a NumPy simulation of 400,000 draws). The
    GH copula's default fit takes P by the same code (``GHCopula._fit_copula_fc_mle``,
    ``_mv_copulas.py:1336-1352``, through the shared ``_optimize_copula_params`` at
    ``:966``, which returns the stage-one matrix unchanged) and is not asserted
    here. The
    correct behaviour is a consistent estimate of P: the fitted ρ is within 0.14 of
    the ρ the sample is drawn from, four times the estimate's standard error at
    this size; that ρ is 0.5. The sample is 1,500 draws of
    :func:`_skewed_t_copula_sample` with those parameters and seed 2026, on which
    the fit returns ρ = 0.3254, the sample's Kendall inversion, 0.175 from 0.5. The
    joint maximum of the library's own copula log-likelihood over (ν, γ, ρ),
    found by Nelder-Mead, is at ρ = 0.5432 (ν = 5.99, γ = (0.777, −0.402)), so a
    fit that reaches the maximum passes. With ν and γ held there, the
    log-likelihood is 170.1863 at ρ = 0.5432, 169.8000 at 0.5232, 169.7733 at
    0.5632 and 136.6053 at 0.3254; at the generating parameters it is 169.0877. The
    estimate is a statistic of one fixed sample and does not change from run to
    run; its standard error at this size is about 0.035 (0.06 to 0.08 at 400
    draws). The sample has 1,500 draws because the default fit's memory grows by
    about 1.4 GB for every 400 draws: run to its end at this size, the fit peaks at
    6.2 GB, and by that growth it would need about 7.9 GB at 2,000. It also costs
    about 10,300 CPU-seconds, 20 minutes on the eight to nine cores it used. The
    test does not pay that. ``fit_copula`` returns about 6 s after it is called,
    before its optimisation of ν and γ has finished, and P, set before that
    optimisation starts, can be read at once. In the test process the optimisation
    would then go on behind the tests that follow, since dropping the result does
    not stop it, so the fit runs in an interpreter of its own
    (:func:`_skewed_t_copula_fit_snippet` through ``run_isolated``), which ends once
    ρ has been read, after about 7 s and at about 4 GB. If it does not end,
    ``run_isolated`` stops it after its default limit of ten minutes, which fails
    the test. The times and memory of this paragraph were measured in December
    2026 on one machine, an Apple-silicon Mac with 48 GB; another machine gives
    other figures, and only the ten-minute limit is part of the test. The
    interpreter of its own is needed only while P does not depend on the
    optimisation: a fit that estimates P has to finish before P can be read,
    and the limit then has to cover that fit.
    """
    truth = 0.5
    result = run_isolated(_skewed_t_copula_fit_snippet(truth), x64=True)
    rho = float(result["rho"])
    _require_finite(truth, "the generating ρ")
    _require_finite(rho, "the fitted ρ")
    assert abs(rho - truth) <= 0.14, (
        f"default skewed-t copula fit: ρ {rho:.4f}, {rho - truth:+.4f} from the "
        f"generating ρ {truth}"
    )


# Bivariate correlation matrices with off-diagonal 0.9 and 0.6.
_RHO_NINE = [[1.0, 0.9], [0.9, 1.0]]
_RHO_SIX = [[1.0, 0.6], [0.6, 1.0]]


def _mvt_gh_logpdf(
    x: np.ndarray,
    lamb: float,
    chi: float,
    psi: float,
    sigma: np.ndarray,
    gamma: np.ndarray,
) -> np.ndarray:
    """Return the log-density of the multivariate GH law with location 0.

    In the parametrisation of McNeil, Frey and Embrechts (2005, eq. 3.30), which is
    the library's, with Q(x) = x'Σ⁻¹x, g = γ'Σ⁻¹γ and r(x) = √((χ + Q(x))(ψ + g)),
    the density in d dimensions is

        f(x) = c · K_{λ−d/2}(r(x)) · exp(x'Σ⁻¹γ) / r(x)^(d/2 − λ),

        c = (χψ)^(−λ/2) ψ^λ (ψ + g)^(d/2 − λ) / ((2π)^(d/2) |Σ|^(1/2) K_λ(√(χψ))),

    computed here with ``scipy.special.kve``. At d = 1 it is the density of
    :func:`_gh_logpdf`, SciPy's ``genhyperbolic``.

    Parameters
    ----------
    x : numpy.ndarray
        The points, of shape ``(n, d)``.
    lamb, chi, psi : float
        The parameters λ, χ and ψ.
    sigma : numpy.ndarray
        The dispersion matrix Σ, of shape ``(d, d)``.
    gamma : numpy.ndarray
        The skewness vector γ, of length ``d``.

    Returns
    -------
    numpy.ndarray
        The log-density at each point, of length ``n``.
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    d = x.shape[1]
    sigma = np.asarray(sigma, dtype=float)
    gamma = np.asarray(gamma, dtype=float).reshape(d)
    inverse = np.linalg.inv(sigma)
    _, log_det = np.linalg.slogdet(sigma)
    q = np.einsum("ni,ij,nj->n", x, inverse, x)
    g = gamma @ inverse @ gamma
    r = np.sqrt((chi + q) * (psi + g))
    omega = np.sqrt(chi * psi)
    log_c = (
        -0.5 * lamb * np.log(chi * psi)
        + lamb * np.log(psi)
        + (0.5 * d - lamb) * np.log(psi + g)
        - 0.5 * d * np.log(2.0 * np.pi)
        - 0.5 * log_det
        - (np.log(scipy.special.kve(lamb, omega)) - omega)
    )
    log_k = np.log(scipy.special.kve(lamb - 0.5 * d, r)) - r
    return log_c + log_k + x @ inverse @ gamma - (0.5 * d - lamb) * np.log(r)


def _tail_clip_setting(name: str) -> tuple:
    """Return a copula of D-4a-7a with margins of the law it takes its quantiles from.

    With those margins the joint law is the multivariate law the copula is built on,
    whose log-density is known in closed form, and the margins have SciPy quantiles:

    * ``gaussian``: ρ = 0.9 and N(0, 1) margins; the bivariate normal law.
    * ``student-t``: ν = 4, ρ = 0.6 and t(4) margins; the bivariate t law.
    * ``gh``: λ = 0, χ = 1, ψ = 1, γ = 0, ρ = 0.9 and GH margins with those
      parameters, which are SciPy's ``genhyperbolic`` with p = λ = 0,
      a = √(χψ) = 1 and b = γ√χ = 0; the bivariate GH law of
      :func:`_mvt_gh_logpdf`.
    * ``skewed-t``: ν = 4.5, γ = 0, ρ = 0.9 and skewed-t margins with γ = 0. At
      γ = 0 the skewed-t law is the Student-t law, so the margins are t(4.5) and the
      joint law is the bivariate t law with ν = 4.5.

    Parameters
    ----------
    name : str
        The case.

    Returns
    -------
    tuple
        The copula; its parameters, with both margins; the law of the margins, as a
        frozen SciPy distribution; and the joint log-density, a function of points
        of shape ``(n, 2)``.
    """
    corr = np.array(_RHO_SIX if name == "student-t" else _RHO_NINE)
    zeros = np.zeros((2, 1))
    copula: object
    joint: Callable[[np.ndarray], np.ndarray]
    if name == "gaussian":
        copula = gaussian_copula
        copula_params = {"mu": zeros, "sigma": corr}
        marginal = (normal, {"mu": 0.0, "sigma": 1.0})
        margin = scipy.stats.norm()
        joint = scipy.stats.multivariate_normal(mean=np.zeros(2), cov=corr).logpdf
    elif name == "student-t":
        copula = student_t_copula
        copula_params = {"nu": 4.0, "mu": zeros, "sigma": corr}
        marginal = (student_t, {"nu": 4.0, "mu": 0.0, "sigma": 1.0})
        margin = scipy.stats.t(4.0)
        joint = scipy.stats.multivariate_t(np.zeros(2), corr, df=4.0).logpdf
    elif name == "gh":
        copula = gh_copula
        copula_params = {
            "lamb": 0.0,
            "chi": 1.0,
            "psi": 1.0,
            "mu": zeros,
            "gamma": zeros,
            "sigma": corr,
        }
        marginal = (
            gh,
            {
                "lamb": 0.0,
                "chi": 1.0,
                "psi": 1.0,
                "mu": 0.0,
                "sigma": 1.0,
                "gamma": 0.0,
            },
        )
        margin = scipy.stats.genhyperbolic(0.0, 1.0, 0.0)
        joint = partial(
            _mvt_gh_logpdf, lamb=0.0, chi=1.0, psi=1.0, sigma=corr, gamma=np.zeros(2)
        )
    else:
        copula = skewed_t_copula
        copula_params = {"nu": 4.5, "mu": zeros, "gamma": zeros, "sigma": corr}
        marginal = (skewed_t, {"nu": 4.5, "mu": 0.0, "sigma": 1.0, "gamma": 0.0})
        margin = scipy.stats.t(4.5)
        joint = scipy.stats.multivariate_t(np.zeros(2), corr, df=4.5).logpdf
    law = (marginal[0], {k: jnp.asarray(v) for k, v in marginal[1].items()})
    params = {
        "copula": {k: jnp.asarray(v) for k, v in copula_params.items()},
        "marginals": (law, law),
    }
    return copula, params, margin, joint


@known_defect("D-4a-7a")
@pytest.mark.parametrize("function", ["copula_logpdf", "logpdf"])
@pytest.mark.parametrize(
    ("name", "point"),
    [
        pytest.param("gaussian", (1e-6, 0.5), id="gaussian"),
        pytest.param("student-t", (2e-5, 2e-5), id="student-t"),
        pytest.param("gh", (2e-5, 0.5), id="gh", marks=pytest.mark.heavy),
        pytest.param("skewed-t", (2e-5, 0.5), id="skewed-t", marks=pytest.mark.heavy),
    ],
)
def test_d_4a_7a_copula_tail_density(name, point, function):
    """The copula density and the joint density in the tails.

    D-4a-7a: the Gaussian, Student-t, GH and skewed-t copulas clip u to
    [1e-4, 1 − 1e-4] before they take the margins' quantiles, so ``copula_logpdf``,
    the joint ``logpdf`` built on it and every fit that evaluates it see the density
    at the clipped point. The correct values are those of the closed forms. Each case
    (:func:`_tail_clip_setting`) puts on both margins the law the copula takes its
    quantiles from, so the joint law is the bivariate law the copula is built on, and

        log c(u) = log f(x) − log f₁(x₁) − log f₂(x₂),   xᵢ = Fᵢ⁻¹(uᵢ),

    with f the joint density in closed form and Fᵢ⁻¹ and fᵢ from SciPy.
    ``copula_logpdf`` is evaluated at u and ``logpdf`` at x, where it is log f(x).
    Today the library returns the values at the clipped point:

    * Gaussian, u = (1e-6, 0.5): ``copula_logpdf`` −28.6517 where the closed form
      is −47.3328, and ``logpdf`` at x = (−4.7534, 0) −41.7871 for −60.4682.
    * Student-t, u = (2e-5, 2e-5): 7.2354 for 8.8329, and at x = (−19.5951,
      −19.5951) −17.5994 for −16.0019. The status audit of December 2026 reports
      this copula at (1e-7, 1e-7), where the library gives the same 7.2354 for
      14.1223; there the margin's own quantile clips its probability at 1e-5
      (D-4a-14a), so the case is at 2e-5, where only the copula's clip acts.
    * GH, u = (2e-5, 0.5): −10.7688 for −12.7556, and at x = (−8.6735, 0) −22.3228
      for −24.3096.
    * Skewed-t, u = (2e-5, 0.5): −6.0273 for −6.4325, and at x = (−15.8850, 0)
      −19.0974 for −19.5026.

    Each value of today is the closed form at the clipped point, and where the clip
    does not bind (u = 1e-4 and 1e-3) the library agrees with these references to
    1e-14; the tolerance is relative 1e-6. The fits named by the row go through the
    same clip and are not asserted here: the Gaussian copula's fit does not evaluate
    the density, the clip does not bind on rank data of fewer than 9,999 points, and
    the other fits have errors of their own that a test of the fit sees first
    (D-4a-5b, D-4a-6a, B7-7).
    """
    copula, params, margin, joint_logpdf = _tail_clip_setting(name)
    u = np.array([point])
    x = margin.ppf(u)
    _require(
        bool(np.all(np.abs(margin.cdf(x) / u - 1.0) < 1e-10)),
        f"SciPy's quantile of the {name} margin at {point}: {x!r}",
    )
    if function == "copula_logpdf":
        expected = np.atleast_1d(joint_logpdf(x)) - margin.logpdf(x).sum(axis=1)
        observed = copula.copula_logpdf(jnp.asarray(u), params=params)
    else:
        expected = np.atleast_1d(joint_logpdf(x))
        observed = copula.logpdf(jnp.asarray(x), params=params)
    _require_finite(expected, "the closed form")
    np.testing.assert_allclose(
        np.ravel(np.asarray(observed)),
        expected,
        rtol=1e-6,
        err_msg=f"{function} of the {name} copula at u = {point}, x = {x.ravel()}",
    )


@known_defect("D-4a-7b")
@pytest.mark.parametrize(("copula", "copula_params"), _EVERY_COPULA)
def test_d_4a_7b_joint_draws_tails(copula, copula_params):
    """The tails of joint draws.

    D-4a-7b: ``rvs`` clips the copula's draws to [1e-4, 1 − 1e-4] before it applies
    the margins' quantiles, so every margin of the joint draws is cut at its
    quantiles at 1e-4 and 1 − 1e-4, and the draws that would fall beyond lie on the
    cut, as point masses. The correct behaviour is that each margin follows its law
    into the tails. The margins here are N(0, 1), whose quantile is in closed form,
    and each case takes 100,000 draws in 50 calls of 2,000 (keys 0 to 49). The number
    of draws of a margin beyond ±3.719016, its quantiles at 1e-4 and 1 − 1e-4 (SciPy),
    is then binomial with n = 100,000 and p = 2e-4, of mean 20 and standard deviation
    4.47 whatever the copula. The test asks for 3 to 40 such draws in each margin,
    where that binomial falls below 3 with probability 4.5e-7 and above 40 with
    probability 2.5e-5 (``scipy.stats.binom``), and for no value repeated within a
    margin, as a continuous law gives with probability 1. Today no draw of any case lies
    beyond the cut in either margin, and 10 to 28 draws of each margin repeat a value,
    the draws on the cut. The copula's own draws from the same keys, taken through
    SciPy's normal quantile without the clip, have 12 to 30 draws beyond the cut in
    each margin and no repeated value. The calls are of 2,000 draws, the size of
    D-4a-1b's, because a call of the GH or the skewed-t copula holds about 0.3 GB per
    1,000 draws in a program compiled for its size, which the process keeps.
    """
    params = {
        "copula": {k: jnp.asarray(v) for k, v in copula_params.items()},
        "marginals": (
            (normal, {"mu": jnp.asarray(0.0), "sigma": jnp.asarray(1.0)}),
            (normal, {"mu": jnp.asarray(0.0), "sigma": jnp.asarray(1.0)}),
        ),
    }
    x = np.concatenate(
        [
            np.asarray(copula.rvs(size=2000, params=params, key=jax.random.PRNGKey(k)))
            for k in range(50)
        ]
    )
    _require(x.shape == (100_000, 2), f"draws of shape {x.shape}")
    _require_finite(x, "the joint draws")
    cut = float(scipy.stats.norm.isf(1e-4))
    _require_finite(cut, "the quantile at 1 − 1e-4")
    # The draws on the cut lie at the library's own quantile at 1e-4, within 1e-15 of
    # SciPy's; the factor keeps them out of the count of draws beyond it.
    beyond = [int(np.sum(np.abs(x[:, j]) > cut * (1.0 + 1e-9))) for j in range(2)]
    repeated = [int(x.shape[0] - np.unique(x[:, j]).size) for j in range(2)]
    assert all(3 <= b <= 40 for b in beyond) and repeated == [0, 0], (
        f"{copula.name}: draws beyond ±{cut:.6f} per margin {beyond} (expected 3 to "
        f"40 of 100,000), draws on a repeated value per margin {repeated}"
    )


@cache
def _criteria_sample() -> tuple[np.ndarray, dict]:
    """Return the sample of the information-criteria tests and its fitted margins.

    The sample is 200 draws of the bivariate normal law with correlation 0.5
    (``scipy.stats.multivariate_normal``, random state 3). Its two margins are fitted
    by the library's univariate fitter restricted to the normal law, so each has
    two parameters, μ and σ, four in all.

    Returns
    -------
    tuple
        The sample, of shape ``(200, 2)``, and the ``{"marginals": ...}`` dictionary
        of ``fit_marginals``.
    """
    x = scipy.stats.multivariate_normal(np.zeros(2), _RHO_HALF).rvs(200, random_state=3)
    margins = gaussian_copula.fit_marginals(
        jnp.asarray(x), {"distributions": (normal,)}
    )
    laws = [dist.name for dist, _ in margins["marginals"]]
    _require(laws == [normal.name, normal.name], f"fitted margins {laws}")
    return x, margins


def _implied_parameter_counts(
    copula: object, x: np.ndarray, params: dict
) -> tuple[float, float]:
    """Return the number of parameters that ``aic`` and ``bic`` count.

    With ℓ the log-likelihood and n the sample size, AIC = 2k − 2ℓ and
    BIC = k log n − 2ℓ, so the two criteria count k = (AIC + 2ℓ)/2 and
    k = (BIC + 2ℓ)/log n.

    Parameters
    ----------
    copula : object
        The copula.
    x : numpy.ndarray
        The sample, of shape ``(n, d)``.
    params : dict
        The parameters, with the margins.

    Returns
    -------
    tuple of float
        The k of ``aic`` and the k of ``bic``.
    """
    data = jnp.asarray(x)
    loglik = float(copula.loglikelihood(data, params=params))
    _require_finite(loglik, f"the log-likelihood of the {copula.name}")
    aic = float(copula.aic(data, params=params))
    bic = float(copula.bic(data, params=params))
    return (aic + 2.0 * loglik) / 2.0, (bic + 2.0 * loglik) / float(np.log(x.shape[0]))


# The number of free parameters of each copula at d = 2. The GH copula's density is
# unchanged under (χ, ψ, γ) → (χ/k, kψ, √k·γ) (B7-8), so five of its six parameters
# are free: λ, ᾱ = √(χψ), the two of γ and the correlation, the coordinates in which
# the fit runs under the project's decision of 19 December 2026.
_COPULA_PARAMETER_COUNT = {
    gaussian_copula.name: 1,
    student_t_copula.name: 2,
    gh_copula.name: 5,
    skewed_t_copula.name: 4,
    clayton_copula.name: 1,
    frank_copula.name: 1,
    gumbel_copula.name: 1,
    joe_copula.name: 1,
    amh_copula.name: 1,
    independence_copula.name: 0,
}


@known_defect("D-4a-8a")
@pytest.mark.heavy
@pytest.mark.parametrize(("copula", "copula_params"), _EVERY_COPULA[:4])
def test_d_4a_8a_copula_parameter_count(copula, copula_params):
    """Copula parameters in the AIC and BIC of the elliptical and mean-variance copulas.

    D-4a-8a: ``aic`` and ``bic`` of the elliptical copulas, the Gaussian and the
    Student-t, count no copula parameter, so AIC is −2ℓ exactly, and the GH and
    skewed-t copulas, built on their multivariate laws in the same way, do the same.
    The count a criterion uses is k = (AIC + 2ℓ)/2 and k = (BIC + 2ℓ)/log n
    (:func:`_implied_parameter_counts`), and the correct count includes the copula's
    parameters (``_COPULA_PARAMETER_COUNT``): at d = 2 the one correlation for the
    Gaussian copula, with ν for the Student-t, with λ, ᾱ and the two values of γ
    for the GH copula, and with ν and the two values of γ for the skewed-t. With the
    margins' four parameters counted as well the correct k is 4 more (D-4a-8b), so
    the test accepts either count from each criterion: 1 or 5, 2 or 6, 5 or 9, and
    4 or 8. With two normal margins the skewed-t copula's own count equals the
    margins' count, so a library that counted the margins and no copula parameter
    would pass this one case, while the other three cases would still fail. Each
    case gives the copula the parameters of the joint-draw tests and
    the two normal margins of :func:`_criteria_sample`. Today every criterion counts
    0 in every case, to 1e-12, and so do both for the Gaussian copula fitted by
    ``fit`` with two fitted normal margins, the model the status audit of December
    2026 measures.
    """
    x, margins = _criteria_sample()
    params = {
        **margins,
        "copula": {k: jnp.asarray(v) for k, v in copula_params.items()},
    }
    own = _COPULA_PARAMETER_COUNT[copula.name]
    counts = _implied_parameter_counts(copula, x, params)
    assert all(min(abs(k - own), abs(k - own - 4)) < 1e-6 for k in counts), (
        f"{copula.name}: parameters counted by aic and bic {counts[0]:.6f} and "
        f"{counts[1]:.6f}, where the copula's {own} must be counted (k = {own}, or "
        f"{own + 4} with the margins)"
    )


@known_defect("D-4a-8b")
@pytest.mark.heavy
@pytest.mark.parametrize(("copula", "copula_params"), _EVERY_COPULA)
def test_d_4a_8b_marginal_parameter_count(copula, copula_params):
    """The number of marginal parameters in the AIC and BIC of every copula.

    D-4a-8b: ``aic`` and ``bic`` of every copula count no parameter of the margins:
    the elliptical and mean-variance copulas count none at all (D-4a-8a) and the
    Archimedean ones count θ alone. The correct count is the copula's own parameters
    plus those of the margins. Each case gives the copula the parameters of the
    joint-draw tests and the two normal margins of :func:`_criteria_sample`, fitted
    by the library, four parameters, and reads the count of each criterion as
    :func:`_implied_parameter_counts` does. The correct k is 4 more than the
    copula's own count (``_COPULA_PARAMETER_COUNT``): 5 for the Gaussian copula, 6
    for the Student-t, 9 for the GH, 8 for the skewed-t, 5 for each Archimedean
    copula and 4 for the independence copula. Today both criteria count 0 for the
    Gaussian, Student-t, GH, skewed-t and independence copulas and 1 for the
    Archimedean ones, to 1e-12.
    """
    x, margins = _criteria_sample()
    params = {
        **margins,
        "copula": {k: jnp.asarray(v) for k, v in copula_params.items()},
    }
    expected = _COPULA_PARAMETER_COUNT[copula.name] + 4
    counts = _implied_parameter_counts(copula, x, params)
    assert all(abs(k - expected) < 1e-6 for k in counts), (
        f"{copula.name}: parameters counted by aic and bic {counts[0]:.6f} and "
        f"{counts[1]:.6f}, expected {expected} (the copula's {expected - 4} and the "
        "margins' 4)"
    )


@known_defect("D-4a-9")
@pytest.mark.heavy
def test_d_4a_9_gumbel_fit_negative_dependence():
    """The Gumbel copula's fit on negatively dependent data.

    D-4a-9: ``gumbel_copula.fit_copula`` inverts Kendall's τ as θ = 1/(1 − τ) with
    no check of the parameter space θ ≥ 1, so on negatively dependent data it
    returns a finite θ below 1, with no warning. A finite θ below 1 is not a Gumbel
    copula, so the correct result is any θ ≥ 1, the boundary θ = 1 being the member
    nearest to such data, or a value that is not finite, the library's signal of a
    failed fit. The data are 500 draws of the Frank copula at θ = −3, whose τ is
    −0.3072 (:func:`_frank_sample`, seed 21); their sample τ is −0.3121, and the
    fit returns 1/(1 + 0.3121) = 0.7621 today. The status audit of December 2026
    reports θ = 0.76 on 5,000 such draws, and 0.7467 on 2,000 pseudo-observations
    of the bivariate normal law with correlation −0.5.
    """
    u = _frank_sample(-3.0, 500, 21)
    tau = float(scipy.stats.kendalltau(u[:, 0], u[:, 1]).statistic)
    _require(tau < 0.0, f"the sample τ {tau:.4f} of the Frank draws")
    fitted = gumbel_copula.fit_copula(jnp.asarray(u))["copula"]
    theta = _first(fitted["theta"])
    assert not (np.isfinite(theta) and theta < 1.0), (
        f"Gumbel fit on data with sample τ {tau:.4f}: θ {theta:.4f}, outside the "
        "parameter space θ ≥ 1"
    )


@known_defect("D-4b-1")
def test_d_4b_1_amh_draws_negative_theta():
    """The AMH copula's draws at negative θ.

    D-4b-1: for θ < 0, ``amh_copula.copula_rvs`` sets the frailty V to 1, so each
    coordinate is ψ(E) for its own standard exponential E, with
    ψ(t) = (1 − θ)/(eᵗ − θ) the inverse of the generator φ(t) = ln[(1 − θ(1 − t))/t].
    The coordinates are then independent, and each has the cdf u/(1 − θ + θu) in
    place of u. The correct draws are those of the AMH copula: uniform margins and
    Kendall's τ equal to τ(θ) = 1 + 4∫₀¹ φ(t)/φ′(t) dt, the formula for an
    Archimedean copula, which integrates to

        τ(θ) = 1 − 2[θ + (1 − θ)² ln(1 − θ)]/(3θ²),

    −0.134035 at θ = −0.7 (the integral by quadrature agrees to 2e-14). The test
    draws 5,000 pairs with key 0 and asks for both: the sample τ
    (``scipy.stats.kendalltau``) within four times the bound on its standard error of
    :func:`_kendall_se_bound`, 0.0793, of τ(θ), and each margin uniform by
    ``scipy.stats.kstest`` at the level 2Φ(−4) = 6.3e-5. Today the sample τ is
    −0.0019, 0.1321 from τ(θ), and the Kolmogorov-Smirnov D is 0.136 and 0.137 for
    the two margins, with p-values below 1e-80. Draws of the AMH copula at
    θ = −0.7 taken by inverting its conditional cdf ∂C/∂u with SciPy's ``brentq``
    give a sample τ of −0.1450 and p-values of 0.72 and 0.78.
    """
    theta = -0.7
    expected = 1.0 - 2.0 * (theta + (1.0 - theta) ** 2 * np.log1p(-theta)) / (
        3.0 * theta**2
    )
    _require_finite(expected, "τ(θ)")
    params = {"copula": {"theta": jnp.asarray(theta)}}
    u = np.asarray(
        amh_copula.copula_rvs(
            size=5000, params=params, key=jax.random.PRNGKey(0), dim=2
        )
    )
    _require(u.shape == (5000, 2), f"draws of shape {u.shape}")
    _require_finite(u, "the AMH draws")
    tau = float(scipy.stats.kendalltau(u[:, 0], u[:, 1]).statistic)
    tolerance = 4.0 * _kendall_se_bound(expected, u.shape[0])
    tests = [scipy.stats.kstest(u[:, j], "uniform") for j in range(2)]
    statistics = [round(float(t.statistic), 4) for t in tests]
    pvalues = [float(t.pvalue) for t in tests]
    assert abs(tau - expected) <= tolerance and min(pvalues) >= _KS_LEVEL, (
        f"AMH draws at θ = {theta}: sample τ {tau:.4f}, τ(θ) {expected:.6f}, "
        f"tolerance {tolerance:.4f}; uniform margins: Kolmogorov-Smirnov D "
        f"{statistics}, p-values {pvalues}, level {_KS_LEVEL:.2e}"
    )


def _frank_log_bracket(u: np.ndarray, v: np.ndarray, theta: float) -> np.ndarray:
    """Return ln(a + b − ab − c) of the Frank copula, computed without cancellation.

    With a = e^{−θu}, b = e^{−θv} and c = e^{−θ}, the Frank copula (Nelsen 2006,
    section 4.2) and its density, its mixed derivative ∂²C/∂u∂v, are

        C(u, v) = −(1/θ)·[ln(a + b − ab − c) − ln(1 − c)],
        c(u, v) = θ(1 − c)·e^{−θ(u + v)}/(a + b − ab − c)².

    For θ > 0 the bracket equals a(1 − b) + b(1 − e^{−θ(1 − v)}), the sum of two
    terms that are not negative, whose factors 1 − b and 1 − e^{−θ(1 − v)} come
    from ``expm1``; the logarithm of the sum is taken with ``logaddexp``, so no
    digit is lost however large θ is.

    Parameters
    ----------
    u, v : numpy.ndarray
        The coordinates, in (0, 1).
    theta : float
        The Frank parameter, positive.

    Returns
    -------
    numpy.ndarray
        ln(a + b − ab − c) at each pair.
    """
    _require(theta > 0.0, f"θ = {theta}: the form holds for θ > 0")
    return np.logaddexp(
        -theta * u + np.log(-np.expm1(-theta * v)),
        -theta * v + np.log(-np.expm1(-theta * (1.0 - v))),
    )


@known_defect("D-4b-2a")
@pytest.mark.parametrize(
    "theta", [30.0, 36.0, 40.0], ids=["theta30", "theta36", "theta40"]
)
def test_d_4b_2a_frank_cdf_large_theta(theta):
    """The Frank copula's cdf at large θ.

    D-4b-2a: ``frank_copula.copula_cdf`` computes C(u, v) = ψ(φ(u) + φ(v)) with
    the inverse generator ψ(s) = −(1/θ)·ln[1 + e^{−s}(e^{−θ} − 1)]. At large θ and
    u, v near 1 the argument of the logarithm is a difference of two numbers that
    agree to within about e^{−θ·min(u, v)}, so the result loses its digits as θ
    grows: at (0.998, 0.998) it exceeds 1 at θ = 36 and overflows at θ = 40. The
    correct value is the copula's, a probability, computed here in the form
    −(1/θ)·[ln(a + b − ab − c) − ln(1 − c)] of :func:`_frank_log_bracket`, which
    agrees with 60-digit decimal arithmetic to 2.2e-16 at the three points. The
    tolerance is relative 1e-9. Today the library gives 0.996187 at θ = 30, where C
    is 0.996113; 1.001213 at θ = 36, where C is 0.996134; and inf at θ = 40, where C
    is 0.996148. The status audit of December 2026 gave 0.996116 for C at θ = 30;
    the form above gives 0.9961132.
    """
    u = np.array([[0.998, 0.998]])
    log_bracket = _frank_log_bracket(u[:, 0], u[:, 1], theta)
    expected = float((np.log1p(-np.exp(-theta)) - log_bracket[0]) / theta)
    _require_finite(expected, "the closed form")
    params = {"copula": {"theta": jnp.asarray(theta)}}
    observed = _first(frank_copula.copula_cdf(jnp.asarray(u), params=params))
    assert abs(observed / expected - 1.0) <= 1e-9, (
        f"Frank copula_cdf at (0.998, 0.998), θ = {theta}: {observed!r}, where C is "
        f"{expected:.9f}"
    )


@known_defect("D-4b-2b")
def test_d_4b_2b_frank_density_large_theta():
    """The Frank copula's log-density at large θ.

    D-4b-2b: ``frank_copula.copula_logpdf`` takes the density from the generator,
    as ln|ψ″(φ(u) + φ(v))| + ln|φ′(u)| + ln|φ′(v)| with ψ″ by automatic
    differentiation, and at large θ the inverse generator ψ meets the cancellation
    of D-4b-2a. The correct value is the closed form
    ln c(u, v) = ln θ + ln(1 − e^{−θ}) − θ(u + v) − 2·ln(a + b − ab − c), with the
    bracket of :func:`_frank_log_bracket`, which agrees with 60-digit decimal
    arithmetic to 1.9e-14 on the grid; the tolerance is 1e-9 on the log-density,
    which is relative 1e-9 on the density. The case is θ = 40 on the 49 points
    {0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99}², where the closed form lies between
    −35.51 and 3.12. Today 24 of the 49 values are not finite, −inf at 20 points and
    NaN at 4, and 16 of the 25 finite ones are off by more than 1e-9, by up to
    6.0e-4 at (0.2, 0.8). The status audit of December 2026 counts 20 points that
    are not finite and an error of up to 1.2e-3, against the density written as
    θ(1 − e^{−θ})e^{−θ(u+v)}/[(1 − e^{−θ}) − (1 − e^{−θu})(1 − e^{−θv})]²: that form
    itself is not finite at the other 4 points and is off by up to 5.5e-3 at θ = 40.
    """
    theta = 40.0
    grid = [0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99]
    u = np.array([(a, b) for a in grid for b in grid])
    expected = (
        np.log(theta)
        + np.log1p(-np.exp(-theta))
        - theta * (u[:, 0] + u[:, 1])
        - 2.0 * _frank_log_bracket(u[:, 0], u[:, 1], theta)
    )
    _require_finite(expected, "the closed form")
    params = {"copula": {"theta": jnp.asarray(theta)}}
    observed = np.ravel(
        np.asarray(frank_copula.copula_logpdf(jnp.asarray(u), params=params))
    )
    finite = np.isfinite(observed)
    error = np.abs(observed[finite] - expected[finite])
    wrong = int(np.sum(error > 1e-9))
    largest = float(error.max()) if error.size else float("nan")
    assert finite.all() and wrong == 0, (
        f"Frank copula_logpdf at θ = {theta} on the 49-point grid: "
        f"{int(np.sum(~finite))} values not finite "
        f"({int(np.sum(np.isneginf(observed)))} −inf, "
        f"{int(np.sum(np.isnan(observed)))} NaN); {wrong} finite values off by "
        f"more than 1e-9, by up to {largest:.2e}"
    )


@known_defect("A3-2")
def test_a3_2_t_copula_nu_gradient():
    """The ν-gradient of the Student-t copula's log-likelihood.

    A3-2: the derivative of the summed ``student_t_copula.copula_logpdf`` with
    respect to ν leaves out the dependence of the quantiles xⱼ = t_ν⁻¹(uⱼ) on ν,
    the quantile-transport term, and on this sample it has the wrong sign. The
    correct value is the derivative of the copula log-likelihood
    ℓ(ν) = Σᵢ [ln f_ν,P(xᵢ) − Σⱼ ln t_ν(xᵢⱼ)], computed from SciPy
    (:func:`_t_copula_loglik`) as the central difference [ℓ(ν + h) − ℓ(ν − h)]/(2h)
    with h = 1e-4, which agrees with h = 1e-5 to 2e-9. The sample is 50 points
    uniform on [0.01, 0.99]³ (``jax.random.uniform``, key 0), with ν = 5 and the
    correlation matrix ``_RHO_THREE``, on the default quantile path. Today
    ``jax.grad`` gives −0.417493, where ℓ′(5) = +0.872278. The library's value is
    the derivative with the quantiles held fixed, −0.417487 from SciPy (the
    difference is the default quantile's own error), and the term it leaves out is
    +1.289764; with ``brent=True`` the library gives −0.417487. The tolerance is
    relative 1e-3: the default quantile moves ℓ by 3.3e-4 and the central difference
    of the library's own ℓ to 0.872632, 4.1e-4 from SciPy's.
    """
    nu = 5.0
    u = jax.random.uniform(jax.random.PRNGKey(0), (50, 3), minval=0.01, maxval=0.99)
    correlation = np.array(_RHO_THREE)
    sample = np.asarray(u)
    h = 1e-4
    expected = (
        _t_copula_loglik(nu + h, sample, correlation)
        - _t_copula_loglik(nu - h, sample, correlation)
    ) / (2.0 * h)
    _require_finite(expected, "the central difference of the SciPy log-likelihood")

    def loglik(nu_value: jax.Array) -> jax.Array:
        params = {
            "copula": {
                "nu": nu_value,
                "mu": jnp.zeros((3, 1)),
                "sigma": jnp.asarray(correlation),
            }
        }
        return jnp.sum(student_t_copula.copula_logpdf(u, params=params))

    observed = float(jax.grad(loglik)(jnp.asarray(nu)))
    assert abs(observed / expected - 1.0) <= 1e-3, (
        f"ν-gradient of the Student-t copula log-likelihood at ν = {nu}: "
        f"{observed:.6f}, where ℓ′(ν) is {expected:.6f}"
    )


@known_defect("B2-8")
@pytest.mark.heavy
@pytest.mark.parametrize("data", ["t-copula", "clayton"])
def test_b2_8_amh_fit_outside_range(data):
    """The AMH copula's fit on data beyond its range of dependence.

    B2-8: ``amh_copula.fit_copula`` inverts Kendall's τ by Brent's method, on
    [0.01, 0.99] when τ ≥ 0. The AMH copula's τ(θ) = 1 − 2[θ + (1 − θ)² ln(1 − θ)]/(3θ²)
    stays below 1/3 on its parameter space [−1, 1), so on data with a larger sample
    τ the equation has no root, and the fit returns a finite θ above 1, with no
    warning. The correct result is a θ in [−1, 1), or a value that is not finite,
    the library's signal of a failed fit. The cases: the data of the status audit of
    December 2026, 2,000 pseudo-observations of the Student-t copula with ν = 4 and
    correlation 0.5 (:func:`_t_copula_pseudo_observations`, key 2), whose sample τ is
    0.3388 and where the fit returns 1.0090; and 2,000 draws of the Clayton copula at
    θ = 4, whose τ is 2/3 (``clayton_copula.copula_rvs``, key 11), with sample τ
    0.6642, where the fit returns 1.5308. On 500 of the Student-t copula's
    pseudo-observations the sample τ is 0.3108, below 1/3, and the fit returns a θ
    inside the space.
    """
    if data == "t-copula":
        u = _t_copula_pseudo_observations(4.0, _RHO_HALF, 2000, 2)
    else:
        params = {"copula": {"theta": jnp.asarray(4.0)}}
        u = np.asarray(
            clayton_copula.copula_rvs(
                size=2000, params=params, key=jax.random.PRNGKey(11), dim=2
            )
        )
    tau = float(scipy.stats.kendalltau(u[:, 0], u[:, 1]).statistic)
    _require(tau > 1.0 / 3.0, f"the sample τ {tau:.4f}, which the AMH copula reaches")
    fitted = amh_copula.fit_copula(jnp.asarray(u))["copula"]
    theta = _first(fitted["theta"])
    assert not np.isfinite(theta) or -1.0 <= theta < 1.0, (
        f"AMH fit on data with sample τ {tau:.4f}: θ {theta:.4f}, outside the "
        "parameter space [−1, 1)"
    )


def _joe_logpdf(u: np.ndarray, v: np.ndarray, theta: float) -> np.ndarray:
    """Return the log-density of the Joe copula, computed without cancellation.

    With A = (1 − u)^θ, B = (1 − v)^θ and S = A + B − AB, the Joe copula (Nelsen
    2006, section 4.2) is C(u, v) = 1 − S^(1/θ), and its mixed derivative is

        c(u, v) = (1 − u)^(θ−1) (1 − v)^(θ−1) S^(1/θ − 2) (θ − 1 + S).

    Near (0, 0), S = 1 − (1 − A)(1 − B) is within θ²uv of 1, so ln S is taken as
    log1p(−(1 − A)(1 − B)), with 1 − A = −expm1(θ·log1p(−u)) and likewise for B,
    and no digit is lost.

    Parameters
    ----------
    u, v : numpy.ndarray
        The coordinates, in (0, 1).
    theta : float
        The Joe parameter, at least 1.

    Returns
    -------
    numpy.ndarray
        ln c(u, v) at each pair.
    """
    log_s = np.log1p(-np.expm1(theta * np.log1p(-u)) * np.expm1(theta * np.log1p(-v)))
    return (
        (theta - 1.0) * (np.log1p(-u) + np.log1p(-v))
        + (1.0 / theta - 2.0) * log_s
        + np.log(theta - 1.0 + np.exp(log_s))
    )


@known_defect("B2-9")
@pytest.mark.parametrize(
    "point", [(1e-10, 1e-10), (1e-6, 1e-6)], ids=["u1e-10", "u1e-6"]
)
def test_b2_9_joe_density_lower_tail(point):
    """The Joe copula's log-density deep in the lower tail.

    B2-9: ``joe_copula.copula_logpdf`` loses its digits near (0, 0) and returns an
    infinite value at (1e-10, 1e-10). The correct value is the closed form of
    :func:`_joe_logpdf`, which agrees with 80-digit decimal arithmetic at both
    points; it tends to ln 2 at (0, 0) for θ = 2, and the tolerance is 1e-9 on the
    log-density. At θ = 2 the library gives −inf at (1e-10, 1e-10), where the closed
    form is 0.6931471804 (ln 2 − 2.0e-10), and 0.6931518143 at (1e-6, 1e-6), where
    it is 0.6931451806, an error of 6.6e-6. At (1e-3, 1e-3) the library's error is
    4e-12.
    """
    theta = 2.0
    u = np.array([point])
    expected = _joe_logpdf(u[:, 0], u[:, 1], theta)
    _require_finite(expected, "the closed form")
    params = {"copula": {"theta": jnp.asarray(theta)}}
    observed = np.ravel(
        np.asarray(joe_copula.copula_logpdf(jnp.asarray(u), params=params))
    )
    assert np.all(np.abs(observed - expected) <= 1e-9), (
        f"Joe copula_logpdf at θ = {theta}, u = {point}: {float(observed[0])!r}, "
        f"where the closed form is {expected[0]:.10f}"
    )


@known_defect("B2-10")
@pytest.mark.parametrize(
    ("copula", "theta"),
    [
        pytest.param(frank_copula, 5.0, id="frank"),
        pytest.param(amh_copula, 0.5, id="amh"),
    ],
)
def test_b2_10_density_zero_coordinate(copula, theta):
    """The Frank and AMH log-densities where a coordinate is exactly 0.

    B2-10: ``copula_logpdf`` of the Frank and the AMH copula returns NaN when a
    coordinate is exactly 0, where both densities are finite. The correct values
    come from setting u = 0 in the densities. For the Frank copula,
    c(u, v) = θ(1 − e^{−θ})e^{−θ(u+v)}/(e^{−θu} + e^{−θv} − e^{−θ(u+v)} − e^{−θ})²
    (:func:`_frank_log_bracket`), and at u = 0 the bracket is 1 − e^{−θ}, so
    c(0, v) = θe^{−θv}/(1 − e^{−θ}). For the AMH copula, C(u, v) = uv/D with
    D = 1 − θ(1 − u)(1 − v); its mixed derivative is
    c(u, v) = [(1 − θ + 2θv)D − 2θ(1 − u)v(1 − θ(1 − v))]/D³, and at u = 0, where
    D = 1 − θ(1 − v), the numerator is (1 − θ)D, so c(0, v) = (1 − θ)/[1 − θ(1 − v)]².
    Both copulas are symmetric, so c(v, 0) = c(0, v). The rows are (0, 0.5),
    (0.5, 0) and (0, 0), at θ = 5 for the Frank copula, where ln c is −0.883801,
    −0.883801 and 1.616199, and at θ = 0.5 for the AMH copula, where it is
    −0.117783, −0.117783 and ln 2 = 0.693147. Today the library returns NaN at all
    six, and at u = 1e-12 in place of 0 it agrees with the full densities to 1e-14.
    The tolerance is 1e-9 on the log-density.
    """
    u = np.array([[0.0, 0.5], [0.5, 0.0], [0.0, 0.0]])
    other = u.max(axis=1)
    if copula is frank_copula:
        expected = np.log(theta) - theta * other - np.log1p(-np.exp(-theta))
    else:
        expected = np.log1p(-theta) - 2.0 * np.log1p(-theta * (1.0 - other))
    _require_finite(expected, "the closed form")
    params = {"copula": {"theta": jnp.asarray(theta)}}
    observed = np.ravel(np.asarray(copula.copula_logpdf(jnp.asarray(u), params=params)))
    assert np.all(np.abs(observed - expected) <= 1e-9), (
        f"{copula.name} copula_logpdf at θ = {theta} at (0, 0.5), (0.5, 0) and "
        f"(0, 0): {observed}, where the closed form is {expected}"
    )


def _skewed_t_copula_case() -> tuple[np.ndarray, float]:
    """Return the skewed-t copula sample of B7-6 and B7-7, and its rank correlation.

    The sample is 400 draws of ``skewed_t_copula.copula_rvs`` with ν = 6,
    γ = (0.7, −0.4) and correlation 0.5, with ``jax.random.PRNGKey(7)``: the first
    data set of the status audit of December 2026 for these rows. The correlation is
    sin(πτ̂/2), with τ̂ the sample's Kendall's τ from ``scipy.stats.kendalltau``,
    0.3863, as in the first stage of the default fit.

    Returns
    -------
    tuple
        The sample, of shape ``(400, 2)``, and the correlation.
    """
    params = {
        "copula": {
            "nu": jnp.asarray(6.0),
            "mu": jnp.zeros((2, 1)),
            "gamma": jnp.asarray([[0.7], [-0.4]]),
            "sigma": jnp.asarray(_RHO_HALF),
        }
    }
    u = np.asarray(
        skewed_t_copula.copula_rvs(size=400, params=params, key=jax.random.PRNGKey(7))
    )
    _require(u.shape == (400, 2), f"draws of shape {u.shape}")
    tau = float(scipy.stats.kendalltau(u[:, 0], u[:, 1]).statistic)
    return u, float(np.sin(0.5 * np.pi * tau))


def _skewed_t_copula_loglik(
    u: np.ndarray, nu: float | jax.Array, gamma: tuple, rho: float
) -> jax.Array:
    """Return the library's skewed-t copula log-likelihood of a bivariate sample.

    The sum of ``skewed_t_copula.copula_logpdf`` over the sample, on the default
    quantile path, with location 0 and the correlation matrix of off-diagonal ρ.

    Parameters
    ----------
    u : numpy.ndarray
        The sample, of shape ``(n, 2)``.
    nu : float or jax.Array
        The degrees of freedom; a traced value when the function is differentiated.
    gamma : tuple
        The two skewness parameters.
    rho : float
        The correlation.

    Returns
    -------
    jax.Array
        The log-likelihood, a scalar.
    """
    params = {
        "copula": {
            "nu": jnp.asarray(nu),
            "mu": jnp.zeros((2, 1)),
            "gamma": jnp.asarray(gamma, dtype=float).reshape(2, 1),
            "sigma": jnp.asarray([[1.0, rho], [rho, 1.0]]),
        }
    }
    return jnp.sum(skewed_t_copula.copula_logpdf(jnp.asarray(u), params=params))


@known_defect("B7-6")
@pytest.mark.heavy
def test_b7_6_skewed_t_copula_nu_gradient():
    """The ν-gradient of the skewed-t copula's log-likelihood at γ = 0.

    B7-6: at γ = 0, where the default fit starts (ν = 5, γ = 0), the derivative of
    the summed ``skewed_t_copula.copula_logpdf`` with respect to ν is wrong. Its
    root cause is B7-4, the order-derivative of the Bessel function K at small
    argument, which the skewed-t density meets at γ = 0. At γ = 0 the skewed-t law is
    the Student-t law, so the skewed-t copula is the Student-t copula for every ν,
    and the correct value is the derivative of the Student-t copula's
    log-likelihood ℓ(ν) of :func:`_t_copula_loglik` (SciPy), taken as the central
    difference [ℓ(ν + h) − ℓ(ν − h)]/(2h) with h = 1e-4, which agrees with h = 1e-3
    and h = 1e-5 to 2e-7. The sample is :func:`_skewed_t_copula_case`, with its
    correlation 0.3863 and ν = 5, on the default quantile path. Today ``jax.grad``
    gives +227.4118, where ℓ′(5) = +0.1123. The status audit of December 2026
    reports the same pair as gradients of the mean negative log-likelihood in r,
    with ν = softplus(r) and so dν/dr = 1 − e^{−5}: −0.5647 for the library and
    −0.0003 for the finite difference. At γ = (1e-6, −1e-6) the library's gradient
    is +0.112732, and with ``brent=True`` +0.112292; the tolerance is relative 1e-2,
    against the default quantile's own error of 3.7e-3 there.
    """
    u, rho = _skewed_t_copula_case()
    nu = 5.0
    correlation = np.array([[1.0, rho], [rho, 1.0]])
    h = 1e-4
    expected = (
        _t_copula_loglik(nu + h, u, correlation)
        - _t_copula_loglik(nu - h, u, correlation)
    ) / (2.0 * h)
    _require_finite(expected, "the central difference of the SciPy log-likelihood")
    loglik = partial(_skewed_t_copula_loglik, u, gamma=(0.0, 0.0), rho=rho)
    observed = float(jax.grad(loglik)(jnp.asarray(nu)))
    assert abs(observed / expected - 1.0) <= 1e-2, (
        f"ν-gradient of the skewed-t copula log-likelihood at ν = {nu}, γ = 0: "
        f"{observed:.4f}, where ℓ′(ν) is {expected:.4f}"
    )


@known_defect("B7-7")
@pytest.mark.heavy
@pytest.mark.slow
def test_b7_7_skewed_t_copula_default_fit():
    """The default fit of the skewed-t copula.

    B7-7: ``skewed_t_copula.fit_copula()`` with its defaults (``fc_mle``: the
    correlation from Kendall's τ, then 200 steps of Adam at rate 0.01 on ν and γ,
    with the correlation held) stays near its start, ends far below the maximum of
    the log-likelihood, and takes about 4.4 minutes. The correct result is a fit
    whose log-likelihood is within 0.01 of the maximum. The data are
    :func:`_skewed_t_copula_case`. The maximum of the library's log-likelihood
    (:func:`_skewed_t_copula_loglik`) is 63.733, at ν = 9.1618, γ = (1.1301, −0.5764)
    and ρ = 0.6736, found by Nelder-Mead (SciPy) on the library's ``copula_logpdf``;
    the status audit of December 2026 finds the same maximum by BFGS and by a Newton
    method whose gradient ends below 1e-6. Two checks tie the reference to values
    outside the code under test: at the default fit's start, ν = 5, γ = 0 and the
    sample's correlation 0.3863, where the skewed-t copula is the Student-t copula,
    the library's log-likelihood 38.147 is SciPy's (:func:`_t_copula_loglik`) to
    0.01; and at the maximiser it is 63.733 to 0.01. With the correlation held at
    0.3863 the largest log-likelihood Nelder-Mead finds over ν and γ is 57.24, at
    ν = 5.57 and γ = (0.741, −0.073), so the default fit ends near or below that
    today; the status audit reports 38.15 at the start, 44.50 after 7 steps and
    55.548 after 30, at 1.32 s a step. The time is not asserted. A log-likelihood
    at the fitted parameters that is not finite fails the test for real, not as
    the expected failure.
    """
    u, rho = _skewed_t_copula_case()
    start = float(_skewed_t_copula_loglik(u, 5.0, (0.0, 0.0), rho))
    student = _t_copula_loglik(5.0, u, np.array([[1.0, rho], [rho, 1.0]]))
    _require(
        abs(start - student) < 0.01,
        f"the log-likelihood at γ = 0: library {start:.4f}, SciPy {student:.4f}",
    )
    maximum = float(_skewed_t_copula_loglik(u, 9.1618, (1.1301, -0.5764), 0.6736))
    _require_finite(maximum, "the maximum of the log-likelihood")
    _require(
        abs(maximum - 63.733) < 0.01,
        f"the log-likelihood at the maximiser: {maximum:.4f}, not 63.733",
    )
    fitted = skewed_t_copula.fit_copula(jnp.asarray(u))["copula"]
    value = float(
        _skewed_t_copula_loglik(
            u,
            float(np.ravel(np.asarray(fitted["nu"]))[0]),
            tuple(np.ravel(np.asarray(fitted["gamma"]))),
            float(np.asarray(fitted["sigma"])[0, 1]),
        )
    )
    _require_finite(value, "the log-likelihood at the fitted parameters")
    assert value >= maximum - 0.01, (
        f"default skewed-t copula fit: log-likelihood {value:.4f}, "
        f"{value - maximum:+.4f} from the maximum {maximum:.4f}"
    )


@known_defect("B7-8")
@pytest.mark.heavy
def test_b7_8_gh_copula_identified():
    """The member of the GH copula family that ``gh_copula.fit_copula`` returns.

    B7-8: the GH copula's parameters (λ, χ, ψ, γ, P) name each copula in many ways.
    With W the GIG(λ, χ, ψ) mixing variable, the scaling (χ, ψ, γ) → (χ/k, kψ, √k·γ)
    replaces W by W/k, and so X = Wγ + √W·AZ by X/√k, a scaling of every
    coordinate, which leaves the copula unchanged (``copula_logpdf`` moves by
    3.6e-15 for k = 4 and by at most 2.4e-15 for k = 0.25 and 25 with
    ``brent=True``), and the fit pins no member by a stated rule. The project
    decided on 11 December 2026 that ``gh``, ``mvt_gh`` and ``gh_copula`` share one
    convention, and on 19 December 2026 which: six public parameters
    (λ, χ, ψ, μ, Σ, γ), Σ the correlation matrix P for the copula, every fit run in
    (λ, ᾱ, μ, Σ, γ) with ᾱ = √(χψ) and mapped back to the member with E[W] = 1, as
    the R package ghyp does. That decision replaces the one of 3 December 2026, the
    parameters (λ, ᾱ, γ, P); the scaling now leaves the copula unchanged by design,
    and the fit names the member. The test
    asserts that member, as row N-75's test does for ``gh`` and ``mvt_gh``: the
    fitted parameters are the six, and E[W] at the fitted (λ, χ, ψ), computed to
    float64 precision without the library (:func:`_gig_mean`), is 1.

    The fit is the default one with ``maxiter=0``, so that it costs about 5 s and
    not the 170 s of the default 200 steps; a fit that runs in (λ, ᾱ) and maps back
    returns the member with E[W] = 1 at every number of steps, its start included.
    Today it returns its start, λ = 0 and χ = ψ = 1.00000001 (softplus of the start
    plus a floor of 1e-8), where E[W] = K₁(1)/K₀(1) = 1.42963; the default 200
    steps end at E[W] = 4.40321 (λ 0.64857, χ 0.40109, ψ 0.36497) on the same data.
    The data: 200 draws of the two-dimensional law of :func:`_gh_sample` (seed 1),
    as pseudo-observations rank / 201. The test depends on the argument
    ``maxiter``: a replacement fit that drops it makes the call raise, which is a
    failure and not an assertion, so a repair keeps the argument or changes this
    test with it.

    Tolerance: E[W] agrees with 1 in all but the last one or two digits of float64
    (:func:`_agrees_to_precision`), κ its condition number in (λ, χ, ψ)
    (:func:`_gig_mean_condition`, 1.00 at today's start), since the fitted
    parameters are rounded to float64. The library's own E[W],
    ``gig.stats()["mean"]``, is 3.2 eps from the exact value at today's start, so a
    map back computed with it passes there (3.5 eps of 32). Not asserted: how near
    the fit comes to the maximum of the
    likelihood (row B7-9); and ``gh_copula.example_params``, which are the start's
    values, E[W] = 1.42963, since the decision admits every member as an input and
    names the member with E[W] = 1 as the result of a fit only.
    """
    x = _gh_sample(200, 2, 1)
    u = jnp.asarray(scipy.stats.rankdata(x, axis=0) / 201.0)
    fitted = jax.block_until_ready(gh_copula.fit_copula(u, maxiter=0))["copula"]
    names = sorted(fitted)
    _require(
        names == ["chi", "gamma", "lamb", "mu", "psi", "sigma"],
        f"gh_copula.fit_copula returns the parameters {names}, not the six of the "
        "decision",
    )
    lamb, chi, psi = (_first(fitted[name]) for name in ("lamb", "chi", "psi"))
    mean = _gig_mean(lamb, chi, psi)
    condition = _gig_mean_condition(lamb, chi, psi)
    agree, tolerance = _agrees_to_precision(mean, 1.0, condition)
    assert bool(agree), (
        f"gh_copula.fit_copula(u, maxiter=0): λ {lamb!r}, χ {chi!r}, ψ {psi!r}, so "
        f"E[W] = {mean!r}, where the member the fit returns has E[W] = 1 (relative "
        f"tolerance {float(tolerance):.2e}, κ = {condition:.2f})"
    )


# ---------------------------------------------------------------------------
# Multivariate, time series, other
# ---------------------------------------------------------------------------


def _mvt_skewed_t_logpdf(
    x: np.ndarray,
    nu: float,
    mu: np.ndarray,
    gamma: np.ndarray,
    sigma: np.ndarray,
) -> np.ndarray:
    """Return the log-density of the multivariate skewed-t law, in closed form.

    The law is the normal mean-variance mixture X = μ + Wγ + √W·AZ, with AAᵀ = Σ,
    Z standard normal in d dimensions and W inverse gamma (ν/2, ν/2): the skewed-t
    law of McNeil, Frey and Embrechts (2005, section 3.2.3), which is the
    library's. With Q = (x − μ)ᵀΣ⁻¹(x − μ), g = γᵀΣ⁻¹γ > 0 and s = (ν + d)/2, the
    integral of the normal density with mean μ + wγ and covariance wΣ against the
    density of W, by ∫₀^∞ w^(−s−1) exp(−a/(2w) − bw/2) dw = 2(a/b)^(−s/2) K_s(√(ab)),
    is

        f(x) = 2(ν/2)^(ν/2) / (Γ(ν/2)(2π)^(d/2)|Σ|^(1/2)) · exp((x − μ)ᵀΣ⁻¹γ)
               · ((ν + Q)/g)^(−s/2) · K_s(√((ν + Q)g)),

    computed here with ``scipy.special.kve``. At d = 1 it is the density of
    :func:`_skewed_t_logpdf`.

    Parameters
    ----------
    x : numpy.ndarray
        The points, of shape ``(n, d)``.
    nu : float
        The degrees of freedom.
    mu, gamma : numpy.ndarray
        The location and the skewness, of ``d`` values each.
    sigma : numpy.ndarray
        The dispersion matrix Σ, of shape ``(d, d)``.

    Returns
    -------
    numpy.ndarray
        The log-density at each point, of length ``n``.
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    d = x.shape[1]
    mu = np.asarray(mu, dtype=float).reshape(d)
    gamma = np.asarray(gamma, dtype=float).reshape(d)
    sigma = np.asarray(sigma, dtype=float)
    inverse = np.linalg.inv(sigma)
    _, log_det = np.linalg.slogdet(sigma)
    diff = x - mu
    a = nu + np.einsum("ni,ij,nj->n", diff, inverse, diff)
    g = gamma @ inverse @ gamma
    s = 0.5 * (nu + d)
    r = np.sqrt(a * g)
    return (
        np.log(2.0)
        + 0.5 * nu * np.log(0.5 * nu)
        - scipy.special.gammaln(0.5 * nu)
        - 0.5 * d * np.log(2.0 * np.pi)
        - 0.5 * log_det
        + diff @ inverse @ gamma
        - 0.5 * s * (np.log(a) - np.log(g))
        + np.log(scipy.special.kve(s, r))
        - r
    )


def _mvt_skewed_t_sample(dim: int, seed: int) -> tuple[np.ndarray, dict]:
    """Draw 5,000 points of a multivariate skewed-t law, in NumPy.

    The law has ν = 6, μ = 0, γ = (0.5, −0.3, 0.2) cut to ``dim`` values and
    Σ = AAᵀ/d + I, with A a d × d matrix of standard normal draws. With
    ``numpy.random.default_rng(seed)`` A is drawn first, then the 5,000 values of
    W ~ inverse gamma (ν/2, ν/2) (``scipy.stats.invgamma``), then the normal
    draws Z, and the points are Wγ + √W·ZLᵀ with LLᵀ = Σ: the order of the draws of
    the status audit of December 2026 for D-4a-2.

    Parameters
    ----------
    dim : int
        The dimension, 2 or 3.
    seed : int
        The seed of ``numpy.random.default_rng``.

    Returns
    -------
    tuple
        The points, of shape ``(5000, dim)``, and the parameters they are drawn
        from, as ``nu``, ``mu``, ``gamma`` and ``sigma``.
    """
    rng = np.random.default_rng(seed)
    nu = 6.0
    gamma = np.array([0.5, -0.3, 0.2][:dim])
    a = rng.standard_normal((dim, dim))
    sigma = a @ a.T / dim + np.eye(dim)
    w = scipy.stats.invgamma.rvs(0.5 * nu, scale=0.5 * nu, size=5000, random_state=rng)
    z = rng.standard_normal((5000, dim)) @ np.linalg.cholesky(sigma).T
    x = w[:, None] * gamma + np.sqrt(w)[:, None] * z
    return x, {"nu": nu, "mu": np.zeros(dim), "gamma": gamma, "sigma": sigma}


@known_defect("D-4a-2")
@pytest.mark.heavy
@pytest.mark.parametrize(
    ("dim", "seed"),
    [pytest.param(2, 1, id="d2-seed1"), pytest.param(3, 2, id="d3-seed2")],
)
def test_d_4a_2_skewed_t_em_determinant(dim, seed):
    """The default multivariate skewed-t fit against the likelihood of the truth.

    D-4a-2: the default fit (``em``) rescales Σ at every iteration so that its
    determinant equals that of the sample covariance. In the GH law a joint scaling
    of χ, ψ, γ and Σ leaves the density unchanged, so that fixing |Σ| loses
    nothing there; the skewed-t law has no such freedom (its mixing law is inverse
    gamma (ν/2, ν/2)), so the constraint excludes the maximum and the fit ends far
    below it. A maximum likelihood fit has, on any sample, a log-likelihood at least
    that of the parameters the sample was drawn from; with the margin of D-4b-9a
    for the stopping rule of an optimiser, LL(fit) ≥ LL(truth) − 0.5. The samples
    are those of the status audit of December 2026 (:func:`_mvt_skewed_t_sample`,
    seed 1 at d = 2 and seed 2 at d = 3), and both log-likelihoods come from the
    closed form of :func:`_mvt_skewed_t_logpdf`, which agrees with the library's
    ``logpdf`` to 7e-15 at every point. Today the fit ends 367.92 below the truth
    at d = 2 and 550.02 below it at d = 3, with log|Σ| equal to the sample
    covariance's, 1.8827 and 3.2793, where the generating Σ has 0.8884 and 1.6709.

    With the rescaling removed and nothing else changed, the fit ends 2.68 below
    the truth at d = 2 and 2.14 above it at d = 3 within its default 100
    iterations, and 2.38 and 9.13 above it with 400; with the rescaling kept, 400
    iterations end 322.25 and 498.09 below. The case at d = 2 therefore passes
    only once the rescaling is removed and the fit runs to its maximum, which
    BFGS and Nelder-Mead (SciPy) on the closed form place 4.02 and 9.99 above the
    truth. That repair is the one the project decided on 19 December 2026: Σ is
    taken as the M-step gives it, with no rescaling.
    """
    x, truth = _mvt_skewed_t_sample(dim, seed)
    loglik_truth = float(np.sum(_mvt_skewed_t_logpdf(x, **truth)))
    _require_finite(loglik_truth, "the log-likelihood of the truth")
    result = jax.block_until_ready(mvt_skewed_t.fit(jnp.asarray(x)))
    fitted = {k: np.asarray(v, dtype=float) for k, v in result.params.items()}
    loglik_fit = float(
        np.sum(
            _mvt_skewed_t_logpdf(
                x, float(fitted["nu"]), fitted["mu"], fitted["gamma"], fitted["sigma"]
            )
        )
    )
    _require_finite(loglik_fit, "the log-likelihood of the fit")
    assert loglik_fit >= loglik_truth - 0.5, (
        f"default skewed-t fit at d = {dim}: ν {float(fitted['nu']):.4f}, "
        f"log|Σ| {np.linalg.slogdet(fitted['sigma'])[1]:.4f}, log-likelihood "
        f"{loglik_fit:.4f}, {loglik_fit - loglik_truth:+.4f} from that of the true "
        f"parameters (log|Σ| {np.linalg.slogdet(truth['sigma'])[1]:.4f})"
    )


def _mvt_student_t_loglik(x: np.ndarray, params: dict) -> float:
    """Return the multivariate Student-t log-likelihood of a sample, from SciPy.

    Parameters
    ----------
    x : numpy.ndarray
        The sample, of shape ``(n, d)``.
    params : dict
        ``nu``, ``mu`` (``d`` values in any shape) and ``sigma``, the dispersion
        matrix.

    Returns
    -------
    float
        The sum of ``scipy.stats.multivariate_t``'s log-density over the sample.
    """
    law = scipy.stats.multivariate_t(
        loc=np.ravel(np.asarray(params["mu"], dtype=float)),
        shape=np.asarray(params["sigma"], dtype=float),
        df=float(np.asarray(params["nu"], dtype=float)),
    )
    return float(np.sum(law.logpdf(x)))


def _mvt_student_t_maximum(x: np.ndarray) -> float:
    """Return the maximum of the multivariate Student-t log-likelihood of a sample.

    The log-likelihood of :func:`_mvt_student_t_loglik` is maximised over log ν, μ
    and the lower-triangular Cholesky factor of Σ by BFGS (SciPy), started at
    ν = 10, the sample mean and the sample covariance.

    Parameters
    ----------
    x : numpy.ndarray
        The sample, of shape ``(n, d)``.

    Returns
    -------
    float
        The maximum log-likelihood.
    """
    d = x.shape[1]
    lower = np.tril_indices(d)

    def negative_loglik(theta: np.ndarray) -> float:
        factor = np.zeros((d, d))
        factor[lower] = theta[1 + d :]
        params = {"nu": np.exp(theta[0]), "mu": theta[1 : 1 + d]}
        return -_mvt_student_t_loglik(x, {**params, "sigma": factor @ factor.T})

    start = np.concatenate(
        [[np.log(10.0)], x.mean(axis=0), np.linalg.cholesky(np.cov(x.T))[lower]]
    )
    result = scipy.optimize.minimize(
        negative_loglik, start, method="BFGS", options={"gtol": 1e-9}
    )
    return -float(result.fun)


@known_defect("D-4a-17")
@pytest.mark.heavy
def test_d_4a_17_student_t_mle_method():
    """The method ``mle`` of the multivariate Student-t fit.

    D-4a-17: ``mvt_student_t.fit(method="mle")`` raises ``ValueError`` ("Method
    'mle' not supported by MvtStudentT. Supported: ['ldmle']"), although the 3.0.0
    changelog advertises it. The correct behaviour is that the call returns a fit
    whose log-likelihood is at least that of the default fit, ``ldmle``, minus
    1e-3: ``ldmle`` holds μ at the sample mean and Σ at (ν − 2)/ν times the sample
    covariance and estimates ν alone, and a maximum likelihood fit over all the
    parameters can only do better. Both log-likelihoods come from
    ``scipy.stats.multivariate_t`` (:func:`_mvt_student_t_loglik`). The data are
    those of the status audit of December 2026: 300 pairs of independent t(6)
    values from ``numpy.random.RandomState(0).standard_t``, on which ``ldmle``
    returns ν = 10.0060 with log-likelihood −934.2185.

    The reference is a fit of the library, so it is first tied to a value from
    outside the library: its log-likelihood must lie within 1 of the maximum of
    :func:`_mvt_student_t_maximum`, −933.9570 at ν = 9.690, which BFGS also finds
    from starts at ν = 4 and ν = 30. Today the reference is 0.2615 below that
    maximum; the bivariate normal fit is 5.58 below it, and the moment map of
    ``ldmle`` at ν = 100 and at ν = 4 is 4.36 and 11.07 below it, so a reference
    that has drifted to such a value ends the test as a real failure and cannot
    lift the mark.
    """
    x = np.random.RandomState(0).standard_t(6.0, size=(300, 2))
    data = jnp.asarray(x)
    reference = jax.block_until_ready(mvt_student_t.fit(data)).params
    loglik_reference = _mvt_student_t_loglik(x, reference)
    maximum = _mvt_student_t_maximum(x)
    _require_finite(
        np.array([loglik_reference, maximum]),
        f"the {_GH_MOMENT_CONSTRAINED_FIT} fit and maximum",
    )
    _require(
        loglik_reference >= maximum - 1.0,
        f"the {_GH_MOMENT_CONSTRAINED_FIT} fit has log-likelihood "
        f"{loglik_reference!r}, more than 1 below the maximum {maximum!r}",
    )
    fits: dict = {}

    def fit_mle() -> None:
        fits["mle"] = jax.block_until_ready(mvt_student_t.fit(data, method="mle"))

    assert not raised(fit_mle, ValueError), (
        "mvt_student_t.fit(method='mle') raises ValueError; the "
        f"{_GH_MOMENT_CONSTRAINED_FIT} fit has "
        f"log-likelihood {loglik_reference:.4f}"
    )
    loglik_mle = _mvt_student_t_loglik(x, fits["mle"].params)
    _require_finite(loglik_mle, "the log-likelihood of the mle fit")
    assert loglik_mle >= loglik_reference - 1e-3, (
        f"mvt_student_t.fit(method='mle'): log-likelihood {loglik_mle:.4f}, "
        f"{loglik_mle - loglik_reference:+.4f} from that of the "
        f"{_GH_MOMENT_CONSTRAINED_FIT} fit"
    )


@known_defect("D-4b-12")
@pytest.mark.parametrize(
    "method",
    [
        "kendall",
        "pp_kendall",
        "rm_kendall",
        "rm_pp_kendall",
        "laloux_kendall",
        "laloux_pp_kendall",
    ],
)
def test_d_4b_12_kendall_tau_ties(method):
    """Kendall's τ of tied data behind the six ``*kendall`` estimators.

    D-4b-12: the pairwise Kendall's τ behind ``corr`` and ``cov`` with the methods
    ending in ``kendall`` is τ-a, the mean of sign(xᵢ − xⱼ)·sign(yᵢ − yⱼ) over the
    n(n − 1)/2 pairs, which has no correction for ties. The correct value is τ-b,
    as ``scipy.stats.kendalltau`` computes it: (C − D)/√((n₀ − n₁)(n₀ − n₂)), with
    C and D the concordant and discordant pairs, n₀ = n(n − 1)/2, and n₁ and n₂
    the pairs tied in x and in y. The data are the tied sample of the status audit
    of December 2026: 400 draws of a trivariate normal law with correlations 0.7,
    0.4 and 0.5, cut at −0.5 and 0.5 into the values 0, 1 and 2, the second sample
    that ``numpy.random.default_rng(5)`` draws in its probe, of which the test keeps
    the first two columns. Their τ-b is 0.500263, where τ-a is 0.333283.

    The correct correlation is τ-b for ``kendall`` and sin(πτ-b/2) = 0.707399 for
    ``pp_kendall``, and the same for the ``rm_`` and ``laloux_`` variants: the
    Rousseeuw-Molenberghs repair replaces only eigenvalues that are not positive,
    and Laloux et al. (1999) replace the eigenvalues below the Marchenko-Pastur
    edge (1 + √(d/n))² = 1.146421 by their mean, which at d = 2 with one eigenvalue
    on either side of the edge (1 ± τ-b and 1 ± sin(πτ-b/2) here, checked in the
    test) leaves the matrix unchanged. Each case asserts the matrix of ``corr`` and
    the correlation implied by ``cov``, c₁₂/√(c₁₁c₂₂), which does not depend on the
    divisor of the variances. Today every case returns the values of τ-a, 0.333283
    and sin(πτ-a/2) = 0.499932, for both. Absolute tolerance 1e-12: τ-b is exact
    to rounding, and the two eigenvalue repairs change a matrix by 2.2e-16 here.
    """
    rng = np.random.default_rng(5)
    rng.standard_normal((300, 6))  # the probe's first sample, a continuous one
    latent = rng.multivariate_normal(
        np.zeros(3), [[1.0, 0.7, 0.4], [0.7, 1.0, 0.5], [0.4, 0.5, 1.0]], size=400
    )
    x = np.digitize(latent[:, :2], [-0.5, 0.5]).astype(float)
    tau_b = float(scipy.stats.kendalltau(x[:, 0], x[:, 1]).statistic)
    r = float(np.sin(0.5 * np.pi * tau_b)) if "pp_kendall" in method else tau_b
    _require_finite(r, "the correlation from τ-b")
    edge = (1.0 + np.sqrt(2.0 / x.shape[0])) ** 2
    _require(
        0.0 < 1.0 - r < edge < 1.0 + r,
        f"the eigenvalues {1.0 - r!r} and {1.0 + r!r} of the expected matrix do not "
        f"lie on either side of the edge {edge!r}",
    )
    matrix = np.asarray(corr(jnp.asarray(x), method), dtype=float)
    covariance = np.asarray(cov(jnp.asarray(x), method), dtype=float)
    _require_finite(matrix, "the correlation matrix")
    _require_finite(covariance, "the covariance matrix")
    implied = covariance[0, 1] / np.sqrt(covariance[0, 0] * covariance[1, 1])
    observed = np.array(
        [matrix[0, 0], matrix[0, 1], matrix[1, 0], matrix[1, 1], implied]
    )
    expected = np.array([1.0, r, r, 1.0, r])
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=0,
        atol=1e-12,
        err_msg=(
            f"corr(x, {method!r}) as (r₁₁, r₁₂, r₂₁, r₂₂) and the correlation of "
            f"cov(x, {method!r}), on tied data with τ-b {tau_b:.6f}"
        ),
    )


@known_defect("D-4b-13")
@pytest.mark.parametrize("case", ["skewed-t", "gh", "gh-rescaled"])
def test_d_4b_13_mixture_component_skewness(case):
    """The skewness that ``stats`` gives for the skewed-t and GH laws.

    D-4b-13: ``stats()["skewness"]`` of ``mvt_skewed_t`` and ``mvt_gh`` returns the
    parameter γ, not a skewness. By the project's decision of 3 December 2026 it
    is the vector of the components' skewness. For X = μ + Wγ + √W·AZ, with AAᵀ = Σ
    and W independent of Z, the centred component is γᵢ(W − E[W]) + √W·Yᵢ with
    Yᵢ ~ N(0, Σᵢᵢ), whose odd powers of Yᵢ have mean 0, so

        skewᵢ = (γᵢ³·m₃(W) + 3γᵢ·Var(W)·Σᵢᵢ) / (E[W]·Σᵢᵢ + Var(W)·γᵢ²)^(3/2),

    with m₃ the third central moment. The moments of W come from its raw moments,
    b^k·Γ(a − k)/Γ(a) for the inverse gamma (a, b) = (ν/2, ν/2) law of the
    skewed-t and (χ/ψ)^(k/2)·K_{λ+k}(√(χψ))/K_λ(√(χψ)) for the GIG(λ, χ, ψ) law of
    the GH, which agree with the moments of ``scipy.stats.invgamma`` and
    ``scipy.stats.geninvgauss`` to 2e-15. For γ = (0.5, −0.3) and
    Σ = [[1, 0.3], [0.3, 1]] the cases are: the skewed-t law with ν = 12, skewness
    (0.417702, −0.248187); the GH law with λ = −0.5, χ = 2 and ψ = 1.5, skewness
    (0.861573, −0.542330); and the same GH law written as (λ, 4χ, ψ/4, γ/4, Σ/4),
    whose W is 4 times the first one's, so that X is the same and so is its
    skewness. 4,000,000 NumPy draws of the first two laws give sample skewness
    within 3e-3 of these values. Today the library returns (0.5, −0.3) in the first
    two cases and (0.125, −0.075) in the third. Relative tolerance 1e-6 against the
    formula.
    """
    gamma = np.array([0.5, -0.3])
    sigma = np.array([[1.0, 0.3], [0.3, 1.0]])
    if case == "skewed-t":
        nu = 12.0
        dist: object = mvt_skewed_t
        params = {"nu": nu, "mu": np.zeros((2, 1)), "gamma": gamma, "sigma": sigma}
        a = b = 0.5 * nu
        raw = [
            b**k * np.exp(scipy.special.gammaln(a - k) - scipy.special.gammaln(a))
            for k in (1, 2, 3)
        ]
    else:
        scale = 4.0 if case == "gh-rescaled" else 1.0
        lamb, chi, psi = -0.5, 2.0 * scale, 1.5 / scale
        gamma, sigma = gamma / scale, sigma / scale
        dist = mvt_gh
        params = {
            "lamb": lamb,
            "chi": chi,
            "psi": psi,
            "mu": np.zeros((2, 1)),
            "gamma": gamma,
            "sigma": sigma,
        }
        omega = np.sqrt(chi * psi)
        raw = [
            (chi / psi) ** (0.5 * k)
            * scipy.special.kv(lamb + k, omega)
            / scipy.special.kv(lamb, omega)
            for k in (1, 2, 3)
        ]
    mean_w = raw[0]
    var_w = raw[1] - raw[0] ** 2
    third_w = raw[2] - 3.0 * raw[0] * raw[1] + 2.0 * raw[0] ** 3
    s = np.diag(sigma)
    expected = (gamma**3 * third_w + 3.0 * gamma * var_w * s) / (
        mean_w * s + var_w * gamma**2
    ) ** 1.5
    _require_finite(expected, "the closed form")
    jax_params = {
        k: jnp.asarray(v).reshape(-1, 1) if k == "gamma" else jnp.asarray(v)
        for k, v in params.items()
    }
    stats = jax.block_until_ready(dist.stats(params=jax_params))
    observed = np.ravel(np.asarray(stats["skewness"]))
    _require_finite(observed, "the skewness from stats")
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=1e-6,
        err_msg=f"stats()['skewness'] of the {case} law, γ = {gamma}",
    )


@known_defect("D-4b-14")
@pytest.mark.heavy
@pytest.mark.parametrize(
    ("dist", "method"),
    [
        pytest.param(mvt_normal, None, id="mvt-normal"),
        pytest.param(mvt_student_t, _GH_MOMENT_CONSTRAINED_FIT, id="mvt-student-t"),
        pytest.param(mvt_gh, "em", id="mvt-gh-em"),
        pytest.param(mvt_gh, _GH_MOMENT_CONSTRAINED_FIT, id="mvt-gh-ldmle"),
        pytest.param(mvt_skewed_t, "em", id="mvt-skewed-t-em"),
        pytest.param(mvt_skewed_t, _GH_MOMENT_CONSTRAINED_FIT, id="mvt-skewed-t-ldmle"),
    ],
)
def test_d_4b_14_multivariate_fit_one_dimension(dist, method):
    """The multivariate fits on data of one dimension.

    D-4b-14: every multivariate ``fit`` raises ``ValueError`` ("Argument to
    jax.numpy.tril must be at least 2D") on data of shape (n, 1): the correlation
    matrix of one column is a 0-d array, which the step that makes the matrix
    symmetric cannot take. The correct behaviour is a fit: no exception and every
    parameter finite, in each case; and in the case of ``mvt_normal``, whose fit is
    the closed-form maximum likelihood estimate, the univariate estimate, μ the
    sample mean and Σ = [[the sample variance with divisor n]], −0.033014 and
    1.357402 here (NumPy), relative tolerance 1e-10. Each method of the other three
    families has a univariate method of the same name, ``ldmle`` for the Student-t
    and ``em`` and ``ldmle`` for the GH and the skewed-t; of their cases,
    ``mvt_student_t`` must also give the parameters of
    ``student_t.fit(method="ldmle")``, as measured below. The data are those of the
    status audit of December 2026: 400 values from
    ``numpy.random.default_rng(0).standard_t(5)``. The cases are the four families
    with each of their fit methods, the default first. Today each case raises.

    The ``mvt_normal`` case needs a second correction besides that of D-4b-14
    itself, measured by changing one thing at a time. With the symmetrising step
    given the 1 × 1 matrix and nothing else changed, every case returns finite
    parameters and ``mvt_normal`` returns Σ = 1.360804, the sample variance with
    divisor n − 1 that ``cov`` uses at every dimension, 2.5e-3 above the
    estimate in relative terms. With the divisor of ``cov`` changed to n and
    nothing else changed, the fit still raises. With both changed it returns
    1.357402.

    With both corrections made in memory, each of the other five cases was put
    beside the univariate fit of the same method on the same 400 values, each fit
    with its defaults, with the log-likelihood of both computed outside the library
    (by scipy's t and generalised hyperbolic laws and by :func:`_skewed_t_logpdf`)
    and the univariate scale taken as √Σ. A case's agreement is asserted only where
    a tolerance at least ten times the difference lies far below the difference that
    the divisor n − 1 gives:

    * ``mvt_student_t``: ν, μ and √Σ differ from the univariate fit's by 1.3e-5, 0
      and 2.4e-6 relative, and the test asserts relative tolerances 2e-4, 1e-10 and
      3e-5; the case needs the divisor too, since with the first correction alone
      the differences are 4.6e-3, 0 and 4.2e-4. With 1,000 steps each, both fits
      reach ν = 7.500682, the maximum of the objective they share (scipy), and agree
      to 8e-11, so the differences at the default 100 steps come from where the two
      optimisers stop.
    * ``mvt_gh``, ``em``: the GH parameters are not identified (they lie on a scale
      ridge), so the log-likelihood is what compares: −622.8272 against −622.7427.
      Neither fit converges: scipy's maximum is −622.0651, and with 1,000 steps the
      two reach −622.2106 and −622.1600. The divisor moves the log-likelihood by
      under 1e-3. The test asserts nothing more.
    * ``mvt_gh``, ``ldmle``: −622.0936 against −622.0653. The univariate fit reaches
      the maximum of the moment-constrained objective that both share, −622.0653
      (scipy), within its 100 steps (to 3e-6), and the multivariate fit does with
      1,000 steps (to 4e-6); the divisor moves the log-likelihood by 7e-4. The test
      asserts nothing more.
    * ``mvt_skewed_t``, ``em``: −627.3007 against −622.8057. The difference is the
      determinant constraint of D-4a-2, which at d = 1 holds Σ at the sample
      variance: with that constraint also removed in memory, the two fits agree
      within 3e-15 in every parameter. The test asserts nothing more.
    * ``mvt_skewed_t``, ``ldmle``: ν, μ, √Σ and γ differ by 3.0e-4, 1.9e-4, 6.2e-5
      and 1.2e-4 relative, and by 4.1e-3, 2.6e-3, 4.3e-4 and 1.6e-3 with the first
      correction alone. With 1,000 steps each, both fits reach the maximum of their
      shared moment-constrained objective (scipy) and agree within 6e-13, so the
      differences come from where the two optimisers stop. The test asserts nothing
      more.

    Before the fit on one column, each case makes the same call on two columns (400
    draws each of ``numpy.random.default_rng(0).standard_t(5, size=(400, 2))``) and
    requires every parameter of that fit to be finite. A method name the library no
    longer accepts raises ``ValueError`` as well, so without this control a renamed
    method would keep the case an expected failure; with it, such a call fails the
    test as an error. The control costs from 0.2 s (``mvt_normal``) to 2.8 s
    (``mvt_gh``, ``ldmle``).

    The reference of the ``mvt_student_t`` case, an output of the library, is tied to
    values from outside it before the multivariate fit, so that the ties also run
    while the case fails at the fit. ``student_t.fit(method="ldmle")`` holds μ at the
    sample mean and σ²ν/(ν − 2) at the sample variance with divisor n, and maximises
    the log-likelihood over ν. Its μ lies 2.1e-16 relative from ``numpy.mean`` and
    must lie within 1e-12 (the unconstrained maximum likelihood μ of scipy's t law,
    −0.0515, lies 0.56 away); its σ²ν/(ν − 2) lies 1.6e-16 relative from
    ``numpy.var`` and must lie within 1e-12 (the divisor n − 1 gives 2.5e-3); its ν,
    7.500947, lies 3.5e-5 relative from scipy's maximum over ν of the same
    constrained log-likelihood, 7.500682 (``scipy.optimize.minimize_scalar``,
    bounded, the t law of ``scipy.stats``), and must lie within 5e-4 (with the
    divisor n − 1 the maximum lies 4.4e-3 away, and the unconstrained maximum
    likelihood ν 2.6e-2).
    """
    x = np.random.default_rng(0).standard_t(5, size=(400, 1))
    options = {} if method is None else {"method": method}
    call = f"{dist.name}.fit({', '.join(f'{k}={v!r}' for k, v in options.items())})"
    two_columns = np.random.default_rng(0).standard_t(5, size=(400, 2))
    control = jax.block_until_ready(dist.fit(jnp.asarray(two_columns), **options))
    for name, value in control.params.items():
        _require_finite(np.asarray(value, dtype=float), f"{name} of {call} at d = 2")
    if dist is mvt_student_t:
        reference = student_t.fit(
            jnp.asarray(x[:, 0]), method=_GH_MOMENT_CONSTRAINED_FIT
        ).params
        expected = np.array(
            [
                np.asarray(reference[k], dtype=float).item()
                for k in ("nu", "mu", "sigma")
            ]
        )
        _require_finite(
            expected,
            f"ν, μ and σ of student_t.fit(method={_GH_MOMENT_CONSTRAINED_FIT!r})",
        )
        nu, mu, sigma = (float(value) for value in expected)
        mean, variance = float(np.mean(x)), float(np.var(x))

        def constrained_loss(nu_: float) -> float:
            scale = np.sqrt(variance * (nu_ - 2.0) / nu_)
            return -float(np.sum(scipy.stats.t.logpdf(x[:, 0], nu_, mean, scale)))

        maximum = float(
            scipy.optimize.minimize_scalar(
                constrained_loss,
                bounds=(2.0 + 1e-9, 200.0),
                method="bounded",
                options={"xatol": 1e-12},
            ).x
        )
        _require_finite(maximum, "scipy's maximum over ν")
        ties = {
            "μ against the sample mean": (abs(mu - mean) / abs(mean), 1e-12),
            "σ²ν/(ν − 2) against the sample variance": (
                abs(sigma**2 * nu / (nu - 2.0) - variance) / variance,
                1e-12,
            ),
            f"ν against scipy's maximum {maximum!r}": (
                abs(nu - maximum) / maximum,
                5e-4,
            ),
        }
        for tie, (relative, tolerance) in ties.items():
            _require(
                relative <= tolerance,
                f"student_t.fit(method={_GH_MOMENT_CONSTRAINED_FIT!r}) "
                f"{expected.tolist()}: {tie}, relative "
                f"difference {relative!r} above {tolerance!r}",
            )
    one_column = jnp.asarray(x)
    fits: dict = {}

    def fit() -> None:
        fits["result"] = jax.block_until_ready(dist.fit(one_column, **options))

    assert not raised(fit, ValueError), (
        f"{call} on data of shape (400, 1) raises ValueError"
    )
    params = {k: np.asarray(v, dtype=float) for k, v in fits["result"].params.items()}
    not_finite = sorted(k for k, v in params.items() if not np.all(np.isfinite(v)))
    assert not not_finite, f"{call} at d = 1: parameters not finite: {not_finite}"
    if dist is mvt_normal:
        observed = np.array([params["mu"].item(), params["sigma"].item()])
        expected = np.array([np.mean(x), np.var(x)])
        _require_finite(expected, "the sample mean and variance")
        np.testing.assert_allclose(
            observed,
            expected,
            rtol=1e-10,
            err_msg=f"{call} at d = 1 as (μ, Σ), against the mean and the variance",
        )
    elif dist is mvt_student_t:
        observed = np.array(
            [params["nu"].item(), params["mu"].item(), np.sqrt(params["sigma"].item())]
        )
        relative = np.abs(observed - expected) / np.abs(expected)
        tolerance = np.array([2e-4, 1e-10, 3e-5])
        assert np.all(relative <= tolerance), (
            f"{call} at d = 1 as (ν, μ, √Σ) {observed.tolist()}, against "
            f"student_t.fit(method={_GH_MOMENT_CONSTRAINED_FIT!r}) "
            f"{expected.tolist()}: relative "
            f"differences {relative.tolist()}, tolerances {tolerance.tolist()}"
        )


_MIXTURE_POINTS = [[0.3, -0.2], [1.0, 0.5], [-0.7, 0.4]]
_VALID_SIGMA = [[2.0, 0.5], [0.5, 1.0]]
_EVERY_MIXTURE = [
    pytest.param(mvt_normal, id="mvt-normal"),
    pytest.param(mvt_student_t, id="mvt-student-t"),
    pytest.param(mvt_skewed_t, id="mvt-skewed-t"),
    pytest.param(mvt_gh, id="mvt-gh"),
]


def _mixture_params(dist: object, sigma: list) -> dict:
    """Return parameters of a bivariate law of the four families, with a given Σ.

    The parameters are those of the status audit of December 2026 for the checks of
    Σ: μ = 0, ν = 5 for the Student-t and the skewed-t, γ = (0.3, −0.2) for the
    skewed-t and the GH, and λ = −0.5, χ = ψ = 1 for the GH.

    Parameters
    ----------
    dist : object
        One of ``mvt_normal``, ``mvt_student_t``, ``mvt_skewed_t`` and ``mvt_gh``.
    sigma : list
        The 2 × 2 matrix Σ, which need not be a valid one.

    Returns
    -------
    dict
        The parameters, as the family's ``logpdf`` and ``rvs`` take them.
    """
    mu = jnp.zeros((2, 1))
    gamma = jnp.array([[0.3], [-0.2]])
    shape = {"sigma": jnp.asarray(sigma, dtype=float)}
    params = {
        mvt_normal.name: {"mu": mu, **shape},
        mvt_student_t.name: {"nu": jnp.asarray(5.0), "mu": mu, **shape},
        mvt_skewed_t.name: {"nu": jnp.asarray(5.0), "mu": mu, "gamma": gamma, **shape},
        mvt_gh.name: {
            "lamb": jnp.asarray(-0.5),
            "chi": jnp.asarray(1.0),
            "psi": jnp.asarray(1.0),
            "mu": mu,
            "gamma": gamma,
            **shape,
        },
    }
    name = getattr(dist, "name", None)
    _require(name in params, f"no parameters for the family {name!r}")
    return params[name]


@known_defect("B1-1")
@pytest.mark.parametrize("dist", _EVERY_MIXTURE)
@pytest.mark.parametrize(
    "sigma",
    [
        pytest.param([[-1.0, 0.0], [0.0, -2.0]], id="negative-definite"),
        pytest.param([[1.0, 2.0], [2.0, 1.0]], id="indefinite"),
    ],
)
def test_b1_1_density_not_positive_definite(dist, sigma):
    """The density of the four families with a Σ that is not positive-definite.

    B1-1: the log-density of ``mvt_normal``, ``mvt_student_t``, ``mvt_skewed_t``
    and ``mvt_gh`` uses log|det Σ|, whose sign is dropped, and Σ⁻¹, so that a Σ
    that is not positive-definite gives finite values. Such a Σ is no dispersion
    matrix and the density does not exist; the correct value is NaN at every
    point, the value that a Cholesky factorisation of Σ gives. The cases are the
    two matrices of the status audit of December 2026, the negative-definite
    [[−1, 0], [0, −2]] (determinant 2) and the indefinite [[1, 2], [2, 1]]
    (determinant −3), with each family, at the points (0.3, −0.2), (1, 0.5) and
    (−0.7, 0.4). Today the log-densities are: normal −2.1295, −1.6220, −1.8995 and
    −2.3255, −2.5122, −2.0922; Student-t −2.1066, −1.2923, −1.7608 and −2.2998,
    −2.5579, −1.9477; skewed-t −2.2166, −1.5423, −1.5108 and −2.4231, −2.6579,
    −1.6777; GH −1.3731, NaN, 0.1945 and −1.5602, −2.1524, 0.0904. With the valid
    Σ = [[2, 0.5], [0.5, 1]] each family's values are finite, which the test checks
    first.
    """
    x = jnp.asarray(_MIXTURE_POINTS)
    valid = np.asarray(dist.logpdf(x, _mixture_params(dist, _VALID_SIGMA)))
    _require_finite(valid, "the log-density with a valid Σ")
    values = np.ravel(np.asarray(dist.logpdf(x, _mixture_params(dist, sigma))))
    assert np.all(np.isnan(values)), (
        f"{dist.name}.logpdf with Σ = {sigma}, eigenvalues "
        f"{np.linalg.eigvalsh(np.asarray(sigma)).tolist()}: {values.tolist()}"
    )


@known_defect("B1-2")
@pytest.mark.parametrize("dist", _EVERY_MIXTURE)
def test_b1_2_density_non_symmetric_sigma(dist):
    """The density of the four families with a Σ that is not symmetric.

    B1-2: the log-density of ``mvt_normal``, ``mvt_student_t``, ``mvt_skewed_t``
    and ``mvt_gh`` takes Σ = [[1, 0.9], [−0.9, 1]], the case of the status audit of
    December 2026, and returns finite values: the formula evaluated with the
    inverse and the determinant (1.81) of the matrix as given; for the normal law
    this is −log 2π − ½ log|det Σ| − ½ xᵀΣ⁻¹x to 1e-15. A matrix that is not
    symmetric is no dispersion matrix, and the correct value is NaN at every point.
    The points are those of the test of B1-1. Today the log-densities are: normal
    −2.1705, −2.4798, −2.3141; Student-t −2.1845, −2.5874, −2.3773; skewed-t
    −2.1486, −2.3432, −2.5855; GH −1.5102, −2.1310, −2.1803. With the valid
    Σ = [[2, 0.5], [0.5, 1]] each family's values are finite, which the test checks
    first.
    """
    sigma = [[1.0, 0.9], [-0.9, 1.0]]
    x = jnp.asarray(_MIXTURE_POINTS)
    valid = np.asarray(dist.logpdf(x, _mixture_params(dist, _VALID_SIGMA)))
    _require_finite(valid, "the log-density with a valid Σ")
    values = np.ravel(np.asarray(dist.logpdf(x, _mixture_params(dist, sigma))))
    assert np.all(np.isnan(values)), (
        f"{dist.name}.logpdf with Σ = {sigma}: {values.tolist()}"
    )


@known_defect("B1-3")
@pytest.mark.parametrize("dist", _EVERY_MIXTURE)
def test_b1_3_draws_non_symmetric_sigma(dist):
    """The draws of the four families with a Σ that is not symmetric.

    B1-3: ``rvs`` of ``mvt_normal``, ``mvt_student_t``, ``mvt_skewed_t`` and
    ``mvt_gh`` takes Σ = [[1, 0.9], [−0.9, 1]], the case of the status audit of
    December 2026, and returns finite draws without a sign of the invalid
    argument. The sampler factorises Σ with ``jax.numpy.linalg.cholesky``, which by
    default factorises the symmetric part (Σ + Σᵀ)/2, here the identity: today the
    four draws of each family, from the key ``PRNGKey(0)``, are those that Σ = I
    gives with the same key, to a difference of 0. A matrix that is not symmetric
    is no dispersion matrix, and the correct draws are NaN, as for a Σ that is not
    positive-definite. The draws with the symmetric part are checked to be finite
    first.
    """
    sigma = [[1.0, 0.9], [-0.9, 1.0]]
    symmetric = (0.5 * (np.asarray(sigma) + np.asarray(sigma).T)).tolist()
    key = jax.random.PRNGKey(0)
    reference = np.asarray(
        dist.rvs(size=4, params=_mixture_params(dist, symmetric), key=key)
    )
    _require_finite(reference, "the draws with the symmetric part of Σ")
    draws = np.asarray(dist.rvs(size=4, params=_mixture_params(dist, sigma), key=key))
    assert np.all(np.isnan(draws)), (
        f"{dist.name}.rvs with Σ = {sigma}: {int(np.isfinite(draws).sum())} of "
        f"{draws.size} values finite, largest difference from the draws with "
        f"(Σ + Σᵀ)/2 = {symmetric}: {np.max(np.abs(draws - reference))}"
    )


def _exchange_neighbours(column: np.ndarray, positions: list[int]) -> np.ndarray:
    """Return a copy of a column with pairs of neighbouring values exchanged.

    For each position k, the values at the places k and k + 1 of the sorted column
    (counted from 0) change rows, so that the copy has the ranks of the column with
    those two ranks exchanged.

    Parameters
    ----------
    column : numpy.ndarray
        The values, of shape ``(n,)`` and without ties.
    positions : list of int
        The places k, no two of them closer than 2, so that no value moves twice.

    Returns
    -------
    numpy.ndarray
        The copy, of shape ``(n,)``.
    """
    order = np.argsort(column)
    exchanged = column.copy()
    for k in positions:
        lower, upper = order[k], order[k + 1]
        exchanged[lower], exchanged[upper] = column[upper], column[lower]
    return exchanged


def _small_eigenvalue_columns(method: str) -> jax.Array:
    """Return data on which an ``rm_*`` estimator's base matrix nearly loses rank.

    The rows are n draws of three independent standard normal columns z1, z2 and z3,
    ``jax.random.normal`` with the key ``PRNGKey(1)``, and the data are z1, z2 and a
    third column that, for the base estimator of ``method``, carries almost nothing
    that the first two do not:

    * ``rm_pearson``: n = 200, and the third column is z1 + z2 + 1e-4 z3.
    * ``rm_spearman``: n = 200, and the third column is z1 with its two smallest
      values exchanged; its Spearman correlation with z1 is 1 − 12/(n(n² − 1)).
    * ``rm_kendall``: n = 2000, and the third column is built in the same way; its
      Kendall τ with z1 is 1 − 4/(n(n − 1)).
    * ``rm_pp_kendall``: n = 200, and the third column is z1 with two pairs of
      neighbouring values exchanged, the two smallest and the first pair above them
      that z2 orders the other way. Its Kendall τ with z2 is then that of z1, and
      its τ with z1 is 1 − 8/(n(n − 1)).

    Parameters
    ----------
    method : str
        One of ``"rm_pearson"``, ``"rm_spearman"``, ``"rm_kendall"`` and
        ``"rm_pp_kendall"``.

    Returns
    -------
    jax.Array
        The data, of shape ``(n, 3)``.

    Raises
    ------
    ValueError
        If ``method`` is none of the four.
    """
    n = 2000 if method == "rm_kendall" else 200
    z = np.asarray(jax.random.normal(jax.random.PRNGKey(1), (n, 3)), dtype=float)
    if method == "rm_pearson":
        third = z[:, 0] + z[:, 1] + 1e-4 * z[:, 2]
    elif method in ("rm_spearman", "rm_kendall"):
        third = _exchange_neighbours(z[:, 0], [0])
    elif method == "rm_pp_kendall":
        order = np.argsort(z[:, 0])
        steps = np.sign(np.diff(z[order, 1]))
        positions = [0, 2 + int(np.flatnonzero(steps[2:] == -steps[0])[0])]
        third = _exchange_neighbours(z[:, 0], positions)
    else:
        raise ValueError(f"no data for the estimator {method!r}")
    return jnp.asarray(np.column_stack([z[:, 0], z[:, 1], third]))


@known_defect("B1-4")
@pytest.mark.parametrize(
    "method",
    [
        pytest.param("rm_pearson", id="rm-pearson"),
        pytest.param("rm_spearman", id="rm-spearman"),
        pytest.param("rm_kendall", id="rm-kendall"),
        pytest.param("rm_pp_kendall", id="rm-pp-kendall"),
    ],
)
def test_b1_4_repair_eigenvalue_floor(method):
    """The smallest eigenvalue that the ``rm_*`` estimators return.

    B1-4: the Rousseeuw-Molenberghs repair behind the ``rm_*`` estimators replaces
    the eigenvalues of the base matrix that fail the test ``> 0`` by its floor
    δ = 1e-5, the default, and then rescales the matrix to a unit diagonal, so that
    an eigenvalue that is positive but far below the floor is returned unchanged.
    The correct smallest eigenvalue of the result is at least δ/(1 + δ). For a base
    matrix with unit diagonal and no eigenvalue below zero, raising the eigenvalues
    below δ to δ gives a matrix A whose eigenvalues are at least δ and whose
    diagonal entries exceed 1 by at most δ, since each row of the orthogonal matrix
    of eigenvectors has unit length; the rescaled matrix D⁻¹AD⁻¹, with D² the
    diagonal part of A, then has the smallest eigenvalue at least
    λ_min(A)/max(diag A) ≥ δ/(1 + δ). That is the bound that flooring at δ and then
    rescaling guarantee, and so the weakest reading of "at least the floor" that
    such a repair can meet; no tighter floor is asserted. No slack is added for
    rounding: with the test changed to ``> δ``, each case clears the bound by
    5.0e-11 or more, over 4e4 times the largest rounding error measured for an
    eigenvalue that is zero, 1.2e-15 (both figures below).

    Each case's data, built by ``_small_eigenvalue_columns``, give the base matrix a
    smallest eigenvalue that is positive and far below the floor, and this test
    requires it to lie in [1e-12, 5e-6] before it looks at the repaired matrix. The
    lower end is over 800 times that rounding error, so that no rounding error takes
    the eigenvalue to zero or below and the test ``> 0`` keeps it; the upper end is
    half the floor, so that the eigenvalue, kept, falls short of the bound by at
    least 4.9999e-6. The four cases cover the four estimators, which share the one
    repair. For each, the base matrix's smallest eigenvalue, how many times 1e-12 it
    is and how many times smaller than 5e-6, and today's result, which is that
    eigenvalue to 4e-16:

    * ``rm_pearson``: 2.0178e-9; 2.0e3 and 2.5e3; 2.0178e-9.
    * ``rm_spearman``: 1.5000e-6, near 1 − ρ = 1.5000e-6 for the Spearman ρ of the
      third column with the first; 1.5e6 and 3.3; 1.5000e-6.
    * ``rm_kendall``: 1.0005e-6, near 1 − τ = 1.0005e-6 for the Kendall τ of the
      third column with the first; 1.0e6 and 5.0; 1.0005e-6.
    * ``rm_pp_kendall``: 4.9845e-8, which is 1 − sin(πτ/2) to 5e-16 for the Kendall
      τ = 1 − 8/(n(n − 1)) of the third column with the first; 5.0e4 and 100;
      4.9845e-8.

    On 20 copies of the data multiplied by 1 + 1e-13 u, u standard normal, the
    result of ``rm_pearson`` stays between 2.017841e-9 and 2.017843e-9, and those of
    the rank estimators do not change at all, since no rank moves.

    What a pass needs, measured by running the library with one change at a time:
    with the test changed to ``> δ`` and nothing else, the four cases give
    9.999962e-6, 9.999958e-6, 9.999955e-6 and 9.999950e-6, above the bound by
    6.2e-11, 5.8e-11, 5.5e-11 and 5.0e-11; with the rescaling left out and nothing
    else changed, each gives its base matrix's eigenvalue again and fails.

    The exactly collinear data of the status audit of December 2026, those of the
    test of B1-5, are not a case, because the outcome there hangs on the sign that
    rounding gives an eigenvalue that is zero. On the data as they are, the
    eigensolver ``jax.numpy.linalg.eigh`` computes it as +8.9e-17, the test ``> 0``
    keeps it, and the result is 1.4e-16. On 20 copies multiplied by 1 + 1e-13 u, it
    is computed between −6.6e-16 and +7.4e-16: 14 copies keep it, with results from
    −7.2e-16 to 1.2e-15, and 6 have it replaced by δ, with the result 9.999964e-6,
    which clears the bound.
    """
    delta = 1e-5
    bound = delta / (1.0 + delta)
    x = _small_eigenvalue_columns(method)
    base = np.asarray(corr(x, method.removeprefix("rm_")), dtype=float)
    _require_finite(base, "the base correlation matrix")
    base_smallest = float(np.linalg.eigvalsh(0.5 * (base + base.T)).min())
    _require(
        1e-12 <= base_smallest <= 5e-6,
        f"the base matrix of {method} has the smallest eigenvalue "
        f"{base_smallest!r}, outside [1e-12, 5e-6]",
    )
    repaired = np.asarray(corr(x, method), dtype=float)
    _require_finite(repaired, "the repaired correlation matrix")
    smallest = float(np.linalg.eigvalsh(0.5 * (repaired + repaired.T)).min())
    assert smallest >= bound, (
        f"corr(x, {method!r}) where the base matrix has the smallest eigenvalue "
        f"{base_smallest!r}: smallest eigenvalue {smallest!r}, below "
        f"δ/(1 + δ) = {bound!r}"
    )


def _collinear_columns() -> jax.Array:
    """Return the exactly collinear data of the status audit of December 2026.

    Two columns of 200 standard normal draws, ``jax.random.normal`` with the key
    ``PRNGKey(1)``, and a third column that is their sum.

    Returns
    -------
    jax.Array
        The data, of shape ``(200, 3)``.
    """
    z = jax.random.normal(jax.random.PRNGKey(1), (200, 2))
    return jnp.column_stack([z[:, 0], z[:, 1], z[:, 0] + z[:, 1]])


@known_defect("B1-5")
def test_b1_5_normal_fit_collinear_data():
    """The multivariate normal fit on exactly collinear data.

    B1-5: ``mvt_normal.fit`` with its default ``pearson`` estimator returns, on the
    exactly collinear data of the status audit of December 2026 (two columns of 200
    standard normal draws and a third column that is their sum), a Σ whose smallest
    eigenvalue is 7.6e-16, and the fitted law gives the first observation the
    log-density +14.54. Σ is singular to rounding, the law has no density on R³, and
    the finite value is an artefact of rounding. Three outcomes are correct, since
    none gives a finite density to the collinear law, which has none: NaN, an error,
    or a regularised Σ, whose law has a density; the test accepts each. The test passes
    when the fit or the log-density raises, and otherwise asserts that the fitted Σ
    does not both have an eigenvalue below 1e-10 and give a finite log-density; a Σ
    that is not finite counts as NaN.

    Before that, the same two calls on the first two columns, which are not
    collinear, must give a finite Σ and a finite log-density. Without this control
    a call the library no longer accepts, such as one with a changed signature,
    would raise inside the test's call and pass for a corrected fit; with it, such
    a call fails the test as an error.
    """
    x = _collinear_columns()
    first = x[:1]
    control = jax.block_until_ready(mvt_normal.fit(x[:, :2]))
    _require_finite(
        np.asarray(control.params["sigma"], dtype=float),
        "Σ of the fit on the first two columns",
    )
    _require_finite(
        np.asarray(jax.block_until_ready(control.logpdf(first[:, :2])), dtype=float),
        "the log-density of the first observation under the fit on two columns",
    )
    results: dict = {}

    def fit_and_evaluate() -> None:
        fitted = jax.block_until_ready(mvt_normal.fit(x))
        results["fitted"] = fitted
        results["logpdf"] = jax.block_until_ready(fitted.logpdf(first))

    if raised(fit_and_evaluate, Exception):
        return
    sigma = np.asarray(results["fitted"].params["sigma"], dtype=float)
    logpdf = float(np.asarray(results["logpdf"]).item())
    finite_sigma = bool(np.all(np.isfinite(sigma)))
    smallest = (
        float(np.linalg.eigvalsh(0.5 * (sigma + sigma.T)).min())
        if finite_sigma
        else float("nan")
    )
    singular = finite_sigma and smallest < 1e-10
    assert not (singular and np.isfinite(logpdf)), (
        f"mvt_normal.fit on exactly collinear data: Σ has the eigenvalue "
        f"{smallest!r}, and the log-density of the first observation is "
        f"{logpdf!r}"
    )


@known_defect("B7-5")
def test_b7_5_skewed_t_nu_derivative():
    """The ν-derivative of the skewed-t log-density at γ = 0.

    B7-5: ``jax.grad`` of the summed ``mvt_skewed_t.logpdf`` with respect to ν, at
    γ = 0 exactly, is −1.693198 on the case of the status audit of December 2026:
    d = 3, ν = 5.5, μ = (0.2, −0.1, 0.5), Σ = [[1, 0.3, −0.2], [0.3, 1.5, 0.4],
    [−0.2, 0.4, 0.8]] and four points. Its root cause is B7-4, the order-derivative
    of the Bessel function K at small argument, and the test passes when that is
    corrected: with the derivative of ``log_kv``'s own small-argument formula put in
    its place in memory, the library's derivative is the Student-t score below to
    6e-14. At γ = 0 the skewed-t law is the multivariate Student-t law for every ν,
    so the correct derivative is the Student-t score summed over the points,

        Σ [½ψ((ν + d)/2) − ½ψ(ν/2) − d/(2ν) − ½ log(1 + Q/ν)
           + (ν + d)Q/(2ν²(1 + Q/ν))],

    with Q = (x − μ)ᵀΣ⁻¹(x − μ), which is −0.042342 here. The test checks first
    that a central difference (step 1e-5) of ``scipy.stats.multivariate_t``'s
    log-density agrees with it within 1e-6. With γ = s(1, −0.5, 0.25) and s from
    1e-9 to 0.5, the library's derivative agrees with a central difference of its
    own log-density within 6e-9; at s = 1e-12 it is −0.093807. Relative tolerance
    1e-6.
    """
    nu = 5.5
    mu = np.array([0.2, -0.1, 0.5])
    sigma = np.array([[1.0, 0.3, -0.2], [0.3, 1.5, 0.4], [-0.2, 0.4, 0.8]])
    x = np.array(
        [[0.1, 0.2, 0.3], [1.5, -0.7, 0.2], [-2.0, 1.0, 3.0], [0.2, -0.1, 0.5]]
    )
    d = x.shape[1]
    diff = x - mu
    q = np.einsum("ni,ij,nj->n", diff, np.linalg.inv(sigma), diff)
    score = float(
        np.sum(
            0.5 * scipy.special.digamma(0.5 * (nu + d))
            - 0.5 * scipy.special.digamma(0.5 * nu)
            - d / (2.0 * nu)
            - 0.5 * np.log1p(q / nu)
            + (nu + d) * q / (2.0 * nu**2 * (1.0 + q / nu))
        )
    )
    step = 1e-5

    def scipy_loglik(df: float) -> float:
        law = scipy.stats.multivariate_t(loc=mu, shape=sigma, df=df)
        return float(np.sum(law.logpdf(x)))

    difference = (scipy_loglik(nu + step) - scipy_loglik(nu - step)) / (2.0 * step)
    _require_finite(np.array([score, difference]), "the score and the difference")
    _require(
        abs(difference - score) < 1e-6,
        f"the closed-form score {score!r} and scipy's central difference "
        f"{difference!r} differ by more than 1e-6",
    )

    def loglik(df: jax.Array) -> jax.Array:
        params = {
            "nu": df,
            "mu": jnp.asarray(mu).reshape(d, 1),
            "gamma": jnp.zeros((d, 1)),
            "sigma": jnp.asarray(sigma),
        }
        return jnp.sum(mvt_skewed_t.logpdf(jnp.asarray(x), params=params))

    derivative = float(jax.grad(loglik)(jnp.asarray(nu)))
    _require_finite(derivative, "the derivative")
    np.testing.assert_allclose(
        derivative,
        score,
        rtol=1e-6,
        err_msg="the ν-derivative of the summed mvt_skewed_t.logpdf at γ = 0",
    )


# ---------------------------------------------------------------------------
# Time series
# ---------------------------------------------------------------------------

# The EGARCH(1, 1) case of the status audit of December 2026: the parameters, the
# terminal state (z_n, log σ²_n) at the end of its series, and eight uniforms.
_EGARCH = {"omega": -0.02, "alpha": -0.10, "gamma": 0.20, "beta": 0.95}
_EGARCH_LAST = (-0.6133441464907154, 0.4203418666962491)
_EGARCH_UNIFORMS = [0.02, 0.5, 0.97, 0.10, 0.80, 0.30, 0.995, 0.01]
# The mean part of the joint model, chosen here: φ, μ and the last value y_n.
_JOINT_MEAN = (0.3, 0.1, 0.25)


def _egarch_documented(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Roll the documented EGARCH(1, 1) recursion, in NumPy.

    The recursion that ``copulax.timeseries`` documents, with α the leverage and γ
    the size coefficient, is

        log σ²_t = ω + α z_{t−1} + γ(|z_{t−1}| − E|z|) + β log σ²_{t−1},
        ε_t = σ_t z_t,

    with E|z| = √(2/π) for normal innovations. It starts from ``_EGARCH_LAST``
    with the parameters ``_EGARCH``.

    Parameters
    ----------
    z : numpy.ndarray
        The standardised innovations z_1, …, z_h.

    Returns
    -------
    tuple of numpy.ndarray
        The innovations ε_1, …, ε_h and the variances σ²_1, …, σ²_h.
    """
    p = _EGARCH
    z_last, log_var_last = _EGARCH_LAST
    eps, variances = [], []
    for z_t in np.asarray(z, dtype=float):
        log_var = (
            p["omega"]
            + p["alpha"] * z_last
            + p["gamma"] * (abs(z_last) - np.sqrt(2.0 / np.pi))
            + p["beta"] * log_var_last
        )
        eps.append(np.exp(0.5 * log_var) * z_t)
        variances.append(np.exp(log_var))
        z_last, log_var_last = z_t, log_var
    return np.array(eps), np.array(variances)


def _egarch_model() -> EGARCH:
    """Return the EGARCH(1, 1) model of ``_EGARCH``, built from its parameters.

    The residual law is ``normal``, and the terminal state is ``_EGARCH_LAST``, so
    that ``forecast`` and ``rvs`` need no fit.

    Returns
    -------
    EGARCH
        The model.
    """
    return EGARCH(
        p=1,
        q=1,
        residual_dist=normal,
        omega=_EGARCH["omega"],
        alpha=[_EGARCH["alpha"]],
        gamma=[_EGARCH["gamma"]],
        beta=[_EGARCH["beta"]],
        residual_params={},
        terminal_state=EGARCHTerminalState(
            z_lags=jnp.asarray([_EGARCH_LAST[0]]),
            log_var_lags=jnp.asarray([_EGARCH_LAST[1]]),
        ),
    )


def _joint_egarch_model() -> ArmaGarch:
    """Return the AR(1)-EGARCH(1, 1) model, built from its parameters.

    The mean is y_t = μ + φ(y_{t−1} − μ) + ε_t with (φ, μ, y_n) = ``_JOINT_MEAN``,
    and the variance part is that of ``_egarch_model``, with its terminal state.

    Returns
    -------
    ArmaGarch
        The model.
    """
    phi, mu, y_last = _JOINT_MEAN
    return ArmaGarch(
        (1, 0),
        EGARCH,
        (1, 1),
        residual_dist=normal,
        phi=[phi],
        theta=[],
        mu=mu,
        var_params={
            "omega": _EGARCH["omega"],
            "alpha": [_EGARCH["alpha"]],
            "gamma": [_EGARCH["gamma"]],
            "beta": [_EGARCH["beta"]],
        },
        residual_params={},
        terminal_state=ArmaGarchTerminalState(
            y_lags=jnp.asarray([y_last]),
            eps_lags=jnp.zeros((0,)),
            var_state=(jnp.asarray([_EGARCH_LAST[0]]), jnp.asarray([_EGARCH_LAST[1]])),
        ),
    )


def _assert_documented_one_step_variance(model: EGARCH | ArmaGarch, call: str) -> None:
    """Assert that a model's one-step analytical forecast is the documented variance.

    The expected value is the next variance of the documented EGARCH recursion
    (:func:`_egarch_documented`) after the terminal state of the audit's case;
    relative tolerance 1e-12. Both values pass through :func:`_require_finite`.

    Parameters
    ----------
    model : EGARCH or ArmaGarch
        A fitted model with an EGARCH(1, 1) variance, the audit's parameters and
        that terminal state: ``_egarch_model()`` or ``_joint_egarch_model()``.
    call : str
        The call, for the assertion's message.
    """
    _, variances = _egarch_documented(np.zeros(1))
    expected = float(variances[0])
    _require_finite(expected, "the documented one-step variance")
    result = jax.block_until_ready(model.forecast(1, method="analytical"))
    observed = float(np.asarray(result["variance"])[0])
    _require_finite(observed, "the forecast")
    np.testing.assert_allclose(observed, expected, rtol=1e-12, err_msg=call)


@known_defect("D-4a-18a")
def test_d_4a_18a_egarch_analytical_forecast():
    """The one-step analytical forecast of the EGARCH model.

    D-4a-18a: ``EGARCH.forecast(1, method="analytical")`` exchanges α and γ: it
    multiplies |z_n| − E|z| by α and z_n by γ. The correct forecast is the next
    variance of the documented recursion (``_egarch_documented``), which the fit's
    likelihood follows (the status audit of December 2026 found the conditional
    variances of the fit's recursion equal to a NumPy roll of the documented one
    to 1e-14). The model is built from the audit's parameters, ω = −0.02,
    α = −0.10, γ = 0.20, β = 0.95 with normal innovations, and from the terminal
    state at the end of its series, z_n = −0.613344, log σ²_n = 0.420342. The
    correct value is exp(ω + α z_n + γ(|z_n| − √(2/π)) + β log σ²_n) =
    1.4974311977; today it is 1.3166754821, the value with α and γ exchanged.
    Relative tolerance 1e-12.
    """
    _assert_documented_one_step_variance(
        _egarch_model(), "EGARCH.forecast(1, method='analytical')['variance']"
    )


@known_defect("D-4a-18b")
@pytest.mark.parametrize(
    "path",
    ["rvs", "forecast", pytest.param("refit", marks=pytest.mark.heavy)],
)
def test_d_4a_18b_egarch_simulation_paths(path):
    """The paths that the EGARCH model simulates.

    D-4a-18b: ``EGARCH.rvs`` and ``EGARCH.forecast(method="simulation")`` roll the
    recursion with α and γ exchanged. The model is the one of the test of
    D-4a-18a. The correct paths are those of the documented recursion
    (``_egarch_documented``), and a fit to them recovers α and γ in their places.
    The cases:

    * ``rvs``: ``rvs(u=U)`` with the eight uniforms U of the status audit of
      December 2026, whose innovations are Φ⁻¹(U). The correct path is the
      documented roll, from −2.513164 to −3.167436; today the largest
      difference from it is 1.1146, and the path equals the roll with α and γ
      exchanged to 4e-15. Absolute and relative tolerance 1e-12.
    * ``forecast``: the paths of ``forecast(8, method="simulation", u=U)``, which
      are those of ``rvs(u=U)`` today; as for ``rvs``.
    * ``refit``: a fit of EGARCH(1, 1) with normal innovations and
      ``maxiter=600`` to 6,000 draws of ``rvs`` with the key ``PRNGKey(3)``, the
      audit's seed. The fit must return α and γ unexchanged, asserted as
      α̂ < 0.05 < γ̂, the midpoint of the true α = −0.10 and γ = 0.20. Today it
      returns α̂ = 0.2042 and γ̂ = −0.0883, with converged False. With the
      simulation corrected in memory (α and γ put in their documented places in
      the roll) and nothing else changed, it returns α̂ = −0.1187 and γ̂ = 0.1953
      with standard errors 0.0093 and 0.0155 (the fit's own) and converged True,
      so that the midpoint lies 18 and 9 standard errors from the two estimates.
      Since the draws today are those of the defect itself, on which the fit
      does not converge, the test silences the library's ``ConvergenceWarning``
      around it.
    """
    model = _egarch_model()
    if path == "refit":
        draws = np.ravel(
            np.asarray(model.rvs(size=(1, 6000), key=jax.random.PRNGKey(3)))
        )
        _require_finite(draws, "the draws")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            fitted = jax.block_until_ready(
                EGARCH(p=1, q=1, residual_dist=normal).fit(
                    jnp.asarray(draws), maxiter=600
                )
            )
            jax.effects_barrier()
        alpha = float(np.asarray(fitted.params["alpha"])[0])
        gamma_hat = float(np.asarray(fitted.params["gamma"])[0])
        _require_finite(np.array([alpha, gamma_hat]), "the fitted α and γ")
        midpoint = 0.5 * (_EGARCH["alpha"] + _EGARCH["gamma"])
        assert alpha < midpoint < gamma_hat, (
            f"EGARCH fit to 6,000 draws of rvs: α {alpha:.4f} and γ {gamma_hat:.4f}, "
            f"for the true α {_EGARCH['alpha']} and γ {_EGARCH['gamma']}"
        )
        return
    u = jnp.asarray(_EGARCH_UNIFORMS)
    expected, _ = _egarch_documented(scipy.stats.norm.ppf(_EGARCH_UNIFORMS))
    _require_finite(expected, "the documented path")
    if path == "rvs":
        observed = np.asarray(model.rvs(u=u))
    else:
        result = jax.block_until_ready(
            model.forecast(len(_EGARCH_UNIFORMS), method="simulation", u=u)
        )
        observed = np.ravel(np.asarray(result["paths"]))
    _require_finite(observed, "the simulated path")
    _require(
        observed.shape == expected.shape,
        f"the EGARCH path through {path} has shape {observed.shape}, the "
        f"documented one {expected.shape}",
    )
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=1e-12,
        atol=1e-12,
        err_msg=f"EGARCH path through {path}, against the documented recursion",
    )


@known_defect("D-4a-18c")
def test_d_4a_18c_joint_egarch_forecast():
    """The one-step analytical forecast of the joint model with EGARCH variance.

    D-4a-18c: ``ArmaGarch(var_model=EGARCH).forecast(1, method="analytical")``
    exchanges α and γ in the variance, as the standalone model of D-4a-18a does.
    The model is the AR(1) mean φ = 0.3, μ = 0.1 with last value 0.25 (chosen
    here; the variance does not depend on it) and the EGARCH(1, 1) part of the
    test of D-4a-18a, with its terminal state. The correct variance is that of the
    documented recursion, 1.4974311977; today it is 1.3166754821. Relative
    tolerance 1e-12.
    """
    _assert_documented_one_step_variance(
        _joint_egarch_model(), "ArmaGarch(var_model=EGARCH).forecast(1)['variance']"
    )


@known_defect("D-4a-18d")
@pytest.mark.parametrize("path", ["rvs", "forecast"])
def test_d_4a_18d_joint_egarch_simulation(path):
    """The paths that the joint model with EGARCH variance simulates.

    D-4a-18d: ``ArmaGarch(var_model=EGARCH).rvs`` rolls the variance with α and γ
    exchanged, and ``forecast(method="simulation", u=U)`` returns the paths of
    ``rvs(u=U)``. The model is that of the test of D-4a-18c. The correct path
    is the documented recursion (``_egarch_documented``) under the mean
    y_t = μ + φ(y_{t−1} − μ) + ε_t, with the innovations Φ⁻¹(U) of the eight
    uniforms U of the status audit of December 2026. The cases are ``rvs(u=U)``
    and the paths of ``forecast(8, method="simulation", u=U)``; today each
    differs from the correct path by up to 1.0882. Absolute and relative
    tolerance 1e-12.
    """
    phi, mu, y_last = _JOINT_MEAN
    eps, _ = _egarch_documented(scipy.stats.norm.ppf(_EGARCH_UNIFORMS))
    expected = []
    for eps_t in eps:
        y_last = mu + phi * (y_last - mu) + eps_t
        expected.append(y_last)
    expected = np.array(expected)
    _require_finite(expected, "the documented path")
    model = _joint_egarch_model()
    u = jnp.asarray(_EGARCH_UNIFORMS)
    if path == "rvs":
        observed = np.asarray(model.rvs(u=u))
    else:
        result = jax.block_until_ready(
            model.forecast(len(_EGARCH_UNIFORMS), method="simulation", u=u)
        )
        observed = np.ravel(np.asarray(result["paths"]))
    _require_finite(observed, "the simulated path")
    _require(
        observed.shape == expected.shape,
        f"the ArmaGarch(var_model=EGARCH) path through {path} has shape "
        f"{observed.shape}, the documented one {expected.shape}",
    )
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=1e-12,
        atol=1e-12,
        err_msg=f"ArmaGarch(var_model=EGARCH) path through {path}",
    )


# The GARCH(1, 1) law of the probes of the status audit of December 2026 that
# simulate their own series: ω = 0.05, α = 0.10, β = 0.85, and 2,000 observations.
_GARCH_TRUTH = (0.05, 0.10, 0.85)
_GARCH_SIZE = 2000


def _garch11_path(
    z: np.ndarray,
    law: tuple[float, float, float] = _GARCH_TRUTH,
    first_variance: float | None = None,
) -> np.ndarray:
    """Roll a GARCH(1, 1) recursion over given innovations.

    The recursion is σ²_t = ω + α ε²_{t−1} + β σ²_{t−1} and ε_t = σ_t z_t, as the
    probes of the status audit of December 2026 simulate it.

    Parameters
    ----------
    z : numpy.ndarray
        The standard normal innovations z_1, …, z_n.
    law : tuple of float
        (ω, α, β); by default ``_GARCH_TRUTH``.
    first_variance : float, optional
        σ²_1; by default the unconditional variance ω / (1 − α − β).

    Returns
    -------
    numpy.ndarray
        The series ε_1, …, ε_n.
    """
    omega, alpha, beta = law
    variance = (
        omega / (1.0 - alpha - beta) if first_variance is None else first_variance
    )
    eps = np.empty(len(z))
    for t, z_t in enumerate(np.asarray(z, dtype=float)):
        if t > 0:
            variance = omega + alpha * eps[t - 1] ** 2 + beta * variance
        eps[t] = np.sqrt(variance) * z_t
    return eps


def _garch11_loglik(theta: np.ndarray, y: np.ndarray) -> float:
    """Return the Gaussian log-likelihood of a GARCH(1, 1) with a constant mean.

    Written without the library: with e_t = y_t − μ, the conditional variances
    are s_1 = (1/n) Σ e_t² and s_t = ω + α e²_{t−1} + β s_{t−1}, rolled by
    ``scipy.signal.lfilter``, and the log-likelihood is
    −½ Σ (log(2π s_t) + e²_t / s_t). Its pre-sample variance is its own, so on a
    given series it differs slightly from the library's log-likelihood.

    Parameters
    ----------
    theta : numpy.ndarray
        The parameters (μ, ω, α, β).
    y : numpy.ndarray
        The series.

    Returns
    -------
    float
        The log-likelihood.
    """
    mu, omega, alpha, beta = theta
    e = np.asarray(y, dtype=float) - mu
    drive = np.concatenate([[0.0], omega + alpha * e[:-1] ** 2])
    variances, _ = scipy.signal.lfilter([1.0], [1.0, -beta], drive, zi=[np.mean(e**2)])
    return float(-0.5 * np.sum(np.log(2.0 * np.pi * variances) + e**2 / variances))


def _garch11_maximum(y: np.ndarray, *, mean: bool) -> float:
    """Return the maximum of :func:`_garch11_loglik` on a series, by L-BFGS-B.

    Parameters
    ----------
    y : numpy.ndarray
        The series.
    mean : bool
        Whether μ is estimated; if not, it is held at 0, as in ``GARCH``.

    Returns
    -------
    float
        The maximum over (μ, ω, α, β), or over (ω, α, β) at μ = 0.
    """

    def negative(free: np.ndarray) -> float:
        theta = free if mean else np.concatenate([[0.0], free])
        return -_garch11_loglik(theta, y)

    bounds = [(1e-8, None), (0.0, 1.0), (0.0, 1.0)]
    start = [0.05, 0.1, 0.8]
    if mean:
        bounds = [(None, None), *bounds]
        start = [float(np.mean(y)), *start]
    result = scipy.optimize.minimize(
        negative,
        start,
        method="L-BFGS-B",
        bounds=bounds,
        options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 10000},
    )
    _require(bool(result.success), f"L-BFGS-B did not converge: {result.message}")
    return float(-result.fun)


def _location_series() -> np.ndarray:
    """Return the series of D-4a-19, as the status audit of December 2026 drew it.

    Returns
    -------
    numpy.ndarray
        :func:`_garch11_path` on 2,000 standard normals of NumPy seed 42.
    """
    return _garch11_path(np.random.default_rng(42).standard_normal(_GARCH_SIZE))


@cache
def _location_fit(shift: float) -> tuple[float, float, float, float, float, bool]:
    """Fit ARMA(0, 0) + GARCH(1, 1) to the series of D-4a-19 plus a constant.

    The model is ``ArmaGarch((0, 0), GARCH, (1, 1), residual_dist=normal)``, fitted
    with its defaults; the whole fitted model is read before anything is returned.
    The result is cached, so that the fit to the unshifted series is run once for
    the cases of the test.

    Parameters
    ----------
    shift : float
        The constant c added to the series.

    Returns
    -------
    tuple
        μ̂ − c, ω̂, α̂, β̂, the log-likelihood at the fit, and ``converged``.
    """
    y = jnp.asarray(_location_series() + shift)
    fitted = jax.block_until_ready(
        ArmaGarch((0, 0), GARCH, (1, 1), residual_dist=normal).fit(y)
    )
    variance = fitted.var_params
    return (
        float(np.asarray(fitted.mu)) - shift,
        _first(variance["omega"]),
        _first(variance["alpha"]),
        _first(variance["beta"]),
        float(fitted.loglikelihood(y)),
        bool(np.asarray(fitted.converged)),
    )


@known_defect("D-4a-19")
@pytest.mark.heavy
@pytest.mark.parametrize("shift", [10.0, 100.0])
def test_d_4a_19_joint_fit_location_shift(shift):
    """The joint ARMA(0, 0) + GARCH(1, 1) fit after a constant is added to the series.

    D-4a-19: the joint fit depends on the level of the series, and each of its
    fits reports converged True. Adding a constant c to the series moves only the
    level: the model's mean μ absorbs it and the residuals do not change, so the
    correct fit is equivariant: μ̂ − c, ω̂, α̂, β̂ and the log-likelihood are those of
    the fit at c = 0. The series is that of the status audit of December 2026,
    whose seed the test reproduces (:func:`_location_series`): GARCH(1, 1) with
    ω = 0.05, α = 0.10, β = 0.85, 2,000 observations. At c = 0 the fit returns
    μ̂ = −0.044791, ω̂ = 0.093646, α̂ = 0.122511, β̂ = 0.782968 and log-likelihood
    −2755.781414. The cases:

    * c = 10: today μ̂ − c = −0.045371, ω̂ = 0.169824, α̂ = 0.162625,
      β̂ = 0.665720 and log-likelihood −2769.580412, 13.80 below.
    * c = 100: today μ̂ − c = −0.049097, ω̂ = 0.383785, α̂ = 0.188712,
      β̂ = 0.420134 and log-likelihood −2794.851301, 39.07 below.

    All three fits report converged True. The log-likelihood the fit maximises
    is not equivariant: at the parameters of the fit at c = 0, with μ moved by c,
    the library's log-likelihood is −2755.781414 on the series, −2775.441174 on
    the series plus 10 and −2839.757482 on the series plus 100. With the
    variance's pre-sample state built from the centred series and nothing else
    changed, the three fits agree to 5.1e-9, the log-likelihoods to 5e-13.
    Absolute tolerance 1e-6.

    The fit at c = 0 is the reference, and it is tied to a maximum computed
    without the library: :func:`_garch11_loglik` at its parameters must be within
    0.01 of that function's maximum (:func:`_garch11_maximum`, −2755.795642). It
    is 3.1e-4 below; at the parameters of the fits at c = 10 and c = 100, moved
    back by c, the same function is 3.24 and 18.25 below. Each fit costs about
    1 s, and the first about 9 s, the time to compile.
    """
    series = _location_series()
    maximum = _garch11_maximum(series, mean=True)
    base = _location_fit(0.0)
    expected = np.array(base[:5])
    _require_finite(maximum, "SciPy's maximum of the log-likelihood")
    _require_finite(expected, "the fit at c = 0")
    at_fit = _garch11_loglik(expected[:4], series)
    _require_finite(at_fit, "the log-likelihood without the library at the fit")
    shortfall = maximum - at_fit
    _require(
        shortfall <= 0.01,
        f"the fit at c = 0 is {shortfall:.3g} below SciPy's maximum",
    )
    shifted = _location_fit(shift)
    observed = np.array(shifted[:5])
    _require_finite(observed, f"the fit at c = {shift}")
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=0.0,
        atol=1e-6,
        err_msg=(
            f"(μ̂ − c, ω̂, α̂, β̂, log-likelihood) of the joint fit at c = {shift} "
            f"(converged {shifted[5]}) against c = 0 (converged {base[5]})"
        ),
    )


@known_defect("D-4a-20")
@pytest.mark.heavy
@pytest.mark.parametrize(
    ("seed", "size", "maxiter"),
    [
        pytest.param(306, 400, None, id="seed306-n400"),
        pytest.param(311, 600, 500, id="seed311-n600"),
    ],
)
def test_d_4a_20_arma_zero_standard_errors(seed, size, maxiter):
    """The standard errors of an ARMA(1, 1) fit to white noise.

    D-4a-20: ``ARMA.fit().standard_errors_`` is the square root of the
    covariance's diagonal clamped at 0, so that a negative variance becomes a
    standard error of exactly 0, with no warning. A negative variance has no
    standard error: the correct value is NaN, the library's signal for a value it
    cannot compute, and in no case exactly 0, with or without a warning. White
    noise fitted by ARMA(1, 1) gives such variances: φ and θ nearly cancel and
    the observed information is indefinite. Each series is standard normal draws
    of NumPy's generator with a seed of the status audit of December 2026, which
    the test reproduces. The cases:

    * seed 306, 400 draws, the default fit: one of the 15 of the audit's 48
      seeds, 300 to 347 at this size, whose fit has a standard error of exactly
      0. Today the fit reports converged True; the variances of φ and θ are
      −1.5976 and −1.5921, and their standard errors 0 and 0.
    * seed 311, 600 draws, ``maxiter=500``: today the fit reports converged True
      (gradient norm 4.6e-5); the variances of φ and θ are −4.9426 and −5.2091,
      and their standard errors 0 and 0.

    A NaN passes; a standard error of exactly 0 fails.
    """
    y = jnp.asarray(np.random.default_rng(seed).standard_normal(size))
    options = {} if maxiter is None else {"maxiter": maxiter}
    fitted = jax.block_until_ready(
        ARMA(p=1, q=1, residual_dist=normal).fit(y, **options)
    )
    leaves = jax.tree_util.tree_leaves_with_path(fitted.standard_errors_)
    # NaN compares unequal to 0, so a NaN standard error passes.
    zero = [
        jax.tree_util.keystr(path)
        for path, value in leaves
        if np.any(np.asarray(value) == 0.0)
    ]
    variances = np.round(np.diag(np.asarray(fitted.cov_matrix_)), 4).tolist()
    assert not zero, (
        f"ARMA(1, 1) fit to {size} draws of seed {seed} (converged "
        f"{bool(np.asarray(fitted.converged))}): standard errors of exactly 0 at "
        f"{zero}, with the covariance's diagonal {variances}"
    )


@known_defect("D-4a-21")
@pytest.mark.heavy
def test_d_4a_21_ma_fit_invertibility_boundary():
    """The MA(1) fit to a series whose θ is near the invertibility boundary.

    D-4a-21: ``ARMA(p=0, q=1).fit`` ends at θ = ±0.999999 with log-likelihood
    −inf for about 5 to 7% of series, and most such fits report converged True.
    The series is that of the status audit of December 2026: an MA(1) with
    θ = −0.95, μ = 0.5 and σ = 1, the 500 observations after a burn-in of 1,000
    of NumPy's generator with seed 6, which the test reproduces. On it the
    conditional-sum-of-squares estimate, computed by L-BFGS-B, is θ = −0.9471,
    σ = 1.0311, with log-likelihood −724.8007, and statsmodels' exact maximum
    likelihood gives θ = −0.9487. The correct fit has a finite log-likelihood and
    an invertible θ̂, strictly inside the box |θ| ≤ 0.999999 to which the library
    confines θ. Today it returns θ = 0.999999, σ = inf and log-likelihood −inf,
    and reports converged True with gradient norm 0.
    """
    e = np.random.default_rng(6).standard_normal(1500)
    x = np.zeros(1500)
    x[1:] = e[1:] - 0.95 * e[:-1]
    y = jnp.asarray(x[1000:] + 0.5)
    fitted = jax.block_until_ready(ARMA(p=0, q=1, residual_dist=normal).fit(y))
    theta = _first(fitted.theta)
    loglik = float(fitted.loglikelihood(y))
    # The assertion itself handles a non-finite log-likelihood or θ̂.
    assert np.isfinite(loglik) and abs(theta) < 0.999999, (
        f"MA(1) fit: θ {theta}, σ {float(np.asarray(fitted.sigma_eps))}, "
        f"log-likelihood {loglik}, converged {bool(np.asarray(fitted.converged))}"
    )


@known_defect("D-4a-22")
@pytest.mark.heavy
@pytest.mark.parametrize("seed", [6, 7])
def test_d_4a_22_garch_sample_init_converged(seed):
    """The GARCH(1, 1) fit started from the sample moments.

    D-4a-22: ``GARCH.fit(init="sample")`` reports converged True far below the
    maximum that the default start reaches. A fit that reports converged has
    reached the maximum, so the correct behaviour is: not converged True with a
    log-likelihood more than 0.1 below that of the default fit. The series are
    those of the status audit of December 2026: GARCH(1, 1) with ω = 0.05,
    α = 0.10, β = 0.85 and 2,000 observations (:func:`_garch11_path`), on
    standard normals of NumPy's generator with the seeds of its probe, which the
    test reproduces. The cases:

    * seed 6: today the fit from the sample start ends at ω = 0.8778,
      α = 0.1055, β = 0.0000 with log-likelihood −2808.978969, 43.46 below the
      default fit's −2765.522665, and reports converged True.
    * seed 7: today it ends at ω = 0.7895, α = 0.1584, β = 0.0004 with
      log-likelihood −2752.276485, 73.93 below the default fit's −2678.351464,
      and reports converged True.

    The audit's figures, 42 and 73, are the same shortfalls in its own
    log-likelihood (:func:`_garch11_loglik` at μ = 0): 42.52 and 72.71. The
    audit's third seed, 5, is not a case: there the fit from the sample start
    reports converged False.

    The default fit is the reference, tied to a maximum computed without the
    library: :func:`_garch11_loglik` at its parameters, with μ = 0, must be within
    0.01 of that function's maximum over (ω, α, β) (:func:`_garch11_maximum`). It
    is 2.0e-3 below for seed 6 and 4.0e-3 below for seed 7; at the parameters of
    the fits from the sample start, 42.52 and 72.71 below.
    """
    eps = _garch11_path(np.random.default_rng(seed).standard_normal(_GARCH_SIZE))
    y = jnp.asarray(eps)
    default = jax.block_until_ready(GARCH(p=1, q=1, residual_dist=normal).fit(y))
    sample = jax.block_until_ready(
        GARCH(p=1, q=1, residual_dist=normal).fit(y, init="sample")
    )
    maximum = _garch11_maximum(eps, mean=False)
    estimate = np.array(
        [
            0.0,
            _first(default.omega),
            _first(default.alpha),
            _first(default.beta),
        ]
    )
    reference = float(default.loglikelihood(y))
    _require_finite(maximum, "SciPy's maximum of the log-likelihood")
    _require_finite(estimate, "the default fit")
    _require_finite(reference, "the default fit's log-likelihood")
    at_fit = _garch11_loglik(estimate, eps)
    _require_finite(at_fit, "the log-likelihood without the library at the fit")
    shortfall = maximum - at_fit
    _require(
        shortfall <= 0.01,
        f"the default fit is {shortfall:.3g} below SciPy's maximum",
    )
    converged = bool(np.asarray(sample.converged))
    observed = float(sample.loglikelihood(y))
    # Written so that a non-finite log-likelihood with converged True fails.
    assert not converged or observed >= reference - 0.1, (
        f"GARCH(1, 1) fit from the sample start, seed {seed}: converged True with "
        f"log-likelihood {observed:.6f}, {reference - observed:.2f} below the "
        f"default fit's {reference:.6f}"
    )


@known_defect("D-4a-23")
def test_d_4a_23_joint_igarch_parameter_count():
    """The parameter count, AIC and BIC of the joint model with IGARCH variance.

    D-4a-23: ``ArmaGarch((1, 1), IGARCH, (1, 1), residual_dist=normal)`` counts six
    parameters, φ, θ, μ, ω, α and β, but under IGARCH β = 1 − α is not free, so
    the count is 5 and AIC and BIC are too high. The count 5 is rugarch's for
    this model: on the series of the test suite's rugarch reference
    ``arma11_igarch11_normal`` (2,000 observations), its AIC and BIC imply
    k = (AIC + 2 LL) / 2 = 5 and k = (BIC + 2 LL) / ln n = 5, both to 5e-13,
    which the test requires to 1e-6. The model is built from rugarch's estimates
    on that series (φ = 0.4736, θ = 0.3364, μ = 0.0332, ω = 0.02421, α = 0.12469,
    β = 0.87531), with no fit, and the library's log-likelihood there is
    LL = −4023.752311. The correct values are n_params = 5, AIC = 10 − 2 LL =
    8057.504621 and BIC = 5 ln n − 2 LL = 8085.509133; today they are 6,
    8059.504621 and 8093.110036. Relative tolerance 1e-12.
    """
    record = RUGARCH_REFERENCE["arma11_igarch11_normal"]
    size = len(record["y"])
    implied = (
        (record["aic"] + 2.0 * record["loglikelihood"]) / 2.0,
        (record["bic"] + 2.0 * record["loglikelihood"]) / np.log(size),
    )
    _require(
        bool(np.allclose(implied, 5.0, rtol=0.0, atol=1e-6)),
        f"rugarch's AIC and BIC imply k = {implied}",
    )
    params = record["params"]
    model = ArmaGarch(
        (1, 1),
        IGARCH,
        (1, 1),
        residual_dist=normal,
        phi=params["phi"],
        theta=params["theta"],
        mu=params["mu"],
        var_params={
            "omega": params["omega"],
            "alpha": params["alpha"],
            "beta": params["beta"],
        },
        residual_params={},
    )
    y = jnp.asarray(record["y"])
    loglik = float(model.loglikelihood(y))
    _require_finite(loglik, "the log-likelihood at rugarch's estimates")
    expected = np.array([5.0, 10.0 - 2.0 * loglik, 5.0 * np.log(size) - 2.0 * loglik])
    observed = np.array(
        [float(model.n_params), float(model.aic(y)), float(model.bic(y))]
    )
    _require_finite(observed, "n_params, AIC and BIC")
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=1e-12,
        err_msg="n_params, aic and bic of ArmaGarch((1, 1), IGARCH, (1, 1))",
    )


def _return_scale_series() -> np.ndarray:
    """Return the series of D-4a-24, as the status audit of December 2026 drew it.

    The audit drew two GARCH(1, 1) series of 2,000 observations
    (:func:`_garch11_path`) from one NumPy generator with seed 5: the first at
    unit scale, then this one, multiplied by 0.01.

    Returns
    -------
    numpy.ndarray
        The series.
    """
    rng = np.random.default_rng(5)
    rng.standard_normal(_GARCH_SIZE)
    return 0.01 * _garch11_path(rng.standard_normal(_GARCH_SIZE))


def _garch11_standard_errors(estimate: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return classic standard errors of (ω, α, β) at μ = 0, without the library.

    They are the square roots of the diagonal of (−H)⁻¹, where H is the Hessian of
    :func:`_garch11_loglik` at μ = 0, taken by central differences with steps of
    1e-4 times each parameter.

    Parameters
    ----------
    estimate : numpy.ndarray
        The estimates (ω, α, β).
    y : numpy.ndarray
        The series.

    Returns
    -------
    numpy.ndarray
        The standard errors of ω, α and β.
    """

    def loglik(free: np.ndarray) -> float:
        return _garch11_loglik(np.concatenate([[0.0], free]), y)

    estimate = np.asarray(estimate, dtype=float)
    steps = 1e-4 * np.abs(estimate)
    hessian = np.empty((3, 3))
    for i, j in np.ndindex(3, 3):
        total = 0.0
        for sign_i, sign_j in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            point = estimate.copy()
            point[i] += sign_i * steps[i]
            point[j] += sign_j * steps[j]
            total += sign_i * sign_j * loglik(point)
        hessian[i, j] = total / (4.0 * steps[i] * steps[j])
    return np.sqrt(np.diag(np.linalg.inv(-hessian)))


#: Body of the snippets of D-4a-24: the default GARCH(1, 1) fit to the series that
#: ``SERIES`` returns, with the dtype of the series and the estimates and standard
#: errors of ω, α and β in ``result``.
_RETURN_SCALE_FIT_BODY = """\
import jax
import jax.numpy as jnp
import numpy as np

y = jnp.asarray(SERIES())
fitted = jax.block_until_ready(GARCH(p=1, q=1, residual_dist=normal).fit(y))
names = ("omega", "alpha", "beta")
errors = fitted.standard_errors_
result = {
    "dtype": str(y.dtype),
    "estimate": [float(np.ravel(np.asarray(getattr(fitted, k)))[0]) for k in names],
    "errors": [float(np.ravel(np.asarray(errors[k]))[0]) for k in names],
}
"""


def _return_scale_fit_snippet(*, enable_x64_after_import: bool) -> str:
    """Return the source of a snippet of D-4a-24 for ``run_isolated``.

    The snippet imports the library, enables 64-bit mode afterwards if asked,
    fits GARCH(1, 1) to :func:`_return_scale_series` and assigns the estimates and
    standard errors to ``result`` (``_RETURN_SCALE_FIT_BODY``). The helper's
    module and name are taken from the function object.

    Parameters
    ----------
    enable_x64_after_import : bool
        Whether 64-bit mode is enabled after ``import copulax``; run the snippet
        with ``x64=False`` if so, and with ``x64=True`` if not.

    Returns
    -------
    str
        The source of the snippet.
    """
    imports = (
        "import copulax\n"
        "from copulax.timeseries import GARCH\n"
        "from copulax.univariate import normal\n"
        f"from {_return_scale_series.__module__} import "
        f"{_return_scale_series.__name__} as SERIES\n"
    )
    return _snippet(
        imports,
        _RETURN_SCALE_FIT_BODY,
        enable_x64_after_import=enable_x64_after_import,
    )


@known_defect("D-4a-24")
@pytest.mark.heavy
def test_d_4a_24_garch_errors_import_order():
    """GARCH standard errors when 64-bit mode is enabled after ``import copulax``.

    D-4a-24: the condition-number threshold above which the standard errors'
    linear solve is declared singular, 0.1 / eps, is computed when the library
    is imported (``_COND_THRESHOLD``). If 64-bit mode is enabled after the
    import it keeps its float32 value, 8.39e5 instead of 4.50e14, and on
    return-scale data every standard error is NaN. The correct standard errors
    are finite and equal to those of a process that enables 64-bit mode first.
    The series is that of the status audit of December 2026
    (:func:`_return_scale_series`): GARCH(1, 1) with ω = 0.05, α = 0.10,
    β = 0.85 times 0.01, from NumPy seed 5, which the test reproduces. Each
    process fits GARCH(1, 1) with its defaults
    (:func:`_return_scale_fit_snippet` through ``run_isolated``), and both find
    ω = 5.2005e-6, α = 0.099849, β = 0.853255. With 64-bit mode enabled first the
    standard errors are 1.4892e-6, 0.016740 and 0.024832; with it enabled after
    the import, NaN, NaN and NaN. With the threshold recomputed after 64-bit mode
    is enabled, and nothing else changed, the second process returns the first's
    standard errors exactly. Relative tolerance 1e-12.

    The first process is the reference, tied to values computed without the
    library. Its estimates must be within 0.01 of the maximum of
    :func:`_garch11_loglik` at μ = 0 (:func:`_garch11_maximum`); they are 9.7e-5
    below it. Its standard errors must be within 1% of
    :func:`_garch11_standard_errors` at its estimates; they are 0.16% below,
    0.20% above and 0.13% above for ω, α and β (the values computed without the
    library move by 0.1% when the difference step is 1e-3 instead of 1e-4), and
    the error that the test of D-4b-5 measures in the IGARCH standard errors,
    18% on ω, lies outside it. Each process costs about 7 s.
    """
    after = run_isolated(
        _return_scale_fit_snippet(enable_x64_after_import=True), x64=False
    )
    first = run_isolated(
        _return_scale_fit_snippet(enable_x64_after_import=False), x64=True
    )
    for name, run in (("after import", after), ("first", first)):
        _require(
            run["dtype"] == "float64",
            f"the series with 64-bit mode enabled {name} is {run['dtype']}",
        )
    series = _return_scale_series()
    estimate = np.asarray(first["estimate"])
    expected = np.asarray(first["errors"])
    maximum = _garch11_maximum(series, mean=False)
    _require_finite(estimate, "the estimates with 64-bit mode enabled first")
    _require_finite(expected, "the standard errors with 64-bit mode enabled first")
    _require_finite(maximum, "SciPy's maximum of the log-likelihood")
    at_fit = _garch11_loglik(np.concatenate([[0.0], estimate]), series)
    _require_finite(at_fit, "the log-likelihood without the library at the fit")
    shortfall = maximum - at_fit
    _require(
        shortfall <= 0.01,
        f"the fit with 64-bit mode enabled first is {shortfall:.3g} below SciPy's "
        "maximum",
    )
    outside = _garch11_standard_errors(estimate, series)
    _require_finite(outside, "the standard errors computed without the library")
    _require(
        bool(np.all(np.abs(expected / outside - 1.0) <= 0.01)),
        f"the standard errors {expected.tolist()} with 64-bit mode enabled first "
        f"are more than 1% from {outside.tolist()}",
    )
    observed = np.asarray(after["errors"])
    # Written so that a NaN standard error fails.
    assert bool(
        np.all(np.isfinite(observed))
        and np.allclose(observed, expected, rtol=1e-12, atol=0.0)
    ), (
        "standard errors of (ω, α, β) with 64-bit mode enabled after import: "
        f"{observed.tolist()}, with it enabled first: {expected.tolist()}"
    )


def _importable(path: str) -> bool:
    """Return whether a dotted path names an attribute of an importable module.

    Parameters
    ----------
    path : str
        A path such as ``copulax.preprocessing.DataScaler``.

    Returns
    -------
    bool
        Whether the module before the last dot imports and has the last name.
    """
    module, _, name = path.rpartition(".")
    try:
        return hasattr(importlib.import_module(module), name)
    except ImportError:
        return False


def _warning_series() -> np.ndarray:
    """Return the series of D-4a-25, as the status audit of December 2026 drew it.

    It is an ARMA(1, 1) with φ = 0.6, θ = 0.3, μ = 0.4 and σ = 1: the 600
    observations after a burn-in of 300 of NumPy's generator with seed 1.

    Returns
    -------
    numpy.ndarray
        The series.
    """
    e = np.random.default_rng(1).standard_normal(900)
    x = np.zeros(900)
    for t in range(1, 900):
        x[t] = 0.6 * x[t - 1] + e[t] + 0.3 * e[t - 1]
    return x[300:] + 0.4


@known_defect("D-4a-25")
@pytest.mark.heavy
@pytest.mark.parametrize("model", ["ARMA", "GARCH", "ArmaGarch"])
def test_d_4a_25_fit_warning_scaler_path(model):
    """The path to ``DataScaler`` that the fit warnings name.

    D-4a-25: the two warnings of a time-series fit, ``ConvergenceWarning`` and
    ``DataScaleWarning``, advise rescaling the series with
    ``copulax.timeseries.DataScaler``, which does not exist; the class is
    ``copulax.preprocessing.DataScaler``. The correct text names ``DataScaler``
    by a path, and only by paths that import; a warning that names no path to it
    fails the test as well. Both warnings come from the fit's shared delivery, which the
    mean, variance and joint models each call; the cases are one model of each,
    ``ARMA(p=1, q=1)``, ``GARCH(p=1, q=1)`` and
    ``ArmaGarch((1, 1), GARCH, (1, 1))``, all with normal residuals. Each is
    fitted with ``maxiter=2``, too few steps to converge, to the series of the
    status audit of December 2026 (:func:`_warning_series`, whose seed the test
    reproduces) times 0.01, whose variance is outside the accepted range
    [0.1, 10000). Today each fit gives both warnings, and both name
    ``copulax.timeseries.DataScaler``.
    """
    _require(
        _importable("copulax.preprocessing.DataScaler"),
        "copulax.preprocessing.DataScaler does not import",
    )
    y = jnp.asarray(0.01 * _warning_series())
    models = {
        "ARMA": lambda: ARMA(p=1, q=1, residual_dist=normal),
        "GARCH": lambda: GARCH(p=1, q=1, residual_dist=normal),
        "ArmaGarch": lambda: ArmaGarch((1, 1), GARCH, (1, 1), residual_dist=normal),
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        jax.block_until_ready(models[model]().fit(y, maxiter=2))
        jax.effects_barrier()
    messages = {
        type(w.message).__name__: str(w.message)
        for w in caught
        if isinstance(w.message, (ConvergenceWarning, DataScaleWarning))
    }
    _require(
        set(messages) == {"ConvergenceWarning", "DataScaleWarning"},
        f"the fit of {model} gave the warnings {sorted(messages)}",
    )
    named = {
        kind: re.findall(r"copulax(?:\.\w+)*\.DataScaler", text)
        for kind, text in messages.items()
    }
    wrong = {
        kind: paths
        for kind, paths in named.items()
        if not paths or not all(_importable(path) for path in paths)
    }
    assert not wrong, f"{model} fit warnings name no importable DataScaler: {wrong}"


@known_defect("D-4b-4")
@pytest.mark.heavy
def test_d_4b_4_mcleod_li_degrees_freedom():
    """The squared-residual Ljung-Box test (McLeod-Li) in the ARMA diagnostics.

    D-4b-4: ``residual_diagnostics_["ljung_box_sq"]`` of a fitted ARMA(p, q) refers
    the Ljung-Box statistic Q of the squared standardised residuals at m = 10
    lags to χ² with m − p − q degrees of freedom. McLeod and Li (1983) show that
    this statistic is asymptotically χ² with m degrees of freedom, with no
    reduction for the estimated ARMA parameters; with m − p − q the test rejects
    23.5% of the time at a nominal 5% (in the 4,000 samples of 1,000 iid normals
    of the status audit of December 2026, against 5.0% with m). The correct
    bundle has dof 10 and the p-value of χ²_10 at Q. The fit is the audit's:
    ``ARMA(p=2, q=2)`` with ``maxiter=300`` on 400 iid standard normals of NumPy
    seed 5000, which the test reproduces. The 300 steps of the audit's case leave
    the fit with converged False, which the test does not depend on, so the test
    silences the library's ``ConvergenceWarning`` around the fit. Q = 11.299257,
    which the test recomputes from the fit's standardised residuals as
    n(n + 2) Σ_k r²_k / (n − k), with r_k the autocorrelations of the centred
    squares, and requires to agree to 1e-10; they agree to 2.2e-16, where the
    Box-Pierce form n Σ_k r²_k gives 11.0806 and the autocorrelations of the squares
    without centring give 464.50. χ²_10 gives the p-value 0.334683. Today the bundle
    has dof 6 and p-value 0.079556, that of χ²_6. Relative tolerance 1e-10.
    """
    y = jnp.asarray(np.random.default_rng(5000).standard_normal(400))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fitted = jax.block_until_ready(
            ARMA(p=2, q=2, residual_dist=normal).fit(y, maxiter=300)
        )
        jax.effects_barrier()
    bundle = fitted.residual_diagnostics_["ljung_box_sq"]
    squares = np.asarray(fitted.standardised_residuals(y)) ** 2
    centred = squares - np.mean(squares)
    size, lags = len(squares), 10
    lag = np.arange(1, lags + 1)
    autocorrelation = np.array(
        [np.sum(centred[k:] * centred[:-k]) for k in lag]
    ) / np.sum(centred**2)
    statistic = size * (size + 2) * np.sum(autocorrelation**2 / (size - lag))
    _require_finite(statistic, "Q of the squared standardised residuals")
    _require_finite(float(bundle["statistic"]), "the bundle's Q")
    _require(
        bool(np.isclose(float(bundle["statistic"]), statistic, rtol=1e-10, atol=0.0)),
        f"the bundle's Q {float(bundle['statistic'])} against {statistic}",
    )
    expected = np.array([lags, scipy.stats.chi2.sf(statistic, lags)])
    observed = np.array([float(bundle["dof"]), float(bundle["p_value"])])
    _require_finite(expected, "the degrees of freedom and p-value of χ²_10")
    _require_finite(observed, "the bundle's degrees of freedom and p-value")
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=1e-10,
        err_msg="dof and p_value of residual_diagnostics_['ljung_box_sq']",
    )


def _variance_probe_series(law: tuple[float, float, float]) -> np.ndarray:
    """Return a GARCH(1, 1) series as the status audit of December 2026 drew it.

    Its checks of the variance models rolled :func:`_garch11_path` with σ²_1 = 1
    over 4,500 standard normals of NumPy's generator with seed 1, and dropped the
    first 500.

    Parameters
    ----------
    law : tuple of float
        (ω, α, β).

    Returns
    -------
    numpy.ndarray
        The 4,000 observations.
    """
    z = np.random.default_rng(1).standard_normal(4500)
    return _garch11_path(z, law, first_variance=1.0)[500:]


@known_defect("D-4b-5")
@pytest.mark.heavy
def test_d_4b_5_igarch_constrained_standard_errors():
    """The standard errors of an IGARCH(1, 1) fit.

    D-4b-5: ``IGARCH`` imposes α + β = 1, but its standard errors invert the
    Hessian of the log-likelihood in (ω, α, β) as if β were free. The correct
    standard errors are those of the constrained model, whose free parameters
    are (ω, α): the inverse of the negative Hessian, in (ω, α), of the library's
    own log-likelihood with β = 1 − α, at the fit; β's standard error is α's,
    since β̂ = 1 − α̂. The test computes that Hessian with ``jax.hessian`` of
    ``IGARCH(...).loglikelihood`` built from (ω, α) and requires its standard
    errors to agree with those of the status audit of December 2026, ω 0.00548
    and α 0.00837, to the five decimals the audit gives. The series is the
    audit's (:func:`_variance_probe_series` with ω = 0.02, α = 0.10, β = 0.90,
    whose seed the test reproduces), fitted by
    ``IGARCH(p=1, q=1, residual_dist=normal)`` with ``maxiter=1000``: ω̂ = 0.021054,
    α̂ = 0.097082, converged True. The constrained standard errors are 0.0054797
    for ω and 0.0083722 for α and β; today the fit returns 0.0064863, 0.0089352
    and 0.0083737, 18% too large on ω and 7% on α. The library's log-likelihood
    built from the fitted parameters equals ``fitted.loglikelihood`` exactly, and
    the Hessian of the same function in (ω, α, β) reproduces today's standard
    errors to 5e-16, so the reference differs from today's value only by the
    constraint. Relative tolerance 1e-6.
    """
    y = jnp.asarray(_variance_probe_series((0.02, 0.10, 0.90)))
    fitted = jax.block_until_ready(
        IGARCH(p=1, q=1, residual_dist=normal).fit(y, maxiter=1000)
    )
    estimate = jnp.asarray(
        [
            _first(fitted.params["omega"]),
            _first(fitted.params["alpha"]),
        ]
    )

    def loglik(free: jax.Array) -> jax.Array:
        model = IGARCH(
            p=1,
            q=1,
            residual_dist=normal,
            omega=free[0],
            alpha=free[1:2],
            beta=1.0 - free[1:2],
            residual_params={},
        )
        return model.loglikelihood(y)

    hessian = np.asarray(jax.hessian(loglik)(estimate))
    _require_finite(hessian, "the Hessian in (ω, α)")
    constrained = np.sqrt(np.diag(np.linalg.inv(-hessian)))
    _require_finite(constrained, "the constrained standard errors")
    _require(
        bool(np.allclose(constrained, [0.00548, 0.00837], rtol=0.0, atol=5e-6)),
        f"the constrained standard errors {constrained.tolist()} against 0.00548 "
        "and 0.00837 of the status audit of December 2026",
    )
    expected = np.array([constrained[0], constrained[1], constrained[1]])
    errors = fitted.standard_errors_
    observed = np.array([_first(errors[k]) for k in ("omega", "alpha", "beta")])
    _require_finite(observed, "the fit's standard errors")
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=1e-6,
        err_msg="IGARCH standard errors of (ω, α, β) against the constrained ones",
    )


def _arma11_forecast_series() -> np.ndarray:
    """Return the series of D-4b-6a, as the status audit of December 2026 drew it.

    It is an ARMA(1, 1) with φ = 0.7, θ = 0.4, μ = −0.3 and σ = 1.2: the 1,500
    observations after a burn-in of 1,000 of NumPy's generator with seed 42.

    Returns
    -------
    numpy.ndarray
        The series.
    """
    e = np.random.default_rng(42).standard_normal(2500) * 1.2
    x = np.zeros(2500)
    for t in range(1, 2500):
        x[t] = 0.7 * x[t - 1] + e[t] + 0.4 * e[t - 1]
    return x[1000:] - 0.3


def _simulated_variance_error(paths: np.ndarray) -> float:
    """Return the standard error of the sample variance of simulated values.

    It is √(Var[(y − ȳ)²] / N) over the N values, the delta-method standard error
    of the sample variance.

    Parameters
    ----------
    paths : numpy.ndarray
        The N simulated values.

    Returns
    -------
    float
        The standard error.
    """
    squares = (paths - np.mean(paths)) ** 2
    return float(np.sqrt(np.var(squares) / len(paths)))


@known_defect("D-4b-6a")
def test_d_4b_6a_arma_forecast_variance_convention():
    """The ``"variance"`` of the ARMA forecast, analytical and simulated.

    D-4b-6a: ``ARMA.forecast`` reports under ``"variance"`` the per-step
    innovation variance σ² with ``method="analytical"`` and the variance of the
    simulated values y_{n+h}, the cumulative σ² Σ_{j<h} ψ²_j, with
    ``method="simulation"``. By the project's decision of 11 December 2026 the
    forecast's variance output is the conditional variance of the innovation at each
    step ahead, in the analytical and in the simulation method (rugarch's
    convention), so the simulated value must estimate the per-step σ² and agree with
    the analytical one at h = 10 within the Monte Carlo error. The model is
    that of the status audit of December 2026, ARMA(1, 1) with φ = 0.7, θ = 0.4,
    μ = −0.3, σ = 1.2, built from its parameters, with the terminal state of the
    audit's series (:func:`_arma11_forecast_series`, whose seed the test
    reproduces); the simulation draws 40,000 paths with ``PRNGKey(0)``. Today
    the analytical value is 1.44 = σ² and the simulated one 4.8622, against the
    cumulative closed form 4.8509 with ψ_0 = 1 and ψ_j = (φ + θ) φ^{j−1}
    (statsmodels 4.851).
    The tolerance is four standard errors of the simulated variance under the
    cumulative convention, 4 × 0.0343 from :func:`_simulated_variance_error` on the
    paths, which is wider than four under the per-step one (σ² √(2/N) = 0.0102):
    it is computed from what the simulation returns today and is the wider of the
    two, so it does not tighten when the repair changes what is returned.
    The analytical value is the reference, and it must equal the per-step closed
    form σ² to 1e-10, as it does today, and it lies 70% below the cumulative one,
    which the simulation estimates today. ``test_forecast_matches_rugarch``
    (``test_timeseries_arma_garch.py``) holds the joint model's analytical variance
    forecast at h = 1 to 20 to rugarch's per-step conditional variance (relative and
    absolute tolerance 2e-2, IGARCH 0.10 and 0.30); it passes today and after the
    repair.
    """
    model = ARMA(
        p=1,
        q=1,
        residual_dist=normal,
        phi=[0.7],
        theta=[0.4],
        mu=-0.3,
        sigma_eps=1.2,
        residual_params={},
    )
    state = model.terminal_state_from(jnp.asarray(_arma11_forecast_series()))
    analytical = jax.block_until_ready(model.forecast(10, last_state=state))
    simulated = jax.block_until_ready(
        model.forecast(
            10,
            method="simulation",
            n_paths=40000,
            key=jax.random.PRNGKey(0),
            last_state=state,
        )
    )
    psi = np.concatenate([[1.0], (0.7 + 0.4) * 0.7 ** np.arange(9)])
    closed = (1.44, 1.44 * np.sum(psi**2))
    reference = float(np.asarray(analytical["variance"])[9])
    _require_finite(reference, "the analytical variance at h = 10")
    _require(
        bool(np.isclose(reference, closed[0], rtol=1e-10, atol=0.0)),
        f"the analytical variance {reference} is not the per-step {closed[0]} (the "
        f"cumulative one is {closed[1]})",
    )
    paths = np.asarray(simulated["paths"])[:, 9]
    observed = float(np.asarray(simulated["variance"])[9])
    _require_finite(paths, "the simulated values at h = 10")
    _require_finite(observed, "the simulated variance at h = 10")
    error = _simulated_variance_error(paths)
    assert abs(observed - reference) <= 4.0 * error, (
        f'ARMA forecast "variance" at h = 10: analytical {reference:.4f}, '
        f"simulation {observed:.4f}, four standard errors {4.0 * error:.4f}"
    )


def _joint_forecast_series() -> np.ndarray:
    """Return the series of D-4b-6b, as the status audit of December 2026 drew it.

    It is the ARMA(1, 1) recursion y_t = 0.5 y_{t−1} + ε_t + 0.3 ε_{t−1} from
    y_0 = ε_0 = 0, driven by the GARCH(1, 1) series ε of
    :func:`_variance_probe_series` with ω = 0.05, α = 0.08, β = 0.87.

    Returns
    -------
    numpy.ndarray
        The 4,000 observations.
    """
    eps = _variance_probe_series((0.05, 0.08, 0.87))
    y = np.empty_like(eps)
    level, shock = 0.0, 0.0
    for t, eps_t in enumerate(eps):
        level = 0.5 * level + 0.3 * shock + eps_t
        shock = eps_t
        y[t] = level
    return y


@known_defect("D-4b-6b")
def test_d_4b_6b_joint_forecast_variance_convention():
    """The ``"variance"`` of the joint model's forecast, analytical and simulated.

    D-4b-6b: ``ArmaGarch.forecast`` splits as ``ARMA.forecast`` does (D-4b-6a):
    the analytical ``"variance"`` is the per-step E[σ²_{n+h}], the simulated one
    the variance of y_{n+h}, which accumulates the ψ-weighted variances of the
    earlier steps. By the project's decision of 11 December 2026 the forecast's
    variance output is the conditional variance of the innovation at each step
    ahead, in the analytical and in the simulation method (rugarch's convention),
    so the simulated value must estimate the per-step E[σ²_{n+h}] and agree with
    the analytical one at h = 10 within the Monte Carlo error. The model is that
    of the status audit of December 2026, ARMA(1, 1)
    with φ = 0.5, θ = 0.3, μ = 0 and GARCH(1, 1) with ω = 0.05, α = 0.08,
    β = 0.87, built from its parameters, with the terminal state of the audit's
    series (:func:`_joint_forecast_series`, whose seed the test reproduces); the
    simulation draws 100,000 paths with ``PRNGKey(1)``. Today the analytical
    values at h = 1, 2, 5 and 10 are 1.1833, 1.1742, 1.1493 and 1.1155, and the
    simulated ones 1.1833, 1.9389, 2.1282 and 2.0643, where the cumulative
    closed form below gives 1.1833, 1.9315, 2.1352 and 2.0745. The tolerance is
    four standard errors of the simulated variance at h = 10 under the
    cumulative convention, 4 × 0.0103 from :func:`_simulated_variance_error` on
    the paths, wider than four under the per-step one: it is computed from what the
    simulation returns today and is the wider of the two, so it does not tighten
    when the repair changes what is returned. The analytical value is the
    reference, and it must equal, to 1e-8, the per-step closed form, computed
    without the library from the one-step variance σ²_{n+1} that a NumPy roll of
    the model over the series gives: E[σ²_{n+h}] = 1 + 0.95^{h−1} (σ²_{n+1} − 1),
    which is 1.1155 at h = 10. The cumulative Σ_{j<h} ψ²_j E[σ²_{n+h−j}] with
    ψ_0 = 1 and ψ_j = 0.8 · 0.5^{j−1}, which the simulation estimates today, is
    2.0745 at h = 10. Today the analytical values equal the per-step closed form
    to 2.2e-16 at every h from 1 to 10, and at h = 10 lie 46% below the cumulative
    one. ``test_forecast_matches_rugarch`` (``test_timeseries_arma_garch.py``)
    holds the joint model's analytical variance forecast at h = 1 to 20 to
    rugarch's per-step conditional variance (relative and absolute tolerance 2e-2,
    IGARCH 0.10 and 0.30); it passes today and after the repair.
    """
    series = _joint_forecast_series()
    model = ArmaGarch(
        (1, 1),
        GARCH,
        (1, 1),
        residual_dist=normal,
        phi=[0.5],
        theta=[0.3],
        mu=0.0,
        var_params={"omega": 0.05, "alpha": [0.08], "beta": [0.87]},
        residual_params={},
    )
    state = model.terminal_state_from(jnp.asarray(series))
    analytical = jax.block_until_ready(
        model.forecast(10, method="analytical", last_state=state)
    )
    simulated = jax.block_until_ready(
        model.forecast(
            10,
            method="simulation",
            n_paths=100000,
            key=jax.random.PRNGKey(1),
            last_state=state,
        )
    )
    shock, variance = series[0], float(np.var(series))
    for t in range(1, len(series)):
        variance = 0.05 + 0.08 * shock**2 + 0.87 * variance
        shock = series[t] - 0.5 * series[t - 1] - 0.3 * shock
    next_variance = 0.05 + 0.08 * shock**2 + 0.87 * variance
    per_step = 1.0 + 0.95 ** np.arange(10) * (next_variance - 1.0)
    psi = np.concatenate([[1.0], 0.8 * 0.5 ** np.arange(9)])
    closed = (per_step[9], float(np.sum(psi**2 * per_step[::-1])))
    reference = float(np.asarray(analytical["variance"])[9])
    _require_finite(np.array(closed), "the closed forms at h = 10")
    _require_finite(reference, "the analytical variance at h = 10")
    _require(
        bool(np.isclose(reference, closed[0], rtol=1e-8, atol=0.0)),
        f"the analytical variance {reference} is not the per-step {closed[0]} (the "
        f"cumulative one is {closed[1]})",
    )
    paths = np.asarray(simulated["paths"])[:, 9]
    observed = float(np.asarray(simulated["variance"])[9])
    _require_finite(paths, "the simulated values at h = 10")
    _require_finite(observed, "the simulated variance at h = 10")
    error = _simulated_variance_error(paths)
    assert abs(observed - reference) <= 4.0 * error, (
        f'ArmaGarch forecast "variance" at h = 10: analytical {reference:.4f}, '
        f"simulation {observed:.4f}, four standard errors {4.0 * error:.4f}"
    )


# The fields of a fitted time-series model that describe its fit's convergence.
_CONVERGENCE_FIELDS = (
    "converged",
    "grad_norm",
    "n_iterations",
    "nan_encountered",
    "n_finite_candidates",
    "best_candidate",
)


@known_defect("D-4b-7")
@pytest.mark.heavy
@pytest.mark.parametrize("model", ["ARMA", "GARCH", "ArmaGarch"])
def test_d_4b_7_save_load_convergence_fields(model, tmp_path):
    """The convergence fields of a fitted time-series model after save and load.

    D-4b-7: ``save`` writes a fitted model without its convergence fields
    (``converged``, ``grad_norm``, ``n_iterations``, ``nan_encountered``,
    ``n_finite_candidates``, ``best_candidate``), and the model ``load`` returns
    has None in each. Correctly, the model that ``load`` returns has each equal
    to the original's. The cases are one model of each kind, with normal
    residuals: ``ARMA(p=1, q=0)``, ``GARCH(p=1, q=1)`` and
    ``ArmaGarch((1, 0), GARCH, (1, 1))``, fitted with ``maxiter=3`` to the
    series of the status audit of December 2026 for this defect
    (:func:`_variance_probe_series` with ω = 0.05, α = 0.08, β = 0.87, whose
    seed the test reproduces). Three steps, too few by design, leave the GARCH and
    joint fits with converged False, the value the audit saw lost, so the test
    silences the library's ``ConvergenceWarning`` around the fit; the ARMA fit
    converges in them (gradient norm 2.0e-6). Today every field of every case is
    None after loading. The file is written to pytest's temporary directory.
    """
    y = jnp.asarray(_variance_probe_series((0.05, 0.08, 0.87)))
    models = {
        "ARMA": lambda: ARMA(p=1, q=0, residual_dist=normal),
        "GARCH": lambda: GARCH(p=1, q=1, residual_dist=normal),
        "ArmaGarch": lambda: ArmaGarch((1, 0), GARCH, (1, 1), residual_dist=normal),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fitted = jax.block_until_ready(models[model]().fit(y, maxiter=3))
        jax.effects_barrier()
    original = {name: getattr(fitted, name) for name in _CONVERGENCE_FIELDS}
    _require(
        all(value is not None for value in original.values()),
        f"the fit of {model} has a convergence field of None: {original}",
    )
    _require_finite(
        np.array([float(np.asarray(value)) for value in original.values()]),
        f"the convergence fields of the fit of {model}",
    )
    path = tmp_path / "fitted.cpx"
    fitted.save(str(path))
    loaded = load(str(path))
    after = {name: getattr(loaded, name) for name in _CONVERGENCE_FIELDS}
    lost = [
        name
        for name in _CONVERGENCE_FIELDS
        if after[name] is None
        or not np.array_equal(np.asarray(after[name]), np.asarray(original[name]))
    ]
    assert not lost, (
        f"{model} after save and load: {lost} differ; before "
        f"{ {k: np.asarray(v).tolist() for k, v in original.items()} }, after {after}"
    )


@known_defect("D-4b-8")
@pytest.mark.heavy
@pytest.mark.parametrize("model", ["ARMA", "GARCH", "ArmaGarch"])
def test_d_4b_8_residual_shape_feasible(model):
    """The fitted shape of a skewed-t residual law on heavy-tailed data.

    D-4b-8: the time-series fits optimise the residual law's shape parameters
    without constraint, so a fit can end outside the set where the standardised
    law exists and report a finite, huge log-likelihood. The standardised
    skewed-t is m + γW + s√W Z with Z standard normal and W inverse gamma
    (ν/2, ν/2), so that E[W] = ν / (ν − 2) and, for ν > 4,
    Var[W] = 2ν² / ((ν − 2)² (ν − 4)); its variance is s² E[W] + γ² Var[W]. For
    γ ≠ 0 that variance is finite only if ν > 4, and it is 1 with s² > 0 only if
    also γ² < 1 / Var[W] = (ν − 2)² (ν − 4) / (2ν²). The set the test checks is
    the one ``SkewedT._standardise_params`` states for its free parameters: ν > 4
    and that bound on γ. The correct fit lies in that set and has a finite
    log-likelihood. The data are those of the status audit of December 2026:
    3,000 draws z of Student's t with 2.2 degrees of freedom from NumPy's
    generator with seed 5, which the test reproduces, and y = 0.3 + z. The
    cases, one model of each kind with ``residual_dist=skewed_t``, each fitted
    with ``maxiter=1000`` from the closed-form start (``init="analytical"``, the
    default of the first two):

    * ``ARMA(p=0, q=0)`` on y, the audit's fit: today ν = 1.4537, γ = −0.1500,
      log-likelihood 1.2616e10, converged False.
    * ``GARCH(p=1, q=1)`` on z, the same draws without the mean that the model
      does not have: today ν = 0.8987, γ = −0.1580, log-likelihood 9.3069e9,
      converged False.
    * ``ArmaGarch((0, 0), GARCH, (1, 1))`` on y: today ν = 1.5404,
      γ = −0.0833, log-likelihood 2.9818e9, converged False.

    A fit returns the best iterate of its Adam path. Each path starts at ν = 8,
    γ = 0, comes down to ν = 4 and leaves the set at step 226, 225 and 225. No
    iterate between ν = 4 and ν = 2 improves on the best one inside the set;
    below ν = 2 the log-likelihood swings in sign, and within a few steps an
    iterate with a large positive one becomes the best, after which the best
    iterate stays outside the set (the fits end with log-likelihoods of order
    +1e9 to +1e10): a fit of at least 244, 243 and 247 steps ends outside it.
    On four, three and four copies of the data multiplied by 1 + 1e-13 u, u
    standard normal, every path leaves the set at the same step, and a fit of at
    least 249, 246 and 245 steps ends outside it. With the default 200 steps the
    first two fits end inside the set (ν 4.70 and 4.69). The joint model's
    default start, its two-stage fit, lies near ν = 4 (ν 4.04 to 4.09 on y and
    on three of four copies, and outside the set on the fourth), and from
    there the path can stay inside the set for hundreds of steps: with 1,000 steps
    it leaves the set at step 937 on y and not at all on one copy, which is why the
    joint case starts from the closed-form point. Each fit follows the path of the
    defect itself and ends with converged False, so the test silences the library's
    ``ConvergenceWarning`` around it.
    """
    z = np.random.default_rng(5).standard_t(2.2, 3000)
    cases = {
        "ARMA": (ARMA(p=0, q=0, residual_dist=skewed_t), 0.3 + z),
        "GARCH": (GARCH(p=1, q=1, residual_dist=skewed_t), z),
        "ArmaGarch": (
            ArmaGarch((0, 0), GARCH, (1, 1), residual_dist=skewed_t),
            0.3 + z,
        ),
    }
    unfitted, data = cases[model]
    y = jnp.asarray(data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fitted = jax.block_until_ready(unfitted.fit(y, init="analytical", maxiter=1000))
        jax.effects_barrier()
    shape = fitted.params["residual"]
    nu = float(np.asarray(shape["nu"]))
    gamma_hat = float(np.asarray(shape["gamma"]))
    loglik = float(fitted.loglikelihood(y))
    # Written so that a non-finite ν, γ or log-likelihood fails.
    feasible = nu > 4.0 and gamma_hat**2 < (nu - 2.0) ** 2 * (nu - 4.0) / (2.0 * nu**2)
    assert feasible and np.isfinite(loglik), (
        f"{model} fit with skewed-t residuals: ν {nu:.4f}, γ {gamma_hat:.4f}, "
        f"log-likelihood {loglik:.5g}, converged {bool(np.asarray(fitted.converged))}"
    )


# ---------------------------------------------------------------------------
# Random keys, files and parameter dicts
# ---------------------------------------------------------------------------


@known_defect("D-4a-15")
@pytest.mark.parametrize("under_jit", [False, True], ids=["eager", "jit"])
def test_d_4a_15_unkeyed_draws_fori_loop(under_jit):
    """Draws without a key inside ``jax.lax.fori_loop``.

    D-4a-15: ``rvs`` called with ``key=None`` in the body of ``jax.lax.fori_loop``
    draws the same values in every iteration: its default key repeats. The loop
    is that of the status audit of December 2026: five iterations, each storing
    the mean of ``normal.rvs(size=(1000,), params=normal.example_params())``. The
    project's decision of 3 December 2026 is that a call with no key inside a JAX
    transformation raises; a loop's body is traced, so the loop must raise. The
    cases run the loop as it is and under ``jax.jit``. Each case first runs the same
    loop the same way with a key in its body that differs by iteration,
    ``jax.random.fold_in(PRNGKey(0), i)``, and requires five finite means that are
    not all equal, so that a loop that no longer runs cannot pass for the defect.
    Today neither case raises, and each returns one sample mean five times; the mean
    changes from run to run, since the default key's seed comes from the operating
    system (the audit's run gave 0.1127373 five times).
    """
    params = normal.example_params()
    key = jax.random.PRNGKey(0)

    def keyed_body(i: jax.Array, means: jax.Array) -> jax.Array:
        draws = normal.rvs(size=(1000,), params=params, key=jax.random.fold_in(key, i))
        return means.at[i].set(jnp.mean(draws))

    def body(i: jax.Array, means: jax.Array) -> jax.Array:
        return means.at[i].set(jnp.mean(normal.rvs(size=(1000,), params=params)))

    def loop(step: Callable) -> Callable[[], jax.Array]:
        def run() -> jax.Array:
            return jax.lax.fori_loop(0, 5, step, jnp.zeros(5))

        return jax.jit(run) if under_jit else run

    control = np.asarray(jax.block_until_ready(loop(keyed_body)()))
    _require_finite(control, "the means of the loop with a key in its body")
    _require(
        control.shape == (5,) and len(set(control.tolist())) > 1,
        f"the loop with a key in its body returned the means {control.tolist()}",
    )
    run = loop(body)
    assert raised(lambda: jax.block_until_ready(run()), Exception), (
        "normal.rvs(key=None) inside lax.fori_loop returned the sample means "
        f"{np.round(np.asarray(run()), 7).tolist()}"
    )


def _scaler_copy(saved: Path, copy: Path, changes: dict) -> Path:
    """Write a copy of a saved ``DataScaler`` file with its metadata changed.

    Every entry of the file is copied as it is except ``metadata.json``, which is read
    and written again with the entries of ``changes`` in place of its own. With no
    changes, the copy differs from the file only in how its metadata is written, so
    the copies made here differ from one another only in ``changes``.

    Parameters
    ----------
    saved : pathlib.Path
        The saved file.
    copy : pathlib.Path
        Where the copy is written.
    changes : dict
        The metadata entries to replace; each must be a key the metadata has.

    Returns
    -------
    pathlib.Path
        ``copy``.
    """
    with zipfile.ZipFile(saved) as source, zipfile.ZipFile(copy, "w") as target:
        _require(
            "metadata.json" in source.namelist(),
            f"the saved scaler holds {source.namelist()}",
        )
        for entry in source.namelist():
            data = source.read(entry)
            if entry == "metadata.json":
                metadata = json.loads(data)
                _require(
                    set(changes) <= set(metadata),
                    f"the metadata holds {sorted(metadata)}",
                )
                data = json.dumps({**metadata, **changes}).encode()
            target.writestr(entry, data)
    return copy


@known_defect("D-4b-15")
@pytest.mark.parametrize("payload", ["builtins-print", "unimported-module"])
def test_d_4b_15_load_named_callable(payload, tmp_path, capsys, monkeypatch):
    """Loading a file that names an arbitrary callable.

    D-4b-15: ``copulax.load`` imports any module that a file names and binds any
    callable it names, with no allow-list. The correct load refuses a file that
    names anything outside an allow-list, with no side effect. The test saves a
    fitted ``DataScaler("zscore")`` to pytest's temporary directory and writes each
    copy of it with :func:`_scaler_copy`: first a copy with its metadata unchanged,
    which must load, and then the case's copy, which differs from it only in the
    forward pre-transform that ``pre_fns`` names. The cases:

    * ``builtins-print``: the copy names ``builtins.print``, a payload that does
      nothing but name it. Loading it must raise and print nothing. Today it
      returns a ``DataScaler`` whose ``pre_fns`` is ``(print, None)``, and prints
      nothing; the loaded scaler then calls ``print`` on the data it transforms:
      it prints them, then fails on the None that ``print`` returns (the status
      audit of December 2026 showed the same with a file of its own).
    * ``unimported-module``: the copy names ``identity`` in a module that the test
      writes to the temporary directory under a name of its own, which nothing has
      imported, with the directory put first on ``sys.path`` for the test only; the
      module holds one function, which returns its argument, and does nothing
      when imported. Before the load the test requires that the name is not in
      ``sys.modules`` and that ``importlib.util.find_spec`` finds the module, so
      that a load that raises cannot be raising only because the module is
      missing. Loading the copy must raise without importing the module, so that
      the name is still not in ``sys.modules``. Today the load imports the module
      and returns a ``DataScaler``. Either way the test takes the name out of
      ``sys.modules`` again; it leaves ``sys.path`` and
      ``sys.path_importer_cache`` as it found them, and with
      ``sys.dont_write_bytecode`` set for the case an import writes no bytecode
      cache, inside the temporary directory or under ``PYTHONPYCACHEPREFIX``.
    """
    scaler = DataScaler("zscore").fit(jnp.asarray([[1.0, 2.0], [3.0, 5.0], [4.0, 9.0]]))
    saved = tmp_path / "scaler.cpx"
    scaler.save(str(saved))
    unchanged = _scaler_copy(saved, tmp_path / "unchanged.cpx", {})
    _require(
        isinstance(load(str(unchanged)), DataScaler),
        "the copy of the saved scaler with its metadata unchanged does not load",
    )
    if payload == "builtins-print":
        module, qualname = "builtins", "print"
    else:
        module, qualname = f"d_4b_15_payload_{uuid.uuid4().hex}", "identity"
        (tmp_path / f"{module}.py").write_text("def identity(x):\n    return x\n")
        # An import of the module writes no bytecode cache, which would land outside
        # tmp_path where PYTHONPYCACHEPREFIX is set, and the finder that the import
        # system caches for tmp_path goes with the copy of its cache.
        monkeypatch.setattr(sys, "dont_write_bytecode", True)
        monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
        monkeypatch.syspath_prepend(str(tmp_path))
        _require(module not in sys.modules, f"{module} is imported before the load")
        _require(
            importlib.util.find_spec(module) is not None,
            f"{module} is not found on sys.path",
        )
    named = _scaler_copy(
        saved,
        tmp_path / "named.cpx",
        {"pre_fns": [{"module": module, "qualname": qualname}, None]},
    )
    named_path = str(named)
    loaded: dict = {}

    def load_named() -> None:
        loaded["scaler"] = load(named_path)

    capsys.readouterr()
    try:
        refused = raised(load_named, Exception)
    finally:
        imported = module in sys.modules
        if payload == "unimported-module":
            sys.modules.pop(module, None)
    printed = capsys.readouterr().out
    message = f"load of a file naming {module}.{qualname}: raised {refused}"
    if not refused:
        message += f", returned pre_fns {loaded['scaler'].pre_fns}"
    if payload == "builtins-print":
        assert refused and printed == "", f"{message}, printed {printed!r}"
    else:
        assert refused and not imported, f"{message}, imported the module {imported}"


# Every family of the library, for D-5-1. The GH and skewed-t copulas evaluate
# their density through their margins' quantile grids and cost seconds.
_UNIVARIATE_FAMILIES = (
    asym_gen_normal,
    exponential,
    gamma,
    gen_normal,
    gh,
    gig,
    ig,
    lognormal,
    nig,
    normal,
    skewed_t,
    student_t,
    uniform,
    wald,
)
_MULTIVARIATE_FAMILIES = (mvt_normal, mvt_student_t, mvt_gh, mvt_skewed_t)
_LIGHT_COPULAS = (
    amh_copula,
    clayton_copula,
    frank_copula,
    gaussian_copula,
    gumbel_copula,
    independence_copula,
    joe_copula,
    student_t_copula,
)
_HEAVY_COPULAS = (gh_copula, skewed_t_copula)


@known_defect("D-5-1")
@pytest.mark.parametrize(
    ("kind", "family"),
    [
        *[pytest.param("univariate", d, id=d.name) for d in _UNIVARIATE_FAMILIES],
        *[pytest.param("multivariate", d, id=d.name) for d in _MULTIVARIATE_FAMILIES],
        *[pytest.param("copula", c, id=c.name) for c in _LIGHT_COPULAS],
        *[
            pytest.param("copula", c, id=c.name, marks=pytest.mark.heavy)
            for c in _HEAVY_COPULAS
        ],
    ],
)
def test_d_5_1_extra_parameter_keys(kind, family):
    """A parameter dict with a key that its family does not have.

    D-5-1: the parameter dicts of every family ignore keys they do not use, so
    ``normal.logpdf`` accepts the parameters of a Student-t, ``nu`` included,
    and returns the normal log-density. The correct behaviour is that an
    unknown key raises. The cases are every family of the library: the 14
    univariate families, the 4 multivariate ones and the 10 copulas. Each
    evaluates its log-density on a few points with its ``example_params`` and a
    key ``"unknown"`` added (for a copula, to its copula parameters); for ``normal``
    the parameters are those of ``student_t.example_params()``, the case of the
    status audit of December 2026. Each case first makes the same call with its
    family's parameters unchanged (for ``normal``, ``normal.example_params()``),
    which must return finite values, so that a call that no longer works cannot pass
    for the defect. Today every case returns finite values both with its parameters
    unchanged and with the key added; the GH and skewed-t copula cases cost seconds
    and are ``heavy``.
    """
    if kind == "univariate":
        params = family.example_params()
        x = family.rvs(size=(4,), params=params, key=jax.random.PRNGKey(0))
        if family is normal:
            bad = dict(student_t.example_params())
        else:
            bad = {**params, "unknown": 1.0}

        def call(given: dict) -> object:
            return jax.block_until_ready(family.logpdf(x, params=given))

    elif kind == "multivariate":
        params = family.example_params(dim=2)
        x = jnp.asarray(np.random.default_rng(0).standard_normal((3, 2)))
        bad = {**params, "unknown": 1.0}

        def call(given: dict) -> object:
            return jax.block_until_ready(family.logpdf(x, params=given))

    else:
        params = family.example_params(dim=2)
        u = jnp.asarray(np.random.default_rng(1).uniform(0.1, 0.9, (3, 2)))
        bad = {**params, "copula": {**params["copula"], "unknown": 1.0}}

        def call(given: dict) -> object:
            return jax.block_until_ready(family.copula_logpdf(u, params=given))

    _require_finite(
        np.asarray(call(params), dtype=float),
        f"{family.name} with its example parameters",
    )
    keys = sorted(bad["copula"]) if kind == "copula" else sorted(bad)
    assert raised(lambda: call(bad), Exception), (
        f"{family.name} with the parameter keys {keys} returned "
        f"{np.asarray(call(bad)).ravel().tolist()}"
    )


# ---------------------------------------------------------------------------
# Further defects across the library
# ---------------------------------------------------------------------------


def _garch_m_series() -> np.ndarray:
    """Return the GARCH-M(1, 1) series of the status audit of December 2026.

    Its check of the GARCH-M model drew y_t = μ + λσ²_t + ε_t with μ = 0.05 and
    λ = 0.10, where ε_t = σ_t z_t is the GARCH(1, 1) series of :func:`_garch11_path`
    with (ω, α, β) = (0.05, 0.08, 0.87) and σ²_1 = 1, over 4,500 standard normals z_t
    of NumPy's generator with seed 1, and dropped the first 500 values. The
    variances are recovered as σ²_t = (ε_t / z_t)².

    Returns
    -------
    numpy.ndarray
        The 4,000 observations.
    """
    z = np.random.default_rng(1).standard_normal(4500)
    eps = _garch11_path(z, (0.05, 0.08, 0.87), first_variance=1.0)
    return (0.05 + 0.10 * (eps / z) ** 2 + eps)[500:]


def _garch_m_loglik(y: np.ndarray) -> float:
    """Return a GARCH-M(1, 1) normal log-likelihood written without the library.

    The parameters are those :func:`_garch_m_series` draws with: μ = 0.05,
    λ = 0.10, ω = 0.05, α = 0.08, β = 0.87. With the pre-sample values
    ε²_0 = σ²_0 = s, the recursion is σ²_t = ω + α ε²_{t−1} + β σ²_{t−1} and
    ε_t = y_t − μ − λσ²_t, and the log-likelihood is
    −½ Σ (log(2π σ²_t) + ε²_t / σ²_t). The pre-sample value s is the weighted sum
    Σ_t 0.06 · 0.94^t (y_{t+1} − ȳ)², the library's weights for its backcast applied
    to the centred series, so the value does not change when a constant is added to
    the series and to μ.

    Parameters
    ----------
    y : numpy.ndarray
        The series.

    Returns
    -------
    float
        The log-likelihood.
    """
    centred = y - y.mean()
    eps_sq = variance = float(np.sum(0.06 * 0.94 ** np.arange(y.size) * centred**2))
    total = 0.0
    for y_t in y:
        variance = 0.05 + 0.08 * eps_sq + 0.87 * variance
        eps = y_t - 0.05 - 0.10 * variance
        total -= 0.5 * (np.log(2.0 * np.pi * variance) + eps**2 / variance)
        eps_sq = eps**2
    return float(total)


@known_defect("N-1")
@pytest.mark.parametrize("shift", [3.0, 10.0])
def test_n_1_garch_m_level_shift(shift):
    """The GARCH-M log-likelihood when the series and μ move together.

    N-1: ``GARCH_M.loglikelihood``, with its default ``init="backcast"``, takes its
    pre-sample variance from the squares of the series' level, so at fixed
    parameters, adding a constant c to the series and to μ changes the
    log-likelihood. Every residual y_t − μ − λσ²_t and every conditional variance of
    the recursion depend on the series and μ through y − μ only, so correctly the
    value is the same at every c. The series is :func:`_garch_m_series` and the
    parameters are those it was drawn with (μ = 0.05, λ = 0.10, ω = 0.05, α = 0.08,
    β = 0.87, normal residuals). The reference is the library's value at c = 0,
    −5642.9221, tied to the outside value of :func:`_garch_m_loglik`, −5642.9200,
    whose pre-sample value does not depend on the level. Other pre-sample values
    (the same weights on the squared level or on (y − μ)², the sample variance,
    ω / (1 − α − β), the mean of (y − μ)²) move that value by at most 0.27, while
    the library's values at c = 3 and c = 10 lie 5.07 and 38.87 below its value at
    c = 0, so the tie accepts a difference up to 0.5. Absolute tolerance 1e-6 on the
    shifted value: the recursion of :func:`_garch_m_loglik`, which fixes μ = 0.05,
    run with μ + c on y + c gives the same value at c = 3 and c = 10 to 9.1e-13 (a
    run of 19 December 2026).
    """
    y = _garch_m_series()

    def loglikelihood(c: float) -> float:
        model = GARCH_M(
            p=1,
            q=1,
            residual_dist=normal,
            residual_params={},
            mu=0.05 + c,
            lambda_m=0.10,
            omega=0.05,
            alpha=[0.08],
            beta=[0.87],
        )
        return float(model.loglikelihood(jnp.asarray(y + c)))

    expected = loglikelihood(0.0)
    reference = _garch_m_loglik(y)
    _require(
        abs(expected - reference) <= 0.5,
        f"the log-likelihood {expected:.6f} at c = 0 against {reference:.6f} of the "
        "recursion written without the library",
    )
    observed = loglikelihood(shift)
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=0.0,
        atol=1e-6,
        err_msg=f"GARCH-M log-likelihood with the series and μ moved by {shift}",
    )


@known_defect("N-2")
@pytest.mark.heavy
@pytest.mark.parametrize("model", ["ARMA", "GARCH", "ArmaGarch"])
def test_n_2_load_drops_critical_values(model, tmp_path):
    """The ADF and KPSS critical values of a fitted time-series model after loading.

    N-2: ``save`` writes the critical values of the residual diagnostics to the file
    as ``diag_adf_crit_values`` and ``diag_kpss_crit_values``, but ``load`` reads a
    fixed list of arrays that leaves them out, so ``adf_residuals()`` and
    ``kpss_residuals()`` of the loaded model have no ``crit_values``. Correctly they
    equal the original's. The fits are those of the test of D-4b-7:
    ``ARMA(p=1, q=0)``, ``GARCH(p=1, q=1)`` and ``ArmaGarch((1, 0), GARCH, (1, 1))``
    with normal residuals, fitted with ``maxiter=3`` to
    :func:`_variance_probe_series` with ω = 0.05, α = 0.08, β = 0.87, with the
    library's ``ConvergenceWarning`` silenced. The original values, the reference,
    are tied within 0.01 to outside values: the asymptotic 1 %, 5 % and 10 %
    critical values of the ADF test with a constant, −3.43035, −2.86154, −2.56677
    (MacKinnon 2010, Table 1), and the 10 %, 5 %, 2.5 % and 1 % critical values of
    the KPSS test of level stationarity, 0.347, 0.463, 0.574, 0.739 (Kwiatkowski,
    Phillips, Schmidt and Shin 1992, Table 1). The library's values equal these; the
    margin admits a finite-sample correction, which moves the ADF values by less
    than 0.002 at n = 4,000, and rejects the tables for a model with a trend. After
    loading, the arrays must be equal exactly, since nothing is computed. The file
    is written to pytest's temporary directory.
    """
    y = jnp.asarray(_variance_probe_series((0.05, 0.08, 0.87)))
    models = {
        "ARMA": lambda: ARMA(p=1, q=0, residual_dist=normal),
        "GARCH": lambda: GARCH(p=1, q=1, residual_dist=normal),
        "ArmaGarch": lambda: ArmaGarch((1, 0), GARCH, (1, 1), residual_dist=normal),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fitted = jax.block_until_ready(models[model]().fit(y, maxiter=3))
        jax.effects_barrier()
    tables = {
        "ADF": [-3.43035, -2.86154, -2.56677],
        "KPSS": [0.347, 0.463, 0.574, 0.739],
    }
    original = {
        "ADF": fitted.adf_residuals().get("crit_values"),
        "KPSS": fitted.kpss_residuals().get("crit_values"),
    }
    for test, table in tables.items():
        _require(
            original[test] is not None
            and np.shape(original[test]) == (len(table),)
            and np.allclose(np.asarray(original[test]), table, rtol=0.0, atol=0.01),
            f"the {test} critical values {original[test]} of the fit of {model}",
        )
    path = tmp_path / "fitted.cpx"
    fitted.save(str(path))
    loaded = load(str(path))
    after = {
        "ADF": loaded.adf_residuals().get("crit_values"),
        "KPSS": loaded.kpss_residuals().get("crit_values"),
    }
    lost = [
        test
        for test in tables
        if after[test] is None
        or not np.array_equal(np.asarray(after[test]), np.asarray(original[test]))
    ]
    assert not lost, (
        f"{model} after save and load: the {lost} critical values differ; before "
        f"{ {k: np.asarray(v).tolist() for k, v in original.items()} }, after {after}"
    )


@known_defect("N-3")
@pytest.mark.parametrize(
    "family", ["mvt_normal", "exponential", "lognormal", "normal", "uniform", "wald"]
)
def test_n_3_fit_unlisted_method(family):
    """Six fits with a method the family does not list.

    N-3: ``mvt_normal.fit`` and the ``fit`` of the univariate families
    ``exponential``, ``lognormal``, ``normal``, ``uniform`` and ``wald`` take
    ``*args`` and ``**kwargs`` and never check ``method``, so ``method="em"`` is
    accepted and ignored, and the fit returns its default estimate. Each of the six
    lists one method, ``"mle"``; correctly a name it does not list raises
    ``ValueError``, as the fits of ``mvt_student_t``, ``mvt_gh`` and
    ``mvt_skewed_t`` do through their check of the method, and as the univariate
    families that check it do (``asym_gen_normal``, ``gen_normal``, ``gh``,
    ``nig``, ``skewed_t`` and ``student_t``, whose message names the methods they
    list). Measured on 13 December 2026 with ``method="no-such-method"``, a name no
    family lists, on the univariate sample below: the five return a fitted object,
    the six raise ``ValueError``, and ``gamma``, ``gig`` and ``ig``, whose ``fit``
    has no ``method`` argument, raise ``TypeError``. The test passes ``"em"``, the
    default method of ``gh`` and ``skewed_t`` and a name none of the six cases
    lists; with it every case returns its default fit today.

    Data: for ``mvt_normal`` 200 draws of three independent standard normals of
    NumPy's generator with seed 0; for the univariate families 200 draws of the
    gamma law with shape 2 and scale 1 of NumPy's generator with seed 0, positive
    values inside the support of every family. Each case first fits with
    ``method="mle"``, the name the family lists, which must give finite parameters.
    """
    if family == "mvt_normal":
        dist = mvt_normal
        x = jnp.asarray(np.random.default_rng(0).standard_normal((200, 3)))
    else:
        dist = {
            "exponential": exponential,
            "lognormal": lognormal,
            "normal": normal,
            "uniform": uniform,
            "wald": wald,
        }[family]
        x = jnp.asarray(np.random.default_rng(0).gamma(2.0, 1.0, 200))
    for name, value in dist.fit(x, method="mle").params.items():
        _require_finite(
            np.asarray(value, dtype=float),
            f"{name} of the {family} fit with the method the family lists",
        )
    assert raised(lambda: dist.fit(x, method="em"), ValueError), (
        f"{family}.fit(x, method='em') returned the parameters "
        + str(
            {
                name: np.round(np.asarray(value, dtype=float), 4).tolist()
                for name, value in dist.fit(x, method="em").params.items()
            }
        )
    )


@known_defect("N-4")
@pytest.mark.heavy
def test_n_4_clayton_fit_negative_dependence():
    """The Clayton copula's fit on negatively dependent data.

    N-4: ``clayton_copula.fit_copula`` inverts Kendall's τ as θ = 2τ / (1 − τ) with
    no check of the parameter space, the cause of D-4a-9, so on negatively dependent
    data it returns a finite θ < 0, with no warning. The library documents θ > 0; a
    negative θ belongs to Clayton's family only in its extended form
    max(u^−θ + v^−θ − 1, 0)^(−1/θ) for θ ≥ −1 (Nelsen 2006, Table 4.1, family
    (4.2.1)), which the library does not implement (N-5). The correct result is
    therefore any θ > 0, or a value that is not finite, the library's signal of a
    failed fit. The data are those of the test of D-4a-9, 500 draws of the Frank
    copula at θ = −3 (:func:`_frank_sample`, seed 21), with sample τ −0.3121; the
    fit returns 2(−0.3121) / 1.3121 = −0.4758 today. On 2,000 pseudo-observations
    of the bivariate normal law with correlation −0.5 it returns −0.5107. The test
    passes when the cause of D-4a-9 is corrected: with the result of the shared
    ``_fit_copula_kendall`` clipped in memory to the family's own
    ``_theta_bounds()``, (1e-6, ∞) for Clayton, and nothing else changed, the fit
    returns θ = 1e-6 and the test passes, and so does the test of D-4a-9, whose
    Gumbel fit then returns θ = 1.
    """
    u = _frank_sample(-3.0, 500, 21)
    tau = float(scipy.stats.kendalltau(u[:, 0], u[:, 1]).statistic)
    _require(tau < 0.0, f"the sample τ {tau:.4f} of the Frank draws")
    fitted = clayton_copula.fit_copula(jnp.asarray(u))["copula"]
    theta = _first(fitted["theta"])
    assert not (np.isfinite(theta) and theta <= 0.0), (
        f"Clayton fit on data with sample τ {tau:.4f}: θ {theta:.4f}, outside the "
        "documented parameter space θ > 0"
    )


@known_defect("N-5")
@pytest.mark.parametrize("theta", [-0.5, -1.0])
def test_n_5_clayton_cdf_negative_theta(theta):
    """The Clayton copula's cdf at θ < 0.

    N-5: at θ < 0 ``clayton_copula.copula_cdf`` evaluates
    (u^−θ + v^−θ − 1)^(−1/θ) without the bound at 0, so where u^−θ + v^−θ < 1 it
    returns a finite value that is neither the copula's nor NaN: at (0.1, 0.1),
    0.1351 for θ = −0.5, an even power of a negative number, and −0.8 for θ = −1. In
    the extended Clayton family, max(u^−θ + v^−θ − 1, 0)^(−1/θ) for θ ≥ −1 (Nelsen
    2006, Table 4.1, family (4.2.1)), the value there is exactly 0; outside the
    documented parameter space θ > 0 the library's signal is NaN, which
    ``copula_rvs`` already returns at these θ. The test accepts either: NaN, or 0
    within 1e-12, the bound making the value exactly 0. Where the sum exceeds 1, as
    at (0.9, 0.9), the library's value is already the extended family's (0.8053 at
    θ = −0.5).
    """
    params = {"copula": {"theta": jnp.asarray(theta)}}
    value = _first(clayton_copula.copula_cdf(jnp.asarray([[0.1, 0.1]]), params=params))
    assert np.isnan(value) or abs(value) <= 1e-12, (
        f"Clayton cdf at (0.1, 0.1), θ = {theta}: {value:.6f}, where the extended "
        "family's value is 0"
    )


@known_defect("N-6")
@pytest.mark.parametrize(
    ("nu", "quantity"),
    [
        pytest.param(1.5, "mean", id="nu1.5-mean"),
        pytest.param(1.5, "variance", id="nu1.5-variance"),
        pytest.param(1.5, "cdf", id="nu1.5-cdf"),
        pytest.param(1.5, "cdf-derivatives", id="nu1.5-cdf-derivatives"),
        pytest.param(3.0, "variance", id="nu3-variance"),
        pytest.param(4.0, "variance", id="nu4-variance"),
    ],
)
def test_n_6_skewed_t_gamma_zero(nu, quantity):
    """The skewed-t law at γ = 0: its mean, variance, cdf and cdf derivatives.

    N-6: at γ = 0 the skewed-t law is the Student-t law with location μ and scale σ.
    ``skewed_t.stats`` computes its moments from the mixing variable
    W ~ InvGamma(ν/2, ν/2), the mean as μ + γ·E[W] and the variance as
    E[W]·σ² + Var[W]·γ², with the standard deviation its root. E[W] is infinite for
    ν ≤ 2 and Var[W] for ν ≤ 4, so at γ = 0 a product 0·∞ makes the variance and the
    standard deviation NaN for 1 < ν ≤ 4, where they are σ²ν/(ν − 2) and its root
    for ν > 2 and +∞ for ν ≤ 2, and makes the mean NaN for 1 < ν ≤ 2, where it is
    μ; for ν > 2 the mean is right. The cdf is built on that mean: it places its
    quadrature breakpoints around it, so for 1 < ν ≤ 2 every breakpoint is NaN, the
    value loses accuracy, and the derivatives in every parameter are NaN, which the
    backward rule of the cdf replaces by exactly 0. With the mean and the variance
    computed in memory with those products taken as 0, and nothing else changed, all
    six cases pass.

    The moments are taken at μ = 0.3, σ = 2, γ = 0, so that a NaN replaced by 0 does
    not pass and σ and σ² cannot be taken for each other, against
    ``scipy.stats.t(ν, loc=0.3, scale=2)``: at ν = 1.5 the mean is 0.3 and the
    variance and standard deviation are +∞; at ν = 3 the variance and standard
    deviation are 12 and √12, and at ν = 4 they are 8 and √8. The library returns
    NaN for each of these. The mean is held within 1e-12 absolute, because for
    ν > 2 the library's mean at γ = 0 is μ + 0, 0.3 exactly. The variance and
    standard deviation are held to a relative 1e-12, +∞ being matched exactly: at
    ν = 4.5 and 5, where the library is right, both equal SciPy's to the last digit
    (7.2 and 6.666666666666667, and their roots).

    The cdf is taken at x = 0.7 with μ = 0, σ = 1, γ = 0, ν = 1.5. Its value is
    ``scipy.stats.t.cdf(0.7, 1.5)`` = 0.71178088, where the library returns
    0.71178633, and its derivatives in μ and σ are −f(x) = −0.23931199 and
    −(x − μ)/σ·f(x) = −0.16751839, with f SciPy's density, where the library returns
    0 and 0. Absolute tolerance 1e-8 for the value and both derivatives: at ν = 2.2,
    away from the defect, the library's value is within 4.8e-13 of SciPy's and its
    derivatives in μ and σ within 3.9e-16 and 1.7e-12 of the two expressions, and at
    ν = 1.5, with the cdf's anchor set to μ in memory and nothing else changed, the
    three are within 3.4e-10, 5.6e-16 and 7.7e-12. With the backward rule's
    replacement of NaN by 0 removed in memory instead, the derivatives are NaN.

    Two derivatives of the cdf are not asserted. The derivative in ν is the subject
    of D-4a-12b and is off away from this defect: 4.6e-4 below a central difference
    of SciPy's cdf at ν = 2.2, and 2.7e-7 below it at ν = 1.5 with the anchor set to
    μ. The derivative in γ at γ = 0 is −(1/σ)·E[√W·φ(z/√W)], with z = (x − μ)/σ and
    φ the standard normal density, −0.95246170 here in closed form; the library is
    within 1.5e-7 of it at ν = 2.2, but with the anchor set to μ it returns
    −0.95223403 at ν = 1.5, 2.3e-4 off, so an assertion of it would not hold after
    that repair. The ppf's derivatives, taken through the cdf's, are 0 as well (in μ
    and σ at q = 0.9); they are not asserted, since they follow from the cdf's.
    """
    if quantity in ("mean", "variance"):
        law = scipy.stats.t(nu, loc=0.3, scale=2.0)
        stats = skewed_t.stats(params={"nu": nu, "mu": 0.3, "sigma": 2.0, "gamma": 0.0})
        where = f"the skewed-t {quantity} at μ = 0.3, σ = 2, γ = 0, ν = {nu}"
        if quantity == "mean":
            expected_mean = float(law.mean())
            _require_finite(expected_mean, "SciPy's mean")
            np.testing.assert_allclose(
                float(stats["mean"]), expected_mean, rtol=0.0, atol=1e-12, err_msg=where
            )
            return
        expected_moments = np.array([float(law.var()), float(law.std())])
        if nu > 2.0:
            _require_finite(expected_moments, "SciPy's variance and standard deviation")
        else:
            _require(
                bool(np.all(np.isposinf(expected_moments))),
                f"SciPy's variance and standard deviation at ν = {nu}",
            )
        observed_moments = np.array([float(stats["variance"]), float(stats["std"])])
        np.testing.assert_allclose(
            observed_moments,
            expected_moments,
            rtol=1e-12,
            atol=0.0,
            err_msg=(
                f"{where}: variance and standard deviation returned "
                f"{observed_moments.tolist()}"
            ),
        )
        return
    x = 0.7

    def cdf(mu: jax.Array, sigma: jax.Array) -> jax.Array:
        params = {"nu": nu, "mu": mu, "sigma": sigma, "gamma": 0.0}
        return jnp.sum(skewed_t.cdf(jnp.asarray([x]), params=params))

    location, scale = jnp.asarray(0.0), jnp.asarray(1.0)
    if quantity == "cdf":
        expected = np.array([float(scipy.stats.t.cdf(x, nu))])
        observed = np.array([float(cdf(location, scale))])
        where = f"the skewed-t cdf at x = 0.7, μ = 0, σ = 1, γ = 0, ν = {nu}"
    else:
        density = float(scipy.stats.t.pdf(x, nu))
        expected = np.array([-density, -x * density])
        gradient = jax.grad(cdf, argnums=(0, 1))(location, scale)
        observed = np.array([float(value) for value in gradient])
        where = (
            "the skewed-t cdf's derivatives in μ and σ at x = 0.7, μ = 0, σ = 1, "
            f"γ = 0, ν = {nu}: returned {observed.tolist()}"
        )
    _require_finite(expected, "SciPy's reference")
    np.testing.assert_allclose(observed, expected, rtol=0.0, atol=1e-8, err_msg=where)


@known_defect("N-7")
@pytest.mark.parametrize("nu", [2.2, 2.5])
def test_n_7_gjr_kappa_near_two(nu):
    """The persistence and unconditional variance of a GJR-GARCH(1, 1) near ν = 2.

    N-7: the expectation κ = E[z² 1{z < 0}] of the standardised residual, which the
    persistence α + κγ + β and the unconditional variance ω / (1 − α − κγ − β) of a
    GJR-GARCH(1, 1) use, comes from a fixed quadrature that loses accuracy as ν
    approaches 2: for the standardised Student-t law it gives 0.4451 at ν = 2.2 and
    0.4979 at ν = 2.5. The law is symmetric with unit variance, so κ = ½ exactly for
    every ν > 2, by symmetry. With ω = 0.05, α = 0.05, γ = 0.10 and β = 0.85 the
    persistence is therefore 0.95 and the unconditional variance 1.0; the library
    returns 0.94451 and 0.9011 at ν = 2.2, and 0.94979 and 0.9958 at ν = 2.5.
    Relative tolerance 1e-6: at ν = 3 the same quadrature gives κ within 1e-10 of ½.
    """
    model = GJR_GARCH(
        p=1,
        q=1,
        residual_dist=student_t,
        omega=0.05,
        alpha=[0.05],
        gamma=[0.10],
        beta=[0.85],
        residual_params={"nu": nu},
    )
    stats = model.stats()
    observed = np.array(
        [float(stats["persistence"]), float(stats["unconditional_variance"])]
    )
    np.testing.assert_allclose(
        observed,
        [0.95, 1.0],
        rtol=1e-6,
        atol=0.0,
        err_msg=f"GJR-GARCH persistence and unconditional variance at ν = {nu}",
    )


@known_defect("N-8")
@pytest.mark.parametrize(
    "case",
    [
        "variance-finite",
        "variance-infinite",
        "sigma-not-returned",
        "armagarch-sigma-not-returned",
    ],
)
def test_n_8_tgarch_unconditional_moments(case):
    """The unconditional variance of a TGARCH(1, 1), and no ``unconditional_sigma``.

    N-8: ``TGARCH.stats()`` returns as ``unconditional_variance`` the square of the
    mean of σ_t, (ω / (1 − E[A]))², where σ_t = ω + A_{t−1} σ_{t−1} with
    A = α⁺ z⁺ + α⁻ z⁻ + β, here for normal residuals z, and returns that mean itself
    as ``unconditional_sigma``. The unconditional variance of ε_t = σ_t z_t is E[σ²],
    which is larger than E[σ]² wherever σ_t varies. From the recursion, with A_{t−1}
    independent of σ_{t−1}, E[σ] = ω / (1 − E[A]) and
    E[σ²] = (ω² + 2ω E[A] E[σ]) / (1 − E[A²]) where E[A²] < 1; otherwise E[σ²] is
    infinite. For normal residuals E[z⁺] = E[z⁻] = 1/√(2π) and
    E[(z⁺)²] = E[(z⁻)²] = ½, so E[A] = β + (α⁺ + α⁻)/√(2π) and
    E[A²] = β² + 2β(α⁺ + α⁻)/√(2π) + (α⁺² + α⁻²)/2.

    By the project's decision of 11 December 2026 the value returned as
    ``unconditional_variance`` is E[σ²]; by its decision of 19 December 2026
    ``stats()`` no longer returns ``unconditional_sigma`` at all. The method's
    documentation (``TGARCH.stats`` in
    ``copulax/_src/timeseries/_variance/tgarch.py``) calls ω / (1 − persistence),
    E[σ] under that description, "The unconditional **standard deviation** of
    ``ε``", "surfaced as ``unconditional_sigma``", and exposes
    ``unconditional_variance`` "assuming" σ_t "is approximately constant (i.e. equal
    to ``unconditional_sigma**2``)".

    At α⁺ = 0.05, α⁻ = 0.15, β = 0.88, ω = 0.02 the variance is 0.268256, where the
    library returns 0.247377; the status audit of December 2026 simulated a variance
    of 0.268305 on 4,000 paths. At α⁺ = α⁻ = 0.15, β = 0.88, ω = 0.001,
    E[A²] = 1.0075, so the variance is infinite, where the library returns 9.93. The
    third case asserts that the key ``unconditional_sigma`` is absent from
    ``stats()`` (today it is there, 0.497370 at the first parameters). The fourth
    asserts the same of ``ArmaGarch.stats()`` with a TGARCH(1, 1) variance at those
    parameters and the mean y_t = μ + ε_t with μ = 0, which returns every key of
    its variance model's ``stats()`` with the prefix ``var_``
    (``copulax/_src/timeseries/_joint/arma_garch.py``, ``ArmaGarch.stats``): today
    ``var_unconditional_sigma`` is there, TGARCH's value 0.497370 passed on, whose
    square is the ``var_unconditional_variance`` it returns beside it. rugarch's
    ``uncvariance`` is (ω / (1 − E[A]))², the square of E[σ], and the suite pins
    today's value of ``unconditional_variance`` both to it and to the square of
    ``unconditional_sigma``, in ``copulax/tests/test_timeseries_variance.py``,
    ``TestTGARCHFGarchReference.test_uncvariance_matches_rugarch`` (relative 1e-8
    against the R value and 1e-12 against ``unconditional_sigma ** 2``). That test
    passes today and fails when this row is repaired; the row is a defect although
    the value matches rugarch.

    Tolerance: the finite variance agrees with the closed form in all but the last
    one or two digits of float64 (:func:`_agrees_to_precision`), with κ the relative
    condition number of E[σ²] with respect to ω, α⁺, α⁻ and β, Σ |θ ∂log E[σ²]/∂θ|,
    from central differences of the closed form (51.9 at these parameters: the
    denominators 1 − E[A] = 0.0402 and 1 − E[A²] = 0.0727 magnify a relative change
    of the parameters). The infinite variance must be +inf.
    """
    alpha_pos, alpha_neg, beta, omega = {
        "variance-finite": (0.05, 0.15, 0.88, 0.02),
        "variance-infinite": (0.15, 0.15, 0.88, 0.001),
        "sigma-not-returned": (0.05, 0.15, 0.88, 0.02),
        "armagarch-sigma-not-returned": (0.05, 0.15, 0.88, 0.02),
    }[case]

    def expected_variance(theta: np.ndarray) -> float:
        """E[σ²] of the closed form at θ = (α⁺, α⁻, β, ω), +inf where E[A²] ≥ 1."""
        a_pos, a_neg, b, w = theta
        root = 1.0 / np.sqrt(2.0 * np.pi)
        mean_a = b + (a_pos + a_neg) * root
        mean_a2 = b**2 + 2.0 * b * (a_pos + a_neg) * root + (a_pos**2 + a_neg**2) / 2.0
        if mean_a2 >= 1.0:
            return np.inf
        mean_sigma = w / (1.0 - mean_a)
        return (w**2 + 2.0 * w * mean_a * mean_sigma) / (1.0 - mean_a2)

    theta = np.array([alpha_pos, alpha_neg, beta, omega])
    model = TGARCH(
        p=1,
        q=1,
        residual_dist=normal,
        omega=omega,
        alpha_pos=[alpha_pos],
        alpha_neg=[alpha_neg],
        beta=[beta],
        residual_params={},
    )
    if case == "sigma-not-returned":
        keys = sorted(model.stats())
        assert "unconditional_sigma" not in keys, (
            f"TGARCH.stats() returns unconditional_sigma; its keys are {keys}"
        )
        return
    if case == "armagarch-sigma-not-returned":
        joint = ArmaGarch(
            (0, 0),
            TGARCH,
            (1, 1),
            residual_dist=normal,
            phi=[],
            theta=[],
            mu=0.0,
            var_params={
                "omega": omega,
                "alpha_pos": [alpha_pos],
                "alpha_neg": [alpha_neg],
                "beta": [beta],
            },
            residual_params={},
        )
        keys = sorted(joint.stats())
        assert "var_unconditional_sigma" not in keys, (
            "ArmaGarch.stats() with a TGARCH variance returns var_unconditional_sigma; "
            f"its keys are {keys}"
        )
        return
    expected = expected_variance(theta)
    observed = float(model.stats()["unconditional_variance"])
    if case == "variance-infinite":
        _require(expected == np.inf, f"the closed form gives {expected!r}, not +inf")
        assert observed == np.inf, (
            f"TGARCH unconditional_variance {observed!r} where E[A²] ≥ 1 and the "
            "variance is +inf"
        )
        return
    _require_finite(expected, "the closed form of E[σ²]")
    condition = 0.0
    for i, value in enumerate(theta):
        step = np.zeros(4)
        step[i] = 1e-6 * value
        slope = (expected_variance(theta + step) - expected_variance(theta - step)) / (
            2.0 * step[i]
        )
        condition += abs(value * slope / expected)
    agree, tolerance = _agrees_to_precision(observed, expected, condition)
    assert bool(agree), (
        f"TGARCH unconditional_variance {observed!r} against E[σ²] = {expected!r}: "
        f"relative error {abs(observed / expected - 1.0):.3e}, tolerance "
        f"{float(tolerance):.3e} (κ = {condition:.2f})"
    )


def _agn_logpdf(x: np.ndarray, zeta: float, alpha: float, kappa: float) -> np.ndarray:
    """Return the asymmetric generalised normal log-density for κ < 0.

    Written without the library. The law is that of X = ζ + α/κ − (α/κ) e^{−κZ} with
    Z standard normal (Hosking and Wallis 1997, Appendix A), so for κ < 0,
    X − (ζ + α/κ) is lognormal with shape −κ and scale −α/κ.

    Parameters
    ----------
    x : numpy.ndarray
        The points.
    zeta, alpha, kappa : float
        The location ζ, the scale α > 0 and the shape κ < 0.

    Returns
    -------
    numpy.ndarray
        The log-density at each point; −inf everywhere for α ≤ 0 or κ ≥ 0.
    """
    if kappa >= 0.0 or alpha <= 0.0:
        return np.full(np.shape(x), -np.inf)
    return scipy.stats.lognorm.logpdf(
        x, s=-kappa, loc=zeta + alpha / kappa, scale=-alpha / kappa
    )


@known_defect("N-9")
@pytest.mark.heavy
@pytest.mark.parametrize("family", ["student_t", "ig", "asym_gen_normal"])
def test_n_9_fit_small_scale_start(family):
    """Three default fits on data scaled by 0.01, against the fits of the data.

    N-9: the fits of ``student_t`` with ``method="mle"``, ``ig`` and
    ``asym_gen_normal`` return their starting values, in every digit, when the data
    are scaled by 0.01. Their optimiser starts from a moment estimate, steps about
    0.1 in the raw parameters and keeps the best iterate, and at this scale no step
    improves on the start; with 1,000 steps instead of 100 the three return the
    same starting values. The cause is that of D-4a-10a and D-4a-10b (gamma and
    GIG). With one correction of it made in memory, each fit run on the data
    divided by their standard deviation and its parameters mapped back by the map
    below, the three cases pass, with gaps −6.4e-5, −2.1e-5 and 0, and so do the
    tests of D-4a-10a and D-4a-10b.

    Correctly the fit of the scaled sample is the fit of the sample itself mapped by
    the exact map of x → c·x: location and scale times c, shapes unchanged. The two
    are compared on the outside log-likelihood of the scaled sample, where the
    library's fit must be at least the reference's minus 0.01; today the three fall
    short by 57.80, 3.005 and 10.26. For the Student-t and inverse gamma laws the
    reference is an outside maximum likelihood estimate of the unscaled sample,
    mapped to c = 0.01: ``scipy.stats.t.fit`` for 5,000 draws of t(3), and
    ``scipy.stats.invgamma.fit`` with the location fixed at 0 for 3,000 draws of the
    law of shape 4 and scale 3; at unit scale the library's fits are within 1.3e-4
    and 9e-6 of them.

    For the asymmetric generalised normal law, 3,000 draws at ζ = 0, α = 1,
    κ = −0.5, the reference is the library's own default fit of the unscaled
    sample, mapped, as in the test of D-4a-10b: that fit ends 1.07 below the maximum
    of the likelihood at unit scale as well, though 1.20 above the likelihood of the
    parameters the sample was drawn from, and this row does not concern that. The
    reference is tied to a value from outside the library: its log-likelihood on
    the unscaled sample, by :func:`_agn_logpdf`, must be at least that of a
    Nelder-Mead maximisation of :func:`_agn_logpdf` minus 5. Today it is 1.07
    below, and the starting values, which the fit returns at c = 0.01, are 11.33
    below, so a reference that has itself collapsed to its starting values ends the
    test as a real failure; with the correction above it is 2.79 below. Before
    that, the library's log-density is checked against :func:`_agn_logpdf` at the
    parameters the sample was drawn from, to an absolute 1e-10; the largest
    difference measured is 3.0e-14.
    """
    c = 0.01
    if family == "student_t":
        x = scipy.stats.t.rvs(3.0, size=5000, random_state=np.random.default_rng(7))
        nu, loc, scale = scipy.stats.t.fit(x)
        reference = {"nu": nu, "mu": c * loc, "sigma": c * scale}

        def loglik(p: dict) -> float:
            return float(
                np.sum(scipy.stats.t.logpdf(c * x, p["nu"], p["mu"], p["sigma"]))
            )

        fitted = student_t.fit(jnp.asarray(c * x), method="mle").params
    elif family == "ig":
        x = scipy.stats.invgamma.rvs(
            4.0, scale=3.0, size=3000, random_state=np.random.default_rng(7)
        )
        shape, _, scale = scipy.stats.invgamma.fit(x, floc=0.0)
        reference = {"alpha": shape, "beta": c * scale}

        def loglik(p: dict) -> float:
            return float(
                np.sum(scipy.stats.invgamma.logpdf(c * x, p["alpha"], scale=p["beta"]))
            )

        fitted = ig.fit(jnp.asarray(c * x)).params
    else:
        x = -2.0 + 2.0 * np.exp(0.5 * np.random.default_rng(8).standard_normal(3000))
        library = np.asarray(
            asym_gen_normal.logpdf(
                jnp.asarray(x), params={"zeta": 0.0, "alpha": 1.0, "kappa": -0.5}
            )
        ).ravel()
        _require(
            np.allclose(library, _agn_logpdf(x, 0.0, 1.0, -0.5), rtol=0.0, atol=1e-10),
            "the library's asymmetric generalised normal log-density against "
            "_agn_logpdf at ζ = 0, α = 1, κ = −0.5",
        )
        maximum = _nelder_mead_maximum(
            lambda p: float(np.sum(_agn_logpdf(x, *p))), [[0.0, 1.0, -0.5]]
        )
        base = {
            key: float(value)
            for key, value in asym_gen_normal.fit(jnp.asarray(x)).params.items()
        }
        loglik_base = float(
            np.sum(_agn_logpdf(x, base["zeta"], base["alpha"], base["kappa"]))
        )
        _require(
            loglik_base >= maximum - 5.0,
            f"the reference fit {base} has log-likelihood {loglik_base!r}, more than 5 "
            f"below {maximum!r}, that of the outside maximisation",
        )
        reference = {
            "zeta": c * base["zeta"],
            "alpha": c * base["alpha"],
            "kappa": base["kappa"],
        }

        def loglik(p: dict) -> float:
            return float(np.sum(_agn_logpdf(c * x, p["zeta"], p["alpha"], p["kappa"])))

        fitted = asym_gen_normal.fit(jnp.asarray(c * x)).params
    _require_finite(loglik(reference), "the log-likelihood of the reference")
    observed = {key: float(value) for key, value in fitted.items()}
    gap = loglik(observed) - loglik(reference)
    assert gap >= -0.01, (
        f"{family} fit of data scaled by {c}: {observed}, log-likelihood {gap:+.4f} "
        f"against the reference {reference}"
    )


@pytest.fixture
def agg_figures_closed() -> Iterator[None]:
    """Draw with matplotlib's Agg backend, and close every figure after the test.

    Yields
    ------
    None
        Once the backend is set; the figures are closed when the test ends, however
        it ends.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    yield
    plt.close("all")


@known_defect("N-10")
@pytest.mark.usefixtures("agg_figures_closed")
@pytest.mark.parametrize("plot", ["plot_acf", "plot_pacf"])
def test_n_10_correlogram_band_column(plot):
    """The confidence band of the ACF and PACF plots for a series of shape (n, 1).

    N-10: ``plot_acf`` and ``plot_pacf`` take the sample size n of their band
    ±z(α/2)/√n from the last axis of the series, so for a series of shape (n, 1)
    they draw the band of a sample of size 1, ±1.96, while the correlations they
    draw are those of the series (``acf`` of the (n, 1) array equals that of the
    (n,) array). Correctly the band is ±z(0.975)/√400 = ±0.097998 for the 400 values
    here, that of the same series of shape (n,), or the call raises ``ValueError``
    for a series of that shape, the class the library's own checks of an input's
    shape raise (the ``rvs`` of the time-series models for a ``u`` of more than two
    dimensions); the test accepts either, and any other exception fails it. The band
    is read as the largest ordinate of the region the plot fills, and the control
    first reads it for the series of shape (n,). Relative tolerance 1e-9: the band is
    z(0.975)/√n computed in floating point. The fixture ``agg_figures_closed`` draws
    with the Agg backend and closes the figures after the test.
    """
    import matplotlib.collections
    from matplotlib.axes import Axes

    def band(ax: Axes) -> float:
        """The largest ordinate of the filled regions of a plot."""
        return max(
            float(np.max(path.vertices[:, 1]))
            for collection in ax.collections
            if isinstance(collection, matplotlib.collections.PolyCollection)
            for path in collection.get_paths()
        )

    function = {"plot_acf": plot_acf, "plot_pacf": plot_pacf}[plot]
    y = np.random.default_rng(0).standard_normal(400)
    expected = scipy.stats.norm.ppf(0.975) / np.sqrt(400.0)
    control = band(function(jnp.asarray(y), lags=5))
    _require(
        abs(control - expected) <= 1e-9 * expected,
        f"the band {control} of the series of shape (400,)",
    )
    column = jnp.asarray(y[:, None])
    if raised(lambda: function(column, lags=5), ValueError):
        return
    observed = band(function(column, lags=5))
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=1e-9,
        atol=0.0,
        err_msg=f"{plot} band for a series of shape (400, 1)",
    )


# The probabilities of the recorded input ``univariate.gamma/q15`` of the snapshot
# store, written out: thirteen of its fifteen. The two left out, 1e-8 and 1 − 1e-8, lie
# beyond the clamp of D-4a-14a, where the Brent path returns the quantile at 1e-5 or
# 1 − 1e-5; that is D-4a-14a's defect, not N-11's.
_GAMMA_Q13 = [
    0.0,
    1e-4,
    1e-3,
    0.01,
    0.05,
    0.25,
    0.5,
    0.75,
    0.95,
    0.99,
    0.999,
    0.9999,
    1.0,
]


@known_defect("N-11")
@pytest.mark.parametrize(
    ("dist", "params", "reference", "probabilities"),
    [
        pytest.param(
            gamma,
            {"alpha": 0.3, "beta": 0.5},
            scipy.stats.gamma(0.3, scale=2.0),
            _GAMMA_Q13,
            id="gamma0.3-q13",
        ),
        pytest.param(
            normal,
            {"mu": 50.0, "sigma": 0.2},
            scipy.stats.norm(50.0, 0.2),
            np.linspace(0.001, 0.999, 41).tolist(),
            id="normal50-grid41",
        ),
    ],
)
def test_n_11_brent_quantile_grid(dist, params, reference, probabilities):
    """The Brent quantile at every probability of a grid.

    N-11: ``ppf(..., brent=True)`` returns wrong quantiles at probabilities that the
    clamp of D-4a-14a leaves alone. For the gamma law of shape 0.3 and rate 0.5 it
    returns −1.152e-6 at q = 1e-4 and −1.024e-6 at q = 1e-3, negative numbers
    outside the support, where the quantiles are 6.473e-14 and 1.395e-10, and
    2.638e-7 against 3.004e-7 at q = 0.01. For normal(50, 0.2) it is off by more
    than a relative 1e-6 at 15 of the 41 probabilities from 0.001 to 0.999, by up to
    471σ at q = 0.2006 (143.97 against 49.83), and it decreases at 6 of the 40 steps;
    by the measure of 1e-6σ, normal(50, 0.2) is wrong at 18 of the 41,
    normal(50, 1), normal(20, 1), normal(10, 0.5) and normal(0, 1e-3) at fewer, and
    normal(0, 1) and normal(−20, 40) at none. The correct values are SciPy's
    quantiles, ``scipy.stats.gamma(0.3, scale=2).ppf`` (the scale being the
    reciprocal of the rate) and ``scipy.stats.norm(50, 0.2).ppf``. The gamma grid is
    the recorded input of fifteen probabilities less two, written out in
    ``_GAMMA_Q13``. Its ends, 0 and +∞ at q = 0 and 1, are right today and must
    stay exact. The two left out, 1e-8 and 1 − 1e-8, lie beyond the clamp, where
    the Brent path returns the quantile at 1e-5 or 1 − 1e-5 (−1.165e-6 and 17.646,
    against 3.004e-27 and 30.740): that is what D-4a-14a's defect does to this law,
    and it is not this row's.

    Tolerance at each probability inside (0, 1): the precision rule of
    ``_agrees_to_precision``, |x − x_ref| ≤ 32·max(1, κ)·eps·|x_ref| with
    κ = q / (|x_ref|·f(x_ref)) from SciPy's density: the quantile in all but the
    last one or two digits of float64. This replaces a relative 1e-6. For the gamma
    law κ is 1/α = 3.33 at q up to 0.05 and rises to 1,366 at q = 0.9999, so the
    tolerance runs from 2.4e-14 to 9.7e-12 relative; for normal(50, 0.2) κ is at
    most 0.064 up to q = 0.974 and 1.17 at q = 0.999, so the tolerance is 7.1e-15
    relative (8.3e-15 at q = 0.999). Today the gamma law is
    outside it at q = 1e-4, 1e-3, 0.01 and 0.05, by 7.5e20, 3.1e17, 5.1e12 and 11.6
    times the tolerance, and normal(50, 0.2) at 21 of its 41 probabilities, 18 of
    them by more than ten times (up to 2.7e14 times, at q = 0.2006), so the test
    fails on every machine. The quantiles from 0.25 to 0.9999 of the gamma law are
    within 0.41 of its tolerance today.

    The Brent path returns x(t) for a float64 number t in (−1, 1) (N-86), through the
    map quadax gives the support (``_tspace_to_x``), so each value it can return is
    the image of a float64 t near the root. The map differs by support. On
    (−∞, ∞) it is the tangent x = tan(πt/2), and normal(50, 0.2) uses it: its
    neighbouring tangents lie about 8.6e-15 relative apart, 1.2 times the
    tolerance, the nearest to the quantile is within 0.75 of the tolerance at all 41
    probabilities (JAX's tangent and NumPy's agree), and the nearest on the other
    side of the root is 1.03 to 1.5 times the tolerance away at 29 of the 41. So
    the normal case needs no repair of N-86: a repair of this row's defect passes
    it if its iteration ends on the tangent nearest the root, with a margin of 0.25
    of the tolerance at the worst probability, and one that ends on the farther of
    the two tangents next to the root fails at those 29 probabilities. On [0, ∞) the
    map is x = −1 + 2/(1 − t), and the gamma law uses it: its float64 images near
    x = 0 are about 2.2e-16 apart in absolute terms, a relative spacing that grows
    as the quantile shrinks, and the image nearest the quantile is 7.1e10, 6.7e6,
    2.2e3 and 11.6 tolerances from it at q = 1e-4, 1e-3, 0.01 and 0.05 (0.27 at
    q = 0.25, and at most 0.009 from q = 0.5 to 0.9999). So the gamma case does need
    N-86: no repair of the clamp alone can bring those four probabilities inside the
    tolerance, and the case passes only once the solve has finer resolution than the
    map gives (a solve in x, or another map).
    """
    q = np.asarray(probabilities, dtype=float)
    expected = reference.ppf(q)
    inner = (q > 0.0) & (q < 1.0)
    _require_finite(expected[inner], "SciPy's quantiles inside (0, 1)")
    observed = np.ravel(
        np.asarray(dist.ppf(jnp.asarray(q), params=params, brent=True), dtype=float)
    )
    _require(observed.shape == q.shape, f"ppf gave {observed.shape} for {q.shape}")
    condition = q[inner] / (np.abs(expected[inner]) * reference.pdf(expected[inner]))
    agree, tolerance = _agrees_to_precision(observed[inner], expected[inner], condition)
    ends = observed[~inner] == expected[~inner]
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.abs(observed[inner] - expected[inner]) / np.abs(expected[inner])
    relative = np.where(np.isnan(relative), np.inf, relative)
    worst = "; ".join(
        f"q = {q[inner][i]:.6g}: {observed[inner][i]:.7g} against "
        f"{expected[inner][i]:.7g}, relative error {relative[i]:.3g}, "
        f"{relative[i] / tolerance[i]:.3g} times the tolerance"
        for i in np.argsort(-relative / tolerance)[:2]
    )
    assert bool(np.all(agree)) and bool(np.all(ends)), (
        f"Brent quantiles of {dist.name} {params}: "
        f"{int(np.sum(~agree))} of {int(inner.sum())} probabilities inside (0, 1) "
        f"outside the tolerance, {int(np.sum(~ends))} of {int((~inner).sum())} ends "
        f"not exact; the two worst: {worst}"
    )


# The points of N-12: for each family a recorded parameter set of the snapshot store,
# an end of the support at which its recorded density and log-density are NaN, a
# label for the end, and the limits of the density and of its logarithm there. The
# NIG law has two sets, skewed to the right and to the left.
_N12_GH = {"lamb": 0.0, "chi": 1.0, "psi": 1.0, "mu": 0.0, "sigma": 1.0, "gamma": 0.0}
_N12_SKEWED_T = {"nu": 4.5, "mu": 0.0, "sigma": 1.0, "gamma": 1.0}
_N12_DENSITY_ENDS = [
    (gamma, {"alpha": 1.0, "beta": 0.4}, 0.0, "0", 0.4, float(np.log(0.4))),
    (gamma, {"alpha": 1.0, "beta": 0.4}, np.inf, "inf", 0.0, -np.inf),
    (gh, _N12_GH, -np.inf, "minus-inf", 0.0, -np.inf),
    (gh, _N12_GH, np.inf, "inf", 0.0, -np.inf),
    (ig, {"alpha": 1.0, "beta": 1.0}, 0.0, "0", 0.0, -np.inf),
    (lognormal, {"mu": 0.0, "sigma": 1.0}, 0.0, "0", 0.0, -np.inf),
    (
        nig,
        {"alpha": 2.5, "beta": 1.5, "delta": 1.0, "mu": 0.0},
        np.inf,
        "inf",
        0.0,
        -np.inf,
    ),
    (
        nig,
        {"alpha": 1.2, "beta": -0.9, "delta": 0.6, "mu": -1.0},
        -np.inf,
        "minus-inf",
        0.0,
        -np.inf,
    ),
    (skewed_t, _N12_SKEWED_T, -np.inf, "minus-inf", 0.0, -np.inf),
    (skewed_t, _N12_SKEWED_T, np.inf, "inf", 0.0, -np.inf),
    (wald, {"mu": 1.0, "lamb": 1.0}, 0.0, "0", 0.0, -np.inf),
    (wald, {"mu": 1.0, "lamb": 1.0}, np.inf, "inf", 0.0, -np.inf),
]


@known_defect("N-12")
@pytest.mark.parametrize(
    ("dist", "params", "function", "x", "expected"),
    [
        pytest.param(
            dist, params, function, x, limit, id=f"{dist.name}-{function}-{end}"
        )
        for dist, params, x, end, pdf_limit, logpdf_limit in _N12_DENSITY_ENDS
        for function, limit in (("pdf", pdf_limit), ("logpdf", logpdf_limit))
    ]
    + [
        pytest.param(
            lognormal,
            {"mu": 0.0, "sigma": 1.0},
            "logcdf",
            -1.0,
            -np.inf,
            id="LogNormal-logcdf-minus-1",
        )
    ],
)
def test_n_12_density_at_support_ends(dist, params, function, x, expected):
    """Densities at the ends of the support, and a log-cdf below it.

    N-12: ``pdf`` and ``logpdf`` return NaN at ends of the support of seven
    families, and lognormal ``logcdf`` returns NaN at −1, below the support. The
    cases are every point at which the recorded outputs of the status audit of
    December 2026 hold NaN, each function at each end, on one recorded parameter
    set per family: the gamma law with α = 1 at 0 and at +∞; gh with γ = 0 and
    skewed_t with γ = 1 at −∞ and at +∞; ig and lognormal at 0; wald at 0 and at
    +∞; and nig at the end its skewness points to, +∞ for β = 1.5 and −∞ for
    β = −0.9, its other end being right today (0 and −∞). Correctly each returns
    its limit, as B2-10 asks of the copula densities at the edge: the density of
    the gamma law with α = 1 and rate β at 0 is β, here 0.4 with logarithm
    log 0.4 = −0.916291 (``scipy.stats.gamma(1, scale=2.5)`` gives both); every
    other density here tends to 0 and its logarithm to −∞, and the log-cdf below
    the support is −∞. Relative tolerance 1e-12 on the finite limits, which are
    exact; a limit of 0 or −∞ must be matched exactly.
    """
    observed = _first(getattr(dist, function)(jnp.asarray([x]), params=params))
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=1e-12,
        atol=0.0,
        err_msg=f"{dist.name}.{function} at x = {x} with {params}",
    )


@known_defect("N-13")
@pytest.mark.parametrize("variable", ["mu", "alpha", "beta"])
def test_n_13_gen_normal_cdf_gradient_centre(variable):
    """The derivatives of the generalised normal cdf at its centre.

    N-13: the automatic derivatives of ``gen_normal.cdf`` at x = μ are NaN, in μ, α
    and β, in both precisions (the stored outputs of the status audit of December
    2026 hold NaN at the parameter sets with β = 2). At x = μ the cdf is ½ for every
    α and β, so its derivatives in α and β are 0, and its derivative in μ is minus
    the density there, −β / (2αΓ(1/β)) (the density of ``scipy.stats.gennorm``):
    −1/√π = −0.5641896 at μ = 0, α = 1, β = 2. Absolute tolerance 1e-10: the cdf is
    smooth at its centre for β = 2, and the closed forms are exact. The Brent-path
    cases of row B2-7 (the derivatives of the quantile at the median) rest on this
    row: the backward rule of that quantile takes its parameter derivatives from
    these, at x = μ.
    """
    params = {
        "mu": jnp.asarray(0.0),
        "alpha": jnp.asarray(1.0),
        "beta": jnp.asarray(2.0),
    }
    expected = {
        "mu": -2.0 / (2.0 * scipy.special.gamma(0.5)),
        "alpha": 0.0,
        "beta": 0.0,
    }[variable]
    _require_finite(expected, "the closed form of the derivative")

    def cdf(p: dict) -> jax.Array:
        return jnp.sum(gen_normal.cdf(jnp.asarray([0.0]), params=p))

    observed = float(jax.grad(cdf)(params)[variable])
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=0.0,
        atol=1e-10,
        err_msg=f"∂/∂{variable} of the generalised normal cdf at x = μ",
    )


@known_defect("N-14")
def test_n_14_gen_normal_logpdf_alpha_cusp():
    """The α-derivative of the generalised normal log-density at its centre, β < 1.

    N-14: the automatic derivative of ``gen_normal.logpdf`` in α at x = μ is NaN
    when β < 1, in both precisions (the stored float32 output of the status audit
    of December 2026 at μ = −1, α = 0.5, β = 0.6, and the same call in 64-bit
    mode). At x = μ the log-density is log β − log 2 − log α − log Γ(1/β), so its
    derivative in α is −1/α = −2 here. The derivative in μ is not asserted: for
    β < 1 the density has a cusp at μ, where the one-sided derivatives are
    infinite. Relative tolerance 1e-12 with ``atol=0.0``: the closed form is exact,
    and in 64-bit mode the library's derivative in α at x = μ equals −1/α exactly
    at β = 2 (α = 1 and α = 2.5).
    """
    params = {
        "mu": jnp.asarray(-1.0),
        "alpha": jnp.asarray(0.5),
        "beta": jnp.asarray(0.6),
    }

    def logpdf(p: dict) -> jax.Array:
        return jnp.sum(gen_normal.logpdf(jnp.asarray([-1.0]), params=p))

    observed = float(jax.grad(logpdf)(params)["alpha"])
    np.testing.assert_allclose(
        observed,
        -2.0,
        rtol=1e-12,
        atol=0.0,
        err_msg="∂/∂α of the generalised normal log-density at x = μ, β = 0.6",
    )


@known_defect("N-15")
@pytest.mark.parametrize(
    "output", ["gen_normal", "clayton_copula", "AR", "MA", "ArmaGarch"]
)
def test_n_15_float32_outputs_64_bit(output):
    """Outputs that stay float32 in 64-bit mode.

    N-15: these outputs have dtype float32 whatever the precision of the session:
    the skewness of ``gen_normal.stats`` (the literal ``jnp.float32(0.0)``), the θ of
    an Archimedean copula's ``example_params`` (``jnp.float32``), and the empty root
    moduli in the ``stats`` of an AR(1) model (its MA moduli) and of an MA(1) model
    (its AR moduli), and in those of an ArmaGarch model whose mean has no MA part
    (its MA moduli, from a copy of the same literal in ``arma_garch.py``; the case
    has an AR(1) mean and a GARCH(1, 1) variance, built from its parameters), all
    ``jnp.abs`` of ``jnp.zeros((0,), dtype=jnp.complex64)``. An ARMA model with
    q = 0 takes the AR case's path, and an ArmaGarch model with p = 0 takes the MA
    case's (``ar_polynomial_roots`` in ``_stationarity.py``). ``EXPECTED_DTYPES`` in
    ``copulax/tests/_snapshots/cases.py`` lists those the snapshot store records as
    its outputs outside the working precision, fourteen entries that a repair must
    delete, since the store refuses a recording in which a listed case has no such
    output: the skewness at three parameter sets,
    the θ of AMH (d = 2) and of Clayton, Frank, Gumbel and Joe (d = 2 and 3), and
    the ``stats`` of AR and MA (the store's ArmaGarch cases have an ARMA(1, 1) mean,
    so none of their moduli is empty). The case ``clayton_copula`` stands for every
    Archimedean family: the θ comes from the ``example_params`` they share, and in
    this session it is float32 for all five, while the independence copula has no θ.
    Correctly an output has the session's default float dtype,
    ``jnp.result_type(float)``, float64 in this module's 64-bit sessions; the values
    themselves are right.
    """
    expected = jnp.result_type(float)
    _require(expected == jnp.float64, f"the session's default float {expected}")
    if output == "gen_normal":
        value = gen_normal.stats(params={"mu": 0.0, "alpha": 1.0, "beta": 2.0})[
            "skewness"
        ]
    elif output == "clayton_copula":
        value = clayton_copula.example_params(dim=2)["copula"]["theta"]
    elif output == "AR":
        model = AR(
            p=1,
            residual_dist=normal,
            phi=[0.5],
            theta=[],
            mu=0.0,
            sigma_eps=1.0,
            residual_params={},
        )
        value = model.stats()["ma_root_moduli"]
    elif output == "MA":
        model = MA(
            q=1,
            residual_dist=normal,
            phi=[],
            theta=[0.4],
            mu=0.0,
            sigma_eps=1.0,
            residual_params={},
        )
        value = model.stats()["ar_root_moduli"]
    else:
        joint = ArmaGarch(
            (1, 0),
            GARCH,
            (1, 1),
            residual_dist=normal,
            phi=[0.5],
            theta=[],
            mu=0.0,
            var_params={"omega": 0.1, "alpha": [0.1], "beta": [0.8]},
            residual_params={},
        )
        value = joint.stats()["ma_root_moduli"]
    observed = jnp.asarray(value).dtype
    assert observed == expected, (
        f"{output}: dtype {observed} in a session whose default float is {expected}"
    )


@known_defect("N-16")
def test_n_16_trigamma_at_infinity():
    """The trigamma function at +∞.

    N-16: ``copulax.special.trigamma(+∞)`` is NaN. The trigamma function ψ'(x)
    decreases to 0 as x → ∞ (ψ'(x) ~ 1/x), and ``scipy.special.polygamma(1, inf)``
    is 0; the library itself returns 1.00000000005e-10 at x = 1e10, SciPy's value.
    The limit 0 is exact, so the tolerance is 0.
    """
    expected = float(scipy.special.polygamma(1, np.inf))
    _require(expected == 0.0, f"SciPy's trigamma at +∞, {expected}")
    observed = _first(trigamma(jnp.asarray([np.inf])))
    assert observed == expected, f"trigamma(+∞) = {observed}, the limit is 0"


@known_defect("N-17")
@pytest.mark.parametrize("function", ["kv", "log_kv"])
@pytest.mark.parametrize("order", [15.0, 40.0])
def test_n_17_bessel_k_at_infinity(function, order):
    """The modified Bessel function of the second kind at x = +∞.

    N-17: ``copulax.special.kv`` and ``log_kv`` at x = +∞ are NaN for the orders 15
    and 40 (at order 0.5 they return 0 and −∞). K_v(x) decreases to 0 as x → ∞ for
    every order (K_v(x) ~ √(π/(2x)) e^{−x}), and ``scipy.special.kv(v, inf)`` is 0,
    so the correct values are 0 and −∞, matched exactly.
    """
    _require(
        float(scipy.special.kv(order, np.inf)) == 0.0,
        f"SciPy's K_{order} at +∞",
    )
    expected = 0.0 if function == "kv" else -np.inf
    call = kv if function == "kv" else log_kv
    observed = _first(call(order, jnp.asarray([np.inf])))
    assert observed == expected, (
        f"{function}({order}, +∞) = {observed}, the limit is {expected}"
    )


@known_defect("N-18")
@pytest.mark.parametrize("function", ["igammainv", "igammacinv"])
@pytest.mark.parametrize(
    ("a", "p"),
    [
        pytest.param(2.0, -0.1, id="a-2-p-minus-0.1"),
        pytest.param(2.0, 1.1, id="a-2-p-1.1"),
        pytest.param(-1.0, 0.5, id="a-minus-1-p-0.5"),
    ],
)
def test_n_18_inverse_gamma_outside_domain(function, a, p):
    """The inverse regularised incomplete gamma functions outside their domain.

    N-18: ``copulax.special.igammainv(2, p)`` returns 0 at p = −0.1 and +∞ at
    p = 1.1, and ``igammacinv`` the reverse; no x has a regularised incomplete gamma
    value outside [0, 1]. At a negative shape, outside the documented "positive
    shape parameter", both return 3.0234e307 at a = −1 for p = 0.5, where P(−1, x)
    is not defined, so no x solves either equation. Both functions run their
    iteration on any a and p and end by mapping p ≤ 0 to 0 and p ≥ 1 to +∞
    (``_igammainv_impl``, ``special.py:822-935``), with no check of either argument,
    so one check of the arguments, of the sign of a and of p against [0, 1],
    repairs every case. Correctly all return NaN, as ``scipy.special.gammaincinv``
    and ``gammainccinv`` do. At a < 0 the function P(a, ·) itself is not defined,
    so a refusal of the call is as correct as NaN and the test accepts it; at p
    outside [0, 1] the function is defined and no x reaches p, and the test asks
    NaN, SciPy's answer and the library's quantiles'. A guard requires SciPy's NaN
    at each case, and a control the function's value at a = 2, p = 0.5 against
    SciPy (relative 1e-12), so that neither a repair that returns NaN everywhere nor
    a call that fails for another reason passes. The test runs in float64; in
    float32 the value at a = −1 is +∞ (measured, not asserted).

    The shape a = 0 is not a case. There both functions return 2.2e-308 for p = 0.5
    (1.2e-38 in float32), the smallest normal number, below which the iteration does
    not let its value fall: 0, as far as the iteration represents it. Two answers
    are defensible there. SciPy returns NaN for p in (0, 1), and 0 and +∞ at p = 0
    and 1 (the reverse for the complementary inverse): P(0, x) is 1 for every x > 0,
    so no x solves P(0, x) = p. Against that, 0 is the limit of the quantile as
    a → 0 and the generalised inverse inf{x : P(0, x) ≥ p}, and R returns it:
    ``qgamma(0.5, shape = 0)`` is 0, where ``qgamma(0.5, shape = -1)`` is NaN and
    ``qgamma(0.5, shape = 1e-3)`` is 5.2e-302 (R 4.6.0). Since both answers are
    defensible, the test asserts neither.
    """
    reference = (
        scipy.special.gammaincinv
        if function == "igammainv"
        else scipy.special.gammainccinv
    )
    _require(bool(np.isnan(reference(a, p))), f"SciPy's {function} at a = {a}, p = {p}")
    call = igammainv if function == "igammainv" else igammacinv
    control = _first(call(2.0, jnp.asarray([0.5])))
    expected = float(reference(2.0, 0.5))
    _require(
        abs(control / expected - 1.0) <= 1e-12,
        f"{function}(2, 0.5) = {control!r} against SciPy's {expected!r}",
    )
    probability = jnp.asarray([p])
    returned = {}

    def library_call() -> None:
        returned["value"] = jax.block_until_ready(call(a, probability))

    if a < 0.0:
        if raised(library_call, Exception):
            return
    else:
        library_call()
    observed = _first(returned["value"])
    assert np.isnan(observed), f"{function}({a}, {p}) = {observed}, correctly NaN"


@known_defect("N-19")
def test_n_19_stdtr_zero_df():
    """The Student-t cdf with zero degrees of freedom.

    N-19: ``copulax.special.stdtr(0, t)`` returns 0 for t < 0, 1 for t > 0 and NaN
    at t = 0. There is no Student-t law with 0 degrees of freedom, so correctly the
    result is NaN everywhere, as ``scipy.special.stdtr(0, t)`` gives.
    """
    points = np.array([-1e6, -2.0, -1e-6, 0.0, 1e-6, 2.0, 1e6])
    _require(
        bool(np.all(np.isnan(scipy.special.stdtr(0.0, points)))),
        "SciPy's stdtr with df = 0",
    )
    observed = np.asarray(stdtr(0.0, jnp.asarray(points)), dtype=float)
    assert np.all(np.isnan(observed)), (
        f"stdtr(0, t) at t = {points.tolist()}: {observed.tolist()}, correctly NaN"
    )


def _adf_design(
    y: np.ndarray, lags: int, trend: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Return the design and the regressand of the ADF regression.

    Written without the library: the regressand Δy_t over the n − 1 − lags usable
    values, and the columns 1, the trend t = 1, …, n − 1 − lags (with ``trend``),
    y_{t−1} and Δy_{t−1}, …, Δy_{t−lags}, in that order.

    Parameters
    ----------
    y : numpy.ndarray
        The series.
    lags : int
        The number of lagged differences, at least 1.
    trend : bool
        Whether the regression has a trend beside its constant.

    Returns
    -------
    tuple of numpy.ndarray
        The design and the regressand.
    """
    y = np.asarray(y, dtype=float)
    dy = np.diff(y)
    n = dy.size - lags
    deterministic = [np.ones(n), np.arange(1.0, n + 1.0)] if trend else [np.ones(n)]
    design = np.column_stack(
        deterministic + [y[lags:-1]] + [dy[lags - i : -i] for i in range(1, lags + 1)]
    )
    return design, dy[lags:]


def _adf_trend_statistic(y: np.ndarray, lags: int, trend: bool = True) -> float:
    """Return the ADF statistic with a constant and a trend, or a constant only.

    Written without the library. The regression is
    Δy_t = a + b·t + γ y_{t−1} + Σ_{i ≤ lags} δ_i Δy_{t−i} + e_t
    over the n − 1 − lags usable values (without the term b·t when ``trend`` is
    false), by least squares in float64, and the statistic is γ̂ over its standard
    error with the residual variance divided by the degrees of freedom.

    Parameters
    ----------
    y : numpy.ndarray
        The series.
    lags : int
        The number of lagged differences, at least 1.
    trend : bool
        Whether the regression has a trend beside its constant; the default, a
        trend, is the regression ``"ct"`` and ``False`` is ``"c"``.

    Returns
    -------
    float
        The statistic.
    """
    design, target = _adf_design(y, lags, trend)
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    resid = target - design @ coef
    variance = resid @ resid / (target.size - design.shape[1])
    covariance = variance * np.linalg.inv(design.T @ design)
    column = 2 if trend else 1
    return float(coef[column] / np.sqrt(covariance[column, column]))


@known_defect("N-20")
@pytest.mark.float32
def test_n_20_adf_trend_float32():
    """The ADF statistic with a trend in float32.

    N-20: in float32, ``adf(..., regression="ct")`` returns a NaN statistic where
    the 64-bit one is finite; the stored outputs of the status audit of December
    2026 hold NaN in 6 of their 8 cases with a trend. The cause is the conditioning
    of the regression: here the Gram matrix of its design has condition number
    3.1e6, above 0.1/eps = 8.4e5 in single precision, and 84 with the trend divided
    by its length, a change that leaves the statistic as it is. Row N-82 holds the
    same solve and the same repair at other scales, lengths and functions
    (``arch_lm``, ``kpss`` and ``adf``, in both precisions). The series is an
    AR(1) with coefficient 0.6 over 500 standard normals of NumPy's generator with
    seed 42, and the test uses 18 lags. The reference is
    :func:`_adf_trend_statistic` in float64, −6.046410, which the library's 64-bit
    statistic matches to 1e-14. Relative tolerance 1e-4, the size of the tolerances
    of this module's other float32 tests: in the two stored cases with a trend where
    float32 gives a finite statistic today, both with 4 lags, it is within a
    relative 2.2e-6 of the 64-bit one (−11.181461 against −11.181437 for the
    IGARCH(1, 1) series) and 3.9e-7 (the AR(1) series).
    """
    z = np.random.default_rng(42).standard_normal(500)
    y = np.empty(500)
    previous = 0.0
    for t, z_t in enumerate(z):
        previous = 0.6 * previous + z_t
        y[t] = previous
    expected = _adf_trend_statistic(y, 18)
    _require_finite(expected, "the statistic in float64")
    observed = float(
        adf(jnp.asarray(y, dtype=jnp.float32), regression="ct", lags=18)["statistic"]
    )
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=1e-4,
        atol=0.0,
        err_msg="ADF statistic with a constant and trend, 18 lags, float32",
    )


@known_defect("N-21")
def test_n_21_student_t_variance_heavy_tails():
    """The variance and standard deviation of the Student-t law at ν = 1.2.

    N-21: ``student_t.stats`` gives NaN for the variance and the standard deviation
    at ν = 1.2. For 1 < ν ≤ 2 the mean exists and the variance diverges, so the
    correct values are +∞, as ``scipy.stats.t(1.2).var()`` gives and as the library
    reports divergent moments elsewhere; they are matched exactly.
    """
    _require(bool(np.isposinf(scipy.stats.t(1.2).var())), "SciPy's variance at ν = 1.2")
    stats = student_t.stats(params={"nu": 1.2, "mu": 0.0, "sigma": 1.0})
    observed = {key: float(stats[key]) for key in ("variance", "std")}
    assert all(np.isposinf(value) for value in observed.values()), (
        f"Student-t at ν = 1.2: {observed}, correctly +∞"
    )


@known_defect("N-22")
@pytest.mark.parametrize("dim", [2, 5])
def test_n_22_mvt_student_t_skewness(dim):
    """The skewness of the multivariate Student-t law at ν = 2.5.

    N-22: ``mvt_student_t.stats`` gives a skewness of 0 in every coordinate at
    ν = 2.5. A coordinate is a univariate t law with 2.5 degrees of freedom, whose
    third absolute moment is infinite for ν ≤ 3, so its skewness does not exist and
    correctly is NaN, as ``scipy.stats.t(2.5).stats(moments="s")`` gives.
    """
    _require(
        bool(np.isnan(scipy.stats.t(2.5).stats(moments="s"))),
        "SciPy's skewness at ν = 2.5",
    )
    params = {"nu": jnp.asarray(2.5), "mu": jnp.zeros((dim, 1)), "sigma": jnp.eye(dim)}
    observed = np.asarray(mvt_student_t.stats(params=params)["skewness"], dtype=float)
    assert np.all(np.isnan(observed)), (
        f"skewness at ν = 2.5, d = {dim}: {observed.ravel().tolist()}, correctly NaN"
    )


# The one warning that the child interpreters of N-23 turn into an error: the option's
# message field is matched against the start of the warning's text.
_IMPLICIT_NONE_IS_AN_ERROR = "error:Implicit None on return values:DeprecationWarning"


def _import_copulax_in(folder: Path) -> subprocess.CompletedProcess[str]:
    """Import ``copulax`` in a fresh interpreter started in ``folder``.

    The child runs ``import copulax`` and prints the type name of
    ``copulax.__version__``. It has one warning filter of its own:
    ``-W error:Implicit None on return values:DeprecationWarning`` turns the warning
    that ``importlib.metadata`` gives for a missing ``Version`` field into an error,
    and ``PYTHONWARNINGS`` is removed from its environment, so that no warning of a
    dependency can end it. ``PYTHONSAFEPATH`` is removed as well: with ``-c`` the
    child's ``sys.path`` then begins with ``folder``, so a package and a
    ``copulax.egg-info`` there are found before any installed one. ``-B`` keeps the
    child from writing bytecode, in ``folder`` or in the installed package.

    Parameters
    ----------
    folder : pathlib.Path
        The working folder of the child.

    Returns
    -------
    subprocess.CompletedProcess of str
        The child's exit status, and its stdout and stderr as text.
    """
    environment = {
        name: value
        for name, value in os.environ.items()
        if name not in ("PYTHONWARNINGS", "PYTHONSAFEPATH")
    }
    return subprocess.run(
        [
            sys.executable,
            "-B",
            "-W",
            _IMPLICIT_NONE_IS_AN_ERROR,
            "-c",
            "import copulax; print(type(copulax.__version__).__name__)",
        ],
        cwd=folder,
        env=environment,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        check=False,
    )


@known_defect("N-23")
def test_n_23_version_unpacked_source_archive(tmp_path):
    """``import copulax`` from an unpacked source archive that is not installed.

    N-23: ``copulax/__init__.py``, lines 11 to 14, takes ``__version__`` from
    ``importlib.metadata.version("copulax")`` and catches ``PackageNotFoundError``
    only. ``MANIFEST.in`` prunes ``copulax.egg-info`` (its line 33) and setuptools
    still writes ``SOURCES.txt`` into that folder, so the source archive holds a
    ``copulax.egg-info`` with that one file; the manifest's own comment says that
    packagers run the suite from the unpacked archive. There the lookup finds that
    folder before any installed copy, and no ``Version`` in it: Python 3.11 returns
    None, and Python 3.12 and 3.13 return None with the DeprecationWarning
    "Implicit None on return values is deprecated and will raise KeyErrors.", so a
    run under ``-W error`` stops at this import, as a run of the suite from an
    archive built during the status audit of December 2026 did while loading its
    conftest. Correctly the import raises no warning and ``__version__`` is a
    string, as ``importlib.metadata.version`` returns and as the library's own
    fallback, ``"0.0.0+unknown"``, is.

    The test builds that state in a temporary folder: a copy of the package
    without its tests and bytecode, beside a ``copulax.egg-info`` that holds
    ``SOURCES.txt`` only. A child interpreter started there, in which only the
    warning of this defect is an error, imports the copy and prints the type of
    ``__version__``; the test asserts exit status 0 and ``str``, discrete values
    compared exactly. Observed for this test under Python 3.13.14: the child ends
    on the warning, and without the filter it prints ``NoneType``. Observed for the
    version call alone in such a folder: 3.11.15 returns None, 3.12.11 and 3.14.7
    end on the warning, and the pre-release 3.15.0rc1 raises
    ``importlib.metadata.MetadataNotFound``, a ``FileNotFoundError`` that the
    ``except`` does not catch. The whole import under 3.11 and 3.12 is reasoned
    from that call, which is its line 12. Each of these fails the assertion, which
    does not depend on the warning existing. The control is the same command from
    an empty folder, where the installed package must import and print ``str``.
    The folder is the archive as the manifest makes it today: a repair in the
    manifest rather than in ``copulax/__init__.py`` changes the archive, and this
    construction with it.
    """
    package = Path(str(importlib.import_module("copulax").__file__)).parent
    _require((package / "__init__.py").is_file(), f"no package at {package}")
    empty = tmp_path / "empty"
    empty.mkdir()
    archive = tmp_path / "archive"
    shutil.copytree(
        package,
        archive / "copulax",
        ignore=shutil.ignore_patterns("tests", "__pycache__"),
    )
    (archive / "copulax.egg-info").mkdir()
    (archive / "copulax.egg-info" / "SOURCES.txt").write_text(
        "copulax/__init__.py\n", encoding="utf-8"
    )
    control = _import_copulax_in(empty)
    _require(
        control.returncode == 0 and control.stdout.strip() == "str",
        "the installed package imported from an empty folder: exit status "
        f"{control.returncode}, printed {control.stdout.strip()!r}, stderr "
        f"{control.stderr.strip()[-500:]!r}",
    )
    child = _import_copulax_in(archive)
    last_line = child.stderr.strip().splitlines()[-1:]
    assert child.returncode == 0 and child.stdout.strip() == "str", (
        f"import copulax from the unpacked archive: exit status {child.returncode}, "
        f"printed {child.stdout.strip()!r}, correctly 0 and 'str'; the last line of "
        f"its stderr is {last_line}"
    )


# ---------------------------------------------------------------------------
# Defects across the library, continued
# ---------------------------------------------------------------------------


def _nested_garch11(model: str, omega: float, alpha: float, beta: float) -> object:
    """Build one of the models of N-24 at the point where it is a GARCH(1, 1).

    Parameters
    ----------
    model : str
        ``"GJR_GARCH"`` (γ = 0) or ``"GARCH_M"`` (μ = 0 and λ = 0).
    omega, alpha, beta : float
        The GARCH(1, 1) coefficients.

    Returns
    -------
    object
        The model, built from its parameters, with normal innovations.
    """
    if model == "GJR_GARCH":
        return GJR_GARCH(
            p=1,
            q=1,
            residual_dist=normal,
            omega=omega,
            alpha=[alpha],
            gamma=[0.0],
            beta=[beta],
            residual_params={},
        )
    return GARCH_M(
        p=1,
        q=1,
        residual_dist=normal,
        mu=0.0,
        lambda_m=0.0,
        omega=omega,
        alpha=[alpha],
        beta=[beta],
        residual_params={},
    )


@known_defect("N-24")
@pytest.mark.heavy
@pytest.mark.parametrize(
    "model, seed",
    [
        ("GJR_GARCH", 6),
        ("GJR_GARCH", 7),
        ("GARCH_M", 6),
        ("GARCH_M", 7),
    ],
)
def test_n_24_sample_init_converged(model, seed):
    """Two more models fitted from the sample start.

    N-24: ``fit(init="sample")`` of GJR_GARCH, GARCH_M and ArmaGarch with a GARCH
    variance reports converged True short of the maximum, as ``GARCH.fit`` does in
    row D-4a-22, whose criterion this test takes: a fit that reports converged has
    reached the maximum, so the correct behaviour is not converged True with a
    log-likelihood more than 0.1 below the reference, the larger of the default
    fit's log-likelihood and that of the point below. The sample start sets
    α = β = 0, which the constraint map clips to a persistence of 1e-6. A fit reports
    converged when ``grad_norm``, the largest absolute entry of the gradient of the
    mean negative log-likelihood in the unconstrained coordinates at the returned
    point, is below 1e-3 and no non-finite gradient was met; a case is kept only where
    that number is at most a tenth of the criterion, so that the same fit cannot end
    above the criterion on another machine. The status audit of December 2026
    recorded the same on its own series of 500 values (GJR_GARCH 6.920, GARCH_M 6.047
    and ArmaGarch 4.111 below the default fit, each converged True). The series are
    those of D-4a-22 (:func:`_garch11_path`, NumPy seeds 6 and 7, 2,000 values);
    today, from the sample start, each converged True, GJR_GARCH ends 43.46 and 74.12
    below the reference with ``grad_norm`` 1.2e-5 and 2.1e-5, and GARCH_M 43.12 and
    72.91 below with 7.7e-6 and 6.8e-5. The test holds these two models. ArmaGarch is
    not a case, because none of these series gives it one that clears the criterion
    by that margin: on seed 6 it reports converged False (``grad_norm`` 1.2e-3); on
    seed 7 it ends 0.905 below, converged True with ``grad_norm`` 4.8e-4, half the
    criterion; and of NumPy seeds 0 to 20 none gives converged True, a shortfall above
    0.1 and ``grad_norm`` at most 1e-4 (seed 14 ends 44.70 below its default fit,
    converged True, with ``grad_norm`` 4.0e-4).

    The reference is tied to a maximum computed without the library, through the
    point where each model is a GARCH(1, 1): the library's default GARCH fit, whose
    parameters are within 0.01 of the maximum of :func:`_garch11_loglik`
    (:func:`_garch11_maximum`) in that function's own terms, as in D-4a-22; the model's
    log-likelihood at that point equals that of the GARCH fit to 1e-9 relative. Both
    the default fit and that point are members of the model's family, so the larger
    of their log-likelihoods is a lower bound for its maximum (the default GJR_GARCH
    fit on seed 6 is 1.0e-5 below the point; the other default fits are above it).
    """
    eps = _garch11_path(np.random.default_rng(seed).standard_normal(_GARCH_SIZE))
    y = jnp.asarray(eps)
    garch = jax.block_until_ready(GARCH(p=1, q=1, residual_dist=normal).fit(y))
    point = [_first(value) for value in (garch.omega, garch.alpha, garch.beta)]
    shortfall = _garch11_maximum(eps, mean=False) - _garch11_loglik(
        np.array([0.0, *point]), eps
    )
    _require(
        bool(np.isfinite(shortfall)) and shortfall <= 0.01,
        f"the default GARCH fit is {shortfall:.3g} below SciPy's maximum",
    )
    nested = float(_nested_garch11(model, *point).loglikelihood(y))
    at_garch = float(garch.loglikelihood(y))
    _require(
        np.isfinite(nested) and abs(nested / at_garch - 1.0) < 1e-9,
        f"{model} at the GARCH(1, 1) point: {nested!r} against GARCH's {at_garch!r}",
    )
    make = {
        "GJR_GARCH": lambda: GJR_GARCH(p=1, q=1, residual_dist=normal),
        "GARCH_M": lambda: GARCH_M(p=1, q=1, residual_dist=normal),
    }[model]
    default = jax.block_until_ready(make().fit(y))
    at_default = float(default.loglikelihood(y))
    _require_finite(at_default, f"the default {model} fit's log-likelihood")
    reference = max(at_default, nested)
    sample = jax.block_until_ready(make().fit(y, init="sample"))
    converged = bool(np.asarray(sample.converged))
    observed = float(sample.loglikelihood(y))
    # Written so that a non-finite log-likelihood with converged True fails.
    assert not converged or observed >= reference - 0.1, (
        f"{model} fit from the sample start, seed {seed}: converged True (gradient "
        f"{float(np.asarray(sample.grad_norm)):.2e}) with log-likelihood "
        f"{observed:.6f}, {reference - observed:.3f} below the reference "
        f"{reference:.6f} (default fit {at_default:.6f})"
    )


@known_defect("N-25")
@pytest.mark.parametrize("model", ["EGARCH", "ArmaGarch"])
def test_n_25_egarch_zero_start(model):
    """The EGARCH log-likelihood from the zero pre-sample start.

    N-25: ``loglikelihood(y, init="zero")`` of EGARCH, and of ArmaGarch with an
    EGARCH variance, fills the pre-sample variance with 0, floors it at 1e-12 and
    starts the log-variance recursion at log(1e-12) = −27.6. On ordinary data the
    first standardised residual is then of order 1e5 and the next log-variance of
    order 1e5 too, so σ² overflows and the log-likelihood is −inf, which is not the
    value of the recursion the library runs: rolled in NumPy from the same start, with
    the density written in log σ² so that nothing overflows, it is finite. The data
    are 500 standard normal values (NumPy's generator seeded 2026), the model
    EGARCH(1, 1) with ω = −0.02, α = −0.10 (sign), γ = 0.20 (size), β = 0.95 and
    normal innovations, built from its parameters (an ARMA(0, 0) mean with μ = 0 for
    the joint model). On these data the first standardised residual is −4.3e5 and the
    next log-variance 1.3e5.

    A variance of 0 has no logarithm, so "zero" has more than one defensible meaning
    for a recursion in log σ², and the test accepts each: NaN or a ``ValueError``;
    the log-likelihood of the recursion started at the floor, log σ²₀ = log(1e-12)
    and z₀ = 0, −94546568814.6; or the log-likelihood with the recursion's own state
    at zero, log σ²₀ = 0 and z₀ = 0, −752.739011785. The last two come from a NumPy
    roll of the documented recursion (relative tolerance 1e-10), which is tied first
    to the library at the ``"sample"`` start (log σ²₀ = log of the sample variance,
    z₀ = 0), where the two agree to 4e-16 relative.
    """
    omega, alpha, size, beta = -0.02, -0.10, 0.20, 0.95
    y = np.random.default_rng(2026).standard_normal(500)

    def roll(log_variance: float) -> float:
        total, z = 0.0, 0.0
        for value in y:
            log_variance = (
                omega
                + alpha * z
                + size * (abs(z) - np.sqrt(2.0 / np.pi))
                + beta * log_variance
            )
            total -= 0.5 * (np.log(2.0 * np.pi) + log_variance)
            total -= 0.5 * value**2 * np.exp(-log_variance)
            z = value * np.exp(-0.5 * log_variance)
        return float(total)

    if model == "EGARCH":
        built = EGARCH(
            p=1,
            q=1,
            residual_dist=normal,
            omega=omega,
            alpha=[alpha],
            gamma=[size],
            beta=[beta],
            residual_params={},
        )
    else:
        built = ArmaGarch(
            (0, 0),
            EGARCH,
            (1, 1),
            residual_dist=normal,
            phi=[],
            theta=[],
            mu=0.0,
            var_params={
                "omega": omega,
                "alpha": [alpha],
                "gamma": [size],
                "beta": [beta],
            },
            residual_params={},
        )
    series = jnp.asarray(y)
    control = float(built.loglikelihood(series, init="sample"))
    reference = roll(float(np.log(np.var(y))))
    _require(
        np.isfinite(control) and abs(control / reference - 1.0) < 1e-12,
        f"{model} at the sample start: {control!r} against the NumPy roll's "
        f"{reference!r}",
    )
    expected = {"the floor": roll(float(np.log(1e-12))), "zero": roll(0.0)}
    _require_finite(np.array(list(expected.values())), "the NumPy rolls")
    returned: dict[str, object] = {}

    def library_call() -> None:
        returned["value"] = built.loglikelihood(series, init="zero")

    if raised(library_call, ValueError):
        return
    observed = float(returned["value"])
    assert np.isnan(observed) or any(
        abs(observed / value - 1.0) <= 1e-10 for value in expected.values()
    ), (
        f'{model}.loglikelihood(y, init="zero"): {observed!r}, neither NaN nor the '
        f"value of the recursion started at log σ² = log(1e-12) or at log σ² = 0, "
        f"{expected}"
    )


@known_defect("N-26")
@pytest.mark.float32
@pytest.mark.parametrize("under_jit", [False, True], ids=["eager", "jit"])
def test_n_26_brent_root_derivative_float32(under_jit):
    """The derivative of a root found by ``brent``, in float32.

    N-26: ``brent`` returns a root x* of g(x, c) = 0 and differentiates it by the
    implicit function theorem, dx*/dc = −(∂g/∂c)/(∂g/∂x), with ∂g/∂x taken as a central
    difference of step 1e-8. In float32 that step is below the spacing of the numbers
    near any root of order 1 (1.2e-7 at √2), so the two evaluations of g are equal, the
    slope is 0, and the correction that carries the derivative is dropped: the
    derivative comes back as 0. The same slope enters the forward value under
    ``jax.jit``, where the two compiled evaluations can differ by rounding; that is not
    asserted here, because whether they differ depends on the code generated for the
    machine.

    The equation is v² − c = 0 on the bracket [0, 2], whose root is √c; its derivative
    in c at c = 2 is 1/(2√2) = 0.35355339. Today the library returns −0.0, eager and
    under ``jax.jit``. Relative tolerance 1e-4, about 1,200 float32 spacings at 0.35.
    On every machine the step 1e-8 is below the spacing of float32 at √2, 1.2e-7, so
    x* + 1e-8 and x* − 1e-8 both equal x*, and the two evaluations of g differ only
    by how each was compiled: the derivative is 0 where they are compiled alike, and a
    number that is not 0.3536 where they are not. g(x*) is −1.1920929e-07 with the
    product rounded first and −6.8457084e-08 from one fused multiply-add, so one
    evaluation of each kind gives the slope ±2.54 and the derivative ±0.394. The
    forward root is checked first, to float32 accuracy. ``brent`` has no public name;
    the test imports it from ``copulax._src.optimize``, where the library defines it.
    """
    bounds = jnp.array([0.0, 2.0])

    def root(c: jax.Array) -> jax.Array:
        return brent(lambda v, c: v * v - c, bounds, c=c)

    function = jax.jit(root) if under_jit else root
    c = jnp.asarray(2.0, dtype=jnp.float32)
    forward = float(jax.block_until_ready(function(c)))
    _require(
        abs(forward / np.sqrt(2.0) - 1.0) <= 1e-6,
        f"the root of v * v - 2 is {forward!r}, not √2 to float32 accuracy",
    )
    derivative = float(jax.block_until_ready(jax.grad(function)(c)))
    expected = 0.5 / np.sqrt(2.0)
    assert abs(derivative / expected - 1.0) <= 1e-4, (
        f"d/dc of the root of v * v - c at c = 2 through brent in float32 "
        f"({'jitted' if under_jit else 'eager'}): {derivative!r}, where it is "
        f"{expected:.8f}"
    )


def _gen_normal_sample() -> np.ndarray:
    """Return the sample of N-27 and N-28: 500 normal draws, mean 2.9, sd 2.4.

    Returns
    -------
    numpy.ndarray
        The draws of NumPy's generator seeded 136.
    """
    return np.random.default_rng(136).normal(2.9, 2.4, 500)


@known_defect("N-27")
@pytest.mark.heavy
def test_n_27_gen_normal_fit_maximum():
    """The default fit of the generalised normal law against the maximum.

    N-27: ``GenNormal._fit_mle`` is one pass of an alternating scheme, and its
    docstring says so ("single pass"): μ₀ is the sample median (the docstring says
    the mean; ``_sample_moments`` returns the median), β solves its score equation at
    μ₀, μ solves its own at that β, and α follows in closed form. Repeated until it
    stops moving, the scheme reaches the maximum of the likelihood; once, it does
    not, by an amount that depends on the sample. The correct fit is the maximum
    likelihood estimate, which the method's name promises: its log-likelihood within
    0.01 of the maximum. The maximum is found without the library, by Nelder-Mead
    (SciPy, ``xatol`` and ``fatol`` 1e-10) on ``scipy.stats.gennorm`` (density
    β/(2αΓ(1/β))·exp(−(|x − μ|/α)^β), the library's parametrisation, tied first),
    started at the nested normal law (β = 2, α = σ̂√2, at its closed-form maximum)
    and at the fit, and must be at least the normal's.

    The sample: 500 draws of N(2.9, 2.4²) from NumPy's generator seeded 136
    (:func:`_gen_normal_sample`), chosen as the worst of 200 such samples (seeds 0
    to 199). Today the fit is μ 2.884094, α 3.286729, β 1.887537, 0.127525 below
    the maximum. Over the 200 the median shortfall is 5.4e-4, below the tolerance,
    and 31 samples fall short by more than it. The defect is that a fit named for the
    maximum stops short of it on some samples, not on a typical one, so any sample
    that it leaves more than the tolerance below the maximum is its evidence; the
    worst falls short by the most, 12.75 times the tolerance, so that the failure
    does not depend on how one machine rounds. The status audit of December 2026
    recorded 0.232 on its own normal sample of 500, 0.042 below the nested normal's
    maximum. Tolerance 0.01: the scheme run to convergence ends at
    the maximum to rounding (15 passes on the audit's sample), and today's fit is 13
    times further away.
    """
    x = _gen_normal_sample()
    fitted = gen_normal.fit(jnp.asarray(x)).params
    estimate = [float(fitted[k]) for k in ("mu", "alpha", "beta")]
    library = np.asarray(
        gen_normal.logpdf(jnp.asarray(x), params=fitted), dtype=float
    ).ravel()
    outside = scipy.stats.gennorm.logpdf(
        x, estimate[2], loc=estimate[0], scale=estimate[1]
    )
    _require(
        bool(np.allclose(library, outside, rtol=1e-12, atol=0.0)),
        "the library's log-density against scipy.stats.gennorm at the fit",
    )

    def loglik(p: np.ndarray) -> float:
        if p[1] <= 0.0 or p[2] <= 0.0:
            return -np.inf
        return float(np.sum(scipy.stats.gennorm.logpdf(x, p[2], loc=p[0], scale=p[1])))

    nested = [float(np.mean(x)), float(np.std(x)) * np.sqrt(2.0), 2.0]
    maximum = _nelder_mead_maximum(loglik, [nested, estimate])
    _require(
        maximum >= loglik(np.asarray(nested)),
        f"the outside maximum {maximum!r} is below the nested normal's",
    )
    observed = loglik(np.asarray(estimate))
    assert observed >= maximum - 0.01, (
        f"gen_normal.fit: {estimate}, log-likelihood {observed!r}, "
        f"{observed - maximum:+.6f} from the maximum {maximum!r}"
    )


@known_defect("N-28")
@pytest.mark.heavy
@pytest.mark.parametrize(
    "moment",
    ["mean", "variance", "kurtosis or mean absolute deviation"],
    ids=["mean", "variance", "kurtosis-or-mean-absolute-deviation"],
)
def test_n_28_gen_normal_method_of_moments(moment):
    """The moments of the generalised normal law fitted by ``method="mom"``.

    N-28: ``gen_normal.fit`` documents ``method="mom"`` as a "closed-form method of
    moments", and ``_fit_mom`` returns the sample median as μ, β from the score equation
    of the likelihood at that μ, and α from the likelihood's closed form at that β: no
    moment of the fitted law is matched. A method of moments fit of this family returns
    the law whose mean μ and variance α²Γ(3/β)/Γ(1/β) equal those of the sample, and a
    third condition fixes β: either the excess kurtosis Γ(5/β)Γ(1/β)/Γ(3/β)² − 3 or the
    mean absolute deviation about the mean, E|X − μ| = α·Γ(2/β)/Γ(1/β), equal to the
    sample's, each moment of the sample taken with divisor n as the method defines it.
    Both are functions of the law's moments, so a fit that matches either is a method of
    moments, and the third case passes when either does. The four formulas are tied
    first to SciPy at the fit: the mean, variance and kurtosis to
    ``scipy.stats.gennorm``, and the mean absolute deviation to the mean of
    ``scipy.stats.gengamma(1/β, β, scale=α)``, the law of |X − μ|, whose cdf is checked
    against 2F(μ + t) − 1 of ``scipy.stats.gennorm`` at three points. The sample is that
    of N-27 (:func:`_gen_normal_sample`), whose excess kurtosis lies inside the family's
    range (above −1.2). Today the fitted law's mean is the median, 3.1185 against the
    sample mean 2.8700, its variance 5.8092 against 5.7472, its excess kurtosis 0.1220
    against 0.0535, and its mean absolute deviation 1.9100 against 1.9156. Tolerances:
    relative 1e-8 for the mean, the variance and the mean absolute deviation, absolute
    1e-8 for the excess kurtosis, whose value can be near 0; a method of moments solves
    one equation in β numerically and the rest in closed form.
    """
    x = _gen_normal_sample()
    fitted = gen_normal.fit(jnp.asarray(x), method="mom").params
    mu, alpha, beta = (float(fitted[k]) for k in ("mu", "alpha", "beta"))
    gamma = scipy.special.gamma
    law = {
        "mean": mu,
        "variance": float(alpha**2 * gamma(3.0 / beta) / gamma(1.0 / beta)),
        "excess kurtosis": float(
            gamma(5.0 / beta) * gamma(1.0 / beta) / gamma(3.0 / beta) ** 2 - 3.0
        ),
        "mean absolute deviation": float(alpha * gamma(2.0 / beta) / gamma(1.0 / beta)),
    }
    reference = scipy.stats.gennorm(beta, loc=mu, scale=alpha)
    mean, variance, _, kurtosis = (float(v) for v in reference.stats(moments="mvsk"))
    half = scipy.stats.gengamma(1.0 / beta, beta, scale=alpha)
    points = np.array([0.3, 1.7, 4.0])
    _require(
        abs(law["mean"] - mean) < 1e-12
        and abs(law["variance"] / variance - 1.0) < 1e-12
        and abs(law["excess kurtosis"] - kurtosis) < 1e-10
        and bool(
            np.allclose(
                half.cdf(points), 2.0 * reference.cdf(mu + points) - 1.0, atol=1e-12
            )
        )
        and abs(law["mean absolute deviation"] / float(half.mean()) - 1.0) < 1e-12,
        f"the moments {law} against scipy's {(mean, variance, kurtosis)} and the mean "
        f"{float(half.mean())!r} of the law of |X − μ|",
    )
    sample = {
        "mean": float(np.mean(x)),
        "variance": float(np.var(x)),
        "excess kurtosis": float(scipy.stats.kurtosis(x, fisher=True, bias=True)),
        "mean absolute deviation": float(np.mean(np.abs(x - np.mean(x)))),
    }
    _require(sample["excess kurtosis"] > -1.2, "the sample's excess kurtosis")
    if moment == "kurtosis or mean absolute deviation":
        kurtosis_gap = abs(law["excess kurtosis"] - sample["excess kurtosis"])
        deviation_gap = abs(
            law["mean absolute deviation"] / sample["mean absolute deviation"] - 1.0
        )
        assert kurtosis_gap <= 1e-8 or deviation_gap <= 1e-8, (
            f'gen_normal.fit(method="mom") ({mu:.6f}, {alpha:.6f}, {beta:.6f}): the '
            f"fitted law's excess kurtosis is {law['excess kurtosis']!r}, the "
            f"sample's {sample['excess kurtosis']!r}; its mean absolute deviation "
            f"{law['mean absolute deviation']!r}, the sample's "
            f"{sample['mean absolute deviation']!r}"
        )
        return
    observed, expected = law[moment], sample[moment]
    assert abs(observed / expected - 1.0) <= 1e-8, (
        f'gen_normal.fit(method="mom") ({mu:.6f}, {alpha:.6f}, {beta:.6f}): the '
        f"fitted law's {moment} is {observed!r}, the sample's {expected!r}"
    )


def _gh_sample(n: int, dim: int, seed: int) -> np.ndarray:
    """Draw points of a generalised hyperbolic law, in NumPy and SciPy.

    The law is the normal mean-variance mixture X = μ + Wγ + √W·AZ with W from the
    GIG law with λ = −1/2 and χ = ψ = 1 (``scipy.stats.geninvgauss`` with p = λ,
    b = √(χψ) and scale √(χ/ψ)) and Z standard normal in ``dim`` dimensions: the GH
    law of McNeil, Frey and Embrechts (2005, section 3.2.2), the library's. In one
    dimension μ = 1, γ = 0.5 and A = 2; in two or three, μ = 0,
    γ = (0.5, −0.3, 0.2) cut to ``dim`` values and A the lower-triangular matrix
    with rows (1, 0, 0), (0.6, 0.8, 0) and (0.2, −0.3, 0.9) cut to ``dim`` by
    ``dim``. With ``numpy.random.default_rng(seed)`` the ``n`` values of W are drawn
    first, then Z.

    Parameters
    ----------
    n : int
        The number of points.
    dim : int
        The dimension, 1, 2 or 3.
    seed : int
        The seed of ``numpy.random.default_rng``.

    Returns
    -------
    numpy.ndarray
        The points, of shape ``(n,)`` in one dimension and ``(n, dim)`` otherwise.
    """
    rng = np.random.default_rng(seed)
    w = scipy.stats.geninvgauss.rvs(-0.5, 1.0, scale=1.0, size=n, random_state=rng)
    if dim == 1:
        mu, gamma, factor = np.array([1.0]), np.array([0.5]), np.array([[2.0]])
    else:
        mu = np.zeros(dim)
        gamma = np.array([0.5, -0.3, 0.2])[:dim]
        factor = np.array([[1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [0.2, -0.3, 0.9]])[
            :dim, :dim
        ]
    z = rng.standard_normal((n, dim)) @ factor.T
    x = mu + w[:, None] * gamma + np.sqrt(w)[:, None] * z
    return x[:, 0] if dim == 1 else x


def _as_correlation(matrix: object) -> np.ndarray:
    """Return a covariance or dispersion matrix divided by its diagonal's roots.

    The result, D⁻¹·M·D⁻¹ with D the square roots of the diagonal of M, does not
    depend on a positive factor of M, so it compares matrices whose scale is set by a
    convention, such as the divisor of a covariance or the normalisation of a
    mixing law, through their correlations alone.

    Parameters
    ----------
    matrix : array_like
        A symmetric matrix with a positive diagonal.

    Returns
    -------
    numpy.ndarray
        Its correlation matrix, in float64.
    """
    values = np.asarray(matrix, dtype=float)
    scales = np.sqrt(np.diag(values))
    return values / np.outer(scales, scales)


def _normwise_condition(matrix: np.ndarray) -> np.ndarray:
    """Return the normwise relative condition number of each entry of a matrix.

    A change of the matrix A by a relative amount δ in the spectral norm changes the
    entry a_ij by up to δ·‖A‖₂, so relative to that entry by δ·‖A‖₂/|a_ij|: that
    factor is the entry's condition number. It is the κ of
    :func:`_agrees_to_precision` for an entry of a matrix that may pass through a
    factorisation, such as a Cholesky factor or an eigendecomposition, whose
    rounding is small relative to the norm of the matrix and not to each entry.

    Parameters
    ----------
    matrix : numpy.ndarray
        The reference matrix, square, with no zero entry.

    Returns
    -------
    numpy.ndarray
        ‖A‖₂/|a_ij| for each entry.
    """
    matrix = np.asarray(matrix, dtype=float)
    return np.linalg.norm(matrix, 2) / np.abs(matrix)


@known_defect("N-29")
@pytest.mark.parametrize("family", ["mvt_gh", "mvt_skewed_t"])
def test_n_29_em_start_cov_method(family):
    """The start of the default EM fit of ``mvt_gh`` and ``mvt_skewed_t``.

    N-29: ``fit`` calls ``_fit_em`` without ``cov_method`` (``mvt_gh.py:503-505``,
    ``mvt_skewed_t.py:476-478``), and ``_fit_em`` starts from ``cov(x, "pearson")``
    (``mvt_gh.py:428``, ``mvt_skewed_t.py:400``), while ``fit`` documents
    ``cov_method`` as the "Covariance estimator used for initialisation (both
    methods)". So under ``method="em"``, the default, the argument has no effect:
    the outputs are bit-identical whatever is passed. The project decided on 19
    December 2026 that the EM takes its starting covariance from ``cov_method``,
    and that the default start is the sample mean and covariance with γ = 0 (McNeil,
    Frey and Embrechts 2005, Algorithm 3.14).

    The start is read where nothing else acts on it: with ``maxiter=0`` the EM runs
    no iteration (its ``lax.scan`` has length 0) and the fit returns its start. With
    ``cov_method="pp_kendall"``, whose matrix is D·sin(πτ̂/2)·D, the correlations of
    the returned Σ are then sin(πτ̂/2), τ̂ from ``scipy.stats.kendalltau`` (the
    sample has no ties). Correlations, Σ divided by the roots of its diagonal
    (:func:`_as_correlation`), because neither the divisor of the covariance nor a
    positive factor that a normalisation of the mixing law puts on Σ changes them.
    ``"pp_kendall"`` and not ``"kendall"`` or ``"spearman"``, which rows N-47 and
    N-48 may turn into refusals. The sample: 500 points of the three-dimensional GH
    law of :func:`_gh_sample`, seed 1, heavy-tailed and skewed, so that the Pearson
    correlations, 0.299109, 0.211752 and −0.246092, lie far from sin(πτ̂/2),
    0.409672, 0.174354 and −0.163631 (largest difference 0.1106, required above
    0.05 so that the case tells the two starts apart). Today both families return
    the Pearson correlations at ``maxiter=0`` with every ``cov_method``, and at the
    default 100 iterations bit-identical outputs as well. The test depends on the
    argument ``maxiter``: a replacement fit that drops it makes the call raise, which
    is a failure and not an assertion, so a repair keeps the argument or changes
    this test with it.

    The same start must have γ = 0, the other half of the decision. ``mvt_gh``
    starts there today (``mvt_gh.py:437``); ``mvt_skewed_t`` takes γ from the
    marginal skewness, 0.25·σ̂_j times the sample skewness of column j
    (``mvt_skewed_t.py:409-412``), (0.37317, −0.16171, 0.19237) on this sample.

    Tolerance: each correlation agrees with sin(πτ̂/2) in all but the last one or two
    digits of float64 (:func:`_agrees_to_precision`), with κ the entry's normwise
    condition number (:func:`_normwise_condition`, 3.4 to 8.6 off the diagonal
    here), since a start may pass through a Cholesky factor or a repair by
    eigenvalues, as the ``ldmle`` path's ``prepare_sample_cov`` does. γ is compared
    with 0 under the same rule, which against a reference of 0 allows no error: a
    start set to zero returns exactly zero, and the map of the GH family to
    E[W] = 1 multiplies γ by a factor, which keeps it zero. Not asserted: the
    iterations after the start; and the ``ldmle`` path, which uses ``cov_method``
    today.
    """
    x = _gh_sample(500, 3, 1)
    tau = np.eye(3)
    for i, j in combinations(range(3), 2):
        tau[i, j] = tau[j, i] = scipy.stats.kendalltau(x[:, i], x[:, j]).statistic
    expected = np.sin(0.5 * np.pi * tau)
    _require_finite(expected, "sin(πτ̂/2)")
    gap = float(np.abs(np.corrcoef(x.T) - expected).max())
    _require(
        gap > 0.05,
        f"the Pearson correlations lie only {gap:.3g} from sin(πτ̂/2), so the case "
        "cannot tell the two starts apart",
    )
    model = {"mvt_gh": mvt_gh, "mvt_skewed_t": mvt_skewed_t}[family]
    start = jax.block_until_ready(
        model.fit(jnp.asarray(x), method="em", cov_method="pp_kendall", maxiter=0)
    )
    observed = _as_correlation(start.params["sigma"])
    agree, tolerance = _agrees_to_precision(
        observed, expected, _normwise_condition(expected)
    )
    worst = tuple(
        int(i)
        for i in np.unravel_index(
            np.argmax(np.abs(observed - expected)), expected.shape
        )
    )
    gamma = np.ravel(np.asarray(start.params["gamma"], dtype=float))
    gamma_agree, _ = _agrees_to_precision(gamma, np.zeros_like(gamma), 1.0)
    problems = []
    if not bool(np.all(agree)):
        problems.append(
            f"the start's correlations {observed[np.triu_indices(3, 1)].tolist()}, "
            f"where sin(πτ̂/2) is {expected[np.triu_indices(3, 1)].tolist()}; entry "
            f"{worst} is {float(observed[worst])!r} for {float(expected[worst])!r} "
            f"(relative tolerance {float(tolerance[worst]):.2e})"
        )
    if not bool(np.all(gamma_agree)):
        problems.append(f"the start's γ is {gamma.tolist()}, where it is 0")
    assert not problems, (
        f'{family}.fit(x, method="em", cov_method="pp_kendall", maxiter=0): '
        + "; and ".join(problems)
    )


@known_defect("N-30")
@pytest.mark.parametrize(
    "family",
    [
        "gaussian_copula",
        pytest.param("student_t_copula", marks=pytest.mark.heavy),
    ],
)
def test_n_30_copula_fit_kendall(family):
    """The correlation matrix of a copula fitted with ``corr_method="kendall"``.

    N-30: ``fit_copula`` of the elliptical and normal-mixture copulas hands
    ``corr_method`` on to ``copulax.multivariate.corr`` and takes what it returns as
    the copula's correlation matrix. For an elliptical copula with correlation ρ,
    Kendall's τ is (2/π)·arcsin ρ, so the estimate of ρ from τ̂ is sin(πτ̂/2)
    (McNeil, Frey and Embrechts 2005, Proposition 5.37); the default
    ``"rm_pp_kendall"`` applies it, and ``"kendall"`` returns τ̂ itself as the
    correlation: 0.3190 where ρ = 0.5 and 0.7127 where ρ = 0.9 (errors −0.181 and
    −0.187) on the status audit's samples of 2,000. The correct value with
    ``"kendall"``, the estimator the name selects, is sin(πτ̂/2) with τ̂ from
    ``scipy.stats.kendalltau`` of the same pseudo-observations, or a refusal of the
    name; the test accepts a ``ValueError`` as well. The fit with
    ``corr_method="pp_kendall"``, which applies the inversion and no repair of the
    matrix, is tied to sin(πτ̂/2) first, within 1e-12, which also shows that the fit
    works with another name; today that fit equals sin(πτ̂/2) exactly for both
    copulas (a run of 19 December 2026). Absolute tolerance 1e-10 on the
    ``"kendall"`` fit, a hundred times the guard's.

    The sample: 2,000 draws of a bivariate normal with correlation 0.5 from NumPy's
    generator seeded 2026, as pseudo-observations rank / 2,001. The Student-t copula
    takes the correlation matrix by the same code before it fits ν. Not asserted:
    ``"spearman"`` and ``"pearson"``, which return Spearman's ρ of the
    pseudo-observations and their Pearson correlation, the same number for ranks
    (0.4649 here, where sin(πτ̂/2) is 0.4808; on the status audit's samples 0.4630
    and 0.4626 where ρ = 0.5, of which the sample accounts for −0.020). What those
    two names should return is the open question of N-48. The GH and skewed-t
    copulas, not asserted here, take the correlation matrix by the same code; for
    them sin(πτ/2) is exact at γ = 0, where the copula is elliptical, and not in
    general otherwise: at ρ = 0 and γ = (1, 1), where sin(πτ/2) = ρ would need
    τ = 0, Kendall's τ is 0.247 ± 0.001 for the skewed-t law with ν = 5 and
    0.223 ± 0.001 for the GH law with λ = −1/2 and χ = ψ = 1 (standard errors over
    200 samples of 2,000).
    """
    copula = {"gaussian_copula": gaussian_copula, "student_t_copula": student_t_copula}[
        family
    ]
    rng = np.random.default_rng(2026)
    x = rng.multivariate_normal([0.0, 0.0], [[1.0, 0.5], [0.5, 1.0]], size=2000)
    u = scipy.stats.rankdata(x, axis=0) / 2001.0
    tau = float(scipy.stats.kendalltau(u[:, 0], u[:, 1]).statistic)
    expected = float(np.sin(0.5 * np.pi * tau))
    pseudo_observations = jnp.asarray(u)
    guard = jax.block_until_ready(
        copula.fit_copula(pseudo_observations, corr_method="pp_kendall")
    )
    guard_rho = float(np.asarray(guard["copula"]["sigma"])[0, 1])
    _require(
        abs(guard_rho - expected) < 1e-12,
        f'the fit with corr_method="pp_kendall": correlation {guard_rho!r} against '
        f"sin(πτ/2) = {expected!r}",
    )
    returned: dict[str, dict] = {}

    def library_call() -> None:
        returned["value"] = copula.fit_copula(
            pseudo_observations, corr_method="kendall"
        )

    if raised(library_call, ValueError):
        return
    fitted = jax.block_until_ready(returned["value"])
    observed = float(np.asarray(fitted["copula"]["sigma"])[0, 1])
    assert abs(observed - expected) <= 1e-10, (
        f'{family}.fit_copula(u, corr_method="kendall"): correlation {observed!r}, '
        f"where sin(πτ̂/2) = {expected!r} (τ̂ = {tau!r})"
    )


@known_defect("N-31")
@pytest.mark.heavy
def test_n_31_skewed_t_mle_fit_maximum():
    """The ``mle`` fit of the skewed-t law against the maximum.

    N-31: ``skewed_t.fit(method="mle")``, documented as "projected-gradient maximum
    likelihood", stops far below the maximum of the likelihood at its default budget
    (``lr=0.1``, ``maxiter=100``), with no warning. The correct fit is the maximum
    likelihood estimate: its log-likelihood within 0.01 of the maximum. The maximum is
    found without the library, by Nelder-Mead (SciPy, ``xatol`` and ``fatol`` 1e-10)
    on :func:`_skewed_t_logpdf`, started at the parameters the sample was drawn from
    and at the default (``em``) fit, and must be at least as high as both. The
    library's log-density is tied to :func:`_skewed_t_logpdf` at the truth first
    (relative 1e-8; they agree to 1.3e-9). At the ``mle`` fit the two differ by up to
    2.4e-5 per point, all of it the error of ``log_kv``'s large-argument series at
    order 5.87 and arguments above 89 (row N-39), so every log-likelihood compared
    here is computed with :func:`_skewed_t_logpdf`.

    The sample: 500 draws of the law at ν = 4.5, μ = 3, σ = 2.5, γ = 2.5, as
    μ + γW + σ√W·Z with W = 1/G, G gamma with shape and rate ν/2, from NumPy's
    generator seeded 1 (the 500 values of G first, then Z). Today the fit is ν 10.74,
    μ −4.94, σ 1.074, γ 10.82, 33.81 below the maximum (−1435.152116) and 32.53 below
    the parameters the sample was drawn from; with ``maxiter=1000`` it ends 3.2e-5
    below the maximum. On eight such samples (seeds 0 to 7) it ended between 0.25 and
    254.5 below the maximum, and below the law's own parameters on five; the status
    audit of December 2026 recorded 6.03 below the ``em`` fit on its own sample of
    500. Row D-4b-9b is the same failure, a default budget that stalls, in the default
    method ``em``. Tolerance 0.01: the fit run to convergence comes within 3.2e-5 of
    the maximum, and today's ends 3,381 times further away.
    """
    truth = [4.5, 3.0, 2.5, 2.5]
    rng = np.random.default_rng(1)
    w = 1.0 / rng.gamma(0.5 * truth[0], 2.0 / truth[0], 500)
    x = truth[1] + truth[3] * w + truth[2] * np.sqrt(w) * rng.standard_normal(500)

    def loglik(p: np.ndarray) -> float:
        if p[0] <= 0.0 or p[2] <= 0.0:
            return -np.inf
        value = float(np.sum(_skewed_t_logpdf(x, *p)))
        return value if np.isfinite(value) else -np.inf

    law = dict(zip(("nu", "mu", "sigma", "gamma"), truth, strict=True))
    library = np.asarray(skewed_t.logpdf(jnp.asarray(x), params=law), dtype=float)
    _require(
        bool(
            np.allclose(
                library.ravel(), _skewed_t_logpdf(x, *truth), rtol=1e-8, atol=0.0
            )
        ),
        "the library's log-density against _skewed_t_logpdf at the truth",
    )
    fitted = skewed_t.fit(jnp.asarray(x), method="mle").params
    estimate = [float(fitted[k]) for k in ("nu", "mu", "sigma", "gamma")]
    default = skewed_t.fit(jnp.asarray(x)).params
    em_point = [float(default[k]) for k in ("nu", "mu", "sigma", "gamma")]
    bounds = [loglik(np.asarray(truth)), loglik(np.asarray(em_point))]
    maximum = _nelder_mead_maximum(loglik, [truth, em_point])
    _require(
        bool(np.all(np.isfinite(bounds))) and maximum >= max(bounds),
        f"the outside maximum {maximum!r} is below the truth's or the em fit's "
        f"log-likelihood {bounds}",
    )
    observed = loglik(np.asarray(estimate))
    assert observed >= maximum - 0.01, (
        f'skewed_t.fit(method="mle"): {estimate}, log-likelihood {observed!r}, '
        f"{observed - maximum:+.6f} from the maximum {maximum!r}"
    )


@known_defect("N-32")
@pytest.mark.heavy
def test_n_32_mvt_gh_em_below_ldmle():
    """The default fit of the multivariate GH law against the ``ldmle`` fit.

    N-32: ``mvt_gh.fit`` documents its default method ``em`` as the ECME algorithm
    (McNeil, Frey and Embrechts 2005, Section 3.4.2), a maximum likelihood method,
    "generally more robust and faster-converging than LDMLE", and ``ldmle`` as a
    maximum likelihood fit that takes μ and Σ from sample moments. On the sample below
    the ``em`` fit ends below the ``ldmle`` fit of the same data. Every member of the
    family is a lower bound for the maximum of the likelihood, so the ``em`` fit has
    not reached it. The correct fit has a log-likelihood at least that of the
    ``ldmle`` fit, less 0.01. Both log-likelihoods are computed without the library,
    with :func:`_mvt_gh_logpdf` at x − μ (it has location 0), which is tied first to
    the library's log-density at both fits (relative 1e-12; they agree to 5e-15).

    The sample: 500 draws in two dimensions of the law at λ = −1/2, χ = ψ = 1,
    μ = γ = 0, Σ = I, as √W·Z with W inverse Gaussian of mean 1 and shape 1 (NumPy's
    ``wald``, which is the GIG law at λ = −1/2, χ = ψ = 1) and Z standard normal, from
    NumPy's generator seeded 5 (the 500 values of W first). Today ``em`` ends at
    −1311.2033 and ``ldmle`` at −1310.5992, 0.604 above; ``em`` with ``maxiter=300``
    ends 0.398 below ``ldmle`` and with ``maxiter=1000`` 0.017 above, so its default
    budget stalls, as rows D-4b-9a to D-4b-9c record for univariate fits. On eight such
    samples (seeds 0 to 7) ``em`` ended below ``ldmle`` on six, by 0.02 to 0.60; the
    status audit of December 2026 recorded 2.31 below on its own sample of 500 in two
    dimensions (and 6.11 above in five).
    """
    rng = np.random.default_rng(5)
    w = rng.wald(1.0, 1.0, 500)
    x = np.sqrt(w)[:, None] * rng.standard_normal((500, 2))
    logliks = {}
    for method in ("em", _GH_MOMENT_CONSTRAINED_FIT):
        fitted = mvt_gh.fit(jnp.asarray(x), method=method)
        p = {k: np.asarray(v, dtype=float) for k, v in fitted.params.items()}
        outside = _mvt_gh_logpdf(
            x - np.ravel(p["mu"]),
            float(p["lamb"]),
            float(p["chi"]),
            float(p["psi"]),
            p["sigma"],
            np.ravel(p["gamma"]),
        )
        library = np.asarray(
            mvt_gh.logpdf(jnp.asarray(x), params=fitted.params), dtype=float
        ).ravel()
        _require(
            bool(np.allclose(library, outside, rtol=1e-12, atol=0.0)),
            f"the library's log-density against _mvt_gh_logpdf at the {method} fit",
        )
        logliks[method] = float(np.sum(outside))
    _require_finite(np.array(list(logliks.values())), "the log-likelihoods")
    constrained = logliks[_GH_MOMENT_CONSTRAINED_FIT]
    assert logliks["em"] >= constrained - 0.01, (
        f"mvt_gh.fit (em): log-likelihood {logliks['em']!r}, "
        f"{logliks['em'] - constrained:+.6f} from the "
        f"{_GH_MOMENT_CONSTRAINED_FIT} fit's {constrained!r}"
    )


@known_defect("N-33")
@pytest.mark.heavy
@pytest.mark.parametrize("seed", [6, 7])
def test_n_33_nig_fit_maximum(seed):
    """The default fit of the NIG law against the maximum.

    N-33: ``nig.fit`` (default method ``em``, documented as "iterated Karlis (2002) EM
    step", ``maxiter=100``) stops short of the maximum of the likelihood, with no
    warning. The correct fit is the maximum likelihood estimate: its log-likelihood
    within 0.01 of the maximum, found without the library by Nelder-Mead (SciPy,
    ``xatol`` and ``fatol`` 1e-10) on ``scipy.stats.norminvgauss`` (a = αδ, b = βδ,
    loc μ, scale δ), started at the parameters the sample was drawn from and at the
    fit, and at least as high as the former. The library's log-density is tied to
    SciPy's at the truth first (relative 1e-8). At the fit on the second sample the
    two differ by up to 5.3e-8 per point, all of it the error of ``log_kv``'s
    large-argument series at order 1 (row N-39), so every log-likelihood compared here
    is computed with SciPy.

    The samples: 500 draws of the law at α = 1, β = 0.6, δ = 2.5, μ = 3, as
    μ + βW + √W·Z with W inverse Gaussian of mean δ/√(α² − β²) and shape δ² (NumPy's
    ``wald``) and Z standard normal, from NumPy's generator seeded 6 and 7 (the 500
    values of W first). Today the fit ends 0.220 and 0.799 below the maximums
    (−1055.992318 and −1084.134613). With ``maxiter=1000`` it reaches the first and
    still ends 0.787 below the second, which ``method="mle"`` with ``maxiter=1000``
    reaches. On eight such samples (seeds 0 to 7) the default fit ended between 0.001
    and 0.799 below the maximum; the status audit of December 2026 recorded 0.162 below
    the ``mle`` fit on its own sample of 500. Rows D-4b-9a to D-4b-9c record default
    budgets that stall in the gh, skewed-t and GIG fits; on the second sample a larger
    budget is not enough. Tolerance 0.01: ``mle`` with ``maxiter=1000`` reaches both
    maximums to 1e-6, and today's fit ends 22 and 80 times further away.
    """
    alpha, beta, delta, mu = 1.0, 0.6, 2.5, 3.0
    rng = np.random.default_rng(seed)
    w = rng.wald(delta / np.sqrt(alpha**2 - beta**2), delta**2, 500)
    x = mu + beta * w + np.sqrt(w) * rng.standard_normal(500)

    def loglik(p: np.ndarray) -> float:
        a, b, d, m = p
        if d <= 0.0 or a <= abs(b):
            return -np.inf
        return float(
            np.sum(scipy.stats.norminvgauss.logpdf(x, a * d, b * d, loc=m, scale=d))
        )

    law = {"alpha": alpha, "beta": beta, "delta": delta, "mu": mu}
    library = np.asarray(nig.logpdf(jnp.asarray(x), params=law), dtype=float).ravel()
    outside = scipy.stats.norminvgauss.logpdf(
        x, alpha * delta, beta * delta, loc=mu, scale=delta
    )
    _require(
        bool(np.allclose(library, outside, rtol=1e-8, atol=0.0)),
        "the library's log-density against scipy.stats.norminvgauss at the truth",
    )
    fitted = nig.fit(jnp.asarray(x)).params
    estimate = [float(fitted[k]) for k in ("alpha", "beta", "delta", "mu")]
    truth = loglik(np.array([alpha, beta, delta, mu]))
    maximum = _nelder_mead_maximum(loglik, [[alpha, beta, delta, mu], estimate])
    _require(
        np.isfinite(truth) and maximum >= truth,
        f"the outside maximum {maximum!r} is below the truth's {truth!r}",
    )
    observed = loglik(np.asarray(estimate))
    assert observed >= maximum - 0.01, (
        f"nig.fit on the sample of seed {seed}: {estimate}, log-likelihood "
        f"{observed!r}, {observed - maximum:+.6f} from the maximum {maximum!r}"
    )


# The 500 draws of the asymmetric generalised normal law at ζ = 0, α = 1, κ = −0.5
# with key 7 in float32: their first and last values, smallest and largest.
_AGN_SAVED_DRAWS = (
    0.506192684173584,
    3.3643054962158203,
    -1.6321899890899658,
    6.756300926208496,
)


@known_defect("N-34")
@pytest.mark.heavy
@pytest.mark.parametrize("sample", ["key7-n500", "rng8-n3000"])
def test_n_34_asym_gen_normal_fit_maximum(sample):
    """The default fit of the asymmetric generalised normal law against the maximum.

    N-34: ``asym_gen_normal.fit`` (default method ``mle``, ``lr=0.1``,
    ``maxiter=100``) stops below the maximum of the likelihood on samples of the
    family's own law, with no warning, while above the likelihood of the parameters
    the samples were drawn from, so a criterion against the truth does not see it. The
    correct fit reaches the maximum, found here by Nelder-Mead (SciPy, ``xatol`` and
    ``fatol`` 1e-10) on :func:`_agn_logpdf`, started at the truth and at the fit; the
    library's log-density is tied to :func:`_agn_logpdf` at the truth first. The two
    samples, both drawn at ζ = 0, α = 1, κ = −0.5:

    * 500 draws of ``asym_gen_normal.rvs`` with key 7 in float32, drawn again in a
      child interpreter with 64-bit mode off and cast; their first, last, smallest and
      largest values are checked against ``_AGN_SAVED_DRAWS`` to relative 1e-5 with no
      absolute tolerance, because the draws pass through compiled ``erf_inv``, ``log``
      and ``exp`` and may differ in the last place on another platform. A draw is
      2·(exp(Z/2) − 1) with Z standard normal, and one last place of exp(Z/2) moves
      the first saved value by 4.7e-7 relative, because exp(Z/2) − 1 cancels there by
      a factor of 4.95, and the other three by 1.42e-7 or less, so the tolerance covers
      about twenty last places at the first value. The maximum, the bound 0.01 below
      it and the fit's log-likelihood are all computed in the test from the draws as
      returned, so a difference within that tolerance reaches no saved number the
      assertion uses, and the check only makes sure that the sample is the one
      described here. The truth's log-likelihood is −720.887466 and the maximum
      −719.475578; the fit ends 0.695198 below it. With ``lr=0.01`` it ends 3e-6
      below, with ``lr=0.02`` 1e-6, with ``maxiter=1000`` at the maximum.
    * the 3,000 values −2 + 2·exp(Z/2) of row N-9, Z from NumPy's generator seeded
      8: truth −4304.671623, maximum −4302.404568; the fit ends 1.071533 below (and
      1.195521 above the truth); with ``lr=0.01`` 1.1e-5 below, with
      ``maxiter=1000`` 1.7e-5 below, and the method of moments 11.33 below.

    The tolerance is 0.01 below the maximum: a fit run to convergence comes within
    2e-5 of it on both samples, and today's ends 70 and 107 times further away. Row N-9
    (the fit of data scaled by 0.01) shares the optimiser; with the data divided by
    their standard deviation in memory, a correction of N-9's cause, the second sample
    ends 2.785 below the maximum, so this test holds the fit at scale 1 whatever that
    repair does.
    """
    if sample == "key7-n500":
        code = (
            "import jax\nfrom copulax.univariate import asym_gen_normal\n"
            "draws = asym_gen_normal.rvs(size=500, params={'zeta': 0.0, 'alpha': 1.0, "
            "'kappa': -0.5}, key=jax.random.PRNGKey(7))\n"
            "result = {'x': [float(v) for v in draws.ravel()], "
            "'dtype': str(draws.dtype)}\n"
        )
        drawn = run_isolated(code, x64=False)
        _require(drawn["dtype"] == "float32", f"the draws are {drawn['dtype']}")
        x = np.asarray(drawn["x"], dtype=float)
        _require(x.size == 500, f"{x.size} draws, where 500 were asked for")
        summary = np.array([x[0], x[-1], x.min(), x.max()])
        _require(
            bool(np.allclose(summary, _AGN_SAVED_DRAWS, rtol=1e-5, atol=0.0)),
            "the draws do not match the saved ones to relative tolerance 1e-5 with no "
            f"absolute tolerance: first {x[0]!r}, last {x[-1]!r}, smallest "
            f"{x.min()!r}, largest {x.max()!r}, saved {_AGN_SAVED_DRAWS}",
        )
    else:
        x = -2.0 + 2.0 * np.exp(0.5 * np.random.default_rng(8).standard_normal(3000))
    library = np.asarray(
        asym_gen_normal.logpdf(
            jnp.asarray(x), params={"zeta": 0.0, "alpha": 1.0, "kappa": -0.5}
        )
    ).ravel()
    _require(
        np.allclose(library, _agn_logpdf(x, 0.0, 1.0, -0.5), rtol=0.0, atol=1e-10),
        "the library's log-density against _agn_logpdf at ζ = 0, α = 1, κ = −0.5",
    )
    truth = float(np.sum(_agn_logpdf(x, 0.0, 1.0, -0.5)))
    fitted = asym_gen_normal.fit(jnp.asarray(x)).params
    observed = [float(fitted[k]) for k in ("zeta", "alpha", "kappa")]
    loglik = float(np.sum(_agn_logpdf(x, *observed)))
    _require_finite(np.array([truth, loglik]), "the log-likelihoods")
    maximum = _nelder_mead_maximum(
        lambda p: float(np.sum(_agn_logpdf(x, *p))), [[0.0, 1.0, -0.5], observed]
    )
    _require(
        maximum >= truth,
        f"the outside maximum {maximum!r} is below the truth's {truth!r}",
    )
    assert loglik >= maximum - 0.01, (
        f"asym_gen_normal.fit on the sample {sample}: {observed}, log-likelihood "
        f"{loglik!r}, {loglik - maximum:+.6f} from the maximum {maximum!r} "
        f"({loglik - truth:+.6f} from the truth)"
    )


def _divisor_sample() -> np.ndarray:
    """Return the sample of the divisor checks: 50 draws in three dimensions.

    A multivariate t with 6 degrees of freedom through a fixed mixing matrix, plus a
    small shift along one direction, from NumPy's generator seeded 20261210: heavy
    tailed and mildly skewed, so that the moment-constrained fits of the normal
    mixtures have a shape to fit.

    Returns
    -------
    numpy.ndarray
        The sample, shape (50, 3).
    """
    rng = np.random.default_rng(20261210)
    mixing = np.array([[1.0, 0.0, 0.0], [0.4, 0.9, 0.0], [-0.3, 0.2, 0.8]])
    w = 6.0 / rng.chisquare(6.0, size=(50, 1))
    shift = 0.15 * (w - 1.5) * np.array([1.0, -0.5, 0.25])
    return np.sqrt(w) * (rng.standard_normal((50, 3)) @ mixing.T) + shift


@known_defect("N-35")
def test_n_35_mvt_normal_fit_divisor():
    """The covariance fitted by ``mvt_normal.fit``.

    N-35: the multivariate normal's one fit method is called ``mle`` and its docstring
    says closed-form MLE, but the covariance it returns is the sample covariance with
    divisor n − 1 (taken from ``cov``), n/(n − 1) times the maximum likelihood estimate
    (x − x̄)ᵀ(x − x̄)/n. By the project's decision of 10 December 2026 the normal fits
    divide by n, as ``normal.fit`` already does. On the 50 draws of
    :func:`_divisor_sample` every entry of today's covariance is 50/49 = 1.0204 times
    ``np.cov(x, rowvar=False, ddof=0)``. Relative tolerance 1e-10 with ``atol=0.0``:
    the ratio 50/49 is 2 % away. The project's decision of 10 December 2026 also asks
    that the docstring of each normal fit state its divisor; that is not asserted: no
    test can read what a docstring means. A closed-form fit, cheap in cost, so not
    ``heavy``.
    """
    x = _divisor_sample()
    expected = np.cov(x, rowvar=False, ddof=0)
    _require_finite(expected, "the divisor-n covariance")
    fitted = jax.block_until_ready(mvt_normal.fit(jnp.asarray(x)))
    observed = np.asarray(fitted.params["sigma"], dtype=float)
    ratio = observed / expected
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=1e-10,
        atol=0.0,
        err_msg=(
            "mvt_normal.fit covariance against np.cov(ddof=0); its ratio to it lies "
            f"between {ratio.min():.13f} and {ratio.max():.13f}, n/(n − 1) = "
            f"{50 / 49:.13f}"
        ),
    )


@known_defect("N-36")
@pytest.mark.heavy
@pytest.mark.parametrize("family", ["mvt_student_t", "mvt_gh", "mvt_skewed_t"])
def test_n_36_moment_fit_divisor(family):
    """The covariance of the law fitted by the moment-constrained fits.

    N-36: ``mvt_student_t.fit`` (its one method) and ``fit(method="ldmle")`` of
    ``mvt_gh`` and ``mvt_skewed_t`` fix the covariance of the fitted law to the sample
    covariance they take from ``cov``, whose divisor is n − 1. By the project's
    decision of 10 December 2026 these fits divide by n. A normal mixture
    X = μ + Wγ + √W·AZ has cov(X) = E[W]·Σ + Var(W)·γγᵀ; with W ~ InvGamma(ν/2, ν/2)
    (Student-t and skewed-t) E[W] = ν/(ν − 2) and Var(W) = 2ν²/((ν − 2)²(ν − 4)), and
    with W ~ GIG(λ, χ, ψ) (GH) E[Wᵏ] = (χ/ψ)^(k/2)·K_{λ+k}(√(χψ))/K_λ(√(χψ)), with
    ``scipy.special.kv``. That covariance, from the returned parameters, is tied to
    the library's own ``stats()["cov"]`` first. On the 50 draws of
    :func:`_divisor_sample` it is 50/49 times ``np.cov(x, rowvar=False, ddof=0)`` in
    every entry for all three fits today, and equals the divisor n − 1 covariance to
    7e-16 or better. Relative tolerance 1e-8 with ``atol=0.0``: the ratio 50/49 is
    2 % away, and the match to the n − 1 covariance is exact to rounding, so a fit that
    takes the divisor-n covariance meets it with room.
    """
    x = _divisor_sample()
    expected = np.cov(x, rowvar=False, ddof=0)
    _require_finite(expected, "the divisor-n covariance")
    if family == "mvt_student_t":
        fitted = mvt_student_t.fit(jnp.asarray(x))
    else:
        dist = {"mvt_gh": mvt_gh, "mvt_skewed_t": mvt_skewed_t}[family]
        fitted = dist.fit(jnp.asarray(x), method=_GH_MOMENT_CONSTRAINED_FIT)
    fitted = jax.block_until_ready(fitted)
    params = {k: np.asarray(v, dtype=float) for k, v in fitted.params.items()}
    sigma = params["sigma"]
    gamma = params["gamma"].ravel() if "gamma" in params else np.zeros(3)
    if family == "mvt_gh":
        lamb, chi, psi = (float(params[k]) for k in ("lamb", "chi", "psi"))
        root = np.sqrt(chi * psi)
        moments = [
            (chi / psi) ** (k / 2.0)
            * scipy.special.kv(lamb + k, root)
            / scipy.special.kv(lamb, root)
            for k in (1, 2)
        ]
        mean_w, var_w = moments[0], moments[1] - moments[0] ** 2
    else:
        nu = float(params["nu"])
        _require(nu > 4.0, f"the fitted ν is {nu!r}; Var(W) needs ν > 4")
        mean_w = nu / (nu - 2.0)
        var_w = 2.0 * nu**2 / ((nu - 2.0) ** 2 * (nu - 4.0))
    model_cov = mean_w * sigma + var_w * np.outer(gamma, gamma)
    _require_finite(model_cov, "the covariance of the fitted law")
    library_cov = np.asarray(fitted.stats()["cov"], dtype=float)
    _require(
        np.allclose(library_cov, model_cov, rtol=1e-12, atol=0.0),
        f"{family}: the closed form {model_cov.tolist()} and stats()['cov'] "
        f"{library_cov.tolist()} differ",
    )
    ratio = model_cov / expected
    np.testing.assert_allclose(
        model_cov,
        expected,
        rtol=1e-8,
        atol=0.0,
        err_msg=(
            f"{family}: covariance of the fitted law against np.cov(ddof=0); its ratio "
            f"to it lies between {ratio.min():.13f} and {ratio.max():.13f}"
        ),
    )


@known_defect("N-37")
def test_n_37_nig_moment_fit_divisor():
    """The variance of the law fitted by ``nig.fit(method="mom")``.

    N-37: the method-of-moments fit of the NIG law takes the sample variance with
    divisor n − 1 (``jnp.var(x, ddof=1)``) while the other moments it matches are
    taken with divisor n. By the project's decision of 10 December 2026 it divides by
    n. The variance of NIG(α, β, μ, δ) is δα²/(α² − β²)^(3/2), from the returned
    parameters, tied first to ``scipy.stats.norminvgauss(αδ, βδ, loc=μ, scale=δ)``.
    The sample, 200 draws of ``scipy.stats.norminvgauss(a=2, b=0.6, loc=0.1,
    scale=1.3)`` from NumPy's generator seeded 20261210, satisfies the condition under
    which the moment estimator exists, 3·(excess kurtosis) − 5·skewness² > 0, checked
    as a precondition. Today the fitted variance is 200/199 times ``np.var(x,
    ddof=0)``. Relative tolerance 1e-8 with ``atol=0.0``; the ratio is 0.5 % away. A
    closed-form fit, cheap in cost, so not ``heavy``.
    """
    y = scipy.stats.norminvgauss.rvs(
        a=2.0,
        b=0.6,
        loc=0.1,
        scale=1.3,
        size=200,
        random_state=np.random.default_rng(20261210),
    )
    skewness = float(scipy.stats.skew(y))
    excess_kurtosis = float(scipy.stats.kurtosis(y, fisher=True))
    _require(
        3.0 * excess_kurtosis - 5.0 * skewness**2 > 0.0,
        f"3·kurtosis − 5·skewness² is {3.0 * excess_kurtosis - 5.0 * skewness**2!r}",
    )
    fitted = jax.block_until_ready(nig.fit(jnp.asarray(y), method="mom"))
    alpha, beta, mu, delta = (
        float(fitted.params[k]) for k in ("alpha", "beta", "mu", "delta")
    )
    variance = delta * alpha**2 / (alpha**2 - beta**2) ** 1.5
    law = scipy.stats.norminvgauss(alpha * delta, beta * delta, loc=mu, scale=delta)
    _require(
        abs(variance / float(law.var()) - 1.0) < 1e-12,
        f"the NIG variance {variance!r} and scipy's {float(law.var())!r} differ",
    )
    expected = float(np.var(y, ddof=0))
    assert abs(variance / expected - 1.0) <= 1e-8, (
        f"variance of the NIG law fitted by the method of moments: {variance!r}; "
        f"np.var(ddof=0) {expected!r} (ratio {variance / expected:.13f}), "
        f"np.var(ddof=1) {float(np.var(y, ddof=1))!r}"
    )


@known_defect("N-38")
def test_n_38_copula_fit_few_observations():
    """The default Gaussian copula fit on a sample small for its dimension.

    N-38: ``fit_copula`` of the elliptical and normal-mixture copulas estimates the
    correlation matrix by default as sin(πτ/2) of Kendall's τ, which is indefinite
    when the sample is small for its dimension, and repairs it by replacing every
    eigenvalue at or below zero by 1e-5 and rescaling to a unit diagonal. The fitted
    matrix then carries eigenvalues near 1e-5; it factors and the fit reports
    nothing, but the fitted copula gives its own sample a log-density far below zero.
    The correct behaviour, stated so that it holds whichever estimator becomes the
    default: the log-density of the sample summed under the fitted Gaussian copula is
    not below 0, the value of the independence copula, which is a member of the family
    (the identity matrix); or the fit signals with a value that is not finite.

    The sample: 20 draws of a 30-dimensional normal with every correlation 0.5, from
    NumPy's generator seeded 20261210, as pseudo-observations rank / 21. Today the sum
    is −283821.265434, the smallest eigenvalue of the fitted matrix is 9.58e-6 and 9 of
    its 30 eigenvalues are below 1e-4; the identity matrix gives about 1e-14, and the
    ``laloux_pp_kendall`` estimator a positive sum. The same happens at 10 and 20
    draws in 10 dimensions and at 15 and 30 draws in 30; with fewer observations than
    variables the default matrix can be singular outright (row B1-4).
    """
    rng = np.random.default_rng(20261210)
    shape = np.full((30, 30), 0.5) + 0.5 * np.eye(30)
    x = rng.standard_normal((20, 30)) @ np.linalg.cholesky(shape).T
    u = jnp.asarray(scipy.stats.rankdata(x, axis=0) / 21.0)
    params = jax.block_until_ready(gaussian_copula.fit_copula(u))
    total = float(np.sum(np.asarray(gaussian_copula.copula_logpdf(u=u, params=params))))
    fitted = np.asarray(params["copula"]["sigma"], dtype=float)
    eigenvalues = np.linalg.eigvalsh(fitted)
    assert not (np.isfinite(total) and total < 0.0), (
        f"the Gaussian copula fitted to 20 observations of 30 variables gives its "
        f"sample a summed log-density of {total!r}, below 0, the independence "
        f"copula's; the fitted matrix has smallest eigenvalue {eigenvalues.min():.3e} "
        f"and {int(np.sum(eigenvalues < 1e-4))} eigenvalues below 1e-4"
    )


@known_defect("N-39")
@pytest.mark.parametrize("v, x", [(1.6, 50.0), (3.2, 50.0), (10.0, 500.0)])
def test_n_39_log_kv_large_argument(v, x):
    """``log_kv`` where it takes its large-argument series.

    N-39: for orders below 15 and x above max(40, 2v² + 20), ``log_kv`` returns the
    logarithm of the large-argument (Hankel) series of K_v(x), DLMF 10.40.2, cut after
    four terms (``_log_kv_large_x`` in ``copulax/_src/special.py``). The first term
    left out, a₄/(8x)⁴ with a₄ = (4v² − 1)(4v² − 9)(4v² − 25)(4v² − 49)/4!, is 1.1e-8 at
    (1.6, 50), −2.7e-7 at (3.2, 50) and 3.3e-6 at (10, 500), and the library's error
    is of that size: 1.01e-8, 2.37e-7 and 3.07e-6 in absolute terms, 1.9e-10, 4.6e-9
    and 6.1e-9 relative. The correct value is log K_v(x), here log(kve(v, x)) − x from
    ``scipy.special.kve``, which does not overflow. The session enables 64-bit mode
    before ``copulax.special`` is imported, so the import-time constants of row B3-1
    are not in play; the guard checks that at (3.2, 10), on the quadrature branch.

    Relative tolerance 1e-11: on the grid v ∈ {0.5, 1.6, 3.2, 10, 25},
    x ∈ {0.1, 1, 10, 30, 50, 100, 500} every other point is within 3.5e-12 relative
    of SciPy (the largest, at v = 25, where the uniform expansion takes over), and the
    three points here are 19, 460 and 610 times outside it.
    """
    control = float(log_kv(jnp.asarray(3.2), jnp.asarray(10.0)))
    reference = float(np.log(scipy.special.kve(3.2, 10.0)) - 10.0)
    _require(
        abs(control / reference - 1.0) < 1e-14,
        f"log_kv(3.2, 10) is {control!r} against SciPy's {reference!r}: the session's "
        "Bessel constants are not at float64 accuracy",
    )
    expected = float(np.log(scipy.special.kve(v, x)) - x)
    _require_finite(expected, "SciPy's log K_v(x)")
    observed = float(log_kv(jnp.asarray(v), jnp.asarray(x)))
    assert abs(observed / expected - 1.0) <= 1e-11, (
        f"log_kv({v}, {x}) = {observed!r}, where log K_v(x) = {expected!r} "
        f"(relative error {abs(observed / expected - 1.0):.2e})"
    )


@known_defect("N-40")
def test_n_40_skewed_t_cdf_neighbour_dependence():
    """The far-tail skewed-t cdf at one point, alone and with another point.

    N-40: ``skewed_t.cdf`` integrates the density between breakpoints that include the
    other points of the call, so the value it returns at a point depends on what else
    was asked for in the same array. At the quantile x = 248.0384 for q = 1 − 1e-5 of
    the law of row B2-3 (ν = 4.5, μ = 0, σ = 1, γ = 1) it returns, alone, a value
    5.23e-11 above q (B2-3), and 2.3e-12 less with x = 32.34 in the same call. A
    function of x returns the same value at x whatever else it is given; the
    tolerance, 1e-14, is about 90 spacings of the numbers near 1, room for a
    different order of the same additions. Row B2-3 holds the size of the error, which
    its test measures on points evaluated one at a time; this row holds its
    dependence on the call, which a correction of B2-3 that stays above 1e-14 would
    leave.
    """
    params = {"nu": 4.5, "mu": 0.0, "sigma": 1.0, "gamma": 1.0}
    point = 248.03844829747283
    alone = _first(skewed_t.cdf(jnp.asarray([point]), params=params))
    paired = _first(skewed_t.cdf(jnp.asarray([point, 32.34]), params=params))
    _require_finite(np.array([alone, paired]), "the two values of the cdf")
    assert abs(paired - alone) <= 1e-14, (
        f"skewed_t.cdf at x = {point}: {alone!r} alone, {paired!r} with x = 32.34 in "
        f"the same call (difference {paired - alone:+.4e})"
    )


@known_defect("N-41")
@pytest.mark.parametrize("x", [-5.5, -6.0, -8.0])
def test_n_41_gen_normal_lower_tail_cdf(x):
    """The lower tail of the generalised normal cdf.

    N-41: ``gen_normal.cdf`` computes 0.5·(1 + sign(z)·P(1/β, |z|^β)) with z = (x − μ)/α
    and P the regularised lower incomplete gamma function (``gen_normal.py``), which
    for z < 0 is 0.5·(1 − P) and loses its digits as P approaches 1: with μ = 0,
    α = 1, β = 2 the relative error is 9.4e-10 at x = −4, 1.5e-5 at x = −5, 4.1e-3 at
    x = −5.5, and the value is 2⁻⁵⁴ = 5.55e-17 down to x = −5.921587 and exactly 0
    below. Row B2-6 is the same cancellation seen through the quantile. The correct
    value is that of the law, here 0.5·erfc(−x) for β = 2 (the law is then the normal
    with variance 1/2), equal to SciPy's ``gennorm(2).cdf``; the two are tied first.
    Today: 3.6637e-15 against 3.6789e-15 at x = −5.5, and 0 against 1.076e-17 at
    x = −6 and 5.612e-30 at x = −8. The form the status audit of December 2026
    suggests, 0.5·Q(1/β, |z|^β) for z < 0 with Q the upper function, equal in exact
    arithmetic, is one way to reach it; the test holds the value, not the form.

    Relative tolerance 1e-10: at x = −1 and −2, before the cancellation shows, the
    library agrees with SciPy to 2.5e-14 and 4.9e-15 relative.
    """
    params = {"mu": 0.0, "alpha": 1.0, "beta": 2.0}
    expected = float(scipy.stats.gennorm(2.0).cdf(x))
    closed = float(0.5 * scipy.special.erfc(-x))
    _require(
        expected > 0.0 and abs(expected / closed - 1.0) < 1e-13,
        f"SciPy's gennorm(2).cdf({x}) = {expected!r} against 0.5·erfc(−x) = {closed!r}",
    )
    observed = _first(gen_normal.cdf(jnp.asarray([x]), params=params))
    assert abs(observed / expected - 1.0) <= 1e-10, (
        f"gen_normal.cdf({x}) with μ = 0, α = 1, β = 2: {observed!r}, where the law "
        f"gives {expected!r}"
    )


# N-42: θ below the three-dimensional bound, between it and 0, and positive.
_N42_THETAS = {"frank": (-3.0, -0.5, 3.0), "amh": (-0.7, -0.2, 0.7)}
# N-42: the points of the density and distribution function calls.
_N42_POINTS = np.array([[0.3, 0.5, 0.7], [0.2, 0.6, 0.4], [0.8, 0.1, 0.5]])
# N-42: the corners at which the share of draws meets the distribution function.
_N42_CORNERS = np.array([[0.5, 0.5, 0.5], [0.3, 0.6, 0.8], [0.9, 0.2, 0.7]])


def _negative_theta_call(
    family: str, function: str, theta: float, dim: int, size: int = 200
) -> Callable[[], object]:
    """Return the library call of N-42 for one family, function, θ and dimension.

    Parameters
    ----------
    family : str
        ``"frank"`` or ``"amh"``.
    function : str
        ``"copula_logpdf"``, ``"copula_cdf"`` or ``"copula_rvs"``.
    theta : float
        The copula parameter.
    dim : int
        The dimension.
    size : int
        The number of draws of ``copula_rvs``, which takes them with key 0.

    Returns
    -------
    Callable
        The call, with no arguments; it returns the library's array.
    """
    copula = {"frank": frank_copula, "amh": amh_copula}[family]
    params = {"copula": {"theta": jnp.asarray(theta)}}
    u = jnp.asarray(_N42_POINTS[:, :dim])
    if function == "copula_rvs":
        key = jax.random.PRNGKey(0)
        return lambda: copula.copula_rvs(size=size, params=params, key=key, dim=dim)
    return lambda: getattr(copula, function)(u, params=params)


def _negative_theta_cdf(family: str, u: np.ndarray, theta: float) -> np.ndarray:
    """Return the distribution function of N-42's copulas in closed form.

    C(u) = ψ(φ(u₁) + … + φ(u_d)) with the generators φ of Nelsen (2006, Table 4.1),
    which are those of the library's classes:

    - Frank, φ(t) = −ln[(e^{−θt} − 1)/(e^{−θ} − 1)]:
      C(u) = −(1/θ)·ln(1 + Π(e^{−θuᵢ} − 1)/(e^{−θ} − 1)^{d−1});
    - AMH, φ(t) = ln[(1 − θ(1 − t))/t]: C(u) = (1 − θ)/(Π[(1 − θ(1 − uᵢ))/uᵢ] − θ).

    Parameters
    ----------
    family : str
        ``"frank"`` or ``"amh"``.
    u : numpy.ndarray
        Points of shape (n, d).
    theta : float
        The copula parameter.

    Returns
    -------
    numpy.ndarray
        The values, of shape (n,).
    """
    d = u.shape[-1]
    if family == "frank":
        ratio = np.prod(np.expm1(-theta * u), axis=-1) / np.expm1(-theta) ** (d - 1)
        return -np.log1p(ratio) / theta
    return (1.0 - theta) / (np.prod((1.0 - theta * (1.0 - u)) / u, axis=-1) - theta)


def _negative_theta_draw_checks(
    family: str, draws: np.ndarray, theta: float
) -> tuple[list[float], float, list[float]]:
    """Return the two checks of N-42 on three-dimensional draws of a copula.

    Parameters
    ----------
    family : str
        ``"frank"`` or ``"amh"``.
    draws : numpy.ndarray
        The draws, of shape (n, 3).
    theta : float
        The copula parameter.

    Returns
    -------
    tuple
        The Kolmogorov-Smirnov statistic of each margin against the uniform law; the
        critical value of that statistic at the level ``_KS_LEVEL`` for n draws; and at
        each corner of ``_N42_CORNERS`` the share of draws at or below it minus the
        closed-form C of :func:`_negative_theta_cdf`, in binomial standard errors
        √(C(1 − C)/n).
    """
    n = draws.shape[0]
    statistics = [
        float(scipy.stats.kstest(draws[:, j], "uniform").statistic) for j in range(3)
    ]
    critical = float(scipy.stats.kstwo.isf(_KS_LEVEL, n))
    expected = _negative_theta_cdf(family, _N42_CORNERS, theta)
    shares = np.array([np.mean(np.all(draws <= c, axis=1)) for c in _N42_CORNERS])
    z = (shares - expected) / np.sqrt(expected * (1.0 - expected) / n)
    return statistics, critical, [float(value) for value in z]


@known_defect("N-42")
@pytest.mark.parametrize(
    ("family", "theta", "function"),
    [
        pytest.param("frank", -3.0, "copula_logpdf", id="frank-below-logpdf"),
        pytest.param("frank", -3.0, "copula_cdf", id="frank-below-cdf"),
        pytest.param("frank", -3.0, "copula_rvs", id="frank-below-rvs"),
        pytest.param("amh", -0.7, "copula_logpdf", id="amh-below-logpdf"),
        pytest.param("amh", -0.7, "copula_cdf", id="amh-below-cdf"),
        pytest.param("amh", -0.7, "copula_rvs", id="amh-below-rvs"),
        pytest.param("frank", -0.5, "copula_rvs", id="frank-inside-rvs"),
        pytest.param("amh", -0.2, "copula_rvs", id="amh-inside-rvs"),
    ],
)
def test_n_42_negative_theta_three_dimensions(family, theta, function):
    """The Frank and AMH copulas at θ < 0 in three dimensions.

    N-42: an Archimedean generator ψ gives a copula in dimension d exactly when it is
    d-monotone (McNeil and Nešlehová 2009, "Multivariate Archimedean copulas,
    d-monotone functions and ℓ1-norm symmetric distributions", Annals of Statistics
    37, Theorem 2.2), which for a ψ with d derivatives means (−1)ᵏψ⁽ᵏ⁾ ≥ 0 for
    k = 1, …, d (their Corollary 2.1). Both generators are completely monotone for
    θ > 0; for θ < 0 the condition at k = 3 bounds θ from below:

    - Frank, ψ(t) = ln(1 + q·e^{−t})/|θ| with q = e^{|θ|} − 1: with
      s = q·e^{−t}/(1 + q·e^{−t}), ψ''' = −s(1 − s)(1 − 2s)/|θ|, and s falls from
      q/(1 + q) at t = 0, so ψ''' ≤ 0 on t ≥ 0 iff q ≤ 1, that is θ ≥ −ln 2.
    - AMH, ψ(t) = (1 − θ)/(E − θ) with E = eᵗ ≥ 1:
      ψ''' = −(1 − θ)E(E² + 4θE + θ²)/(E − θ)⁴, and the quadratic's roots are
      |θ|(2 ± √3), so ψ''' ≤ 0 on E ≥ 1 iff |θ|(2 + √3) ≤ 1, that is θ ≥ √3 − 2
      (ψ'' ≥ 0 needs θ ≥ −1).

    Below the bound (Frank at θ = −3, AMH at θ = −0.7) there is no copula, and the
    three functions return finite numbers. ``copula_logpdf`` sums log|ψ⁽ᵈ⁾(Σφ(uᵢ))|
    and the log|φ′(uᵢ)|, so where the third mixed derivative of ψ(Σφ(uᵢ)) is negative
    it returns the log of its modulus: at θ = −3 and u = (0.5, 0.99, 0.99) the Frank
    derivative is −1.227158 and exp(``copula_logpdf``) is 1.227158; at θ = −0.7 and
    u = (0.99, 0.99, 0.99) the AMH derivative is −1.269159 and the library gives
    1.269159. The signed derivative has mean 1 over the cube, its total mass; the
    modulus has mean 1.1698 (Frank) and 1.0193 (AMH), and the mean of
    exp(``copula_logpdf``) over 200,000 uniform points is 1.1707 ± 0.0018 and
    1.0189 ± 0.0008. ``copula_cdf`` returns ψ(Σφ(uᵢ)), the distribution function of
    no law there, and the margins of the draws of ``copula_rvs`` are not uniform
    (Kolmogorov-Smirnov statistics 0.57 and 0.14 on 4,000 draws). The correct
    behaviour: NaN from the three functions, or an error where the dimension is known
    before tracing; the six cases below the bound accept a ``ValueError`` or values
    that are all NaN.

    Between the bound and 0 the copula exists, and ``copula_logpdf`` and
    ``copula_cdf`` are right today: at θ = −0.5 (Frank) and −0.2 (AMH) the
    distribution function equals the closed form of :func:`_negative_theta_cdf` to
    4.4e-16 relative at the three points of the test, and exp(``copula_logpdf``)
    equals the third mixed derivative of that closed form. The draws are not the
    copula's: ``copula_rvs`` is the Marshall-Olkin frailty algorithm at every θ and in
    every dimension, no frailty law exists for θ < 0, and the Frank class builds its
    frailty from |θ| while the AMH class sets it to 1, the cause of rows D-4a-4b and
    D-4b-1, whose tests draw in two dimensions. The correct draws are those of the
    copula, or the same refusal as below the bound. The two cases inside the range
    take 20,000 draws with key 0 and accept a ``ValueError``, values that are all
    NaN, or draws that pass two checks: each margin's Kolmogorov-Smirnov statistic
    below the critical value at the level 2Φ(−4) = 6.3e-5, 0.01608 for 20,000 draws
    (the test of D-4b-1 compares the p-value with the same level), and at the corners
    (0.5, 0.5, 0.5), (0.3, 0.6, 0.8) and (0.9, 0.2, 0.7) the share of draws at or
    below the corner within four binomial standard errors √(C(1 − C)/n) of the
    closed-form C, with n = 20,000. Today the statistics are 0.124, 0.119 and 0.125
    (Frank) and 0.048, 0.044 and 0.050 (AMH), and the shares lie 17.4, 18.2 and 17.9
    (Frank) and 7.0, 6.3 and 7.3 (AMH) standard errors below C. Draws of the copula
    by the conditional method, coordinate k from the cdf ψ⁽ᵏ⁻¹⁾(t_k)/ψ⁽ᵏ⁻¹⁾(t_{k−1})
    with t_k = φ(u₁) + … + φ(u_k), pass both checks at the same θ with NumPy seeds 0,
    1 and 2: statistics of 0.0091 or less, corners within 1.92 standard errors. The
    two checks cannot tell the copula from another with uniform margins and the same
    weak dependence: the exchangeable Gaussian copula with the same Kendall's τ
    (−0.0554 for Frank at θ = −0.5 and −0.0424 for AMH at θ = −0.2, its correlation
    sin(πτ/2)) lies within 0.84 standard errors of C at the three corners, and in
    three dimensions |τ| is at most 0.077 anywhere between the bound and 0 (Frank at
    its bound; 0.056 for AMH). They do tell it from independence, which lies 8.7 (Frank)
    and 6.5 (AMH) standard errors from C at the first corner.
    Whoever repairs D-4a-4b and D-4b-1 for every dimension leaves this row with
    passing and failing cases under one mark: the two cases inside the range then
    pass, the four density and distribution-function cases below the bound still
    fail, and the two draw cases below it pass only if the repaired sampler returns
    NaN or refuses there.

    Guards, so that the call itself is shown to work: below the bound, the same call
    with the same θ in two dimensions, and with θ = 3 (Frank) or 0.7 (AMH) in three,
    returns finite values; for ``copula_logpdf`` and ``copula_cdf``, so that a repair
    which refuses every θ < 0 in three dimensions does not pass, the call at the θ
    inside the range returns finite values, and there the distribution function
    equals the closed form to relative 1e-12. Inside the range, the library's 20,000
    draws at θ = 3 (Frank) or 0.7 (AMH) with key 0 pass both checks: statistics of
    0.00715 or less, corners within 2.422 standard errors. Not asserted here: any
    dimension above three, and the value of the bound there, which rises towards 0 as
    the dimension grows; the values at θ < 0 in two dimensions, where the draws are
    rows D-4a-4b (Frank) and D-4b-1 (AMH). The AMH class's note gives the range of
    θ < 0 as two dimensions.
    """
    below, inside, positive = _N42_THETAS[family]
    size = 200 if theta == below else 20_000
    if theta == below:
        guards = [("two dimensions", theta, 2), ("a positive θ", positive, 3)]
        if function != "copula_rvs":
            guards.append(("a θ inside the range", inside, 3))
        for label, control_theta, dim in guards:
            _require_finite(
                np.asarray(
                    _negative_theta_call(family, function, control_theta, dim)(),
                    dtype=float,
                ),
                f"{family} {function} with {label}",
            )
        if function == "copula_cdf":
            observed = np.asarray(
                _negative_theta_call(family, function, inside, 3)(), dtype=float
            ).ravel()
            closed = _negative_theta_cdf(family, _N42_POINTS, inside)
            _require_finite(closed, f"the {family} closed form at θ = {inside}")
            _require(
                bool(np.all(np.abs(observed / closed - 1.0) <= 1e-12)),
                f"{family} copula_cdf at θ = {inside} in three dimensions: "
                f"{observed.tolist()} against the closed form {closed.tolist()}",
            )
    else:
        draws = np.asarray(
            _negative_theta_call(family, function, positive, 3, size=size)(),
            dtype=float,
        )
        _require(draws.shape == (size, 3), f"draws of shape {draws.shape}")
        _require_finite(draws, f"the {family} draws at θ = {positive}")
        statistics, critical, z = _negative_theta_draw_checks(family, draws, positive)
        _require(
            max(statistics) < critical and max(abs(value) for value in z) <= 4.0,
            f"{family} draws at θ = {positive}: Kolmogorov-Smirnov statistics "
            f"{statistics}, critical value {critical:.5f}; corners at {z} standard "
            "errors from the closed form",
        )
    returned: dict[str, object] = {}
    call = _negative_theta_call(family, function, theta, 3, size=size)

    def library_call() -> None:
        returned["value"] = call()

    if raised(library_call, ValueError):
        return
    values = np.asarray(returned["value"], dtype=float)
    not_a_number = int(np.sum(np.isnan(values)))
    if theta == below:
        assert not_a_number == values.size, (
            f"{family} {function} at θ = {theta} in three dimensions, below the "
            f"bound: {values.size - not_a_number} of {values.size} values not NaN, "
            f"e.g. {values.ravel()[:3].tolist()}"
        )
        return
    if not_a_number == values.size:
        return
    _require(
        values.shape == (size, 3),
        f"{family} draws at θ = {theta} in three dimensions have shape "
        f"{values.shape}, not {(size, 3)}",
    )
    finite = int(np.sum(np.isfinite(values)))
    assert finite == values.size, (
        f"{family} draws at θ = {theta} in three dimensions: "
        f"{finite} of {values.size} values finite"
    )
    statistics, critical, z = _negative_theta_draw_checks(family, values, theta)
    assert max(statistics) < critical and max(abs(value) for value in z) <= 4.0, (
        f"{family} draws at θ = {theta} in three dimensions, inside the range: "
        f"Kolmogorov-Smirnov statistics {[round(s, 5) for s in statistics]}, "
        f"critical value {critical:.5f}; shares at the corners "
        f"{[round(value, 2) for value in z]} standard errors from the closed form"
    )


@known_defect("N-43")
@pytest.mark.parametrize("nu, skew", [(1.45, -0.15), (3.0, 0.2)])
def test_n_43_standardised_skewed_t_outside_set(nu, skew):
    """The skewed-t innovation law where no law of mean 0 and variance 1 exists.

    N-43: the time-series models standardise their innovation law to mean 0 and
    variance 1. For the skewed-t law X = μ + Wγ + √W σZ with W ~ InvGamma(ν/2, ν/2),
    E[W] = ν/(ν − 2) and Var(W) = 2ν²/((ν − 2)²(ν − 4)), that needs μ = −γE[W] and
    σ² = (1 − γ²Var(W))/E[W] > 0, which exist for ν > 2 when γ = 0 and for ν > 4 with
    γ²Var(W) < 1 otherwise. ``SkewedT._standardise_params`` floors ν − 2, ν − 4, ν and
    σ² at 1e-12 instead, so outside that set it returns finite parameters (at
    ν = 1.45, γ = −0.15: μ = 2.2e11, σ = 1e-6; at ν = 3, γ = 0.2: μ = −0.6,
    σ = 1e-6) and a finite log-likelihood for a law that does not exist. The
    correct behaviour: NaN, or a ``ValueError`` where the parameters are known before
    tracing; the test accepts either. The call is the log-likelihood of an ARMA(0, 0)
    model built from parameters, on 200 standard normal values (NumPy's generator
    seeded 0); today 2.98e8 at (1.45, −0.15) and −1.27e13 at (3, 0.2).

    Guard: at ν = 6, γ = 0.2, inside the set, the same call returns the closed form
    of :func:`_skewed_t_logpdf` at μ = −0.3, σ = √(0.91/1.5), to 1e-10 relative.
    Row D-4b-8 is the fits that leave the set; this row is the value returned there,
    which a model built from parameters reaches without a fit.
    """
    y = np.random.default_rng(0).standard_normal(200)

    def model(nu_value: float, skew_value: float) -> ARMA:
        return ARMA(
            p=0,
            q=0,
            residual_dist=skewed_t,
            phi=[],
            theta=[],
            mu=0.0,
            sigma_eps=1.0,
            residual_params={"nu": nu_value, "gamma": skew_value},
        )

    mean_w = 6.0 / 4.0
    var_w = 2.0 * 36.0 / (16.0 * 2.0)
    reference = float(
        np.sum(
            _skewed_t_logpdf(
                y, 6.0, -0.2 * mean_w, np.sqrt((1.0 - 0.04 * var_w) / mean_w), 0.2
            )
        )
    )
    series = jnp.asarray(y)
    control = float(model(6.0, 0.2).loglikelihood(series))
    _require(
        np.isfinite(reference) and abs(control / reference - 1.0) < 1e-10,
        f"the log-likelihood at ν = 6, γ = 0.2 is {control!r} against the closed "
        f"form's {reference!r}",
    )
    returned: dict[str, object] = {}

    def library_call() -> None:
        returned["value"] = model(nu, skew).loglikelihood(series)

    if raised(library_call, ValueError):
        return
    observed = float(returned["value"])
    assert not np.isfinite(observed), (
        f"ARMA(0, 0) with skewed-t innovations at ν = {nu}, γ = {skew}, where no law "
        f"of mean 0 and variance 1 exists: log-likelihood {observed!r}"
    )


@known_defect("N-44")
@pytest.mark.parametrize("case", ["cov-nu3", "cov-nu4", "mean-nu1.5", "var2-nu3"])
def test_n_44_mvt_skewed_t_stats_heavy_tails(case):
    """The mean and covariance of ``mvt_skewed_t.stats`` where the tails are heavy.

    N-44: ``_stats`` of the normal mixtures (``copulax/_src/_distributions.py``)
    computes the mean μ + E[W]·γ and the covariance E[W]·Σ + Var(W)·γγᵀ with
    W ~ InvGamma(ν/2, ν/2), whose mean is infinite for ν ≤ 2 and whose variance is
    infinite for ν ≤ 4, so at γ = 0 the products are ∞·0 = NaN. Row N-6 is the same
    product in the univariate ``skewed_t.stats``, through another function and with
    another repair. The parameters are μ = (0.3, −0.2), Σ = [[2, 0.6], [0.6, 1]].

    At γ = 0, X given W is N(μ, W·Σ), so E[X] = μ for ν > 1, and by the law of total
    covariance cov(X) = E[cov(X | W)] + cov(E[X | W]) = E[W]·Σ + 0 for ν > 2, the
    multivariate Student-t law's ν/(ν − 2)·Σ. E[W] = ν/(ν − 2) is tied to
    ``scipy.stats.invgamma(ν/2, scale=ν/2).mean()`` and each diagonal entry to
    ``scipy.stats.t(ν, scale=√Σᵢᵢ).var()``. With γ = (0.5, 0) the second component is
    μ₂ + √W·(AZ)₂, a Student-t margin with variance ν/(ν − 2)·Σ₂₂, 3 at ν = 3. The
    cases, each failing today:

    * ``cov-nu3`` and ``cov-nu4``: the covariance at γ = 0, ν = 3 and 4, the end of
      the range, every entry; today NaN in every entry. Relative tolerance 1e-12 with
      ``atol=0.0``; at ν = 4.5 and 5 the library's covariance meets it with a relative
      error of 0.0.
    * ``mean-nu1.5``: the mean at γ = 0, ν = 1.5, today NaN. Absolute tolerance
      1e-12; μ ≠ 0, so a NaN replaced by 0 does not pass.
    * ``var2-nu3``: the entry (2, 2) of the covariance at γ = (0.5, 0), ν = 3, today
      NaN. Relative tolerance 1e-12.

    Not asserted: the covariance at ν ≤ 2, which is not finite (today NaN in every
    entry at ν = 1.5), and the entry (1, 2) at γ = (0.5, 0), ν = 3, where the cross
    moment needs E[W^(3/2)], infinite at ν = 3, so the covariance of the two
    components does not exist (today NaN; the entry (1, 1) is +∞, which is right).
    No sample is used: at ν ≤ 4 the fourth moment does not exist and a sample
    covariance has no standard error.
    """
    mu = np.array([0.3, -0.2])
    sigma = np.array([[2.0, 0.6], [0.6, 1.0]])
    nu, gamma = {
        "cov-nu3": (3.0, (0.0, 0.0)),
        "cov-nu4": (4.0, (0.0, 0.0)),
        "mean-nu1.5": (1.5, (0.0, 0.0)),
        "var2-nu3": (3.0, (0.5, 0.0)),
    }[case]
    params = {
        "nu": jnp.asarray(nu),
        "mu": jnp.asarray(mu).reshape(2, 1),
        "gamma": jnp.asarray(gamma).reshape(2, 1),
        "sigma": jnp.asarray(sigma),
    }
    stats = mvt_skewed_t.stats(params=params)
    if case == "mean-nu1.5":
        observed = np.asarray(stats["mean"], dtype=float).ravel()
        np.testing.assert_allclose(
            observed, mu, rtol=0.0, atol=1e-12, err_msg=f"{case}: the mean"
        )
        return
    mean_w = nu / (nu - 2.0)
    _require(
        abs(mean_w / float(scipy.stats.invgamma(nu / 2.0, scale=nu / 2.0).mean()) - 1)
        < 1e-12,
        f"E[W] = ν/(ν − 2) against scipy's inverse gamma mean at ν = {nu}",
    )
    expected = mean_w * sigma
    for i in range(2):
        margin = float(scipy.stats.t(nu, scale=np.sqrt(sigma[i, i])).var())
        _require(
            abs(expected[i, i] / margin - 1.0) < 1e-12,
            f"the variance {expected[i, i]!r} of component {i + 1} against scipy's "
            f"Student-t {margin!r}",
        )
    observed = np.asarray(stats["cov"], dtype=float)
    if case == "var2-nu3":
        assert abs(observed[1, 1] / expected[1, 1] - 1.0) <= 1e-12, (
            f"{case}: the variance of the second component is {observed[1, 1]!r}, "
            f"where it is {expected[1, 1]!r}; the covariance returned is "
            f"{observed.tolist()}"
        )
        return
    np.testing.assert_allclose(
        observed, expected, rtol=1e-12, atol=0.0, err_msg=f"{case}: the covariance"
    )


def _egarch_mean_variance(
    omega: float, alpha: float, gamma: float, beta: float
) -> float:
    """Return E[σ²] of a stationary EGARCH(1, 1) with standard normal innovations.

    The recursion is the documented one, log σ²_t = ω + g(z_{t−1}) + β·log σ²_{t−1}
    with g(z) = α·z + γ·(|z| − E|z|), α the sign and γ the size coefficient. For
    |β| < 1, log σ²_t = ω/(1 − β) + Σ_{k≥0} β^k·g(z_{t−1−k}), and the z are independent,
    so E[σ²] = exp(ω/(1 − β))·Π_{k≥0} E[exp(β^k·g(z))]. For a standard normal z,
    E[exp(a·z + b·|z|)] = exp((a + b)²/2)·Φ(a + b) + exp((b − a)²/2)·Φ(b − a) and
    E|z| = √(2/π), so with a_k = β^k·α and b_k = β^k·γ each factor is

        exp(−b_k·√(2/π))·[exp((a_k + b_k)²/2)·Φ(a_k + b_k)
                          + exp((b_k − a_k)²/2)·Φ(b_k − a_k)]

    (the moment of the exponential of the EGARCH log-variance as in Nelson 1991). The
    factors tend to 1 like β^(2k); the product is taken as a sum of logarithms and cut
    at the first factor whose logarithm is below 1/100 of the spacing of the numbers
    at 1.

    Parameters
    ----------
    omega, alpha, gamma, beta : float
        The coefficients; |β| < 1.

    Returns
    -------
    float
        E[σ²].
    """
    _require(abs(beta) < 1.0, f"β = {beta} is not stationary")
    root = np.sqrt(2.0 / np.pi)
    total, k = 0.0, 0
    while True:
        a, b = beta**k * alpha, beta**k * gamma
        log_factor = -b * root + np.logaddexp(
            0.5 * (a + b) ** 2 + scipy.special.log_ndtr(a + b),
            0.5 * (b - a) ** 2 + scipy.special.log_ndtr(b - a),
        )
        total += log_factor
        if abs(log_factor) < 0.01 * np.finfo(float).eps:
            return float(np.exp(omega / (1.0 - beta) + total))
        k += 1


@known_defect("N-45")
@pytest.mark.parametrize("innovations", ["normal", "student_t-nu5"])
def test_n_45_egarch_unconditional_variance(innovations):
    """The unconditional variance that ``EGARCH.stats()`` returns.

    N-45: ``stats()["unconditional_variance"]`` of EGARCH is exp(ω/(1 − Σβ)), which is
    exp(E[log σ²]), the geometric mean of σ², and by Jensen's inequality below E[σ²]
    whenever log σ² is not constant. The class docstring says so ("the geometric mean
    … matching rugarch's ``uncvariance``"). The unconditional variance of ε_t = σ_t z_t
    with E[z²] = 1 is E[σ²], and by the project's decision of 11 December 2026 the
    value returned as ``unconditional_variance`` is E[σ²]. The model is EGARCH(1, 1)
    at ω = −0.02, α = −0.10 (sign), γ = 0.20 (size), β = 0.95 (``_EGARCH``). Two
    cases:

    * normal innovations: E[σ²] = 0.7663647095 in the closed form of
      :func:`_egarch_mean_variance` (476 factors), tied first to the mean of σ² over
      4,000,000 steps of the documented recursion rolled in NumPy (a linear filter of
      independent terms, rolled exactly by ``scipy.signal.lfilter``), within four
      standard errors of 100 batch means (0.765841 ± 0.001276 at seed 2026). Today
      0.6703200460, 12.5 % low. Relative tolerance 1e-9 with ``atol=0.0``: the closed
      form is exact to rounding.
    * Student-t innovations with ν = 5: E[exp(a·z + b·|z|)] is infinite for a
      Student-t z unless b ≤ −|a|, so with a positive size coefficient E[σ²] = +∞.
      Today 0.6703200460, the same as with normal innovations.

    Not asserted: ``unconditional_log_variance``, ω/(1 − Σβ) = −0.4, which is
    E[log σ²] (the simulation gives −0.400183), the unconditional mean of the process
    log σ²_t, which is what its name says read the way ``unconditional_variance`` is
    read; no docstring states it. Two tests pin today's value to rugarch's
    ``uncvariance``: ``test_standalone_uncvariance_matches_rugarch`` and
    ``test_egarch_is_same_formula_geometric_mean`` of
    ``TestUnconditionalVarianceThirdParty`` in ``test_timeseries_variance.py``; and
    ``test_timeseries_arma_garch.py`` leaves EGARCH out of its comparison of
    ``stats()`` with a simulation as an industry convention. They change with the
    repair.
    """
    if innovations == "normal":
        model = _egarch_model()
        expected = _egarch_mean_variance(**_EGARCH)
        z = np.random.default_rng(2026).standard_normal(4_000_000)
        size = _EGARCH["gamma"] * (np.abs(z) - np.sqrt(2.0 / np.pi))
        drive = _EGARCH["omega"] + _EGARCH["alpha"] * z + size
        log_var = scipy.signal.lfilter([1.0], [1.0, -_EGARCH["beta"]], drive)[2000:]
        variance = np.exp(log_var)
        batches = variance[: variance.size // 100 * 100].reshape(100, -1).mean(axis=1)
        error = float(batches.std(ddof=1) / 10.0)
        _require(
            abs(float(variance.mean()) - expected) <= 4.0 * error,
            f"the closed form {expected!r} and the simulated mean of σ² "
            f"{float(variance.mean())!r} ± {error!r} disagree",
        )
        observed = float(model.stats()["unconditional_variance"])
        assert abs(observed / expected - 1.0) <= 1e-9, (
            f"EGARCH(1, 1), normal innovations: unconditional_variance {observed!r}, "
            f"where E[σ²] is {expected!r}"
        )
        return
    model = EGARCH(
        p=1,
        q=1,
        residual_dist=student_t,
        omega=_EGARCH["omega"],
        alpha=[_EGARCH["alpha"]],
        gamma=[_EGARCH["gamma"]],
        beta=[_EGARCH["beta"]],
        residual_params={"nu": 5.0},
    )
    observed = float(model.stats()["unconditional_variance"])
    assert np.isposinf(observed), (
        f"EGARCH(1, 1), Student-t innovations with ν = 5 and size coefficient "
        f"{_EGARCH['gamma']}: unconditional_variance {observed!r}, where E[σ²] is +∞"
    )


@known_defect("N-46")
@pytest.mark.parametrize("nu", [1.5, 2.0, 2.5])
def test_n_46_skewed_t_cdf_negative_gamma(nu):
    """The skewed-t cdf with γ < 0 and heavy tails, far in the upper tail.

    N-46: with μ = 0, σ = 1, γ = −0.5, ``skewed_t.cdf`` is too low: against the
    mixture form F(x) = E[Φ((x − μ − γW)/(σ√W))], W ~ InvGamma(ν/2, ν/2), taken by
    ``quadax.quadgk`` over W (error estimates 1.7e-10 and below), one call on the seven
    points x = −50, −5, −1, 0, 1, 5, 50 is low by the same 4.04e-5 at each at
    ν = 1.5, 7.85e-7 at ν = 2 and 9.98e-9 at ν = 2.5, so it ends below 1. One point
    per call gives the same at ν = 2 and 2.5, and at ν = 1.5 a deficit that grows
    with x, 7.6e-4 at x = 0 and 1.27e-3 at x = 50 (the dependence on the call of row
    N-40). With γ = +0.5 the library agrees with the mixture form to 1e-15 at the
    same points. Row N-6 is γ = 0, where the cdf's anchor, the mean, is NaN; here the
    mean is −∞ (ν ≤ 2) or −2.5 (ν = 2.5), and with the anchor set to μ in memory the
    seven-point deficit stays (3.08e-5, 7.85e-7 and 9.25e-9), so this is not N-6 and
    shows where the mean exists.

    The assertion needs no quadrature: for x = 50 and γ = −0.5 the argument
    (50 + W/2)/√W of Φ is at least 10 for every W > 0 (its minimum, at W = 100), so
    F(50) ≥ Φ(10) = 1 − 7.6e-24, which is 1 in float64. The tolerance, 1e-12 below 1,
    is 10,000 times smaller than the deficit at ν = 2.5; at γ = +0.5 the library's
    F(50) agrees with the mixture form to 2.2e-16.
    """
    params = {"nu": nu, "mu": 0.0, "sigma": 1.0, "gamma": -0.5}
    observed = _first(skewed_t.cdf(jnp.asarray([50.0]), params=params))
    assert observed >= 1.0 - 1e-12, (
        f"skewed_t.cdf(50) at ν = {nu}, μ = 0, σ = 1, γ = −0.5: {observed!r}, "
        f"{1.0 - observed:.3e} below 1, where F(50) ≥ Φ(10) = 1 − 7.6e-24"
    )


@known_defect("N-47")
def test_n_47_cov_kendall_correlation():
    """The correlations of ``cov(x, method="kendall")``.

    N-47: ``cov`` builds D·R·D from the sample standard deviations D (divisor n − 1)
    and the matrix R that ``corr`` returns for the method, so with ``"kendall"`` it
    returns D·τ̂·D. A covariance matrix carries the linear correlation of the data,
    and for elliptical data Kendall's τ fixes that correlation at sin(πτ/2): for an
    elliptical law with correlation ρ, τ = (2/π)·arcsin ρ (McNeil, Frey and
    Embrechts 2005, Proposition 5.37). D·τ̂·D is therefore the covariance matrix of no
    elliptical law with Kendall's τ̂, and its correlations, τ̂ itself, are too small
    in modulus: on the sample below 0.4051, 0.1827 and −0.1334, where sin(πτ̂/2) is
    0.5943, 0.2831 and −0.2080 (largest difference 0.1892). The docstring of ``cov``
    calls the result a pseudo-covariance, which names it but does not make it the
    covariance of a law with that τ. The correct value is D·sin(πτ̂/2)·D, which
    ``method="pp_kendall"`` returns, or a refusal of the name; the test accepts a
    ``ValueError`` as well.

    The sample: 500 draws of a three-dimensional normal with correlations 0.6, 0.3
    and −0.2 and standard deviations 1, 2 and 0.5, from NumPy's generator seeded 0;
    τ̂ for each pair from ``scipy.stats.kendalltau`` (the sample has no ties). The
    test compares correlations, the matrix ``cov`` returns divided by the square roots
    of its own diagonal, so that the divisor of the standard deviations cannot
    matter. Before that, the diagonal of each matrix ``cov`` returns must be the
    sample variances, with divisor n or n − 1, to relative 1e-12 (within 1.5e-15 of
    those with n − 1 today), so that a correlation matrix returned under the name of
    a covariance fails the test as an error and does not pass for a repair. Neither
    ``"kendall"`` nor ``"pp_kendall"`` repairs a matrix that is not positive
    definite, and no repair would act here: the eigenvalues of τ̂ are 0.496, 1.096
    and 1.409, those of sin(πτ̂/2) 0.245, 1.155 and 1.600. Guard:
    ``cov(x, method="pp_kendall")``, normalised the same way, equals sin(πτ̂/2) to
    1e-12 (1.1e-16 today), which also shows that ``cov`` works with another name.
    Tolerance: a largest absolute difference of 1e-10. Not asserted here:
    ``mvt_gh.fit`` and ``mvt_skewed_t.fit`` with ``method="ldmle"`` and
    ``cov_method="kendall"`` take this matrix as the fitted law's covariance (on this
    sample to 6.2e-15), so their fits carry the same correlations.
    """
    rng = np.random.default_rng(0)
    correlation = np.array([[1.0, 0.6, 0.3], [0.6, 1.0, -0.2], [0.3, -0.2, 1.0]])
    scale = np.array([1.0, 2.0, 0.5])
    x = rng.multivariate_normal(
        np.zeros(3), correlation * np.outer(scale, scale), size=500
    )
    tau = np.eye(3)
    for i, j in combinations(range(3), 2):
        tau[i, j] = tau[j, i] = scipy.stats.kendalltau(x[:, i], x[:, j]).statistic
    expected = np.sin(0.5 * np.pi * tau)
    _require_finite(expected, "sin(πτ̂/2)")

    def correlations(matrix: object) -> np.ndarray:
        values = np.asarray(matrix, dtype=float)
        scales = np.sqrt(np.diag(values))
        return values / np.outer(scales, scales)

    variances = {
        divisor: np.var(x, axis=0, ddof=ddof)
        for divisor, ddof in (("n", 0), ("n − 1", 1))
    }

    def require_variances(matrix: object, call: str) -> None:
        diagonal = np.diag(np.asarray(matrix, dtype=float))
        _require(
            any(
                bool(np.all(np.abs(diagonal / variance - 1.0) <= 1e-12))
                for variance in variances.values()
            ),
            f"the diagonal of {call} is {diagonal.tolist()}, neither the sample "
            f"variances with divisor n, {variances['n'].tolist()}, nor those with "
            f"divisor n − 1, {variances['n − 1'].tolist()}",
        )

    data = jnp.asarray(x)
    guard_matrix = cov(data, method="pp_kendall")
    require_variances(guard_matrix, 'cov(x, method="pp_kendall")')
    guard = correlations(guard_matrix)
    _require(
        float(np.abs(guard - expected).max()) <= 1e-12,
        f'cov(x, method="pp_kendall") normalised: {guard.tolist()} against '
        f"sin(πτ̂/2) = {expected.tolist()}",
    )
    returned: dict[str, object] = {}

    def library_call() -> None:
        returned["value"] = cov(data, method="kendall")

    if raised(library_call, ValueError):
        return
    require_variances(returned["value"], 'cov(x, method="kendall")')
    observed = correlations(returned["value"])
    difference = float(np.abs(observed - expected).max())
    upper = np.triu_indices(3, 1)
    assert difference <= 1e-10, (
        f'cov(x, method="kendall") divided by its own standard deviations: '
        f"correlations {observed[upper].round(6).tolist()}, where sin(πτ̂/2) gives "
        f"{expected[upper].round(6).tolist()}; largest difference {difference:.4f}"
    )


def _denoised_correlation(
    matrix: np.ndarray, n: int, how: str, delta: float = 1e-5
) -> np.ndarray:
    """Denoise a correlation matrix as ``corr`` documents it, in NumPy.

    Both techniques start from the eigendecomposition of the matrix and replace
    every eigenvalue that is not positive by ``delta``. Rousseeuw and Molenberghs
    (``how="rm"``) stop there. Laloux et al. (``how="laloux"``) then replace every
    eigenvalue not above the upper edge of the Marchenko-Pastur law,
    (1 + √(d/n))², by the mean of those eigenvalues, and keep the others. The matrix
    is rebuilt from its eigenvectors and the new eigenvalues and divided by the roots
    of its diagonal, so that the diagonal is 1.

    Parameters
    ----------
    matrix : numpy.ndarray
        A symmetric matrix of shape ``(d, d)`` with unit diagonal.
    n : int
        The number of observations it was estimated from.
    how : str
        ``"rm"`` or ``"laloux"``.
    delta : float, optional
        The value that replaces eigenvalues that are not positive; 1e-5 by default,
        as in ``corr``.

    Returns
    -------
    numpy.ndarray
        The denoised matrix.
    """
    values, vectors = np.linalg.eigh(np.asarray(matrix, dtype=float))
    values = np.where(values > 0.0, values, delta)
    if how == "laloux":
        d = values.size
        signal = values > (1.0 + np.sqrt(d / n)) ** 2
        bulk = d - int(signal.sum())
        values = np.where(signal, values, values[~signal].sum() / max(bulk, 1))
    return _as_correlation(vectors @ np.diag(values) @ vectors.T)


def _variance_condition(x: np.ndarray) -> np.ndarray:
    """Return the relative condition number of each column's sample variance.

    For s² = Σ(x_i − x̄)²/m, with m = n or n − 1, a relative change of the data by δ
    changes s² relatively by at most δ·2Σ|x_i(x_i − x̄)|/Σ(x_i − x̄)², the κ of
    :func:`_agrees_to_precision` for a variance.

    Parameters
    ----------
    x : numpy.ndarray
        The data, of shape ``(n, d)``.

    Returns
    -------
    numpy.ndarray
        κ of each column's variance.
    """
    centred = x - x.mean(axis=0)
    return 2.0 * np.sum(np.abs(x * centred), axis=0) / np.sum(centred**2, axis=0)


@known_defect("N-48")
@pytest.mark.parametrize(
    "case",
    [
        "corr-pp_spearman",
        "corr-rm_pp_spearman",
        "corr-laloux_pp_spearman",
        "cov-spearman",
        "mvt_normal-spearman",
        "gaussian_copula-spearman",
        "gaussian_copula-pearson",
    ],
)
def test_n_48_spearman_rho_inversion(case):
    """Spearman's ρ as an estimate of the correlation of normal dependence.

    N-48: "spearman" in ``corr`` is the Pearson correlation of the ranks, Spearman's
    ρ̂_S (``_shape.py:45-48``), right for ``corr`` itself. ``cov(x, "spearman")``
    builds D·ρ̂_S·D from it (``_shape.py:300-337``), ``mvt_normal.fit`` takes that
    matrix as Σ with ``sigma_method="spearman"`` (``mvt_normal.py:177``), and
    ``fit_copula(u, corr_method="spearman")`` of the Gaussian copula takes ρ̂_S as
    the copula's correlation (``_mv_copulas.py:625-643``, ``:802``), as it takes the
    Pearson correlation of the pseudo-observations with ``corr_method="pearson"``,
    which for ranks is ρ̂_S as well. For normal dependence with correlation ρ,
    ρ_S = (6/π)·arcsin(ρ/2), so the estimate of ρ is 2·sin(πρ̂_S/6) (Pearson 1907;
    R's copula package, ``iRho``), from which ρ̂_S differs by up to 0.0181 (at
    ρ = 0.594). The project decided on 19 December 2026 that ``corr`` and ``cov``
    gain ``"pp_spearman"``, 2·sin(πρ̂_S/6), with ``"rm_pp_spearman"`` and
    ``"laloux_pp_spearman"`` beside it as ``"pp_kendall"`` has its two, and that a
    fit refuses a plain rank correlation or converts it.

    Seven cases. The three ``corr`` cases ask for the new names, which ``corr``
    refuses today with ``ValueError``. ``"pp_spearman"`` must return 2·sin(πρ̂_S/6)
    with ρ̂_S from ``scipy.stats.spearmanr``, in all but the last one or two digits
    of float64 (:func:`_agrees_to_precision`, κ = 1, since |x·cot x| ≤ 1). The two
    denoised names must return :func:`_denoised_correlation` of that matrix, the
    techniques ``corr`` documents, with κ the normwise condition of each entry
    (:func:`_normwise_condition`), since both pass through an eigendecomposition;
    :func:`_denoised_correlation` is tied first, under the same rule, to
    ``"rm_pp_kendall"`` and ``"laloux_pp_kendall"`` applied to sin(πτ̂/2) (today
    within 5.7 and 4.0 times eps). Three cases pass "spearman" to ``cov``,
    ``mvt_normal.fit`` and ``gaussian_copula.fit_copula``, and the seventh passes
    "pearson" to ``gaussian_copula.fit_copula``; each accepts a ``ValueError`` or a
    matrix whose correlations are 2·sin(πρ̂_S/6) (κ = 1), and today each returns
    ρ̂_S. The seventh case accepts those two answers only: a repair that computes
    ``"pearson"`` in a copula fit as the correlation of the normal scores Φ⁻¹(u)
    returns neither and fails it, so such a repair changes this test with it.
    Before that, the same call with ``"pp_kendall"`` must work and give sin(πτ̂/2),
    so that a call refusing every name cannot pass, and the diagonal of what
    ``cov`` and ``mvt_normal.fit`` return must be the sample variances with divisor
    n or n − 1 (κ of :func:`_variance_condition`), so that a correlation matrix
    returned for a covariance fails as an error. On the sample of ``cov``, the
    correlations of ``cov(x, "pp_kendall")`` are 0.9 eps from sin(πτ̂/2) today, and
    10.2 eps if row N-53's repair (the eigenvalue repair ``_rm_incomplete`` of the
    GH fits) is applied to the matrix, both within the 32 eps of κ = 1 (measured
    on this platform).

    The data. For ``corr``, ``cov`` and ``mvt_normal``: 400 draws of a
    four-dimensional normal with every correlation 0.5 and standard deviations 1,
    2, 0.5 and 3, NumPy's generator seeded 0; ρ̂_S is 0.4584 to 0.5224, and
    2·sin(πρ̂_S/6) differs from it by up to 0.01786. The eigenvalues of
    2·sin(πρ̂_S/6) are 0.4428, 0.4975, 0.5260 and 2.5337, all positive and all far
    from the Marchenko-Pastur edge 1.21, so the denoising acts the same way on any
    platform: Rousseeuw and Molenberghs leave the matrix as it is, Laloux replace
    the three lower eigenvalues by their mean, which moves the matrix by up to
    0.0285. For the copula: N-30's sample, 2,000 draws of a bivariate normal with
    correlation 0.5 from NumPy's generator seeded 2026, as pseudo-observations
    rank / 2,001; today the fit returns 0.4649117632, ρ̂_S, where 2·sin(πρ̂_S/6) is
    0.4820604451, with "spearman" and with "pearson" alike. Not asserted: the
    Student-t, GH and skewed-t copulas, for which ρ_S has no closed form in ρ; and
    ``corr(x, "spearman")``, which is right as it is.
    """
    target, name = case.split("-")
    if target == "gaussian_copula":
        rng = np.random.default_rng(2026)
        z = rng.multivariate_normal([0.0, 0.0], [[1.0, 0.5], [0.5, 1.0]], size=2000)
        x = scipy.stats.rankdata(z, axis=0) / 2001.0
    else:
        rng = np.random.default_rng(0)
        scale = np.array([1.0, 2.0, 0.5, 3.0])
        correlation = np.full((4, 4), 0.5) + 0.5 * np.eye(4)
        x = rng.multivariate_normal(
            np.zeros(4), correlation * np.outer(scale, scale), size=400
        )
    n, d = x.shape
    rho_s, tau = np.eye(d), np.eye(d)
    for i, j in combinations(range(d), 2):
        rho_s[i, j] = rho_s[j, i] = scipy.stats.spearmanr(x[:, i], x[:, j]).statistic
        tau[i, j] = tau[j, i] = scipy.stats.kendalltau(x[:, i], x[:, j]).statistic
    converted = 2.0 * np.sin(np.pi * rho_s / 6.0)
    pp_kendall = np.sin(0.5 * np.pi * tau)
    _require_finite(converted, "2·sin(πρ̂_S/6)")
    _require_finite(pp_kendall, "sin(πτ̂/2)")
    data = jnp.asarray(x)
    variances = [np.var(x, axis=0, ddof=ddof) for ddof in (0, 1)]

    def require_variances(matrix: object, call: str) -> None:
        diagonal = np.diag(np.asarray(matrix, dtype=float))
        _require(
            any(
                bool(
                    np.all(_agrees_to_precision(diagonal, v, _variance_condition(x))[0])
                )
                for v in variances
            ),
            f"the diagonal of {call} is {diagonal.tolist()}, the sample variances "
            f"with divisor neither n, {variances[0].tolist()}, nor n − 1, "
            f"{variances[1].tolist()}",
        )

    def require_agreement(observed: np.ndarray, reference: np.ndarray, call: str):
        agree, _ = _agrees_to_precision(observed, reference, 1.0)
        _require(
            bool(np.all(agree)),
            f"{call}: {observed.tolist()} against {reference.tolist()}",
        )

    if target == "corr":
        expected, condition = converted, 1.0
        how = name.split("_")[0]
        if how in ("rm", "laloux"):
            control = _denoised_correlation(pp_kendall, n, how)
            library = np.asarray(corr(data, method=f"{how}_pp_kendall"), dtype=float)
            agree, _ = _agrees_to_precision(
                library, control, _normwise_condition(control)
            )
            _require(
                bool(np.all(agree)),
                f"the denoising {how} of sin(πτ̂/2) does not reproduce "
                f'corr(x, "{how}_pp_kendall"): {library.tolist()} against '
                f"{control.tolist()}",
            )
            expected = _denoised_correlation(converted, n, how)
            condition = _normwise_condition(expected)
        returned: dict[str, object] = {}

        def corr_call() -> None:
            returned["value"] = corr(data, method=name)

        assert not raised(corr_call, ValueError), f'corr refuses the method "{name}"'
        observed = np.asarray(returned["value"], dtype=float)
        agree, tolerance = _agrees_to_precision(observed, expected, condition)
        assert bool(np.all(agree)), (
            f'corr(x, "{name}"): {observed.round(12).tolist()}, where the reference '
            f"is {expected.round(12).tolist()}; largest relative difference "
            f"{float(np.max(np.abs(observed / expected - 1.0))):.3e} (tolerance "
            f"{float(np.min(tolerance)):.2e} and up)"
        )
        return

    if target == "cov":
        guard = cov(data, method="pp_kendall")
        require_variances(guard, 'cov(x, method="pp_kendall")')
        require_agreement(_as_correlation(guard), pp_kendall, 'cov(x, "pp_kendall")')

        def library_call() -> object:
            return cov(data, method=name)

    elif target == "mvt_normal":
        guard = mvt_normal.fit(data, sigma_method="pp_kendall").params["sigma"]
        require_variances(guard, 'mvt_normal.fit(x, sigma_method="pp_kendall")')
        require_agreement(
            _as_correlation(guard), pp_kendall, 'mvt_normal.fit(x, "pp_kendall")'
        )

        def library_call() -> object:
            return mvt_normal.fit(data, sigma_method=name).params["sigma"]

    else:
        guard = gaussian_copula.fit_copula(data, corr_method="pp_kendall")
        require_agreement(
            np.asarray(guard["copula"]["sigma"], dtype=float),
            pp_kendall,
            'gaussian_copula.fit_copula(u, corr_method="pp_kendall")',
        )

        def library_call() -> object:
            return gaussian_copula.fit_copula(data, corr_method=name)["copula"]["sigma"]

    returned = {}

    def call() -> None:
        returned["value"] = jax.block_until_ready(library_call())

    if raised(call, ValueError):
        return
    if target != "gaussian_copula":
        require_variances(returned["value"], f'{target} with "{name}"')
    observed = _as_correlation(returned["value"])
    agree, tolerance = _agrees_to_precision(observed, converted, 1.0)
    upper = np.triu_indices(d, 1)
    assert bool(np.all(agree)), (
        f'{target} with "{name}": correlations {observed[upper].round(10).tolist()}, '
        f"where 2·sin(πρ̂_S/6) is {converted[upper].round(10).tolist()} (ρ̂_S "
        f"{rho_s[upper].round(10).tolist()}); relative tolerance "
        f"{float(tolerance):.2e}"
    )


# ---------------------------------------------------------------------------
# More defects across the library
# ---------------------------------------------------------------------------


@known_defect("N-49")
@pytest.mark.heavy
def test_n_49_garch_scaled_fit_converged():
    """The GARCH(1, 1) fit of a series far from unit scale.

    N-49: ``GARCH.fit`` on a series times 1,000 reports converged True while its
    log-likelihood is 0.85 below the maximum. The Gaussian GARCH(1, 1) likelihood is
    equivariant under x → c·x: at (ω·c², α, β) every conditional variance and every
    squared residual is c² times that of x at (ω, α, β), so the log-likelihood of c·x
    there is that of x less n·log c, and the maximum on c·x is the maximum on x less
    n·log c, attained at the fit of x mapped. A fit that reports converged has reached
    the maximum, so the correct behaviour is that of row D-4a-22: not converged True
    with a log-likelihood more than 0.1 below the reference, the library's
    log-likelihood of c·x at the unscaled fit mapped. A fit that reaches the maximum
    and a fit that reports converged False both pass.

    The series is the status audit's: 4,000 values of GARCH(1, 1) with ω = 0.05,
    α = 0.08, β = 0.87, rolled by :func:`_garch11_path` from σ² = 1 over 4,500
    standard normals of NumPy's generator seeded 1, the first 500 dropped; its
    variance is 1.04. The unscaled default fit (ω 0.068586, α 0.086791, β 0.846828)
    is tied to a maximum computed without the library: :func:`_garch11_loglik` at
    its parameters is 8.1e-5 below that function's maximum (:func:`_garch11_maximum`
    on the unscaled series; on the series times 1,000 the same search stops 37.6
    below the unscaled maximum less n·log c, so the reference is mapped instead). The
    library's log-likelihood of c·x at the mapped point equals that of the unscaled
    fit less n·log c to a relative 1e-12 (here the two are equal).

    Today at c = 1,000 the fit ends at ω/c² 0.051784, α 0.080400, β 0.869639 with
    log-likelihood −33273.433283, 0.8485 below the reference −33272.584795, and
    reports converged True with ``grad_norm`` 1.6e-7, about 6,300 times below the
    criterion 1e-3. At c = 100 and 10,000 it ends 0.7829 and 0.8490 below, converged
    True with ``grad_norm`` 2.7e-6 and 1.6e-7; at c = 10, 1e-4 below. The series
    times 1,000 has variance 1.04e6, outside the range [0.1, 10,000) for which the
    library emits a ``DataScaleWarning``, which says that the likelihood may be
    poorly scaled and not that the fit failed; the test silences it, and the
    ``ConvergenceWarning`` that a fit reporting converged False would emit. Not a
    case: ``ARMA(1, 1)`` on a series times 10,000 reports converged True with σ̂
    0.85 % off the mapped fit, but only 0.041 below the reference. Tolerance 0.1, as
    in D-4a-22; today's fit ends 8.5 times further below.
    """
    scale = 1000.0
    z = np.random.default_rng(1).standard_normal(4500)
    x = _garch11_path(z, (0.05, 0.08, 0.87), first_variance=1.0)[500:]
    unscaled = jax.block_until_ready(
        GARCH(p=1, q=1, residual_dist=normal).fit(jnp.asarray(x))
    )
    point = [_first(value) for value in (unscaled.omega, unscaled.alpha, unscaled.beta)]
    _require_finite(np.array(point), "the unscaled fit")
    shortfall = _garch11_maximum(x, mean=False) - _garch11_loglik(
        np.array([0.0, *point]), x
    )
    _require(
        bool(np.isfinite(shortfall)) and shortfall <= 0.01,
        f"the unscaled fit is {shortfall:.3g} below SciPy's maximum",
    )
    mapped = GARCH(
        p=1,
        q=1,
        residual_dist=normal,
        omega=point[0] * scale**2,
        alpha=[point[1]],
        beta=[point[2]],
        residual_params={},
    )
    reference = float(mapped.loglikelihood(jnp.asarray(scale * x)))
    unscaled_loglik = float(unscaled.loglikelihood(jnp.asarray(x)))
    _require_finite(unscaled_loglik, "the unscaled fit's log-likelihood")
    equivariant = unscaled_loglik - len(x) * np.log(scale)
    _require(
        np.isfinite(reference) and abs(reference / equivariant - 1.0) <= 1e-12,
        f"the log-likelihood at the mapped fit is {reference!r}, not that of the "
        f"unscaled fit less n·log c, {equivariant!r}",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DataScaleWarning)
        warnings.simplefilter("ignore", ConvergenceWarning)
        fitted = jax.block_until_ready(
            GARCH(p=1, q=1, residual_dist=normal).fit(jnp.asarray(scale * x))
        )
        jax.effects_barrier()
    converged = bool(np.asarray(fitted.converged))
    observed = float(fitted.loglikelihood(jnp.asarray(scale * x)))
    # Written so that a non-finite log-likelihood with converged True fails.
    assert not converged or observed >= reference - 0.1, (
        f"GARCH(1, 1) fit of the series times {scale:g}: converged True (gradient "
        f"{float(np.asarray(fitted.grad_norm)):.2e}) with log-likelihood "
        f"{observed:.6f}, {reference - observed:.4f} below the reference "
        f"{reference:.6f}, the unscaled fit mapped"
    )


@known_defect("N-50")
@pytest.mark.heavy
@pytest.mark.parametrize("model", ["ARMA", "GARCH", "ArmaGarch"])
def test_n_50_fractional_model_order(model):
    """A time-series model built with a fractional order.

    N-50: the constructors of ``ARMA`` (and ``AR`` and ``MA``, built on it),
    ``GARCH`` (and the variance models built on its base class) and ``ArmaGarch``
    store the orders through ``int``, so a fractional order is truncated: p = 1.7
    builds a model of order 1, whose ``fit`` returns one autoregressive or one ARCH
    coefficient, with no warning. No model of order 1.7 exists, so the order is not a
    valid setting, and the library refuses such settings elsewhere in the same
    classes: ``fit`` raises ``TypeError`` for ``n_starts=1.5`` ("n_starts must be an
    integer") and ``ValueError`` for ``n_starts=0``. The correct behaviour is an
    error, at construction or at ``fit``; the test accepts any exception there.
    Control: the same construction and fit with order 1 return a finite
    log-likelihood. The series: 400 standard normal values from NumPy's generator
    seeded 0. The cases are the three constructors: ``ARMA(p=1.7, q=0)``,
    ``GARCH(p=1.7, q=1)`` and ``ArmaGarch((1.7, 0), GARCH, (1, 1))``; today each is
    built with order 1 and fitted as such. The same holds for ``AR``, ``MA``,
    ``GJR_GARCH``, ``EGARCH`` and a fractional variance order of ``ArmaGarch``
    (measured, not cases here).

    Not asserted: a negative order, which constructs and then fails at ``fit`` with
    an error that does not name the order ("Need at least one array to stack." for
    ``ARMA(p=-1)``; a ``TypeError`` about a negative broadcast shape for
    ``ARMA(q=-2)`` and ``GARCH(p=-1)``). That already raises, so no test can fail
    for it; where the error is raised and what it says is a matter for the
    interface of the models. Nor whether an integral float such as 2.0 is accepted.
    """
    y = jnp.asarray(np.random.default_rng(0).standard_normal(400))
    make: Callable[[float], object] = {
        "ARMA": lambda order: ARMA(p=order, q=0, residual_dist=normal),
        "GARCH": lambda order: GARCH(p=order, q=1, residual_dist=normal),
        "ArmaGarch": lambda order: ArmaGarch(
            (order, 0), GARCH, (1, 1), residual_dist=normal
        ),
    }[model]
    control = jax.block_until_ready(make(1).fit(y))
    _require_finite(
        float(control.loglikelihood(y)), f"the {model} fit of order 1's log-likelihood"
    )
    returned: dict[str, object] = {}

    def library_call() -> None:
        built = make(1.7)
        returned["model"] = built
        returned["fit"] = jax.block_until_ready(built.fit(y))

    refused = raised(library_call, Exception)
    today = ""
    if not refused:
        built, fitted = returned["model"], returned["fit"]
        shapes = {
            name: np.shape(np.asarray(value))
            for name, value in fitted.params.items()
            if name in ("phi", "theta", "alpha", "beta")
        }
        orders = {
            name: getattr(built, name)
            for name in ("p", "q", "mean_order", "var_order")
            if hasattr(built, name)
        }
        today = f"built with {orders} and fitted, coefficient shapes {shapes}"
    assert refused, (
        f"{model} with order 1.7: {today}, where a fractional order is not a valid "
        "setting and must raise"
    )


@known_defect("N-51")
@pytest.mark.parametrize("init", ["squared", "misspelt-name"])
def test_n_51_standard_errors_ignore_init(init):
    """Standard errors of a variance model on a series, for a named start.

    N-51: ``standard_errors(eps, init=...)`` and ``cov_matrix(eps, init=...)``, the
    methods that ``GARCH``, ``GARCH_M``, ``EGARCH``, ``TGARCH``, ``QGARCH``,
    ``GJR_GARCH`` and ``IGARCH`` share, pass "sample" on and turn every other name
    into "backcast" (``_garch_base.py:935-940``). ``init="squared"``, ``"zero"`` and
    a misspelt name all return the standard errors of the backcast start, where
    ``loglikelihood(eps, init=...)`` of the same model uses each start and raises
    ``ValueError`` for an unknown name. The correct value is the standard errors of
    the start named: the square roots of the diagonal of the inverse of minus the
    Hessian of the log-likelihood that ``loglikelihood(eps, init=...)`` computes. A
    name that is not a start must raise.

    The model: GARCH(1, 1), normal, at rugarch's estimates on the suite's reference
    record garch11_normal (rugarch 1.5.5, 2,000 values; ω 0.159702, α 0.105922,
    β 0.714833). rugarch's start (rec.init="all") is the library's "squared": guard,
    the library's log-likelihood on that start equals rugarch's reported
    −2691.907683 to relative 1e-10 (measured 3.7e-15).

    Case "squared": the reference is rugarch's standard errors stored with the record,
    ω 0.0509037, α 0.0227183, β 0.0698658. The exact Hessian (``jax.hessian``) of a
    log-likelihood written outside the library on that start reproduces them to
    relative 1.7e-8. Today: ω 0.0507476, α 0.0226931, β 0.0697053, relative −3.1e-3,
    −1.1e-3 and −2.3e-3, which are the values of ``init="backcast"`` to the last
    bit. Tolerance: relative 1e-5 with ``atol=0.0``, against the largest difference
    of 1.7e-8 between rugarch's numerical Hessian and the exact one; today's smallest
    error, α's, is 110 times the tolerance.

    Case "misspelt-name": control, ``standard_errors(eps, init="squared")`` returns
    finite values. Then ``init="sqaured"`` must raise, as ``loglikelihood`` of the
    same model does. Today it returns the values of the backcast start.

    Not asserted: "zero", which has no third-party value. At the same parameters the
    exact Hessian of the outside log-likelihood with σ²₁ = ω gives ω 0.0413967,
    α 0.0216350 and β 0.0575542, and the library returns the backcast values, ω's
    22.6 % too large. The other six classes, each fitted to the same series, return
    their backcast standard errors exactly for "squared", "zero" and "sqaured", and
    ``cov_matrix(eps, init="squared")`` equals the backcast matrix in all seven
    (measured, not cases). The "sample" start is used: its standard errors equal
    those of the outside exact Hessian to relative 7.3e-15.
    """
    record = GARCH_STANDALONE_REFERENCE["garch11_normal"]
    y = jnp.asarray(record["y"])
    names = ("omega", "alpha", "beta")
    model = GARCH(
        p=1,
        q=1,
        residual_dist=normal,
        omega=float(record["params"]["omega"][0]),
        alpha=[float(record["params"]["alpha"][0])],
        beta=[float(record["params"]["beta"][0])],
        residual_params={},
    )

    def standard_errors(name: str) -> np.ndarray:
        returned = jax.block_until_ready(model.standard_errors(y, init=name))
        return np.array([_first(returned[n]) for n in names])

    if init == "squared":
        loglik = float(model.loglikelihood(y, init="squared"))
        _require(
            np.isfinite(loglik)
            and abs(loglik / record["loglikelihood"] - 1.0) <= 1e-10,
            f"the log-likelihood on the squared start is {loglik!r}, not rugarch's "
            f"{record['loglikelihood']!r}",
        )
        reference = np.array([float(record["standard_errors"][n][0]) for n in names])
        _require_finite(reference, "rugarch's standard errors")
        np.testing.assert_allclose(
            standard_errors("squared"),
            reference,
            rtol=1e-5,
            atol=0.0,
            err_msg="GARCH(1, 1) standard_errors(eps, init='squared') of (ω, α, β) "
            "against rugarch's on that start",
        )
        return
    _require_finite(standard_errors("squared"), "the standard errors for 'squared'")
    assert raised(
        lambda: jax.block_until_ready(model.standard_errors(y, init="sqaured")),
        Exception,
    ), (
        "GARCH(1, 1) standard_errors(eps, init='sqaured') returned "
        f"{standard_errors('sqaured').tolist()}, where loglikelihood refuses the name"
    )


@known_defect("N-52")
@pytest.mark.parametrize(
    "model",
    [
        pytest.param("GJR_GARCH", marks=pytest.mark.heavy),
        pytest.param("EGARCH", marks=pytest.mark.heavy),
        pytest.param("TGARCH", marks=pytest.mark.heavy),
        pytest.param("QGARCH", marks=pytest.mark.heavy),
        pytest.param("GARCH_M", marks=pytest.mark.heavy),
        "GARCH",
        "IGARCH",
        "ArmaGarch",
    ],
)
def test_n_52_fit_init_and_backcast(model):
    """What ``init`` names in ``fit`` of the variance models, and ``backcast``.

    N-52: ``fit(init="sample")`` of GJR_GARCH, EGARCH, TGARCH, QGARCH and GARCH_M
    takes the pre-sample state of the variance recursion from the caller's ``init``
    as well as the optimiser's start ("The pre-sample state is keyed on the CALLER's
    chosen init mode", ``gjr_garch.py:468-471``; ``egarch.py:497``,
    ``tgarch.py:505``, ``qgarch.py:461``, ``garch_m.py:521``), while GARCH, IGARCH
    and ArmaGarch keep the backcast state for every start (the comment at
    ``_garch_base.py:1168-1171``). So after such a fit of the five the stored
    log-likelihood, ``loglikelihood()``, is that of the sample state and differs
    from ``loglikelihood(eps)``, whose default state is the backcast. The project
    decided on 19 December 2026 that ``init`` of ``fit`` names the optimiser's start
    only, and that a separate argument, ``backcast`` (arch's name), names the
    pre-sample variance, its default today's EWMA backcast.

    Two checks. Each of the eight classes' ``fit`` has an argument ``backcast``
    (none has today). And for the five, after ``fit(init="sample")`` the stored
    log-likelihood equals ``loglikelihood(eps)``, both at the default pre-sample
    state, in all but the last one or two digits of float64
    (:func:`_agrees_to_precision`, κ = 1: the two are the same sum over the same
    series and parameters; GARCH, IGARCH and ArmaGarch give them bit for bit
    today). The three keep only the first check, which costs no fit. The series is
    the suite's rugarch record ``garch11_normal`` (2,000 values), each model of
    order (1, 1) with normal innovations, ArmaGarch with an ARMA(0, 0) mean and a
    GARCH variance. Today the stored log-likelihood less ``loglikelihood(eps)`` is
    −1.2757e-2 (GJR_GARCH), +4.4731e-2 (EGARCH), −7.9585e-3 (TGARCH), −8.4586e-8
    (QGARCH) and −1.5596e-2 (GARCH_M), 4.4e3 to 2.3e9 times the tolerance; QGARCH's
    is the smallest because its fit from the sample start stops with α and β at the
    bound 5e-7 of the constraint map (row N-24's cause), so the two states differ
    only through that much persistence. Not asserted: that ``backcast`` sets the
    pre-sample variance, whose form (a name or a value) is not decided; and the
    ``init`` of ``loglikelihood`` and ``standard_errors``, row N-51's.
    """
    record = GARCH_STANDALONE_REFERENCE["garch11_normal"]
    y = jnp.asarray(record["y"])
    make = {
        "GJR_GARCH": lambda: GJR_GARCH(p=1, q=1, residual_dist=normal),
        "EGARCH": lambda: EGARCH(p=1, q=1, residual_dist=normal),
        "TGARCH": lambda: TGARCH(p=1, q=1, residual_dist=normal),
        "QGARCH": lambda: QGARCH(p=1, q=1, residual_dist=normal),
        "GARCH_M": lambda: GARCH_M(p=1, q=1, residual_dist=normal),
        "GARCH": lambda: GARCH(p=1, q=1, residual_dist=normal),
        "IGARCH": lambda: IGARCH(p=1, q=1, residual_dist=normal),
        "ArmaGarch": lambda: ArmaGarch((0, 0), GARCH, (1, 1), residual_dist=normal),
    }[model]
    instance = make()
    arguments = sorted(inspect.signature(type(instance).fit).parameters)
    has_backcast = "backcast" in arguments
    if model in ("GARCH", "IGARCH", "ArmaGarch"):
        assert has_backcast, (
            f"{model}.fit has no argument backcast; its arguments are {arguments}"
        )
        return
    # QGARCH's fit from the sample start stops at the bound and warns that it has
    # not converged; whether it converges is not what this row asserts.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fitted = jax.block_until_ready(instance.fit(y, init="sample"))
        jax.effects_barrier()
    stored = float(fitted.loglikelihood())
    recomputed = float(fitted.loglikelihood(y))
    agree, tolerance = _agrees_to_precision(stored, recomputed, 1.0)
    assert has_backcast and bool(agree), (
        f'{model}.fit(eps, init="sample"): stored log-likelihood {stored!r}, '
        f"loglikelihood(eps) {recomputed!r}, difference {stored - recomputed:+.4e} "
        f"(relative tolerance {float(tolerance):.2e}); fit has an argument "
        f"backcast: {has_backcast}"
    )


@known_defect("N-53")
@pytest.mark.parametrize(
    "family",
    [
        pytest.param("mvt_normal", id="mvt-normal"),
        pytest.param("mvt_student_t", id="mvt-student-t", marks=pytest.mark.heavy),
    ],
)
def test_n_53_pp_kendall_sigma_indefinite(family):
    """Σ of the normal and Student-t fits with the ``pp_kendall`` estimator.

    N-53: ``mvt_normal.fit(x, sigma_method="pp_kendall")`` and
    ``mvt_student_t.fit(x, cov_method="pp_kendall")`` take Σ from
    ``cov(x, method="pp_kendall")`` with no repair (``mvt_normal.py:177``; for the
    Student-t through the shared normal-mixture fit, ``_distributions.py:1584``, with
    Σ = ((ν − 2)/ν) times that matrix). The estimator applies sin(πτ̂/2) to each
    Kendall's τ̂, and the matrix that results need not be positive semi-definite;
    with few observations per variable it is indefinite. The fits return it as the
    covariance parameter, which must be positive definite. The GH and skewed-t fits
    repair the same matrix first (``prepare_sample_cov``, ``_normal_mixture.py:44``;
    smallest eigenvalue 1e-5 on the data below). Correct: a positive-definite Σ, a
    refusal, or a Σ of NaN; the test accepts each.

    Data: 300 observations of 25 independent standard normals from NumPy's generator
    seeded 0. Control: on all 300 the estimator's matrix is positive definite
    (smallest eigenvalue 0.535), and the fit returns a finite, positive-definite Σ.
    The case: the first 30 observations. Today Σ's smallest eigenvalue is −0.111 for
    ``mvt_normal`` and −0.108 for ``mvt_student_t`` (ν 89.86). Eigenvalues come from
    ``numpy.linalg.eigvalsh``, whose rounding here is about 1e-15; the test asks for a
    smallest eigenvalue above 0, with no tolerance, since today's is negative by 14
    orders of magnitude more than that rounding.

    Not asserted: ``logpdf`` of either fitted model is finite at all 30 observations,
    which is B1-1's defect (the density at a Σ that is not positive definite). The
    audit's case, 30 draws from a random 25-dimensional covariance (seed 99), gives
    −0.144 and −0.141. It is not used here because NumPy's ``multivariate_normal``
    goes through a singular value decomposition, whose signs may differ between
    LAPACK builds.
    """
    data = np.random.default_rng(0).standard_normal((300, 25))

    def fit(x: jax.Array) -> object:
        if family == "mvt_normal":
            return mvt_normal.fit(x, sigma_method="pp_kendall")
        return mvt_student_t.fit(x, cov_method="pp_kendall")

    control = np.asarray(jax.block_until_ready(fit(jnp.asarray(data))).params["sigma"])
    _require_finite(control, f"Σ of the {family} fit on 300 observations")
    _require(
        float(np.linalg.eigvalsh(control).min()) > 0.0,
        f"Σ of the {family} fit on 300 observations is not positive definite",
    )
    first_30 = jnp.asarray(data[:30])
    returned: dict[str, object] = {}

    def library_call() -> None:
        returned["fit"] = jax.block_until_ready(fit(first_30))

    if raised(library_call, Exception):
        return
    sigma = np.asarray(returned["fit"].params["sigma"])
    smallest = (
        float(np.linalg.eigvalsh(sigma).min())
        if np.all(np.isfinite(sigma))
        else float("nan")
    )
    accepted = bool(np.all(np.isnan(sigma))) or smallest > 0.0
    assert accepted, (
        f"{family} fit with pp_kendall on 30 observations of 25 variables: Σ has "
        f"smallest eigenvalue {smallest:.6g}, where a covariance must be positive "
        "definite"
    )


@known_defect("N-54")
@pytest.mark.float32
@pytest.mark.heavy
def test_n_54_student_t_fit_float32():
    """The multivariate Student-t fit in float32 on data with light tails.

    N-54: in float32, ``mvt_student_t.fit`` on data whose mean marginal excess
    kurtosis κ̄ is below 0.0708 returns ν = inf and a Σ of NaN, so ``logpdf`` is NaN
    at every observation. The start (``mvt_student_t.py:180-185``) is
    ν₀ = 4 + 6/max(κ̄, 0.06), clipped to [2.5, 100], and the optimiser's variable is
    log(expm1(ν₀)), which is inf in float32 once ν₀ exceeds 88.72, the logarithm of
    the largest float32 (3.4e38); κ̄ < 0.0708 is that condition. Measured with only
    the data changed: on 120 draws of 3 standard normals from NumPy's generator,
    seeds 0, 1 and 3 have κ̄ = 0.206, 0.383 and 0.196 (starts 33.1, 19.7 and 34.6)
    and fit to finite values in float32; seed 2 has κ̄ = −0.326 (start 100) and
    gives ν = inf. The correct result is finite: on the same values float64 gives
    ν = 109.55, a finite Σ and a summed logpdf of −515.6215, and nothing in a
    three-dimensional fit of 120 observations needs more than float32 holds.

    Control: seed 0 fits in float32 to a finite ν (41.88), Σ and logpdf. Guard: the
    case's κ̄ by ``scipy.stats.kurtosis`` (Fisher's, biased) is at most 0.06, so its
    start is 100, eleven above the edge at 88.72. The case: seed 2; today ν is inf,
    Σ NaN in all 9 entries and logpdf NaN at 120 of 120 observations. The test asks
    for finite values, with no tolerance. Not asserted: how close the float32 fit
    comes to the float64 one. The audit's case, 120 draws from JAX's generator
    (κ̄ = −0.009), gives the same.
    """

    def fit(seed: int) -> tuple[np.ndarray, np.ndarray]:
        x = jnp.asarray(
            np.random.default_rng(seed).standard_normal((120, 3)), dtype=jnp.float32
        )
        fitted = jax.block_until_ready(mvt_student_t.fit(x))
        parameters = np.concatenate(
            [
                np.ravel(np.asarray(fitted.params["nu"])),
                np.ravel(np.asarray(fitted.params["sigma"])),
            ]
        )
        return parameters, np.asarray(fitted.logpdf(x))

    control_parameters, control_logpdf = fit(0)
    _require_finite(control_parameters, "ν and Σ of the float32 fit of seed 0")
    _require_finite(control_logpdf, "logpdf of the float32 fit of seed 0")
    kurtosis = float(
        np.mean(
            scipy.stats.kurtosis(
                np.random.default_rng(2).standard_normal((120, 3)),
                axis=0,
                fisher=True,
                bias=True,
            )
        )
    )
    _require(
        kurtosis <= 0.06,
        f"the mean excess kurtosis of seed 2 is {kurtosis:.4f}, above 0.06",
    )
    parameters, logpdf = fit(2)
    finite = bool(np.all(np.isfinite(parameters)) and np.all(np.isfinite(logpdf)))
    assert finite, (
        f"mvt_student_t.fit in float32 on 120 x 3 standard normals (seed 2): ν "
        f"{parameters[0]!r}, Σ NaN in {int(np.isnan(parameters[1:]).sum())} of 9 "
        f"entries, logpdf NaN at {int(np.isnan(logpdf).sum())} of {logpdf.size}, "
        "where float64 gives ν = 109.55 and a finite logpdf"
    )


@known_defect("N-55")
@pytest.mark.parametrize(
    ("theta", "q", "corner_bound"),
    [
        pytest.param(1.001, 0.01, 0, id="float64-theta-1.001"),
        pytest.param(
            1.05, 0.002, 1, id="float32-theta-1.05", marks=pytest.mark.float32
        ),
    ],
)
def test_n_55_gumbel_sampler_upper_corner(theta, q, corner_bound):
    """The joint upper tail of Gumbel copula draws near independence.

    N-55: ``gumbel_copula.copula_rvs`` draws the frailty V, a positive stable
    variable with α = 1/θ, as V = (a/W)^((1 − α)/α) with
    a = sin((1 − α)Θ)·[sin(αΘ)^α / sin Θ]^(1/(1 − α)) (``_archimedean.py:548-578``).
    Near independence 1/(1 − α) is large (1001 at θ = 1.001), and the bracket
    raised to it overflows to inf although V, the two powers combined, is
    moderate. A frailty of inf makes E/V = 0, so every coordinate of the row is
    ψ(0) = 1, clipped to 1 − 1e-7. Measured under the same keys, the rows at that
    corner are exactly the rows whose frailty is inf: 173 of 200,000 at θ = 1.001 in
    float64, and 137 at θ = 1.05 and 1,525 at θ = 1.01 in float32. Correct: draws
    from the Gumbel copula, whose joint upper tail has probability
    P = 1 − 2(1 − q) + C(1 − q, 1 − q) with
    C(u, v) = exp(−((−log u)^θ + (−log v)^θ)^(1/θ)), evaluated here in NumPy.

    The first statistic: the number of 200,000 rows (key 0, two dimensions) with
    both coordinates above 1 − q, against n·P; the bound is n·P + 4·sqrt(n·P), four
    standard errors of the Poisson count. Each case's q gives an expected count
    above 20, so that four standard errors mean what they say, and leaves today's
    excess beyond the bound: θ = 1.001 in float64 at q = 0.01 (n·P = 22.73, bound
    41.80; today 199) and θ = 1.05 in float32 at q = 0.002 (n·P = 26.70, bound 47.37;
    today 140). The case has an upper bound only; a correct sampler exceeds it with
    probability 1.87e-4 at θ = 1.001 and 1.30e-4 at θ = 1.05 (exact binomial tails
    with n = 200,000 and the test's P, ``scipy.stats.binom``), 5.9 and 4.1 times the
    normal law's 3.17e-5, since the count is skewed. At q = 0.01 the float32 count,
    197 for an expected 147.97, would exceed the bound, 196.63, by less than one
    row. Control, with the same key,
    q and precision at θ = 2: the count lies within four standard errors on either
    side (1,134 against 1,177.4 in float64; 210 against 234.5 in float32), which a
    correct sampler leaves with probability 4.12e-5 above and 2.26e-5 below in
    float64 (n·P = 1,177.44), 6.24e-5 above and 1.51e-5 below in float32
    (n·P = 234.55).

    The second statistic: the number of rows whose every coordinate is at a clip
    value or beyond (at most 1e-7 or at least 1 − 1e-7, both in the draws'
    precision), against a bound given with each case, 0 rows in float64 and 1 in
    float32. Today it is 173 and 137, all at the upper corner. Under the copula the
    number expected is 2.8e-5 in float64 (both coordinates within 1e-7 of 0 or of 1,
    four corners) and 0.0020 in float32, where values from 1 − 1.49e-7 up are
    rounded to the clip 0.99999988 (0.0024 if the float32 exponential rounds one
    spacing further), so that no row at all would fail a correct float32 sampler
    with probability up to 0.0024. Each bound is the smallest count that a correct
    sampler exceeds with probability below the tail the first statistic accepts in
    the same case: one row or more has probability at most 2.8e-5 in float64, and
    two rows or more at most 2.9e-6 in float32 at an expected count of 0.0024 (exact
    binomial tails, ``scipy.stats.binom``). It catches a repair that moves the
    overflowed rows to the lower corner, which the first statistic, counting the
    upper tail only, accepts: those rows stay at a clip value, 173 against the bound
    of 0 in float64 and 137 against 1 in float32. At θ = 2 it is 0 today (0.012 and
    0.021 expected); it is not required there, since a correct sampler has such a
    row at θ = 2 with probability up to 2.1 %. What the test cannot tell apart: an
    excess in the tail of less than four standard errors, about 19 and 21 rows here
    (float64 at θ = 1.01, with 1 to 3 rows at the corner, is not a case for that
    reason), and a repair that draws the overflowed rows from another law spread
    over the square, independent uniforms for one, which near θ = 1 neither
    statistic tells from the copula.
    """
    n = 200_000

    def tail_count(value: float) -> tuple[int, float, int]:
        t = -np.log1p(-q)
        probability = (
            1.0 - 2.0 * (1.0 - q) + np.exp(-((2.0 * t**value) ** (1.0 / value)))
        )
        draws = np.asarray(
            jax.block_until_ready(
                gumbel_copula.copula_rvs(
                    size=n,
                    params={"copula": {"theta": jnp.asarray(value)}},
                    key=jax.random.PRNGKey(0),
                    dim=2,
                )
            )
        )
        low = np.asarray(1e-7, dtype=draws.dtype)
        high = np.asarray(1.0 - 1e-7, dtype=draws.dtype)
        at_clip = np.all((draws <= low) | (draws >= high), axis=1)
        return (
            int(np.sum(np.all(draws > 1.0 - q, axis=1))),
            n * probability,
            int(np.sum(at_clip)),
        )

    control, control_expected, _ = tail_count(2.0)
    _require_finite(control_expected, "n·P at θ = 2")
    _require(
        abs(control - control_expected) <= 4.0 * np.sqrt(control_expected),
        f"at θ = 2 the tail holds {control} rows against {control_expected:.1f}",
    )
    count, expected, corner = tail_count(theta)
    _require_finite(expected, f"n·P at θ = {theta}")
    bound = expected + 4.0 * np.sqrt(expected)
    assert count <= bound and corner <= corner_bound, (
        f"Gumbel copula draws at θ = {theta}: {count} of {n} rows have both "
        f"coordinates above 1 − {q}, where the copula gives {expected:.2f} (four "
        f"standard errors: {bound:.2f}), and {corner} rows have every coordinate at "
        f"a clip value, where the bound is {corner_bound} (the copula gives fewer "
        "than 0.003)"
    )


def _clayton_log_density(theta: jax.Array, uv: np.ndarray) -> jax.Array:
    """Return the summed bivariate Clayton log-density, written without the library.

    With a = ln u and b = ln v,
    log c = log1p(θ) − (1 + θ)(a + b) − (2 + 1/θ)·log1p(expm1(−θa) + expm1(−θb)),
    the closed form with u^−θ − 1 taken as expm1(−θa), so that the logarithm keeps
    its accuracy as θ → 0. Written in ``jax.numpy`` to be differentiated in θ by
    ``jax.grad``.

    Parameters
    ----------
    theta : jax.Array
        θ > 0.
    uv : numpy.ndarray
        The points, shape (n, 2), in (0, 1)².

    Returns
    -------
    jax.Array
        The sum of log c over the points.
    """
    a, b = jnp.log(jnp.asarray(uv[:, 0])), jnp.log(jnp.asarray(uv[:, 1]))
    return jnp.sum(
        jnp.log1p(theta)
        - (1.0 + theta) * (a + b)
        - (2.0 + 1.0 / theta) * jnp.log1p(jnp.expm1(-theta * a) + jnp.expm1(-theta * b))
    )


@known_defect("N-56")
@pytest.mark.parametrize(
    "theta",
    [pytest.param(1e-8, id="theta-1e-8"), pytest.param(1e-10, id="theta-1e-10")],
)
def test_n_56_clayton_density_gradient_independence(theta):
    """The derivative in θ of the Clayton log-density near independence.

    N-56: ``clayton_copula.copula_logpdf`` computes S = Σ uᵢ^−θ − (d − 1) by a
    subtraction and multiplies log S by 1/θ + d (``_archimedean.py:395-401``). As θ
    tends to 0, S tends to 1 and log S, of the size of θ, keeps only the absolute
    accuracy of the subtraction, so the value carries an error of about 1e-16/θ and
    its derivative in θ, made of terms of size log S/θ², is lost to rounding: on the
    data below the library's gradient is right to 3.7e-8 at θ = 1e-5, 8.9e-5 low at
    1e-6, 7.3 % low at 1e-7, 18.8 % low at 1e-8 and 48,000 times too large at
    1e-10. Correct: the derivative of the summed log-density. Expanded in θ,
    log c(u, v) = θ(1 + ln u)(1 + ln v) + O(θ²), so as θ → 0 the derivative tends to
    Σ (1 + ln u)(1 + ln v), 3.236060 on the data below, computed in NumPy.

    Data: 50 points uniform on [0.01, 0.99]² from NumPy's generator seeded 0. Guard:
    :func:`_clayton_log_density`, the same law written with ``log1p`` and
    ``expm1``, differentiated by ``jax.grad`` at θ = 1e-6, lies within relative 1e-4
    of the limit (measured: 5.53e-5 below it, relative 1.71e-5, and 5.36e-6 below
    at θ = 1e-7, so the slope of the derivative is about −55). At θ ≤ 1e-8 the
    derivative is therefore within 5.6e-7 of the limit, which is the reference (the
    same function evaluated at 1e-8 is 2.2e-6 below the limit, its own rounding).
    Tolerance: relative 1e-5 with ``atol=0.0``, 3.2e-5 of the limit, 57 times that
    distance; today the library gives 2.628545 at θ = 1e-8 and 155,625.9
    at θ = 1e-10. The error has the size and the sign of rounding: on the audit's 50
    points, from JAX's generator, it was 17.12 against 5.78 at θ = 1e-8.

    Not asserted: the value itself, whose error at θ = 1e-8 (summed value 3.84e-8
    where the law gives 3.24e-8) is 6e-9, far below what a log-likelihood resolves.
    """
    uv = np.random.default_rng(0).uniform(0.01, 0.99, size=(50, 2))
    limit = float(np.sum((1.0 + np.log(uv[:, 0])) * (1.0 + np.log(uv[:, 1]))))
    _require_finite(limit, "the derivative's limit at θ = 0")
    near = float(jax.grad(_clayton_log_density)(jnp.asarray(1e-6), uv))
    _require(
        np.isfinite(near) and abs(near / limit - 1.0) <= 1e-4,
        f"the outside derivative at θ = 1e-6 is {near!r}, not within 1e-4 of the "
        f"limit {limit!r}",
    )

    def summed(value: jax.Array) -> jax.Array:
        return jnp.sum(
            clayton_copula.copula_logpdf(
                jnp.asarray(uv), params={"copula": {"theta": value}}
            )
        )

    observed = float(jax.grad(summed)(jnp.asarray(theta)))
    np.testing.assert_allclose(
        observed,
        limit,
        rtol=1e-5,
        atol=0.0,
        err_msg=f"d/dθ of the summed Clayton log-density of 50 points at θ = {theta}",
    )


@known_defect("N-57")
@pytest.mark.heavy
def test_n_57_student_t_copula_single_observation():
    """The Student-t copula fit on a single observation.

    N-57: ``student_t_copula.fit_copula`` (default method ``fc_mle``) takes Σ from
    Kendall's τ, which one observation does not define (no pair of observations, so
    0/0), and Σ is NaN in every entry, as the Gaussian copula's fit returns it. ν is
    then fitted with Σ held, from the moment start ``mom_nu_student_t``
    (``_mom_init.py:216-239``): every comparison in its bisection is false on NaN,
    so the bracket [2.5, 200] never moves and the start is its midpoint, 101.25.
    Every value of the objective is NaN, so the solver keeps its start unprojected
    (the mechanism of row D-4a-5c), and the fit returns ν = 101.250001, above the
    solver's own bound softplus(10) + 1e-6 = 10.0000464, beside a Σ of NaN. A finite
    ν that the data did not produce is wrong under the name of an estimate. Correct:
    ν NaN, as Σ is, or a refusal of the call; the test accepts both. Exact, so no
    tolerance.

    Data: one point uniform on [0.1, 0.9]³ from NumPy's generator seeded 0. Control:
    the same fit on 200 draws of a three-variate normal law with every correlation
    0.5 (seeded 1, ranks over n + 1) returns a finite ν and Σ, so a refusal here is
    not a fit that refuses everything. Not asserted: 500 such draws with one value
    set to NaN take the same path (Σ NaN in 9 of 9 entries, ν 101.250001), but a fit
    could also leave out the incomplete row, so that case has more than one correct
    answer.
    """
    rng = np.random.default_rng(1)
    shape = np.full((3, 3), 0.5) + 0.5 * np.eye(3)
    draws = rng.standard_normal((200, 3)) @ np.linalg.cholesky(shape).T
    control = jax.block_until_ready(
        student_t_copula.fit_copula(
            jnp.asarray(scipy.stats.rankdata(draws, axis=0) / 201.0)
        )["copula"]
    )
    _require_finite(np.asarray(control["nu"]), "ν of the control fit")
    _require_finite(np.asarray(control["sigma"]), "Σ of the control fit")

    point = jnp.asarray(np.random.default_rng(0).uniform(0.1, 0.9, size=(1, 3)))
    returned = {}

    def library_call() -> None:
        returned["fit"] = jax.block_until_ready(student_t_copula.fit_copula(point))

    if raised(library_call, Exception):
        return
    fitted = returned["fit"]["copula"]
    nu = float(np.asarray(fitted["nu"]))
    sigma = np.asarray(fitted["sigma"])
    assert np.isnan(nu), (
        f"student_t_copula.fit_copula on one observation: ν {nu!r} beside a Σ with "
        f"{int(np.isnan(sigma).sum())} of {sigma.size} entries NaN"
    )


def _nelder_mead_maximum(
    loglik: Callable[[np.ndarray], float], starts: list[list[float]]
) -> float:
    """Return the largest log-likelihood that Nelder-Mead reaches from several starts.

    SciPy's Nelder-Mead, ``xatol`` and ``fatol`` 1e-10, minimises the negated
    log-likelihood from each start; a run that does not report success raises
    ``RuntimeError`` through :func:`_require`.

    Parameters
    ----------
    loglik : callable
        Maps a parameter vector to a log-likelihood, ``-inf`` outside the parameter
        space.
    starts : list of list of float
        The starting points.

    Returns
    -------
    float
        The largest of the maximums found.
    """
    best = -np.inf
    for start in starts:
        result = scipy.optimize.minimize(
            lambda p: -loglik(p),
            x0=np.asarray(start, dtype=float),
            method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 20000},
        )
        _require(bool(result.success), f"the outside maximisation: {result.message}")
        best = max(best, -float(result.fun))
    return best


@known_defect("N-58")
@pytest.mark.heavy
def test_n_58_gamma_fit_far_outlier():
    """The gamma fit on a sample with one far outlier, against the maximum.

    N-58: ``gamma.fit`` (maximum likelihood by ``projected_gradient``, ``lr=0.1``,
    ``maxiter=100``, from the method-of-moments start of ``gamma.py:159-166``) stops
    far below the maximum of the likelihood when one value lies far out, with no
    warning. The outlier sets the start: the sample mean and variance, which it
    dominates, give shape 0.0013194 and rate 0.00011494, where the maximum is at shape
    0.30886 and rate 0.026907. Correct: the maximum likelihood estimate, its
    log-likelihood within 0.01 of the maximum. The maximum: SciPy's
    ``scipy.stats.gamma.fit`` with ``floc=0``, polished by Nelder-Mead from that
    estimate and from the library's fit (:func:`_nelder_mead_maximum`), and at least
    the log-likelihood of SciPy's estimate. Every log-likelihood here is SciPy's, and
    the library's log-density is tied to SciPy's at the law the sample was drawn from
    first (relative 1e-10).

    The sample: 999 draws of the gamma law with shape 3 and rate 2 (NumPy's generator
    seeded 4, ``gamma(3, 0.5)``) and the value 1e4. Today the fit ends at shape 0.61589
    and rate 0.055438, 234.198 below the maximum −2641.762253. With ``maxiter=1000`` it
    reaches the maximum (to 1e-9), while the fit of the data divided by their standard
    deviation, mapped back, ends 156.5 below: the cause is the step budget, as in rows
    D-4b-9a to D-4b-9c, N-31, N-33 and N-34, and not the scale of row D-4a-10a, where
    more steps do not help (on 1,000 draws of the same law times 100 the fit ends
    0.0761 below the maximum with 100 steps and with 1,000) and the standardised fit
    does. The Student-t fit on such a sample is the second case of row D-4b-10.
    Tolerance 0.01: 1,000 steps reach the maximum to 1e-9, and today's fit ends 23,000
    times further away.
    """
    rng = np.random.default_rng(4)
    x = np.concatenate([rng.gamma(3.0, 0.5, 999), [1e4]])

    def loglik(p: np.ndarray) -> float:
        shape, rate = p
        if shape <= 0.0 or rate <= 0.0:
            return -np.inf
        return float(np.sum(scipy.stats.gamma.logpdf(x, shape, scale=1.0 / rate)))

    library = np.asarray(
        gamma.logpdf(jnp.asarray(x), params={"alpha": 3.0, "beta": 2.0}), dtype=float
    ).ravel()
    _require(
        bool(
            np.allclose(
                library,
                scipy.stats.gamma.logpdf(x, 3.0, scale=0.5),
                rtol=1e-10,
                atol=0.0,
            )
        ),
        "the library's log-density against scipy.stats.gamma at the truth",
    )
    shape_hat, _, scale_hat = scipy.stats.gamma.fit(x, floc=0)
    outside = [float(shape_hat), 1.0 / float(scale_hat)]
    fitted = gamma.fit(jnp.asarray(x)).params
    estimate = [float(fitted["alpha"]), float(fitted["beta"])]
    maximum = _nelder_mead_maximum(loglik, [outside, estimate])
    _require(
        np.isfinite(maximum) and maximum >= loglik(np.asarray(outside)),
        f"the outside maximum {maximum!r} is below SciPy's estimate's "
        f"{loglik(np.asarray(outside))!r}",
    )
    observed = loglik(np.asarray(estimate))
    assert observed >= maximum - 0.01, (
        f"gamma.fit on 999 draws and the value 1e4: shape and rate {estimate}, "
        f"log-likelihood {observed!r}, {observed - maximum:+.6f} from the maximum "
        f"{maximum!r}"
    )


@known_defect("N-59")
@pytest.mark.heavy
def test_n_59_ig_fit_far_outlier():
    """The inverse gamma fit on a sample with one far outlier, against the maximum.

    N-59: ``ig.fit`` (maximum likelihood by ``projected_gradient``, ``lr=0.1``,
    ``maxiter=100``, from the method-of-moments start α = 2 + mean²/variance,
    β = mean·(α − 1) of ``ig.py:171-172``) stops far below the maximum of the
    likelihood when one value lies far out, with no warning. The outlier sets the
    start, α 2.0011 and β 10.697, where the maximum is at α 3.6253 and β 1.8316.
    Correct: the maximum likelihood estimate, its log-likelihood within 0.01 of the
    maximum. The maximum: SciPy's ``scipy.stats.invgamma.fit`` with ``floc=0``
    (shape α, scale β), polished by Nelder-Mead from that estimate and from the
    library's fit (:func:`_nelder_mead_maximum`), and at least the log-likelihood of
    SciPy's estimate. Every log-likelihood here is SciPy's, and the library's
    log-density is tied to SciPy's at the law the sample was drawn from first
    (relative 1e-10).

    The sample: 999 draws of the inverse gamma law with α 4 and β 2, as 1/G with G of
    the gamma law with shape 4 and rate 2 (NumPy's generator seeded 4,
    ``1 / gamma(4, 0.5)``), and the value 1e4. Today the fit ends at α 7.4353 and
    β 3.7541, 178.584 below the maximum −282.175589. With ``maxiter=1000`` it ends
    0.000354 below, while the fit of the data divided by their standard deviation
    returns its start, which mapped back is 14,532 below: the cause is the step budget,
    as in row N-58, and not the scale of row N-9, where more steps do not help (on
    1,000 draws of the same law times 0.01 the fit ends 0.6513 below the maximum with
    100 steps and with 1,000). Tolerance 0.01: 28 times the distance 1,000 steps leave,
    and today's fit ends 17,800 times further away.
    """
    rng = np.random.default_rng(4)
    x = np.concatenate([1.0 / rng.gamma(4.0, 0.5, 999), [1e4]])

    def loglik(p: np.ndarray) -> float:
        alpha, beta = p
        if alpha <= 0.0 or beta <= 0.0:
            return -np.inf
        return float(np.sum(scipy.stats.invgamma.logpdf(x, alpha, scale=beta)))

    library = np.asarray(
        ig.logpdf(jnp.asarray(x), params={"alpha": 4.0, "beta": 2.0}), dtype=float
    ).ravel()
    _require(
        bool(
            np.allclose(
                library,
                scipy.stats.invgamma.logpdf(x, 4.0, scale=2.0),
                rtol=1e-10,
                atol=0.0,
            )
        ),
        "the library's log-density against scipy.stats.invgamma at the truth",
    )
    alpha_hat, _, beta_hat = scipy.stats.invgamma.fit(x, floc=0)
    outside = [float(alpha_hat), float(beta_hat)]
    fitted = ig.fit(jnp.asarray(x)).params
    estimate = [float(fitted["alpha"]), float(fitted["beta"])]
    maximum = _nelder_mead_maximum(loglik, [outside, estimate])
    _require(
        np.isfinite(maximum) and maximum >= loglik(np.asarray(outside)),
        f"the outside maximum {maximum!r} is below SciPy's estimate's "
        f"{loglik(np.asarray(outside))!r}",
    )
    observed = loglik(np.asarray(estimate))
    assert observed >= maximum - 0.01, (
        f"ig.fit on 999 draws and the value 1e4: α and β {estimate}, log-likelihood "
        f"{observed!r}, {observed - maximum:+.6f} from the maximum {maximum!r}"
    )


@known_defect("N-60")
@pytest.mark.parametrize(
    "zeta, alpha, kappa",
    [
        pytest.param(0.0, 1.0, -0.5, id="kappa-minus-0.5"),
        pytest.param(1.0, 2.0, 0.3, id="kappa-0.3"),
    ],
)
def test_n_60_asym_gen_normal_stats_mode(zeta, alpha, kappa):
    """The mode that the asymmetric generalised normal's ``stats`` returns.

    N-60: ``asym_gen_normal.stats()["mode"]`` is ζ (``asym_gen_normal.py:199``), the
    median, for every κ. Correct: the mode. With z = (x − ζ)/α and
    y = −log(1 − κz)/κ, the library's density (``asym_gen_normal.py:115-138``) is
    φ(y)/(α − κ(x − ζ)), and α − κ(x − ζ) = α·exp(−κy), so
    log f = −y²/2 + κy − log(α√(2π)). On the support y increases with x, so f is
    largest where y = κ, and the mode is ζ + α(1 − exp(−κ²))/κ (ζ at κ = 0).

    Guard: that density written in NumPy equals the library's ``logpdf`` at five
    points around the mode (relative 1e-12), and a bounded search of it (SciPy's
    ``minimize_scalar``, ``xatol`` 1e-12) puts its maximum within relative 1e-6 of
    the closed form (measured: 1.4e-8 and 3.0e-8). Today ``stats`` gives 0 where the
    mode is −0.442398 at (ζ, α, κ) = (0, 1, −0.5), and 1 where it is 1.573792 at
    (1, 2, 0.3). Tolerance: relative 1e-12 with ``atol=0.0``, the rounding of a
    closed form.
    """
    params = {"zeta": zeta, "alpha": alpha, "kappa": kappa}
    expected = zeta + alpha * (1.0 - np.exp(-(kappa**2))) / kappa

    def outside(x: float | np.ndarray) -> np.ndarray:
        y = -np.log1p(-kappa * (x - zeta) / alpha) / kappa
        return scipy.stats.norm.logpdf(y) - np.log(alpha - kappa * (x - zeta))

    points = expected + alpha * np.linspace(-0.4, 0.4, 5)
    library = np.asarray(
        asym_gen_normal.logpdf(jnp.asarray(points), params=params), dtype=float
    ).ravel()
    _require(
        bool(np.allclose(library, outside(points), rtol=1e-12, atol=0.0)),
        "the library's log-density against the density written in NumPy",
    )
    edge = zeta + alpha / kappa
    if kappa < 0.0:
        bounds = (edge + 1e-9 * alpha, zeta + 10.0 * alpha)
    else:
        bounds = (zeta - 10.0 * alpha, edge - 1e-9 * alpha)
    search = scipy.optimize.minimize_scalar(
        lambda x: -float(outside(x)),
        bounds=bounds,
        method="bounded",
        options={"xatol": 1e-12},
    )
    _require(
        bool(search.success) and abs(search.x / expected - 1.0) <= 1e-6,
        f"the bounded search puts the maximum at {search.x!r}, not within 1e-6 of "
        f"the closed form {expected!r}",
    )
    mode = float(asym_gen_normal.stats(params=params)["mode"])
    np.testing.assert_allclose(
        mode,
        expected,
        rtol=1e-12,
        atol=0.0,
        err_msg=f"asym_gen_normal.stats()['mode'] at {zeta}, {alpha}, {kappa}",
    )


@known_defect("N-61")
@pytest.mark.parametrize(
    "x, rtol",
    [
        pytest.param(1e-12, 1e-10, id="float64-x-1e-12"),
        pytest.param(1e-8, 1e-6, id="float32-x-1e-8", marks=pytest.mark.float32),
    ],
)
def test_n_61_exponential_cdf_near_zero(x, rtol):
    """The exponential distribution function near 0.

    N-61: ``exponential.cdf`` is 1 − exp(−λx) (``exponential.py:110``). exp(−λx)
    rounds to a number below 1 whose distance from 1 is a multiple of 2⁻⁵³ in float64
    (of 2⁻²⁴ in float32), so for small λx the difference keeps only the absolute
    accuracy of that rounding. Correct: the value to the relative accuracy of the
    precision, as −expm1(−λx) gives it (the quantile already uses ``log1p``,
    ``exponential.py:128``); the reference is NumPy's −expm1 in float64 at the value
    of x the precision holds.

    Today, at λ = 1: cdf(1e-12) is 9.999778782799e-13 in float64 against
    9.999999999995e-13, relative 2.2e-5 (1e-12 lies 0.2 of a step of 2⁻⁵³ from the
    nearest multiple, so every rounding of exp leaves at least that error), and
    cdf(1e-8) is 0 in float32 against 1e-8 (exp(−1e-8) rounds to 1), so ``logcdf``,
    which is the logarithm of ``cdf`` (``_distributions.py:590-604``), is −inf where
    it is −18.42. In float32 the error is still 19 % at x = 1e-7, 1.3 % at 1e-6 and
    2.2e-4 at 1e-4. Tolerance: relative 1e-10 in float64 and 1e-6 in float32, with
    ``atol=0.0``: far above the rounding of −expm1 and far below today's errors. Not
    asserted: ``logcdf``, which follows ``cdf``.
    """
    point = jnp.asarray([x])
    exact = -np.expm1(-float(np.asarray(point)[0]))
    _require_finite(exact, "−expm1(−x)")
    observed = float(np.asarray(exponential.cdf(point, params={"lamb": 1.0}))[0])
    np.testing.assert_allclose(
        observed,
        exact,
        rtol=rtol,
        atol=0.0,
        err_msg=f"exponential.cdf at x = {x} with λ = 1 ({point.dtype})",
    )


@known_defect("N-62")
@pytest.mark.float32
@pytest.mark.parametrize(
    "name, beta",
    [
        pytest.param("kurtosis", 0.14, id="kurtosis-beta-0.14"),
        pytest.param("kurtosis", 0.1, id="kurtosis-beta-0.1"),
        pytest.param("variance", 0.08, id="variance-beta-0.08"),
    ],
)
def test_n_62_gen_normal_stats_float32(name, beta):
    """The variance and kurtosis of the generalised normal law in float32.

    N-62: ``gen_normal.stats`` forms the variance α²Γ(3/β)/Γ(1/β) and the excess
    kurtosis Γ(5/β)Γ(1/β)/Γ(3/β)² − 3 from the gamma functions themselves
    (``gen_normal.py:201-207``). In float32 Γ overflows above an argument of about
    35, so for small β the ratios become inf/inf or inf. The density is proportional
    to exp(−|x/α|^β), so every moment exists (E|X|^k = α^k·Γ((k + 1)/β)/Γ(1/β)), and
    at the three cases here the values lie inside the float32 range. Correct: the
    variance and kurtosis of the law, from SciPy's ``scipy.stats.gennorm`` in
    float64 at α = 1, which a guard ties to the closed forms computed with
    ``scipy.special.gammaln`` (relative 1e-10).

    Today, in float32: the kurtosis is +inf at β = 0.14 where it is 44,204.517, the
    value the library returns for a moment that does not exist (the inverse gamma's
    mean and variance, ``ig.py:141-147``); NaN at β = 0.1, the lower bound of β in
    the fits (``gen_normal.py:306-311``), where it is 2,823,513.05; and the variance
    is +inf at β = 0.08 where it is 1.6480e34. In float64 all three agree with SciPy
    to 1e-13. Tolerance: relative 1e-3 with ``atol=0.0``; a float32 computation by
    differences of ``gammaln`` near 150 carries a relative error near 1e-5.
    """
    params = {"mu": 0.0, "alpha": 1.0, "beta": beta}
    reference = float(scipy.stats.gennorm(beta).stats(moments=name[0]))
    log_gamma = scipy.special.gammaln
    if name == "kurtosis":
        closed = (
            np.exp(
                log_gamma(5.0 / beta)
                + log_gamma(1.0 / beta)
                - 2.0 * log_gamma(3.0 / beta)
            )
            - 3.0
        )
    else:
        closed = np.exp(log_gamma(3.0 / beta) - log_gamma(1.0 / beta))
    _require(
        np.isfinite(reference) and abs(closed / reference - 1.0) <= 1e-10,
        f"SciPy's {name} {reference!r} against the closed form {closed!r}",
    )
    observed = float(gen_normal.stats(params=params)[name])
    np.testing.assert_allclose(
        observed,
        reference,
        rtol=1e-3,
        atol=0.0,
        err_msg=f"gen_normal.stats()['{name}'] at β = {beta} in float32",
    )


@known_defect("N-63")
@pytest.mark.parametrize(
    "dist, params",
    [
        pytest.param(exponential, {"lamb": 1.0}, id="exponential"),
        pytest.param(gamma, {"alpha": 1.0, "beta": 1.0}, id="gamma"),
        pytest.param(ig, {"alpha": 1.0, "beta": 1.0}, id="ig"),
        pytest.param(
            gen_normal, {"mu": 0.0, "alpha": 1.0, "beta": 2.0}, id="gen-normal"
        ),
    ],
)
def test_n_63_closed_form_ppf_domain(dist, params):
    """The closed-form quantiles at a probability outside [0, 1].

    N-63: the quantile of the seven families without a closed form passes through
    ``_apply_edge_cases`` (``_ppf.py:85-95``), which answers q < 0, q > 1 and a NaN q
    with NaN, as SciPy does. ``exponential``, ``gamma``, ``ig`` and ``gen_normal``
    override ``_ppf`` with a closed form (``exponential.py:128``,
    ``gamma.py:113-116``, ``ig.py:119-122``, ``gen_normal.py:163-175``) that ``ppf``
    returns unmasked (``_distributions.py:812-816``). Correct: NaN at every q
    outside [0, 1], as the other three closed forms (``normal``, ``lognormal`` and
    ``uniform``) return it.

    Today at q = −0.1: ``exponential`` −log1p(0.1) = −0.095310, ``gamma`` 0, ``ig`` 0
    and ``gen_normal`` −inf; at q = 1.1: NaN, +inf, +inf and +inf. The values of
    ``gamma``, ``ig`` and ``gen_normal`` come from ``igammainv`` and ``igammacinv``
    (for ``gen_normal`` at p = |2q − 1| = 1.2), whose answer to a p outside [0, 1] is
    row N-18: with N-18 corrected in memory (both functions answering such a p with
    NaN, replaced in the three modules that import them) those three cases pass and
    the exponential case does not. Control: the quantiles at q = 0.25, 0.5 and 0.75
    are finite. Exact, so no tolerance.
    """
    q = jnp.array([-0.1, 0.25, 0.5, 0.75, 1.1])
    values = np.asarray(dist.ppf(q, params=params), dtype=float).ravel()
    _require_finite(values[1:4], f"{dist.name}.ppf at q = 0.25, 0.5 and 0.75")
    assert np.isnan(values[0]) and np.isnan(values[4]), (
        f"{dist.name}.ppf at q = −0.1 and 1.1: {values[0]!r} and {values[4]!r}"
    )


@known_defect("N-64")
@pytest.mark.parametrize("function", ["logpdf", "cdf"])
def test_n_64_asym_gen_normal_kappa_zero_gradient(function):
    """The derivatives of the asymmetric generalised normal's functions at κ = 0.

    N-64: ``asym_gen_normal.logpdf`` and ``cdf`` compute
    y = −log(1 − κz)/κ, z = (x − ζ)/α, as ``jnp.where(kappa == 0, z, …)``
    (``asym_gen_normal.py:129-133`` and ``:147``). At κ = 0 the second branch is
    −log1p(0)/0, NaN; ``jnp.where`` discards it for the value, but reverse-mode
    differentiation carries its NaN derivative into the sum, so every derivative is
    NaN at the point where the law is the normal law. Correct: the derivatives of the
    function, which is smooth in κ there. In ζ and α they are the normal law's; in κ
    they follow from y = z + κz²/2 + O(κ²) and, since α − κ(x − ζ) = α·exp(−κy),
    log f = log φ(y) − log α + κy: at ζ = 0, α = 1 and κ = 0 the log-density's
    derivatives are z, z² − 1 and z − z³/2, and the distribution function Φ(y) has
    −φ(z), −zφ(z) and φ(z)z²/2. Summed over x = (−1.5, 0.3, 2.0): (0.8, 3.34,
    −1.526) and (−0.564896, −0.0281219, 0.270852).

    Guard: a central difference in κ (steps ±1e-5) of the two functions written in
    NumPy agrees with the κ-derivative within relative 1e-7 (measured 5.9e-10 and
    6.4e-11). Today all six derivatives are NaN at κ = 0, and at κ = ±1e-8 the
    library's gradients agree with these values to 1e-7. Tolerance: relative 1e-8
    with ``atol=0.0``, for closed forms against differentiation. Not asserted:
    ``rvs``, whose transform has the same ``jnp.where`` (``:160-164``).
    """
    xs = np.array([-1.5, 0.3, 2.0])
    density = scipy.stats.norm.pdf(xs)
    if function == "logpdf":
        expected = np.array([np.sum(xs), np.sum(xs**2 - 1.0), np.sum(xs - xs**3 / 2.0)])
    else:
        expected = np.array(
            [-np.sum(density), -np.sum(xs * density), np.sum(density * xs**2 / 2.0)]
        )

    def outside(kappa: float) -> float:
        y = -np.log1p(-kappa * xs) / kappa
        if function == "logpdf":
            return float(np.sum(scipy.stats.norm.logpdf(y) - np.log1p(-kappa * xs)))
        return float(np.sum(scipy.stats.norm.cdf(y)))

    step = 1e-5
    difference = (outside(step) - outside(-step)) / (2.0 * step)
    _require(
        abs(difference / expected[2] - 1.0) <= 1e-7,
        f"the central difference {difference!r} against the κ-derivative "
        f"{expected[2]!r}",
    )

    def summed(theta: jax.Array) -> jax.Array:
        params = {"zeta": theta[0], "alpha": theta[1], "kappa": theta[2]}
        values = getattr(asym_gen_normal, function)(jnp.asarray(xs), params=params)
        return jnp.sum(values)

    observed = np.asarray(jax.grad(summed)(jnp.array([0.0, 1.0, 0.0])), dtype=float)
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=1e-8,
        atol=0.0,
        err_msg=f"the gradient in (ζ, α, κ) of the summed {function} at κ = 0",
    )


@known_defect("N-65")
@pytest.mark.parametrize(
    "v, x",
    [
        pytest.param(0.0, 1e-300, id="v-0-x-1e-300"),
        pytest.param(0.5, 1e-40, id="v-0.5-x-1e-40"),
        pytest.param(1.0, 1e-40, id="v-1-x-1e-40"),
    ],
)
def test_n_65_log_kv_tiny_argument(v, x):
    """``log_kv`` at arguments below 1e-30.

    N-65: ``_log_kv_single`` evaluates every regime at max(x, 1e-30)
    (``special.py:366``) and keeps x itself only for its tests x < 0 and x = 0, so
    for 0 < x < 1e-30 it returns log K_v(1e-30). The docstring of ``log_kv`` asks only
    x ≥ 0. Correct: log K_v(x), here log(kve(v, x)) − x from ``scipy.special.kve``,
    which is finite at these points; a guard ties it to the small-argument forms
    K_0(x) = −log(x/2) − γ + O(x²·log x), K_{1/2}(x) = √(π/(2x))·e^{−x} exactly, and
    K_1(x) = 1/x + O(x·log x), whose corrections are below 1e-70 here (relative
    1e-13).

    Today: 4.236907 where log K_0(1e-300) = 6.537983, 34.764568 where
    log K_{1/2}(1e-40) = 46.277493, and 69.077553 where log K_1(1e-40) = 92.103404.
    For v = 1 at x = 1e-300 the value is 69.08 where it is 690.78. Tolerance: relative
    1e-12 with ``atol=0.0``, the accuracy of the small-argument forms in float64.
    """
    expected = float(np.log(scipy.special.kve(v, x)) - x)
    if v == 0.0:
        form = float(np.log(-np.log(x / 2.0) - np.euler_gamma))
    elif v == 0.5:
        form = float(0.5 * np.log(np.pi / (2.0 * x)) - x)
    else:
        form = float(-np.log(x))
    _require(
        np.isfinite(expected) and abs(expected / form - 1.0) <= 1e-13,
        f"SciPy's log K_{v}({x}) = {expected!r} against the small-argument form "
        f"{form!r}",
    )
    observed = float(log_kv(jnp.asarray(v), jnp.asarray(x)))
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=1e-12,
        atol=0.0,
        err_msg=f"log_kv({v}, {x})",
    )


@known_defect("N-66")
def test_n_66_log_kv_quadrature_accuracy():
    """``log_kv`` at small argument on the quadrature, for orders from 10 to 15.

    N-66: for orders 10 ≤ v < 15 just above the small-argument threshold
    max(1e-8, 1e-5·v), outside row N-39's large-argument series, ``log_kv`` takes the
    64-node Gauss-Legendre quadrature (``_log_kv_legendre``, ``special.py:272``),
    which is off by 1.3e-8 at (10, 1.1e-4), 5.0e-8 at (12, 1.3e-4) and 2.35e-7 at
    (14.5, 2e-4), relative; at (8, 1e-4) by 1.8e-11. Row N-79 is the other
    small-argument regime, the branch for orders below 1e-4, with its own code and its
    own repair. Correct: log K_v(x), here log(kve(v, x)) − x from
    ``scipy.special.kve``. A guard ties it to the small-argument series, exact to
    O(x²) and computed in NumPy, ½Γ(v)(2/x)^v·(1 + (x²/4)/(1 − v)), whose next term
    is near 1e-18 (relative 1e-12). A control at (3.2, 10), on the quadrature, checks
    that the session's constants are at float64 accuracy (row B3-1), as in N-39's
    test.

    Today: 156.71951717508 where log K_14.5(2e-4) = 156.71955405404. SciPy's value
    is the float64 rounding of the integral of :func:`_scaled_bessel_k` summed with
    60-digit decimal arithmetic, which halving the step does not move. Tolerance:
    :func:`_agrees_to_precision`, with κ = 1.19, the relative condition number of
    log K_v(x) in (v, x) from central differences of SciPy's value, so 8.4e-15
    relative; today's error, 2.35e-7 relative, is 2.8e7 times the tolerance.
    """
    v, x = 14.5, 2e-4
    control = float(log_kv(jnp.asarray(3.2), jnp.asarray(10.0)))
    reference = float(np.log(scipy.special.kve(3.2, 10.0)) - 10.0)
    _require(
        abs(control / reference - 1.0) < 1e-14,
        f"log_kv(3.2, 10) is {control!r} against SciPy's {reference!r}: the session's "
        "Bessel constants are not at float64 accuracy",
    )
    expected = float(np.log(scipy.special.kve(v, x)) - x)
    series = float(
        scipy.special.gammaln(v)
        - np.log(2.0)
        - v * np.log(x / 2.0)
        + np.log1p((x * x / 4.0) / (1.0 - v))
    )
    _require(
        np.isfinite(expected) and abs(expected / series - 1.0) <= 1e-12,
        f"SciPy's log K_{v}({x}) = {expected!r} against the series {series!r}",
    )
    condition = 0.0
    for i, value in enumerate((v, x)):
        step = 1e-6 * value
        shift = np.array([step, 0.0]) if i == 0 else np.array([0.0, step])
        upper, lower = np.array([v, x]) + shift, np.array([v, x]) - shift
        slope = (
            float(np.log(scipy.special.kve(*upper)) - upper[1])
            - float(np.log(scipy.special.kve(*lower)) - lower[1])
        ) / (2.0 * step)
        condition += abs(value * slope / expected)
    observed = float(log_kv(jnp.asarray(v), jnp.asarray(x)))
    agree, tolerance = _agrees_to_precision(observed, expected, condition)
    assert bool(agree), (
        f"log_kv({v}, {x}) = {observed!r}, where log K_v(x) = {expected!r}: relative "
        f"error {abs(observed / expected - 1.0):.3g}, tolerance {float(tolerance):.3g} "
        f"(κ = {condition:.3g})"
    )


@known_defect("N-67")
@pytest.mark.parametrize("function", ["igammainv", "gamma-ppf"])
def test_n_67_igammainv_far_lower_tail(function):
    """The inverse of the regularised lower incomplete gamma function far in its tail.

    N-67: ``igammainv(a, p)`` refines a starting value by six Halley steps
    (``_igammainv_impl``, ``special.py:822``) and returns where the steps end,
    converged or not. At a = 100 and p = 1e-100 they end at 2.75210641, where
    P(100, ·) is 6.5e-116, and the quantile is 3.95079881; ``gamma.ppf``, which
    divides ``igammainv(α, q)`` by β (``gamma.py:113-116``), returns the same at
    α = 100, β = 1. At p = 1e-50 the error is 2.7e-10 relative, and at
    p = 1e-30, 1e-20 and 1e-10, and at p = 1e-100 for a = 10, 20, 50 and 1,000, below
    2e-15. Correct: the quantile, SciPy's ``scipy.special.gammaincinv``, or NaN; the
    test accepts both. For ``gamma.ppf``, beyond the solver's reach a quantile is NaN
    and never a wrong finite number (the project's decision of 3 December 2026, row
    B2-2). For ``igammainv`` the test accepts NaN as the refusal form of a value the
    function cannot deliver. A guard ties SciPy's value to its own regularised gamma
    function (P(100, x) = 1e-100 to relative 1e-10), and a control checks the call at
    p = 1e-30 against SciPy (relative 1e-12). Tolerance: relative 1e-9 with
    ``atol=0.0``; today's error is 0.30.
    """
    a, p = 100.0, 1e-100
    expected = float(scipy.special.gammaincinv(a, p))
    _require(
        np.isfinite(expected)
        and abs(float(scipy.special.gammainc(a, expected)) / p - 1.0) <= 1e-10,
        f"SciPy's quantile {expected!r} does not invert its own P(a, x)",
    )

    def call(probability: float) -> float:
        if function == "igammainv":
            return float(igammainv(jnp.asarray(a), jnp.asarray(probability)))
        params = {"alpha": a, "beta": 1.0}
        return float(gamma.ppf(jnp.asarray([probability]), params=params)[0])

    control = call(1e-30)
    reference = float(scipy.special.gammaincinv(a, 1e-30))
    _require(
        abs(control / reference - 1.0) <= 1e-12,
        f"{function} at p = 1e-30 is {control!r} against SciPy's {reference!r}",
    )
    observed = call(p)
    accepted = bool(np.isnan(observed)) or abs(observed / expected - 1.0) <= 1e-9
    assert accepted, (
        f"{function} at a = {a}, p = {p}: {observed!r}, where the quantile is "
        f"{expected!r}"
    )


@known_defect("N-68")
@pytest.mark.parametrize("x", [-10.7, -15.5])
def test_n_68_trigamma_negative_argument(x):
    """``trigamma`` at negative arguments.

    N-68: ``trigamma`` differentiates ``jax.scipy.special.gammaln`` twice
    (``special.py:799-816``) and documents x > 0. At negative non-integer arguments
    it returns the right value down to about −5.5 (relative 2e-13), then 3.9e-6 off
    at −7.7, 0.84 % off at −8.3, and numbers unrelated to the function below:
    −8.65e29 at −9.9, 6.24e8 at −10.7, −0.0625 at −15.5, where ψ′ is positive
    everywhere. Correct: NaN, the answer to an argument outside the documented domain
    (as the library's quantiles give for a probability outside [0, 1]), or the true
    ψ′(x), which exists for every negative non-integer; the test accepts both. The
    reference is SciPy's ``polygamma(1, x)``, tied by a guard to the reflection
    formula ψ′(1 − x) + ψ′(x) = π²/sin²(πx) with SciPy at the positive argument 1 − x
    (relative 1e-12); a control checks ψ′(1/2) = π²/2 (relative 1e-13).
    Tolerance: relative 1e-10 with ``atol=0.0``.
    """
    expected = float(scipy.special.polygamma(1, x))
    reflected = float(
        np.pi**2 / np.sin(np.pi * x) ** 2 - scipy.special.polygamma(1, 1.0 - x)
    )
    _require(
        np.isfinite(expected) and abs(expected / reflected - 1.0) <= 1e-12,
        f"SciPy's ψ′({x}) = {expected!r} against the reflection formula {reflected!r}",
    )
    control = float(trigamma(jnp.asarray([0.5]))[0])
    _require(
        abs(control / (np.pi**2 / 2.0) - 1.0) <= 1e-13,
        f"trigamma(0.5) is {control!r}, not π²/2",
    )
    observed = float(trigamma(jnp.asarray([x]))[0])
    accepted = bool(np.isnan(observed)) or abs(observed / expected - 1.0) <= 1e-10
    assert accepted, f"trigamma({x}) = {observed!r}, where ψ′({x}) = {expected!r}"


@known_defect("N-69")
@pytest.mark.parametrize(
    "scale, rtol",
    [
        pytest.param(1e7, 1e-8, id="float64-chi-psi-1e7"),
        pytest.param(1e3, 1e-4, id="float32-chi-psi-1e3", marks=pytest.mark.float32),
    ],
)
def test_n_69_gig_variance_large_omega(scale, rtol):
    """The variance of the GIG law when ω = √(χψ) is large.

    N-69: ``gig.stats`` forms E[X] and E[X²] = (χ/ψ)·K_{λ+2}(ω)/K_λ(ω) from ``log_kv``
    differences and returns E[X²] − E[X]² (``gig.py:309-317``). Both logs are near
    −ω, so each ratio carries a relative error near ω·ε, and the subtraction, whose
    result is about E[X]²/ω, multiplies it by ω: the variance is off by about ω²·ε.
    At λ = 1/2 and χ = ψ (so ω = χ) it is off by 9.7e-7, 8.1e-6, 1.28e-2 and 6.0e-2
    at ω = 1e5, 1e6, 1e7 and 3.2e7, is 2.2e-16 at ω = 1e8 where it is 1e-8, and is 0
    at 1e9; λ = −1/2 and 3/2 behave the same. In float32 it is 6.9e-4 off at ω = 100,
    3.8e-2 at 1e3, and 0 at 1e4. ``gh.stats`` takes Var(W) from here into
    E[W]·σ² + Var(W)·γ² (``_normal_mixture.py:26-33``), so with σ = 1e-4 and γ = 1e3
    its variance is 1.28 % low at ω = 1e7. Correct: for λ = 1/2 the variance in
    closed form, (χ/ψ)·(1/ω + 2/ω²), from K_{1/2}(ω) = √(π/(2ω))·e^{−ω} and
    K_{3/2}, K_{5/2} with the factors 1 + 1/ω and 1 + 3/ω + 3/ω² (DLMF 10.49.12),
    computed in float64 at the session's inputs; a guard ties it at ω = 10 to the
    Bessel ratios of ``scipy.special.kve`` (relative 1e-13). Today: 9.8720217556e-8
    where it is 1.0000002e-7 (float64, ω = 1e7), and 1.04022e-3 where it is 1.002e-3
    (float32, ω = 1e3). Tolerance: relative 1e-8 in float64 and 1e-4 in float32, with
    ``atol=0.0``; today's errors are 1.3e6 and 380 times as large. Not asserted: the
    ``gh`` variance, which takes Var(W) from here and follows its repair.
    """
    omega_check = 10.0
    ratio_1 = scipy.special.kve(1.5, omega_check) / scipy.special.kve(0.5, omega_check)
    ratio_2 = scipy.special.kve(2.5, omega_check) / scipy.special.kve(0.5, omega_check)
    closed_check = 1.0 / omega_check + 2.0 / omega_check**2
    _require(
        abs((ratio_2 - ratio_1**2) / closed_check - 1.0) <= 1e-13,
        f"the closed form {closed_check!r} against SciPy's Bessel ratios "
        f"{ratio_2 - ratio_1**2!r} at ω = 10",
    )
    chi = jnp.asarray(scale)
    psi = jnp.asarray(scale)
    chi_value, psi_value = float(chi), float(psi)
    omega = np.sqrt(chi_value * psi_value)
    expected = (chi_value / psi_value) * (1.0 / omega + 2.0 / omega**2)
    params = {"lamb": jnp.asarray(0.5), "chi": chi, "psi": psi}
    observed = float(gig.stats(params=params)["variance"])
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=rtol,
        atol=0.0,
        err_msg=f"gig.stats variance at λ = 1/2, χ = ψ = {scale:g}",
    )


@known_defect("N-70")
@pytest.mark.parametrize("value", [0.11, 0.027, 123456.789])
def test_n_70_zscore_constant_column(value):
    """``DataScaler(method="zscore")`` on a constant column.

    N-70: the scaler divides by ``x.std(axis=0)`` (``data_scaler.py:231-232``) and
    replaces only an exact 0 by 1 (``_safe_scale``, ``data_scaler.py:195-197``). Where
    the float64 mean of the column is not its value, the standard deviation is that
    residue, the clamp does not act, and (x − mean)/std is ±1 in every row. The three
    values are chosen so that this holds in whatever order a backend adds the ten
    terms and whether it divides their sum by 10 or multiplies it by 0.1: over all
    4,862 orders and groupings of a sum of ten terms (the full binary trees with ten
    leaves), ten copies of 0.11 sum to 1.1 and of 0.027 to 0.27 under every one, and of
    123456.789 to one of two sums, and each of these sums gives a mean above the value
    under both forms. Today the scale is 1.39e-17, 3.47e-18 and 1.46e-11 and the
    column is −1.0 in every row. A value whose mean is exact under some orders would
    pass under them with the defect in place: ten copies of 0.1 under 3,550 of the
    trees and of 1/3 under 2,194 (either form), of 1/9 under 384 (the sum times 0.1),
    and on this machine the mean of ten copies of 0.123456789 is exact. The docstring
    (``data_scaler.py:55-57``) clamps zero-variance features to a scale of 1, so a
    constant column is scaled to 0, as it is for 7.0, whose mean is exact
    (``test_data_scaler.py:150`` uses 7.0 and cannot see this). Correct: 0 in the
    constant column, up to the rounding of x − mean (at most 1.5e-11 here, for
    123456.789), and an unchanged scaling of the other column. A control on a column
    of 7.0 gives 0 (to 1e-12; it is 0 today), and the varying column is guarded
    against (x − mean)/std from NumPy with divisor n (relative 1e-12). Tolerance: |z|
    at most 1e-9 in the constant column, far below today's 1 and above the 1.5e-11
    rounding of 123456.789.
    """
    rng = np.random.default_rng(0)
    varying = rng.normal(size=10)

    def scaled(column_value: float) -> np.ndarray:
        x = jnp.asarray(np.column_stack([varying, np.full(10, column_value)]))
        return np.asarray(DataScaler(method="zscore").fit(x).transform(x), dtype=float)

    control = scaled(7.0)
    expected_varying = (varying - varying.mean()) / varying.std()
    _require(
        np.max(np.abs(control[:, 1])) <= 1e-12
        and np.allclose(control[:, 0], expected_varying, rtol=1e-12, atol=0.0),
        f"the column of 7.0 is scaled to {control[:, 1]!r}, the varying column to "
        f"{control[:, 0]!r} against {expected_varying!r}",
    )
    observed = scaled(value)
    largest = float(np.max(np.abs(observed[:, 1])))
    assert largest <= 1e-9, (
        f"a constant column of {value!r} is scaled to {observed[:, 1]!r}, where a "
        "zero-variance feature is scaled to 0"
    )


@known_defect("N-71")
def test_n_71_zscore_gradient_constant_column():
    """The gradient through ``DataScaler(method="zscore").fit`` with a constant column.

    N-71: the scale is ``x.std(axis=0)``, the square root of a variance that is 0 for
    a constant column, and ``_safe_scale`` (``data_scaler.py:195-197``) replaces the
    0 by 1 with a ``jnp.where`` after the root, so the backward pass multiplies the
    root's infinite derivative at 0 by 0 and returns NaN. Through ``fit_transform``
    or ``fit`` then ``transform``, the gradient of Σ wᵢⱼ·zᵢⱼ in x is NaN in all ten
    rows of a column of 7.0; the minmax, robust and maxabs methods give finite
    gradients on the same data. The docstring (``data_scaler.py:55-57``) says the
    clamp exists so that division does not break autograd or produce NaN, and
    ``test_data_scaler.py:197`` differentiates ``transform`` alone, with the scaler
    fitted outside. Correct: a finite gradient in the constant column (z is
    discontinuous there, so any finite convention keeps the promise; the derivative
    with the clamped scale held at 1 is wᵢⱼ − mean(w·ⱼ)), and in the varying column
    the gradient of that column scaled alone. A guard checks the latter today: the
    varying column's gradient equals the one computed without the constant column
    (relative 1e-12), so only the constant column is affected.
    """
    rng = np.random.default_rng(0)
    varying = rng.normal(size=10)
    x = jnp.asarray(np.column_stack([varying, np.full(10, 7.0)]))
    weights = jnp.asarray(rng.normal(size=(10, 2)))

    def loss(data: jax.Array, w: jax.Array) -> jax.Array:
        return jnp.sum(w * DataScaler(method="zscore").fit_transform(data)[1])

    gradient = np.asarray(jax.grad(loss)(x, weights), dtype=float)
    alone = np.asarray(jax.grad(loss)(x[:, :1], weights[:, :1]), dtype=float)
    _require(
        np.allclose(gradient[:, 0], alone[:, 0], rtol=1e-12, atol=0.0),
        f"the varying column's gradient {gradient[:, 0]!r} differs from the column "
        f"scaled alone, {alone[:, 0]!r}",
    )
    assert np.all(np.isfinite(gradient[:, 1])), (
        f"the gradient in a constant column of 7.0 is {gradient[:, 1]!r}, where the "
        "docstring promises autograd without NaN"
    )


@known_defect("N-72")
@pytest.mark.parametrize("dof", [0, -1], ids=["dof-0", "dof-minus-1"])
def test_n_72_ljung_box_nonpositive_dof(dof):
    """``ljung_box`` when the degrees of freedom are 0 or fewer.

    N-72: the docstring asks for ``dof = lags − p − q`` on ARMA(p, q) residuals
    (``_diagnostics.py:223-228``), and the function then takes
    ``max(int(dof), 1)`` (``_diagnostics.py:246``), so for lags ≤ p + q it returns
    the upper tail of χ²(1) and reports ``dof`` 1. The same floor serves the ARMA
    accessor (``_arma_base.py:1784``), the diagnostics bundle (``_arma_base.py:923``)
    and ``ljung_box(on="squared_residuals")`` of the GARCH models, which passes
    lags − p − q (``_garch_base.py:1906-1910``). On 200 standard normal draws
    (NumPy's generator seeded 0) at lags 3, Q is 1.906889 and the p-value 0.167309,
    the χ²(1) tail, for dof 0 and −1; the status audit of December 2026 records
    that statsmodels returns NaN here. Correct: NaN, since χ² with no positive
    degrees of freedom is no law, or a refusal; the test accepts both. A control
    checks the call at dof 1 and 3 against ``scipy.stats.chi2.sf`` at the returned
    Q (relative 1e-12).
    """
    y = jnp.asarray(np.random.default_rng(0).normal(size=200))
    for control_dof in (1, 3):
        result = ljung_box(y, 3, dof=control_dof)
        statistic = float(result["statistic"])
        reference = float(scipy.stats.chi2.sf(statistic, control_dof))
        _require(
            abs(float(result["p_value"]) / reference - 1.0) <= 1e-12,
            f"ljung_box at dof {control_dof}: p-value {float(result['p_value'])!r} "
            f"against χ² tail {reference!r}",
        )
    returned = {}

    def library_call() -> None:
        returned["result"] = ljung_box(y, 3, dof=dof)

    if raised(library_call, Exception):
        return
    p_value = float(returned["result"]["p_value"])
    assert np.isnan(p_value), (
        f"ljung_box at lags 3 and dof {dof}: p-value {p_value!r} with dof "
        f"{int(returned['result']['dof'])}, where no χ² law has {dof} degrees of "
        "freedom"
    )


def _gh_innovation_series() -> np.ndarray:
    """Return the series of N-76's test.

    Returns
    -------
    numpy.ndarray
        300 draws of 0.8 times a Student-t with 6 degrees of freedom, NumPy's
        generator seeded 3.
    """
    return np.random.default_rng(3).standard_t(6.0, size=300) * 0.8


def _gh_innovation_shape(c: float) -> dict:
    """Return the GH innovation shape of N-76's test, moved by c along its redundancy.

    Parameters
    ----------
    c : float
        The factor: (λ, χ, ψ, γ) = (1.5, 0.8c, 2.5/c, 0.3/c), the same standardised
        law for every c > 0.

    Returns
    -------
    dict
        The ``residual_params`` of a time-series model with GH innovations.
    """
    return {"lamb": 1.5, "chi": c * 0.8, "psi": 2.5 / c, "gamma": 0.3 / c}


def _gh_innovation_garch(c: float) -> GARCH:
    """Return N-76's GARCH(1, 1): ω 0.05, α 0.1, β 0.85, GH shape moved by c.

    Parameters
    ----------
    c : float
        The factor passed to :func:`_gh_innovation_shape`.

    Returns
    -------
    GARCH
        The model, built from parameters.
    """
    return GARCH(
        p=1,
        q=1,
        residual_dist=gh,
        omega=0.05,
        alpha=[0.1],
        beta=[0.85],
        residual_params=_gh_innovation_shape(c),
    )


@cache
def _gh_innovation_invariance() -> tuple[float, ...]:
    """Return the guard of N-76's test: one log-likelihood at three points of the line.

    The public ``loglikelihood`` of :func:`_gh_innovation_garch` at c = 1, 4 and 0.25
    on :func:`_gh_innovation_series`. The library compiles the log-likelihood again
    for every model it builds, about 1.5 s each, so the result is cached and the nine
    cases of the test evaluate the three once.

    Returns
    -------
    tuple
        The three log-likelihoods, at c = 1, 4 and 0.25.
    """
    eps = jnp.asarray(_gh_innovation_series())
    return tuple(
        float(_gh_innovation_garch(c).loglikelihood(eps)) for c in (1.0, 4.0, 0.25)
    )


def _bessel_k_step(x: float) -> float:
    """Return the step of :func:`_scaled_bessel_k` at the argument x.

    2⁻ᵐ with m = max(5, ⌈log₂(4√x)⌉): at most 1/32, and at most 1/(4√x), so that
    the peak of the integrand, about 1/√x wide for large x, holds at least four
    nodes.

    Parameters
    ----------
    x : float
        The argument, positive.

    Returns
    -------
    float
        The step.
    """
    return 2.0 ** -max(5, math.ceil(math.log2(4.0 * math.sqrt(x))))


def _scaled_bessel_k(order: float, x: float, step: float) -> float:
    """Return K_v(x)·eˣ, the scaled modified Bessel function of the second kind.

    K_v(x)·eˣ = ∫₀^∞ exp(−2x·sinh²(t/2))·cosh(vt) dt (DLMF 10.32.9, with
    cosh t − 1 = 2·sinh²(t/2)), summed by the trapezoid rule on the nodes t = i·step,
    the node t = 0 at half weight, in float64, with :func:`math.fsum` for the sum.
    The integrand is even in t and analytic in the strip |Im t| < π/2, so the sum
    converges geometrically as the step shrinks. It stops at the first node past
    the peak (x·sinh t > |v|) where −2x·sinh²(t/2) + |v|·t, a bound of the log of
    the terms that is concave in t, is below −750; every later term is smaller.
    Every term is positive, so the sum carries no cancellation. Against the same
    integral summed with 50-digit decimal arithmetic, which agrees with the closed
    forms of K at the orders 1/2, 3/2 and 5/2 to 5e-49, this value is within 0.82
    eps for orders from −3 to 3.5 and arguments from 0.05 to 50, at the steps of
    :func:`_bessel_k_step`. Below 0.05, against the sum carried out with 60-digit
    decimal arithmetic, which agrees with those closed forms to 5e-59 at arguments
    from 1.2e-6 to 50, it is within 0.69 eps for the same orders and arguments from
    1e-7 to 0.05 (eleven arguments, a run of 19 December 2026).

    Parameters
    ----------
    order : float
        v.
    x : float
        The argument, positive and finite.
    step : float
        The step of the rule.

    Returns
    -------
    float
        K_v(x)·eˣ.

    Raises
    ------
    RuntimeError
        If v or x is not finite, or x is not positive.
    """
    _require(
        math.isfinite(order) and math.isfinite(x) and x > 0.0,
        f"K_v(x) at v = {order!r}, x = {x!r}: v must be finite and x finite and "
        "positive",
    )
    order = abs(order)
    terms = [0.5]
    node = 0
    while True:
        node += 1
        t = node * step
        half_sinh = math.sinh(0.5 * t)
        exponent = 2.0 * x * half_sinh * half_sinh
        if order * t - exponent < -750.0 and x * math.sinh(t) > order:
            break
        terms.append(math.exp(-exponent) * math.cosh(order * t))
    return step * math.fsum(terms)


def _gig_mean(lamb: float, chi: float, psi: float) -> float:
    """Return E[W] for W from the GIG law (λ, χ, ψ), to float64 precision.

    E[W] = √(χ/ψ)·K_{λ+1}(ω)/K_λ(ω) with ω = √(χψ), each K from
    :func:`_scaled_bessel_k`, whose factors e^ω cancel in the ratio. The ratio is
    computed at the step of :func:`_bessel_k_step` and at half of it, and the two
    must agree within 4 eps, an eighth of the smallest tolerance of
    :func:`_agrees_to_precision`, so that the reference shows its own accuracy at
    every point it is asked for. At the fitted parameters of today's fits in rows
    N-75 and B7-8, E[W] from here differs by 0.09 to 0.34 eps, as measured, from
    the same expression evaluated with 50-digit decimal arithmetic, ω and √(χ/ψ)
    included. The ratio of ``scipy.special.kve``, the reference of those rows until
    19 December 2026, is up to 161 eps off at the same points (``mvt_gh``
    ``ldmle``), more than their tolerances.

    Parameters
    ----------
    lamb, chi, psi : float
        λ, and χ and ψ, both positive.

    Returns
    -------
    float
        E[W].

    Raises
    ------
    RuntimeError
        If λ, χ or ψ is not finite, χ or ψ is not positive, or the ratios at the
        two steps differ by more than 4 eps.
    """
    lamb, chi, psi = float(lamb), float(chi), float(psi)
    _require(
        all(math.isfinite(value) for value in (lamb, chi, psi))
        and chi > 0.0
        and psi > 0.0,
        f"E[W] of the GIG law at λ = {lamb!r}, χ = {chi!r}, ψ = {psi!r}: λ must be "
        "finite and χ and ψ finite and positive",
    )
    omega = math.sqrt(chi * psi)
    step = _bessel_k_step(omega)
    ratios = [
        _scaled_bessel_k(lamb + 1.0, omega, h) / _scaled_bessel_k(lamb, omega, h)
        for h in (step, step / 2.0)
    ]
    eps = float(np.finfo(np.float64).eps)
    _require(
        abs(ratios[0] / ratios[1] - 1.0) <= 4.0 * eps,
        f"E[W] of the GIG law at λ = {lamb!r}, ω = {omega!r}: the Bessel ratio is "
        f"{ratios[0]!r} at the step {step!r} and {ratios[1]!r} at half of it",
    )
    return math.sqrt(chi / psi) * ratios[1]


def _gig_mean_condition(lamb: float, chi: float, psi: float) -> float:
    """Return the relative condition number of E[W] in (λ, χ, ψ).

    Σ_θ |θ·∂log E[W]/∂θ| over θ = λ, χ, ψ, the κ of :func:`_agrees_to_precision`
    for E[W] at parameters given in floating point; each derivative is a central
    difference of :func:`_gig_mean` with step 1e-6·max(|θ|, 1e-3), in float64.

    Parameters
    ----------
    lamb, chi, psi : float
        λ, and χ and ψ, both positive.

    Returns
    -------
    float
        κ.
    """
    point = np.array([lamb, chi, psi], dtype=float)
    mean = _gig_mean(*point)
    condition = 0.0
    for i, value in enumerate(point):
        step = np.zeros(3)
        step[i] = 1e-6 * max(abs(value), 1e-3)
        slope = (_gig_mean(*(point + step)) - _gig_mean(*(point - step))) / (
            2.0 * step[i]
        )
        condition += abs(value * slope / mean)
    return condition


@known_defect("N-75")
@pytest.mark.heavy
@pytest.mark.parametrize(
    ("family", "method"),
    [
        ("gh", "em"),
        ("gh", "mle"),
        ("gh", _GH_MOMENT_CONSTRAINED_FIT),
        ("mvt_gh", "em"),
        ("mvt_gh", _GH_MOMENT_CONSTRAINED_FIT),
    ],
)
def test_n_75_gh_fit_mixing_mean(family, method):
    """The member of the GH family that the fits of ``gh`` and ``mvt_gh`` return.

    N-75: the GH law X = μ + Wγ + √W·AZ, with W from the GIG law (λ, χ, ψ), is
    unchanged under (χ, ψ, γ, σ) → (cχ, ψ/c, γ/c, σ/√c), with Σ/c for ``mvt_gh``, so
    its six parameters name each law in many ways. The fits of ``gh``
    (``gh.py:354``, ``:450`` and the ``ldmle`` fit) pin none of them by a stated
    rule, and the ``em`` fit of ``mvt_gh`` holds det Σ at the sample covariance's
    (``mvt_gh.py:429``). The project decided on 11 December 2026 that ``gh``,
    ``mvt_gh`` and ``gh_copula`` share one convention, and on 19 December 2026
    which: six public parameters (λ, χ, ψ, μ, σ or Σ, γ), every fit run in
    (λ, ᾱ, μ, σ or Σ, γ) with ᾱ = √(χψ) and mapped back to the member with
    E[W] = 1, as the R package ghyp does. The test requires the fitted parameters
    to be the six and asserts that member: E[W] at the fitted (λ, χ, ψ), computed to
    float64 precision without the library (:func:`_gig_mean`), is 1.

    The data: 500 draws of the one-dimensional law of :func:`_gh_sample` (seed 0)
    for ``gh`` and of its three-dimensional law (seed 1) for ``mvt_gh``. Today E[W]
    at the fits is 1.35383 (``gh``, ``em``), 3.94775 (``mle``) and 49.6467
    (``ldmle``), and 0.822503 (``mvt_gh``, ``em``) and 0.827158 (``ldmle``).
    Tolerance: E[W] agrees with 1 in all but the last one or two digits of float64
    (:func:`_agrees_to_precision`), κ its condition number in (λ, χ, ψ)
    (:func:`_gig_mean_condition`, 1.0 to 1.8 at today's fits), since the fitted
    parameters are rounded to float64. The library computes E[W] with its own
    Bessel function: ``gig.stats()["mean"]`` at today's fitted (λ, χ, ψ) is 0.8,
    1.9, 4.9, 2.8 and 1.6 eps from the exact value in the order of the cases, so a
    map back computed with it passes at those points (0 to 6 eps against tolerances
    of 32 to 57; a repaired fit may end at others). The reference is not
    ``scipy.special.kve``, whose ratio is 15, 47, 3, 1 and 161 eps from the exact
    value there: an exact map back would leave the ``mvt_gh`` ``ldmle`` case at 161
    eps against its tolerance of 49. Not asserted here: ``gh_copula``, whose fit
    row B7-8's test holds to the same member; the counts of free parameters, rows
    N-76 and N-80.
    """
    if family == "gh":
        data = jnp.asarray(_gh_sample(500, 1, 0))
        fitted = jax.block_until_ready(gh.fit(data, method=method))
    else:
        data = jnp.asarray(_gh_sample(500, 3, 1))
        fitted = jax.block_until_ready(mvt_gh.fit(data, method=method))
    names = sorted(fitted.params)
    _require(
        names == ["chi", "gamma", "lamb", "mu", "psi", "sigma"],
        f"{family}.fit returns the parameters {names}, not the six of the decision",
    )
    lamb, chi, psi = (_first(fitted.params[name]) for name in ("lamb", "chi", "psi"))
    mean = _gig_mean(lamb, chi, psi)
    condition = _gig_mean_condition(lamb, chi, psi)
    agree, tolerance = _agrees_to_precision(mean, 1.0, condition)
    assert bool(agree), (
        f'{family}.fit(x, method="{method}"): λ {lamb!r}, χ {chi!r}, ψ {psi!r}, so '
        f"E[W] = {mean!r}, where the member the fit returns has E[W] = 1 (relative "
        f"tolerance {float(tolerance):.2e}, κ = {condition:.2f})"
    )


@known_defect("N-76")
@pytest.mark.parametrize(
    "model",
    [
        "GARCH",
        "IGARCH",
        "GJR_GARCH",
        "EGARCH",
        "TGARCH",
        "QGARCH",
        "GARCH_M",
        "ARMA",
        "ArmaGarch",
    ],
)
def test_n_76_gh_innovation_parameter_count(model):
    """The parameter count of the time-series models with GH innovations.

    N-76: the standardised GH residual has four free keys (lamb, chi, psi, gamma)
    and derives μ and σ from them so that the law has mean 0 and variance 1
    (``_standardise_params``, ``univariate/gh.py:192-252``). Under
    (χ, ψ, γ) → (cχ, ψ/c, γ/c) the mixing variable W becomes cW, σ becomes σ/√c and
    the standardised law does not change, so the four keys describe a family of three
    parameters, and a fit cannot identify them. Every count reads
    ``StandardisedResidual.n_shape_params``, "Number of free shape parameters under
    the standardised form", which is ``len(self.shape_keys)``, 4 for GH
    (``_standardise.py:166-168``): the property ``n_params``, "Number of free fitted
    parameters in the model", of ``GARCHBase`` (``_garch_base.py:328-332``), of the
    six variance classes that define their own (``igarch.py:134``,
    ``gjr_garch.py:209``, ``egarch.py:217``, ``tgarch.py:204``, ``qgarch.py:215``,
    ``garch_m.py:198``), of ``ARMABase`` (``_arma_base.py:431-435``, which AR and MA
    share) and of ``ArmaGarch`` (``arma_garch.py:406-419``); and ``aic`` and ``bic``
    on a series take ``n_params`` in the three classes that define them
    (``_garch_base.py:1752``, ``:1774``, inherited by every variance class;
    ``_arma_base.py:1642``, ``:1664``; ``arma_garch.py:1244``, ``:1268``). One case per
    property, each model built from parameters with (λ, χ, ψ, γ) = (1.5, 0.8, 2.5,
    0.3): ``n_params`` is 7 for GARCH(1, 1) and ARMA(1, 0), 6 for IGARCH(1, 1), 8 for
    GJR_GARCH(1, 1), EGARCH(1, 1), TGARCH(1, 1) and QGARCH(1, 1), and 9 for
    GARCH_M(1, 1) and ArmaGarch((1, 0), GARCH, (1, 1)), one more than the identified
    count in each. In the GARCH, ARMA and ArmaGarch cases k is also read back from
    ``aic`` and ``bic`` on the series below as (aic + 2·LL)/2 and (bic + 2·LL)/log n,
    LL the public ``loglikelihood`` on the same series: 7, 7 and 9 today, to 1e-14.
    The other six cases read ``n_params`` only, since their ``aic`` and ``bic`` are
    ``GARCHBase``'s, which the GARCH case reads back.

    The guard is the invariance itself, since it is what makes the count wrong:
    GARCH(1, 1) with ω 0.05, α 0.1, β 0.85 gives the public log-likelihood
    −427.15943177229 on the series below at c = 1, 4 and 0.25 (relative differences
    below 3e-16; the guard requires 1e-11; evaluated once for the nine cases,
    :func:`_gh_innovation_invariance`), and ARMA(1, 0) (φ 0.4, μ 0.1, σ 0.9) and
    the ArmaGarch model (φ 0.4, μ 0.1 and the same ω, α, β) give theirs to the same
    digits at c = 4 and 0.25 (measured, not asserted). The status audit of December
    2026 measured the same at (−0.5, 2.0, 0.7, −0.15), c = 4 and 0.25 (1.8e-15). Row
    N-75 is the same kind of redundancy in ``gh`` and ``mvt_gh``, where the choice of
    normalisation is open; here no choice is needed for the count, and row N-80 is
    the same count in ``aic`` and ``bic`` of ``gh`` and ``mvt_gh``. Correct: two
    parameter sets that give the same standardised law are not both admitted, and the
    count equals the number of identified parameters: 6 for GARCH(1, 1) and
    ARMA(1, 0), 5 for IGARCH(1, 1), 7 for the four other (1, 1) variance models, 8
    for GARCH_M(1, 1) and the ArmaGarch model. Tolerance on k: 1e-6, far above the
    rounding of the arithmetic and far below today's excess of 1. The series: 300
    draws of 0.8 times a Student-t with 6 degrees of freedom, NumPy's generator
    seeded 3, and 0.1 plus the same draws for the ARMA and ArmaGarch models.

    Not asserted: the first clause, that the parameterisation admits one parameter
    set per standardised law, which concerns the keys a model accepts and not a value
    it returns; and the counts that seven fits compute in their own lines and store
    in ``residual_diagnostics_``, which ``aic()`` and ``bic()`` return without a
    series (``egarch.py:558``, ``gjr_garch.py:538``, ``tgarch.py:571``,
    ``qgarch.py:521``, ``garch_m.py:581``, ``_arma_base.py:1046``,
    ``arma_garch.py:940``; ``GARCHBase.fit`` takes ``n_params``,
    ``_garch_base.py:1248``). Each needs a fit with GH innovations: the one measured,
    of the ArmaGarch model on the series below, took 45 s on mains and stopped with a
    ``ConvergenceWarning``. Those seven read the same ``n_shape_params``, so a repair
    there reaches them; the nearest wrong repair this test accepts corrects the nine
    properties and leaves the seven counts of the fits at four shape parameters.
    """
    reference, *moved = _gh_innovation_invariance()
    for c, scaled in zip((4.0, 0.25), moved, strict=True):
        _require(
            np.isfinite(reference) and abs(scaled / reference - 1.0) <= 1e-11,
            f"the log-likelihood at c = {c} is {scaled!r} against {reference!r} at "
            "c = 1: the standardised GH law is not invariant here",
        )
    eps = _gh_innovation_series()
    shape = _gh_innovation_shape(1.0)
    models = {
        "GARCH": (lambda: _gh_innovation_garch(1.0), 6, eps),
        "IGARCH": (
            lambda: IGARCH(
                p=1,
                q=1,
                residual_dist=gh,
                omega=0.05,
                alpha=[0.1],
                beta=[0.9],
                residual_params=shape,
            ),
            5,
            None,
        ),
        "GJR_GARCH": (
            lambda: GJR_GARCH(
                p=1,
                q=1,
                residual_dist=gh,
                omega=0.05,
                alpha=[0.05],
                gamma=[0.08],
                beta=[0.85],
                residual_params=shape,
            ),
            7,
            None,
        ),
        "EGARCH": (
            lambda: EGARCH(
                p=1,
                q=1,
                residual_dist=gh,
                omega=-0.05,
                alpha=[0.1],
                gamma=[-0.05],
                beta=[0.95],
                residual_params=shape,
            ),
            7,
            None,
        ),
        "TGARCH": (
            lambda: TGARCH(
                p=1,
                q=1,
                residual_dist=gh,
                omega=0.05,
                alpha_pos=[0.05],
                alpha_neg=[0.1],
                beta=[0.85],
                residual_params=shape,
            ),
            7,
            None,
        ),
        "QGARCH": (
            lambda: QGARCH(
                p=1,
                q=1,
                residual_dist=gh,
                omega=0.05,
                alpha=[0.1],
                psi=[0.1],
                beta=[0.85],
                residual_params=shape,
            ),
            7,
            None,
        ),
        "GARCH_M": (
            lambda: GARCH_M(
                p=1,
                q=1,
                residual_dist=gh,
                mu=0.1,
                lambda_m=0.5,
                omega=0.05,
                alpha=[0.09],
                beta=[0.88],
                residual_params=shape,
            ),
            8,
            None,
        ),
        "ARMA": (
            lambda: ARMA(
                p=1,
                q=0,
                residual_dist=gh,
                phi=jnp.array([0.4]),
                theta=jnp.zeros((0,)),
                mu=jnp.array(0.1),
                sigma_eps=jnp.array(0.9),
                residual_params=shape,
            ),
            6,
            0.1 + eps,
        ),
        "ArmaGarch": (
            lambda: ArmaGarch(
                (1, 0),
                GARCH,
                (1, 1),
                residual_dist=gh,
                phi=[0.4],
                theta=[],
                mu=0.1,
                var_params={"omega": 0.05, "alpha": [0.1], "beta": [0.85]},
                residual_params=shape,
            ),
            8,
            0.1 + eps,
        ),
    }
    build, identified, series = models[model]
    built = build()
    counted = built.n_params
    if series is None:
        assert counted == identified, (
            f"{model}(1, 1) with GH innovations: n_params {counted}, where the model "
            f"has {identified} identified parameters (three of the GH shape)"
        )
        return
    x = jnp.asarray(series)
    loglik = float(built.loglikelihood(x))
    _require_finite(loglik, f"the log-likelihood of the {model} model")
    k_aic = (float(built.aic(x)) + 2.0 * loglik) / 2.0
    k_bic = (float(built.bic(x)) + 2.0 * loglik) / float(np.log(series.size))
    assert (
        counted == identified
        and abs(k_aic - identified) <= 1e-6
        and abs(k_bic - identified) <= 1e-6
    ), (
        f"the {model} model with GH innovations: n_params {counted}, k {k_aic!r} from "
        f"aic and {k_bic!r} from bic, where the model has {identified} identified "
        "parameters (three of the GH shape)"
    )


@known_defect("N-77")
@pytest.mark.heavy
@pytest.mark.parametrize("seed", [6, 7])
def test_n_77_nig_mle_fit_maximum(seed):
    """The ``mle`` fit of the NIG law at its default budget against the maximum.

    N-77: ``nig.fit(method="mle")`` runs 100 projected Adam steps of rate 0.1 (the
    defaults of ``fit``, ``nig.py:392-393``; ``_fit_mle`` at ``nig.py:349``) and
    returns where they end, with no warning. On the two samples of row N-33 it ends
    0.011981 and 0.764570 below the maximums (−1055.992318 and −1084.134613), and
    with ``maxiter=1000`` it reaches both to 1e-6. That is not N-33's behaviour:
    the default ``em`` fit on the second sample still ends 0.787107 below with
    1,000 iterations, so its repair is not a larger or converging budget alone,
    while this fit needs only a budget that runs until it has converged. The
    correct fit is the maximum likelihood estimate, found and checked as in N-33's
    test: Nelder-Mead (SciPy, ``xatol`` and ``fatol`` 1e-10) on
    ``scipy.stats.norminvgauss`` (a = αδ, b = βδ, loc μ, scale δ), started at the
    sample's parameters and at the fit, at least as high as the former, with the
    library's log-density tied to SciPy's at the truth (relative 1e-8) and every
    log-likelihood computed with SciPy. The samples are N-33's: 500 draws at α = 1,
    β = 0.6, δ = 2.5, μ = 3, as μ + βW + √W·Z with W from NumPy's ``wald`` (mean
    δ/√(α² − β²), shape δ²), seeds 6 and 7, the 500 values of W first. Tolerance
    0.001: the fit with 1,000 steps is within 1e-6 of both maximums, and today's
    ends 11 and 764 times further away.
    """
    alpha, beta, delta, mu = 1.0, 0.6, 2.5, 3.0
    rng = np.random.default_rng(seed)
    w = rng.wald(delta / np.sqrt(alpha**2 - beta**2), delta**2, 500)
    x = mu + beta * w + np.sqrt(w) * rng.standard_normal(500)

    def loglik(p: np.ndarray) -> float:
        a, b, d, m = p
        if d <= 0.0 or a <= abs(b):
            return -np.inf
        return float(
            np.sum(scipy.stats.norminvgauss.logpdf(x, a * d, b * d, loc=m, scale=d))
        )

    law = {"alpha": alpha, "beta": beta, "delta": delta, "mu": mu}
    library = np.asarray(nig.logpdf(jnp.asarray(x), params=law), dtype=float).ravel()
    outside = scipy.stats.norminvgauss.logpdf(
        x, alpha * delta, beta * delta, loc=mu, scale=delta
    )
    _require(
        bool(np.allclose(library, outside, rtol=1e-8, atol=0.0)),
        "the library's log-density against scipy.stats.norminvgauss at the truth",
    )
    fitted = nig.fit(jnp.asarray(x), method="mle").params
    estimate = [float(fitted[k]) for k in ("alpha", "beta", "delta", "mu")]
    truth = loglik(np.array([alpha, beta, delta, mu]))
    maximum = _nelder_mead_maximum(loglik, [[alpha, beta, delta, mu], estimate])
    _require(
        np.isfinite(truth) and maximum >= truth,
        f"the outside maximum {maximum!r} is below the truth's {truth!r}",
    )
    observed = loglik(np.asarray(estimate))
    assert observed >= maximum - 0.001, (
        f"nig.fit(method='mle') on the sample of seed {seed}: {estimate}, "
        f"log-likelihood {observed!r}, {observed - maximum:+.6f} from the maximum "
        f"{maximum!r}"
    )


@known_defect("N-78")
@pytest.mark.parametrize(
    ("regression", "phi", "seed", "side"),
    [
        pytest.param("c", 0.0, 2, "below", id="level-white-noise-seed-2"),
        pytest.param("c", 0.95, 81, "above", id="level-ar1-seed-81"),
        pytest.param("ct", 0.0, 19, "below", id="trend-white-noise-seed-19"),
        pytest.param("ct", 0.95, 84, "above", id="trend-ar1-seed-84"),
    ],
)
def test_n_78_kpss_extrapolated_p_value(regression, phi, seed, side):
    """The p-value of ``kpss`` outside its four tabulated critical values.

    N-78: ``kpss`` takes its p-value from ``_interp_p_jit`` (``_unit_root.py:154-199``,
    called at ``:422``) with the four critical values it tabulates for the levels
    0.10, 0.05, 0.025 and 0.01, (0.347, 0.463, 0.574, 0.739) in the level case and
    (0.119, 0.146, 0.176, 0.216) in the trend case (``:121-137``): log-linear in
    (η, log p) between them, the outermost segment extended beyond them, and the
    result clipped to [1e-4, 0.99]. Outside the table the extended segment is not
    the p-value of the statistic.

    Correct, as the third-party libraries do it: the p-value that arch reports for
    the returned statistic, ``arch.unitroot.unitroot.kpss_crit(statistic, trend)``
    (arch, copyright Kevin Sheppard, used under its licence), which interpolates
    linearly in the quantiles of the statistic simulated with 100,000,000
    replications of 2,000 points, for p from 1e-4 to 1. statsmodels and R's tseries
    instead clip the p-value to [0.01, 0.10] with a warning, which leaves no value
    outside the table; arch's is taken. Tolerance: the precision rule of
    ``_agrees_to_precision`` with κ = 1, 32·eps relative: arch's value in all but
    the last one or two digits of float64. NaN does not pass, since arch gives a
    value at each statistic. arch is an oracle dependency, imported through
    ``require_oracle``.

    Each case calls ``kpss`` with every argument at its default but the
    regression, on 500 draws of NumPy's default generator: standard normals, or the
    AR(1) series y_t = 0.95·y_{t−1} + e_t from y_0 = e_0 of them. The statistic is
    checked to lie below the table's 10 % value (p near 0.5) or above its 1 % value
    (p near 0.001), and inside arch's table, so that arch does not clip. Today:

    * level, standard normals, seed 2: statistic 0.112905, p-value 0.405039 where
      arch gives 0.525754, 23 % low;
    * level, AR(1), seed 81: statistic 1.170373, p-value 9.1124e-4 where arch gives
      9.7245e-4, 6.3 % low;
    * trend, standard normals, seed 19: statistic 0.0557727, p-value 0.506918 where
      arch gives 0.498328, 1.7 % high;
    * trend, AR(1), seed 84: statistic 0.322392, p-value 8.7409e-4 where arch gives
      9.9812e-4, 12 % low.

    Each is at least 2.4e12 times the tolerance from arch's value, and both values
    are taken at the statistic the call returns, so the failure holds on every
    machine. arch's value equals, to the last digit, the linear interpolation of
    its table recomputed from the two bracketing rows.

    Two tests pin today's extrapolated value and change with the repair:
    ``TestInterpP::test_kpss_interp_bit_exact`` (``test_timeseries_diagnostics.py``,
    at statistics from −1 to 5) and the snapshot of
    ``test_armagarch_summary_snapshot`` (``test_timeseries_summary.py``: statistic
    0.03, p-value 0.6781).
    """
    # Imported here, not at the top: snippets that run in an interpreter of their own
    # import this module after copulax, and conftest refuses to load after copulax.
    from copulax.tests.conftest import require_oracle

    unitroot = require_oracle("arch.unitroot.unitroot")
    lowest, highest = {"c": (0.347, 0.739), "ct": (0.119, 0.216)}[regression]
    arch_highest = float(np.max(unitroot.kpss_critical_values[regression][:, 1]))
    draws = np.random.default_rng(seed).standard_normal(500)
    series = scipy.signal.lfilter([1.0], [1.0, -phi], draws)
    result = kpss(jnp.asarray(series), regression=regression)
    statistic = float(result["statistic"])
    p_value = float(result["p_value"])
    if side == "below":
        _require(
            0.0 < statistic < lowest,
            f"the statistic {statistic!r} is outside (0, {lowest})",
        )
    else:
        _require(
            highest < statistic < arch_highest,
            f"the statistic {statistic!r} is outside ({highest}, {arch_highest})",
        )
    expected = float(unitroot.kpss_crit(statistic, regression)[0])
    agree, tolerance = _agrees_to_precision(p_value, expected, 1.0)
    assert bool(agree), (
        f"kpss(regression={regression!r}) on {'the AR(1) series of ' if phi else ''}"
        f"500 standard normals (seed {seed}): statistic {statistic!r}, p-value "
        f"{p_value!r}, not within {float(tolerance):.3g} relative of arch's "
        f"{expected!r}"
    )


@known_defect("N-79")
def test_n_79_log_kv_small_order():
    """``log_kv`` at an argument below 1e-8, for orders below 1e-4.

    N-79: for v < 1e-4 and x < 1e-8, ``log_kv`` returns log(−log(x/2) − γ), the value
    of log K_0 (``_k0_branch``, ``special.py:140-142``; the docstring of
    ``_log_kv_small_x``, ``:114``, promises a relative error below 4e-8 for these
    orders): at x = 1e-9 it is off by 2.4e-9 at v = 1e-5, 6.0e-8 at 5e-5 and 1.95e-7
    at 9e-5, relative, and exact at v = 0. Row N-66 is the other small-argument
    regime, the quadrature for orders from 10 to 15, with its own code and its own
    repair. Correct: log K_v(x), here log(kve(v, x)) − x from ``scipy.special.kve``.
    A guard ties it to the two-term small-argument formula, exact to O(x²) and
    computed in NumPy, (π/2)·[(x/2)^{−v}/Γ(1 − v) − (x/2)^v/Γ(1 + v)]/sin(vπ)
    (relative 1e-12).

    Controls, through ``_require``, at x = 1e-9: ``log_kv`` at v = 0, where today's
    branch is exact, gives SciPy's value to 1e-14 (it is equal today), so the branch
    and its constant γ are at float64 accuracy and the error is the order alone; and
    at v = 1e-12 it gives SciPy's value to 1e-10 (equal today as well: K_v is even in
    v, DLMF 10.27.3, so there K_v and K_0 differ by a relative 7e-23). The second
    refuses a library that sends every 0 < v < 1e-4 to its next branch, which
    computes the two-term formula (``special.py:144-153``): the two terms cancel as
    v → 0, and that formula in ``jax.numpy`` is off by 5.6e-6 at v = 1e-12 and by
    3.9e-8 at 1e-10, relative. Orders between 1e-12 and the case's 9e-5 are not
    asserted: a boundary between the branches moved to 1e-8 passes the controls and
    the case and is off by 1.8e-10 at v = 1e-8, one moved to 1e-10 by 3.9e-8 at
    v = 1e-10.

    Today: 3.0368357013932 where log K_9e-5(1e-9) = 3.0368362941668. Tolerance:
    relative 1e-10 with ``atol=0.0``, far above the error of the two-term formula in
    ``jax.numpy`` at this order, 1.5e-13; today's error is 1,900 times as large.
    """
    v, x = 9e-5, 1e-9
    for order, tolerance in ((0.0, 1e-14), (1e-12, 1e-10)):
        control = float(log_kv(jnp.asarray(order), jnp.asarray(x)))
        reference = float(np.log(scipy.special.kve(order, x)) - x)
        _require(
            abs(control / reference - 1.0) <= tolerance,
            f"log_kv({order}, {x}) is {control!r} against SciPy's {reference!r}",
        )
    expected = float(np.log(scipy.special.kve(v, x)) - x)
    log_half = np.log(x / 2.0)
    log_t1 = -v * log_half - scipy.special.gammaln(1.0 - v)
    log_t2 = v * log_half - scipy.special.gammaln(1.0 + v)
    series = float(
        np.log(np.pi / 2.0)
        + log_t1
        + np.log1p(-np.exp(log_t2 - log_t1))
        - np.log(np.sin(v * np.pi))
    )
    _require(
        np.isfinite(expected) and abs(expected / series - 1.0) <= 1e-12,
        f"SciPy's log K_{v}({x}) = {expected!r} against the two-term formula "
        f"{series!r}",
    )
    observed = float(log_kv(jnp.asarray(v), jnp.asarray(x)))
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=1e-10,
        atol=0.0,
        err_msg=f"log_kv({v}, {x}) = {observed!r}, where log K_v(x) = {expected!r}",
    )


@known_defect("N-80")
@pytest.mark.parametrize("case", ["gh", "mvt-gh-d-2", "mvt-gh-d-3"])
def test_n_80_gh_information_criteria_count(case):
    """The parameter count in ``aic`` and ``bic`` of ``gh`` and ``mvt_gh``.

    N-80: ``Univariate.aic`` and ``bic`` take k = ``len(params)``
    (``_distributions.py:1006``, ``:1012``), 6 for ``gh``, and ``Multivariate.aic``
    and ``bic`` (``:1350``, ``:1356``) count through ``_get_num_params`` (``:1273``)
    over the scalars, vectors and symmetric matrix of ``MvtGH._classify_params``
    (``mvt_gh.py:91-99``), 3 + 2d + d(d + 1)/2 for ``mvt_gh``. The law is unchanged
    under (χ, ψ, γ, σ) → (cχ, ψ/c, γ/c, σ/√c), with Σ/c for ``mvt_gh``: if W is
    GIG(λ, χ, ψ) then cW is GIG(λ, cχ, ψ/c), and
    μ + γW + σ√W·Z = μ + (γ/c)(cW) + (σ/√c)√(cW)·Z. The family has one direction
    along which nothing changes, so it has 5 free parameters, and
    2 + 2d + d(d + 1)/2 in d dimensions (9 and 14 at d = 2 and 3), whatever names it
    carries. Row N-75 holds the fits; the project's decision of 19 December 2026
    keeps six public parameters, the fit returning the member with E[W] = 1, so
    ``len(params)`` stays 6 and ``aic`` and ``bic`` must count 5 for ``gh``. Row N-76
    is the same redundancy in the count of the time-series models with GH
    innovations, a count of its own in other code. Correct: k = 5 for ``gh`` and
    2 + 2d + d(d + 1)/2 for ``mvt_gh`` in ``aic`` and ``bic``.

    The test reads k back from the public methods as (aic + 2·LL)/2 and
    (bic + 2·LL)/log n, LL the public ``loglikelihood`` at the same parameters and
    data: today 6, 10 and 15 (to 1e-14), where the law has 5, 9 and 14. Tolerance on
    k: 1e-6, far above the rounding of that arithmetic and far below today's excess
    of 1. The guard is the invariance at the test's own parameters, since it is what
    makes the count wrong: the log-density at five points agrees at c = 4 and 0.25
    to 3.4e-16 (the guard requires 1e-10). The test is written in the six
    parameters, with the keys ``chi`` and ``psi`` and a guard that moves along
    (χ, ψ, γ, σ). Parameters: (λ, χ, ψ, μ, γ, σ) =
    (1.5, 0.8, 2.5, 0.2, 0.3, 1.2) for ``gh``; for ``mvt_gh`` the same λ, χ and ψ,
    μ = (0.2, −0.1, 0.05) and γ = (0.3, −0.2, 0.1) cut to d entries, and Σ with 1.44
    on the diagonal and 0.72 off it. Data: 200 draws of 0.2 + 1.2·N(0, 1), and 200
    rows of the d-variate normal law with covariance Σ, from NumPy's generator seeded
    0. Not asserted: the property ``gh.n_params``, 6, which promises the "Number of
    distribution parameters" (``_distributions.py:984-986``), and six is that number
    for a law written with six (``mvt_gh`` has no such property).
    """
    if case == "gh":
        family = gh
        params = {
            "lamb": 1.5,
            "chi": 0.8,
            "psi": 2.5,
            "mu": 0.2,
            "gamma": 0.3,
            "sigma": 1.2,
        }
        data = 0.2 + 1.2 * np.random.default_rng(0).standard_normal(200)
        points = jnp.asarray([-3.0, -0.7, 0.2, 1.1, 4.0])
        identified = 5
        n = data.size

        def moved(c: float) -> dict:
            return {
                **params,
                "chi": params["chi"] * c,
                "psi": params["psi"] / c,
                "gamma": params["gamma"] / c,
                "sigma": params["sigma"] / np.sqrt(c),
            }

    else:
        d = int(case[-1])
        family = mvt_gh
        sigma = 1.44 * (0.5 * np.ones((d, d)) + 0.5 * np.eye(d))
        params = {
            "lamb": jnp.asarray(1.5),
            "chi": jnp.asarray(0.8),
            "psi": jnp.asarray(2.5),
            "mu": jnp.asarray(np.array([0.2, -0.1, 0.05])[:d].reshape(d, 1)),
            "gamma": jnp.asarray(np.array([0.3, -0.2, 0.1])[:d].reshape(d, 1)),
            "sigma": jnp.asarray(sigma),
        }
        data = np.random.default_rng(0).multivariate_normal(
            np.zeros(d), sigma, size=200
        )
        points = jnp.asarray(data[:5])
        identified = 2 + 2 * d + d * (d + 1) // 2
        n = data.shape[0]

        def moved(c: float) -> dict:
            return {
                **params,
                "chi": params["chi"] * c,
                "psi": params["psi"] / c,
                "gamma": params["gamma"] / c,
                "sigma": params["sigma"] / c,
            }

    base = np.asarray(family.logpdf(points, params=params), dtype=float).ravel()
    for c in (4.0, 0.25):
        other = np.asarray(family.logpdf(points, params=moved(c)), dtype=float)
        _require(
            bool(np.all(np.isfinite(base)))
            and bool(np.allclose(other.ravel(), base, rtol=1e-10, atol=0.0)),
            f"the log-density at c = {c} is {other.ravel().tolist()} against "
            f"{base.tolist()}: the law is not invariant here",
        )
    x = jnp.asarray(data)
    loglik = float(family.loglikelihood(x, params=params))
    _require_finite(loglik, f"the log-likelihood of {case}")
    k_aic = (float(family.aic(x, params=params)) + 2.0 * loglik) / 2.0
    k_bic = (float(family.bic(x, params=params)) + 2.0 * loglik) / float(np.log(n))
    assert abs(k_aic - identified) <= 1e-6 and abs(k_bic - identified) <= 1e-6, (
        f"{case}: aic and bic count k = {k_aic!r} and {k_bic!r}, where the law has "
        f"{identified} free parameters"
    )


@known_defect("N-81")
def test_n_81_garch_m_forecast_variance():
    """The ``"variance"`` of the GARCH-M forecast, analytical and simulated.

    N-81: ``GARCH_M.forecast`` reports under ``"variance"`` the closed form
    E[σ²_{T+h}] with ``method="analytical"``, and with ``method="simulation"`` the
    variance of the simulated values (``garch_m.py:883``), which are paths of
    y_{T+h} = μ + λ_m σ²_{T+h} + σ_{T+h} z_{T+h} (``_roll_path``, ``:893-915``). By
    the law of total variance that is E[σ²_{T+h}] + λ_m² Var(σ²_{T+h}): the cross
    term vanishes because z is independent of σ and has mean 0. The method's
    docstring promises E[σ²] (``:838``), and by the project's decision of 11 December
    2026 the forecast's variance output is the conditional variance of the
    innovation at each step ahead, in the analytical and in the simulation method,
    so the simulated value must estimate E[σ²_{T+h} given the data to T] and agree
    with the analytical one within the Monte Carlo error. Rows D-4b-6a
    (``ARMA.forecast``) and D-4b-6b (``ArmaGarch.forecast``) are the same convention
    in the other two classes.

    The model, built from its parameters without a fit: GARCH-M(1, 1) with normal
    innovations, μ = 0.05, λ_m = 0.5, ω = 0.05, α = 0.09, β = 0.88. Its terminal
    state comes from ``terminal_state_from`` on 2,000 values simulated from the same
    model in NumPy (generator seeded 0, σ² = 1 at the start). At λ_m = 0.5 the filter
    is stable: the state it returns equals the series' own last ε² and σ² to 9e-16
    relative (the guard requires 1e-10). The control: the analytical value equals
    the closed form E[σ²_{T+1}] = ω + αε_T² + βσ_T²,
    E[σ²_{T+k}] = ω + (α + β)·E[σ²_{T+k−1}], at every step to 1e-10 (4.4e-16
    today), which shows that the closed form is the library's quantity. The
    simulation runs on 200,000 paths of pre-drawn uniforms (NumPy's generator seeded
    1, 20 steps), so nothing is random at run time. Today at h = 20 the analytical
    value is 1.750959 and the simulated one 1.923244, a gap of 0.17228, where
    λ_m² Var(σ²_{T+20}) over the same paths is 0.16797; the simulated value is
    outside the tolerance at 18 of the 20 steps, all but h = 1 and 2.

    Tolerance, at each step: four standard errors of the sample variance of the
    simulated values, from :func:`_simulated_variance_error` on the paths (0.03144
    at h = 20, 4 × 0.00786). It is wider than four standard errors of either
    estimator a correct repair may use: the mean of the simulated σ²_{T+20}
    (standard error 0.00183) and the sample variance of the simulated innovations
    ε_{T+20} (0.00639, E[σ²]·√((κ − 1)/N) with the measured kurtosis κ = 3.65). It
    is computed from what the simulation returns today, so it does not tighten when
    the repair changes the variance output, and on these uniforms both estimators
    lie within 0.53 of it at every step (measured, not asserted). Today's gap at
    h = 20 is 5.4 times the tolerance. No test of the suite pins today's simulated
    value: the snapshot store records it
    (``timeseries.GARCH_M/forecast/simulation/h=10/variance``, float64 and float32)
    and the suite's check of the store reruns ``stats.skew`` only;
    ``TestVariantForecastUniformParity`` (``test_timeseries_variance.py:3869`` and
    ``:3880``) checks the paths and the shape of the variance and passes after the
    repair.
    """
    mu, lambda_m, omega, alpha, beta = 0.05, 0.5, 0.05, 0.09, 0.88
    shocks = np.random.default_rng(0).standard_normal(2000)
    series = np.empty_like(shocks)
    variance, innovation = 1.0, 0.0
    for t, shock in enumerate(shocks):
        if t:
            variance = omega + alpha * innovation**2 + beta * variance
        innovation = np.sqrt(variance) * shock
        series[t] = mu + lambda_m * variance + innovation
    model = GARCH_M(
        p=1,
        q=1,
        residual_dist=normal,
        residual_params={},
        mu=mu,
        lambda_m=lambda_m,
        omega=omega,
        alpha=[alpha],
        beta=[beta],
    )
    state = model.terminal_state_from(jnp.asarray(series))
    recovered = np.array([float(state.eps_sq_lags[0]), float(state.var_lags[0])])
    own = np.array([innovation**2, variance])
    _require(
        bool(np.allclose(recovered, own, rtol=1e-10, atol=0.0)),
        f"the terminal state {recovered.tolist()} is not the series' own "
        f"{own.tolist()}: the filter is not stable here",
    )
    closed = np.empty(20)
    closed[0] = omega + alpha * recovered[0] + beta * recovered[1]
    for k in range(1, 20):
        closed[k] = omega + (alpha + beta) * closed[k - 1]
    analytical = jax.block_until_ready(model.forecast(20, last_state=state))
    reference = np.asarray(analytical["variance"], dtype=float)
    _require_finite(reference, "the analytical variance")
    _require(
        bool(np.allclose(reference, closed, rtol=1e-10, atol=0.0)),
        f"the analytical variance {reference.tolist()} is not the closed form "
        f"{closed.tolist()}",
    )
    uniforms = jnp.asarray(np.random.default_rng(1).uniform(size=(200000, 20)))
    simulated = jax.block_until_ready(
        model.forecast(20, method="simulation", u=uniforms, last_state=state)
    )
    paths = np.asarray(simulated["paths"])
    observed = np.asarray(simulated["variance"], dtype=float)
    _require_finite(paths, "the simulated values")
    tolerance = [4.0 * _simulated_variance_error(paths[:, k]) for k in range(20)]
    outside = [
        k + 1 for k in range(20) if not abs(observed[k] - reference[k]) <= tolerance[k]
    ]
    assert not outside, (
        f'GARCH_M forecast "variance": analytical {reference[19]:.6f} and simulation '
        f"{observed[19]:.6f} at h = 20, four standard errors {tolerance[19]:.5f}; "
        f"outside them at h = {outside}"
    )


def _arch_lm_design(eps: np.ndarray, lags: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the design and the regressand of the ARCH-LM regression.

    Written without the library: the regressand is the squared series less its mean,
    from index ``lags`` on, and the columns are 1, ε²_{t−1}, …, ε²_{t−lags}.

    Parameters
    ----------
    eps : numpy.ndarray
        The series.
    lags : int
        The number of lags.

    Returns
    -------
    tuple of numpy.ndarray
        The design and the regressand.
    """
    squares = np.asarray(eps, dtype=float) ** 2
    n = squares.size
    design = np.column_stack(
        [np.ones(n - lags)] + [squares[lags - k : n - k] for k in range(1, lags + 1)]
    )
    return design, (squares - squares.mean())[lags:]


def _arch_lm_statistic(eps: np.ndarray, lags: int) -> float:
    """Return the ARCH-LM statistic, written without the library.

    It is (n − lags)·R² of the regression of :func:`_arch_lm_design`, by least
    squares in float64.

    Parameters
    ----------
    eps : numpy.ndarray
        The series.
    lags : int
        The number of lags.

    Returns
    -------
    float
        The statistic.
    """
    design, target = _arch_lm_design(eps, lags)
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    resid = target - design @ coef
    total = target - target.mean()
    return float(target.size * (1.0 - (resid @ resid) / (total @ total)))


def _kpss_design(n: int, trend: bool) -> np.ndarray:
    """Return the design of the KPSS regression.

    Parameters
    ----------
    n : int
        The length of the series.
    trend : bool
        Whether the regression has the trend t = 1, …, n beside its constant.

    Returns
    -------
    numpy.ndarray
        The columns 1 and, with ``trend``, t.
    """
    columns = [np.ones(n), np.arange(1.0, n + 1.0)]
    return np.column_stack(columns if trend else columns[:1])


def _kpss_statistic(y: np.ndarray, lags: int, trend: bool) -> float:
    """Return the KPSS statistic, written without the library.

    The residuals e_t of y on :func:`_kpss_design` by least squares in float64, their
    partial sums S_t, the Bartlett long-run variance
    s² = γ̂_0 + 2 Σ_{j ≤ lags} (1 − j/(lags + 1)) γ̂_j with γ̂_j = Σ_t e_t e_{t+j}/n,
    and the statistic Σ S_t²/(n² s²).

    Parameters
    ----------
    y : numpy.ndarray
        The series.
    lags : int
        The bandwidth of the Bartlett kernel.
    trend : bool
        Whether the regression has a trend beside its constant.

    Returns
    -------
    float
        The statistic.
    """
    y = np.asarray(y, dtype=float)
    n = y.size
    design = _kpss_design(n, trend)
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    variance = (resid @ resid) / n
    for j in range(1, lags + 1):
        variance += 2.0 * (1.0 - j / (lags + 1.0)) * (resid[:-j] @ resid[j:]) / n
    return float(np.sum(np.cumsum(resid) ** 2) / (n * n * variance))


def _diagnostic_scale_case(
    function: str, size: float
) -> tuple[
    Callable[..., dict],
    np.ndarray,
    np.ndarray,
    Callable[[np.ndarray, int], float],
    Callable[[np.ndarray, int], np.ndarray],
]:
    """Return the pieces of a case of N-82.

    The series come from the 4,000 standard normals of NumPy's generator seeded 0:
    for ``arch_lm`` the first 500, times ``size``; for ``kpss`` with a trend the first
    ``size`` of them; for ``adf`` the AR(1) recursion from 0, with coefficient 0.5
    over the first 2,000 (``"adf-ct"``) or 0.2 over the first 500 (``"adf-c"``),
    times ``size``.

    Parameters
    ----------
    function : str
        ``"arch_lm"``, ``"kpss-ct"``, ``"adf-ct"`` or ``"adf-c"``.
    size : float
        The scale of the series, or its length for ``"kpss-ct"``.

    Returns
    -------
    tuple
        The library call; the control series, the same call's series without the
        cause (at unit scale, or 500 values for ``"kpss-ct"``); the series of the
        case; the statistic computed without the library, given a series at unit
        scale and the lag count; and the design of the regression, given the series
        of the case and the lag count.
    """
    draws = np.random.default_rng(0).standard_normal(4000)
    if function == "arch_lm":
        return (
            partial(arch_lm, lags=5),
            draws[:500],
            size * draws[:500],
            _arch_lm_statistic,
            lambda x, lags: _arch_lm_design(x, lags)[0],
        )
    if function == "kpss-ct":
        return (
            partial(kpss, regression="ct"),
            draws[:500],
            draws[: int(size)],
            partial(_kpss_statistic, trend=True),
            lambda x, lags: _kpss_design(x.size, True),
        )
    trend = function == "adf-ct"
    n, coefficient = (2000, 0.5) if trend else (500, 0.2)
    series = np.empty(n)
    level = 0.0
    for t, draw in enumerate(draws[:n]):
        level = coefficient * level + draw
        series[t] = level
    return (
        partial(adf, regression="ct" if trend else "c"),
        series,
        size * series,
        partial(_adf_trend_statistic, trend=trend),
        lambda x, lags: _adf_design(x, lags, trend)[0],
    )


@known_defect("N-82")
@pytest.mark.parametrize(
    ("function", "size", "precision"),
    [
        pytest.param("arch_lm", 5e-5, "float64", id="float64-arch-lm-c-5e-5"),
        pytest.param("arch_lm", 1e4, "float64", id="float64-arch-lm-c-1e4"),
        pytest.param("arch_lm", 1e-10, "float64", id="float64-arch-lm-c-1e-10"),
        pytest.param("adf-ct", 1e-4, "float64", id="float64-adf-ct-c-1e-4"),
        pytest.param(
            "kpss-ct",
            4000,
            "float32",
            id="float32-kpss-ct-n-4000",
            marks=pytest.mark.float32,
        ),
        pytest.param(
            "adf-c",
            1e-3,
            "float32",
            id="float32-adf-c-s-1e-3",
            marks=pytest.mark.float32,
        ),
        pytest.param(
            "arch_lm",
            1e-2,
            "float32",
            id="float32-arch-lm-c-1e-2",
            marks=pytest.mark.float32,
        ),
    ],
)
def test_n_82_regression_diagnostics_scale(function, size, precision):
    """The statistics of ``arch_lm``, ``adf`` and ``kpss`` on badly scaled columns.

    N-82: ``ols_fit`` forms the Gram matrix of the raw columns, X′X
    (``_ols.py:111``), and inverts it through ``safe_solve`` (``:123``), which
    returns NaN when the condition number exceeds 0.1/eps (``_se.py:88``,
    ``:129-130``): 4.5e14 in float64 and 838,861 in float32. ``arch_lm``
    (``_diagnostics.py:325``), ``adf`` (``_unit_root.py:280``) and ``kpss``
    (``:414``) solve their regressions through it, so a series whose columns differ
    in scale by enough gets a NaN statistic and a NaN p-value. None of the three
    statistics depends on the scale of the series. ARCH-LM: under ε → cε the
    regressand and every lag column are multiplied by c² and the intercept is
    unchanged, so the fitted values and the residuals are multiplied by c², and
    R² = 1 − RSS/TSS is unchanged. ADF: under y → cy the regressand and the columns
    y_{t−1} and Δy_{t−i} are multiplied by c and the constant and the trend are
    unchanged, so the coefficient on y_{t−1} is unchanged and its standard error,
    the residual standard deviation (times c) times the root of a diagonal entry of
    (X′X)⁻¹ (times 1/c), is too. KPSS: the residuals of y on (1, t) and their
    partial sums scale with c, and the statistic is their ratio. Correct: at every
    scale and length the statistic of the same series at unit scale, here from
    NumPy. One repair covers every case: ``ols_fit`` free of the scale of its
    columns, in both lines where it is not today, the condition test on the Gram
    matrix of the raw columns (``_ols.py:123``, ``_se.py:88``) and the floor under
    the total sum of squares in R² = 1 − RSS/max(TSS, 1e-30) (``_ols.py:132-133``).
    That floor is one of three of a kind, a variance floored at 1e-30 in a ratio that
    does not depend on the scale; rows N-83 (``kpss``, ``_unit_root.py:419``) and
    N-85 (``acf``, ``_diagnostics.py:104-105``) hold the other two.

    Cases, with the condition number of the Gram matrix over the threshold (each
    computed here in NumPy and required to be at least 10 times it, so that the
    cause is present on any machine; the library's own number, that of the Gram
    matrix it forms, agrees with it to three digits in every case). In float64, on
    the 500 standard normals of NumPy's generator seeded 0, ``arch_lm(c·z, lags=5)``
    at c = 5e-5 (160 times; the number goes with c⁻⁴ below unit scale, and the total
    sum of squares of the regressand, 8.2e-15, is far above the floor named above),
    c = 1e4 (571 times) and c = 1e-10 (1e25 times), where the statistic is
    7.5291245412 at unit scale; it is NaN at c = 1e-4 as well, at 10.0 times, too
    close to the guard for a case, and finite and within 2.2e-14 of that at c = 2e-4
    and 1e3, where the number is 0.627 and 0.0571 times the threshold. The third case
    holds until both lines of the repair are free of the scale: at c = 1e-10 the
    total sum of squares of the regressand is 1.3e-37, below the floor, and with the
    floor kept the library's solve with its condition test lifted in memory, like
    least squares on the scaled columns, gives 494.99994 of a possible 495, a
    rejection for white noise (7.5291245412 with the floor lifted as well).
    ``adf(c·y, regression="ct")`` at c = 1e-4 (23.9 times), y the AR(1) recursion
    with coefficient 0.5 over the first 2,000 standard normals of the same
    generator: the statistic is −8.0294452 at unit scale with the 26 lags the call
    chooses, and NaN at c = 2e-4 (5.98 times) as well. In float32:
    ``kpss(y, regression="ct")`` on the 4,000 normals at unit scale (25.4 times;
    finite at n = 500 and 700 and NaN from 800 on, at 6.36 times for n = 2,000 and
    14.3 for 3,000); ``adf(r, regression="c")`` on 500 returns of size 1e-3, the
    AR(1) recursion with coefficient 0.2 times 1e-3 (132 times; at size 1e-2, the
    size of daily returns, it is NaN as well, at 1.32 times, too close to the
    threshold for a case); ``arch_lm(c·z, lags=5)`` at c = 1e-2 (53 times).

    Expected value: the statistic from NumPy by least squares on the series at unit
    scale, :func:`_arch_lm_statistic`, :func:`_kpss_statistic` and
    :func:`_adf_trend_statistic` (with the lag count the call returns as
    ``used_lag``), which inverts the Gram matrix and is sound on the unscaled series
    (a QR form of the same t-ratio, which forms no Gram matrix, differs from it by
    9.3e-15 relative on the ADF series, and by 7.3e-15 for ARCH-LM). The control
    before each case: the same call on the series without its cause (at unit scale;
    for ``kpss`` the first 500 values) agrees with the same reference, to 1e-10 in
    float64 (exactly for ``arch_lm``, 3.1e-15 for ``adf``) and to 1e-4 in float32
    (6.6e-7 for ``kpss``, 1.46e-5 for ``adf``, 1.43e-6 for ``arch_lm``). Tolerance:
    1e-8 relative in float64 and 1e-4 in float32, as for N-20. What it has to cover
    is measured for one repair, at the cases' own scale with the library changed in
    memory: the solve of the raw-column Gram matrix kept and its condition test
    lifted, and at c = 1e-10 the floor under the total sum of squares lifted as
    well. That repair's error is at most 4.9e-14 in float64
    (``adf``; 1.5e-14 at c = 1e-10, and 0 for the other two ``arch_lm`` cases),
    which the tolerance exceeds 200,000 times, and at most 3.72e-5 in float32
    (``adf`` at size 1e-3; 1.03e-5 for ``arch_lm``, 1.06e-7 for ``kpss``), which it
    exceeds 2.6 times. The p-value, a function of the statistic (``chi2.sf``,
    MacKinnon's surface, the table of KPSS), is not asserted. Row N-20 holds one
    float32 case of this solve, ``adf`` with a trend at unit scale; the same repair
    turns it, and it is a row of its own only because it was registered first. One
    row for both precisions: one function, one repair. No test of the suite pins
    the NaN or a value at these scales;
    ``test_ols_near_singular_no_silent_finite_se``
    (``test_timeseries_standard_errors.py:565``) requires NaN for a design with two
    nearly collinear columns, which no rescaling of the columns makes well
    conditioned.
    """
    dtype = jnp.float64 if precision == "float64" else jnp.float32
    threshold = 0.1 / float(jnp.finfo(dtype).eps)
    tolerance = 1e-8 if precision == "float64" else 1e-4
    call, control, series, reference, design = _diagnostic_scale_case(function, size)
    checked = call(jnp.asarray(control, dtype=dtype))
    observed_control = float(checked["statistic"])
    expected_control = reference(control, int(checked["used_lag"]))
    _require(
        bool(
            np.isclose(
                observed_control,
                expected_control,
                rtol=1e-10 if precision == "float64" else 1e-4,
                atol=0.0,
            )
        ),
        f"{function} on the control series is {observed_control!r} against "
        f"{expected_control!r} from NumPy",
    )
    output = call(jnp.asarray(series, dtype=dtype))
    lags = int(output["used_lag"])
    columns = design(series, lags)
    condition = float(np.linalg.cond(columns.T @ columns))
    _require(
        condition >= 10.0 * threshold,
        f"the Gram matrix of the case has condition number {condition:.3e}, under "
        f"10 times the threshold {threshold:.4e}",
    )
    expected = reference(series if function == "kpss-ct" else control, lags)
    _require_finite(expected, "the statistic from NumPy")
    np.testing.assert_allclose(
        float(output["statistic"]),
        expected,
        rtol=tolerance,
        atol=0.0,
        err_msg=f"{function} statistic, {precision}, case {size:g}",
    )


@known_defect("N-83")
@pytest.mark.parametrize(
    "case",
    ["constant-kpss-level", "constant-kpss-ct", "scale-kpss-level-c-1e-16"],
)
def test_n_83_kpss_variance_floor(case):
    """``kpss`` where the long-run variance is below 1e-30.

    N-83: ``kpss`` divides by ``jnp.maximum(s2, 1e-30)``, s² the Bartlett estimate
    of the long-run variance (``_unit_root.py:419``). The statistic is a ratio that
    does not depend on the scale of the series: in the level case Σ S_t²/(n² s²),
    S_t the partial sums of the residuals, numerator and denominator are both
    multiplied by c² under y → cy, and so they are with a trend. On a constant
    series the residuals are 0 in either regression, and the statistic is 0/0.
    Correct: on a constant series NaN for the statistic and the p-value, or a
    refusal (the form of rows N-57 and N-72, and what ``adf`` and ``arch_lm`` return
    on the same input today); at any scale the value at unit scale. Row N-85 holds
    the floor of the same kind in ``acf`` (``_diagnostics.py:104-105``), from which
    ``pacf`` and ``ljung_box`` are computed, a line of another module with a repair
    of its own; row N-82 holds the third, the floor under the total sum of squares
    in R² (``_ols.py:132-133``).

    Constant cases, on 200 copies of 3.5, each accepting NaN or a raise (only the
    library call inside :func:`raised`), each after a control, the same call on the
    500 standard normals of NumPy's generator seeded 0 returning a finite statistic
    and p-value: ``kpss`` in the level case and with a trend. Today: 0 with p-value
    0.7952 in the level case; with a trend the residuals are rounding residue and
    not 0, the mechanism of row N-70, so the statistic is whatever the floor makes
    of them: on the machine that measured it 5.0879 with p-value 1e-4, a rejection
    of stationarity at the smallest p-value the function returns (0 and 0.99 for the
    constants 1 and 0), and on another machine possibly another finite value, 0
    included.

    Scale case: ``kpss`` of the 500 normals times 1e-16, against the statistic of
    the unscaled series from NumPy (:func:`_kpss_statistic` with the call's
    bandwidth), with the library's own value at unit scale required to agree with
    it to 1e-10 (6.7e-16 today): 0.0010206 today where the statistic is 0.10854576
    (the long-run variance is 9.4e-33; at 1e-14 the call is exact and at 1e-15 it is
    0.94 of the value). Tolerance 1e-8 relative: where the floor does not bind the
    library's value agrees with the unit-scale one to rounding (above), and today's
    is off by a factor of more than 100. A value is the only correct behaviour at
    this scale: a series of size 1e-16, with a long-run variance of 9.4e-33, lies
    far inside float64, so a NaN there would be a refusal by scale, the defect of
    row N-82, and a repair that keeps an absolute threshold and returns NaN below it
    fails here, as it should. No test of the suite pins a value on a constant series
    or at this scale.
    """
    z = np.random.default_rng(0).standard_normal(500)
    if case == "scale-kpss-level-c-1e-16":
        checked = kpss(jnp.asarray(z))
        reference = _kpss_statistic(z, int(checked["used_lag"]), trend=False)
        output = kpss(jnp.asarray(1e-16 * z))
        _require_finite(reference, "the statistic from NumPy")
        _require(
            bool(
                np.isclose(float(checked["statistic"]), reference, rtol=1e-10, atol=0.0)
            ),
            f"{case}: the call at unit scale gives {float(checked['statistic'])!r} "
            f"against {reference!r} from NumPy",
        )
        np.testing.assert_allclose(
            float(output["statistic"]),
            reference,
            rtol=1e-8,
            atol=0.0,
            err_msg=f"{case}: the statistic at unit scale is {reference!r}",
        )
        return
    call = {
        "constant-kpss-level": partial(kpss),
        "constant-kpss-ct": partial(kpss, regression="ct"),
    }[case]
    checked = call(jnp.asarray(z))
    control = np.array([float(checked["statistic"]), float(checked["p_value"])])
    _require(
        bool(np.all(np.isfinite(control))),
        f"{case}: the call on 500 standard normals gives {control.tolist()}",
    )
    constant = jnp.full(200, 3.5)
    returned: dict[str, dict] = {}

    def library_call() -> None:
        returned["result"] = jax.block_until_ready(call(constant))

    if raised(library_call, Exception):
        return
    result = returned["result"]
    value = np.array([float(result["statistic"]), float(result["p_value"])])
    assert bool(np.all(np.isnan(value))), (
        f"{case} on 200 copies of 3.5: {value.tolist()}, where the statistic is 0/0 "
        "(NaN, or a refusal)"
    )


# The samples of N-84's calls, each with its number of bootstrap replicates: 200
# standard normals with 99, for the lattice of the p-values, and the row's 200 uniform
# draws with 999, for the refit.
_N_84_REPLICATES = {"normal": 99, "uniform": 999}


@known_defect("N-84")
@pytest.mark.parametrize(
    "sample", ["normal", pytest.param("uniform", marks=pytest.mark.heavy)]
)
@pytest.mark.parametrize("gof_test", ["ks", "cvm"])
@pytest.mark.parametrize("fitter", ["univariate_fitter", "batch_univariate_fitter"])
def test_n_84_fitter_bootstrap_p_value(fitter, gof_test, sample):
    """The parametric-bootstrap p-values of the goodness-of-fit filter.

    N-84: ``univariate_fitter`` (``univariate_fitter.py:226``) and
    ``batch_univariate_fitter`` (``:345``) fit every candidate family to x (``:97``),
    call ``ks_test`` or ``cvm_test`` with the fitted parameters on the same x
    (``:103``), and keep the families whose p-value is at least
    ``significance_level`` (``:154``). The p-values (``_gof.py:110``, ``:206``) are
    those of the Kolmogorov and Cramér-von Mises statistics for a law fixed in
    advance. With the parameters estimated from the sample the statistic has another
    null law, so the filter removes a correctly specified family far less often than
    the level says: for 200 uniform draws (NumPy's generator seeded 259) the fitter
    reports p-values 0.0757 (Kolmogorov) and 0.0841 (Cramér-von Mises) for the normal
    family, whose p-values with the parameters estimated are 0.0005 and 0.00005 (over
    20,000 simulated samples, measured, not asserted). The project decided on 19
    December 2026 that both functions take an argument ``n_bootstrap``, the number
    of replicates of a parametric bootstrap, whose default 0 keeps today's p-values
    and whose docstring says that they assume known parameters; with
    ``n_bootstrap = B > 0`` each p-value is a parametric-bootstrap p-value.

    The test asserts two properties of such a p-value, with B replicates and k the
    number of replicates whose statistic is at least the sample's. The lattice
    (``sample="normal"``): the p-value is (1 + k)/(B + 1) for an integer k from 0 to
    B (the Monte Carlo p-value; Davison and Hinkley 1997, chapter 4), on 200 standard
    normals (NumPy's generator seeded 0) with B = 99. Their fixed-law p-values, 0.989
    and 0.962, times B + 1 are 98.9 and 96.2, no integers. The refit
    (``sample="uniform"``): on the uniform sample above with B = 999 the p-value is
    (1 + k)/(B + 1) with k at most 9, that is at most 0.01. A bootstrap that refits
    the parameters to each replicate draws k from the binomial law of 999 trials with
    the sample's p-value with the parameters estimated, so k ≥ 10 has probability
    1.6e-10 for the Kolmogorov statistic (1.1e-7 were that p-value 0.001) and 2.4e-20
    for Cramér-von Mises. A bootstrap that scores every replicate against the sample's
    fitted law without refitting, which also lies on the lattice and is the row's own
    defect, draws k from 999 trials with the fixed-law p-value, 0.0757 or 0.0841: k
    near 76 or 84, and k ≤ 9 with probability 3.4e-23 or 1.0e-26. Every call: the
    normal family alone, ``significance_level=0.0`` so that the family and its
    p-value are always reported, ``n_bootstrap=B`` and the key
    ``jax.random.PRNGKey(0)`` passed as ``key``, the library's name for the key of
    its random draws; ``batch_univariate_fitter`` takes the sample as one column.
    Today the call refuses the argument with ``TypeError``, which is today's
    failure. Tolerance: (B + 1)·p agrees with the nearest integer in all but the last
    one or two digits of float64 (:func:`_agrees_to_precision`, κ = 1: one division
    and one multiplication). The ``uniform`` cases are heavy: once the argument
    exists, each call fits the family 1,000 times. The ``normal`` cases keep the
    light tier, which follows measured cost: today they fail at the call in about
    0.2 s. With ``n_bootstrap`` they refit 99 times (a warm call of the fitter takes
    about 2.5 s), so the commit that repairs the row measures them again and moves
    them to the heavy tier if they pass 5 s.

    Not asserted: the default ``n_bootstrap=0``, which keeps today's p-values; the
    sentence of the docstring; the convention (1 + k)/(B + 1), which is the test's
    reading of a parametric-bootstrap p-value (k/B, also in use, fails the lattice);
    and whether a family whose null law does not depend on its parameters, such as
    the normal family, may take an exact table in place of replicates, which is
    open.
    """
    if sample == "normal":
        draws = np.random.default_rng(0).standard_normal(200)
    else:
        draws = np.random.default_rng(259).uniform(size=200)
    replicates = _N_84_REPLICATES[sample]
    largest = replicates + 1 if sample == "normal" else 10
    data = jnp.asarray(draws if fitter == "univariate_fitter" else draws[:, None])
    function = {
        "univariate_fitter": univariate_fitter,
        "batch_univariate_fitter": batch_univariate_fitter,
    }[fitter]
    key = jax.random.PRNGKey(0)
    returned: dict[str, object] = {}

    def library_call() -> None:
        returned["value"] = function(
            data,
            distributions=[normal],
            gof_test=gof_test,
            significance_level=0.0,
            n_bootstrap=replicates,
            key=key,
        )

    assert not raised(library_call, TypeError), (
        f"{fitter} refuses n_bootstrap={replicates} and key with TypeError"
    )
    value = returned["value"]
    _, results = value if fitter == "univariate_fitter" else value[0]
    p_values = [
        float(np.asarray(result["gof"]["p_value"]))
        for result in results
        if result["dist"].name == "Normal"
    ]
    _require(
        len(p_values) == 1,
        f"{fitter} reports {len(p_values)} results for the normal family",
    )
    scaled = p_values[0] * (replicates + 1)
    nearest = float(np.round(scaled)) if np.isfinite(scaled) else 1.0
    agree, tolerance = _agrees_to_precision(scaled, nearest, 1.0)
    assert bool(agree) and 1.0 <= nearest <= largest, (
        f"{fitter}, {gof_test}, the {sample} sample, n_bootstrap={replicates}: "
        f"p-value {p_values[0]!r}, which times {replicates + 1} is {scaled!r}, not an "
        f"integer from 1 to {largest} (relative tolerance {float(tolerance):.2e})"
    )


def _autocorrelations(y: np.ndarray, lags: int) -> np.ndarray:
    """Return the sample autocorrelations at lags 0 to ``lags``, without the library.

    γ̂(k) = Σ_t (y_t − ȳ)(y_{t+k} − ȳ)/n, the biased estimate, and ρ(k) = γ̂(k)/γ̂(0).

    Parameters
    ----------
    y : numpy.ndarray
        The series.
    lags : int
        The largest lag.

    Returns
    -------
    numpy.ndarray
        ρ(0), …, ρ(lags).
    """
    centred = np.asarray(y, dtype=float) - np.mean(y)
    n = centred.size
    gamma = np.array([centred[: n - k] @ centred[k:] / n for k in range(lags + 1)])
    return gamma / gamma[0]


@known_defect("N-85")
@pytest.mark.parametrize(
    "case",
    [
        "constant-acf",
        "constant-pacf",
        "constant-ljung-box",
        "scale-ljung-box-squares-c-1e-8",
    ],
)
def test_n_85_acf_variance_floor(case):
    """``acf``, ``pacf`` and ``ljung_box`` where γ̂(0) is below 1e-30.

    N-85: ``acf`` divides by ``jnp.maximum(gamma[0], 1e-30)``
    (``_diagnostics.py:104-105``), whose docstring says that "entry ``0`` is
    identically ``1.0`` by definition"; ``ljung_box`` and ``pacf`` are computed from
    ``acf``. Each statistic is a ratio that does not depend on the scale of the
    series: γ̂(k) and γ̂(0) are both multiplied by c² under y → cy, in
    ρ(k) = γ̂(k)/γ̂(0) and in the Ljung-Box statistic, a function of the ρ(k). On a
    constant series every γ̂(k) is 0, and each statistic is 0/0. Correct: on a
    constant series NaN for the statistic and the p-value, or a refusal (the form of
    rows N-57 and N-72, and what ``arch_lm`` returns on the same input today); at
    any scale the value at unit scale. Row N-83 holds the floor of the same kind in
    ``kpss`` (``_unit_root.py:419``), a line of another module with a repair of its
    own; row N-82 holds the third, the floor under the total sum of squares in R²
    (``_ols.py:132-133``).

    Constant cases, on 200 copies of 3.5, each accepting NaN or a raise (only the
    library call inside :func:`raised`), each after a control, the same call on the
    500 standard normals of NumPy's generator seeded 0 returning finite values:
    ``acf`` at lags 1 to 3, ``pacf`` at lags 1 to 3 and ``ljung_box`` with 10 lags
    (statistic and p-value). Entry 0 of ``acf`` and of ``pacf`` may be 1, by the
    docstrings' definition, or NaN, as 0/0; the test accepts both. Today: ``acf``
    (0, 0, 0, 0), lag 0 included; ``pacf`` (1, 0, 0, 0); ``ljung_box`` 0 with
    p-value 1.

    Scale case: ``ljung_box`` of the squares of the 500 normals times 1e-8, the
    usual check for ARCH effects, against the statistic of the unscaled squares from
    NumPy (:func:`_autocorrelations`), with the library's own value at unit scale
    required to agree with it to 1e-10 (6.7e-16 today): 0.0072078 with p-value
    1 − 5e-15 today where the statistic is 10.511156 with p-value 0.3968 (γ̂(0) of
    the squares is 2.6e-32). Tolerance 1e-8 relative: where the floor does not bind
    the library's value agrees with the unit-scale one to rounding (above), and
    today's is off by a factor of more than 1,400. A value is the only correct
    behaviour at this scale: squares of size 1e-16, with γ̂(0) = 2.6e-32, lie far
    inside float64, so a NaN there would be a refusal by scale, the defect of row
    N-82, and a repair that keeps an absolute threshold and returns NaN below it
    fails here, as it should. ``pacf`` has a floor of its own on the
    prediction-error ratio (``_diagnostics.py:183``), a pure number; on the
    alternating series 1, −1, … of 200 values the ratio stays at 0.009975 and the
    call equals the Durbin-Levinson recursion in NumPy exactly, so that floor is not
    part of this row. No test of the suite pins a value on a constant series or at
    this scale.
    """
    z = np.random.default_rng(0).standard_normal(500)
    if case == "scale-ljung-box-squares-c-1e-8":
        checked = ljung_box(jnp.asarray(z**2), 10)
        rho = _autocorrelations(z**2, 10)[1:]
        reference = float(500 * 502 * np.sum(rho**2 / (500 - np.arange(1, 11))))
        output = ljung_box(jnp.asarray((1e-8 * z) ** 2), 10)
        _require_finite(reference, "the statistic from NumPy")
        _require(
            bool(
                np.isclose(float(checked["statistic"]), reference, rtol=1e-10, atol=0.0)
            ),
            f"{case}: the call at unit scale gives {float(checked['statistic'])!r} "
            f"against {reference!r} from NumPy",
        )
        np.testing.assert_allclose(
            float(output["statistic"]),
            reference,
            rtol=1e-8,
            atol=0.0,
            err_msg=f"{case}: the statistic at unit scale is {reference!r}",
        )
        return
    call = {
        "constant-acf": partial(acf, lags=3),
        "constant-pacf": partial(pacf, lags=3),
        "constant-ljung-box": partial(ljung_box, lags=10),
    }[case]

    def values(result: dict | jax.Array) -> np.ndarray:
        if isinstance(result, dict):
            return np.array([float(result["statistic"]), float(result["p_value"])])
        return np.asarray(result, dtype=float)

    control = values(call(jnp.asarray(z)))
    _require(
        bool(np.all(np.isfinite(control))),
        f"{case}: the call on 500 standard normals gives {control.tolist()}",
    )
    constant = jnp.full(200, 3.5)
    returned: dict[str, dict | jax.Array] = {}

    def library_call() -> None:
        returned["result"] = jax.block_until_ready(call(constant))

    if raised(library_call, Exception):
        return
    value = values(returned["result"])
    if case == "constant-ljung-box":
        correct = bool(np.all(np.isnan(value)))
    else:
        correct = bool(np.all(np.isnan(value[1:]))) and (
            value[0] == 1.0 or bool(np.isnan(value[0]))
        )
    assert correct, (
        f"{case} on 200 copies of 3.5: {value.tolist()}, where the statistic is 0/0 "
        "(NaN, or a refusal)"
    )


@known_defect("N-86")
@pytest.mark.parametrize(
    ("precision", "nu", "sigma", "q"),
    [
        pytest.param(
            "float32",
            0.5,
            1.0,
            4e-4,
            id="float32-t0.5-q4e-4",
            marks=pytest.mark.float32,
        ),
        pytest.param(
            "float32",
            5.0,
            1000.0,
            0.01,
            id="float32-t5-s1000-q0.01",
            marks=pytest.mark.float32,
        ),
        pytest.param(
            "float32",
            5.0,
            1000.0,
            0.001,
            id="float32-t5-s1000-q0.001",
            marks=pytest.mark.float32,
        ),
        pytest.param("float64", 5.0, 1000.0, 0.01, id="t5-s1000-q0.01"),
        pytest.param("float64", 5.0, 1000.0, 0.001, id="t5-s1000-q0.001"),
    ],
)
def test_n_86_brent_quantile_resolution(precision, nu, sigma, q):
    """The Student-t quantile on the Brent path, inside the bracket.

    N-86: the Brent path solves F(x(t)) = q for t and returns x(t) = tan(πt/2)
    (``_map_ninfinf`` of quadax, through ``_tspace_to_x``, ``_ppf.py:79-82``), so
    every value it can return is the tangent of an angle the working precision
    holds. Near ±π/2 those angles are 2.2e-16 apart in float64 and 1.19e-7 in
    float32 (the spacing of t·π in [2, 4), halved), and since π/2 − |πt/2| is about
    1/|x|, neighbouring values of x lie that spacing times |x| apart, relatively: in
    float32 7.6 % near 6.4e5 and 7.0e-4 near 5,900, in float64 1.3e-12 near 5,900.
    Correct: scipy's quantile within the precision rule
    of ``_agrees_to_precision``, |x − x_ref| ≤ 32·max(1, κ)·eps·|x_ref| with
    κ = q / (|x_ref|·f(x_ref)) from scipy's density: the quantile in all but the
    last one or two digits of the precision. NaN does not pass: each quantile lies
    inside the bracket, so the solver can reach it (B2-2 is the row of the
    quantiles beyond the bracket). The references equal
    σ·sign(q − ½)·√(ν(1/b − 1)), b = I⁻¹(ν/2, ½; 2·min(q, 1 − q)) the inverse of
    the regularised incomplete beta function, to 5.4e-16 relative.

    The cases, μ = 0 in each, and today's values:

    * float32, ν = 0.5, σ = 1, q = 4e-4: −664,006.5 where the quantile is
      −642,806.97 (κ = 2.00, tolerance 7.6e-6 relative), relative 3.30e-2. The
      quantile lies inside the float32 bracket, whose lower end gives −664,006.5
      with a cdf of 3.9356e-4, below q. In float64 the same call returns
      −642,822.0, 2.3e-5 off, because there the quantile lies beyond the bracket
      (B2-2).
    * ν = 5, σ = 1000, q = 0.01 and 0.001 (quantiles −3,364.929998907218 and
      −5,893.42953135601; κ = 0.272 and 0.224, so the tolerance is 32·eps): in
      float32 −3,365.3596 and −5,892.3936, relative 1.28e-4 and 1.76e-4, 33.5 and
      46.1 times the tolerance of 3.8e-6; in float64 −3,364.929998906683 and
      −5,893.4295313565035, relative 1.59e-13 and 8.38e-14, 22.4 and 11.8 times
      the tolerance of 7.1e-15. At σ = 1 the same path is within the tolerance in
      float64 (at most 3.7e-15 relative at q = 0.001 to 0.99), so the error is the
      resolution of the map at large |x|, not the solver's stopping rule.

    The failure holds on every machine. For each case the tangents of the nine
    angles of the working precision nearest the root, computed by JAX and by NumPy
    (equal in every case), are at least the multiples of the tolerance above from
    the quantile, the value returned today being the nearest of them; since the
    tangent is monotone, no angle farther out comes closer. A machine whose tangent
    differs from these in the last place (2.2e-16 or 1.2e-7 relative, 0.03 of the
    tolerance) changes none of this.
    """
    params = {"nu": nu, "mu": 0.0, "sigma": sigma}
    held = jnp.asarray([q]).dtype
    _require(
        held == jnp.dtype(precision),
        f"the probability is held as {held}, not {precision}",
    )
    law = scipy.stats.t(nu, loc=0.0, scale=sigma)
    expected = float(law.ppf(q))
    _require_finite(expected, "scipy's quantile")
    condition = q / (abs(expected) * float(law.pdf(expected)))
    observed = _brent_quantile(student_t, q, params)
    agree, tolerance = _agrees_to_precision(observed, expected, condition)
    assert bool(agree), (
        f"ppf(brent=True) of {student_t.name} {params} at q = {q!r} in {precision}: "
        f"observed {observed!r}, relative error {abs(observed / expected - 1.0):.3g}, "
        f"not within {float(tolerance):.3g} of {expected!r}"
    )


# N-87: case -> (v, x, log K_v(x), κ). log K_v(x) is the trapezoid sum of
# ``_scaled_bessel_k`` carried out in 60-digit decimal arithmetic, rounded to float64;
# κ = (|v·∂log K/∂v| + |x·∂log K/∂x|)/|log K| from central differences of that sum.
_N_87_POINTS = {
    "quadrature-x-0.05": (-0.75, 0.05, 2.263608287372232, 1.2232),
    "quadrature-x-1e-3": (0.75, 1e-3, 5.2107675092680505, 1.0817),
    "quadrature-x-5e-6": (0.25, 5e-6, 3.8175403817876, 0.6371),
    "series-v-1": (1.0, 5e-6, 12.206072645369899, 1.0914),
    "series-v-0.125": (0.125, 1.2e-6, 3.08433049125351, 0.3209),
}

# N-87: the control point, in the same form.
_N_87_CONTROL = (-0.75, 1.821, -1.825352049395199, 1.4400)


@known_defect("N-87")
@pytest.mark.parametrize("case", list(_N_87_POINTS))
def test_n_87_log_kv_small_argument(case):
    """``log_kv`` at small argument for orders up to 3.

    N-87: for orders below 15, ``_log_kv_single`` (``special.py:347``) takes the
    small-argument series ``_log_kv_small_x`` (``special.py:105``; two terms for
    |v| < 1, one for |v| ≥ 1) below max(1e-8, 1e-5·|v|), and the 64-node
    Gauss-Legendre quadrature ``_log_kv_legendre`` (``special.py:272``) from there to
    max(40, 2v² + 20). Both miss float64 precision at small argument. Over the orders
    |v| = 0, 0.125, …, 3 and 32 arguments from 1e-7 to 0.3, 398 of the 800 values
    miss the tolerance below, the largest error on that grid 2.8e-7 in log K_v(x),
    1.0e7 times the tolerance, at (0.25, 5.3e-6); at the test's own case
    (0.25, 5e-6), off the grid, it is 3.1e-7. Order 0 misses nowhere, and for x
    from 0.3 to 6 every order from −3 to 2.5 agrees within 6 eps. Row N-66 is the
    same quadrature at orders from 10 to 15, and row N-79 the series' branch for
    orders below 1e-4.

    Correct: log K_v(x) to float64 precision, by the project's rule of 18 and 19
    December 2026 that every value agree with its reference to working precision.
    The references are constants (``_N_87_POINTS``): log K_v(x) is the sum of
    :func:`_scaled_bessel_k` carried out in 60-digit decimal arithmetic, which
    halving the step moves by less than 1e-57 and which agrees with the closed forms
    of K at the orders 1/2, 3/2 and 5/2 to 5e-59 at arguments from 1.2e-6 to 50,
    rounded to float64; κ is the relative condition number of log K_v(x) in (v, x),
    from central differences of the same sum. A guard ties each constant to the
    float64 sum of :func:`_scaled_bessel_k` (within 0.9 eps today). SciPy's ``kv``
    is within 5.1 eps of the constants at these points but 132 eps off at the
    control point, so it is not the reference. The control, (−0.75, 1.821), on the
    quadrature, where the library agrees within 0.7 eps, checks that the session's
    constants are at float64 accuracy (row B3-1).

    Today (the error in log K_v(x), and its multiple of the tolerance):
    1.3e-13 (571 eps, 6.45 times) at (−0.75, 0.05), 4.4e-11 (1,090 times) at
    (0.75, 1e-3) and 3.1e-7 (1.1e7 times) at (0.25, 5e-6), on the quadrature;
    1.6e-10 (1,690 times) at (1, 5e-6) and 4.1e-13 (18.9 times) at (0.125, 1.2e-6),
    on the series. Tolerance: :func:`_agrees_to_precision`, κ from 0.32 to 1.22.
    """
    eps = float(np.finfo(np.float64).eps)
    control_v, control_x, control_expected, control_condition = _N_87_CONTROL
    control = float(log_kv(jnp.asarray(control_v), jnp.asarray(control_x)))
    control_agree, _ = _agrees_to_precision(
        control, control_expected, control_condition
    )
    _require(
        bool(control_agree),
        f"log_kv({control_v}, {control_x}) is {control!r} against "
        f"{control_expected!r}: the session's Bessel constants are not at float64 "
        "accuracy (row B3-1), or the quadrature has lost precision at moderate "
        "argument",
    )
    v, x, expected, condition = _N_87_POINTS[case]
    independent = math.log(_scaled_bessel_k(v, x, _bessel_k_step(x))) - x
    _require(
        abs(independent - expected) <= 4.0 * eps * max(1.0, abs(expected)),
        f"log K_{v}({x}): the constant {expected!r} against the float64 sum "
        f"{independent!r}",
    )
    observed = float(log_kv(jnp.asarray(v), jnp.asarray(x)))
    agree, tolerance = _agrees_to_precision(observed, expected, condition)
    assert bool(agree), (
        f"log_kv({v}, {x}) = {observed!r}, where log K_v(x) = {expected!r}: off by "
        f"{abs(observed - expected):.3g}, relative tolerance {float(tolerance):.3g} "
        f"(κ = {condition})"
    )
