"""The cases recorded for the library's public objects, and the inputs they read.

A :class:`Case` names one call of a public method or function: the object it belongs
to, an identifier unique within that object, the method, the tier, whether the case is
portable, and its arguments as plain data.  :func:`all_cases` lists every case and
:func:`input_recipes` says how each input the cases read is built.  Nothing here
imports JAX or a numerical module of the library: the command that records and checks
the cases (``python -m copulax.tests._snapshots``) reads this module in a process that
never computes, and the driver (:mod:`copulax.tests._snapshots.driver`) evaluates the
cases in child processes of its own.

Objects
-------
An object is named by its namespace under ``copulax`` and its exported name, such as
``"univariate.gamma"``, ``"multivariate.corr"`` or ``"preprocessing.DataScaler"``; the
two names that ``copulax`` itself exports are ``"load"`` and ``"get_random_key"``.  A
distribution family is named by its instance (``"univariate.gamma"``), never by its
class: the class has the same methods, and the store refuses two object names that
differ only in letter case.  For an exported function the method is ``"__call__"``.

Arguments
---------
``Case.args`` holds plain data only, so that :func:`json.dumps` accepts it.  The driver
reads these keys:

``"call"``
    The positional arguments, a list of items.
``"kwargs"``
    The keyword arguments, a mapping of names to items.
``"grad"``
    Present in a gradient case: ``{"wrt": <position or keyword>}``, optionally with
    ``"part"``, the key of the parameter mapping that is differentiated (such as
    ``"copula"``), and ``"name"``, the output name of a gradient with respect to one
    array.  The case records :func:`jax.grad` of the summed result of the method with
    respect to that argument.
``"scaler"`` and ``"x"``
    In a case of :class:`~copulax.preprocessing.DataScaler`: the keyword arguments of
    the constructor, and the data.
``"fit"``
    The only key of a fit case: the name of the fit configuration it runs (see Fits
    below).  The case records every leaf of the fitted parameters under
    ``params``, the log-likelihood of the data under them as ``loglikelihood``, and
    the convergence fields of the fitted object under ``convergence``.
``"fitted"``
    In a case of a method of a fitted object: the name of the configuration whose
    fitted object the method is called on, beside ``"call"`` and ``"kwargs"``.

An item is a literal (a number, a string, a boolean or ``None``), a list of items,
which is passed as a tuple, or a mapping with one of these keys:

``{"$input": name}``
    A stored input, converted with ``jax.numpy.asarray``.  An added
    ``"$take": [i, ...]`` selects those indices along the first axis first.
``{"$params": name}``
    A parameter mapping rebuilt from the stored inputs under ``name``.
``{"$key": seed}``
    ``jax.random.PRNGKey(seed)``.
``{"$object": obj}``
    Another public object, such as the distribution passed to ``ks_test``.
``{"$function": path}``
    A function named by its import path, such as ``"jax.numpy.arcsinh"``.
``{"$fitted": name}``
    The fitted object of the fit configuration ``name`` of the case's object.  An
    added ``"$attribute": attr`` takes that attribute of it instead, such as the
    fitted parameters a warm start begins from.  An added ``"$method": m`` with
    ``"$call": [items, ...]`` calls that method of it instead, and an added
    ``"$output": key`` takes one entry of the mapping the method returns, such as the
    residuals another model is fitted to.  The item is resolved inside the call that
    the case records, after the configuration is made, so that an exception of the
    fit is the outcome of the case.

The names in items are relative to the case's object: ``{"$input": "grid/p0"}`` in a
case of ``univariate.gamma`` reads the stored input ``univariate.gamma/grid/p0``.

Fits
----
A fit configuration is one call of a ``fit``, ``fit_copula`` or ``fit_marginals``
method, on stored data or on what another configuration's fitted object returns, named
within its object, such as ``"fit.em"`` of ``"univariate.gh"``;
:func:`fit_configurations` lists them.  The driver makes each
configuration at most once per child process, when the first selected case needs it,
after the configurations it needs, and every case that needs it reuses the fitted
object.  When the fit raises, every case that needs it raises the same exception.  A
configuration of a time series model names the constructor's arguments, and the
cases of the methods of a fitted model call the configuration made with the default
mode of ``init``.

Which values of an option of a fit, or of ``univariate_fitter`` and
``batch_univariate_fitter``, are recorded depends on what the option does:

- ``method``, and ``init`` of a time series model: every value of
  ``_supported_methods`` has a configuration of its own, or a line in
  :data:`EXEMPT_VALUES` with the reason it has none.
- An option whose values select code inside the callable itself: every value has a
  case, the other arguments at their defaults.  These are ``metric``, ``gof_test``
  and ``distributions`` of ``univariate_fitter`` (:data:`FITTER_OPTIONS`), recorded
  on the sample of the normal family.
- An option that a fit hands on unchanged to ``multivariate.cov`` or
  ``multivariate.corr`` (:data:`ESTIMATOR_OPTIONS`): its default and one other value,
  ``"spearman"``, for each recorded value of ``method``, on the data of dimension 2.
  The estimator's own cases pin what each of its names computes; the fit's case pins
  that the option reaches the estimator, or that it does not: under ``method="em"``
  the fits of ``mvt_gh`` and ``mvt_skewed_t`` ignore ``cov_method`` and start from
  Pearson's covariance (N-29, an open question of ``UNDECIDED`` in
  ``test_known_defects.py``), so their two records there are equal.
- ``batch_univariate_fitter`` takes the three options of ``univariate_fitter`` and
  builds on the same code, where each value is recorded on its own: beside its
  default case it has one in which all three take a value other than the default
  (:data:`BATCH_FITTER_OPTIONS`), which pins that they reach the fitting code.
- An argument without a fixed set of values, such as a learning rate, a number of
  iterations or a significance level, stays at its default.

A case id names the value of an option as ``option=value``.  It holds no whitespace:
a space in a value is written as an underscore (``distributions=common_discrete``),
and the arguments hold the value itself.

Inputs
------
Every array the library computes on is a stored input, built once in float64 and frozen
in ``inputs.npz``, or comes from a fitted object of the case's own object (see Fits
above); each object has inputs of its own, named ``"<obj>/<what>"``.
Options (sizes, lags, dimensions, seeds, method names, flags, and the quantile options
of ``DataScaler``) are literals in the arguments.  :func:`input_recipes` maps the name
of each input to its recipe, plain data that the driver carries out; a parameter
mapping is stored as one array per leaf under its name, the distributions of a copula's
margins as their names.

Tables
------
:data:`EXEMPT` lists the public methods that have no case, each with its reason, and
:data:`EXEMPT_VALUES` the values of ``_supported_methods`` that no fit configuration
records, each with its reason.
:data:`EXPECTED_ERRORS` and :data:`EXPECTED_DTYPES` list the cases whose recorded
outputs are an exception, or floating arrays of another precision than the working
one, so that a mistake of the driver cannot be recorded as the library's behaviour.
:data:`DROPPED` lists the cases removed because they were too slow, too large or not
reproducible.
"""

import copy
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DROPPED",
    "EXEMPT",
    "EXEMPT_VALUES",
    "EXPECTED_DTYPES",
    "EXPECTED_ERRORS",
    "FIT_FUNCTIONS",
    "TIERS",
    "TWO_STAGE_FUNCTIONS",
    "Case",
    "affine_map",
    "all_cases",
    "case_configurations",
    "case_references",
    "configuration_dependencies",
    "fit_configurations",
    "in_tier",
    "input_group",
    "input_present",
    "input_recipes",
    "needed_configurations",
    "recipe_dependencies",
    "required_inputs",
    "rescale_params",
]

#: The tiers a case can belong to: evaluation of a method from given inputs, or a fit
#: and the methods of what it returns.  The fit tier is compared in exact mode only,
#: in the environment that recorded it: none of its cases is portable.
TIERS: tuple[str, ...] = ("eval", "fit")


@dataclass(frozen=True)
class Case:
    """One recorded call of a public method or function.

    Attributes
    ----------
    obj : str
        The object, such as ``"univariate.gamma"`` or ``"timeseries.acf"``.
    case_id : str
        Unique within ``obj``, such as ``"logpdf/p1"``.  It may contain ``/``, and
        holds no whitespace.
    method : str
        The public method the case calls, or ``"__call__"`` for a function.
    tier : str
        ``"eval"`` or ``"fit"``.
    portable : bool
        Whether the outputs may be compared within a tolerance on another machine.
        False for sampling methods, random matrices and fits, which are compared
        in exact mode only.
    args : Mapping[str, object]
        The arguments as plain data, as the module docstring describes.
    """

    obj: str
    case_id: str
    method: str
    tier: str
    portable: bool
    args: Mapping[str, object]


def in_tier(case: Case, tier: str) -> bool:
    """Whether a case is selected by a tier argument.

    Parameters
    ----------
    case : Case
        The case.
    tier : {"eval", "fit", "all"}
        A tier of :data:`TIERS`, or ``"all"`` for both.

    Returns
    -------
    bool
        True when ``tier`` is ``"all"`` or the case's own tier.
    """
    return tier == "all" or case.tier == tier


# ---------------------------------------------------------------------------
# Items of the arguments
# ---------------------------------------------------------------------------


def _input(name: str, take: Iterable[int] | None = None) -> dict[str, object]:
    """Return the item of a stored input, optionally with indices to take."""
    if take is None:
        return {"$input": name}
    return {"$input": name, "$take": list(take)}


def _params(name: str) -> dict[str, object]:
    """Return the item of a parameter mapping stored under ``name``."""
    return {"$params": name}


def _key(seed: int) -> dict[str, object]:
    """Return the item of ``jax.random.PRNGKey(seed)``."""
    return {"$key": seed}


#: The seed of the key of every sampling case.
SAMPLING_SEED = 0

#: The number of draws of every sampling case.
SAMPLE_SIZE = 16


def _eval(obj: str, case_id: str, method: str, args: Mapping[str, object]) -> Case:
    """Return a portable evaluation case."""
    return Case(obj, case_id, method, "eval", True, args)


def _sampling(obj: str, case_id: str, method: str, params_name: str) -> Case:
    """Return a sampling case: SAMPLE_SIZE draws with the key of SAMPLING_SEED."""
    args = {
        "kwargs": {
            "size": SAMPLE_SIZE,
            "params": _params(params_name),
            "key": _key(SAMPLING_SEED),
        }
    }
    return Case(obj, case_id, method, "eval", False, args)


# ---------------------------------------------------------------------------
# Univariate families
# ---------------------------------------------------------------------------

#: The eight families with a location: p1 is their image under x -> SHIFT + SCALE*x.
UNIVARIATE_LOCATION_FAMILIES: tuple[str, ...] = (
    "asym_gen_normal",
    "gen_normal",
    "gh",
    "nig",
    "normal",
    "skewed_t",
    "student_t",
    "uniform",
)

#: The six families on the positive half-line: p1 is their image under x -> SCALE*x.
UNIVARIATE_SCALE_FAMILIES: tuple[str, ...] = (
    "exponential",
    "gamma",
    "gig",
    "ig",
    "lognormal",
    "wald",
)

UNIVARIATE_FAMILIES: tuple[str, ...] = tuple(
    sorted(UNIVARIATE_LOCATION_FAMILIES + UNIVARIATE_SCALE_FAMILIES)
)

#: Shift and scale of the rescaling that turns p0 into p1.
SHIFT = 3.0
SCALE = 2.5

PARAMETER_SETS: tuple[str, ...] = ("p0", "p1", "p2")

#: ``numpy.linspace`` arguments of the probabilities of the 41-point grids.
GRID_PROBABILITIES: dict[str, float | int] = {"start": 0.001, "stop": 0.999, "num": 41}

#: The probabilities at which ppf and inverse_cdf are recorded: both ends, the deep
#: tails on both sides and the body.
PPF_PROBABILITIES: tuple[float, ...] = (
    0.0,
    1e-8,
    1e-4,
    0.001,
    0.01,
    0.05,
    0.25,
    0.5,
    0.75,
    0.95,
    0.99,
    0.999,
    1.0 - 1e-4,
    1.0 - 1e-8,
    1.0,
)

#: Indices into the 41-point grid of the five points of every univariate gradient.
GRADIENT_POINTS: tuple[int, ...] = (0, 10, 20, 30, 40)

#: One hand-picked heavy-tailed or strongly skewed parameter set per family (p2).
UNIVARIATE_P2: dict[str, dict[str, float]] = {
    # kappa > 0 turns the support into (-inf, zeta + alpha/kappa] = (-inf, 3.5]:
    # strongly left-skewed, where p0 (kappa = -0.5) is right-skewed.
    "asym_gen_normal": {"zeta": 1.0, "alpha": 2.0, "kappa": 0.8},
    # A rate of 0.05: a right tail twenty times as long as that of p0.
    "exponential": {"lamb": 0.05},
    # Shape 0.3: skewness 2/sqrt(0.3) = 3.7 and a density unbounded at zero.
    "gamma": {"alpha": 0.3, "beta": 0.5},
    # Shape 0.6: tails heavier than those of the Laplace distribution (shape 1).
    "gen_normal": {"mu": -1.0, "alpha": 0.5, "beta": 0.6},
    # psi 0.5 decays more slowly than p0's psi 1; negative lambda and gamma 1.2 skew it.
    "gh": {"lamb": -2.5, "chi": 3.0, "psi": 0.5, "mu": 0.5, "sigma": 1.5, "gamma": 1.2},
    # psi 0.25: a right tail decaying at the rate psi/2 = 0.125; chi 4 keeps mass off 0.
    "gig": {"lamb": -1.5, "chi": 4.0, "psi": 0.25},
    # Shape 1.5: a finite mean and an infinite variance (which needs a shape above 2).
    "ig": {"alpha": 1.5, "beta": 2.0},
    # sigma 1.8: skewness (e^(sigma^2) + 2) * sqrt(e^(sigma^2) - 1) = 136.
    "lognormal": {"mu": 0.5, "sigma": 1.8},
    # beta/alpha = -0.75: the left tail decays at the rate alpha + beta = 0.3.
    "nig": {"mu": -1.0, "alpha": 1.2, "beta": -0.9, "delta": 0.6},
    # The normal has neither heavy tails nor skew: a wide scale and an offset location.
    # (mu 50, sigma 0.2 was tried first: its Brent quantiles were not increasing.)
    "normal": {"mu": -20.0, "sigma": 40.0},
    # nu 2.2: a finite mean and an infinite variance; gamma -2: a heavy left tail.
    "skewed_t": {"nu": 2.2, "mu": 0.0, "sigma": 1.0, "gamma": -2.0},
    # nu 1.2: an infinite variance and a mean that barely exists.
    "student_t": {"nu": 1.2, "mu": 1.0, "sigma": 0.5},
    # The uniform has no tails: a narrow interval away from zero instead.
    "uniform": {"a": -7.5, "b": -7.25},
    # mu/lamb = 6: skewness 3*sqrt(mu/lamb) = 7.3.
    "wald": {"mu": 3.0, "lamb": 0.5},
}


def affine_map(family: str) -> tuple[float, float]:
    """Return ``(a, b)`` of the rescaling x -> a + b*x that turns p0 into p1.

    Parameters
    ----------
    family : str
        A univariate family, such as ``"gamma"``.

    Returns
    -------
    tuple of float
        ``(SHIFT, SCALE)`` for a family with a location, ``(0.0, SCALE)`` for a
        family on the positive half-line.

    Raises
    ------
    KeyError
        If ``family`` is not one of the fourteen univariate families.
    """
    if family in UNIVARIATE_LOCATION_FAMILIES:
        return SHIFT, SCALE
    if family in UNIVARIATE_SCALE_FAMILIES:
        return 0.0, SCALE
    raise KeyError(f"{family!r} is not a univariate family")


def rescale_params(family: str, params: Mapping[str, float]) -> dict[str, float]:
    """Map a family's parameters to those of its image under :func:`affine_map`.

    If X has the parameters ``params``, then ``a + b*X``, with ``(a, b) =
    affine_map(family)``, has the parameters returned, so that
    ``logpdf(a + b*x; returned) + log(b) == logpdf(x; params)`` for every x.

    Parameters
    ----------
    family : str
        A univariate family, such as ``"gamma"``.
    params : Mapping of str to float
        The parameters of X, each a Python float.

    Returns
    -------
    dict of str to float
        The parameters of ``a + b*X``.

    Raises
    ------
    KeyError
        If ``family`` is unknown or a parameter is missing.
    """
    m, s = affine_map(family)
    p = dict(params)
    if family == "asym_gen_normal":
        # The density is a function of (x - zeta)/alpha: zeta is a location and alpha
        # a scale; the shape kappa is unchanged.
        p["zeta"] = m + s * p["zeta"]
        p["alpha"] = s * p["alpha"]
    elif family == "gen_normal":
        # The density is a function of |x - mu|/alpha: mu is a location and alpha a
        # scale; the shape beta is unchanged.
        p["mu"] = m + s * p["mu"]
        p["alpha"] = s * p["alpha"]
    elif family in ("gh", "skewed_t"):
        # X = mu + gamma*W + sigma*sqrt(W)*Z, so m + s*X has mu' = m + s*mu,
        # gamma' = s*gamma and sigma' = s*sigma; the mixing law of W is unchanged.
        p["mu"] = m + s * p["mu"]
        p["sigma"] = s * p["sigma"]
        p["gamma"] = s * p["gamma"]
    elif family == "nig":
        # The density depends on alpha*sqrt(delta^2 + (x - mu)^2) and beta*(x - mu),
        # and on alpha*delta: mu' = m + s*mu, delta' = s*delta, alpha' = alpha/s and
        # beta' = beta/s keep all three, and the Jacobian is 1/s.
        p["mu"] = m + s * p["mu"]
        p["alpha"] = p["alpha"] / s
        p["beta"] = p["beta"] / s
        p["delta"] = s * p["delta"]
    elif family in ("normal", "student_t"):
        # mu is a location and sigma a scale; nu is unchanged.
        p["mu"] = m + s * p["mu"]
        p["sigma"] = s * p["sigma"]
    elif family == "uniform":
        # The support [a, b] maps to [m + s*a, m + s*b].
        p["a"] = m + s * p["a"]
        p["b"] = m + s * p["b"]
    elif family == "exponential":
        # lamb is a rate: s*X has the rate lamb/s.
        p["lamb"] = p["lamb"] / s
    elif family == "gamma":
        # beta is a rate: s*X has the rate beta/s; the shape alpha is unchanged.
        p["beta"] = p["beta"] / s
    elif family == "gig":
        # The density is proportional to x^(lamb-1)*exp(-(chi/x + psi*x)/2): at x/s,
        # chi/(x/s) = (s*chi)/x and psi*(x/s) = (psi/s)*x; lamb is unchanged.
        p["chi"] = s * p["chi"]
        p["psi"] = p["psi"] / s
    elif family == "ig":
        # beta is the scale of the inverse gamma law: s*X has the scale s*beta.
        p["beta"] = s * p["beta"]
    elif family == "lognormal":
        # log(s*X) = log(s) + log(X): mu' = mu + log(s); sigma is unchanged.
        p["mu"] = p["mu"] + math.log(s)
    elif family == "wald":
        # The inverse Gaussian law is closed under scaling, with the mean and the
        # shape both multiplied by s.
        p["mu"] = s * p["mu"]
        p["lamb"] = s * p["lamb"]
    else:
        raise KeyError(f"{family!r} is not a univariate family")
    return p


def _univariate_recipes() -> dict[str, dict[str, object]]:
    """Return the recipes of the inputs of the univariate families."""
    recipes: dict[str, dict[str, object]] = {}
    for family in UNIVARIATE_FAMILIES:
        obj = f"univariate.{family}"
        recipes[f"{obj}/q41"] = {"build": "linspace", **GRID_PROBABILITIES}
        recipes[f"{obj}/q15"] = {"build": "literal", "value": list(PPF_PROBABILITIES)}
        recipes[f"{obj}/params/p0"] = {"build": "example_params", "obj": obj}
        recipes[f"{obj}/params/p1"] = {
            "build": "rescale",
            "family": family,
            "of": f"{obj}/params/p0",
        }
        recipes[f"{obj}/params/p2"] = {
            "build": "literal",
            "value": dict(UNIVARIATE_P2[family]),
        }
        for pset in PARAMETER_SETS:
            recipes[f"{obj}/grid/{pset}"] = {
                "build": "ppf_grid",
                "obj": obj,
                "params": f"{obj}/params/{pset}",
                "q": f"{obj}/q41",
            }
            recipes[f"{obj}/edge/{pset}"] = {
                "build": "support_edges",
                "obj": obj,
                "params": f"{obj}/params/{pset}",
            }
    for function in ("ks_test", "cvm_test"):
        obj = f"univariate.{function}"
        recipes[f"{obj}/q41"] = {"build": "linspace", **GRID_PROBABILITIES}
        for family in GOODNESS_OF_FIT_FAMILIES:
            recipes[f"{obj}/{family}/params/p0"] = {
                "build": "example_params",
                "obj": f"univariate.{family}",
            }
            recipes[f"{obj}/{family}/grid/p0"] = {
                "build": "ppf_grid",
                "obj": f"univariate.{family}",
                "params": f"{obj}/{family}/params/p0",
                "q": f"{obj}/q41",
            }
    return recipes


#: The families of the cases of the exported functions ks_test and cvm_test: one with
#: a location and one on the positive half-line.
GOODNESS_OF_FIT_FAMILIES: tuple[str, ...] = ("normal", "gamma")


def _univariate_cases() -> list[Case]:
    """Return the cases of the univariate families and of ks_test and cvm_test."""
    cases: list[Case] = []
    for family in UNIVARIATE_FAMILIES:
        obj = f"univariate.{family}"
        cases.append(_eval(obj, "example_params", "example_params", {}))
        for pset in PARAMETER_SETS:
            params = _params(f"params/{pset}")
            grid = _input(f"grid/{pset}")
            edge = _input(f"edge/{pset}")
            q15 = _input("q15")
            cases.append(
                _eval(obj, f"support/{pset}", "support", {"kwargs": {"params": params}})
            )
            for method in ("logpdf", "pdf", "cdf", "logcdf"):
                cases.append(
                    _eval(
                        obj,
                        f"{method}/{pset}",
                        method,
                        {"call": [grid], "kwargs": {"params": params}},
                    )
                )
                cases.append(
                    _eval(
                        obj,
                        f"{method}/{pset}/edge",
                        method,
                        {"call": [edge], "kwargs": {"params": params}},
                    )
                )
            cases.append(
                _eval(
                    obj,
                    f"ppf/{pset}",
                    "ppf",
                    {"call": [q15], "kwargs": {"params": params}},
                )
            )
            cases.append(
                _eval(
                    obj,
                    f"ppf/{pset}/brent",
                    "ppf",
                    {"call": [q15], "kwargs": {"params": params, "brent": True}},
                )
            )
            cases.append(
                _eval(
                    obj,
                    f"inverse_cdf/{pset}",
                    "inverse_cdf",
                    {"call": [q15], "kwargs": {"params": params}},
                )
            )
            for method in ("rvs", "sample"):
                cases.append(
                    _sampling(obj, f"{method}/{pset}", method, f"params/{pset}")
                )
            cases.append(
                _eval(obj, f"stats/{pset}", "stats", {"kwargs": {"params": params}})
            )
            for method in ("loglikelihood", "aic", "bic", "ks_test", "cvm_test"):
                cases.append(
                    _eval(
                        obj,
                        f"{method}/{pset}",
                        method,
                        {"call": [grid], "kwargs": {"params": params}},
                    )
                )
            for method in ("logpdf", "cdf"):
                cases.append(
                    _eval(
                        obj,
                        f"grad/{method}/{pset}",
                        method,
                        {
                            "call": [_input(f"grid/{pset}", GRADIENT_POINTS)],
                            "kwargs": {"params": params},
                            "grad": {"wrt": "params"},
                        },
                    )
                )
            cases.append(
                _eval(
                    obj,
                    f"grad/ppf/{pset}",
                    "ppf",
                    {
                        "call": [_input("q41", GRADIENT_POINTS)],
                        "kwargs": {"params": params},
                        "grad": {"wrt": "params"},
                    },
                )
            )
    for function in ("ks_test", "cvm_test"):
        obj = f"univariate.{function}"
        for family in GOODNESS_OF_FIT_FAMILIES:
            cases.append(
                _eval(
                    obj,
                    f"{family}/p0",
                    "__call__",
                    {
                        "call": [
                            _input(f"{family}/grid/p0"),
                            {"$object": f"univariate.{family}"},
                            _params(f"{family}/params/p0"),
                        ]
                    },
                )
            )
    return cases


# ---------------------------------------------------------------------------
# Multivariate families and helpers
# ---------------------------------------------------------------------------

MULTIVARIATE_FAMILIES: tuple[str, ...] = (
    "mvt_gh",
    "mvt_normal",
    "mvt_skewed_t",
    "mvt_student_t",
)

#: The dimensions of the multivariate cases.
MULTIVARIATE_DIMENSIONS: tuple[int, ...] = (2, 5)

#: The number of stored points of every multivariate and copula case.
N_POINTS = 32

#: Every method name ``corr`` and ``cov`` accept (their docstrings list the twelve).
CORRELATION_METHODS: tuple[str, ...] = (
    "pearson",
    "spearman",
    "kendall",
    "pp_kendall",
    "rm_pearson",
    "rm_spearman",
    "rm_kendall",
    "rm_pp_kendall",
    "laloux_pearson",
    "laloux_spearman",
    "laloux_kendall",
    "laloux_pp_kendall",
)

#: The sample of corr and cov is z @ CORRELATION_MATRIX for 64 standard normal rows
#: z: four correlated columns, one of them nearly independent of the others.
CORRELATION_MATRIX: tuple[tuple[float, ...], ...] = (
    (1.0, 0.6, -0.3, 0.1),
    (0.0, 0.8, 0.4, -0.2),
    (0.0, 0.0, 0.7, 0.5),
    (0.0, 0.0, 0.0, 0.3),
)

#: The variances given to random_covariance.
RANDOM_COVARIANCE_VARIANCES: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)

#: Seeds of the random inputs; the same seed gives the same points in every object.
SEED_MULTIVARIATE_POINTS = 100
SEED_COPULA_UNIFORM = 200
SEED_COPULA_POINTS = 300
SEED_STATS_NORMAL = 400
SEED_STATS_GAMMA = 401
SEED_CORRELATION_SAMPLE = 500
SEED_SCALER_SAMPLE = 600


def _multivariate_recipes() -> dict[str, dict[str, object]]:
    """Return the recipes of the inputs of the multivariate objects."""
    recipes: dict[str, dict[str, object]] = {}
    for family in MULTIVARIATE_FAMILIES:
        obj = f"multivariate.{family}"
        for dim in MULTIVARIATE_DIMENSIONS:
            recipes[f"{obj}/params/d{dim}"] = {
                "build": "example_params",
                "obj": obj,
                "kwargs": {"dim": dim},
            }
            recipes[f"{obj}/x/d{dim}"] = {
                "build": "normal",
                "seed": SEED_MULTIVARIATE_POINTS + dim,
                "shape": [N_POINTS, dim],
            }
    for function in ("corr", "cov"):
        recipes[f"multivariate.{function}/x"] = {
            "build": "correlated_normal",
            "seed": SEED_CORRELATION_SAMPLE,
            "n": 64,
            "matrix": [list(row) for row in CORRELATION_MATRIX],
            "offset": [0.0] * len(CORRELATION_MATRIX),
        }
    recipes["multivariate.random_covariance/vars"] = {
        "build": "literal",
        "value": list(RANDOM_COVARIANCE_VARIANCES),
    }
    return recipes


def _multivariate_cases() -> list[Case]:
    """Return the cases of the multivariate families and helper functions."""
    cases: list[Case] = []
    for family in MULTIVARIATE_FAMILIES:
        obj = f"multivariate.{family}"
        for dim in MULTIVARIATE_DIMENSIONS:
            d = f"d{dim}"
            params = _params(f"params/{d}")
            x = _input(f"x/{d}")
            cases.append(
                _eval(
                    obj,
                    f"example_params/{d}",
                    "example_params",
                    {"kwargs": {"dim": dim}},
                )
            )
            cases.append(
                _eval(obj, f"support/{d}", "support", {"kwargs": {"params": params}})
            )
            for method in ("logpdf", "pdf"):
                cases.append(
                    _eval(
                        obj,
                        f"{method}/{d}",
                        method,
                        {"call": [x], "kwargs": {"params": params}},
                    )
                )
            for method in ("rvs", "sample"):
                cases.append(_sampling(obj, f"{method}/{d}", method, f"params/{d}"))
            cases.append(
                _eval(obj, f"stats/{d}", "stats", {"kwargs": {"params": params}})
            )
            for method in ("loglikelihood", "aic", "bic"):
                cases.append(
                    _eval(
                        obj,
                        f"{method}/{d}",
                        method,
                        {"call": [x], "kwargs": {"params": params}},
                    )
                )
            cases.append(
                _eval(
                    obj,
                    f"grad/logpdf/{d}",
                    "logpdf",
                    {
                        "call": [x],
                        "kwargs": {"params": params},
                        "grad": {"wrt": "params"},
                    },
                )
            )
    for function in ("corr", "cov"):
        obj = f"multivariate.{function}"
        for method in CORRELATION_METHODS:
            cases.append(
                _eval(
                    obj,
                    method,
                    "__call__",
                    {"call": [_input("x")], "kwargs": {"method": method}},
                )
            )
    cases.append(
        Case(
            "multivariate.random_correlation",
            "size4",
            "__call__",
            "eval",
            False,
            {"kwargs": {"size": 4, "key": _key(SAMPLING_SEED)}},
        )
    )
    cases.append(
        Case(
            "multivariate.random_covariance",
            "vars4",
            "__call__",
            "eval",
            False,
            {"call": [_input("vars")], "kwargs": {"key": _key(SAMPLING_SEED)}},
        )
    )
    return cases


# ---------------------------------------------------------------------------
# Copulas
# ---------------------------------------------------------------------------

#: The copulas whose density goes through a mean-variance mixture and its margins.
MEAN_VARIANCE_COPULAS: tuple[str, ...] = (
    "gaussian_copula",
    "gh_copula",
    "skewed_t_copula",
    "student_t_copula",
)

ARCHIMEDEAN_COPULAS: tuple[str, ...] = (
    "amh_copula",
    "clayton_copula",
    "frank_copula",
    "gumbel_copula",
    "independence_copula",
    "joe_copula",
)

#: The dimensions recorded for each copula.
COPULA_DIMENSIONS: dict[str, tuple[int, ...]] = {
    "gaussian_copula": (2, 5),
    "gh_copula": (2, 5),
    "skewed_t_copula": (2, 5),
    "student_t_copula": (2, 5),
    "clayton_copula": (2, 3),
    "frank_copula": (2, 3),
    "gumbel_copula": (2, 3),
    "joe_copula": (2, 3),
    "amh_copula": (2,),
    "independence_copula": (2,),
}


def _copula_recipes() -> dict[str, dict[str, object]]:
    """Return the recipes of the inputs of the copulas."""
    recipes: dict[str, dict[str, object]] = {}
    for copula, dims in COPULA_DIMENSIONS.items():
        obj = f"copulas.{copula}"
        for dim in dims:
            recipes[f"{obj}/params/d{dim}"] = {
                "build": "example_params",
                "obj": obj,
                "kwargs": {"dim": dim},
            }
            recipes[f"{obj}/u/d{dim}"] = {
                "build": "uniform",
                "seed": SEED_COPULA_UNIFORM + dim,
                "shape": [N_POINTS, dim],
            }
            recipes[f"{obj}/x/d{dim}"] = {
                "build": "normal",
                "seed": SEED_COPULA_POINTS + dim,
                "shape": [N_POINTS, dim],
            }
    return recipes


def _copula_cases() -> list[Case]:
    """Return the cases of the ten copulas."""
    cases: list[Case] = []
    for copula, dims in COPULA_DIMENSIONS.items():
        obj = f"copulas.{copula}"
        archimedean = copula in ARCHIMEDEAN_COPULAS
        for dim in dims:
            d = f"d{dim}"
            params = _params(f"params/{d}")
            u = _input(f"u/{d}")
            x = _input(f"x/{d}")
            on_u = {"call": [u], "kwargs": {"params": params}}
            on_x = {"call": [x], "kwargs": {"params": params}}
            cases.append(
                _eval(
                    obj,
                    f"example_params/{d}",
                    "example_params",
                    {"kwargs": {"dim": dim}},
                )
            )
            for method in ("copula_logpdf", "copula_pdf"):
                cases.append(_eval(obj, f"{method}/{d}", method, on_u))
            if archimedean:
                cases.append(_eval(obj, f"copula_cdf/{d}", "copula_cdf", on_u))
                # The generators take theta itself.  The independence copula has no
                # parameter and its generators ignore theta, so None is passed.
                theta: object = (
                    None
                    if copula == "independence_copula"
                    else _input(f"params/{d}/copula/theta")
                )
                for method in ("generator", "generator_inv"):
                    cases.append(
                        _eval(obj, f"{method}/{d}", method, {"call": [u, theta]})
                    )
            for method in ("copula_rvs", "copula_sample"):
                cases.append(_sampling(obj, f"{method}/{d}", method, f"params/{d}"))
            if copula != "independence_copula":
                # The independence copula has no parameter to differentiate.
                cases.append(
                    _eval(
                        obj,
                        f"grad/copula_logpdf/{d}",
                        "copula_logpdf",
                        {**on_u, "grad": {"wrt": "params", "part": "copula"}},
                    )
                )
            cases.append(_eval(obj, f"get_u/{d}", "get_u", on_x))
            if not archimedean:
                cases.append(_eval(obj, f"get_x_dash/{d}", "get_x_dash", on_u))
            for method in ("support", "stats"):
                cases.append(
                    _eval(obj, f"{method}/{d}", method, {"kwargs": {"params": params}})
                )
            for method in ("logpdf", "pdf", "loglikelihood", "aic", "bic"):
                cases.append(_eval(obj, f"{method}/{d}", method, on_x))
            for method in ("rvs", "sample"):
                cases.append(_sampling(obj, f"{method}/{d}", method, f"params/{d}"))
    return cases


# ---------------------------------------------------------------------------
# Time series helper functions
# ---------------------------------------------------------------------------

#: The four series of the frozen corpus the helper functions are recorded on: a
#: GARCH(1, 1) residual series, an AR(1), an ARMA(1, 1) with a mean, and an
#: IGARCH(1, 1).
TIMESERIES: tuple[str, ...] = (
    "garch11_n500_s2",
    "ar1_p060_n500_s42",
    "arma11_p050_q030_m020_sd050_n500_s13",
    "igarch11_n500_s2",
)

TIMESERIES_FUNCTIONS: tuple[str, ...] = (
    "acf",
    "pacf",
    "ljung_box",
    "arch_lm",
    "adf",
    "kpss",
)

#: The lags of the functions that require them.
LAGS = 10


def _timeseries_recipes() -> dict[str, dict[str, object]]:
    """Return the recipes of the inputs of the time series helper functions."""
    return {
        f"timeseries.{function}/{series}": {"build": "series", "name": series}
        for function in TIMESERIES_FUNCTIONS
        for series in TIMESERIES
    }


def _timeseries_cases() -> list[Case]:
    """Return the cases of the time series helper functions, every option value."""
    cases: list[Case] = []
    for series in TIMESERIES:
        y = _input(series)
        cases.append(_eval("timeseries.acf", series, "__call__", {"call": [y, LAGS]}))
        # "yule_walker" is the only method pacf accepts.
        cases.append(
            _eval(
                "timeseries.pacf",
                f"{series}/yule_walker",
                "__call__",
                {"call": [y, LAGS], "kwargs": {"method": "yule_walker"}},
            )
        )
        cases.append(
            _eval(
                "timeseries.ljung_box",
                f"{series}/dof=default",
                "__call__",
                {"call": [y, LAGS]},
            )
        )
        # dof = lags - p - q for the residuals of an ARMA(1, 1).
        cases.append(
            _eval(
                "timeseries.ljung_box",
                f"{series}/dof=8",
                "__call__",
                {"call": [y, LAGS], "kwargs": {"dof": 8}},
            )
        )
        cases.append(
            _eval("timeseries.arch_lm", series, "__call__", {"call": [y, LAGS]})
        )
        for regression in ("n", "c", "ct"):
            cases.append(
                _eval(
                    "timeseries.adf",
                    f"{series}/{regression}/lags=default",
                    "__call__",
                    {"call": [y], "kwargs": {"regression": regression}},
                )
            )
            cases.append(
                _eval(
                    "timeseries.adf",
                    f"{series}/{regression}/lags=4",
                    "__call__",
                    {"call": [y], "kwargs": {"regression": regression, "lags": 4}},
                )
            )
        for regression in ("c", "ct"):
            for lags_choice in ("short", "long"):
                cases.append(
                    _eval(
                        "timeseries.kpss",
                        f"{series}/{regression}/{lags_choice}",
                        "__call__",
                        {
                            "call": [y],
                            "kwargs": {
                                "regression": regression,
                                "lags_choice": lags_choice,
                            },
                        },
                    )
                )
            cases.append(
                _eval(
                    "timeseries.kpss",
                    f"{series}/{regression}/lags=4",
                    "__call__",
                    {"call": [y], "kwargs": {"regression": regression, "lags": 4}},
                )
            )
    return cases


# ---------------------------------------------------------------------------
# copulax.special
# ---------------------------------------------------------------------------

#: Orders of kv and log_kv: zero; below 1e-4 (the K_0 branch of the small-x regime);
#: a half-integer and a non-integer below 1 (its two-term branch); 1 and a non-integer
#: above 1 (its single-term branch); 14.5 and 15 on both sides of the Debye threshold;
#: a large order; and a negative order (K_{-v} = K_v).
BESSEL_ORDERS: tuple[float, ...] = (
    0.0,
    5e-5,
    0.5,
    0.75,
    1.0,
    2.3,
    14.5,
    15.0,
    40.0,
    -1.5,
)

#: Arguments of kv and log_kv: a negative value and zero (outside the domain and its
#: edge); points on both sides of the small-x threshold max(1e-8, |v|*1e-5) of every
#: order (5e-9 | 1e-8 | 2e-8; 4e-6 | 6e-6 for 0.5; 7e-6 | 8e-6 for 0.75; 9e-6 | 1.1e-5
#: for 1; 1.4e-5 | 1.6e-5 for 1.5; 2.2e-5 | 2.4e-5 for 2.3; 1.4e-4 | 1.5e-4 for 14.5);
#: 19.9 | 20.1 around the quadrature's switch of its lower limit at 20; 39.9 | 40.1
#: around the large-x threshold max(40, 2v^2 + 20) of the small orders, and
#: 440 | 441 around that of 14.5 (440.5); large arguments; and infinity.
BESSEL_X: tuple[float, ...] = (
    -1.0,
    0.0,
    1e-12,
    5e-9,
    1e-8,
    2e-8,
    4e-6,
    6e-6,
    7e-6,
    8e-6,
    9e-6,
    1.1e-5,
    1.4e-5,
    1.6e-5,
    2.2e-5,
    2.4e-5,
    1.4e-4,
    1.5e-4,
    1e-3,
    0.1,
    1.0,
    5.0,
    19.9,
    20.1,
    39.9,
    40.1,
    100.0,
    440.0,
    441.0,
    500.0,
    800.0,
    math.inf,
)

#: Five interior arguments of the Bessel gradients, one in each regime of the small
#: orders and two in the quadrature.
BESSEL_GRADIENT_X: tuple[float, ...] = (5e-9, 1e-3, 1.0, 39.9, 441.0)

#: Arguments of digamma and trigamma: the poles 0, -1 and -2, negative non-integers,
#: tiny and large positive values, and infinity.
POLYGAMMA_X: tuple[float, ...] = (
    -2.5,
    -2.0,
    -1.5,
    -1.0,
    -0.5,
    0.0,
    1e-30,
    1e-8,
    0.1,
    0.5,
    1.0,
    1.5,
    2.0,
    10.0,
    100.0,
    1e6,
    math.inf,
)

#: Five interior arguments of the digamma and trigamma gradients.
POLYGAMMA_GRADIENT_X: tuple[float, ...] = (0.1, 0.5, 1.0, 2.0, 10.0)

#: Shapes of igammainv and igammacinv, a column against the probabilities: a < 1
#: (where the left-tail start and the exponential start compete), a == 1 (its own
#: start), and a >= 1 small and large (the Wilson-Hilferty start).
IGAMMA_A: tuple[float, ...] = (0.01, 0.5, 0.75, 1.0, 2.5, 100.0)

#: Probabilities of igammainv and igammacinv: outside [0, 1] on both sides, both
#: ends, the extreme left tail (where Wilson-Hilferty collapses for a = 2.5 but not
#: for a = 100), both sides of the switch between gammainc and gammaincc at 0.5, and
#: the extreme right tail.
IGAMMA_P: tuple[float, ...] = (
    -0.1,
    0.0,
    1e-10,
    0.01,
    0.2,
    0.5,
    0.51,
    0.9,
    0.99,
    1.0 - 1e-10,
    1.0,
    1.1,
)

#: Five interior (a, p) pairs of the igammainv and igammacinv gradients.
IGAMMA_GRADIENT_A: tuple[float, ...] = (0.5, 1.0, 2.5, 2.5, 100.0)
IGAMMA_GRADIENT_P: tuple[float, ...] = (0.2, 0.5, 0.01, 0.9, 0.99)

#: Degrees of freedom of stdtr: below 1, 1, a heavy-tailed value, a moderate one,
#: a nearly normal one, and the invalid values 0 and -1.
STDTR_DF: tuple[float, ...] = (0.5, 1.0, 2.5, 30.0, 1e6, 0.0, -1.0)

#: The valid degrees of freedom, which get gradients.
STDTR_VALID_DF: tuple[float, ...] = (0.5, 1.0, 2.5, 30.0, 1e6)

#: Arguments of stdtr: both infinities, the far tails, the body, both sides of zero
#: (where the formula switches between t < 0 and t >= 0) and zero itself.
STDTR_T: tuple[float, ...] = (
    -math.inf,
    -1e10,
    -100.0,
    -10.0,
    -2.0,
    -1.0,
    -0.5,
    -1e-10,
    0.0,
    1e-10,
    0.5,
    1.0,
    2.0,
    10.0,
    100.0,
    1e10,
    math.inf,
)

#: Five interior arguments of the stdtr gradients.
STDTR_GRADIENT_T: tuple[float, ...] = (-10.0, -1.0, 0.0, 1.0, 10.0)


def _label(value: float) -> str:
    """Return the label of a number in case ids and input names, such as '0.5'."""
    return repr(float(value))


def _indices(grid: tuple[float, ...], points: tuple[float, ...]) -> list[int]:
    """Return the indices of ``points`` in ``grid``."""
    return [grid.index(point) for point in points]


def _special_recipes() -> dict[str, dict[str, object]]:
    """Return the recipes of the inputs of the special functions."""
    recipes: dict[str, dict[str, object]] = {}
    for function in ("kv", "log_kv"):
        obj = f"special.{function}"
        recipes[f"{obj}/x"] = {"build": "literal", "value": list(BESSEL_X)}
        for order in BESSEL_ORDERS:
            recipes[f"{obj}/v={_label(order)}"] = {"build": "literal", "value": order}
    for function in ("digamma", "trigamma"):
        recipes[f"special.{function}/x"] = {
            "build": "literal",
            "value": list(POLYGAMMA_X),
        }
    for function in ("igammainv", "igammacinv"):
        obj = f"special.{function}"
        recipes[f"{obj}/a"] = {"build": "literal", "value": [[a] for a in IGAMMA_A]}
        recipes[f"{obj}/p"] = {"build": "literal", "value": list(IGAMMA_P)}
        recipes[f"{obj}/gradient/a"] = {
            "build": "literal",
            "value": list(IGAMMA_GRADIENT_A),
        }
        recipes[f"{obj}/gradient/p"] = {
            "build": "literal",
            "value": list(IGAMMA_GRADIENT_P),
        }
    recipes["special.stdtr/t"] = {"build": "literal", "value": list(STDTR_T)}
    for df in STDTR_DF:
        recipes[f"special.stdtr/df={_label(df)}"] = {"build": "literal", "value": df}
    return recipes


def _special_cases() -> list[Case]:
    """Return the cases of copulax.special: values and gradients."""
    cases: list[Case] = []
    bessel_points = _indices(BESSEL_X, BESSEL_GRADIENT_X)
    for function in ("kv", "log_kv"):
        obj = f"special.{function}"
        for order in BESSEL_ORDERS:
            v = _input(f"v={_label(order)}")
            label = f"v={_label(order)}"
            cases.append(_eval(obj, label, "__call__", {"call": [v, _input("x")]}))
            for position, name in ((0, "v"), (1, "x")):
                cases.append(
                    _eval(
                        obj,
                        f"grad/{name}/{label}",
                        "__call__",
                        {
                            "call": [v, _input("x", bessel_points)],
                            "grad": {"wrt": position, "name": name},
                        },
                    )
                )
    polygamma_points = _indices(POLYGAMMA_X, POLYGAMMA_GRADIENT_X)
    for function in ("digamma", "trigamma"):
        obj = f"special.{function}"
        cases.append(_eval(obj, "value", "__call__", {"call": [_input("x")]}))
        cases.append(
            _eval(
                obj,
                "grad/x",
                "__call__",
                {
                    "call": [_input("x", polygamma_points)],
                    "grad": {"wrt": 0, "name": "x"},
                },
            )
        )
    for function in ("igammainv", "igammacinv"):
        obj = f"special.{function}"
        cases.append(
            _eval(obj, "value", "__call__", {"call": [_input("a"), _input("p")]})
        )
        for position, name in ((0, "a"), (1, "p")):
            cases.append(
                _eval(
                    obj,
                    f"grad/{name}",
                    "__call__",
                    {
                        "call": [_input("gradient/a"), _input("gradient/p")],
                        "grad": {"wrt": position, "name": name},
                    },
                )
            )
    stdtr_points = _indices(STDTR_T, STDTR_GRADIENT_T)
    for df in STDTR_DF:
        label = f"df={_label(df)}"
        cases.append(
            _eval(
                "special.stdtr",
                label,
                "__call__",
                {"call": [_input(label), _input("t")]},
            )
        )
        if df in STDTR_VALID_DF:
            # The gradient in df is zero by design (the docstring says so); it is
            # recorded beside the gradient in t to keep that on record.
            for position, name in ((0, "df"), (1, "t")):
                cases.append(
                    _eval(
                        "special.stdtr",
                        f"grad/{name}/{label}",
                        "__call__",
                        {
                            "call": [_input(label), _input("t", stdtr_points)],
                            "grad": {"wrt": position, "name": name},
                        },
                    )
                )
    return cases


# ---------------------------------------------------------------------------
# copulax.stats
# ---------------------------------------------------------------------------

#: The two samples of skew and kurtosis: 40 standard normal draws and 40 draws of a
#: gamma law of shape 0.5, which is strongly right-skewed.
STATS_SAMPLES: tuple[str, ...] = ("normal", "gamma")
STATS_SAMPLE_SIZE = 40


def _stats_recipes() -> dict[str, dict[str, object]]:
    """Return the recipes of the inputs of copulax.stats."""
    recipes: dict[str, dict[str, object]] = {}
    for function in ("skew", "kurtosis"):
        obj = f"stats.{function}"
        recipes[f"{obj}/normal"] = {
            "build": "normal",
            "seed": SEED_STATS_NORMAL,
            "shape": [STATS_SAMPLE_SIZE],
        }
        recipes[f"{obj}/gamma"] = {
            "build": "gamma",
            "seed": SEED_STATS_GAMMA,
            "shape": [STATS_SAMPLE_SIZE],
            "alpha": 0.5,
        }
    return recipes


def _stats_cases() -> list[Case]:
    """Return the cases of skew and kurtosis, every combination of their flags."""
    cases: list[Case] = []
    for sample in STATS_SAMPLES:
        for bias in (True, False):
            cases.append(
                _eval(
                    "stats.skew",
                    f"{sample}/bias={bias}",
                    "__call__",
                    {"call": [_input(sample)], "kwargs": {"bias": bias}},
                )
            )
        for fisher in (True, False):
            for bias in (True, False):
                cases.append(
                    _eval(
                        "stats.kurtosis",
                        f"{sample}/fisher={fisher}/bias={bias}",
                        "__call__",
                        {
                            "call": [_input(sample)],
                            "kwargs": {"fisher": fisher, "bias": bias},
                        },
                    )
                )
    return cases


# ---------------------------------------------------------------------------
# copulax.preprocessing
# ---------------------------------------------------------------------------

#: The scaler configurations whose four methods are all recorded: every method name
#: DataScaler accepts with its default options, and the quantile-based method with a
#: second pair of quantiles.
SCALER_CONFIGURATIONS: dict[str, dict[str, object]] = {
    "zscore": {"method": "zscore"},
    "minmax": {"method": "minmax"},
    "robust": {"method": "robust"},
    "maxabs": {"method": "maxabs"},
    "robust-q0.1-0.9": {"method": "robust", "q_low": 0.1, "q_high": 0.9},
}

#: Configurations recorded with one method each.  fit_transform shows the fitted
#: offset and scale and the transformed data at once; inverse_transform, called on the
#: transformed sample, runs both functions of a pair.
SCALER_SINGLE_CASES: dict[str, tuple[str, dict[str, object]]] = {
    "zscore-offset_only": ("fit_transform", {"method": "zscore", "offset_only": True}),
    "zscore-scale_only": ("fit_transform", {"method": "zscore", "scale_only": True}),
    "zscore-pre_fns": (
        "inverse_transform",
        {
            "method": "zscore",
            "pre_fns": [
                {"$function": "jax.numpy.arcsinh"},
                {"$function": "jax.numpy.sinh"},
            ],
        },
    ),
    "zscore-post_fns": (
        "inverse_transform",
        {
            "method": "zscore",
            "post_fns": [
                {"$function": "jax.numpy.tanh"},
                {"$function": "jax.numpy.arctanh"},
            ],
        },
    ),
}

SCALER_METHODS: tuple[str, ...] = (
    "fit",
    "transform",
    "inverse_transform",
    "fit_transform",
)

#: The sample of DataScaler: 50 rows of three columns with different offsets and
#: scales, z @ SCALER_MATRIX + SCALER_OFFSET for standard normal rows z.
SCALER_MATRIX: tuple[tuple[float, ...], ...] = (
    (2.0, 0.5, 0.0),
    (0.0, 0.3, -0.1),
    (0.0, 0.0, 5.0),
)
SCALER_OFFSET: tuple[float, ...] = (10.0, -3.0, 0.5)


def _preprocessing_recipes() -> dict[str, dict[str, object]]:
    """Return the recipes of the inputs of DataScaler."""
    return {
        "preprocessing.DataScaler/x": {
            "build": "correlated_normal",
            "seed": SEED_SCALER_SAMPLE,
            "n": 50,
            "matrix": [list(row) for row in SCALER_MATRIX],
            "offset": list(SCALER_OFFSET),
        }
    }


def _preprocessing_cases() -> list[Case]:
    """Return the cases of DataScaler."""
    obj = "preprocessing.DataScaler"
    cases: list[Case] = []
    for label, options in SCALER_CONFIGURATIONS.items():
        for method in SCALER_METHODS:
            cases.append(
                _eval(
                    obj,
                    f"{method}/{label}",
                    method,
                    {"scaler": dict(options), "x": _input("x")},
                )
            )
    for label, (method, options) in SCALER_SINGLE_CASES.items():
        cases.append(
            _eval(
                obj,
                f"{method}/{label}",
                method,
                {"scaler": dict(options), "x": _input("x")},
            )
        )
    return cases


# ---------------------------------------------------------------------------
# Fits: the data, the fit configurations and the cases of the fit tier
# ---------------------------------------------------------------------------

#: The number of observations of every data set drawn for a fit.
FIT_SAMPLE_SIZE = 500

#: Seeds of the keys the data sets of the fits are drawn with.  As for the inputs of
#: the evaluation tier, the same seed is used in every object of a kind: the draws
#: differ because the samplers and their parameters do.
SEED_FIT_UNIVARIATE = 700
SEED_FIT_MULTIVARIATE = 800
SEED_FIT_COPULA_X = 900
SEED_FIT_COPULA_U = 1000

#: The values of ``_supported_methods`` of the fit of each univariate family, as read
#: from the library, the default first.  A test holds them to the library.
UNIVARIATE_FIT_METHODS: dict[str, tuple[str, ...]] = {
    "asym_gen_normal": ("mle", "mom"),
    "exponential": ("mle",),
    "gamma": ("mle",),
    "gen_normal": ("mle", "mom"),
    "gh": ("em", "ldmle", "mle"),
    "gig": ("mle",),
    "ig": ("mle",),
    "lognormal": ("mle",),
    "nig": ("em", "mle", "mom"),
    "normal": ("mle",),
    "skewed_t": ("em", "ldmle", "mle"),
    "student_t": ("ldmle", "mle"),
    "uniform": ("mle",),
    "wald": ("mle",),
}

#: The values of ``_supported_methods`` of the fit of each multivariate family, the
#: default first.
MULTIVARIATE_FIT_METHODS: dict[str, tuple[str, ...]] = {
    "mvt_gh": ("em", "ldmle"),
    "mvt_normal": ("mle",),
    "mvt_skewed_t": ("em", "ldmle"),
    "mvt_student_t": ("ldmle",),
}

#: The objects whose ``fit`` has no ``method`` argument.  Their one value of
#: ``_supported_methods`` is recorded by calling ``fit`` with the data alone.
FIT_WITHOUT_METHOD: frozenset[str] = frozenset(
    {
        "univariate.exponential",
        "univariate.gamma",
        "univariate.gig",
        "univariate.ig",
        "univariate.lognormal",
        "univariate.normal",
        "univariate.uniform",
        "univariate.wald",
        "multivariate.mvt_normal",
    }
)

#: The values of ``fit_copula``'s ``method`` recorded for each copula whose fits are
#: recorded: every value of its ``_supported_methods``.  The GH and the skewed-t
#: copula have no fit configuration; :data:`EXEMPT` and :data:`EXEMPT_VALUES` say why.
COPULA_FIT_METHODS: dict[str, tuple[str, ...]] = {
    "gaussian_copula": ("fc_mle",),
    "student_t_copula": ("fc_mle",),
    "amh_copula": ("kendall",),
    "clayton_copula": ("kendall",),
    "frank_copula": ("kendall",),
    "gumbel_copula": ("kendall",),
    "independence_copula": ("kendall",),
    "joe_copula": ("kendall",),
}

#: The copulas whose fits the existing suite exercises in its slow tier only.
SLOW_TIER_COPULAS: tuple[str, ...] = ("gh_copula", "skewed_t_copula")

#: The values of ``_supported_methods`` of those two copulas that 4.0.0 retires; their
#: other value, ``fc_mle``, is not recorded either, being exercised in the slow tier
#: only.
RETIRED_COPULA_METHODS: tuple[str, ...] = (
    "ecme",
    "ecme_double_gamma",
    "ecme_outer_gamma",
    "mle",
)

#: The ten time series models fitted on their own: the constructor's arguments (the
#: orders) and the series of the frozen corpus each is fitted to.
TIMESERIES_MODELS: dict[str, tuple[dict[str, object], str]] = {
    "AR": ({"p": 1}, "ar1_p060_n500_s42"),
    "MA": ({"q": 1}, "arma11_p050_q030_m020_sd050_n500_s13"),
    "ARMA": ({"p": 1, "q": 1}, "arma11_p050_q030_m020_sd050_n500_s13"),
    "GARCH": ({"p": 1, "q": 1}, "garch11_n500_s2"),
    "EGARCH": ({"p": 1, "q": 1}, "garch11_n500_s2"),
    "GARCH_M": ({"p": 1, "q": 1}, "garch11_n500_s2"),
    "GJR_GARCH": ({"p": 1, "q": 1}, "garch11_n500_s2"),
    "QGARCH": ({"p": 1, "q": 1}, "garch11_n500_s2"),
    "TGARCH": ({"p": 1, "q": 1}, "garch11_n500_s2"),
    "IGARCH": ({"p": 1, "q": 1}, "igarch11_n500_s2"),
}

#: The mean models among them; the others are variance models.
TIMESERIES_MEAN_MODELS: tuple[str, ...] = ("AR", "MA", "ARMA")

#: The two set-ups of ``ArmaGarch``, by the suffix of their case ids: the constructor's
#: arguments of an ARMA(1, 1) mean with a GARCH(1, 1) or an EGARCH(1, 1) variance.
ARMA_GARCH_SETUPS: dict[str, dict[str, object]] = {
    "garch": {
        "mean_order": [1, 1],
        "var_model": {"$object": "timeseries.GARCH"},
        "var_order": [1, 1],
    },
    "egarch": {
        "mean_order": [1, 1],
        "var_model": {"$object": "timeseries.EGARCH"},
        "var_order": [1, 1],
    },
}

#: The series both set-ups of ``ArmaGarch`` and the two two-stage functions are
#: recorded on.
ARMA_GARCH_SERIES = "ar1garch11_p050_m010_n500_s13"

#: The eleven classes of ``copulax.timeseries``.
TIMESERIES_CLASSES: tuple[str, ...] = (*TIMESERIES_MODELS, "ArmaGarch")

#: The modes of ``fit(init=...)`` of each class, its ``_supported_methods``, the default
#: first.  ``warm`` starts from the fitted parameters of the default mode's fit.
TIMESERIES_FIT_MODES: dict[str, tuple[str, ...]] = {
    **{
        model: ("analytical", "backcast", "sample", "warm")
        for model in TIMESERIES_MODELS
    },
    "ArmaGarch": ("separable", "analytical", "backcast", "sample", "warm"),
}

#: The convergence fields every fitted time series model exposes.
TIMESERIES_CONVERGENCE_FIELDS: tuple[str, ...] = (
    "converged",
    "grad_norm",
    "n_iterations",
    "nan_encountered",
    "n_finite_candidates",
    "best_candidate",
)

#: The values of ``init`` that the methods of a fitted model accept, by kind of model,
#: the default first.  They are the modes of the pre-sample state
#: (``copulax/_src/timeseries/_init.py``): an ARMA recursion takes three, a variance
#: recursion four, and ``ArmaGarch``, which runs both, the three its ARMA part takes.
TIMESERIES_INIT_MODES: dict[str, tuple[str, ...]] = {
    "mean": ("backcast", "sample", "zero"),
    "variance": ("backcast", "sample", "squared", "zero"),
    "joint": ("backcast", "sample", "zero"),
}

#: The fitted models whose analytical forecast raises for a horizon of two or more,
#: by object and set-up (empty for a model fitted on its own).
ONE_STEP_ANALYTICAL_FORECAST: frozenset[tuple[str, str]] = frozenset(
    {
        ("timeseries.EGARCH", ""),
        ("timeseries.TGARCH", ""),
        ("timeseries.ArmaGarch", "egarch"),
    }
)

#: The horizon of every forecast case.
FORECAST_HORIZON = 10

#: The two two-stage functions, whose arguments are a fitted ARMA(1, 1) and a fitted
#: GARCH(1, 1).
TWO_STAGE_FUNCTIONS: tuple[str, ...] = (
    "timeseries.two_stage_cov",
    "timeseries.two_stage_standard_errors",
)

#: The four exported functions that fit inside, or take fitted models: their cases are
#: in the fit tier.
FIT_FUNCTIONS: tuple[str, ...] = (
    "univariate.univariate_fitter",
    "univariate.batch_univariate_fitter",
    *TWO_STAGE_FUNCTIONS,
)

#: The families whose samples univariate_fitter and batch_univariate_fitter are
#: recorded on: one on the real line and one on the positive half-line.
FITTER_FAMILIES: tuple[str, ...] = ("normal", "gamma")

#: The values of the three options of univariate_fitter and batch_univariate_fitter,
#: by option, the default first, the others in the order the library lists them.
#: Each value selects code inside the helper, so univariate_fitter has a case for
#: every value other than the default, the other options at their defaults.  A test
#: holds the defaults to the signatures of both helpers.
FITTER_OPTIONS: dict[str, tuple[str | None, ...]] = {
    "metric": ("bic", "aic", "loglikelihood"),
    "gof_test": (None, "ks", "cvm"),
    "distributions": (
        "common continuous",
        "all",
        "common",
        "continuous",
        "discrete",
        "common discrete",
    ),
}

#: The family on whose sample every value of FITTER_OPTIONS is recorded.
FITTER_OPTIONS_FAMILY = "normal"

#: The options of the second case of batch_univariate_fitter, on the columns: a value
#: other than the default for each of the three, all in one call.
BATCH_FITTER_OPTIONS: dict[str, str] = {
    "metric": "aic",
    "gof_test": "ks",
    "distributions": "continuous",
}

#: The fits that hand an option on unchanged to multivariate.cov or multivariate.corr,
#: by object: the fitting method, the option, and the estimator it reaches.  Under
#: method="em" the fits of mvt_gh and mvt_skewed_t do not hand cov_method on: they
#: start from Pearson's covariance whatever is passed (N-29, an open question of
#: UNDECIDED in test_known_defects.py), so their record with the option equals the
#: one without it.
ESTIMATOR_OPTIONS: dict[str, tuple[str, str, str]] = {
    "multivariate.mvt_gh": ("fit", "cov_method", "multivariate.cov"),
    "multivariate.mvt_normal": ("fit", "sigma_method", "multivariate.cov"),
    "multivariate.mvt_skewed_t": ("fit", "cov_method", "multivariate.cov"),
    "multivariate.mvt_student_t": ("fit", "cov_method", "multivariate.cov"),
    "copulas.gaussian_copula": ("fit_copula", "corr_method", "multivariate.corr"),
    "copulas.student_t_copula": ("fit_copula", "corr_method", "multivariate.corr"),
}

#: The value beside the default at which each option of ESTIMATOR_OPTIONS is recorded.
ESTIMATOR_OPTION_VALUE = "spearman"

#: The dimension of the data of the fits that pass an option of ESTIMATOR_OPTIONS.
ESTIMATOR_OPTION_DIMENSION = 2


def _sample_recipe(obj: str, method: str, params: str, seed: int) -> dict[str, object]:
    """Return the recipe of FIT_SAMPLE_SIZE draws of a public sampler."""
    return {
        "build": "sample",
        "obj": obj,
        "method": method,
        "params": params,
        "size": FIT_SAMPLE_SIZE,
        "seed": seed,
    }


def _fit_recipes() -> dict[str, dict[str, object]]:
    """Return the recipes of the data sets the fits are run on."""
    recipes: dict[str, dict[str, object]] = {}
    for family in UNIVARIATE_FAMILIES:
        obj = f"univariate.{family}"
        recipes[f"{obj}/sample/p1"] = _sample_recipe(
            obj, "rvs", f"{obj}/params/p1", SEED_FIT_UNIVARIATE
        )
    # The two helpers draw the samples of the families under names of their own, with
    # the families' recipes, so that their inputs are their own.
    for function in ("univariate_fitter", "batch_univariate_fitter"):
        obj = f"univariate.{function}"
        for family in FITTER_FAMILIES:
            recipes[f"{obj}/{family}/params/p0"] = {
                "build": "example_params",
                "obj": f"univariate.{family}",
            }
            recipes[f"{obj}/{family}/params/p1"] = {
                "build": "rescale",
                "family": family,
                "of": f"{obj}/{family}/params/p0",
            }
            recipes[f"{obj}/{family}/sample/p1"] = _sample_recipe(
                f"univariate.{family}",
                "rvs",
                f"{obj}/{family}/params/p1",
                SEED_FIT_UNIVARIATE,
            )
    recipes["univariate.batch_univariate_fitter/columns"] = {
        "build": "columns",
        "of": [
            f"univariate.batch_univariate_fitter/{family}/sample/p1"
            for family in FITTER_FAMILIES
        ],
    }
    for family in MULTIVARIATE_FAMILIES:
        obj = f"multivariate.{family}"
        for dim in MULTIVARIATE_DIMENSIONS:
            recipes[f"{obj}/sample/d{dim}"] = _sample_recipe(
                obj, "rvs", f"{obj}/params/d{dim}", SEED_FIT_MULTIVARIATE + dim
            )
    for copula in COPULA_FIT_METHODS:
        obj = f"copulas.{copula}"
        for dim in COPULA_DIMENSIONS[copula]:
            params = f"{obj}/params/d{dim}"
            recipes[f"{obj}/sample/x/d{dim}"] = _sample_recipe(
                obj, "rvs", params, SEED_FIT_COPULA_X + dim
            )
            recipes[f"{obj}/sample/u/d{dim}"] = _sample_recipe(
                obj, "copula_rvs", params, SEED_FIT_COPULA_U + dim
            )
    for model, (_, series) in TIMESERIES_MODELS.items():
        recipes[f"timeseries.{model}/{series}"] = {"build": "series", "name": series}
    for obj in ("timeseries.ArmaGarch", *TWO_STAGE_FUNCTIONS):
        recipes[f"{obj}/{ARMA_GARCH_SERIES}"] = {
            "build": "series",
            "name": ARMA_GARCH_SERIES,
        }
    return recipes


def _distribution_fit(obj: str, value: str, data: object) -> dict[str, object]:
    """Return the configuration of a distribution's fit with one value of method."""
    return {
        "method": "fit",
        "value": value,
        "call": [data],
        "kwargs": {} if obj in FIT_WITHOUT_METHOD else {"method": value},
        "loglikelihood": "loglikelihood",
    }


def _timeseries_fits(
    table: dict[tuple[str, str], dict[str, object]],
    obj: str,
    suffix: str,
    constructor: Mapping[str, object],
    series: str,
    modes: tuple[str, ...],
) -> None:
    """Add the configuration of every mode of ``init`` of one time series model."""
    default = modes[0]
    for mode in modes:
        kwargs: dict[str, object] = {}
        if mode == "warm":
            kwargs = {
                "init": "warm",
                "init_params": {
                    "$fitted": f"fit.{default}{suffix}",
                    "$attribute": "params",
                },
            }
        elif mode != default:
            kwargs = {"init": mode}
        table[(obj, f"fit.{mode}{suffix}")] = {
            "model": {"kwargs": dict(constructor)},
            "method": "fit",
            "value": mode,
            "call": [_input(series)],
            "kwargs": kwargs,
            "loglikelihood": "loglikelihood",
            "convergence": list(TIMESERIES_CONVERGENCE_FIELDS),
        }


def _estimator_option_fits(
    table: dict[tuple[str, str], dict[str, object]], obj: str, values: Iterable[str]
) -> None:
    """Add the fits of an object that pass its option of ESTIMATOR_OPTIONS.

    One for each value of ``method``: a copy of the default fit of that value on the
    data of dimension ESTIMATOR_OPTION_DIMENSION, with the option set to
    ESTIMATOR_OPTION_VALUE.  The default fits must already be in ``table``.
    """
    method, option, _ = ESTIMATOR_OPTIONS[obj]
    suffix = f"/d{ESTIMATOR_OPTION_DIMENSION}"
    for value in values:
        spec = copy.deepcopy(table[(obj, f"{method}.{value}{suffix}")])
        spec["kwargs"] = {**dict(spec["kwargs"]), option: ESTIMATOR_OPTION_VALUE}
        name = f"{method}.{value}/{option}={ESTIMATOR_OPTION_VALUE}{suffix}"
        table[(obj, name)] = spec


def fit_configurations() -> dict[tuple[str, str], dict[str, object]]:
    """Return every fit configuration, by ``(obj, name)``, in a fixed order.

    A configuration is plain data with these keys:

    ``"method"``
        The method that fits: ``"fit"``, ``"fit_copula"`` or ``"fit_marginals"``.
    ``"call"`` and ``"kwargs"``
        Its arguments, items as in a case; the first positional argument is the data.
    ``"model"``
        Present for a time series model: ``{"kwargs": {...}}``, the arguments of the
        constructor of the object, whose instance then fits; or
        ``{"object": obj, "kwargs": {...}}`` to construct another public object.
    ``"value"``
        The value of ``_supported_methods`` the configuration records, where it
        records one: the ``method`` of a distribution's fit or of ``fit_copula``,
        the mode of ``init`` of a time series model.
    ``"loglikelihood"``
        How the fit case forms its log-likelihood: ``"loglikelihood"``, the fitted
        object's public ``loglikelihood`` of the data (the fit returns an object,
        whose ``params`` are recorded); ``"copula_logpdf"``, the sum of the object's
        public ``copula_logpdf`` of the data under the returned parameters; or
        ``"marginals"``, the public ``loglikelihood`` of each returned margin on its
        column of the data.  The last two record the returned parameters
        themselves.  Absent from a configuration without a case of its own.
    ``"convergence"``
        The convergence fields of the fitted object the fit case records.

    A configuration that names another (a warm start, a fit to the residuals of
    another model) comes after it.

    Returns
    -------
    dict of (str, str) to dict
        The configurations: those of the univariate, multivariate and copula
        families (with the fits that pass an option of :data:`ESTIMATOR_OPTIONS`),
        of the eleven time series classes, and of the two two-stage functions, which
        fit an ARMA(1, 1) and then a GARCH(1, 1) on its residuals.
    """
    table: dict[tuple[str, str], dict[str, object]] = {}
    for family in UNIVARIATE_FAMILIES:
        obj = f"univariate.{family}"
        for value in UNIVARIATE_FIT_METHODS[family]:
            table[(obj, f"fit.{value}")] = _distribution_fit(
                obj, value, _input("sample/p1")
            )
    for family in MULTIVARIATE_FAMILIES:
        obj = f"multivariate.{family}"
        for value in MULTIVARIATE_FIT_METHODS[family]:
            for dim in MULTIVARIATE_DIMENSIONS:
                table[(obj, f"fit.{value}/d{dim}")] = _distribution_fit(
                    obj, value, _input(f"sample/d{dim}")
                )
        if obj in ESTIMATOR_OPTIONS:
            _estimator_option_fits(table, obj, MULTIVARIATE_FIT_METHODS[family])
    for copula, values in COPULA_FIT_METHODS.items():
        obj = f"copulas.{copula}"
        for dim in COPULA_DIMENSIONS[copula]:
            x = _input(f"sample/x/d{dim}")
            table[(obj, f"fit/d{dim}")] = {
                "method": "fit",
                "call": [x],
                "kwargs": {},
                "loglikelihood": "loglikelihood",
            }
            table[(obj, f"fit_marginals/d{dim}")] = {
                "method": "fit_marginals",
                "call": [x],
                "kwargs": {},
                "loglikelihood": "marginals",
            }
            for value in values:
                table[(obj, f"fit_copula.{value}/d{dim}")] = {
                    "method": "fit_copula",
                    "value": value,
                    "call": [_input(f"sample/u/d{dim}")],
                    "kwargs": {"method": value},
                    "loglikelihood": "copula_logpdf",
                }
        if obj in ESTIMATOR_OPTIONS:
            _estimator_option_fits(table, obj, values)
    for model, (orders, series) in TIMESERIES_MODELS.items():
        _timeseries_fits(
            table,
            f"timeseries.{model}",
            "",
            orders,
            series,
            TIMESERIES_FIT_MODES[model],
        )
    for setup, constructor in ARMA_GARCH_SETUPS.items():
        _timeseries_fits(
            table,
            "timeseries.ArmaGarch",
            f"/{setup}",
            constructor,
            ARMA_GARCH_SERIES,
            TIMESERIES_FIT_MODES["ArmaGarch"],
        )
    y = _input(ARMA_GARCH_SERIES)
    for function in TWO_STAGE_FUNCTIONS:
        table[(function, "arma")] = {
            "model": {"object": "timeseries.ARMA", "kwargs": {"p": 1, "q": 1}},
            "method": "fit",
            "call": [y],
            "kwargs": {},
        }
        table[(function, "garch")] = {
            "model": {"object": "timeseries.GARCH", "kwargs": {"p": 1, "q": 1}},
            "method": "fit",
            "call": [
                {
                    "$fitted": "arma",
                    "$method": "residuals",
                    "$call": [y],
                    "$output": "residuals",
                }
            ],
            "kwargs": {},
        }
    return table


def _fitted(
    obj: str,
    case_id: str,
    method: str,
    configuration: str,
    call: Iterable[object] = (),
    kwargs: Mapping[str, object] | None = None,
) -> Case:
    """Return a case of a method of the fitted object of a configuration."""
    args: dict[str, object] = {"fitted": configuration}
    if call:
        args["call"] = list(call)
    if kwargs:
        args["kwargs"] = dict(kwargs)
    return Case(obj, case_id, method, "fit", False, args)


def _option_id(option: str, value: object) -> str:
    """Return the part of a case id that names one value of an option.

    A case id holds no whitespace, so a space in the value is written as an
    underscore; the case's arguments hold the value itself.
    """
    return f"{option}={str(value).replace(' ', '_')}"


#: The methods of a fitted time series model that take an optional series: called
#: without it they return what the fit kept, with it they compute again.
OPTIONAL_SERIES_METHODS: tuple[str, ...] = (
    "loglikelihood",
    "aic",
    "bic",
    "standard_errors",
    "cov_matrix",
    "acf",
    "pacf",
    "ljung_box",
    "arch_lm",
    "adf_residuals",
    "kpss_residuals",
)


def _fitted_model_cases(
    obj: str, setup: str, kind: str, series: str, modes: tuple[str, ...]
) -> list[Case]:
    """Return the fit cases of one time series model and the cases of its methods.

    Every mode of ``init`` has its fit case.  The methods of the fitted model are
    called on the fit of the default mode: once without the series where it is
    optional, which returns what the fit kept, and once on the training series.  Each
    value of an option with a fixed set of values is recorded once, on the training
    series, the other options at their defaults: ``init`` on ``loglikelihood``
    (``loglikelihood`` of the training series at the default ``init`` is an output of
    the fit case), ``cov_type`` on ``cov_matrix``, ``regression`` on
    ``adf_residuals``, ``regression`` by ``lags_choice`` on ``kpss_residuals``, and
    ``dof_correction`` by ``on`` (where the class has it) on ``ljung_box``.
    """
    suffix = f"/{setup}" if setup else ""
    fit = f"fit.{modes[0]}{suffix}"
    y = _input(series)
    cases = [Case(obj, fit, "fit", "fit", False, {"fit": fit})]

    def add(case_id: str, method: str, /, *call: object, **kwargs: object) -> None:
        """Append a case of a method of the default fit.

        The two parameters are positional only, so that a keyword argument of the
        method, such as ``forecast``'s own ``method``, can be passed through.
        """
        cases.append(_fitted(obj, case_id + suffix, method, fit, call, kwargs))

    for method in OPTIONAL_SERIES_METHODS:
        add(method, method)
    for init in TIMESERIES_INIT_MODES[kind][1:]:
        add(f"loglikelihood/y/init={init}", "loglikelihood", y, init=init)
    for method in OPTIONAL_SERIES_METHODS[1:]:
        add(f"{method}/y", method, y)
    if kind == "joint":
        for cov_type in ("classic", "opg"):
            add(f"cov_matrix/y/cov_type={cov_type}", "cov_matrix", y, cov_type=cov_type)
    if kind == "mean":
        add("ljung_box/y/dof_correction=False", "ljung_box", y, dof_correction=False)
    else:
        add("ljung_box/y/on=squared_residuals", "ljung_box", y, on="squared_residuals")
        add("ljung_box/y/dof_correction=False", "ljung_box", y, dof_correction=False)
        add(
            "ljung_box/y/on=squared_residuals/dof_correction=False",
            "ljung_box",
            y,
            on="squared_residuals",
            dof_correction=False,
        )
    for regression in ("n", "ct"):
        add(
            f"adf_residuals/y/regression={regression}",
            "adf_residuals",
            y,
            regression=regression,
        )
    for regression, lags_choice in (("c", "long"), ("ct", "short"), ("ct", "long")):
        add(
            f"kpss_residuals/y/regression={regression}/lags_choice={lags_choice}",
            "kpss_residuals",
            y,
            regression=regression,
            lags_choice=lags_choice,
        )
    for method in ("conditional_mean", "conditional_variance", "residuals"):
        add(f"{method}/y", method, y)
    if kind != "joint":
        # ArmaGarch has no standardised_residuals; its residuals return both.
        add("standardised_residuals/y", "standardised_residuals", y)
    add("terminal_state_from/y", "terminal_state_from", y)
    add("confidence_intervals", "confidence_intervals")
    add("stats", "stats")
    horizon = FORECAST_HORIZON
    add(f"forecast/analytical/h={horizon}", "forecast", horizon, method="analytical")
    if (obj, setup) in ONE_STEP_ANALYTICAL_FORECAST:
        add("forecast/analytical/h=1", "forecast", 1, method="analytical")
    add(
        f"forecast/simulation/h={horizon}",
        "forecast",
        horizon,
        method="simulation",
        n_paths=SAMPLE_SIZE,
        key=_key(SAMPLING_SEED),
    )
    add("rvs", "rvs", SAMPLE_SIZE, key=_key(SAMPLING_SEED))
    for mode in modes[1:]:
        name = f"fit.{mode}{suffix}"
        cases.append(Case(obj, name, "fit", "fit", False, {"fit": name}))
    return cases


def _fit_cases() -> list[Case]:
    """Return the cases of the fit tier, every object's in a fixed order."""
    table = fit_configurations()
    cases: list[Case] = []
    for (obj, name), spec in table.items():
        if obj.startswith(("univariate.", "multivariate.", "copulas.")):
            cases.append(
                Case(obj, name, str(spec["method"]), "fit", False, {"fit": name})
            )
    for family in FITTER_FAMILIES:
        cases.append(
            Case(
                "univariate.univariate_fitter",
                family,
                "__call__",
                "fit",
                False,
                {"call": [_input(f"{family}/sample/p1")]},
            )
        )
    # Every value of an option of univariate_fitter other than the default, alone; the
    # default case is the family's own case above.
    for option, values in FITTER_OPTIONS.items():
        for value in values[1:]:
            cases.append(
                Case(
                    "univariate.univariate_fitter",
                    f"{FITTER_OPTIONS_FAMILY}/{_option_id(option, value)}",
                    "__call__",
                    "fit",
                    False,
                    {
                        "call": [_input(f"{FITTER_OPTIONS_FAMILY}/sample/p1")],
                        "kwargs": {option: value},
                    },
                )
            )
    cases.append(
        Case(
            "univariate.batch_univariate_fitter",
            "columns",
            "__call__",
            "fit",
            False,
            {"call": [_input("columns")]},
        )
    )
    cases.append(
        Case(
            "univariate.batch_univariate_fitter",
            "/".join(
                [
                    "columns",
                    *(_option_id(o, v) for o, v in BATCH_FITTER_OPTIONS.items()),
                ]
            ),
            "__call__",
            "fit",
            False,
            {"call": [_input("columns")], "kwargs": dict(BATCH_FITTER_OPTIONS)},
        )
    )
    for model, (_, series) in TIMESERIES_MODELS.items():
        kind = "mean" if model in TIMESERIES_MEAN_MODELS else "variance"
        cases += _fitted_model_cases(
            f"timeseries.{model}", "", kind, series, TIMESERIES_FIT_MODES[model]
        )
    for setup in ARMA_GARCH_SETUPS:
        cases += _fitted_model_cases(
            "timeseries.ArmaGarch",
            setup,
            "joint",
            ARMA_GARCH_SERIES,
            TIMESERIES_FIT_MODES["ArmaGarch"],
        )

    def two_stage(obj: str, case_id: str, **kwargs: object) -> Case:
        """Return a case of a two-stage function on the two fitted models."""
        args: dict[str, object] = {
            "call": [
                {"$fitted": "arma"},
                {"$fitted": "garch"},
                _input(ARMA_GARCH_SERIES),
            ]
        }
        if kwargs:
            args["kwargs"] = dict(kwargs)
        return Case(obj, case_id, "__call__", "fit", False, args)

    cases.append(two_stage("timeseries.two_stage_cov", "default"))
    # Each value of arma_init and of var_init once, the other options at their
    # defaults; the defaults themselves are those of the case above.
    for value in TIMESERIES_INIT_MODES["mean"][1:]:
        cases.append(
            two_stage("timeseries.two_stage_cov", f"arma_init={value}", arma_init=value)
        )
    for value in TIMESERIES_INIT_MODES["variance"][1:]:
        cases.append(
            two_stage("timeseries.two_stage_cov", f"var_init={value}", var_init=value)
        )
    cases.append(two_stage("timeseries.two_stage_standard_errors", "default"))
    return cases


# ---------------------------------------------------------------------------
# The case list, the recipes and the references between them
# ---------------------------------------------------------------------------


def all_cases(*, include_dropped: bool = False) -> tuple[Case, ...]:
    """Return every recorded case, in a fixed order.

    Parameters
    ----------
    include_dropped : bool, optional
        Keep the cases listed in :data:`DROPPED`, which are not recorded.  Only the
        tests of this table use it.  Default ``False``.

    Returns
    -------
    tuple of Case
        The cases of the evaluation tier, those of the univariate, multivariate and
        copula objects, of the time series helper functions, of ``copulax.special``,
        ``copulax.stats`` and ``DataScaler``, then those of the fit tier.  The cases
        listed in :data:`DROPPED` are left out unless ``include_dropped`` is true.
    """
    cases = (
        _univariate_cases()
        + _multivariate_cases()
        + _copula_cases()
        + _timeseries_cases()
        + _special_cases()
        + _stats_cases()
        + _preprocessing_cases()
        + _fit_cases()
    )
    if include_dropped:
        return tuple(cases)
    return tuple(case for case in cases if (case.obj, case.case_id) not in DROPPED)


def input_recipes() -> dict[str, dict[str, object]]:
    """Return the recipe of every input, by its name.

    A recipe is a mapping whose ``"build"`` names what the driver does; the other
    fields are its arguments, and the fields ``"of"`` (a name or a list of names),
    ``"params"`` and ``"q"`` name other inputs it is built from
    (:func:`recipe_dependencies`).  The builds are:

    ``"example_params"``
        ``obj.example_params(**kwargs)``, stored leaf by leaf.
    ``"rescale"``
        :func:`rescale_params` of ``family`` applied to the input ``of``.
    ``"literal"``
        ``value``: a number, a list (of lists) of numbers, or a mapping of names to
        numbers stored leaf by leaf.
    ``"linspace"``
        ``numpy.linspace(start, stop, num)``.
    ``"ppf_grid"``
        ``obj.ppf(q, params, brent=True)``, which must be finite and strictly
        increasing.
    ``"support_edges"``
        ``[lower - 1, lower, upper, upper + 1]`` of ``obj.support(params)``: each end
        of the support with one unit beyond it; an infinite end appears twice.
    ``"normal"``, ``"uniform"``, ``"gamma"``
        Draws of ``shape`` from ``jax.random`` with the key of ``seed`` (and the shape
        parameter ``alpha`` of the gamma law).
    ``"correlated_normal"``
        ``z @ matrix + offset`` for ``n`` standard normal rows ``z`` drawn with the
        key of ``seed``.
    ``"series"``
        The series ``name`` of the frozen corpus of time series.
    ``"sample"``
        ``size`` draws of the public sampler ``method`` of ``obj`` (``rvs`` or
        ``copula_rvs``) under the parameters ``params``, with the key of ``seed``;
        every draw must be finite.
    ``"columns"``
        The one-dimensional inputs ``of``, stacked as the columns of one array.

    Returns
    -------
    dict of str to dict
        The recipes, by input name.
    """
    recipes: dict[str, dict[str, object]] = {}
    for part in (
        _univariate_recipes(),
        _multivariate_recipes(),
        _copula_recipes(),
        _timeseries_recipes(),
        _special_recipes(),
        _stats_recipes(),
        _preprocessing_recipes(),
        _fit_recipes(),
    ):
        recipes.update(part)
    return recipes


def recipe_dependencies(recipe: Mapping[str, object]) -> tuple[str, ...]:
    """Return the names of the inputs a recipe is built from.

    Parameters
    ----------
    recipe : Mapping of str to object
        A recipe of :func:`input_recipes`.

    Returns
    -------
    tuple of str
        The values of its fields ``"of"``, ``"params"`` and ``"q"``, in that order;
        a list of names in ``"of"`` gives each of them, in its order.
    """
    names: list[str] = []
    for field in ("of", "params", "q"):
        if field not in recipe:
            continue
        value = recipe[field]
        if isinstance(value, list):
            names += [str(name) for name in value]
        else:
            names.append(str(value))
    return tuple(names)


def _item_references(item: object) -> list[str]:
    """Return the input names an item or a structure of items refers to."""
    if isinstance(item, Mapping):
        if "$input" in item:
            return [str(item["$input"])]
        if "$params" in item:
            return [str(item["$params"])]
        return [name for value in item.values() for name in _item_references(value)]
    if isinstance(item, list):
        return [name for value in item for name in _item_references(value)]
    return []


def _fitted_references(item: object) -> list[str]:
    """Return the configurations the ``$fitted`` items of a structure name."""
    if isinstance(item, Mapping):
        names = [str(item["$fitted"])] if "$fitted" in item else []
        return names + [
            name for value in item.values() for name in _fitted_references(value)
        ]
    if isinstance(item, list):
        return [name for value in item for name in _fitted_references(value)]
    return []


def _unique(names: Iterable[str]) -> tuple[str, ...]:
    """Return the names without repetition, in the order of first appearance."""
    return tuple(dict.fromkeys(names))


def case_configurations(case: Case) -> tuple[str, ...]:
    """Return the fit configurations a case names, without repetition.

    Parameters
    ----------
    case : Case
        The case.

    Returns
    -------
    tuple of str
        The configuration of its ``"fit"`` or ``"fitted"`` key, then those of the
        ``$fitted`` items of its arguments, in the order of first appearance; empty
        for a case of the evaluation tier.
    """
    args = dict(case.args)
    direct = [str(args[key]) for key in ("fit", "fitted") if key in args]
    rest = {key: value for key, value in args.items() if key not in ("fit", "fitted")}
    return _unique(direct + _fitted_references(rest))


def _configuration_arguments(spec: Mapping[str, object]) -> tuple[object, ...]:
    """Return a configuration's arguments: its constructor's, positional, keyword."""
    model = dict(spec.get("model", {}))
    return (model.get("kwargs", {}), spec.get("call", []), spec.get("kwargs", {}))


def configuration_dependencies(spec: Mapping[str, object]) -> tuple[str, ...]:
    """Return the configurations whose fitted objects a configuration's arguments name.

    Parameters
    ----------
    spec : Mapping of str to object
        A configuration of :func:`fit_configurations`.

    Returns
    -------
    tuple of str
        The configurations of the ``$fitted`` items of its constructor's arguments,
        its positional and its keyword arguments, without repetition.
    """
    return _unique(
        name
        for part in _configuration_arguments(spec)
        for name in _fitted_references(part)
    )


def needed_configurations(
    obj: str,
    names: Iterable[str],
    table: Mapping[tuple[str, str], Mapping[str, object]] | None = None,
) -> tuple[str, ...]:
    """Return the configurations ``names`` and those they need, each after its needs.

    Parameters
    ----------
    obj : str
        The object the configurations belong to.
    names : iterable of str
        Names of configurations of ``obj``.
    table : Mapping, optional
        The configurations, as :func:`fit_configurations` returns them.  Default:
        :func:`fit_configurations` is called.

    Returns
    -------
    tuple of str
        Every configuration named or needed by one named, each once, after the
        configurations it needs.

    Raises
    ------
    KeyError
        If a configuration named or needed is not one of ``obj``.
    ValueError
        If configurations need each other in a cycle.
    """
    names = list(names)
    if not names:
        return ()
    configurations = fit_configurations() if table is None else table
    order: list[str] = []
    visiting: set[str] = set()

    def visit(name: str) -> None:
        """Append ``name`` to ``order`` after the configurations it needs."""
        if name in order:
            return
        if name in visiting:
            raise ValueError(f"{obj}: the configuration {name!r} needs itself")
        if (obj, name) not in configurations:
            raise KeyError(f"{obj}: no fit configuration {name!r}")
        visiting.add(name)
        for dependency in configuration_dependencies(configurations[(obj, name)]):
            visit(dependency)
        visiting.discard(name)
        order.append(name)

    for name in names:
        visit(name)
    return tuple(order)


def case_references(case: Case) -> tuple[str, ...]:
    """Return the full names of the inputs a case reads, without repetition.

    Parameters
    ----------
    case : Case
        The case.

    Returns
    -------
    tuple of str
        ``"<obj>/<name>"`` for every ``$input`` and ``$params`` item of its arguments,
        then of the arguments of every fit configuration the case needs, in the
        order of first appearance.
    """
    names = list(_item_references(dict(case.args)))
    configurations = case_configurations(case)
    if configurations:
        table = fit_configurations()
        for name in needed_configurations(case.obj, configurations, table):
            for part in _configuration_arguments(table[(case.obj, name)]):
                names += _item_references(part)
    return _unique(f"{case.obj}/{name}" for name in names)


def input_group(name: str, recipes: Mapping[str, object]) -> str:
    """Return the recipe that builds a stored input or a part of one.

    Parameters
    ----------
    name : str
        A full input name, such as ``"univariate.gamma/params/p0/alpha"`` or
        ``"copulas.clayton_copula/params/d2"``.
    recipes : Mapping
        The recipes, by name, as :func:`input_recipes` returns them.

    Returns
    -------
    str
        ``name`` itself when it has a recipe, otherwise its longest prefix, ending
        before a ``/``, that has one.

    Raises
    ------
    KeyError
        If neither ``name`` nor any such prefix has a recipe.
    """
    parts = name.split("/")
    for end in range(len(parts), 0, -1):
        candidate = "/".join(parts[:end])
        if candidate in recipes:
            return candidate
    raise KeyError(f"no recipe builds the input {name!r}")


def input_present(group: str, names: Iterable[str]) -> bool:
    """Whether the input a recipe builds is among stored input names.

    A recipe builds one array named after it, or a parameter mapping stored as one
    array per leaf below its name.

    Parameters
    ----------
    group : str
        The name of a recipe, such as ``"univariate.gamma/params/p0"``.
    names : iterable of str
        The names of the stored inputs.

    Returns
    -------
    bool
        True when ``group`` itself or a name below ``group + "/"`` is stored.
    """
    prefix = group + "/"
    return any(name == group or name.startswith(prefix) for name in names)


def required_inputs(cases: Iterable[Case]) -> tuple[str, ...]:
    """Return the recipes the cases need, each after the recipes it is built from.

    Parameters
    ----------
    cases : iterable of Case
        The cases.

    Returns
    -------
    tuple of str
        Recipe names: those of the inputs the cases read and, before each, those it
        is built from, each once.

    Raises
    ------
    KeyError
        If a case reads an input that no recipe builds.
    ValueError
        If the recipes depend on each other in a cycle.
    """
    recipes = input_recipes()
    order: list[str] = []
    visiting: set[str] = set()

    def visit(group: str) -> None:
        """Append ``group`` to ``order`` after the recipes it is built from."""
        if group in order:
            return
        if group in visiting:
            raise ValueError(f"the recipe of {group!r} depends on itself")
        visiting.add(group)
        for dependency in recipe_dependencies(recipes[group]):
            visit(input_group(dependency, recipes))
        visiting.discard(group)
        order.append(group)

    for case in cases:
        for name in case_references(case):
            visit(input_group(name, recipes))
    return tuple(order)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

_SAVE = "writes a file in a format that is to be replaced, so its output is not pinned"
_PLOT = "draws a matplotlib figure and returns None: there is no value to record"
_PLOT_CORRELATION = (
    "draws a stem plot and returns its matplotlib Axes; the values drawn are those of "
    "acf and pacf, which have cases"
)
_PLOT_TIMESERIES = (
    "draws the series with the fitted conditional mean or variance and returns its "
    "matplotlib Axes; the values drawn come from methods that have cases"
)
_PLOT_SCATTER = (
    "draws the series against the fitted conditional mean or variance and returns a "
    "tuple of matplotlib Axes; the values drawn come from methods that have cases"
)
_SUMMARY = (
    "returns a printable table as text; the parameters, standard errors and "
    "diagnostics it prints come from methods that have cases"
)
_SLOW_TIER = "exercised by the suite in its slow tier only"
_RETIRED = "retired in 4.0.0 (the project's decision of 3 December 2026)"

#: The public methods that have no case, by ``(obj, method)``, each with its reason.
EXEMPT: dict[tuple[str, str], str] = {
    ("get_random_key", "__call__"): "returns a fresh key on every call, by design",
    ("load", "__call__"): "reads the files of save, whose format is to be replaced",
    **{(f"univariate.{family}", "plot"): _PLOT for family in UNIVARIATE_FAMILIES},
    **{(f"univariate.{family}", "save"): _SAVE for family in UNIVARIATE_FAMILIES},
    **{(f"multivariate.{family}", "save"): _SAVE for family in MULTIVARIATE_FAMILIES},
    **{(f"copulas.{copula}", "save"): _SAVE for copula in COPULA_DIMENSIONS},
    **{
        (f"copulas.{copula}", method): _SLOW_TIER
        for copula in SLOW_TIER_COPULAS
        for method in ("fit", "fit_copula", "fit_marginals")
    },
    ("timeseries.plot_acf", "__call__"): _PLOT_CORRELATION,
    ("timeseries.plot_pacf", "__call__"): _PLOT_CORRELATION,
    **{
        (f"timeseries.{model}", method): reason
        for model in TIMESERIES_CLASSES
        for method, reason in (
            ("plot_acf", _PLOT_CORRELATION),
            ("plot_pacf", _PLOT_CORRELATION),
            ("plot_scatter", _PLOT_SCATTER),
            ("plot_timeseries", _PLOT_TIMESERIES),
            ("save", _SAVE),
            ("summary", _SUMMARY),
        )
    },
    ("preprocessing.DataScaler", "save"): _SAVE,
}

#: The values of ``_supported_methods`` that no fit configuration records, by
#: ``(obj, callable, value)``, each with its reason.
EXEMPT_VALUES: dict[tuple[str, str, str], str] = {
    **{
        (f"copulas.{copula}", "fit_copula", value): _RETIRED
        for copula in SLOW_TIER_COPULAS
        for value in RETIRED_COPULA_METHODS
    },
    **{
        (f"copulas.{copula}", "fit_copula", "fc_mle"): _SLOW_TIER
        for copula in SLOW_TIER_COPULAS
    },
}

#: The cases that raise, by ``(precision, obj, case_id)``: the type name of the
#: exception, each entry with the reason found by reading the library.
EXPECTED_ERRORS: dict[tuple[str, str, str], str] = {
    # EGARCH and TGARCH have a closed-form analytical forecast for one step only and
    # raise for a horizon of two or more (copulax/_src/timeseries/_variance/egarch.py
    # and tgarch.py); ArmaGarch raises likewise when its variance model lacks a
    # multi-step formula (copulax/_src/timeseries/_joint/arma_garch.py).
    **{
        (precision, obj, f"forecast/analytical/h={FORECAST_HORIZON}{suffix}"): (
            "ValueError"
        )
        for precision in ("float64", "float32")
        for obj, setup in sorted(ONE_STEP_ANALYTICAL_FORECAST)
        for suffix in [f"/{setup}" if setup else ""]
    },
}

#: The cases with floating outputs in another precision than the working one, by
#: ``(precision, obj, case_id)``: the dtype name of those outputs, each entry with
#: the reason found by reading the library.
EXPECTED_DTYPES: dict[tuple[str, str, str], str] = {
    # GenNormal.stats returns the skewness as the literal jnp.float32(0.0), whatever
    # the precision of the run.
    **{
        ("float64", "univariate.gen_normal", f"stats/{pset}"): "float32"
        for pset in PARAMETER_SETS
    },
    # The example parameters of an Archimedean copula hold theta as
    # jnp.float32(default), whatever the precision of the run; the independence
    # copula has no theta.
    **{
        ("float64", f"copulas.{copula}", f"example_params/d{dim}"): "float32"
        for copula in ARCHIMEDEAN_COPULAS
        if copula != "independence_copula"
        for dim in COPULA_DIMENSIONS[copula]
    },
    # The stats of an ARMA model without an MA part (AR) or an AR part (MA) give
    # the moduli of the missing polynomial's roots as jnp.abs of
    # jnp.zeros((0,), dtype=jnp.complex64), an empty float32 array, whatever the
    # precision of the run (stats in copulax/_src/timeseries/_mean/_arma_base.py,
    # ar_polynomial_roots in copulax/_src/timeseries/_stationarity.py).
    ("float64", "timeseries.AR", "stats"): "float32",
    ("float64", "timeseries.MA", "stats"): "float32",
}

#: The cases removed from :func:`all_cases`, by ``(obj, case_id)``, each with the
#: measured seconds, memory or deviation that removed it.
DROPPED: dict[tuple[str, str], str] = {}
