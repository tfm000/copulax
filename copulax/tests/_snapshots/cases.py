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

The names in items are relative to the case's object: ``{"$input": "grid/p0"}`` in a
case of ``univariate.gamma`` reads the stored input ``univariate.gamma/grid/p0``.

Inputs
------
Every array the library computes on is a stored input, built once in float64 and frozen
in ``inputs.npz``; each object has inputs of its own, named ``"<obj>/<what>"``.
Options (sizes, lags, dimensions, seeds, method names, flags, and the quantile options
of ``DataScaler``) are literals in the arguments.  :func:`input_recipes` maps the name
of each input to its recipe, plain data that the driver carries out; a parameter
mapping is stored as one array per leaf under its name, the distributions of a copula's
margins as their names.

Tables
------
:data:`EXEMPT` lists the public methods that have no case, each with its reason.
:data:`EXPECTED_ERRORS` and :data:`EXPECTED_DTYPES` list the cases whose recorded
outputs are an exception, or floating arrays of another precision than the working
one, so that a mistake of the driver cannot be recorded as the library's behaviour.
:data:`DROPPED` lists the cases removed because they were too slow, too large or not
reproducible.
"""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DROPPED",
    "EXEMPT",
    "EXPECTED_DTYPES",
    "EXPECTED_ERRORS",
    "TIERS",
    "Case",
    "affine_map",
    "all_cases",
    "case_references",
    "input_group",
    "input_present",
    "input_recipes",
    "recipe_dependencies",
    "required_inputs",
    "rescale_params",
]

#: The tiers a case can belong to: evaluation of a method from given inputs, or a fit.
TIERS: tuple[str, ...] = ("eval", "fit")


@dataclass(frozen=True)
class Case:
    """One recorded call of a public method or function.

    Attributes
    ----------
    obj : str
        The object, such as ``"univariate.gamma"`` or ``"timeseries.acf"``.
    case_id : str
        Unique within ``obj``, such as ``"logpdf/p1"``.  It may contain ``/``.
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
        The cases of the univariate, multivariate and copula objects, of the time
        series helper functions, of ``copulax.special``, ``copulax.stats`` and
        ``DataScaler``.  The cases listed in :data:`DROPPED` are left out unless
        ``include_dropped`` is true.
    """
    cases = (
        _univariate_cases()
        + _multivariate_cases()
        + _copula_cases()
        + _timeseries_cases()
        + _special_cases()
        + _stats_cases()
        + _preprocessing_cases()
    )
    if include_dropped:
        return tuple(cases)
    return tuple(case for case in cases if (case.obj, case.case_id) not in DROPPED)


def input_recipes() -> dict[str, dict[str, object]]:
    """Return the recipe of every input, by its name.

    A recipe is a mapping whose ``"build"`` names what the driver does; the other
    fields are its arguments, and the fields ``"of"``, ``"params"`` and ``"q"`` name
    other inputs it is built from (:func:`recipe_dependencies`).  The builds are:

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
        The values of its fields ``"of"``, ``"params"`` and ``"q"``, in that order.
    """
    return tuple(
        str(recipe[field]) for field in ("of", "params", "q") if field in recipe
    )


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
        in the order of first appearance.
    """
    names: list[str] = []
    for name in _item_references(dict(case.args)):
        full = f"{case.obj}/{name}"
        if full not in names:
            names.append(full)
    return tuple(names)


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

#: The public methods that have no case, by ``(obj, method)``, each with its reason.
EXEMPT: dict[tuple[str, str], str] = {
    ("get_random_key", "__call__"): "returns a fresh key on every call, by design",
    ("load", "__call__"): "reads the files of save, whose format is to be replaced",
    **{(f"univariate.{family}", "plot"): _PLOT for family in UNIVARIATE_FAMILIES},
    **{(f"univariate.{family}", "save"): _SAVE for family in UNIVARIATE_FAMILIES},
    **{(f"multivariate.{family}", "save"): _SAVE for family in MULTIVARIATE_FAMILIES},
    **{(f"copulas.{copula}", "save"): _SAVE for copula in COPULA_DIMENSIONS},
    ("timeseries.plot_acf", "__call__"): _PLOT_CORRELATION,
    ("timeseries.plot_pacf", "__call__"): _PLOT_CORRELATION,
    ("preprocessing.DataScaler", "save"): _SAVE,
}

#: The cases that raise, by ``(precision, obj, case_id)``: the type name of the
#: exception, each entry with the reason found by reading the library.
EXPECTED_ERRORS: dict[tuple[str, str, str], str] = {}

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
}

#: The cases removed from :func:`all_cases`, by ``(obj, case_id)``, each with the
#: measured seconds, memory or deviation that removed it.
DROPPED: dict[tuple[str, str], str] = {}
