"""The cases of the benchmark runner, and the calls they time.

Each case is one call of a public method or function of CopulAX, timed in a fresh
process by ``run.py`` beside this file.  :func:`list_cases` returns the cases in the
order they run, and the configurations that are not run, each with its reason;
:func:`prepare` builds the data and the arguments of one case and returns the call
to time.  Only the standard library and NumPy are imported when this module is
loaded: JAX and the package are imported inside those two functions, so that the
process of a case can time the import of the case's public subpackage before
anything else imports the package.

Every case names that subpackage, the one that holds the case's object, under
``import_module``: ``copulax.univariate`` for the evaluations, the univariate fits
and the fitter; ``copulax.multivariate`` for the multivariate fits and Kendall's
tau; ``copulax.copulas`` for the copula fits and the Frank draws;
``copulax.timeseries`` for the time-series fits.

The cases, in the order they run
--------------------------------
Every univariate family, at the parameter set ``p1`` of the snapshot store
(``copulax/tests/_snapshots``), one case per call:

- ``logpdf/<family>`` and ``cdf/<family>``: 10,000 equally spaced points between
  the smallest and the largest finite point of the family's stored grid for ``p1``;
- ``ppf/<family>``: 10,000 equally spaced probabilities from 0.001 to 0.999;
- ``ppf-brent/<family>/n<n>``: ``ppf`` with ``brent=True`` at 100, 1,000 and
  10,000 equally spaced probabilities of the same range (``n100``, ``n1_000``,
  ``n10_000``), approached in steps as described below;
- ``cdf-grad/<family>``: ``jax.jit(jax.grad(...))`` of the summed ``cdf`` with
  respect to the parameters, at 400 equally spaced points of the same range.

No sampler is involved in these, so a broken sampler cannot change their timings.
Every fit runs on 2,000 observations drawn once, in the set-up of its case, with the
object's own public sampler and the key of :data:`SEED`; a sampler that raises or
returns a value that is not finite makes the case an error, and no other source of
data replaces it:

- ``fit/<family>/<method>``: every method of every univariate family, on draws
  at ``p1``;
- ``fitter-repeat/no-gof`` and ``fitter-repeat/gof-ks``: ``univariate_fitter``
  with its defaults, which run no goodness-of-fit test, and with
  ``gof_test="ks"``, called ten times in one process on the same 2,000 standard
  normal draws of a NumPy generator;
- then, at d = 2, then at d = 5, then at d = 10:
  ``fit/<family>/<method>/d<d>`` for every method of every multivariate family, on
  draws at ``example_params(dim=d)``; ``fit_copula/<copula>/<method>/d<d>`` for
  every method of every copula's ``fit_copula``, on draws of ``copula_rvs`` at
  ``example_params(dim=d)``; and ``fit/<copula>/d<d>``, the joint fit of the
  margins and the copula with its defaults, on draws of ``rvs``, for the copulas
  of :data:`JOINT_FIT_COPULAS`;
- ``fit/GARCH(1,1)``, ``fit/EGARCH(1,1)`` and ``fit/ARMA(1,1)-GARCH(1,1)``, each
  with its defaults, on the series :data:`SERIES` of the frozen corpus of time
  series, read through the loader of the test suite
  (``copulax.tests._timeseries_helpers.series``).

The cases whose memory grows with their size are approached in steps, each size a
case of its own, run in ascending order of size: the root-finding quantile of every
family, above, and two more at the end of the run.  The runner decides from the
peaks of the smaller sizes whether a larger one starts (``run.py`` describes the
rule):

- ``corr/kendall/d5/n<n>``: ``copulax.multivariate.corr(x, method="kendall")`` on
  5 columns of standard normal draws of a NumPy generator, at n = 1,000, 2,500 and
  5,000 observations (``n1_000``, ``n2_500``, ``n5_000``);
- ``copula_rvs/frank_copula/d2/n<n>``: ``copula_rvs`` of the Frank copula at
  ``example_params(dim=2)``, 10,000, 100,000, 300,000 and 1,000,000 draws
  (``n10_000``, ``n100_000``, ``n300_000``, ``n1_000_000``); the last is the last
  case of the run.

What is built from the library
------------------------------
- The univariate families are the instances in ``copulax.univariate.continuous`` and
  ``copulax.univariate.discrete``; the multivariate families and the copulas are
  those in ``copulax.multivariate.distributions`` and
  ``copulax.copulas.distributions``.  Each is named by the attribute its public
  module exports it under.
- The methods of a fit are the names in the object's ``_supported_methods``, the
  set its ``fit`` or ``fit_copula`` checks the ``method`` argument against.  A fit
  that has no ``method`` argument lists its one method for documentation only: its
  case calls it without a ``method``, under that method's name.
- The dimensions of a copula are those of 2, 5 and 10 at which its
  ``example_params(dim=d)`` does not raise ``ValueError``; a dimension that it
  refuses is listed under ``not_run`` with the copula's message.

A family or a method added to the library later is therefore a case of the next run
without an edit here.  Written out, because the library has no way to say them:
the evaluated calls (:data:`EVALUATIONS`, and :data:`PPF_BRENT_SIZES` for the
root-finding quantile), the subpackage of each kind of case
(:data:`IMPORT_MODULES`), the copulas whose joint fit is timed
(:data:`JOINT_FIT_COPULAS`), the copulas none of whose fits is run
(:data:`SLOW_COPULAS`), the time-series models, the repeated calls of the fitter and
the two stepped cases at the end.
"""

import inspect
import itertools
from collections.abc import Callable, Iterable, Mapping
from types import ModuleType
from typing import Any

import numpy as np

__all__ = [
    "DIMENSIONS",
    "EVALUATIONS",
    "FITTER_REPEATS",
    "FRANK_FULL_LIMIT_MB",
    "FRANK_SIZES",
    "IMPORT_MODULES",
    "JOINT_FIT_COPULAS",
    "KENDALL_SIZES",
    "MEMORY_LIMIT_MB",
    "PPF_BRENT_SIZES",
    "SEED",
    "SERIES",
    "SLOW_COPULAS",
    "list_cases",
    "prepare",
]

#: The seed of every JAX key and of every NumPy generator of the cases.
SEED = 0

#: The number of observations of every fit.
FIT_OBSERVATIONS = 2_000

#: The parameter set of the snapshot store at which the univariate families are
#: evaluated and from which the data of their fits are drawn.
PARAMETER_SET = "p1"

#: The number of points of ``logpdf`` and ``cdf``, and of probabilities of ``ppf``.
EVALUATION_POINTS = 10_000

#: The smallest and the largest probability given to ``ppf``.
PROBABILITIES = (0.001, 0.999)

#: The number of points of the gradient of the summed ``cdf``.
GRADIENT_POINTS = 400

#: The calls evaluated at full size for every univariate family, beside the
#: root-finding quantile and the gradient: the benchmark's selection, written out.
EVALUATIONS: tuple[str, ...] = ("logpdf", "cdf", "ppf")

#: The numbers of probabilities of the root-finding quantile, ``ppf(...,
#: brent=True)``, in their order: the steps and the full size of every family.
PPF_BRENT_SIZES: tuple[int, ...] = (100, 1_000, 10_000)

#: The dimensions of the multivariate and copula fits, in the order they run.
DIMENSIONS: tuple[int, ...] = (2, 5, 10)

#: The copulas none of whose fits is run.  Written out, as the library cannot say
#: what a fit costs: every fit of these two takes minutes to hours, and the status
#: audit of December 2026 timed them.  The suite's slow tier also holds jit-wrapped
#: multivariate EM fits, time-series fits with GH innovations and finite-difference
#: Hessian checks; none of these is a case here.
SLOW_COPULAS: tuple[str, ...] = ("gh_copula", "skewed_t_copula")

#: The reason given in ``not_run`` for every fit of the copulas of SLOW_COPULAS.
SLOW_COPULA_REASON = (
    "every fit of this copula takes minutes to hours; the status audit of December "
    "2026 timed them"
)

#: The copulas whose joint fit (``fit``: the margins, then the copula) is timed
#: beside their ``fit_copula``: the benchmark's selection, written out.
JOINT_FIT_COPULAS: tuple[str, ...] = ("gaussian_copula", "student_t_copula")

#: The series of the frozen corpus of time series that the models are fitted to.
SERIES = "ar1garch11_p050_m010_n2000_s13"

#: The keyword arguments of the two repeated calls of ``univariate_fitter``, by the
#: label of their case: its defaults, which run no goodness-of-fit test, and the
#: Kolmogorov-Smirnov test.
FITTER_REPEATS: dict[str, dict[str, str]] = {
    "no-gof": {},
    "gof-ks": {"gof_test": "ks"},
}

#: The number of calls after the first of an ordinary case, and of a
#: ``fitter-repeat`` case.  The runner lowers both for a slow first call.
FURTHER_CALLS = 5
FITTER_FURTHER_CALLS = 9

#: The number of columns, and the numbers of observations in their order, of the
#: Kendall's tau cases.
KENDALL_DIMENSION = 5
KENDALL_SIZES: tuple[int, ...] = (1_000, 2_500, 5_000)

#: The dimension, and the numbers of draws in their order, of the Frank cases.
FRANK_DIMENSION = 2
FRANK_SIZES: tuple[int, ...] = (10_000, 100_000, 300_000, 1_000_000)

#: The resident-memory limit of every case, in MB of 2**20 bytes: 8 GB.
MEMORY_LIMIT_MB = 8 * 1024

#: The limit of the one case of a million Frank draws, the last of FRANK_SIZES:
#: 12 GB.  The smaller Frank sizes have MEMORY_LIMIT_MB.
FRANK_FULL_LIMIT_MB = 12 * 1024

#: The public subpackage that holds the object of each kind of case, whose import
#: the process of the case times: what a user of the case imports before the first
#: call.  Written out from where each object is exported.
IMPORT_MODULES: dict[str, str] = {
    "univariate-evaluation": "copulax.univariate",
    "univariate-gradient": "copulax.univariate",
    "univariate-fit": "copulax.univariate",
    "fitter-repeat": "copulax.univariate",
    "multivariate-fit": "copulax.multivariate",
    "kendall": "copulax.multivariate",
    "copula-fit": "copulax.copulas",
    "copula-joint-fit": "copulax.copulas",
    "frank": "copulax.copulas",
    "timeseries-fit": "copulax.timeseries",
}


def _case(case_id: str, kind: str, **fields: Any) -> dict[str, Any]:
    """Return the description of one case, as plain data.

    Args:
        case_id: The identifier of the case, unique in the run.
        kind: The kind of case, which :func:`prepare` dispatches on and which
            names its subpackage in :data:`IMPORT_MODULES`.
        **fields: The arguments of the kind, and ``limit_mb`` or
            ``further_calls`` where they differ from :data:`MEMORY_LIMIT_MB` and
            :data:`FURTHER_CALLS`.

    Returns:
        A mapping that ``json.dumps`` accepts, with the keys ``id``, ``kind``,
        ``import_module``, ``limit_mb``, ``further_calls`` and the fields.
    """
    case: dict[str, Any] = {
        "id": case_id,
        "kind": kind,
        "import_module": IMPORT_MODULES[kind],
        "limit_mb": MEMORY_LIMIT_MB,
        "further_calls": FURTHER_CALLS,
    }
    case.update(fields)
    return case


def _exported(module: ModuleType, instances: Iterable[Any]) -> list[tuple[str, Any]]:
    """Name each instance by the public attribute its module exports it under.

    Args:
        module: A public module of the package, such as ``copulax.univariate``.
        instances: The objects of the module's registry.

    Returns:
        ``(name, instance)`` pairs sorted by name; an instance exported under two
        names takes the first in sorted order.

    Raises:
        LookupError: If the module exports an instance under no public name.
    """
    exported = []
    for instance in instances:
        names = sorted(
            name
            for name, value in vars(module).items()
            if value is instance and not name.startswith("_")
        )
        if not names:
            raise LookupError(f"{module.__name__} exports {instance!r} under no name")
        exported.append((names[0], instance))
    return sorted(exported, key=lambda pair: pair[0])


def _methods(fit: Callable[..., Any], listed: Iterable[str]) -> list[tuple[str, bool]]:
    """Return the methods of a fit, each with whether it is passed as ``method``.

    Args:
        fit: The bound ``fit`` or ``fit_copula`` of a public object.
        listed: The object's ``_supported_methods``.

    Returns:
        ``(name, pass_method)`` pairs sorted by name.  A fit with a ``method``
        argument gives every listed name with ``True``.  A fit without one gives a
        single pair with ``False``: its one listed name, or ``"default"`` if it
        lists none or several.
    """
    names = sorted(listed)
    if "method" in inspect.signature(fit).parameters:
        return [(name, True) for name in names] or [("default", False)]
    return [(names[0] if len(names) == 1 else "default", False)]


def _refusal(copula: Any, dim: int) -> str | None:
    """Return why a copula refuses a dimension, or None if it accepts it.

    Args:
        copula: A copula of ``copulax.copulas``.
        dim: The dimension asked for.

    Returns:
        The text of the ``ValueError`` that ``example_params(dim=dim)`` raises, or
        None if it returns.  Any other exception is left to propagate.
    """
    try:
        copula.example_params(dim=dim)
    except ValueError as exc:
        return f"the copula refuses d = {dim}: example_params raises ValueError: {exc}"
    return None


def _timeseries_models() -> dict[str, Callable[[], Any]]:
    """Return the time-series models of the cases, each as its constructor.

    The three models are the benchmark's selection, written out.  The variance
    model of ``ArmaGarch`` is passed explicitly, so that a change of its default
    cannot change what the case times.

    Returns:
        A constructor of each model, by the label its case id carries.
    """
    from copulax import timeseries

    return {
        "GARCH(1,1)": lambda: timeseries.GARCH(p=1, q=1),
        "EGARCH(1,1)": lambda: timeseries.EGARCH(p=1, q=1),
        "ARMA(1,1)-GARCH(1,1)": lambda: timeseries.ArmaGarch(
            mean_order=(1, 1), var_model=timeseries.GARCH, var_order=(1, 1)
        ),
    }


def _stepped(
    prefix: str,
    kind: str,
    sizes: tuple[int, ...],
    growth: str,
    full_limit_mb: int,
    **fields: Any,
) -> list[dict[str, Any]]:
    """Return the cases of a size approached in steps, in ascending order of size.

    A size is written with an underscore between thousands (``n10_000``), so that
    the id of one size never contains that of another and ``--only`` with a whole
    id selects that size alone.

    Args:
        prefix: The id of the cases without the size, such as
            ``"corr/kendall/d5"``.
        kind: The kind of the cases.
        sizes: Three or more sizes in ascending order, the full size last.
        growth: How the peak memory grows with the size: ``"linear"`` or
            ``"square"``.
        full_limit_mb: The memory limit of the full size; every smaller size has
            :data:`MEMORY_LIMIT_MB`.
        **fields: Further arguments of every case.

    Returns:
        One case per size, each carrying ``steps``: the id without the size
        (``series``), the position of its size (``index``), the ids and the sizes of
        every size of the case (``ids``, ``sizes``) and the growth.  The runner runs
        the first two sizes, and extrapolates the peak of every later size from the
        peaks of the two before it before deciding to run it.

    Raises:
        ValueError: If there are fewer than three sizes, or they do not ascend.
    """
    if len(sizes) < 3 or any(a >= b for a, b in itertools.pairwise(sizes)):
        raise ValueError(f"{prefix}: three or more ascending sizes needed, not {sizes}")
    ids = [f"{prefix}/n{size:_}" for size in sizes]
    cases = []
    for index, (case_id, size) in enumerate(zip(ids, sizes, strict=True)):
        steps = {
            "series": prefix,
            "index": index,
            "ids": list(ids),
            "sizes": list(sizes),
            "growth": growth,
        }
        limit = full_limit_mb if index == len(sizes) - 1 else MEMORY_LIMIT_MB
        cases.append(
            _case(case_id, kind, n=size, limit_mb=limit, steps=steps, **fields)
        )
    return cases


def list_cases() -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Return the cases in the order they run, and the configurations not run.

    The families, the methods and the dimensions of copulas are read from the
    library, as the module docstring describes.  This imports the package and calls
    ``example_params`` of every copula at every dimension, so it runs in a process
    of its own and never in the process that runs a case.

    Returns:
        The cases, each the plain mapping of :func:`_case`; multivariate and
        copula fits also carry ``dim`` and ``group``, their id without the
        dimension, and the sizes of a stepped case carry the ``steps`` of
        :func:`_stepped`.  Then the configurations not run, each
        ``{"id", "reason"}``.

    Raises:
        ValueError: If two cases have the same id.
    """
    from copulax import copulas, multivariate, univariate

    cases: list[dict[str, Any]] = []
    not_run: list[dict[str, str]] = []

    families = _exported(
        univariate,
        [*univariate.continuous.values(), *univariate.discrete.values()],
    )
    for name, _family in families:
        for method in EVALUATIONS:
            cases.append(
                _case(
                    f"{method}/{name}",
                    "univariate-evaluation",
                    family=name,
                    method=method,
                )
            )
        cases.extend(
            _stepped(
                f"ppf-brent/{name}",
                "univariate-evaluation",
                PPF_BRENT_SIZES,
                "linear",
                MEMORY_LIMIT_MB,
                family=name,
                method="ppf-brent",
            )
        )
        cases.append(_case(f"cdf-grad/{name}", "univariate-gradient", family=name))
    for name, family in families:
        for method, pass_method in _methods(family.fit, family._supported_methods):
            cases.append(
                _case(
                    f"fit/{name}/{method}",
                    "univariate-fit",
                    family=name,
                    method=method,
                    pass_method=pass_method,
                )
            )
    for label, options in FITTER_REPEATS.items():
        cases.append(
            _case(
                f"fitter-repeat/{label}",
                "fitter-repeat",
                options=options,
                further_calls=FITTER_FURTHER_CALLS,
                per_call_memory=True,
            )
        )

    mv_families = _exported(multivariate, multivariate.distributions.values())
    copula_objects = _exported(copulas, copulas.distributions.values())
    for dim in DIMENSIONS:
        for name, family in mv_families:
            for method, pass_method in _methods(family.fit, family._supported_methods):
                group = f"fit/{name}/{method}"
                cases.append(
                    _case(
                        f"{group}/d{dim}",
                        "multivariate-fit",
                        family=name,
                        method=method,
                        pass_method=pass_method,
                        dim=dim,
                        group=group,
                    )
                )
        for name, copula in copula_objects:
            refusal = _refusal(copula, dim)
            planned = [
                (
                    f"fit_copula/{name}/{method}",
                    "copula-fit",
                    {"method": method, "pass_method": pass_method},
                )
                for method, pass_method in _methods(
                    copula.fit_copula, copula._supported_methods
                )
            ]
            if name in JOINT_FIT_COPULAS or name in SLOW_COPULAS:
                planned.append((f"fit/{name}", "copula-joint-fit", {}))
            for group, kind, fields in planned:
                case_id = f"{group}/d{dim}"
                if name in SLOW_COPULAS:
                    not_run.append({"id": case_id, "reason": SLOW_COPULA_REASON})
                elif refusal is not None:
                    not_run.append({"id": case_id, "reason": refusal})
                else:
                    cases.append(
                        _case(
                            case_id, kind, copula=name, dim=dim, group=group, **fields
                        )
                    )

    for label in _timeseries_models():
        cases.append(_case(f"fit/{label}", "timeseries-fit", model=label))

    cases.extend(
        _stepped(
            f"corr/kendall/d{KENDALL_DIMENSION}",
            "kendall",
            KENDALL_SIZES,
            "square",
            MEMORY_LIMIT_MB,
            dim=KENDALL_DIMENSION,
        )
    )
    cases.extend(
        _stepped(
            f"copula_rvs/frank_copula/d{FRANK_DIMENSION}",
            "frank",
            FRANK_SIZES,
            "linear",
            FRANK_FULL_LIMIT_MB,
            dim=FRANK_DIMENSION,
        )
    )

    ids = [case["id"] for case in cases] + [entry["id"] for entry in not_run]
    duplicates = sorted({case_id for case_id in ids if ids.count(case_id) > 1})
    if duplicates:
        raise ValueError(f"case ids that are not unique: {duplicates}")
    return cases, not_run


def _draw(sampler: Callable[..., Any], where: str, **kwargs: Any) -> Any:
    """Draw data with a public sampler and the key of :data:`SEED`.

    Args:
        sampler: The bound ``rvs`` or ``copula_rvs`` of a public object.
        where: The object and the sampler, for the error message.
        **kwargs: ``size`` and ``params``.

    Returns:
        The draws, as the sampler returns them.

    Raises:
        ValueError: If a draw is not finite.
    """
    import jax

    draws = sampler(key=jax.random.PRNGKey(SEED), **kwargs)
    values = np.asarray(draws)
    bad = int(np.sum(~np.isfinite(values)))
    if bad:
        raise ValueError(f"{bad} of the {values.size} draws of {where} are not finite")
    return draws


def _parameter_set(family: str) -> tuple[dict[str, Any], float, float]:
    """Read the parameters ``p1`` of a univariate family and the range of its grid.

    Args:
        family: The family's name in ``copulax.univariate``, such as ``"gamma"``.

    Returns:
        The parameters, each leaf a JAX array, and the smallest and the largest
        finite point of the family's stored grid for ``p1``.

    Raises:
        KeyError: If the snapshot store holds no ``p1`` or no grid for the family.
        ValueError: If a stored name is nested or the grid has fewer than two
            finite points.
    """
    import jax.numpy as jnp

    from copulax.tests._snapshots import DATA, store

    inputs = store.read_inputs(DATA)
    prefix = f"univariate.{family}/params/{PARAMETER_SET}/"
    grid_name = f"univariate.{family}/grid/{PARAMETER_SET}"
    params = {}
    for name, value in inputs.items():
        if name.startswith(prefix):
            leaf = name.removeprefix(prefix)
            if "/" in leaf:
                raise ValueError(f"{name!r}: a nested parameter of a univariate family")
            params[leaf] = jnp.asarray(value)
    if not params or grid_name not in inputs:
        raise KeyError(
            f"the snapshot store holds no parameter set {PARAMETER_SET!r} or no grid "
            f"for univariate.{family}"
        )
    grid = inputs[grid_name]
    finite = grid[np.isfinite(grid)]
    if finite.size < 2:
        raise ValueError(f"{grid_name!r} has fewer than two finite points")
    return params, float(finite.min()), float(finite.max())


def _fit_call(
    fit: Callable[..., Any], data: Any, case: Mapping[str, Any]
) -> Callable[[], Any]:
    """Return the call of a fit on its data, with ``method`` where the fit takes one.

    Args:
        fit: The bound ``fit`` or ``fit_copula``.
        data: The data drawn in the set-up.
        case: The case, with ``method`` and ``pass_method``.

    Returns:
        A function of no arguments that calls the fit as a user does.
    """
    if case["pass_method"]:
        method = case["method"]
        return lambda: fit(data, method=method)
    return lambda: fit(data)


def _univariate_evaluation(case: Mapping[str, Any]) -> Callable[[], Any]:
    """Build a ``logpdf``, ``cdf``, ``ppf`` or ``ppf-brent`` case.

    ``ppf-brent`` takes the number of its probabilities from the case's ``n``; the
    other three evaluate :data:`EVALUATION_POINTS` points or probabilities.
    """
    import jax.numpy as jnp

    from copulax import univariate

    family = getattr(univariate, case["family"])
    params, lower, upper = _parameter_set(case["family"])
    method = case["method"]
    if method == "logpdf":
        x = jnp.asarray(np.linspace(lower, upper, EVALUATION_POINTS))
        return lambda: family.logpdf(x, params=params)
    if method == "cdf":
        x = jnp.asarray(np.linspace(lower, upper, EVALUATION_POINTS))
        return lambda: family.cdf(x, params=params)
    if method == "ppf":
        q = jnp.asarray(np.linspace(*PROBABILITIES, EVALUATION_POINTS))
        return lambda: family.ppf(q, params=params)
    if method == "ppf-brent":
        q = jnp.asarray(np.linspace(*PROBABILITIES, case["n"]))
        return lambda: family.ppf(q, params=params, brent=True)
    raise ValueError(f"unknown univariate evaluation {method!r}")


def _univariate_gradient(case: Mapping[str, Any]) -> Callable[[], Any]:
    """Build the case of the compiled gradient of the summed ``cdf``."""
    import jax
    import jax.numpy as jnp

    from copulax import univariate

    family = getattr(univariate, case["family"])
    params, lower, upper = _parameter_set(case["family"])
    x = jnp.asarray(np.linspace(lower, upper, GRADIENT_POINTS))
    gradient = jax.jit(jax.grad(lambda p, points: family.cdf(points, params=p).sum()))
    return lambda: gradient(params, x)


def _univariate_fit(case: Mapping[str, Any]) -> Callable[[], Any]:
    """Build a fit of a univariate family on draws at ``p1``."""
    from copulax import univariate

    family = getattr(univariate, case["family"])
    params, _, _ = _parameter_set(case["family"])
    x = _draw(
        family.rvs,
        f"univariate.{case['family']}.rvs",
        size=FIT_OBSERVATIONS,
        params=params,
    )
    return _fit_call(family.fit, x, case)


def _fitter_repeat(case: Mapping[str, Any]) -> Callable[[], Any]:
    """Build a call of ``univariate_fitter`` on standard normal draws of NumPy."""
    import jax.numpy as jnp

    from copulax.univariate import univariate_fitter

    x = jnp.asarray(np.random.default_rng(SEED).standard_normal(FIT_OBSERVATIONS))
    options = dict(case["options"])
    return lambda: univariate_fitter(x, **options)


def _multivariate_fit(case: Mapping[str, Any]) -> Callable[[], Any]:
    """Build a fit of a multivariate family on draws at ``example_params``."""
    from copulax import multivariate

    family = getattr(multivariate, case["family"])
    params = family.example_params(dim=case["dim"])
    x = _draw(
        family.rvs,
        f"multivariate.{case['family']}.rvs",
        size=FIT_OBSERVATIONS,
        params=params,
    )
    return _fit_call(family.fit, x, case)


def _copula_fit(case: Mapping[str, Any]) -> Callable[[], Any]:
    """Build a ``fit_copula`` on draws of ``copula_rvs`` at ``example_params``."""
    from copulax import copulas

    copula = getattr(copulas, case["copula"])
    params = copula.example_params(dim=case["dim"])
    u = _draw(
        copula.copula_rvs,
        f"copulas.{case['copula']}.copula_rvs",
        size=FIT_OBSERVATIONS,
        params=params,
    )
    return _fit_call(copula.fit_copula, u, case)


def _copula_joint_fit(case: Mapping[str, Any]) -> Callable[[], Any]:
    """Build a joint ``fit`` with its defaults on draws of ``rvs``."""
    from copulax import copulas

    copula = getattr(copulas, case["copula"])
    params = copula.example_params(dim=case["dim"])
    x = _draw(
        copula.rvs,
        f"copulas.{case['copula']}.rvs",
        size=FIT_OBSERVATIONS,
        params=params,
    )
    return lambda: copula.fit(x)


def _timeseries_fit(case: Mapping[str, Any]) -> Callable[[], Any]:
    """Build a fit of a time-series model with its defaults on :data:`SERIES`."""
    from copulax.tests._timeseries_helpers import series

    y = series(SERIES)
    model = _timeseries_models()[case["model"]]()
    return lambda: model.fit(y)


def _kendall(case: Mapping[str, Any]) -> Callable[[], Any]:
    """Build the Kendall's tau matrix of standard normal draws of NumPy."""
    import jax.numpy as jnp

    from copulax.multivariate import corr

    rng = np.random.default_rng(SEED)
    x = jnp.asarray(rng.standard_normal((case["n"], case["dim"])))
    return lambda: corr(x, method="kendall")


def _frank(case: Mapping[str, Any]) -> Callable[[], Any]:
    """Build the draws of the Frank copula at ``example_params``."""
    import jax

    from copulax.copulas import frank_copula

    params = frank_copula.example_params(dim=case["dim"])
    key = jax.random.PRNGKey(SEED)
    size = case["n"]
    return lambda: frank_copula.copula_rvs(size=size, params=params, key=key)


#: The function that builds the call of each kind of case.
_BUILDERS: dict[str, Callable[[Mapping[str, Any]], Callable[[], Any]]] = {
    "univariate-evaluation": _univariate_evaluation,
    "univariate-gradient": _univariate_gradient,
    "univariate-fit": _univariate_fit,
    "fitter-repeat": _fitter_repeat,
    "multivariate-fit": _multivariate_fit,
    "copula-fit": _copula_fit,
    "copula-joint-fit": _copula_joint_fit,
    "timeseries-fit": _timeseries_fit,
    "kendall": _kendall,
    "frank": _frank,
}


def prepare(case: Mapping[str, Any]) -> Callable[[], Any]:
    """Build the data and the arguments of a case, and return the call to time.

    Everything here is set-up, outside every timing: reading the stored
    parameters, drawing the data, constructing the model.  The returned function
    makes the same call with the same arguments every time it is called.

    Args:
        case: One case of :func:`list_cases`.

    Returns:
        A function of no arguments that makes the case's call, as a user calls
        the public method, and returns what the method returns.

    Raises:
        ValueError: If the kind of the case is unknown, or the data of a fit are
            not finite.
        KeyError: If the snapshot store lacks the inputs of a univariate case.
    """
    builder = _BUILDERS.get(case["kind"])
    if builder is None:
        raise ValueError(f"unknown kind of case {case['kind']!r}")
    return builder(case)
