"""The cases of the benchmark runner, the files they read, and the calls they time.

Each case is one call of a public method or function of CopulAX, timed in a fresh
process by ``run.py`` beside this file.  :func:`list_cases` returns the cases in the
order they run, the configurations that are not run, each with its reason, and the
input files the cases read; :func:`write_input` makes one input file, and
:func:`prepare` builds the arguments of one case and returns the call to time.  Only
the standard library and NumPy are imported when this module is loaded: JAX and the
package are imported inside the functions, so that the process of a case can time
the import of the case's public subpackage before anything else imports the
package.

Every case names that subpackage, the one that holds the case's object, under
``import_module`` (:data:`IMPORT_MODULES`): ``copulax.univariate`` for the
evaluations, the univariate fits and the fitter; ``copulax.multivariate`` for the
multivariate fits and Kendall's tau; ``copulax.copulas`` for the copula fits and the
Frank draws; ``copulax.timeseries`` for the time-series fits.

The cases, in the order they run
--------------------------------
Every univariate family, at the parameter set :data:`PARAMETER_SET` of the snapshot
store (``copulax/tests/_snapshots``), one case per call:

- ``logpdf/<family>`` and ``cdf/<family>``: :data:`EVALUATION_POINTS` equally
  spaced points between the smallest and the largest finite point of the family's
  stored grid for that parameter set;
- ``ppf/<family>``: :data:`EVALUATION_POINTS` equally spaced probabilities between
  the two of :data:`PROBABILITIES`;
- ``ppf-brent/<family>/n<n>``: ``ppf`` with ``brent=True`` at each number of
  equally spaced probabilities of :data:`PPF_BRENT_SIZES`, over the same range,
  approached in steps as described below;
- ``cdf-grad/<family>``: ``jax.jit(jax.grad(...))`` of the summed ``cdf`` with
  respect to the parameters, at :data:`GRADIENT_POINTS` equally spaced points of the
  range of ``logpdf``.

No sampler is involved in these.  Every fit runs on the :data:`FIT_OBSERVATIONS`
observations of an input file (see below), and no case but the Frank draws calls a
sampler or draws a random number:

- ``fit/<family>/<method>``: every method of every univariate family;
- ``fitter-repeat/<label>``: ``univariate_fitter`` with each set of keyword
  arguments of :data:`FITTER_REPEATS`, on standard normal draws;
- then at each dimension of :data:`DIMENSIONS` in turn:
  ``fit/<family>/<method>/d<d>`` for every method of every multivariate family;
  ``fit_copula/<copula>/<method>/d<d>`` for every method of every copula's
  ``fit_copula``; and ``fit/<copula>/d<d>``, the joint fit of the margins and the
  copula with its defaults, for the copulas of :data:`JOINT_FIT_COPULAS`;
- ``fit/GARCH(1,1)``, ``fit/EGARCH(1,1)`` and ``fit/ARMA(1,1)-GARCH(1,1)``, each
  with its defaults, on its series of :data:`SERIES`.

The cases whose memory grows with their size are approached in steps, each size a
case of its own, run in ascending order of size: the root-finding quantile of every
family, above, and two more at the end of the run.  The runner decides from the
peaks of the smaller sizes whether a larger one starts (``run.py`` describes the
rule):

- ``corr/kendall/d<d>/n<n>``: ``copulax.multivariate.corr(x, method="kendall")``
  on the first n rows of standard normal draws of :data:`KENDALL_DIMENSION`
  columns, at each n of :data:`KENDALL_SIZES`;
- ``copula_rvs/frank_copula/d<d>/n<n>``: ``copula_rvs`` of the Frank copula at
  ``example_params(dim=d)``, d being :data:`FRANK_DIMENSION`, at each number of
  draws of :data:`FRANK_SIZES`, with the key ``jax.random.PRNGKey(SEED)``; the
  largest is the last case of the run.

The inputs
----------
The data of every fit and of Kendall's tau are NumPy files in the folder ``inputs``
beside this file, written with ``numpy.save(..., allow_pickle=False)`` and read with
``allow_pickle=False``.  A file serves every case that names it; N below is
:data:`FIT_OBSERVATIONS`:

- ``univariate-<family>-n<N>.npy``: ``rvs`` of the family at the parameter set
  :data:`PARAMETER_SET`, for every method of the family;
- ``multivariate-<family>-d<d>-n<N>.npy``: ``rvs`` at ``example_params(dim=d)``;
- ``copula_rvs-<copula>-d<d>-n<N>.npy``: ``copula_rvs`` at
  ``example_params(dim=d)``, for the ``fit_copula`` cases;
- ``rvs-<copula>-d<d>-n<N>.npy``: ``rvs`` at ``example_params(dim=d)``, for the
  joint fits;
- ``standard_normal-n<N>.npy``: ``numpy.random.default_rng(SEED)`` drawing N
  standard normal values, for the fitter cases;
- ``standard_normal-n<n>-d<d>.npy``: the same generator drawing an array of the
  largest of :data:`KENDALL_SIZES` rows and :data:`KENDALL_DIMENSION` columns; the
  Kendall case of n observations takes its first n rows;
- ``series-<name>.npy``: each series of :data:`SERIES`, read from the frozen corpus
  of time series through ``copulax.tests._timeseries_helpers.series``.

Every sampler of the library is called with the key ``jax.random.PRNGKey(SEED)``,
and what it returns is saved as it is.  A value that is not finite, or an array
that is not float64, is an error for that file; no other source of data replaces
it.  Only the process that makes a file calls the samplers or reads the corpus.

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
- The dimensions of a copula are those of :data:`DIMENSIONS` at which its
  ``example_params(dim=d)`` does not raise ``ValueError``; a dimension that it
  refuses is listed under ``not_run`` with the copula's message.

A family or a method added to the library later is therefore a case of the next run
without an edit here.  Written out, because the library has no way to say them: the
evaluated calls (:data:`EVALUATIONS`, and :data:`PPF_BRENT_SIZES` for the
root-finding quantile), the subpackage of each kind of case
(:data:`IMPORT_MODULES`), the copulas whose joint fit is timed
(:data:`JOINT_FIT_COPULAS`), the copulas none of whose fits is run
(:data:`SLOW_COPULAS`), the time-series models and their series (:data:`SERIES`),
the repeated calls of the fitter (:data:`FITTER_REPEATS`) and the two stepped cases
at the end.
"""

import hashlib
import inspect
import io
import itertools
import os
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

__all__ = [
    "DIMENSIONS",
    "EVALUATIONS",
    "EVALUATION_POINTS",
    "FITTER_MEASUREMENTS",
    "FITTER_REPEATS",
    "FIT_OBSERVATIONS",
    "FRANK_DIMENSION",
    "FRANK_FULL_LIMIT_MB",
    "FRANK_SIZES",
    "GRADIENT_POINTS",
    "IMPORT_MODULES",
    "JOINT_FIT_COPULAS",
    "KENDALL_DIMENSION",
    "KENDALL_SIZES",
    "MEASUREMENTS",
    "MEMORY_LIMIT_MB",
    "PARAMETER_SET",
    "PPF_BRENT_SIZES",
    "PROBABILITIES",
    "SEED",
    "SERIES",
    "SLOW_COPULAS",
    "SLOW_COPULA_REASON",
    "list_cases",
    "make_input",
    "prepare",
    "read_input",
    "write_input",
]

#: The seed of every JAX key and of every NumPy generator of the inputs and cases.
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
#: what a fit costs: every fit of these copulas takes minutes to hours, and the
#: status audit of December 2026 timed them.  The suite's slow tier also holds
#: jit-wrapped multivariate EM fits, time-series fits with GH innovations and
#: finite-difference Hessian checks; none of these is a case here.
SLOW_COPULAS: tuple[str, ...] = ("gh_copula", "skewed_t_copula")

#: The reason given in ``not_run`` for every fit of the copulas of SLOW_COPULAS.
SLOW_COPULA_REASON = (
    "every fit of this copula takes minutes to hours; the status audit of December "
    "2026 timed them"
)

#: The copulas whose joint fit (``fit``: the margins, then the copula) is timed
#: beside their ``fit_copula``: the benchmark's selection, written out.
JOINT_FIT_COPULAS: tuple[str, ...] = ("gaussian_copula", "student_t_copula")

#: The time-series models, by the label their case id carries, and the series of
#: the frozen corpus each is fitted to: a GARCH(1,1) path with no mean for GARCH, an
#: EGARCH(1,1) residual series for EGARCH, since the ``fit`` of a variance model
#: takes a series with no mean, and an AR(1)-GARCH(1,1) path with a mean for the
#: ARMA-GARCH model.
SERIES: dict[str, str] = {
    "GARCH(1,1)": "garch11_n2000_s2",
    "EGARCH(1,1)": "egarch11_n2000_s2",
    "ARMA(1,1)-GARCH(1,1)": "ar1garch11_p050_m010_n2000_s13",
}

#: The keyword arguments of the repeated calls of ``univariate_fitter``, by the
#: label of their case: its defaults, which run no goodness-of-fit test, and the
#: Kolmogorov-Smirnov test.
FITTER_REPEATS: dict[str, dict[str, str]] = {
    "no-gof": {},
    "gof-ks": {"gof_test": "ks"},
}

#: The number of measurements after the first call of an ordinary case, and of a
#: ``fitter-repeat`` case.  The runner lowers both for a slow first call.
MEASUREMENTS = 5
FITTER_MEASUREMENTS = 9

#: The number of columns, and the numbers of observations in their order, of the
#: Kendall's tau cases.
KENDALL_DIMENSION = 5
KENDALL_SIZES: tuple[int, ...] = (1_000, 2_500, 5_000)

#: The dimension, and the numbers of draws in their order, of the Frank cases.
FRANK_DIMENSION = 2
FRANK_SIZES: tuple[int, ...] = (10_000, 100_000, 300_000, 1_000_000)

#: The resident-memory limit of every case and of every process that makes an
#: input file, in MB of 2**20 bytes.
MEMORY_LIMIT_MB = 8 * 1024

#: The limit of the one case of the largest Frank draws, the last of FRANK_SIZES.
#: The smaller Frank sizes have MEMORY_LIMIT_MB.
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
        **fields: The arguments of the kind, ``input`` (the name of the file it
            reads) where it reads one, and ``limit_mb`` or ``measurements`` where
            they differ from :data:`MEMORY_LIMIT_MB` and :data:`MEASUREMENTS`.

    Returns:
        A mapping that ``json.dumps`` accepts, with the keys ``id``, ``kind``,
        ``import_module``, ``limit_mb``, ``measurements`` and the fields.
    """
    case: dict[str, Any] = {
        "id": case_id,
        "kind": kind,
        "import_module": IMPORT_MODULES[kind],
        "limit_mb": MEMORY_LIMIT_MB,
        "measurements": MEASUREMENTS,
    }
    case.update(fields)
    return case


def _input(name: str, source: str, **fields: Any) -> dict[str, Any]:
    """Return the description of one input file, as plain data.

    Args:
        name: The name of the file in the folder of the inputs.
        source: What makes it, one of the sources of :func:`make_input`.
        **fields: The arguments of the source.

    Returns:
        A mapping that ``json.dumps`` accepts, with the keys ``name``, ``source``,
        ``limit_mb`` (the memory limit of the process that makes it,
        :data:`MEMORY_LIMIT_MB`) and the fields.
    """
    return {"name": name, "source": source, "limit_mb": MEMORY_LIMIT_MB, **fields}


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

    The models are the benchmark's selection, written out.  The variance model of
    ``ArmaGarch`` is passed explicitly, so that a change of its default cannot
    change what the case times.

    Returns:
        A constructor of each model, by the label its case id carries, the labels
        of :data:`SERIES`.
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


def list_cases() -> tuple[
    list[dict[str, Any]], list[dict[str, str]], list[dict[str, Any]]
]:
    """Return the cases in the order they run, the configurations not run, and inputs.

    The families, the methods and the dimensions of copulas are read from the
    library, as the module docstring describes.  This imports the package and calls
    ``example_params`` of every copula at every dimension, so it runs in a process
    of its own and never in the process that runs a case.

    Returns:
        The cases, each the plain mapping of :func:`_case`; multivariate and
        copula fits also carry ``dim`` and ``group``, their id without the
        dimension, the sizes of a stepped case carry the ``steps`` of
        :func:`_stepped`, and a case that reads a file names it under ``input``.
        Then the configurations not run, each ``{"id", "reason"}``.  Then the
        input files the cases read, each the plain mapping of :func:`_input`, in
        the order the cases first name them.

    Raises:
        ValueError: If two cases have the same id, or the time-series models and
            :data:`SERIES` do not name the same labels.
    """
    from copulax import copulas, multivariate, univariate

    cases: list[dict[str, Any]] = []
    not_run: list[dict[str, str]] = []
    inputs: dict[str, dict[str, Any]] = {}

    def reads(spec: dict[str, Any]) -> str:
        """Record an input file the first time a case names it; return its name."""
        inputs.setdefault(spec["name"], spec)
        return str(spec["name"])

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
        data = reads(
            _input(
                f"univariate-{name}-n{FIT_OBSERVATIONS}.npy",
                "univariate-rvs",
                family=name,
            )
        )
        for method, pass_method in _methods(family.fit, family._supported_methods):
            cases.append(
                _case(
                    f"fit/{name}/{method}",
                    "univariate-fit",
                    family=name,
                    method=method,
                    pass_method=pass_method,
                    input=data,
                )
            )
    normal_draws = reads(
        _input(
            f"standard_normal-n{FIT_OBSERVATIONS}.npy",
            "standard-normal",
            shape=[FIT_OBSERVATIONS],
        )
    )
    for label, options in FITTER_REPEATS.items():
        cases.append(
            _case(
                f"fitter-repeat/{label}",
                "fitter-repeat",
                options=options,
                measurements=FITTER_MEASUREMENTS,
                input=normal_draws,
            )
        )

    mv_families = _exported(multivariate, multivariate.distributions.values())
    copula_objects = _exported(copulas, copulas.distributions.values())
    for dim in DIMENSIONS:
        for name, family in mv_families:
            data = reads(
                _input(
                    f"multivariate-{name}-d{dim}-n{FIT_OBSERVATIONS}.npy",
                    "multivariate-rvs",
                    family=name,
                    dim=dim,
                )
            )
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
                        input=data,
                    )
                )
        for name, copula in copula_objects:
            refusal = _refusal(copula, dim)
            planned = [
                (
                    f"fit_copula/{name}/{method}",
                    "copula-fit",
                    "copula_rvs",
                    {"method": method, "pass_method": pass_method},
                )
                for method, pass_method in _methods(
                    copula.fit_copula, copula._supported_methods
                )
            ]
            if name in JOINT_FIT_COPULAS or name in SLOW_COPULAS:
                planned.append((f"fit/{name}", "copula-joint-fit", "rvs", {}))
            for group, kind, sampler, fields in planned:
                case_id = f"{group}/d{dim}"
                if name in SLOW_COPULAS:
                    not_run.append({"id": case_id, "reason": SLOW_COPULA_REASON})
                elif refusal is not None:
                    not_run.append({"id": case_id, "reason": refusal})
                else:
                    data = reads(
                        _input(
                            f"{sampler}-{name}-d{dim}-n{FIT_OBSERVATIONS}.npy",
                            f"copula-{sampler}",
                            copula=name,
                            dim=dim,
                        )
                    )
                    cases.append(
                        _case(
                            case_id,
                            kind,
                            copula=name,
                            dim=dim,
                            group=group,
                            input=data,
                            **fields,
                        )
                    )

    models = _timeseries_models()
    if set(models) != set(SERIES):
        raise ValueError(
            f"the time-series models {sorted(models)} and the labels of SERIES "
            f"{sorted(SERIES)} differ"
        )
    for label in models:
        data = reads(
            _input(f"series-{SERIES[label]}.npy", "series", series=SERIES[label])
        )
        cases.append(_case(f"fit/{label}", "timeseries-fit", model=label, input=data))

    kendall_draws = reads(
        _input(
            f"standard_normal-n{KENDALL_SIZES[-1]}-d{KENDALL_DIMENSION}.npy",
            "standard-normal",
            shape=[KENDALL_SIZES[-1], KENDALL_DIMENSION],
        )
    )
    cases.extend(
        _stepped(
            f"corr/kendall/d{KENDALL_DIMENSION}",
            "kendall",
            KENDALL_SIZES,
            "square",
            MEMORY_LIMIT_MB,
            dim=KENDALL_DIMENSION,
            input=kendall_draws,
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
    return cases, not_run, list(inputs.values())


def _parameter_set(family: str) -> tuple[dict[str, Any], float, float]:
    """Read the parameter set of a univariate family and the range of its grid.

    Args:
        family: The family's name in ``copulax.univariate``, such as ``"gamma"``.

    Returns:
        The parameters of :data:`PARAMETER_SET`, each leaf a JAX array, and the
        smallest and the largest finite point of the family's stored grid for it.

    Raises:
        KeyError: If the snapshot store holds no such parameter set or no grid for
            the family.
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


def make_input(spec: Mapping[str, Any]) -> np.ndarray:
    """Make the array of an input file.

    Args:
        spec: One input file of :func:`list_cases`.  Its ``source`` is one of
            ``"univariate-rvs"`` (``rvs`` of the univariate family ``family`` at
            :data:`PARAMETER_SET`), ``"multivariate-rvs"`` (``rvs`` of the
            multivariate family ``family`` at ``example_params(dim=dim)``),
            ``"copula-copula_rvs"`` and ``"copula-rvs"`` (``copula_rvs`` or ``rvs``
            of the copula ``copula`` at ``example_params(dim=dim)``), each with
            :data:`FIT_OBSERVATIONS` draws and the key ``jax.random.PRNGKey(SEED)``;
            ``"standard-normal"`` (``numpy.random.default_rng(SEED)`` drawing an
            array of the shape ``shape``); or ``"series"`` (the series ``series`` of
            the frozen corpus of time series).

    Returns:
        What the sampler or the corpus returns, as a NumPy array of the same shape
        and dtype.

    Raises:
        ValueError: If the source is unknown, the array is not float64, or a value
            is not finite.
    """
    import jax

    source = spec["source"]
    key = jax.random.PRNGKey(SEED)
    draws: Any
    if source == "univariate-rvs":
        from copulax import univariate

        params, _, _ = _parameter_set(spec["family"])
        family = getattr(univariate, spec["family"])
        draws = family.rvs(size=FIT_OBSERVATIONS, params=params, key=key)
    elif source == "multivariate-rvs":
        from copulax import multivariate

        family = getattr(multivariate, spec["family"])
        params = family.example_params(dim=spec["dim"])
        draws = family.rvs(size=FIT_OBSERVATIONS, params=params, key=key)
    elif source in ("copula-copula_rvs", "copula-rvs"):
        from copulax import copulas

        copula = getattr(copulas, spec["copula"])
        params = copula.example_params(dim=spec["dim"])
        sampler = copula.copula_rvs if source == "copula-copula_rvs" else copula.rvs
        draws = sampler(size=FIT_OBSERVATIONS, params=params, key=key)
    elif source == "standard-normal":
        draws = np.random.default_rng(SEED).standard_normal(tuple(spec["shape"]))
    elif source == "series":
        from copulax.tests._timeseries_helpers import series

        draws = series(spec["series"])
    else:
        raise ValueError(f"unknown source of an input file {source!r}")
    array = np.asarray(draws)
    if array.dtype != np.float64:
        raise ValueError(f"{spec['name']}: the array is {array.dtype}, not float64")
    bad = int(np.sum(~np.isfinite(array)))
    if bad:
        raise ValueError(
            f"{spec['name']}: {bad} of the {array.size} values are not finite"
        )
    return array


def write_input(
    spec: Mapping[str, Any],
    path: str | os.PathLike[str],
    partial: str | os.PathLike[str],
) -> str:
    """Make an input file and put it in place, never over a file that exists.

    The array of :func:`make_input` is written to ``partial``, a name in the same
    folder that must not exist, and then given the name ``path`` by a hard link,
    which unlike a rename cannot replace a file; ``partial`` is then removed, and
    it is removed as well if the writing fails.

    Args:
        spec: One input file of :func:`list_cases`.
        path: The file to make.
        partial: The temporary name to write under.

    Returns:
        ``"added"``, or ``"present"`` if a file of that name appeared while the
        array was made, which is then left as it is.

    Raises:
        ValueError: As :func:`make_input`.
        FileExistsError: If ``partial`` exists; it is left as it is.
    """
    target, temporary = Path(path), Path(partial)
    array = make_input(spec)
    file = temporary.open("xb")
    try:
        with file:
            np.save(file, array, allow_pickle=False)
        try:
            os.link(temporary, target)
            outcome = "added"
        except FileExistsError:
            outcome = "present"
    finally:
        temporary.unlink(missing_ok=True)
    return outcome


def read_input(case: Mapping[str, Any]) -> np.ndarray:
    """Read the input file of a case, after checking the SHA-256 of its bytes.

    Args:
        case: A case with ``input`` (the file's name), ``input_path`` (where it
            is) and ``input_sha256`` (the digest the run read at its start).

    Returns:
        The array of the file, read with ``allow_pickle=False`` from the bytes
        whose digest was checked.

    Raises:
        ValueError: If the digest of the bytes differs from ``input_sha256``.
    """
    data = Path(case["input_path"]).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != case["input_sha256"]:
        raise ValueError(
            f"the input file {case['input']} has the SHA-256 {digest}, not the "
            f"{case['input_sha256']} read at the start of the run"
        )
    array: np.ndarray = np.load(io.BytesIO(data), allow_pickle=False)
    return array


def _fit_call(
    fit: Callable[..., Any], data: Any, case: Mapping[str, Any]
) -> Callable[[], Any]:
    """Return the call of a fit on its data, with ``method`` where the fit takes one.

    Args:
        fit: The bound ``fit`` or ``fit_copula``.
        data: The data read in the set-up.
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
    """Build a fit of a univariate family on its input file."""
    import jax.numpy as jnp

    from copulax import univariate

    family = getattr(univariate, case["family"])
    x = jnp.asarray(read_input(case))
    return _fit_call(family.fit, x, case)


def _fitter_repeat(case: Mapping[str, Any]) -> Callable[[], Any]:
    """Build a call of ``univariate_fitter`` on the standard normal draws."""
    import jax.numpy as jnp

    from copulax.univariate import univariate_fitter

    x = jnp.asarray(read_input(case))
    options = dict(case["options"])
    return lambda: univariate_fitter(x, **options)


def _multivariate_fit(case: Mapping[str, Any]) -> Callable[[], Any]:
    """Build a fit of a multivariate family on its input file."""
    import jax.numpy as jnp

    from copulax import multivariate

    family = getattr(multivariate, case["family"])
    x = jnp.asarray(read_input(case))
    return _fit_call(family.fit, x, case)


def _copula_fit(case: Mapping[str, Any]) -> Callable[[], Any]:
    """Build a ``fit_copula`` on its input file of ``copula_rvs`` draws."""
    import jax.numpy as jnp

    from copulax import copulas

    copula = getattr(copulas, case["copula"])
    u = jnp.asarray(read_input(case))
    return _fit_call(copula.fit_copula, u, case)


def _copula_joint_fit(case: Mapping[str, Any]) -> Callable[[], Any]:
    """Build a joint ``fit`` with its defaults on its input file of ``rvs`` draws."""
    import jax.numpy as jnp

    from copulax import copulas

    copula = getattr(copulas, case["copula"])
    x = jnp.asarray(read_input(case))
    return lambda: copula.fit(x)


def _timeseries_fit(case: Mapping[str, Any]) -> Callable[[], Any]:
    """Build a fit of a time-series model with its defaults on its series."""
    import jax.numpy as jnp

    y = jnp.asarray(read_input(case))
    model = _timeseries_models()[case["model"]]()
    return lambda: model.fit(y)


def _kendall(case: Mapping[str, Any]) -> Callable[[], Any]:
    """Build the Kendall's tau matrix of the first ``n`` rows of the normal draws.

    Raises:
        ValueError: If the input file has fewer than ``n`` rows, or not ``dim``
            columns.
    """
    import jax.numpy as jnp

    from copulax.multivariate import corr

    draws = read_input(case)
    if draws.ndim != 2 or draws.shape[0] < case["n"] or draws.shape[1] != case["dim"]:
        raise ValueError(
            f"{case['input']} has the shape {draws.shape}, not at least "
            f"{case['n']} rows of {case['dim']} columns"
        )
    x = jnp.asarray(draws[: case["n"]])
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
    parameters or the input file, constructing the model.  No sampler is called
    and no random number is drawn, except by the Frank draws' own call.  The
    returned function makes the same call with the same arguments every time it
    is called.

    Args:
        case: One case of :func:`list_cases`; a case that reads a file also
            carries ``input_path`` and ``input_sha256`` (see :func:`read_input`).

    Returns:
        A function of no arguments that makes the case's call, as a user calls
        the public method, and returns what the method returns.

    Raises:
        ValueError: If the kind of the case is unknown, or its input file does not
            match its digest or its shape.
        KeyError: If the snapshot store lacks the inputs of a univariate case.
    """
    builder = _BUILDERS.get(case["kind"])
    if builder is None:
        raise ValueError(f"unknown kind of case {case['kind']!r}")
    return builder(case)
