"""Evaluate the snapshot cases of one object, in a child process of its own.

The command ``python -m copulax.tests._snapshots`` never computes with JAX.  For each
object it starts a fresh interpreter with :func:`copulax.tests._isolated.run_isolated`,
which sets ``jax_enable_x64`` for the requested precision before anything else, and the
interpreter calls :func:`child_main` of this module.  Only such a child imports this
module.  The library is imported lazily, by :func:`resolve`, so that :func:`child_main`
can first check that no module that builds constants in the working precision at
import has been loaded with another flag.

A child does one of two tasks:

``"inputs"``
    Build, in float64, the inputs that the selected cases of one object read and that
    are not stored yet (:func:`make_inputs`), and write them to a temporary root.
``"run"``
    Run the selected cases of one object on the stored inputs (:func:`run_cases`),
    write the outputs to a temporary root, and return a summary: seconds per case,
    the cases that raised, the warnings, the floating outputs outside the working
    precision with their dtypes, the leaves stored as their ``repr``, the peak
    resident memory and the counts.  The child records those dtypes and refuses
    nothing on them; the parent refuses a recording whose outputs outside the
    working precision differ from
    :data:`~copulax.tests._snapshots.cases.EXPECTED_DTYPES`.

A case calls the library the way a user does: the public method is called directly,
not inside ``jax.jit`` or ``jax.vmap``, and a gradient is :func:`jax.grad` of a function
that calls the public method and sums its result.  Building the arguments and
converting the results stand outside the ``try`` that turns an exception into the
``__error__`` output, so that a mistake of the driver there fails the child instead of
being recorded.  Inside it stand the library call and :func:`jax.block_until_ready`
and, in the fit tier, what needs a fitted object: making a configuration, and taking
the attribute, calling the method or taking the entry that a ``$fitted`` item names.
A misspelled ``$attribute``, ``$method`` or ``$output`` is therefore recorded as the
case's exception, which a recording refuses unless
:data:`~copulax.tests._snapshots.cases.EXPECTED_ERRORS` lists it.

A case of the fit tier needs one or more fit configurations
(:func:`~copulax.tests._snapshots.cases.fit_configurations`).  Before the first case
runs, every configuration the selected cases need is looked up and its arguments are
built, outside every ``try``.  A configuration is made, at most once per child, inside
the ``try`` of the first case that needs it, after the configurations it needs: the
seconds and the warnings of a fit therefore count on its own case, or on the first
selected case that needs it when its own is not selected.  The exception of a fit is
kept and raised again in every case that needs it.  A case of the fit tier also waits
for the host callbacks of JAX (:func:`jax.effects_barrier`), through which the fits of
the time series models warn, before its ``try`` ends.
"""

import dataclasses
import importlib
import sys
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from copulax.tests._snapshots import cases as snapshot_cases
from copulax.tests._snapshots.cases import Case
from copulax.tests._snapshots.store import (
    read_inputs,
    write_inputs,
    write_outputs,
)

try:
    import resource
except ImportError:  # Windows has no resource module.
    resource = None

__all__ = [
    "PRECISION_SENSITIVE_MODULES",
    "RunReport",
    "child_main",
    "make_inputs",
    "resolve",
    "run_cases",
    "run_object",
]

#: The library modules that build arrays in the working precision when they are
#: imported.  A child must find none of them loaded before it imports the library,
#: or a float32 child could compute with constants built in float64, or the reverse.
PRECISION_SENSITIVE_MODULES: tuple[str, ...] = (
    "copulax._src.special",
    "copulax._src.univariate._cdf",
    "copulax._src.timeseries._mackinnon",
    "copulax._src.timeseries._unit_root",
    "copulax._src.timeseries._residuals._standardise",
    "copulax._src.timeseries._se",
)

#: The methods of DataScaler that :func:`_prepare_scaler` knows how to call.  It is
#: the driver's own list, not a copy of ``cases.SCALER_METHODS``: a method the case
#: table gains without a call here fails the child, where reading the table's list
#: would let it fall through to ``inverse_transform``.
_SCALER_METHODS = ("fit", "transform", "inverse_transform", "fit_transform")


def resolve(obj: str) -> object:
    """Return the public object a snapshot object name stands for.

    Parameters
    ----------
    obj : str
        ``"<namespace>.<name>"`` for an object exported by ``copulax.<namespace>``,
        such as ``"univariate.gamma"``, or ``"<name>"`` for one exported by
        ``copulax`` itself, such as ``"load"``.

    Returns
    -------
    object
        The exported object.

    Raises
    ------
    ModuleNotFoundError
        If the namespace does not exist.
    AttributeError
        If the namespace does not export the name.
    """
    namespace, _, name = obj.rpartition(".")
    module = importlib.import_module(f"copulax.{namespace}" if namespace else "copulax")
    return getattr(module, name)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def _leaves(prefix: str, inputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return the stored arrays under ``prefix``, by their path below it."""
    start = prefix + "/"
    leaves = {
        name[len(start) :]: array
        for name, array in inputs.items()
        if name.startswith(start)
    }
    if not leaves:
        raise KeyError(f"no stored input under {prefix!r}")
    return dict(sorted(leaves.items()))


def _distribution(name: str) -> object:
    """Return the univariate distribution named ``name``, such as ``"Normal"``."""
    univariate = importlib.import_module("copulax.univariate")
    return univariate.distributions[name]


def _params_tree(prefix: str, inputs: Mapping[str, np.ndarray]) -> dict:
    """Rebuild a parameter mapping from the arrays stored under ``prefix``.

    A copula's mapping, ``{"marginals": ((dist, params), ...), "copula": {...}}``, is
    stored as ``marginals/<i>/dist`` (the distribution's name),
    ``marginals/<i>/params/<leaf>`` and ``copula/<leaf>``; any other mapping as one
    array per leaf.  Arrays are converted with ``jnp.asarray``, so they take the
    working precision.
    """
    leaves = _leaves(prefix, inputs)
    if not any(path.startswith("marginals/") for path in leaves):
        nested = [path for path in leaves if "/" in path]
        if nested:
            raise ValueError(f"{prefix!r}: unexpected nested inputs {nested}")
        return {path: jnp.asarray(array) for path, array in leaves.items()}
    margins: dict[int, dict[str, object]] = {}
    copula: dict[str, object] = {}
    for path, array in leaves.items():
        parts = path.split("/")
        if len(parts) == 2 and parts[0] == "copula":
            copula[parts[1]] = jnp.asarray(array)
        elif len(parts) == 3 and parts[0] == "marginals" and parts[2] == "dist":
            margin = margins.setdefault(int(parts[1]), {"params": {}})
            margin["dist"] = _distribution(str(array.item()))
        elif len(parts) == 4 and parts[0] == "marginals" and parts[2] == "params":
            margin = margins.setdefault(int(parts[1]), {"params": {}})
            margin["params"][parts[3]] = jnp.asarray(array)
        else:
            raise ValueError(f"{prefix!r}: unexpected input {path!r}")
    if sorted(margins) != list(range(len(margins))) or any(
        "dist" not in margin for margin in margins.values()
    ):
        raise ValueError(f"{prefix!r}: the margins are incomplete")
    marginals = tuple(
        (margins[index]["dist"], margins[index]["params"]) for index in sorted(margins)
    )
    return {"marginals": marginals, "copula": copula}


def _float64(value: object, where: str) -> np.ndarray:
    """Return a floating array as float64; widening float32 is exact."""
    array = np.asarray(value)
    if array.dtype.kind != "f":
        raise TypeError(f"{where}: expected a floating array, not {array.dtype}")
    return array.astype(np.float64)


def _stored_params(group: str, params: Mapping) -> dict[str, np.ndarray]:
    """Return a parameter mapping as stored inputs, one array per leaf."""
    stored: dict[str, np.ndarray] = {}
    if "marginals" in params:
        for index, (dist, margin) in enumerate(params["marginals"]):
            stored[f"{group}/marginals/{index}/dist"] = np.asarray(dist.name)
            for leaf, value in margin.items():
                name = f"{group}/marginals/{index}/params/{leaf}"
                stored[name] = _float64(value, name)
        for leaf, value in params["copula"].items():
            stored[f"{group}/copula/{leaf}"] = _float64(value, f"{group}/copula/{leaf}")
        return stored
    for leaf, value in params.items():
        stored[f"{group}/{leaf}"] = _float64(value, f"{group}/{leaf}")
    return stored


def _build(
    group: str, recipe: Mapping[str, object], available: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Carry out one recipe of :func:`~copulax.tests._snapshots.cases.input_recipes`.

    Parameters
    ----------
    group : str
        The name of the input the recipe builds.
    recipe : Mapping
        The recipe.
    available : Mapping of str to numpy.ndarray
        The inputs already built or stored, which the recipe may be built from.

    Returns
    -------
    dict of str to numpy.ndarray
        The new arrays, by full name: ``group`` itself, or ``group/<leaf>`` for a
        parameter mapping.

    Raises
    ------
    ValueError
        If a 41-point grid is not finite and strictly increasing, or the recipe is
        unknown.
    """
    build = recipe["build"]
    if build == "example_params":
        target = resolve(str(recipe["obj"]))
        kwargs = dict(recipe.get("kwargs", {}))
        return _stored_params(group, target.example_params(**kwargs))
    if build == "rescale":
        p0 = {
            leaf: float(array)
            for leaf, array in _leaves(str(recipe["of"]), available).items()
        }
        mapped = snapshot_cases.rescale_params(str(recipe["family"]), p0)
        return {
            f"{group}/{leaf}": np.asarray(value, dtype=np.float64)
            for leaf, value in mapped.items()
        }
    if build == "literal":
        value = recipe["value"]
        if isinstance(value, Mapping):
            return {
                f"{group}/{leaf}": np.asarray(number, dtype=np.float64)
                for leaf, number in value.items()
            }
        return {group: np.asarray(value, dtype=np.float64)}
    if build == "linspace":
        return {
            group: np.linspace(
                float(recipe["start"]),
                float(recipe["stop"]),
                int(recipe["num"]),
            )
        }
    if build == "ppf_grid":
        target = resolve(str(recipe["obj"]))
        params = _params_tree(str(recipe["params"]), available)
        q = jnp.asarray(available[str(recipe["q"])])
        grid = np.asarray(target.ppf(q, params=params, brent=True))
        if grid.dtype != np.float64:
            raise TypeError(f"{group}: the grid has dtype {grid.dtype}, not float64")
        if not (np.all(np.isfinite(grid)) and np.all(np.diff(grid) > 0.0)):
            raise ValueError(
                f"{group}: the quantiles at the grid probabilities are not finite and "
                f"strictly increasing: {grid.tolist()}"
            )
        return {group: grid}
    if build == "support_edges":
        target = resolve(str(recipe["obj"]))
        params = _params_tree(str(recipe["params"]), available)
        support = _float64(target.support(params=params), group).ravel()
        if support.shape != (2,):
            raise ValueError(f"{group}: the support has shape {support.shape}")
        lower, upper = float(support[0]), float(support[1])
        return {group: np.array([lower - 1.0, lower, upper, upper + 1.0])}
    if build == "normal":
        shape = tuple(int(size) for size in recipe["shape"])
        draws = jax.random.normal(
            jax.random.PRNGKey(int(recipe["seed"])),
            shape,
            dtype=jnp.float64,
        )
        return {group: _float64(draws, group)}
    if build == "uniform":
        shape = tuple(int(size) for size in recipe["shape"])
        draws = jax.random.uniform(
            jax.random.PRNGKey(int(recipe["seed"])),
            shape,
            dtype=jnp.float64,
        )
        return {group: _float64(draws, group)}
    if build == "gamma":
        shape = tuple(int(size) for size in recipe["shape"])
        draws = jax.random.gamma(
            jax.random.PRNGKey(int(recipe["seed"])),
            float(recipe["alpha"]),
            shape,
            dtype=jnp.float64,
        )
        return {group: _float64(draws, group)}
    if build == "correlated_normal":
        matrix = np.asarray(recipe["matrix"], dtype=np.float64)
        offset = np.asarray(recipe["offset"], dtype=np.float64)
        z = _float64(
            jax.random.normal(
                jax.random.PRNGKey(int(recipe["seed"])),
                (int(recipe["n"]), matrix.shape[0]),
                dtype=jnp.float64,
            ),
            group,
        )
        return {group: z @ matrix + offset}
    if build == "series":
        from copulax.tests._timeseries_helpers import series

        return {group: _float64(series(str(recipe["name"])), group)}
    if build == "sample":
        target = resolve(str(recipe["obj"]))
        sampler = getattr(target, str(recipe["method"]))
        params = _params_tree(str(recipe["params"]), available)
        draws = np.asarray(
            sampler(
                size=int(recipe["size"]),
                params=params,
                key=jax.random.PRNGKey(int(recipe["seed"])),
            )
        )
        if draws.dtype != np.float64:
            raise TypeError(f"{group}: the draws have dtype {draws.dtype}, not float64")
        if not np.all(np.isfinite(draws)):
            raise ValueError(
                f"{group}: {int(np.sum(~np.isfinite(draws)))} of the {draws.size} "
                f"draws of {recipe['obj']}.{recipe['method']} are not finite"
            )
        return {group: draws}
    if build == "columns":
        columns = [np.asarray(available[str(name)]) for name in list(recipe["of"])]
        if (
            any(column.ndim != 1 for column in columns)
            or len({column.shape for column in columns}) != 1
        ):
            raise ValueError(
                f"{group}: the columns must be one-dimensional and of one length, not "
                f"{[column.shape for column in columns]}"
            )
        return {group: _float64(np.stack(columns, axis=1), group)}
    raise ValueError(f"{group}: unknown recipe {build!r}")


def make_inputs(
    cases: Sequence[Case], *, existing: Mapping[str, np.ndarray] | None = None
) -> dict[str, np.ndarray]:
    """Build the inputs the cases read that are not in ``existing``.

    Must run with ``jax_enable_x64`` on: every input is built in float64.  An input
    already in ``existing`` is never built again, and the inputs a new one is built
    from are taken from ``existing`` when they are there.

    Parameters
    ----------
    cases : sequence of Case
        The cases.
    existing : Mapping of str to numpy.ndarray, optional
        The inputs already stored.  Default: none.

    Returns
    -------
    dict of str to numpy.ndarray
        The new inputs, by full name, each float64 or, for the name of a copula's
        margin, a string.

    Raises
    ------
    RuntimeError
        If ``jax_enable_x64`` is off.
    ValueError
        If a 41-point grid is not finite and strictly increasing.
    """
    if not jax.config.jax_enable_x64:
        raise RuntimeError("inputs are built in float64: jax_enable_x64 must be on")
    stored = dict(existing or {})
    recipes = snapshot_cases.input_recipes()
    built: dict[str, np.ndarray] = {}
    for group in snapshot_cases.required_inputs(cases):
        available = {**stored, **built}
        if snapshot_cases.input_present(group, available):
            continue
        built.update(_build(group, recipes[group], available))
    return built


# ---------------------------------------------------------------------------
# Running the cases
# ---------------------------------------------------------------------------


@dataclass
class RunReport:
    """What running the cases of one object produced.

    Attributes
    ----------
    outputs : dict of str to numpy.ndarray
        The outputs by key, ``"<case_id>/<output>"``.  A case that raised has the
        one output ``__error__``, the exception's type name.
    seconds : dict of str to float
        The seconds of each case, compilation included.
    errors : dict of str to tuple of (str, str)
        The type name and the message of the exception of each case that raised.
    warnings : dict of str to list of (str, str, int)
        The distinct warnings of each case that warned: category, message, count.
    reprs : dict of str to dict of str to str
        The leaves of each case stored as their ``repr``, by output name.
    off_precision : dict of str to dict of str to str
        The floating outputs of each case whose dtype is not the working precision
        (float64 when ``jax_enable_x64`` is set, float32 otherwise): their dtype
        names, by output name.
    configuration_seconds : dict of str to float
        The seconds of making each fit configuration, compilation included: the
        construction of the model, the fit and its waiting, without the
        configurations it needs.  They are also counted in the seconds of the case
        that made the configuration.
    """

    outputs: dict[str, np.ndarray] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)
    errors: dict[str, tuple[str, str]] = field(default_factory=dict)
    warnings: dict[str, list[tuple[str, str, int]]] = field(default_factory=dict)
    reprs: dict[str, dict[str, str]] = field(default_factory=dict)
    off_precision: dict[str, dict[str, str]] = field(default_factory=dict)
    configuration_seconds: dict[str, float] = field(default_factory=dict)


def _function(path: str) -> Callable:
    """Return the function named by an import path, such as ``jax.numpy.arcsinh``."""
    module, _, name = path.rpartition(".")
    function = getattr(importlib.import_module(module), name)
    if not callable(function):
        raise TypeError(f"{path!r} is not callable")
    return function


@dataclass(frozen=True)
class _Deferred:
    """A ``$fitted`` item: a fitted object, or what is taken from it, once it exists.

    Attributes
    ----------
    name : str
        The fit configuration whose fitted object the item names.
    attribute : str or None
        The attribute taken from the fitted object, if any.
    method : str or None
        The method of the fitted object called, if any.
    call : tuple
        The positional arguments of that method, already built.
    output : str or None
        The entry taken from the mapping the method returns, if any.
    """

    name: str
    attribute: str | None
    method: str | None
    call: tuple
    output: str | None


#: The fields a ``$fitted`` item may hold.
_FITTED_FIELDS = frozenset({"$fitted", "$attribute", "$method", "$call", "$output"})


def _deferred(item: Mapping, obj: str, inputs: Mapping[str, np.ndarray]) -> _Deferred:
    """Build a ``$fitted`` item, refusing a combination of fields it cannot have."""
    unknown = set(item) - _FITTED_FIELDS
    if unknown:
        raise ValueError(f"unknown fields {sorted(unknown)} in {item!r}")
    if "$attribute" in item and "$method" in item:
        raise ValueError(f"{item!r}: an attribute or a method, not both")
    if ("$call" in item or "$output" in item) and "$method" not in item:
        raise ValueError(f"{item!r}: '$call' and '$output' need '$method'")
    return _Deferred(
        name=str(item["$fitted"]),
        attribute=None if "$attribute" not in item else str(item["$attribute"]),
        method=None if "$method" not in item else str(item["$method"]),
        call=tuple(
            _evaluate(element, obj, inputs) for element in item.get("$call", [])
        ),
        output=None if "$output" not in item else str(item["$output"]),
    )


def _evaluate(item: object, obj: str, inputs: Mapping[str, np.ndarray]) -> object:
    """Turn an item of a case's arguments into the value passed to the library.

    A ``$fitted`` item becomes a :class:`_Deferred`, which :func:`_resolve` replaces
    inside the call that the case records.
    """
    if isinstance(item, Mapping):
        if "$input" in item:
            unknown = set(item) - {"$input", "$take"}
            if unknown:
                raise ValueError(f"unknown fields {sorted(unknown)} in {item!r}")
            array = np.asarray(inputs[f"{obj}/{item['$input']}"])
            if array.dtype.kind != "f":
                raise TypeError(f"{item!r}: the input is not a floating array")
            if "$take" in item:
                array = array[list(item["$take"])]
            return jnp.asarray(array)
        if "$fitted" in item:
            return _deferred(item, obj, inputs)
        if len(item) != 1:
            raise ValueError(f"not an argument item: {item!r}")
        if "$params" in item:
            return _params_tree(f"{obj}/{item['$params']}", inputs)
        if "$key" in item:
            return jax.random.PRNGKey(int(item["$key"]))
        if "$object" in item:
            return resolve(str(item["$object"]))
        if "$function" in item:
            return _function(str(item["$function"]))
        raise ValueError(f"not an argument item: {item!r}")
    if isinstance(item, list):
        return tuple(_evaluate(element, obj, inputs) for element in item)
    if item is None or isinstance(item, bool | int | float | str):
        return item
    raise TypeError(f"not an argument item: {item!r}")


def _has_deferred(value: object) -> bool:
    """Whether built arguments hold a :class:`_Deferred` anywhere."""
    if isinstance(value, _Deferred):
        return True
    if isinstance(value, tuple | list):
        return any(_has_deferred(element) for element in value)
    if isinstance(value, dict):
        return any(_has_deferred(element) for element in value.values())
    return False


class _Fits:
    """The fit configurations of one object in one child, each made at most once.

    The constructor looks up every configuration the selected cases need and builds
    its arguments; both stand outside every ``try``, so that a configuration the
    table does not have, or an argument that cannot be built, fails the child.
    :meth:`get` makes a configuration when it is first asked for, inside the ``try``
    of the case that asks, and keeps its fitted object or its exception.

    Parameters
    ----------
    obj : str
        The object of the cases.
    target : object
        The public object ``obj`` stands for.
    inputs : Mapping of str to numpy.ndarray
        The stored inputs.
    names : sequence of str
        The configurations the selected cases name.

    Raises
    ------
    KeyError
        If a configuration named or needed is not one of ``obj``.
    ValueError
        If a configuration holds a key, a model field or a log-likelihood form that
        is not known.
    TypeError
        If the method that fits is not a public callable of its owner.
    """

    _FIELDS = frozenset(
        {"model", "method", "value", "call", "kwargs", "loglikelihood", "convergence"}
    )
    _FORMS = ("loglikelihood", "copula_logpdf", "marginals")

    def __init__(
        self,
        obj: str,
        target: object,
        inputs: Mapping[str, np.ndarray],
        names: Sequence[str],
    ) -> None:
        self._obj = obj
        self._target = target
        self._specs: dict[str, Mapping[str, object]] = {}
        self._built: dict[str, tuple[object, dict | None, str, list, dict]] = {}
        self._made: dict[str, object] = {}
        self._arguments: dict[str, list] = {}
        self._failed: dict[str, Exception] = {}
        self.seconds: dict[str, float] = {}
        if not names:
            return
        table = snapshot_cases.fit_configurations()
        for name in snapshot_cases.needed_configurations(obj, names, table):
            spec = table[(obj, name)]
            self._specs[name] = spec
            self._built[name] = self._build(name, spec, inputs)

    def _build(
        self, name: str, spec: Mapping[str, object], inputs: Mapping[str, np.ndarray]
    ) -> tuple[object, dict | None, str, list, dict]:
        """Build the arguments of one configuration and check what it calls."""
        where = f"{self._obj}: configuration {name!r}"
        unknown = set(spec) - self._FIELDS
        if unknown:
            raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
        if "loglikelihood" in spec and spec["loglikelihood"] not in self._FORMS:
            raise ValueError(f"{where}: unknown form {spec['loglikelihood']!r}")
        owner: object = self._target
        constructor: dict | None = None
        if "model" in spec:
            model = dict(spec["model"])
            unknown = set(model) - {"object", "kwargs"}
            if unknown:
                raise ValueError(f"{where}: unknown model fields {sorted(unknown)}")
            if "object" in model:
                owner = resolve(str(model["object"]))
            constructor = {
                key: _evaluate(value, self._obj, inputs)
                for key, value in dict(model.get("kwargs", {})).items()
            }
        method = str(spec["method"])
        if method.startswith("_") or not callable(getattr(owner, method, None)):
            raise TypeError(f"{where}: {method!r} is not a public callable")
        positional = [_evaluate(item, self._obj, inputs) for item in spec["call"]]
        keywords = {
            key: _evaluate(value, self._obj, inputs)
            for key, value in dict(spec.get("kwargs", {})).items()
        }
        return owner, constructor, method, positional, keywords

    def get(self, name: str) -> object:
        """Return the fitted object of a configuration, making it first if needed.

        The configurations it needs are made first, each timed on its own.  Raises
        again the exception of a configuration that raised, or of one it needs.
        """
        if name in self._failed:
            raise self._failed[name]
        if name in self._made:
            return self._made[name]
        try:
            for dependency in snapshot_cases.configuration_dependencies(
                self._specs[name]
            ):
                self.get(dependency)
        except Exception as error:
            self._failed[name] = error
            raise
        owner, constructor, method, positional, keywords = self._built[name]
        start = time.perf_counter()
        try:
            arguments = _resolve(positional, self)
            if constructor is not None:
                owner = owner(**_resolve(constructor, self))
            fitted = getattr(owner, method)(*arguments, **_resolve(keywords, self))
            jax.block_until_ready(fitted)
            # Wait for host callbacks: their time and their errors belong to the fit.
            jax.effects_barrier()
        except Exception as error:
            self._failed[name] = error
            raise
        finally:
            self.seconds[name] = time.perf_counter() - start
        self._made[name] = fitted
        self._arguments[name] = arguments
        return fitted

    def outputs_call(self, name: str) -> Callable[[], dict]:
        """Return the call of the fit case of a configuration.

        The call makes the configuration if needed and returns the fitted parameters,
        the log-likelihood of the data in the form the configuration names, and the
        convergence fields it lists.

        Raises
        ------
        ValueError
            If the configuration names no log-likelihood form.
        """
        spec = self._specs[name]
        if "loglikelihood" not in spec:
            raise ValueError(
                f"{self._obj}: configuration {name!r} has no log-likelihood form, so "
                "it cannot have a case of its own"
            )
        form = spec["loglikelihood"]
        fields = [str(field_name) for field_name in spec.get("convergence", [])]
        owner = self._built[name][0]

        def call() -> dict:
            """Make the fit if needed and return what its case records."""
            fitted = self.get(name)
            data = self._arguments[name][0]
            result: dict[str, object]
            if form == "loglikelihood":
                result = {
                    "params": fitted.params,
                    "loglikelihood": fitted.loglikelihood(data),
                }
            elif form == "copula_logpdf":
                result = {
                    "params": fitted,
                    "loglikelihood": jnp.sum(owner.copula_logpdf(data, params=fitted)),
                }
            else:
                result = {
                    "params": fitted,
                    "loglikelihood": tuple(
                        dist.loglikelihood(data[:, index], params=params)
                        for index, (dist, params) in enumerate(fitted["marginals"])
                    ),
                }
            if fields:
                result["convergence"] = {
                    field_name: getattr(fitted, field_name) for field_name in fields
                }
            return result

        return call


def _resolve(value: object, fits: _Fits) -> object:
    """Replace every :class:`_Deferred` in built arguments by what it names."""
    if isinstance(value, _Deferred):
        fitted = fits.get(value.name)
        if value.attribute is not None:
            return getattr(fitted, value.attribute)
        if value.method is not None:
            result = getattr(fitted, value.method)(*_resolve(value.call, fits))
            return result if value.output is None else result[value.output]
        return fitted
    if isinstance(value, tuple):
        return tuple(_resolve(element, fits) for element in value)
    if isinstance(value, list):
        return [_resolve(element, fits) for element in value]
    if isinstance(value, dict):
        return {key: _resolve(element, fits) for key, element in value.items()}
    return value


def _prepare_scaler(
    target: object, case: Case, inputs: Mapping[str, np.ndarray]
) -> Callable[[], object]:
    """Return the call of a DataScaler case: construct, fit, and call the method."""
    if case.method not in _SCALER_METHODS:
        raise ValueError(f"{case.obj}/{case.case_id}: unknown method {case.method!r}")
    options = {
        name: _evaluate(value, case.obj, inputs)
        for name, value in dict(case.args["scaler"]).items()
    }
    x = _evaluate(case.args["x"], case.obj, inputs)
    method = case.method

    def call() -> object:
        """Construct the scaler, fit it, and return what the method returns."""
        scaler = target(**options)
        if method == "fit":
            return scaler.fit(x)
        if method == "fit_transform":
            return scaler.fit_transform(x)
        fitted = scaler.fit(x)
        z = fitted.transform(x)
        if method == "transform":
            return z
        return fitted.inverse_transform(z)

    return call


def _prepare(
    target: object, case: Case, inputs: Mapping[str, np.ndarray], fits: _Fits
) -> Callable[[], object]:
    """Build the arguments of a case and return the call that the case records."""
    args = case.args
    where = f"{case.obj}/{case.case_id}"
    if "scaler" in args:
        return _prepare_scaler(target, case, inputs)
    if "fit" in args:
        if set(args) != {"fit"}:
            raise ValueError(f"{where}: a fit case has the one argument 'fit'")
        return fits.outputs_call(str(args["fit"]))
    unknown = set(args) - {"call", "kwargs", "grad", "fitted"}
    if unknown:
        raise ValueError(f"{where}: unknown arguments {unknown}")
    if "fitted" in args:
        # The method is called on the fitted object, and the class must have it.
        function = getattr(target, case.method, None)
        if case.method.startswith("_") or not callable(function):
            raise TypeError(f"{case.obj}.{case.method} is not a public callable")
    else:
        function = target if case.method == "__call__" else getattr(target, case.method)
        if not callable(function):
            raise TypeError(f"{case.obj}.{case.method} is not callable")
    positional = [_evaluate(item, case.obj, inputs) for item in args.get("call", [])]
    keywords = {
        name: _evaluate(item, case.obj, inputs)
        for name, item in dict(args.get("kwargs", {})).items()
    }
    deferred = _has_deferred(positional) or _has_deferred(keywords)
    if ("fitted" in args or deferred) and "grad" in args:
        raise ValueError(f"{where}: a gradient is not taken through a fitted object")
    if "fitted" in args:
        configuration = str(args["fitted"])
        method = case.method

        def call_fitted() -> object:
            """Call the method on the fitted object of the configuration."""
            fitted = fits.get(configuration)
            return getattr(fitted, method)(
                *_resolve(positional, fits),
                **_resolve(keywords, fits),
            )

        return call_fitted
    if deferred:
        return lambda: function(
            *_resolve(positional, fits),
            **_resolve(keywords, fits),
        )
    if "grad" not in args:
        return lambda: function(*positional, **keywords)

    spec = dict(args["grad"])
    wrt = spec["wrt"]
    part = spec.get("part")
    name = spec.get("name")
    original = positional[wrt] if isinstance(wrt, int) else keywords[wrt]
    start = original[part] if part is not None else original

    def summed(value: object) -> jax.Array:
        """Call the method with ``value`` in place of the argument, sum the result."""
        call_positional = list(positional)
        call_keywords = dict(keywords)
        full = {**original, part: value} if part is not None else value
        if isinstance(wrt, int):
            call_positional[wrt] = full
        else:
            call_keywords[wrt] = full
        return jnp.sum(function(*call_positional, **call_keywords))

    def gradient() -> object:
        """Return the gradient of ``summed``, one ``grad.<name>`` leaf per parameter."""
        result = jax.grad(summed)(start)
        if isinstance(result, Mapping):
            return {"grad": result}
        return {"grad": {name: result}}

    return gradient


def _flatten(result: object) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Turn the result of a case into named arrays, without a cast.

    A mapping gives one output per leaf, named by its path joined with ``.``; a tuple
    or a list gives ``0``, ``1``, ...; a lone array is ``value``.  A fitted DataScaler
    gives its ``offset`` and ``scale``, and the terminal state of a time series model
    each of its fields, by name.  An array of JAX or NumPy keeps its dtype; a Python
    ``bool``, ``int`` or ``float``, which has no precision of its own, takes the
    working one through ``jnp.asarray``; a string is stored as it is; anything else,
    an empty container included, is stored as the string of its ``repr``.

    Returns
    -------
    outputs : dict of str to numpy.ndarray
        The arrays by output name.
    reprs : dict of str to str
        The outputs stored as a ``repr``, by output name.
    """
    preprocessing = sys.modules.get("copulax.preprocessing")
    scaler_type = getattr(preprocessing, "DataScaler", None)
    # The marker base of every terminal state; it is not exported, and it is loaded
    # whenever a time series model is.
    timeseries_base = sys.modules.get("copulax._src.timeseries._base")
    terminal_type = getattr(timeseries_base, "TerminalState", None)
    outputs: dict[str, np.ndarray] = {}
    reprs: dict[str, str] = {}

    def store(path: tuple[str, ...], array: np.ndarray) -> None:
        """Store an array under its path, refusing a name already taken."""
        name = ".".join(path) or "value"
        if name in outputs:
            raise ValueError(f"two outputs of one case are named {name!r}")
        outputs[name] = array

    def store_repr(path: tuple[str, ...], value: object) -> None:
        """Store the ``repr`` of a leaf that is not a number, a boolean or a string."""
        text = repr(value)
        store(path, np.asarray(text))
        reprs[".".join(path) or "value"] = text

    def walk(value: object, path: tuple[str, ...]) -> None:
        """Store every leaf below ``value``, its path extending ``path``."""
        if scaler_type is not None and isinstance(value, scaler_type):
            walk({"offset": value.offset, "scale": value.scale}, path)
        elif terminal_type is not None and isinstance(value, terminal_type):
            walk(
                {
                    state_field.name: getattr(value, state_field.name)
                    for state_field in dataclasses.fields(value)
                },
                path,
            )
        elif isinstance(value, Mapping):
            if not value:
                store_repr(path, value)
            for key, item in value.items():
                walk(item, (*path, str(key)))
        elif isinstance(value, tuple | list):
            if not value:
                store_repr(path, value)
            for index, item in enumerate(value):
                walk(item, (*path, str(index)))
        elif isinstance(value, jax.Array | np.ndarray | np.generic):
            store(path, np.asarray(value))
        elif isinstance(value, bool | int | float):
            store(path, np.asarray(jnp.asarray(value)))
        elif isinstance(value, str):
            store(path, np.asarray(value))
        else:
            store_repr(path, value)

    walk(result, ())
    return outputs, reprs


def _count_warnings(
    caught: Sequence[warnings.WarningMessage],
) -> list[tuple[str, str, int]]:
    """Return the distinct warnings caught, as (category, message, count)."""
    counts: dict[tuple[str, str], int] = {}
    for warning in caught:
        key = (warning.category.__name__, str(warning.message))
        counts[key] = counts.get(key, 0) + 1
    return [(category, message, count) for (category, message), count in counts.items()]


def run_cases(
    obj: str,
    tier: str,
    inputs: Mapping[str, np.ndarray],
    *,
    case_ids: Sequence[str] | None = None,
) -> RunReport:
    """Run the cases of one object and collect what they produced.

    Parameters
    ----------
    obj : str
        The object, such as ``"univariate.gamma"``.
    tier : {"eval", "fit", "all"}
        The tier of the cases to run.
    inputs : Mapping of str to numpy.ndarray
        The stored inputs (those of other objects are ignored).
    case_ids : sequence of str, optional
        Run only these cases.  Default: every case of the object in the tier.

    Returns
    -------
    RunReport
        The outputs, the seconds per case, the exceptions, the warnings, the
        outputs stored as their ``repr``, the floating outputs outside the working
        precision and the seconds of each fit configuration made.

    Raises
    ------
    KeyError
        If a requested case does not exist, or a case names a fit configuration
        that its object does not have.
    """
    selected = [
        case
        for case in snapshot_cases.all_cases()
        if case.obj == obj and snapshot_cases.in_tier(case, tier)
    ]
    if case_ids is not None:
        known = {case.case_id for case in selected}
        missing = sorted(set(case_ids) - known)
        if missing:
            raise KeyError(f"{obj}: no such case in tier {tier!r}: {missing}")
        wanted = set(case_ids)
        selected = [case for case in selected if case.case_id in wanted]
    target = resolve(obj)
    working = "float64" if jax.config.jax_enable_x64 else "float32"
    report = RunReport()
    fits = _Fits(
        obj,
        target,
        inputs,
        [
            name
            for case in selected
            for name in snapshot_cases.case_configurations(case)
        ],
    )
    for case in selected:
        start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            call = _prepare(target, case, inputs, fits)
            try:
                result = jax.block_until_ready(call())
                if case.tier == "fit":
                    jax.effects_barrier()
            except Exception as error:
                report.outputs[f"{case.case_id}/__error__"] = np.asarray(
                    type(error).__name__
                )
                report.errors[case.case_id] = (type(error).__name__, str(error))
            else:
                outputs, reprs = _flatten(result)
                for name, array in outputs.items():
                    report.outputs[f"{case.case_id}/{name}"] = array
                    if array.dtype.kind == "f" and array.dtype.name != working:
                        report.off_precision.setdefault(case.case_id, {})[name] = (
                            array.dtype.name
                        )
                if reprs:
                    report.reprs[case.case_id] = reprs
        report.seconds[case.case_id] = time.perf_counter() - start
        if caught:
            report.warnings[case.case_id] = _count_warnings(caught)
    report.configuration_seconds = dict(fits.seconds)
    return report


def run_object(
    obj: str,
    tier: str,
    inputs: Mapping[str, np.ndarray],
    *,
    case_ids: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    """Run the cases of one object and return their outputs.

    Parameters
    ----------
    obj : str
        The object, such as ``"univariate.gamma"``.
    tier : {"eval", "fit", "all"}
        The tier of the cases to run.
    inputs : Mapping of str to numpy.ndarray
        The stored inputs.
    case_ids : sequence of str, optional
        Run only these cases.  Default: every case of the object in the tier.

    Returns
    -------
    dict of str to numpy.ndarray
        The outputs by key, ``"<case_id>/<output>"``, as :func:`run_cases` gives
        them.
    """
    return run_cases(obj, tier, inputs, case_ids=case_ids).outputs


# ---------------------------------------------------------------------------
# The child process
# ---------------------------------------------------------------------------


def _peak_bytes() -> int:
    """Return the peak resident memory of this process in bytes, or -1 if unknown."""
    if resource is None:
        return -1
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # ru_maxrss is in bytes on macOS and in kilobytes on Linux.
    return peak if sys.platform == "darwin" else peak * 1024


def _check_flag(precision: str, when: str) -> None:
    """Refuse to go on when ``jax_enable_x64`` does not match the precision."""
    expected = precision == "float64"
    if bool(jax.config.jax_enable_x64) != expected:
        raise RuntimeError(
            f"{when}: jax_enable_x64 is {bool(jax.config.jax_enable_x64)}, "
            f"but the precision is {precision}"
        )


def _check_fresh() -> None:
    """Refuse to go on when a precision-sensitive module is already loaded."""
    loaded = [name for name in PRECISION_SENSITIVE_MODULES if name in sys.modules]
    if loaded:
        raise RuntimeError(
            "these modules were loaded before the child set its precision: "
            + ", ".join(loaded)
        )


def _stored_inputs(root: str | None, obj: str) -> dict[str, np.ndarray]:
    """Return the stored inputs of one object, or none when nothing is stored."""
    if root is None:
        return {}
    try:
        stored = read_inputs(Path(root))
    except FileNotFoundError:
        return {}
    prefix = obj + "/"
    return {name: array for name, array in stored.items() if name.startswith(prefix)}


def _child_inputs(request: Mapping[str, object]) -> dict[str, object]:
    """Build the missing inputs of the selected cases of one object."""
    start = time.perf_counter()
    obj = str(request["obj"])
    wanted = set(request["case_ids"])
    cases = [
        case
        for case in snapshot_cases.all_cases()
        if case.obj == obj and case.case_id in wanted
    ]
    if len(cases) != len(wanted):
        raise KeyError(f"{obj}: unknown cases among {sorted(wanted)}")
    existing = (
        {}
        if request["ignore_existing"]
        else _stored_inputs(request["inputs_root"], obj)
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        built = make_inputs(cases, existing=existing)
    if built:
        write_inputs(Path(str(request["output_root"])), built)
    return {
        "obj": obj,
        "built": sorted(built),
        "warnings": [list(entry) for entry in _count_warnings(caught)],
        "seconds": time.perf_counter() - start,
        "peak_bytes": _peak_bytes(),
    }


def _child_run(request: Mapping[str, object]) -> dict[str, object]:
    """Run the selected cases of one object and write their outputs."""
    start = time.perf_counter()
    obj = str(request["obj"])
    precision = str(request["precision"])
    inputs = _stored_inputs(request["inputs_root"], obj)
    report = run_cases(
        obj,
        str(request["tier"]),
        inputs,
        case_ids=list(request["case_ids"]),
    )
    _check_flag(precision, "after the last case")
    write_outputs(Path(str(request["output_root"])), precision, obj, report.outputs)
    return {
        "obj": obj,
        "precision": precision,
        "seconds": report.seconds,
        "errors": {
            case_id: {"type": kind, "message": message}
            for case_id, (kind, message) in report.errors.items()
        },
        "warnings": {
            case_id: [list(entry) for entry in entries]
            for case_id, entries in report.warnings.items()
        },
        "off_precision": report.off_precision,
        "reprs": report.reprs,
        "configuration_seconds": report.configuration_seconds,
        "n_cases": len(report.seconds),
        "n_outputs": len(report.outputs),
        "total_seconds": time.perf_counter() - start,
        "peak_bytes": _peak_bytes(),
    }


def child_main(request: Mapping[str, object]) -> dict[str, object]:
    """Carry out the task of a child process and return its summary.

    Parameters
    ----------
    request : Mapping of str to object
        ``task`` (``"inputs"`` or ``"run"``), ``obj``, ``precision``, ``tier``,
        ``case_ids``, ``inputs_root`` (the root whose ``inputs.npz`` is read, or
        ``None``), ``output_root`` (the temporary root written to) and, for the task
        ``"inputs"``, ``ignore_existing``.

    Returns
    -------
    dict
        A JSON-serialisable summary of what the child did.

    Raises
    ------
    RuntimeError
        If ``jax_enable_x64`` does not match the precision, before the first case or
        after the last, or if a precision-sensitive module was loaded before this
        call.
    ValueError
        If the task is unknown.
    """
    task = request["task"]
    precision = "float64" if task == "inputs" else str(request["precision"])
    _check_flag(precision, "before the first case")
    _check_fresh()
    if task == "inputs":
        return _child_inputs(request)
    if task == "run":
        return _child_run(request)
    raise ValueError(f"unknown task {task!r}")
