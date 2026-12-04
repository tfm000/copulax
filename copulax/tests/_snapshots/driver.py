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
    hold the dtypes of the outputs to the working precision, write the outputs to a
    temporary root, and return a summary: seconds per case, the cases that raised, the
    warnings, the outputs outside the working precision, the leaves stored as their
    ``repr``, the peak resident memory and the counts.

A case calls the library the way a user does: the public method is called directly,
not inside ``jax.jit`` or ``jax.vmap``, and a gradient is :func:`jax.grad` of a function
that calls the public method and sums its result.  Only the library call and
:func:`jax.block_until_ready` stand inside the ``try`` that turns an exception into the
``__error__`` output; building the arguments and converting the results stand outside
it, so that a mistake of the driver fails the child instead of being recorded.
"""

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

#: The methods of a DataScaler case.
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
    """

    outputs: dict[str, np.ndarray] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)
    errors: dict[str, tuple[str, str]] = field(default_factory=dict)
    warnings: dict[str, list[tuple[str, str, int]]] = field(default_factory=dict)
    reprs: dict[str, dict[str, str]] = field(default_factory=dict)
    off_precision: dict[str, dict[str, str]] = field(default_factory=dict)


def _function(path: str) -> Callable:
    """Return the function named by an import path, such as ``jax.numpy.arcsinh``."""
    module, _, name = path.rpartition(".")
    function = getattr(importlib.import_module(module), name)
    if not callable(function):
        raise TypeError(f"{path!r} is not callable")
    return function


def _evaluate(item: object, obj: str, inputs: Mapping[str, np.ndarray]) -> object:
    """Turn an item of a case's arguments into the value passed to the library."""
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
    target: object, case: Case, inputs: Mapping[str, np.ndarray]
) -> Callable[[], object]:
    """Build the arguments of a case and return the call that the case records."""
    args = case.args
    if "scaler" in args:
        return _prepare_scaler(target, case, inputs)
    unknown = set(args) - {"call", "kwargs", "grad"}
    if unknown:
        raise ValueError(f"{case.obj}/{case.case_id}: unknown arguments {unknown}")
    function = target if case.method == "__call__" else getattr(target, case.method)
    if not callable(function):
        raise TypeError(f"{case.obj}.{case.method} is not callable")
    positional = [_evaluate(item, case.obj, inputs) for item in args.get("call", [])]
    keywords = {
        name: _evaluate(item, case.obj, inputs)
        for name, item in dict(args.get("kwargs", {})).items()
    }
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
    gives its ``offset`` and ``scale``.  An array of JAX or NumPy keeps its dtype; a
    Python ``bool``, ``int`` or ``float``, which has no precision of its own, takes
    the working one through ``jnp.asarray``; a string is stored as it is; anything
    else, an empty container included, is stored as the string of its ``repr``.

    Returns
    -------
    outputs : dict of str to numpy.ndarray
        The arrays by output name.
    reprs : dict of str to str
        The outputs stored as a ``repr``, by output name.
    """
    preprocessing = sys.modules.get("copulax.preprocessing")
    scaler_type = getattr(preprocessing, "DataScaler", None)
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
        outputs stored as their ``repr`` and the floating outputs outside the
        working precision.

    Raises
    ------
    KeyError
        If a requested case does not exist.
    """
    selected = [
        case
        for case in snapshot_cases.all_cases()
        if case.obj == obj and (tier == "all" or case.tier == tier)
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
    for case in selected:
        start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            call = _prepare(target, case, inputs)
            try:
                result = jax.block_until_ready(call())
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
