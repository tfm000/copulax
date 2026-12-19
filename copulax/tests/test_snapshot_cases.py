"""Tests of the snapshot cases, the driver and the command that records and checks.

``copulax/tests/_snapshots/cases.py`` lists every recorded call of a public method,
``driver.py`` evaluates the cases of one object in a child interpreter, and
``__main__.py`` records and checks them through the store.  The groups of tests:

- the case list itself: identifiers, plain-data arguments, object names, tiers,
  portable flags, the recipes of the inputs, the tables, the parameter maps that make
  the second univariate parameter set the image of the first under a rescaling, the
  imports of the modules that must not compute, and the data folder with its
  line-endings file, which ``MANIFEST.in`` ships;
- the fit configurations: each case names configurations of its own object, each
  configuration has its one case, the values of ``_supported_methods`` they record
  and those exempted are the library's, every value of an option of
  ``univariate_fitter`` has a case, an option a fit hands on to an estimator is
  recorded at one value beside its default, the recorded values of an option are
  the library's own set where it holds one, and the data sets of the fits are drawn
  once with the public samplers;
- the driver in a child: what a case returns, raises or warns is recorded as it is,
  a mistake of the driver itself is raised instead, a fit is made once for every
  case that needs it, every form the tables use runs, and a mistake in the tables
  fails the child;
- the rules of the command, written as small functions of plain data and tested
  without a child: the mode of a comparison, the refusal of a partial recording, the
  refusal of a stored input built again, the refusals that follow from a child's
  summary, the refusal of a check that compares nothing, what a recording prunes,
  and the last line of ``check``;
- the command end to end on the two cheap objects of ``copulax.stats``, recorded
  once into a temporary root by a module-scoped fixture, each test working on a copy;
- the store recorded under ``DATA``: sound, every case of both tiers recorded once in
  each precision with its portable flag, the inputs those the cases read,
  the grids and the second parameter sets as they were built, and the exceptions and
  dtypes those of the two tables.  These read the files and run nothing; ``python -m
  copulax.tests._snapshots check`` runs the cases again.  No test makes a fit of the
  library: the fits are run by the command.

No test is marked slow or heavy.  The slowest, the end-to-end tests that start child
interpreters and the rescaling identity, take a few seconds each here.
"""

import ast
import dataclasses
import inspect
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import copulax.tests._snapshots as snapshots_package
import copulax.tests._snapshots.__main__ as command
from copulax.tests._isolated import REPO_ROOT, run_isolated
from copulax.tests._snapshots import DATA, cases
from copulax.tests._snapshots.__main__ import (
    PrunePlan,
    SnapshotError,
    check,
    comparison_mode,
    format_difference,
    input_replacement_refusal,
    last_line,
    main,
    nothing_compared_refusal,
    partial_recording_refusal,
    prune_plan,
    record,
    select_cases,
    summary_refusals,
)
from copulax.tests._snapshots.store import (
    PRECISIONS,
    Difference,
    Fingerprint,
    case_of,
    current_fingerprint,
    read_inputs,
    read_manifest,
    read_outputs,
    remove_outputs,
    stored_objects,
    verify_store,
    write_inputs,
    write_manifest,
    write_outputs,
)

#: The store's rule for an object name, which is also a file name.
OBJECT_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*")

#: The methods that draw random numbers: their cases are not portable.
SAMPLING_METHODS = frozenset({"rvs", "sample", "copula_rvs", "copula_sample"})

#: The helper functions that return a random matrix: their cases are not portable.
RANDOM_MATRIX_OBJECTS = frozenset(
    {"multivariate.random_correlation", "multivariate.random_covariance"}
)

#: The modules a process that never computes must not load.  ``__main__``'s own
#: imports name no numerical module (see
#: ``test_modules_that_must_not_compute_import_no_numerics``), but importing it runs
#: ``copulax/__init__.py``, which loads JAX through ``copulax._src._utils``; the
#: process loads none of the numerical subpackages, none of the six modules that
#: build constants in the working precision at import, and not the driver.
FORBIDDEN_IN_THE_PARENT = (
    "copulax.tests._snapshots.driver",
    "copulax.univariate",
    "copulax.multivariate",
    "copulax.copulas",
    "copulax.timeseries",
    "copulax.special",
    "copulax.stats",
    "copulax.preprocessing",
    "copulax._src.special",
    "copulax._src.univariate._cdf",
    "copulax._src.timeseries._mackinnon",
    "copulax._src.timeseries._unit_root",
    "copulax._src.timeseries._residuals._standardise",
    "copulax._src.timeseries._se",
)

#: The objects of the end-to-end tests: two cheap ones, recorded in two children.
CHEAP = "stats."
SKEW = "stats.skew/"

#: A root given relative to the working folder.  The tests that use it move to a
#: folder of their own, which is not the repository root, where the children start.
RELATIVE_ROOT = Path("relative-store")

FINGERPRINT = Fingerprint(
    system="Linux",
    machine="x86_64",
    release="6.8.0",
    cpus="4",
    python="3.13.1",
    jax="0.10.2",
    jaxlib="0.10.2",
    numpy="2.4.4",
)


def _flags() -> dict[str, bool]:
    """Return the portable flag of every case, as the manifest takes it."""
    return {f"{case.obj}/{case.case_id}": case.portable for case in cases.all_cases()}


def _files(root: Path) -> dict[str, tuple[bytes, int]]:
    """Return the bytes and modification time of every file under ``root``."""
    return {
        str(path.relative_to(root)): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _contents(root: Path) -> dict[str, bytes]:
    """Return the bytes of every file under ``root``."""
    return {name: data for name, (data, _) in _files(root).items()}


def _copy(source: Path, tmp_path: Path) -> Path:
    """Copy a store into ``tmp_path`` and return the copy's root."""
    destination = tmp_path / "store"
    shutil.copytree(source, destination)
    return destination


def _imports(module: object) -> tuple[set[str], set[str], set[str]]:
    """Read the imports of a module from its source.

    Returns
    -------
    top_level : set of str
        The first component of every imported module.
    copulax_modules : set of str
        Every ``copulax`` module named in an import, in full.
    called : set of str
        The names of every function called in the module.
    """
    source_file = inspect.getsourcefile(module)  # type: ignore[arg-type]
    assert source_file is not None
    tree = ast.parse(Path(source_file).read_text(encoding="utf-8"))
    top_level: set[str] = set()
    copulax_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_level.add(alias.name.partition(".")[0])
                if alias.name.startswith("copulax"):
                    copulax_modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module is not None, ast.dump(node)
            top_level.add(node.module.partition(".")[0])
            if node.module.startswith("copulax"):
                copulax_modules.add(node.module)
                for alias in node.names:
                    copulax_modules.add(f"{node.module}.{alias.name}")
    called = {
        node.func.id if isinstance(node.func, ast.Name) else node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name | ast.Attribute)
    }
    return top_level, copulax_modules, called


# ---------------------------------------------------------------------------
# The case list
# ---------------------------------------------------------------------------


def test_case_ids_are_unique_per_object():
    """No two cases of one object share an identifier."""
    seen: set[tuple[str, str]] = set()
    for case in cases.all_cases():
        key = (case.obj, case.case_id)
        assert key not in seen, key
        seen.add(key)


def test_arguments_are_plain_data():
    """Every case's arguments survive a JSON round trip unchanged.

    So they hold no array, no object and no tuple: a tuple would come back as a
    list, and the driver passes a list as a tuple.
    """
    for case in cases.all_cases():
        assert isinstance(case.args, dict), case
        text = json.dumps(case.args, allow_nan=False)
        assert json.loads(text) == case.args, (case.obj, case.case_id)


def test_object_names_case_ids_methods_and_tiers():
    """Names the store accepts, case ids it can key, and the tier of every case.

    A case id holds no whitespace: where the value of an option has a space, the id
    writes an underscore.  A case is in the evaluation tier unless it needs a fit: a
    case that names a fit configuration (its own fit, a fitted object, or a
    ``$fitted`` item), and every case of the four functions that fit inside, is in the
    fit tier.
    """
    objects = {case.obj for case in cases.all_cases()}
    lowered = [obj.lower() for obj in objects]
    assert len(set(lowered)) == len(lowered)
    for case in cases.all_cases():
        assert OBJECT_NAME.fullmatch(case.obj), case.obj
        parts = case.case_id.split("/")
        assert all(parts), case.case_id
        assert not any(char.isspace() for char in case.case_id), case.case_id
        assert not case.case_id.endswith(".npy"), case.case_id
        assert case.method == "__call__" or not case.method.startswith("_"), case
        assert case.tier in cases.TIERS
        needs_a_fit = bool(cases.case_configurations(case)) or (
            case.obj in cases.FIT_FUNCTIONS
        )
        if needs_a_fit:
            assert case.tier == "fit", (case.obj, case.case_id)
        else:
            assert case.tier == "eval", (case.obj, case.case_id)
        assert isinstance(case.portable, bool)


def test_only_sampling_and_random_matrices_are_not_portable():
    """In the evaluation tier, ``portable`` is False exactly for sampling methods and
    the random matrices."""
    for case in cases.all_cases():
        if case.tier != "eval":
            continue
        random = case.method in SAMPLING_METHODS or case.obj in RANDOM_MATRIX_OBJECTS
        assert case.portable is not random, (case.obj, case.case_id)


def test_every_case_of_the_fit_tier_is_not_portable():
    """A fit, and everything computed from a fitted object, is compared exactly."""
    fit_cases = [case for case in cases.all_cases() if case.tier == "fit"]
    assert fit_cases
    for case in fit_cases:
        assert case.portable is False, (case.obj, case.case_id)


def test_every_input_has_a_recipe_built_after_its_dependencies():
    """Every input a case reads has a recipe of its own object, in a usable order."""
    recipes = cases.input_recipes()
    order = cases.required_inputs(cases.all_cases())
    assert set(order) == set(recipes), "a recipe that no case needs"
    position = {group: index for index, group in enumerate(order)}
    for case in cases.all_cases():
        for name in cases.case_references(case):
            group = cases.input_group(name, recipes)
            assert group.startswith(case.obj + "/"), (case.obj, name)
    for group, recipe in recipes.items():
        obj = group.partition("/")[0]
        for dependency in cases.recipe_dependencies(recipe):
            parent = cases.input_group(dependency, recipes)
            assert parent.startswith(obj + "/"), (group, dependency)
            assert position[parent] < position[group], (group, dependency)


def test_input_present_matches_whole_names_and_mappings():
    """An input is present as itself or as the leaves of a mapping below it."""
    names = ["a.b/params/p0/mu", "a.b/grid/p0", "a.b/grid/p00"]
    assert cases.input_present("a.b/params/p0", names)
    assert cases.input_present("a.b/grid/p0", names)
    assert not cases.input_present("a.b/params/p", names)
    assert not cases.input_present("a.b/grid", ["a.b/grids"])


def test_tables_name_existing_cases():
    """Every key of the two expectation tables names a case and a precision."""
    known = {(case.obj, case.case_id) for case in cases.all_cases()}
    for table in (cases.EXPECTED_ERRORS, cases.EXPECTED_DTYPES):
        for (precision, obj, case_id), value in table.items():
            assert precision in PRECISIONS
            assert (obj, case_id) in known, (obj, case_id)
            assert isinstance(value, str) and value
    for value in cases.EXPECTED_DTYPES.values():
        assert value in {"float16", "float32", "float64"}


def test_dropped_cases_are_not_recorded():
    """A dropped case is out of the case list, but it was a case."""
    recorded = {(case.obj, case.case_id) for case in cases.all_cases()}
    listed = {
        (case.obj, case.case_id) for case in cases.all_cases(include_dropped=True)
    }
    for key, reason in cases.DROPPED.items():
        assert key not in recorded, key
        assert key in listed, key
        assert isinstance(reason, str) and reason


def test_exempt_methods_have_no_case():
    """No case calls a method that is exempt on its object."""
    called = {(case.obj, case.method) for case in cases.all_cases()}
    assert not called & set(cases.EXEMPT)
    for reason in cases.EXEMPT.values():
        assert isinstance(reason, str) and reason


def test_objects_resolve_and_methods_are_public_callables():
    """Every object resolves, and every method of a case or exemption is callable.

    In a child, which is the only kind of process that imports the driver.  The
    child first imports the command module and lists the forbidden modules it
    loaded: none.
    """
    code = f"""
import sys

import copulax.tests._snapshots.__main__

loaded = [name for name in {FORBIDDEN_IN_THE_PARENT!r} if name in sys.modules]

from copulax.tests._snapshots import cases
from copulax.tests._snapshots.driver import resolve

problems = []
objects = sorted(
    {{case.obj for case in cases.all_cases(include_dropped=True)}}
    | {{obj for obj, _ in cases.EXEMPT}}
    | {{obj for obj, _ in cases.DROPPED}}
)
targets = {{}}
for obj in objects:
    try:
        targets[obj] = resolve(obj)
    except (ImportError, AttributeError) as error:
        problems.append(f"{{obj}} does not resolve: {{error}}")
methods = {{(case.obj, case.method) for case in cases.all_cases()}} | set(cases.EXEMPT)
for obj, method in sorted(methods):
    if obj not in targets:
        continue
    target = targets[obj]
    member = target if method == "__call__" else getattr(target, method, None)
    public = method == "__call__" or not method.startswith("_")
    if not (public and callable(member)):
        problems.append(f"{{obj}}.{{method}} is not a public callable")
result = {{"loaded": loaded, "problems": problems}}
"""
    result = run_isolated(code, x64=True, timeout=600.0)
    assert result["loaded"] == [], result["loaded"]
    assert result["problems"] == [], result["problems"]


# ---------------------------------------------------------------------------
# The fit configurations
# ---------------------------------------------------------------------------

#: The callable of each object whose ``_supported_methods`` the fit tier records:
#: ``fit`` of the distribution families and the time series models (where the set
#: holds the modes of ``init``), ``fit_copula`` of the copulas.
VALUED_CALLABLES: dict[str, str] = {
    **{f"univariate.{family}": "fit" for family in cases.UNIVARIATE_FAMILIES},
    **{f"multivariate.{family}": "fit" for family in cases.MULTIVARIATE_FAMILIES},
    **{f"copulas.{copula}": "fit_copula" for copula in cases.COPULA_DIMENSIONS},
    **{f"timeseries.{model}": "fit" for model in cases.TIMESERIES_CLASSES},
}


def test_every_configuration_a_case_names_is_one_of_its_own_object():
    """A case names fit configurations of its own object only.

    That holds for the configuration a fit case runs, the one whose fitted object a
    dependent case calls, and every ``$fitted`` item; and a dependent case calls the
    default configuration of its model, the one whose fit is called without ``init``.
    """
    table = cases.fit_configurations()
    named = 0
    for case in cases.all_cases(include_dropped=True):
        for name in cases.case_configurations(case):
            assert (case.obj, name) in table, (case.obj, case.case_id, name)
            named += 1
        if "fitted" in case.args:
            spec = table[(case.obj, case.args["fitted"])]
            assert "init" not in dict(spec.get("kwargs", {})), (case.obj, case.case_id)
    assert named


def test_each_configuration_has_one_case_of_its_own():
    """Every configuration is run by one case named after it, with its method.

    The configurations of the two two-stage functions have no case of their own: a
    function has no ``fit`` method to name.  Their fits are recorded through the
    outputs of the function's cases.
    """
    table = cases.fit_configurations()
    own: dict[tuple[str, str], list[cases.Case]] = {}
    for case in cases.all_cases(include_dropped=True):
        if "fit" in case.args:
            own.setdefault((case.obj, case.args["fit"]), []).append(case)
    assert set(own) <= set(table)
    for (obj, name), spec in table.items():
        if obj in cases.TWO_STAGE_FUNCTIONS:
            assert (obj, name) not in own, (obj, name)
            continue
        assert len(own.get((obj, name), [])) == 1, (obj, name)
        (case,) = own[(obj, name)]
        assert case.case_id == name, (obj, name)
        assert case.method == spec["method"], (obj, name)
        assert dict(case.args) == {"fit": name}, (obj, name)
        assert case.tier == "fit" and case.portable is False, (obj, name)


def test_configurations_are_plain_data_and_need_only_earlier_ones():
    """Each configuration survives a JSON round trip and needs only earlier ones.

    A configuration that names another (a warm start from the default fit, a fit to
    the residuals of another model) comes after it in the table, so that no two need
    each other; the driver makes what a configuration needs before it, whatever the
    order of the selected cases.
    """
    table = cases.fit_configurations()
    assert table
    earlier: dict[str, list[str]] = {}
    for (obj, name), spec in table.items():
        text = json.dumps(spec, allow_nan=False)
        assert json.loads(text) == spec, (obj, name)
        assert spec["method"] in ("fit", "fit_copula", "fit_marginals"), (obj, name)
        for dependency in cases.configuration_dependencies(spec):
            assert dependency in earlier.get(obj, []), (obj, name, dependency)
        earlier.setdefault(obj, []).append(name)


def test_recorded_and_exempt_values_are_the_supported_methods():
    """The recorded and the exempted values are ``_supported_methods``.

    For each family and model, the values its fit configurations record and those
    ``EXEMPT_VALUES`` lists for the same callable are disjoint and together equal the
    set the library declares, read in a child: fitting methods for the distribution
    families, the modes of ``init`` for the time series models.  A family's fit is
    passed ``method`` exactly when its signature takes it, and a configuration that
    passes no ``method`` (or no ``init``) records the default of the signature.  The
    convergence fields a configuration lists are fields of its class.
    """
    code = f"""
import dataclasses
import inspect

from copulax.tests._snapshots.driver import resolve

supported = {{}}
parameters = {{}}
fields = {{}}
for obj, name in {VALUED_CALLABLES!r}.items():
    target = resolve(obj)
    supported[obj] = sorted(target._supported_methods)
    signature = inspect.signature(getattr(target, name)).parameters
    parameters[obj] = {{
        option: signature[option].default
        for option in ("method", "init")
        if option in signature
    }}
    if obj.startswith("timeseries."):
        fields[obj] = [field.name for field in dataclasses.fields(target)]
result = {{"supported": supported, "parameters": parameters, "fields": fields}}
"""
    result = run_isolated(code, x64=True, timeout=600.0)
    table = cases.fit_configurations()
    for obj, name in VALUED_CALLABLES.items():
        own = [
            spec
            for (owner, _), spec in table.items()
            if owner == obj and spec["method"] == name
        ]
        recorded = {spec["value"] for spec in own if "value" in spec}
        exempt = {
            value
            for (owner, callable_name, value) in cases.EXEMPT_VALUES
            if owner == obj and callable_name == name
        }
        assert not recorded & exempt, obj
        assert recorded | exempt == set(result["supported"][obj]), obj
        option = "init" if obj.startswith("timeseries.") else "method"
        takes = option in result["parameters"][obj]
        for spec in own:
            passed = dict(spec.get("kwargs", {}))
            if option == "method":
                # ``method`` is passed exactly where the signature takes it.
                assert (option in passed) == takes, (obj, spec["value"])
            else:
                assert takes, obj
            if option in passed:
                assert passed[option] == spec["value"], (obj, spec["value"])
            elif takes:
                assert spec["value"] == result["parameters"][obj][option], obj
            for field in spec.get("convergence", []):
                assert field in result["fields"][obj], (obj, field)


def test_exempt_values_name_public_callables():
    """Every key of ``EXEMPT_VALUES`` names an object that resolves and a public
    callable of it, and carries a reason."""
    for (obj, name, value), reason in cases.EXEMPT_VALUES.items():
        assert isinstance(value, str) and value, (obj, name)
        assert isinstance(reason, str) and reason, (obj, name, value)
    pairs = sorted({(obj, name) for obj, name, _ in cases.EXEMPT_VALUES})
    assert pairs
    code = f"""
from copulax.tests._snapshots.driver import resolve

problems = []
for obj, name in {pairs!r}:
    try:
        member = getattr(resolve(obj), name, None)
    except (ImportError, AttributeError) as error:
        problems.append(f"{{obj}} does not resolve: {{error}}")
        continue
    if name.startswith("_") or not callable(member):
        problems.append(f"{{obj}}.{{name}} is not a public callable")
result = {{"problems": problems}}
"""
    assert run_isolated(code, x64=True, timeout=600.0) == {"problems": []}


def test_every_value_of_a_fitter_option_has_a_case():
    """Each value of an option of ``univariate_fitter`` has a case of its own.

    The first value of each option in ``FITTER_OPTIONS`` is its default in the
    signatures of both helpers, read in a child.  On the sample of
    ``FITTER_OPTIONS_FAMILY``, ``univariate_fitter`` has the family's default case,
    which passes no option, and one case for every other value, which passes that
    option alone; the id names the option and the value, a space in the value written
    as an underscore.  ``batch_univariate_fitter`` has its default case on the columns
    and one more, which passes ``BATCH_FITTER_OPTIONS``: a value other than the
    default for each of the three options.
    """
    helpers = ("univariate.univariate_fitter", "univariate.batch_univariate_fitter")
    code = f"""
import inspect

from copulax.tests._snapshots.driver import resolve

defaults = {{}}
for obj in {helpers!r}:
    parameters = inspect.signature(resolve(obj)).parameters
    defaults[obj] = {{
        option: parameters[option].default
        for option in {list(cases.FITTER_OPTIONS)!r}
        if option in parameters
    }}
result = {{"defaults": defaults}}
"""
    result = run_isolated(code, x64=True, timeout=600.0)
    first = {option: values[0] for option, values in cases.FITTER_OPTIONS.items()}
    for obj in helpers:
        assert result["defaults"][obj] == first, obj

    def option_id(option: str, value: object) -> str:
        """Return the part of a case id that names one value of an option."""
        return f"{option}={str(value).replace(' ', '_')}"

    family = cases.FITTER_OPTIONS_FAMILY
    sample = {"$input": f"{family}/sample/p1"}
    expected: dict[str, dict[str, object]] = {family: {"call": [sample]}}
    for option, values in cases.FITTER_OPTIONS.items():
        assert len(set(values)) == len(values), option
        for value in values[1:]:
            expected[f"{family}/{option_id(option, value)}"] = {
                "call": [sample],
                "kwargs": {option: value},
            }
    recorded = {
        case.case_id: dict(case.args)
        for case in cases.all_cases()
        if case.obj == helpers[0]
        and (case.case_id == family or case.case_id.startswith(f"{family}/"))
    }
    assert recorded == expected
    batch = cases.BATCH_FITTER_OPTIONS
    assert list(batch) == list(cases.FITTER_OPTIONS)
    for option, value in batch.items():
        assert value in cases.FITTER_OPTIONS[option][1:], option
    columns = {"$input": "columns"}
    combined = "/".join(option_id(option, value) for option, value in batch.items())
    assert {
        case.case_id: dict(case.args)
        for case in cases.all_cases()
        if case.obj == helpers[1]
    } == {
        "columns": {"call": [columns]},
        f"columns/{combined}": {"call": [columns], "kwargs": dict(batch)},
    }


def test_an_option_handed_to_an_estimator_is_recorded_at_one_other_value():
    """An option a fit hands on to ``cov`` or ``corr`` is recorded beside its default.

    Read in a child: the option of each fit in ``ESTIMATOR_OPTIONS`` is a parameter of
    its fitting method, and ``ESTIMATOR_OPTION_VALUE`` differs from the parameter's
    default.  The value is a case id of the estimator's own object, whose cases pin
    what each estimator name computes.  For each value of ``method`` the fit records,
    one configuration passes the option: the default fit of that value at
    ``ESTIMATOR_OPTION_DIMENSION``, with the option added.  No other configuration
    passes it.
    """
    code = f"""
import inspect

from copulax.tests._snapshots.driver import resolve

parameters = {{}}
for obj, (name, option, _) in {cases.ESTIMATOR_OPTIONS!r}.items():
    signature = inspect.signature(getattr(resolve(obj), name)).parameters
    parameters[obj] = {{
        "takes": option in signature,
        "default": signature[option].default if option in signature else None,
    }}
result = {{"parameters": parameters}}
"""
    result = run_isolated(code, x64=True, timeout=600.0)
    table = cases.fit_configurations()
    case_ids: dict[str, set[str]] = {}
    for case in cases.all_cases():
        case_ids.setdefault(case.obj, set()).add(case.case_id)
    value = cases.ESTIMATOR_OPTION_VALUE
    suffix = f"/d{cases.ESTIMATOR_OPTION_DIMENSION}"
    expected = set()
    for obj, (name, option, estimator) in cases.ESTIMATOR_OPTIONS.items():
        parameter = result["parameters"][obj]
        assert parameter["takes"], (obj, option)
        assert value != parameter["default"], (obj, option)
        assert value in case_ids[estimator], (obj, estimator)
        methods = {
            spec["value"]
            for (owner, _), spec in table.items()
            if owner == obj and spec["method"] == name and "value" in spec
        }
        assert methods, obj
        for method in sorted(methods):
            key = (obj, f"{name}.{method}/{option}={value}{suffix}")
            assert key in table, key
            base = table[(obj, f"{name}.{method}{suffix}")]
            added = {**base, "kwargs": {**base["kwargs"], option: value}}
            assert table[key] == added, key
            expected.add(key)
    options = {option for _, option, _ in cases.ESTIMATOR_OPTIONS.values()}
    passing = {
        key for key, spec in table.items() if options & set(spec.get("kwargs", {}))
    }
    assert passing == expected


def test_option_values_are_the_library_sets_where_it_holds_one():
    """The recorded values of an option are the library's own set where it has one.

    Read in a child: the values of ``gof_test`` in ``FITTER_OPTIONS`` other than
    ``None`` are the keys of the library's table of goodness-of-fit tests, in its
    order; and the values of ``cov_type`` that cases pass to ``cov_matrix``, with
    the default of ``ArmaGarch.cov_matrix``, which its cases without the option
    record, are the library's set of accepted covariance types.  The values of
    ``regression`` are held to the library's tables of critical values by the test
    below.  The other options with a fixed set of values (``metric``,
    ``distributions``, ``lags_choice``, ``on`` and the modes of ``init`` of a fitted
    model's methods) are checked by tuples and branches inside the library's
    functions, which leave no set for a test to read.
    """
    code = """
import inspect

from copulax._src.timeseries._se import _VALID_COV_TYPES
from copulax._src.univariate.univariate_fitter import _GOF_FUNCS
from copulax.tests._snapshots.driver import resolve

method = resolve("timeseries.ArmaGarch").cov_matrix
result = {
    "gof_test": list(_GOF_FUNCS),
    "cov_type": sorted(_VALID_COV_TYPES),
    "default": inspect.signature(method).parameters["cov_type"].default,
}
"""
    result = run_isolated(code, x64=True, timeout=600.0)
    gof_test = [
        value for value in cases.FITTER_OPTIONS["gof_test"] if value is not None
    ]
    assert gof_test == result["gof_test"]
    passed = {
        str(dict(case.args)["kwargs"]["cov_type"])
        for case in cases.all_cases()
        if case.method == "cov_matrix"
        and "cov_type" in dict(case.args).get("kwargs", {})
    }
    assert passed
    assert result["default"] not in passed
    assert sorted(passed | {result["default"]}) == result["cov_type"]


def test_regression_values_are_the_keys_of_the_critical_value_tables():
    """The values of ``regression`` that cases record are the library's own keys.

    ``adf`` and the ``adf_residuals`` of every fitted model index the library's
    table of Dickey-Fuller critical values by ``regression`` once it has validated
    it, and ``kpss`` and ``kpss_residuals`` index the table of KPSS critical values,
    so each value they accept is a key of its table.  Read in a child: for every
    method of the cases that is passed ``regression``, the values that its cases
    pass, with the default of the method, are exactly the keys of its table; a value
    that the library gains or drops, or that a case misspells, fails.
    """
    passed: dict[tuple[str, str], set[str]] = {}
    for case in cases.all_cases():
        kwargs = dict(case.args).get("kwargs", {})
        if "regression" in kwargs:
            key = (case.obj, case.method)
            passed.setdefault(key, set()).add(str(kwargs["regression"]))
    assert passed

    def table_key(obj: str, method: str) -> str:
        """Return ``"adf"`` or ``"kpss"``, the key of the table the method uses."""
        name = obj.rpartition(".")[2] if method == "__call__" else method
        assert name in ("adf", "kpss", "adf_residuals", "kpss_residuals"), (obj, method)
        return name.partition("_")[0]

    code = f"""
import inspect

from copulax._src.timeseries._mackinnon import _TAU_2010_N1_ASYMPTOTIC_SRC
from copulax._src.timeseries._unit_root import _KPSS_CRIT_SRC
from copulax.tests._snapshots.driver import resolve

result = {{
    "adf": sorted(_TAU_2010_N1_ASYMPTOTIC_SRC),
    "kpss": sorted(_KPSS_CRIT_SRC),
    "defaults": [],
}}
for obj, method in {sorted(passed)!r}:
    function = resolve(obj) if method == "__call__" else getattr(resolve(obj), method)
    default = inspect.signature(function).parameters["regression"].default
    result["defaults"].append([obj, method, default])
"""
    result = run_isolated(code, x64=True, timeout=600.0)
    assert result["adf"] and result["kpss"]
    assert len(result["defaults"]) == len(passed)
    for obj, method, default in result["defaults"]:
        values = passed[(obj, method)] | {default}
        assert sorted(values) == result[table_key(obj, method)], (obj, method)


def test_fit_inputs_are_drawn_once_from_their_samplers():
    """Every data set of a fit has a recipe of its own, of ``FIT_SAMPLE_SIZE``
    observations.

    The univariate samples are drawn from ``p1``, the multivariate and copula ones at
    each dimension of the evaluation tier, all of ``FIT_SAMPLE_SIZE`` observations
    with a key of their own.  The two univariate helpers draw the samples of their
    families under their own names with the families' own recipes, so that their
    data are the families' data; the batch helper stacks the two as its columns.
    """
    recipes = cases.input_recipes()
    samples = {
        name: recipe for name, recipe in recipes.items() if recipe["build"] == "sample"
    }
    assert samples
    for name, recipe in samples.items():
        assert recipe["size"] == cases.FIT_SAMPLE_SIZE, name
        assert recipe["method"] in ("rvs", "copula_rvs"), name
        assert isinstance(recipe["seed"], int), name
        assert recipe["params"] in recipes, name
    for family in cases.UNIVARIATE_FAMILIES:
        recipe = samples[f"univariate.{family}/sample/p1"]
        assert recipe["params"] == f"univariate.{family}/params/p1"
    for family in cases.MULTIVARIATE_FAMILIES:
        for dim in cases.MULTIVARIATE_DIMENSIONS:
            obj = f"multivariate.{family}"
            assert samples[f"{obj}/sample/d{dim}"]["params"] == f"{obj}/params/d{dim}"
    for copula in cases.COPULA_FIT_METHODS:
        obj = f"copulas.{copula}"
        for dim in cases.COPULA_DIMENSIONS[copula]:
            assert samples[f"{obj}/sample/x/d{dim}"]["method"] == "rvs"
            assert samples[f"{obj}/sample/u/d{dim}"]["method"] == "copula_rvs"
    for function in ("univariate_fitter", "batch_univariate_fitter"):
        obj = f"univariate.{function}"
        for family in cases.FITTER_FAMILIES:
            own = f"univariate.{family}"
            for name in ("params/p0", "params/p1", "sample/p1"):
                mine = dict(recipes[f"{obj}/{family}/{name}"])
                theirs = dict(recipes[f"{own}/{name}"])
                for field in ("of", "params"):
                    if field in mine:
                        moved = str(theirs[field]).removeprefix(f"{own}/")
                        assert mine[field] == f"{obj}/{family}/{moved}", (obj, name)
                        mine[field] = theirs[field]
                assert mine == theirs, (obj, family, name)
    assert recipes["univariate.batch_univariate_fitter/columns"] == {
        "build": "columns",
        "of": [
            f"univariate.batch_univariate_fitter/{family}/sample/p1"
            for family in cases.FITTER_FAMILIES
        ],
    }


def test_driver_makes_each_fit_once_and_passes_on_its_failure():
    """In a child: one fit for many cases, on a stand-in model that barely computes.

    No library fit runs.  A module registered in the child as ``copulax.standin``
    holds a model whose ``fit`` counts its calls, warns, and raises for one init
    mode; the child's case list and configuration table are replaced by a few of
    each.  Each configuration is made once per child, only when a selected case
    needs it, and after the configurations it needs (a warm start from another
    fit's parameters); the fit case records the parameters, the log-likelihood and
    the convergence fields; a case of a method calls the fitted object; a
    configuration that raises makes every case that needs it raise the same
    exception; the seconds and warnings of a fit are counted on its own case, or on
    the first case that needs it when its own is not selected; a terminal state is
    recorded field by field; and a case that names a configuration its object does
    not have fails the child instead of being recorded.
    """
    code = """
import sys
import types
import warnings

import jax.numpy as jnp
import numpy as np

from copulax._src.timeseries._variance._garch_base import GARCHTerminalState
from copulax.tests._snapshots import cases, driver

calls = []


class Fitted:
    def __init__(self, scale):
        self.params = {"scale": jnp.asarray(scale)}
        self.converged = jnp.asarray(True)

    def loglikelihood(self, x):
        return -jnp.sum(x * x) / self.params["scale"]

    def twice(self, x):
        return 2.0 * x * self.params["scale"]

    def state(self):
        return GARCHTerminalState(
            eps_sq_lags=jnp.asarray([1.5]), var_lags=jnp.asarray([2.5])
        )


class Model:
    def __init__(self, offset=0.0):
        self.offset = offset

    def fit(self, x, *, init="analytical", init_params=None):
        calls.append(init)
        if init == "fail":
            raise ValueError("a stand-in failure")
        warnings.warn("a stand-in warning", RuntimeWarning)
        if init_params is None:
            return Fitted(2.0 + self.offset)
        return Fitted(float(init_params["scale"]) + 1.0)

    def twice(self, x):
        raise AssertionError("called on the class")

    def state(self):
        raise AssertionError("called on the class")


standin = types.ModuleType("copulax.standin")
standin.Model = Model
sys.modules["copulax.standin"] = standin

obj = "standin.Model"
x = {"$input": "x"}
table = {
    (obj, "fit.analytical"): {
        "model": {"kwargs": {"offset": 0.5}},
        "method": "fit",
        "value": "analytical",
        "call": [x],
        "kwargs": {},
        "loglikelihood": "loglikelihood",
        "convergence": ["converged"],
    },
    (obj, "fit.warm"): {
        "model": {"kwargs": {"offset": 0.5}},
        "method": "fit",
        "value": "warm",
        "call": [x],
        "kwargs": {
            "init": "warm",
            "init_params": {"$fitted": "fit.analytical", "$attribute": "params"},
        },
        "loglikelihood": "loglikelihood",
        "convergence": ["converged"],
    },
    (obj, "fit.fail"): {
        "model": {"kwargs": {}},
        "method": "fit",
        "value": "fail",
        "call": [x],
        "kwargs": {"init": "fail"},
        "loglikelihood": "loglikelihood",
    },
}


def case(case_id, method, **args):
    return cases.Case(obj, case_id, method, "fit", False, args)


case_list = (
    case("fit.analytical", "fit", fit="fit.analytical"),
    case("twice", "twice", fitted="fit.analytical", call=[x]),
    case("state", "state", fitted="fit.analytical"),
    case("fit.warm", "fit", fit="fit.warm"),
    case("fit.fail", "fit", fit="fit.fail"),
    case("twice/fail", "twice", fitted="fit.fail", call=[x]),
)
cases.fit_configurations = lambda: dict(table)
cases.all_cases = lambda include_dropped=False: case_list
inputs = {f"{obj}/x": np.array([1.0, 2.0, 3.0])}


def summary(report):
    outputs = report.outputs
    made = report.configuration_seconds
    carried = None
    if "fit.analytical" in report.seconds:
        carried = report.seconds["fit.analytical"] >= made["fit.analytical"]
    return {
        "outputs": {key: np.asarray(value).tolist() for key, value in outputs.items()},
        "errors": report.errors,
        "warnings": report.warnings,
        "cases": sorted(report.seconds),
        "configurations": sorted(made),
        "carried": carried,
    }


result = {}
report = driver.run_cases(obj, "fit", inputs)
result["all"] = summary(report)
result["all calls"] = list(calls)
calls.clear()
report = driver.run_cases(obj, "fit", inputs, case_ids=["twice"])
result["twice"] = summary(report)
result["twice calls"] = list(calls)
calls.clear()
report = driver.run_cases(obj, "fit", inputs, case_ids=["fit.warm"])
result["warm"] = summary(report)
result["warm calls"] = list(calls)
cases.all_cases = lambda include_dropped=False: case_list + (
    case("unknown", "twice", fitted="fit.unknown"),
)
try:
    driver.run_cases(obj, "fit", inputs, case_ids=["unknown"])
except KeyError as error:
    result["unknown"] = type(error).__name__
"""
    result = run_isolated(code, x64=True, timeout=600.0)
    warning = [["RuntimeWarning", "a stand-in warning", 1]]
    assert result["all calls"] == ["analytical", "warm", "fail"]
    assert result["all"]["outputs"] == {
        "fit.analytical/params.scale": 2.5,
        "fit.analytical/loglikelihood": -14.0 / 2.5,
        "fit.analytical/convergence.converged": True,
        "twice/value": [5.0, 10.0, 15.0],
        "state/eps_sq_lags": [1.5],
        "state/var_lags": [2.5],
        "fit.warm/params.scale": 3.5,
        "fit.warm/loglikelihood": -14.0 / 3.5,
        "fit.warm/convergence.converged": True,
        "fit.fail/__error__": "ValueError",
        "twice/fail/__error__": "ValueError",
    }
    assert result["all"]["errors"] == {
        "fit.fail": ["ValueError", "a stand-in failure"],
        "twice/fail": ["ValueError", "a stand-in failure"],
    }
    assert result["all"]["warnings"] == {"fit.analytical": warning, "fit.warm": warning}
    assert result["all"]["cases"] == sorted(
        ["fit.analytical", "twice", "state", "fit.warm", "fit.fail", "twice/fail"]
    )
    assert result["all"]["configurations"] == ["fit.analytical", "fit.fail", "fit.warm"]
    assert result["all"]["carried"] is True
    assert result["twice calls"] == ["analytical"]
    assert result["twice"]["outputs"] == {"twice/value": [5.0, 10.0, 15.0]}
    assert result["twice"]["warnings"] == {"twice": warning}
    assert result["twice"]["configurations"] == ["fit.analytical"]
    assert result["warm calls"] == ["analytical", "warm"]
    assert sorted(result["warm"]["outputs"]) == [
        "fit.warm/convergence.converged",
        "fit.warm/loglikelihood",
        "fit.warm/params.scale",
    ]
    assert result["warm"]["warnings"] == {
        "fit.warm": [["RuntimeWarning", "a stand-in warning", 2]]
    }
    assert result["warm"]["configurations"] == ["fit.analytical", "fit.warm"]
    assert result["unknown"] == "KeyError"


def test_driver_runs_the_other_forms_of_the_tables_and_refuses_its_mistakes():
    """In a child: the forms of the tables that the stand-in model above leaves out.

    No library fit runs; the stand-ins sit in a module registered in the child as
    ``copulax.standin``, with a case list, a configuration table and input recipes of
    their own.  As the two-stage functions are recorded: a configuration constructs
    another public object (``"model": {"object": ...}``) and fits it, a second fits
    the entry of the mapping that a method of the first fitted object returns
    (``$method``, ``$call``, ``$output``), and a case of a function is called with
    both fitted objects.  As the copulas are recorded: the fit case of ``fit_copula``
    records the returned parameters and the sum of ``copula_logpdf`` under them
    (``"copula_logpdf"``), and that of ``fit_marginals`` the returned margins and each
    margin's log-likelihood on its column (``"marginals"``).  A mistake of the
    tables fails the child instead of being recorded: a ``$fitted`` item with an
    unknown field, with an attribute and a method, or with ``$call`` but no method;
    a gradient through a fitted object, or through an argument that holds one; an
    input sample with a draw that is not finite or not float64; and input columns of
    different lengths or not one-dimensional.
    """
    code = """
import sys
import types

import jax.numpy as jnp
import numpy as np

from copulax.tests._snapshots import cases, driver


class Fitted:
    def __init__(self, scale):
        self.params = {"scale": jnp.asarray(scale)}

    def residuals(self, y):
        return {"residuals": y / self.params["scale"], "fitted": y}


class Mean:
    def __init__(self, shift):
        self.shift = shift

    def fit(self, y):
        return Fitted(float(jnp.sum(y)) + self.shift)


def combine(first, second):
    return {"ratio": second.params["scale"] / first.params["scale"]}


class Margin:
    def __repr__(self):
        return "margin"

    def loglikelihood(self, x, params):
        return -jnp.sum(x) / params["s"]


class Copula:
    def fit_copula(self, u):
        return {"rho": jnp.mean(u)}

    def copula_logpdf(self, u, params):
        return params["rho"] * jnp.sum(u, axis=1)

    def fit_marginals(self, x):
        margin = Margin()
        return {
            "marginals": (
                (margin, {"s": jnp.asarray(2.0)}),
                (margin, {"s": jnp.asarray(4.0)}),
            )
        }


class Sampler:
    def rvs(self, size, params, key):
        draws = np.full(size, float(params["a"]))
        draws[1] = np.nan
        return draws

    def rvs32(self, size, params, key):
        return np.full(size, float(params["a"]), dtype=np.float32)


standin = types.ModuleType("copulax.standin")
standin.Mean = Mean
standin.combine = combine
standin.copula = Copula()
standin.sampler = Sampler()
sys.modules["copulax.standin"] = standin

two_stage = "standin.combine"
copula = "standin.copula"
y = {"$input": "y"}
table = {
    (two_stage, "mean"): {
        "model": {"object": "standin.Mean", "kwargs": {"shift": 1.0}},
        "method": "fit",
        "call": [y],
        "kwargs": {},
    },
    (two_stage, "scale"): {
        "model": {"object": "standin.Mean", "kwargs": {"shift": 0.0}},
        "method": "fit",
        "call": [
            {"$fitted": "mean", "$method": "residuals", "$call": [y],
             "$output": "residuals"}
        ],
        "kwargs": {},
    },
    (copula, "fit_copula"): {
        "method": "fit_copula",
        "call": [{"$input": "u"}],
        "kwargs": {},
        "loglikelihood": "copula_logpdf",
    },
    (copula, "fit_marginals"): {
        "method": "fit_marginals",
        "call": [{"$input": "x"}],
        "kwargs": {},
        "loglikelihood": "marginals",
    },
}


def case(obj, case_id, method, **args):
    return cases.Case(obj, case_id, method, "fit", False, args)


both = [{"$fitted": "mean"}, {"$fitted": "scale"}]
recorded = (
    case(two_stage, "default", "__call__", call=both),
    case(copula, "fit_copula", "fit_copula", fit="fit_copula"),
    case(copula, "fit_marginals", "fit_marginals", fit="fit_marginals"),
)
mistakes = {
    "unknown field": case(
        two_stage, "unknown", "__call__", call=[{"$fitted": "mean", "$bogus": 1}]
    ),
    "attribute and method": case(
        two_stage,
        "attribute-and-method",
        "__call__",
        call=[{"$fitted": "mean", "$attribute": "params", "$method": "residuals"}],
    ),
    "call without method": case(
        two_stage, "call-only", "__call__", call=[{"$fitted": "mean", "$call": [y]}]
    ),
    "gradient through a fitted object": case(
        copula,
        "grad/fitted",
        "copula_logpdf",
        fitted="fit_copula",
        call=[{"$input": "u"}],
        grad={"wrt": 0, "name": "u"},
    ),
    "gradient through a fitted argument": case(
        two_stage, "grad/deferred", "__call__", call=both, grad={"wrt": 0, "name": "a"}
    ),
}
cases.fit_configurations = lambda: dict(table)
cases.all_cases = lambda include_dropped=False: recorded + tuple(mistakes.values())
inputs = {
    "standin.combine/y": np.array([1.0, 2.0, 3.0]),
    "standin.copula/u": np.array([[0.2, 0.4], [0.6, 0.8]]),
    "standin.copula/x": np.array([[1.0, 2.0], [3.0, 4.0]]),
}

result = {"outputs": {}, "errors": {}, "refused": {}}
for obj in (two_stage, copula):
    report = driver.run_cases(
        obj, "fit", inputs, case_ids=[c.case_id for c in recorded if c.obj == obj]
    )
    for key, value in report.outputs.items():
        value = np.asarray(value)
        result["outputs"][f"{obj}/{key}"] = (
            value.item() if value.dtype.kind in "fU" else value.tolist()
        )
    result["errors"].update(report.errors)
for label, mistake in mistakes.items():
    try:
        driver.run_cases(mistake.obj, "fit", inputs, case_ids=[mistake.case_id])
    except Exception as error:
        result["refused"][label] = [type(error).__name__, str(error)]

sampler = "standin.sampler"
recipes = {
    f"{sampler}/params": {"build": "literal", "value": {"a": 1.5}},
    f"{sampler}/nan": {
        "build": "sample", "obj": sampler, "method": "rvs",
        "params": f"{sampler}/params", "size": 4, "seed": 0,
    },
    f"{sampler}/float32": {
        "build": "sample", "obj": sampler, "method": "rvs32",
        "params": f"{sampler}/params", "size": 4, "seed": 0,
    },
    f"{sampler}/a": {"build": "literal", "value": [1.0, 2.0, 3.0]},
    f"{sampler}/b": {"build": "literal", "value": [1.0, 2.0]},
    f"{sampler}/m": {"build": "literal", "value": [[1.0, 2.0], [3.0, 4.0]]},
    f"{sampler}/uneven": {"build": "columns", "of": [f"{sampler}/a", f"{sampler}/b"]},
    f"{sampler}/matrix": {"build": "columns", "of": [f"{sampler}/m", f"{sampler}/m"]},
}
cases.input_recipes = lambda: dict(recipes)
for name in ("nan", "float32", "uneven", "matrix"):
    args = {"call": [{"$input": name}]}
    reader = cases.Case(sampler, name, "rvs", "eval", True, args)
    try:
        driver.make_inputs([reader])
    except Exception as error:
        result["refused"][name] = [type(error).__name__, str(error)]
"""
    result = run_isolated(code, x64=True, timeout=600.0)
    outputs = result["outputs"]
    assert sorted(outputs) == [
        "standin.combine/default/ratio",
        "standin.copula/fit_copula/loglikelihood",
        "standin.copula/fit_copula/params.rho",
        "standin.copula/fit_marginals/loglikelihood.0",
        "standin.copula/fit_marginals/loglikelihood.1",
        "standin.copula/fit_marginals/params.marginals.0.0",
        "standin.copula/fit_marginals/params.marginals.0.1.s",
        "standin.copula/fit_marginals/params.marginals.1.0",
        "standin.copula/fit_marginals/params.marginals.1.1.s",
    ]
    # "mean" fits y, sum 6, shifted by 1: scale 7.  "scale" fits the residuals y / 7
    # of "mean", sum 6 / 7, unshifted.  The function divides the second by the first.
    assert outputs["standin.combine/default/ratio"] == pytest.approx(6.0 / 49.0)
    # rho is the mean of u, 0.5; the log-density sums rho times each row's sum.
    assert outputs["standin.copula/fit_copula/params.rho"] == pytest.approx(0.5)
    assert outputs["standin.copula/fit_copula/loglikelihood"] == pytest.approx(1.0)
    for index, (scale, column_sum) in enumerate(((2.0, 4.0), (4.0, 6.0))):
        stem = "standin.copula/fit_marginals"
        assert outputs[f"{stem}/params.marginals.{index}.0"] == "margin"
        assert outputs[f"{stem}/params.marginals.{index}.1.s"] == scale
        assert outputs[f"{stem}/loglikelihood.{index}"] == -column_sum / scale
    assert result["errors"] == {}
    item = "{'$fitted': 'mean', "
    gradient = "a gradient is not taken through a fitted object"
    assert result["refused"] == {
        "unknown field": [
            "ValueError",
            f"unknown fields ['$bogus'] in {item}'$bogus': 1}}",
        ],
        "attribute and method": [
            "ValueError",
            f"{item}'$attribute': 'params', '$method': 'residuals'}}: an attribute "
            "or a method, not both",
        ],
        "call without method": [
            "ValueError",
            f"{item}'$call': [{{'$input': 'y'}}]}}: '$call' and '$output' need "
            "'$method'",
        ],
        "gradient through a fitted object": [
            "ValueError",
            f"standin.copula/grad/fitted: {gradient}",
        ],
        "gradient through a fitted argument": [
            "ValueError",
            f"standin.combine/grad/deferred: {gradient}",
        ],
        "nan": [
            "ValueError",
            "standin.sampler/nan: 1 of the 4 draws of standin.sampler.rvs are not "
            "finite",
        ],
        "float32": [
            "TypeError",
            "standin.sampler/float32: the draws have dtype float32, not float64",
        ],
        "uneven": [
            "ValueError",
            "standin.sampler/uneven: the columns must be one-dimensional and of one "
            "length, not [(3,), (2,)]",
        ],
        "matrix": [
            "ValueError",
            "standin.sampler/matrix: the columns must be one-dimensional and of one "
            "length, not [(2, 2), (2, 2)]",
        ],
    }


def test_driver_records_library_behaviour_but_not_its_own_mistakes():
    """In a child: what a case returns, raises or warns is recorded as it is.

    The public function under the cases of ``stats.skew`` is replaced in the child
    by one that warns, raises, or returns a structure with every kind of leaf.  A
    warning is counted per case, an exception becomes the ``__error__`` output with
    its type name, the leaves keep their dtypes (a Python float takes the working
    precision, a float32 array stays float32 and is reported, by its output name, as
    outside the working precision), an empty mapping and ``None`` are stored as their
    ``repr``, and a mistake of the driver itself (an input that is not stored) is
    raised, not recorded.
    """
    code = """
import warnings

import jax.numpy as jnp
import numpy as np

import copulax.stats
from copulax.tests._snapshots import driver

inputs = {
    "stats.skew/normal": np.linspace(-1.0, 2.0, 8),
    "stats.skew/gamma": np.linspace(0.1, 3.0, 8),
}
case = ["normal/bias=True"]
original = copulax.stats.skew

def warns(*args, **kwargs):
    warnings.warn("a test warning", RuntimeWarning)
    warnings.warn("a test warning", RuntimeWarning)
    return original(*args, **kwargs)

def raises(*args, **kwargs):
    raise ValueError("a test error")

def structured(*args, **kwargs):
    return {
        "a": (1.5, jnp.ones(2, dtype=jnp.float32)),
        "b": {},
        "c": None,
        "d": "text",
        "e": True,
    }

result = {}
copulax.stats.skew = warns
report = driver.run_cases("stats.skew", "eval", inputs, case_ids=case)
result["warned"] = [report.warnings, sorted(report.outputs), report.errors]
copulax.stats.skew = raises
report = driver.run_cases("stats.skew", "eval", inputs, case_ids=case)
result["raised"] = [
    {key: str(value) for key, value in report.outputs.items()},
    report.errors,
]
copulax.stats.skew = structured
report = driver.run_cases("stats.skew", "eval", inputs, case_ids=case)
result["structured"] = [
    {key: str(value.dtype) for key, value in report.outputs.items()},
    report.reprs,
    report.off_precision,
]
copulax.stats.skew = original
try:
    driver.run_cases("stats.skew", "eval", {}, case_ids=case)
except KeyError as error:
    result["missing input"] = type(error).__name__
"""
    result = run_isolated(code, x64=True, timeout=600.0)
    case_id = "normal/bias=True"
    assert result["warned"] == [
        {case_id: [["RuntimeWarning", "a test warning", 2]]},
        [f"{case_id}/value"],
        {},
    ]
    assert result["raised"] == [
        {f"{case_id}/__error__": "ValueError"},
        {case_id: ["ValueError", "a test error"]},
    ]
    assert result["structured"] == [
        {
            f"{case_id}/a.0": "float64",
            f"{case_id}/a.1": "float32",
            f"{case_id}/b": "<U2",
            f"{case_id}/c": "<U4",
            f"{case_id}/d": "<U4",
            f"{case_id}/e": "bool",
        },
        {case_id: {"b": "{}", "c": "None"}},
        {case_id: {"a.1": "float32"}},
    ]
    assert result["missing input"] == "KeyError"


def test_rescaling_families_are_the_fourteen():
    """The two lists of families are disjoint and cover every univariate family."""
    location = set(cases.UNIVARIATE_LOCATION_FAMILIES)
    scale = set(cases.UNIVARIATE_SCALE_FAMILIES)
    assert not location & scale
    assert location | scale == set(cases.UNIVARIATE_FAMILIES)
    assert len(cases.UNIVARIATE_FAMILIES) == 14
    assert set(cases.UNIVARIATE_P2) == set(cases.UNIVARIATE_FAMILIES)
    for family in location:
        assert cases.affine_map(family) == (cases.SHIFT, cases.SCALE)
    for family in scale:
        assert cases.affine_map(family) == (0.0, cases.SCALE)
    with pytest.raises(KeyError):
        cases.affine_map("cauchy")
    with pytest.raises(KeyError):
        cases.rescale_params("cauchy", {})


@pytest.mark.parametrize("family", cases.UNIVARIATE_FAMILIES)
def test_second_parameter_set_is_the_image_of_the_first(family):
    """``logpdf(a + b*x; p1) + log(b) == logpdf(x; p0)`` on the 41 grid points.

    ``p0`` is the family's example parameters and ``p1 = rescale_params(p0)``, with
    ``(a, b) = affine_map(family)``; the points are the quantiles of ``p0`` at the
    grid probabilities, as the recording builds them.  The hand-picked third set
    has the same parameter names as the first.
    """
    import copulax.univariate

    assert jax.config.jax_enable_x64
    dist = getattr(copulax.univariate, family)
    p0 = {name: float(value) for name, value in dist.example_params().items()}
    assert set(cases.UNIVARIATE_P2[family]) == set(p0)
    p1 = cases.rescale_params(family, p0)
    assert set(p1) == set(p0)
    a, b = cases.affine_map(family)
    q = jnp.asarray(np.linspace(**cases.GRID_PROBABILITIES))
    x = dist.ppf(q, params={k: jnp.asarray(v) for k, v in p0.items()}, brent=True)
    x = np.asarray(x)
    assert x.dtype == np.float64
    assert np.all(np.isfinite(x)) and np.all(np.diff(x) > 0.0)
    lhs = np.asarray(
        dist.logpdf(
            jnp.asarray(a + b * x), params={k: jnp.asarray(v) for k, v in p1.items()}
        )
    ).ravel() + math.log(b)
    rhs = np.asarray(
        dist.logpdf(jnp.asarray(x), params={k: jnp.asarray(v) for k, v in p0.items()})
    ).ravel()
    assert np.all(np.isfinite(rhs))
    np.testing.assert_allclose(lhs, rhs, rtol=0.0, atol=1e-9)


def test_modules_that_must_not_compute_import_no_numerics():
    """``cases.py``, ``__init__.py`` and ``__main__.py`` import no numerical code.

    ``cases.py`` and the package's ``__init__`` import the standard library only.
    ``__main__.py`` imports the standard library and four modules of the test
    package: the isolated runner, the package (for ``DATA``), the case list and the
    store; never the driver, JAX or a numerical subpackage of the library.  None of
    them imports dynamically.  These are the modules' own import statements:
    importing any module of the package runs ``copulax/__init__.py``, which loads
    JAX, and what the process of ``__main__`` loads in all is checked against
    :data:`FORBIDDEN_IN_THE_PARENT` by
    ``test_objects_resolve_and_methods_are_public_callables``.
    """
    for module in (cases, snapshots_package):
        top_level, copulax_modules, called = _imports(module)
        assert top_level <= sys.stdlib_module_names, top_level
        assert not copulax_modules
        assert not called & {"__import__", "import_module"}

    command = sys.modules["copulax.tests._snapshots.__main__"]
    top_level, copulax_modules, called = _imports(command)
    assert top_level - {"copulax"} <= sys.stdlib_module_names, top_level
    allowed = {
        "copulax.tests._isolated",
        "copulax.tests._isolated.run_isolated",
        "copulax.tests._snapshots",
        "copulax.tests._snapshots.DATA",
        "copulax.tests._snapshots.cases",
        "copulax.tests._snapshots.cases.Case",
        "copulax.tests._snapshots.store",
    }
    store_names = {
        name
        for name in copulax_modules
        if name.startswith("copulax.tests._snapshots.store.")
    }
    assert copulax_modules - store_names <= allowed, copulax_modules
    assert not any("driver" in name for name in copulax_modules)
    assert not called & {"__import__", "import_module"}


def test_data_folder_and_its_line_endings():
    """``DATA`` is the package's ``data`` folder, whose archives and manifest no
    checkout rewrites.

    The lines of ``data/.gitattributes`` are compared, not its bytes: the file
    matches neither of its own two rules, so a checkout may give it other line
    endings.
    """
    assert Path(cases.__file__).resolve().parent / "data" == DATA
    lines = (DATA / ".gitattributes").read_text(encoding="utf-8").splitlines()
    assert lines == ["*.npz binary", "manifest.json text eol=lf"]


def test_source_archive_ships_the_line_endings_file():
    """``MANIFEST.in`` names ``data/.gitattributes``, which the test above reads.

    The suite is also run from the unpacked source archive, which holds only what
    ``MANIFEST.in`` names; ``MANIFEST.in`` ships itself, so this test runs there too.
    """
    shipped = (DATA / ".gitattributes").relative_to(REPO_ROOT).as_posix()
    lines = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
    assert f"include {shipped}" in lines


# ---------------------------------------------------------------------------
# The command's rules, without a child
# ---------------------------------------------------------------------------


def test_comparison_mode_and_its_line():
    """``auto`` is exact only when the six deciding fields match the recording."""
    assert comparison_mode(FINGERPRINT, FINGERPRINT, "auto") == (
        "exact",
        "mode: exact (auto: same environment as the recording)",
    )
    moved = dataclasses.replace(FINGERPRINT, release="24.6.0", cpus="3")
    recorded = dataclasses.replace(FINGERPRINT, release="25.5.0", cpus="18")
    assert comparison_mode(recorded, moved, "auto") == (
        "close",
        "mode: close (auto: release 25.5.0 -> 24.6.0, cpus 18 -> 3)",
    )
    for field in ("system", "machine", "release", "cpus", "jax", "jaxlib"):
        changed = dataclasses.replace(FINGERPRINT, **{field: "other"})
        assert comparison_mode(FINGERPRINT, changed, "auto")[0] == "close", field
    other_python = dataclasses.replace(FINGERPRINT, python="3.10.0", numpy="1.26.0")
    assert comparison_mode(FINGERPRINT, other_python, "auto")[0] == "exact"
    assert comparison_mode(recorded, moved, "exact") == (
        "exact",
        "mode: exact (requested)",
    )
    assert comparison_mode(FINGERPRINT, FINGERPRINT, "close") == (
        "close",
        "mode: close (requested)",
    )
    with pytest.raises(ValueError):
        comparison_mode(FINGERPRINT, FINGERPRINT, "loose")


def test_partial_recording_refusal():
    """Refused only when another environment's outputs would stay in the store."""
    other = dataclasses.replace(FINGERPRINT, cpus="18")
    assert partial_recording_refusal(None, FINGERPRINT, 0) is None
    assert partial_recording_refusal(FINGERPRINT, FINGERPRINT, 120) is None
    assert partial_recording_refusal(other, FINGERPRINT, 0) is None
    reason = partial_recording_refusal(other, FINGERPRINT, 120)
    assert reason is not None
    assert "cpus 18 -> 4" in reason and "120 stored outputs" in reason
    python_only = dataclasses.replace(FINGERPRINT, python="3.11.9")
    assert partial_recording_refusal(python_only, FINGERPRINT, 120) is None


def test_input_replacement_refusal():
    """A built input with the name of a stored one is refused, each such name listed."""
    assert input_replacement_refusal({}, {}) is None
    assert input_replacement_refusal(["o/a", "o/b"], []) is None
    assert input_replacement_refusal(["o/a"], ["o/b", "p/a"]) is None
    assert input_replacement_refusal(["o/a", "o/b", "p/c"], ["p/c", "o/d", "o/b"]) == (
        "2 inputs that are stored were built again: o/b, p/c; a stored input is "
        "replaced only by --regenerate-inputs"
    )


def test_summary_refusals_in_both_directions():
    """Exceptions and dtypes are held to the two tables, in both directions."""
    ids = ["a", "b", "c", "d"]
    summary = {
        "errors": {
            "a": {"type": "ValueError", "message": "bad\nvalue"},
            "c": {"type": "TypeError", "message": "wrong"},
        },
        "off_precision": {"b": {"value": "float32"}, "d": {"grad.mu": "float16"}},
    }
    errors = {
        ("float64", "o", "c"): "ValueError",
        ("float64", "o", "d"): "KeyError",
        ("float32", "o", "a"): "ValueError",
        ("float64", "other", "a"): "ValueError",
    }
    dtypes = {
        ("float64", "o", "c"): "float32",
        ("float64", "o", "d"): "float32",
    }
    refusals = summary_refusals("float64", "o", ids, summary, errors, dtypes)
    assert refusals == [
        "float64/o/a: raised ValueError, which EXPECTED_ERRORS does not list: bad "
        "value",
        "float64/o/b: outputs outside the working precision, which EXPECTED_DTYPES "
        "does not list: value: float32",
        "float64/o/c: raised TypeError where ValueError is listed: wrong",
        "float64/o/c: listed with float32 outputs, but has no output outside the "
        "working precision",
        "float64/o/d: listed to raise KeyError, but did not raise",
        "float64/o/d: outputs outside the working precision are not float32 as "
        "listed: grad.mu: float16",
    ]
    matching = {
        "errors": {"a": {"type": "ValueError", "message": "x"}},
        "off_precision": {"b": {"value": "float32", "grad.mu": "float32"}},
    }
    assert (
        summary_refusals(
            "float64",
            "o",
            ids,
            matching,
            {("float64", "o", "a"): "ValueError"},
            {("float64", "o", "b"): "float32"},
        )
        == []
    )


def test_nothing_compared_refusal():
    """A check whose every selected case is skipped compares nothing and is refused.

    Refused only when cases are selected and none is compared; the reason names the
    mode with the reason for it and the way these cases are compared.
    """
    line = "mode: close (auto: jax 0.10.2 -> 0.11.0)"
    assert nothing_compared_refusal(0, 0, line) is None
    assert nothing_compared_refusal(5, 2, line) is None
    assert nothing_compared_refusal(5, 5, "mode: exact (requested)") is None
    assert nothing_compared_refusal(5, 0, line) == (
        "the check compares nothing: all 5 selected cases are non-portable, and "
        "close mode compares none of them (mode: close (auto: jax 0.10.2 -> 0.11.0)); "
        "non-portable cases are compared with --mode exact in the environment that "
        "recorded them"
    )
    assert nothing_compared_refusal(1, 0, line) == (
        "the check compares nothing: the one selected case is non-portable, and "
        "close mode does not compare it (mode: close (auto: jax 0.10.2 -> 0.11.0)); "
        "non-portable cases are compared with --mode exact in the environment that "
        "recorded them"
    )


def test_check_that_compares_nothing_exits_with_2(tmp_path, capsys):
    """End to end, without a child: a close check of non-portable cases only.

    The store holds the outputs of one non-portable case of the evaluation tier,
    written by hand.  ``check`` refuses before any child starts, the command line
    answers with exit code 2, and the root is left as it was.
    """
    root = tmp_path / "store"
    case = next(
        case
        for case in cases.all_cases()
        if case.obj == "univariate.uniform" and case.case_id == "rvs/p0"
    )
    assert case.portable is False
    write_outputs(root, "float64", case.obj, {f"{case.case_id}/value": np.zeros(16)})
    write_manifest(root, current_fingerprint(), _flags())
    before = _files(root)
    capsys.readouterr()
    base = ["--precision", "float64", "--tier", "eval", "--root", str(root)]
    only = ["--only", f"{case.obj}/{case.case_id}"]
    assert main(["check", *base, *only, "--mode", "close"]) == 2
    errors = capsys.readouterr().err
    assert "the check compares nothing: the one selected case is non-portable" in errors
    assert "(mode: close (requested))" in errors
    assert "--mode exact in the environment that recorded them" in errors
    assert _files(root) == before


def test_prune_plan():
    """Stale keys are those whose case is gone; an object with none left goes."""
    stored = {
        ("float64", "o"): ["keep/value", "gone/0", "gone/1"],
        ("float32", "o"): ["keep/value"],
        ("float64", "old"): ["x/value", "y/a/value"],
    }
    known = {"o/keep", "other/x"}
    assert prune_plan(stored, known) == PrunePlan(
        stale={
            ("float64", "o"): ("gone/0", "gone/1"),
            ("float64", "old"): ("x/value", "y/a/value"),
        },
        removed=(("float64", "old"),),
    )
    assert prune_plan({("float64", "o"): ["keep/value"]}, known) == PrunePlan({}, ())


def test_last_line_forms():
    """The three forms of the last line of ``check``.

    The count of differences is not a count of outputs: a selected case that was
    never recorded is one difference, so the line says "differences".
    """
    assert (
        last_line(mode="exact", n_cases=3, n_outputs=7, n_skipped=0, n_differences=0)
        == "checked 3 cases, 7 outputs: identical (exact mode)"
    )
    assert (
        last_line(mode="close", n_cases=3, n_outputs=7, n_skipped=2, n_differences=0)
        == "checked 3 cases, 7 outputs: within tolerance (close mode); skipped 2 "
        "non-portable cases"
    )
    for mode in ("exact", "close"):
        assert (
            last_line(mode=mode, n_cases=3, n_outputs=7, n_skipped=2, n_differences=4)
            == "checked 3 cases: 4 differences"
        )
        assert (
            last_line(mode=mode, n_cases=3, n_outputs=7, n_skipped=2, n_differences=1)
            == "checked 3 cases: 1 difference"
        )


def test_format_difference_forms():
    """Each kind of difference has one line, without a count or deviation it lacks."""
    inf = math.inf
    key = "float64/stats.skew/gamma/bias=False/value"
    assert format_difference(Difference(key, "value", 2, 1.5e-16, 3e-17)) == (
        f"{key}: value, 2 differing, largest absolute deviation 1.5e-16, largest "
        "relative deviation 3e-17"
    )
    assert format_difference(Difference(key, "value", 1, inf, inf)) == (
        f"{key}: value, 1 differing, largest absolute deviation inf, largest "
        "relative deviation inf"
    )
    # Found by verify_store, from the hashes alone: no count and no deviation.
    assert format_difference(Difference(key, "value", -1, inf, inf)) == (
        f"{key}: value, its hash differs from the manifest's"
    )
    for kind in ("missing", "unexpected", "dtype", "shape"):
        assert format_difference(Difference(key, kind, 0, inf, inf)) == f"{key}: {kind}"


def test_a_child_out_of_time_is_reported_with_what_it_printed(monkeypatch):
    """The failure of a child that ran out of time holds the limit and its output.

    ``subprocess.TimeoutExpired`` carries the output read until then: on POSIX bytes,
    whatever the text mode of the run, or ``None`` for a stream that gave nothing; on
    Windows text, where ``subprocess.run`` collects it after it has killed the child,
    in the text mode of the run, the empty string for a stream that gave nothing.
    Bytes, text and ``None`` are all read.
    """

    def out_of_time(stdout, stderr):
        def run(code, *, x64, timeout):
            raise subprocess.TimeoutExpired(
                ["python"], timeout, output=stdout, stderr=stderr
            )

        return run

    limit = (
        f"the child of stats.skew ran out of time after {command.CHILD_TIMEOUT:.0f} s"
    )
    monkeypatch.setattr(command, "run_isolated", out_of_time(None, b"a warning\n"))
    outcome = command._run_child("stats.skew", {"task": "run"}, True)
    assert outcome.summary is None
    assert outcome.failure == f"{limit}, having printed:\nstderr:\na warning"
    monkeypatch.setattr(
        command, "run_isolated", out_of_time(b"partial \xff", b"late warning")
    )
    outcome = command._run_child("stats.skew", {"task": "run"}, True)
    assert outcome.failure == (
        f"{limit}, having printed:\nstdout:\npartial \ufffd\nstderr:\nlate warning"
    )
    monkeypatch.setattr(command, "run_isolated", out_of_time(None, b" \n"))
    outcome = command._run_child("stats.skew", {"task": "run"}, True)
    assert outcome.failure == f"{limit}; it printed nothing"
    # The text of a Windows run.
    monkeypatch.setattr(
        command, "run_isolated", out_of_time("partial\n", "late warning\n")
    )
    outcome = command._run_child("stats.skew", {"task": "run"}, True)
    assert outcome.failure == (
        f"{limit}, having printed:\nstdout:\npartial\nstderr:\nlate warning"
    )
    monkeypatch.setattr(command, "run_isolated", out_of_time(" \n", ""))
    outcome = command._run_child("stats.skew", {"task": "run"}, True)
    assert outcome.failure == f"{limit}; it printed nothing"


def test_select_cases():
    """``--only`` is matched against ``"<obj>/<case_id>"`` within the tier."""
    every = cases.all_cases()
    skew = select_cases(every, tier="eval", only=SKEW)
    assert [case.case_id for case in skew] == [
        "normal/bias=True",
        "normal/bias=False",
        "gamma/bias=True",
        "gamma/bias=False",
    ]
    fit = select_cases(every, tier="fit", only=None)
    assert fit and fit == [case for case in every if case.tier == "fit"]
    assert select_cases(every, tier="all", only=None) == list(every)
    assert select_cases(every, tier="eval", only="kurtosis/gamma/fisher=False") == [
        case
        for case in every
        if case.obj == "stats.kurtosis" and case.case_id.startswith("gamma/fisher=F")
    ]


def test_nothing_selected_and_bad_arguments_exit_with_2(tmp_path, capsys):
    """No case matched, inputs regenerated for part of the cases, a bad argument."""
    root = tmp_path / "store"
    base = ["--precision", "float64", "--tier", "eval", "--root", str(root)]
    assert main(["record", *base, "--only", "no such case"]) == 2
    assert main(["check", *base, "--only", "no such case"]) == 2
    assert main(["record", *base, "--only", SKEW, "--regenerate-inputs"]) == 2
    assert main(["check", "--precision", "float16", "--tier", "eval"]) == 2
    assert main(["record", *base, "--jobs", "0"]) == 2
    errors = capsys.readouterr().err
    assert errors.count("nothing selected") == 2
    assert "--regenerate-inputs is refused with --only" in errors
    assert "argument --jobs: must be a positive integer, not '0'" in errors
    assert not root.exists()


# ---------------------------------------------------------------------------
# The command end to end, on the two objects of copulax.stats
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def recorded(tmp_path_factory) -> Path:
    """A store holding the float64 outputs of the cases of ``copulax.stats``."""
    root = tmp_path_factory.mktemp("snapshots") / "store"
    record(precision="float64", tier="eval", root=root, only=CHEAP, jobs=1)
    return root


def test_recording_holds_every_selected_case(recorded):
    """The recording holds both objects, their inputs and a sound manifest."""
    assert verify_store(recorded) == []
    selected = select_cases(cases.all_cases(), tier="eval", only=CHEAP)
    for obj in ("stats.kurtosis", "stats.skew"):
        outputs = read_outputs(recorded, "float64", obj)
        expected = {case.case_id for case in selected if case.obj == obj}
        assert {case_of(key) for key in outputs} == expected
        for key, array in outputs.items():
            assert key.endswith("/value")
            assert array.dtype == np.float64 and array.shape == ()
            assert np.isfinite(array)
    assert sorted(read_inputs(recorded)) == [
        "stats.kurtosis/gamma",
        "stats.kurtosis/normal",
        "stats.skew/gamma",
        "stats.skew/normal",
    ]
    manifest = read_manifest(recorded)
    assert manifest["fingerprint"] == dataclasses.asdict(current_fingerprint())


def test_record_then_check_is_identical(recorded, tmp_path, capsys):
    """``check`` of a fresh recording exits with 0 and the exact-mode last line."""
    root = _copy(recorded, tmp_path)
    capsys.readouterr()
    base = ["--precision", "float64", "--tier", "eval", "--root", str(root)]
    assert main(["check", *base, "--only", CHEAP]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[-2] == "mode: exact (auto: same environment as the recording)"
    assert lines[-1] == "checked 12 cases, 12 outputs: identical (exact mode)"
    assert lines[0].startswith("stats.kurtosis: 8 cases, 8 outputs, ")
    assert lines[1].startswith("stats.skew: 4 cases, 4 outputs, ")


def test_second_recording_changes_no_byte(recorded, tmp_path):
    """Recording the same cases again leaves every file byte for byte as it was."""
    root = _copy(recorded, tmp_path)
    before = _contents(root)
    record(precision="float64", tier="eval", root=root, only=CHEAP, jobs=1)
    assert _contents(root) == before


def test_relative_root_names_one_store_in_the_parent_and_its_children(
    tmp_path, monkeypatch
):
    """A recording through a relative root, then ``check`` through it: no difference.

    The working folder is not the repository root, where the children start, so the
    relative root names another folder there unless the parent resolves it first.
    """
    monkeypatch.chdir(tmp_path)
    record(precision="float64", tier="eval", root=RELATIVE_ROOT, only=SKEW, jobs=1)
    assert verify_store(tmp_path / RELATIVE_ROOT) == []
    assert check(precision="float64", tier="eval", root=RELATIVE_ROOT, only=SKEW) == []


def test_relative_root_builds_the_missing_input_only(
    recorded, tmp_path, monkeypatch, capsys
):
    """Through a relative root, the missing input is built and the stored one kept.

    ``stats.skew/gamma`` is removed from a copy of the store, and the stored
    ``stats.skew/normal`` moved by one ulp, as an input frozen before a change of
    the library differs from what the library builds now.  A recording through the
    relative root builds exactly the missing input, the same as the first time, and
    leaves the bytes of the stored one as they were.
    """
    root = tmp_path / RELATIVE_ROOT
    shutil.copytree(recorded, root)
    inputs = read_inputs(root)
    frozen = np.nextafter(inputs["stats.skew/normal"], np.inf)
    inputs["stats.skew/normal"] = frozen
    del inputs["stats.skew/gamma"]
    write_inputs(root, inputs)
    write_manifest(root, current_fingerprint(), _flags())
    monkeypatch.chdir(tmp_path)
    capsys.readouterr()
    record(precision="float64", tier="eval", root=RELATIVE_ROOT, only=SKEW, jobs=1)
    built = [line for line in capsys.readouterr().out.splitlines() if "built" in line]
    assert len(built) == 1, built
    assert built[0].startswith("stats.skew: built 1 inputs, "), built
    stored = read_inputs(root)
    first = read_inputs(recorded)
    assert sorted(stored) == sorted(first)
    for name, expected in (
        ("stats.skew/normal", frozen),
        ("stats.skew/gamma", first["stats.skew/gamma"]),
    ):
        array = stored[name]
        assert (array.dtype, array.shape) == (expected.dtype, expected.shape), name
        assert array.tobytes() == expected.tobytes(), name
    assert verify_store(root) == []


def test_one_ulp_gives_exactly_one_difference(recorded, tmp_path):
    """A stored value moved by one ulp is the one difference ``check`` reports."""
    root = _copy(recorded, tmp_path)
    outputs = read_outputs(root, "float64", "stats.skew")
    key = "gamma/bias=False/value"
    outputs[key] = np.nextafter(outputs[key], np.inf)
    write_outputs(root, "float64", "stats.skew", outputs)
    write_manifest(root, current_fingerprint(), _flags())
    differences = check(precision="float64", tier="eval", root=root, only=SKEW)
    assert len(differences) == 1
    (difference,) = differences
    assert difference.key == f"float64/stats.skew/{key}"
    assert difference.kind == "value"
    assert difference.n_differing == 1


def test_refused_recording_leaves_the_root_untouched(
    recorded, tmp_path, monkeypatch, capsys
):
    """A listed error that does not occur refuses the recording; no file changes.

    The reason is in the message of the exception, which ``main`` prints to standard
    error: it is printed once, and not on standard output as well.
    """
    root = _copy(recorded, tmp_path)
    before = _files(root)
    monkeypatch.setattr(
        cases,
        "EXPECTED_ERRORS",
        {("float64", "stats.skew", "normal/bias=True"): "ValueError"},
    )
    base = ["--precision", "float64", "--tier", "eval", "--root", str(root)]
    assert main(["record", *base, "--only", SKEW]) == 2
    captured = capsys.readouterr()
    refusal = (
        "refused: float64/stats.skew/normal/bias=True: listed to raise ValueError, "
        "but did not raise"
    )
    assert refusal in captured.err.splitlines()
    assert refusal not in captured.out
    assert "the recording was refused for 1 reasons" in captured.err
    assert _files(root) == before


def test_refusal_holds_the_object_and_output_of_a_failed_child(
    recorded, tmp_path, monkeypatch
):
    """A run child that fails refuses the recording, its output in the exception.

    The parent's case list gains a case of ``stats.skew`` that the child's case list
    does not have, so the child raises.  The exception alone tells a caller of
    ``record`` which object failed and what its child printed; no file changes.
    """
    root = _copy(recorded, tmp_path)
    before = _files(root)
    every = cases.all_cases()
    template = next(case for case in every if case.obj == "stats.skew")
    unknown = dataclasses.replace(template, case_id="normal/unknown-to-the-child")
    monkeypatch.setattr(cases, "all_cases", lambda: (*every, unknown))
    with pytest.raises(SnapshotError) as refused:
        record(precision="float64", tier="eval", root=root, only=SKEW, jobs=1)
    message = str(refused.value)
    assert message.startswith("the recording was refused for 1 reasons")
    assert "\nrefused: the child of stats.skew failed:\n" in message
    assert "no such case in tier 'eval': ['normal/unknown-to-the-child']" in message
    assert _files(root) == before


def test_check_never_writes_under_the_root(recorded, tmp_path):
    """``check`` leaves every file and folder under the root as it was."""
    root = _copy(recorded, tmp_path)
    before = _files(root)
    folders = sorted(path for path in root.rglob("*") if path.is_dir())
    assert check(precision="float64", tier="eval", root=root, only=SKEW) == []
    assert _files(root) == before
    assert sorted(path for path in root.rglob("*") if path.is_dir()) == folders


def test_timings_file_holds_the_seconds_of_every_case(recorded, tmp_path):
    """``timings`` writes each child's seconds, peak memory and case seconds.

    The peak is positive where the platform reports one and -1 where it does not.
    """
    root = _copy(recorded, tmp_path)
    timings = tmp_path / "measured" / "timings.json"
    check(precision="float64", tier="eval", root=root, only=SKEW, timings=timings)
    content = json.loads(timings.read_text(encoding="utf-8"))
    assert (content["command"], content["precision"], content["jobs"]) == (
        "check",
        "float64",
        1,
    )
    assert content["inputs"] == {}
    assert list(content["run"]) == ["stats.skew"]
    run = content["run"]["stats.skew"]
    assert sorted(run["case_seconds"]) == sorted(
        case.case_id for case in cases.all_cases() if case.obj == "stats.skew"
    )
    assert all(seconds > 0.0 for seconds in run["case_seconds"].values())
    assert run["child_seconds"] >= sum(run["case_seconds"].values())
    assert run["configuration_seconds"] == {}
    assert run["failed"] is False
    # The driver reports -1 where ``resource`` cannot be imported (Windows) and the
    # child's peak, a positive number of bytes, everywhere else; the same import
    # decides here.
    try:
        import resource  # noqa: F401
    except ImportError:
        assert run["peak_bytes"] == -1
    else:
        assert run["peak_bytes"] > 0
    assert content["wall_seconds"] >= run["child_seconds"]
    with pytest.raises(SnapshotError, match="must lie outside"):
        check(
            precision="float64",
            tier="eval",
            root=root,
            only=SKEW,
            timings=root / "timings.json",
        )


def test_two_jobs_give_the_same_files_as_one(recorded, tmp_path, capsys):
    """Two children at a time give the same files, and the lines in object order."""
    root = tmp_path / "store"
    capsys.readouterr()
    record(precision="float64", tier="eval", root=root, only=CHEAP, jobs=2)
    assert _contents(root) == _contents(recorded)
    lines = [
        line
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("stats.")
    ]
    assert [line.split(":")[0] for line in lines] == [
        "stats.kurtosis",
        "stats.skew",
        "stats.kurtosis",
        "stats.skew",
    ]


def test_float32_recording_gives_float32_outputs(recorded, tmp_path):
    """A float32 recording merges beside float64 and holds float32 outputs."""
    root = _copy(recorded, tmp_path)
    record(precision="float32", tier="eval", root=root, only=SKEW, jobs=1)
    outputs = read_outputs(root, "float32", "stats.skew")
    assert len(outputs) == 4
    for array in outputs.values():
        assert array.dtype == np.float32
    assert verify_store(root) == []
    entries = read_manifest(root)["entries"]
    assert "float32/stats.skew/normal/bias=True/value" in entries
    assert "float64/stats.kurtosis/normal/fisher=True/bias=True/value" in entries
    assert check(precision="float32", tier="eval", root=root, only=SKEW) == []


def test_partial_recording_in_another_environment_is_refused(
    recorded, tmp_path, capsys
):
    """A store recorded elsewhere refuses a partial recording, before any child."""
    root = _copy(recorded, tmp_path)
    elsewhere = dataclasses.replace(current_fingerprint(), release="0.0.0-elsewhere")
    write_manifest(root, elsewhere, _flags())
    before = _files(root)
    base = ["--precision", "float32", "--tier", "eval", "--root", str(root)]
    assert main(["record", *base, "--only", SKEW]) == 2
    errors = capsys.readouterr().err
    assert "recorded in another environment" in errors
    assert "release 0.0.0-elsewhere -> " in errors
    assert _files(root) == before


def test_check_refuses_a_store_that_is_not_sound(recorded, tmp_path, capsys):
    """A stored file that no longer matches the manifest stops ``check``."""
    root = _copy(recorded, tmp_path)
    outputs = read_outputs(root, "float64", "stats.skew")
    outputs["normal/bias=True/value"] = np.float64(0.0)
    write_outputs(root, "float64", "stats.skew", outputs)
    base = ["--precision", "float64", "--tier", "eval", "--root", str(root)]
    assert main(["check", *base, "--only", SKEW]) == 2
    assert "is not sound" in capsys.readouterr().err


def test_a_truncated_archive_is_a_store_that_is_not_sound(recorded, tmp_path, capsys):
    """Both commands answer an archive cut in half with 2, not a traceback.

    Reading the first half of an archive raises :class:`zipfile.BadZipFile`, which
    is neither of the store's own refusals (``ValueError`` and ``TypeError``); a
    refusal of the store is exit code 2, while an exception that ``main`` does not
    catch ends the process with 1, the code of differences.  ``record`` reads the
    stored archives through the manifest's check when the store has one, and by
    itself when it has none.  The archive cut is one of a copy of the module's own
    recording, never of the committed store.
    """
    root = _copy(recorded, tmp_path)
    path = root / "float64" / "stats.skew.npz"
    content = path.read_bytes()
    path.write_bytes(content[: len(content) // 2])
    base = ["--precision", "float64", "--tier", "eval", "--root", str(root)]
    for command_name in ("check", "record"):
        before = _files(root)
        assert main([command_name, *base, "--only", SKEW]) == 2
        assert "is not sound: " in capsys.readouterr().err
        assert _files(root) == before
    (root / "manifest.json").unlink()
    before = _files(root)
    assert main(["record", *base, "--only", SKEW]) == 2
    assert "is not sound: " in capsys.readouterr().err
    assert _files(root) == before


def test_a_stored_array_of_an_unsupported_dtype_is_a_store_that_is_not_sound(
    recorded, tmp_path, capsys
):
    """Both commands answer a complex array in a stored file with 2, not a traceback.

    The readers refuse the dtype with :class:`TypeError`, and a refusal of the store
    is exit code 2; code 1 is the code of differences.  ``record`` reads the stored
    arrays through the manifest's check when the store has one, and by itself when it
    has none.
    """
    root = _copy(recorded, tmp_path)
    path = root / "float64" / "stats.skew.npz"
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    name = "normal/bias=True/value"
    arrays[name] = arrays[name].astype(np.complex128)
    np.savez(path, **arrays)
    base = ["--precision", "float64", "--tier", "eval", "--root", str(root)]
    for command_name in ("check", "record"):
        before = _files(root)
        assert main([command_name, *base, "--only", SKEW]) == 2
        errors = capsys.readouterr().err
        assert "is not sound: " in errors
        assert "arrays of dtype complex128 are not supported" in errors
        assert _files(root) == before
    (root / "manifest.json").unlink()
    before = _files(root)
    assert main(["record", *base, "--only", SKEW]) == 2
    errors = capsys.readouterr().err
    assert "is not sound: " in errors
    assert "arrays of dtype complex128 are not supported" in errors
    assert _files(root) == before


def test_check_refuses_portable_flags_that_differ(recorded, tmp_path, capsys):
    """A manifest whose portable flags differ from the case list stops ``check``."""
    root = _copy(recorded, tmp_path)
    flags = _flags()
    flags["stats.skew/normal/bias=True"] = False
    write_manifest(root, current_fingerprint(), flags)
    base = ["--precision", "float64", "--tier", "eval", "--root", str(root)]
    assert main(["check", *base, "--only", SKEW]) == 2
    assert "float64/stats.skew/normal/bias=True/value" in capsys.readouterr().err


def test_case_without_stored_inputs_is_unexpected(recorded, tmp_path, capsys):
    """A selected case that was never recorded is one ``unexpected`` difference."""
    root = _copy(recorded, tmp_path)
    inputs = read_inputs(root)
    write_inputs(
        root, {name: a for name, a in inputs.items() if name.startswith("stats.skew/")}
    )
    remove_outputs(root, "float64", "stats.kurtosis")
    write_manifest(root, current_fingerprint(), _flags())
    capsys.readouterr()
    differences = check(precision="float64", tier="eval", root=root, only=CHEAP)
    kurtosis = [
        case.case_id for case in cases.all_cases() if case.obj == "stats.kurtosis"
    ]
    assert differences == sorted(
        (
            Difference(
                f"float64/stats.kurtosis/{case_id}/*",
                "unexpected",
                0,
                math.inf,
                math.inf,
            )
            for case_id in kurtosis
        ),
        key=lambda difference: difference.key,
    )
    assert capsys.readouterr().out.splitlines()[-1] == "checked 12 cases: 8 differences"


def _stats_cases_without(case_id: str) -> tuple[cases.Case, ...]:
    """Return the cases of ``copulax.stats`` without one case of ``stats.skew``."""
    return tuple(
        case
        for case in cases.all_cases()
        if case.obj.startswith(CHEAP)
        and not (case.obj == "stats.skew" and case.case_id == case_id)
    )


def test_check_reports_a_stored_case_that_is_gone_as_missing(
    recorded, tmp_path, monkeypatch
):
    """Without ``--only``, a stored case the case list no longer has is missing."""
    root = _copy(recorded, tmp_path)
    remaining = _stats_cases_without("gamma/bias=False")
    monkeypatch.setattr(cases, "all_cases", lambda: remaining)
    differences = check(precision="float64", tier="eval", root=root)
    assert differences == [
        Difference(
            "float64/stats.skew/gamma/bias=False/value",
            "missing",
            0,
            math.inf,
            math.inf,
        )
    ]


def test_recording_prunes_a_case_that_is_gone(recorded, tmp_path, monkeypatch, capsys):
    """A recording removes the stored outputs of a case the case list dropped."""
    root = _copy(recorded, tmp_path)
    remaining = _stats_cases_without("gamma/bias=False")
    monkeypatch.setattr(cases, "all_cases", lambda: remaining)
    capsys.readouterr()
    record(precision="float64", tier="eval", root=root, jobs=1)
    lines = capsys.readouterr().out.splitlines()
    assert (
        "removed float64/stats.skew/gamma/bias=False/value: its case is gone" in lines
    )
    assert "gamma/bias=False/value" not in read_outputs(root, "float64", "stats.skew")
    assert verify_store(root) == []
    entries = read_manifest(root)["entries"]
    assert "float64/stats.skew/gamma/bias=False/value" not in entries
    assert "float64/stats.skew/gamma/bias=True/value" in entries


def test_record_refuses_a_stored_input_built_again(recorded, tmp_path, monkeypatch):
    """A built input with the name of a stored one refuses the recording.

    No case of the case list makes a child build an input that is stored, so the
    parent is made to ask for the inputs of ``stats.skew`` and a stand-in child
    builds its stored inputs again.  The recording is refused before any case runs,
    and no file changes.
    """
    root = _copy(recorded, tmp_path)
    before = _files(root)
    stored = read_inputs(root)
    names = sorted(name for name in stored if name.startswith("stats.skew/"))
    tasks = []

    def build_stored_inputs(obj, request, x64):
        """Build the stored inputs of ``stats.skew`` again, as a child would."""
        tasks.append(request["task"])
        built = {name: stored[name] for name in names}
        write_inputs(Path(request["output_root"]), built)
        summary = {"built": names, "peak_bytes": -1, "warnings": []}
        return command._ChildOutcome(obj, 0.0, summary, None)

    monkeypatch.setattr(command, "_missing_groups", lambda *_: ["stand-in"])
    monkeypatch.setattr(command, "_run_child", build_stored_inputs)
    with pytest.raises(SnapshotError) as refused:
        record(precision="float64", tier="eval", root=root, only=SKEW, jobs=1)
    assert len(names) == 2
    assert str(refused.value) == (
        "the recording was refused: 2 inputs that are stored were built again: "
        + ", ".join(names)
        + "; a stored input is replaced only by --regenerate-inputs; nothing under "
        f"{root.resolve()} changed"
    )
    assert tasks == ["inputs"]
    assert _files(root) == before


def test_diff_lists_what_changed_between_two_manifests(recorded, tmp_path, capsys):
    """``diff`` reads roots or manifest files and exits with 1 when something changed.

    A moved value, a changed flag and a changed NumPy version each give their line;
    two equal manifests give none and exit with 0; a manifest that cannot be read
    exits with 2 and is named on standard error.
    """
    old = _copy(recorded, tmp_path)
    new = tmp_path / "new"
    shutil.copytree(old, new)
    capsys.readouterr()
    assert main(["diff", str(old), str(new)]) == 0
    assert capsys.readouterr().out == ""

    outputs = read_outputs(new, "float64", "stats.skew")
    moved = "gamma/bias=False/value"
    outputs[moved] = np.nextafter(outputs[moved], np.inf)
    write_outputs(new, "float64", "stats.skew", outputs)
    flags = _flags()
    flags["stats.skew/normal/bias=True"] = not flags["stats.skew/normal/bias=True"]
    recorded_fingerprint = Fingerprint(**read_manifest(old)["fingerprint"])
    write_manifest(new, dataclasses.replace(recorded_fingerprint, numpy="0.0.0"), flags)
    elsewhere = tmp_path / "recorded elsewhere.json"
    shutil.copyfile(new / "manifest.json", elsewhere)
    for target in (new, elsewhere):
        assert main(["diff", str(old / "manifest.json"), str(target)]) == 1
        assert capsys.readouterr().out.splitlines() == [
            f"fingerprint numpy: {recorded_fingerprint.numpy} -> 0.0.0",
            f"changed float64/stats.skew/{moved}",
            "portable float64/stats.skew/normal/bias=True/value",
        ]

    missing = tmp_path / "missing.json"
    assert main(["diff", str(old), str(missing)]) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith(f"cannot read the manifest {missing}: ")
    assert captured.out == ""


def test_auto_exact_check_names_a_python_or_numpy_change(recorded, tmp_path, capsys):
    """A difference found in exact mode chosen by auto names the versions that differ.

    The Python and NumPy versions do not decide the mode, so a store recorded on
    this machine under other versions of them is checked in exact mode; a stored
    value moved by one ulp then makes ``check`` name both versions.
    """
    root = _copy(recorded, tmp_path)
    outputs = read_outputs(root, "float64", "stats.skew")
    moved = "gamma/bias=False/value"
    outputs[moved] = np.nextafter(outputs[moved], np.inf)
    write_outputs(root, "float64", "stats.skew", outputs)
    current = current_fingerprint()
    other_versions = dataclasses.replace(current, python="3.0.0", numpy="1.0.0")
    write_manifest(root, other_versions, _flags())
    capsys.readouterr()
    base = ["--precision", "float64", "--tier", "eval", "--root", str(root)]
    assert main(["check", *base, "--only", SKEW]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[-5].startswith(f"float64/stats.skew/{moved}: value, 1 differing, ")
    assert lines[-4:] == [
        f"the environment differs from the recording: python 3.0.0 -> {current.python}",
        f"the environment differs from the recording: numpy 1.0.0 -> {current.numpy}",
        "mode: exact (auto: same environment as the recording)",
        "checked 4 cases: 1 difference",
    ]


def test_child_refuses_a_wrong_flag_and_a_module_loaded_too_early(tmp_path):
    """A child stops before its first case when its precision was not set as asked.

    Started with ``jax_enable_x64`` off, it refuses a float64 request; after a
    precision-sensitive module is imported, it refuses a float32 request too.  No
    module of that list is loaded by importing the driver.  The output root is a fresh
    folder under ``tmp_path``, not a path relative to the repository, and it stays
    empty.
    """
    code = """
import importlib
import sys

from copulax.tests._snapshots.driver import PRECISION_SENSITIVE_MODULES, child_main

request = {
    "task": "run",
    "obj": "stats.skew",
    "tier": "eval",
    "case_ids": ["normal/bias=True"],
    "inputs_root": None,
    "output_root": OUTPUT_ROOT,
}
result = {}
result["loaded"] = [name for name in PRECISION_SENSITIVE_MODULES if name in sys.modules]
try:
    child_main({**request, "precision": "float64"})
except RuntimeError as error:
    result["flag"] = str(error)
result["imported"] = PRECISION_SENSITIVE_MODULES[0]
importlib.import_module(result["imported"])
try:
    child_main({**request, "precision": "float32"})
except RuntimeError as error:
    result["fresh"] = str(error)
"""
    result = run_isolated(
        f"OUTPUT_ROOT = {str(tmp_path)!r}\n" + code, x64=False, timeout=600.0
    )
    assert result["loaded"] == []
    assert result["flag"] == (
        "before the first case: jax_enable_x64 is False, but the precision is float64"
    )
    prefix = "these modules were loaded before the child set its precision: "
    assert result["fresh"].startswith(prefix)
    assert result["imported"] in result["fresh"][len(prefix) :].split(", ")
    assert not any(tmp_path.iterdir())


def test_snapshot_error_is_a_runtime_error():
    """Every refusal has one type, which ``main`` answers with exit code 2."""
    assert issubclass(SnapshotError, RuntimeError)
    with pytest.raises(SnapshotError, match="nothing selected"):
        check(precision="float64", tier="fit", root=Path("unused"), only="no such")


# ---------------------------------------------------------------------------
# The recorded store under DATA
# ---------------------------------------------------------------------------


def _recorded_outputs(precision: str) -> dict[str, dict[str, np.ndarray]]:
    """Return the outputs recorded under ``DATA`` in one precision, by object."""
    return {
        obj: read_outputs(DATA, precision, obj)
        for obj in stored_objects(DATA, precision)
    }


def _entries(
    table: dict[tuple[str, str, str], str], precision: str
) -> dict[tuple[str, str, str], str]:
    """Return the entries of a table for one precision."""
    return {key: value for key, value in table.items() if key[0] == precision}


def test_recorded_store_is_sound():
    """The store under ``DATA`` has a manifest, and every array matches it."""
    assert read_manifest(DATA)["entries"]
    assert verify_store(DATA) == []


@pytest.mark.parametrize("precision", PRECISIONS)
def test_recorded_store_holds_every_case_once(precision):
    """Every case of both tiers has outputs in the precision, no other case has,
    flags agree."""
    entries = read_manifest(DATA)["entries"]
    flags = _flags()
    stored = set()
    for obj, outputs in _recorded_outputs(precision).items():
        for key in outputs:
            case = f"{obj}/{case_of(key)}"
            stored.add(case)
            assert case in flags, key
            assert entries[f"{precision}/{obj}/{key}"]["portable"] is flags[case], key
    assert stored == set(flags)


def test_recorded_inputs_are_those_the_cases_read():
    """The inputs are float64 or names of distributions, each read by some case, and
    every input the cases read is stored."""
    inputs = read_inputs(DATA)
    recipes = cases.input_recipes()
    needed = cases.required_inputs(cases.all_cases())
    for name, array in inputs.items():
        assert cases.input_group(name, recipes) in needed, name
        if name.endswith("/dist"):
            assert array.dtype.kind == "U", name
        else:
            assert array.dtype == np.float64, name
    for group in needed:
        assert cases.input_present(group, inputs), group


def test_recorded_grids_are_finite_and_strictly_increasing():
    """Each stored 41-point grid is finite and strictly increasing, as when built."""
    inputs = read_inputs(DATA)
    for family in cases.UNIVARIATE_FAMILIES:
        for pset in cases.PARAMETER_SETS:
            grid = inputs[f"univariate.{family}/grid/{pset}"]
            assert grid.shape == (41,), (family, pset)
            assert np.all(np.isfinite(grid)), (family, pset)
            assert np.all(np.diff(grid) > 0), (family, pset)


def test_recorded_second_parameter_sets_are_the_rescaled_first():
    """Each stored ``p1`` is ``rescale_params`` of the stored ``p0``, bit for bit.

    The stored ``p1`` was computed by ``rescale_params`` itself, in Python floats,
    from the stored ``p0``; the same arithmetic gives the same bits, so equality is
    exact and a map changed after the recording is caught.
    """
    inputs = read_inputs(DATA)
    for family in cases.UNIVARIATE_FAMILIES:
        stored = {}
        for pset in ("p0", "p1"):
            prefix = f"univariate.{family}/params/{pset}/"
            stored[pset] = {
                name[len(prefix) :]: float(array)
                for name, array in inputs.items()
                if name.startswith(prefix)
            }
        assert stored["p1"] == cases.rescale_params(family, stored["p0"]), family


@pytest.mark.parametrize("precision", PRECISIONS)
def test_recorded_errors_and_dtypes_are_those_listed(precision):
    """The stored exceptions and off-precision outputs are exactly the tables'."""
    working = np.dtype(precision)
    errors: dict[tuple[str, str, str], str] = {}
    dtypes: dict[tuple[str, str, str], set[str]] = {}
    for obj, outputs in _recorded_outputs(precision).items():
        for key, array in outputs.items():
            case_id = case_of(key)
            if key == f"{case_id}/__error__":
                errors[(precision, obj, case_id)] = str(array)
            elif array.dtype.kind == "f" and array.dtype != working:
                dtypes.setdefault((precision, obj, case_id), set()).add(
                    array.dtype.name
                )
    assert errors == _entries(cases.EXPECTED_ERRORS, precision)
    assert dtypes == {
        key: {name} for key, name in _entries(cases.EXPECTED_DTYPES, precision).items()
    }
