"""Tests of the snapshot cases, the driver and the command that records and checks.

``copulax/tests/_snapshots/cases.py`` lists every recorded call of a public method,
``driver.py`` evaluates the cases of one object in a child interpreter, and
``__main__.py`` records and checks them through the store.  The groups of tests:

- the case list itself: identifiers, plain-data arguments, object names, portable
  flags, the recipes of the inputs, the four tables, the parameter maps that make the
  second univariate parameter set the image of the first under a rescaling, the
  imports of the modules that must not compute, and the data folder with its
  line-endings file, which ``MANIFEST.in`` ships;
- the driver in a child: what a case returns, raises or warns is recorded as it is,
  and a mistake of the driver itself is raised instead;
- the rules of the command, written as small functions of plain data and tested
  without a child: the mode of a comparison, the refusal of a partial recording, the
  refusal of a stored input built again, the refusals that follow from a child's
  summary, what a recording prunes, and the last line of ``check``;
- the command end to end on the two cheap objects of ``copulax.stats``, recorded
  once into a temporary root by a module-scoped fixture, each test working on a copy;
- the store recorded under ``DATA``: sound, every case recorded once with its
  portable flag, the inputs those the cases read, the grids and the second parameter
  sets as they were built, and the exceptions and dtypes those of the two tables.
  These read the files and run nothing; ``python -m copulax.tests._snapshots check``
  runs the cases again.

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
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import copulax.tests._snapshots as snapshots_package
from copulax.tests._isolated import REPO_ROOT, run_isolated
from copulax.tests._snapshots import DATA, cases
from copulax.tests._snapshots.__main__ import (
    PrunePlan,
    SnapshotError,
    check,
    comparison_mode,
    input_replacement_refusal,
    last_line,
    main,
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

#: The modules a process that never computes must not load.  ``__main__`` imports
#: ``copulax`` (and so JAX), but none of the numerical subpackages, none of the six
#: modules that build constants in the working precision at import, and not the
#: driver.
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
    """Return the portable flag of every case, as the manifest takes them."""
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
    """Names the store accepts, case ids it can key, and the evaluation tier."""
    objects = {case.obj for case in cases.all_cases()}
    lowered = [obj.lower() for obj in objects]
    assert len(set(lowered)) == len(lowered)
    for case in cases.all_cases():
        assert OBJECT_NAME.fullmatch(case.obj), case.obj
        parts = case.case_id.split("/")
        assert all(parts), case.case_id
        assert not case.case_id.endswith(".npy"), case.case_id
        assert case.method == "__call__" or not case.method.startswith("_"), case
        assert case.tier in cases.TIERS
        assert case.tier == "eval"
        assert isinstance(case.portable, bool)


def test_only_sampling_and_random_matrices_are_not_portable():
    """``portable`` is False exactly for sampling methods and the random matrices."""
    for case in cases.all_cases():
        random = case.method in SAMPLING_METHODS or case.obj in RANDOM_MATRIX_OBJECTS
        assert case.portable is not random, (case.obj, case.case_id)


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
    them imports dynamically.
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
    """``DATA`` is the package's ``data`` folder, whose files no checkout rewrites.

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
    """The three forms of the last line of ``check``."""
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
            == "checked 3 cases: 4 outputs differ"
        )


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
    assert select_cases(every, tier="fit", only=None) == []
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
    """``timings`` writes each child's seconds, peak memory and case seconds."""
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
    assert run["failed"] is False
    assert run["peak_bytes"] != 0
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
    assert (
        capsys.readouterr().out.splitlines()[-1] == "checked 12 cases: 8 outputs differ"
    )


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


def test_snapshot_error_is_a_runtime_error():
    """Every refusal has one type, which ``main`` answers with exit code 2."""
    assert issubclass(SnapshotError, RuntimeError)
    with pytest.raises(SnapshotError, match="nothing selected"):
        check(precision="float64", tier="fit", root=Path("unused"))


# ---------------------------------------------------------------------------
# The recorded store under DATA
# ---------------------------------------------------------------------------

#: The precisions recorded under ``DATA``: both.
RECORDED_PRECISIONS: tuple[str, ...] = PRECISIONS


def _recorded_outputs(precision: str) -> dict[str, dict[str, np.ndarray]]:
    """Return the outputs recorded under ``DATA`` in one precision, by object."""
    return {
        obj: read_outputs(DATA, precision, obj)
        for obj in stored_objects(DATA, precision)
    }


def test_recorded_store_is_sound():
    """The store under ``DATA`` has a manifest, and every array matches it."""
    assert read_manifest(DATA)["entries"]
    assert verify_store(DATA) == []


@pytest.mark.parametrize("precision", RECORDED_PRECISIONS)
def test_recorded_store_holds_every_case_once(precision):
    """Every case has outputs in the precision, no other case has, flags agree."""
    entries = read_manifest(DATA)["entries"]
    flags = _flags()
    stored = set()
    for obj, outputs in _recorded_outputs(precision).items():
        for key in outputs:
            case = f"{obj}/{case_of(key)}"
            stored.add(case)
            assert entries[f"{precision}/{obj}/{key}"]["portable"] is flags[case], key
    assert stored == set(flags)


def test_recorded_inputs_are_those_the_cases_read():
    """The inputs are float64 or names of distributions, each read by some case."""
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


@pytest.mark.parametrize("precision", RECORDED_PRECISIONS)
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
    assert errors == {
        key: name for key, name in cases.EXPECTED_ERRORS.items() if key[0] == precision
    }
    assert dtypes == {
        key: {name}
        for key, name in cases.EXPECTED_DTYPES.items()
        if key[0] == precision
    }
