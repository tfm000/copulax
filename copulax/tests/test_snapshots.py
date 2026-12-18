"""Tests of the recorded outputs under ``DATA`` and of their coverage of the public API.

``copulax/tests/_snapshots/data`` holds the outputs of the library's public methods as
they were recorded, the inputs they were computed from and a manifest of their hashes;
``test_snapshot_store.py`` and ``test_snapshot_cases.py`` test the tool that records
and compares them.  The tests here guard the recorded data inside the ordinary test
run:

- the manifest under ``DATA`` is the one pinned here, so that a recording that changes
  what is stored changes the pin in the same commit (``test_recorded_store_is_sound``
  holds every stored file to that manifest);
- the namespaces listed here are ``copulax`` and each of its public modules,
  including any folder of Python files without ``__init__.py``; every name they export
  is a function, a family or a copula, a class, or one of the collections listed
  here; every public callable of it has a case or an ``EXEMPT`` line, and every case
  and every line of the tables names such a callable;
- ``check`` reports a stored value moved on a copy of the store, and nothing else,
  and the command refuses a selection of no case;
- the cheapest object of ``copulax.stats`` is run again and compared with ``DATA`` in
  each precision through ``check``, so that every run of the suite takes the stored
  data, the driver and the comparison through one object end to end.

Comparing every case is not a test here: it starts one child interpreter per object
and takes minutes, so it is run with ``python -m copulax.tests._snapshots check``.
Nothing here writes under ``DATA``.  The comparison in float32 is marked ``float32``
and runs in the float32 session only; the other tests run in the default session.
"""

import importlib
import inspect
import pkgutil
import shutil
from collections.abc import Iterable
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

import copulax
from copulax.tests._snapshots import DATA, cases
from copulax.tests._snapshots.__main__ import check, comparison_mode, main
from copulax.tests._snapshots.store import (
    CLOSE_TOLERANCE,
    Difference,
    Fingerprint,
    current_fingerprint,
    manifest_digest,
    read_manifest,
    read_outputs,
    write_manifest,
    write_outputs,
)

#: ``manifest_digest(DATA)``: the digest of the manifest's content, which holds the
#: hash of every stored array.  A recording that changes what is stored changes it,
#: and the new digest is set here in the commit that holds the recording.
MANIFEST_DIGEST = "c617da02a205667c69a8fdd143f51608ad71b27e8d54250e84c4dad1b2924c0e"

#: ``copulax`` and its public modules, by the prefix their objects have in the cases:
#: ``"univariate"`` is ``copulax.univariate``, and ``""`` is ``copulax`` itself, whose
#: objects have no prefix.  A public module missing here fails the coverage test.
NAMESPACES: tuple[str, ...] = (
    "",
    "univariate",
    "multivariate",
    "copulas",
    "timeseries",
    "special",
    "stats",
    "preprocessing",
)

#: The exported names that are neither functions, nor families or copulas, nor
#: classes: the dictionaries of the exported families and copulas, by name and kind.
COLLECTIONS: frozenset[str] = frozenset(
    {
        "univariate.common",
        "univariate.continuous",
        "univariate.discrete",
        "univariate.distributions",
        "multivariate.distributions",
        "copulas.distributions",
    }
)

#: The kinds of exported names.  A family or copula is an instance of
#: ``copulax._src._distributions.Distribution``; a class is covered by an exported
#: instance only when that instance's type is the class itself.
FUNCTION = "function"
FAMILY = "family or copula"
CLASS_WITH_INSTANCE = "class with an exported instance"
CLASS = "class without an exported instance"
OTHER = "neither a function, a family or copula, nor a class"

#: The object the suite runs again and compares with the store: the cheapest one.
CHEAP_OBJECT = "stats.skew"

#: The case of it whose stored value the tampering moves.
TAMPERED_CASE = "gamma/bias=False"

#: The mode ``check`` is asked for here.  The tamper test decides with the same mode
#: how far to move the stored value, so both read it from here.
CHECK_MODE = "auto"


def _exported_names(module: ModuleType) -> list[str]:
    """Return the names a namespace exports.

    Parameters
    ----------
    module : types.ModuleType
        The namespace, such as ``copulax.univariate``.

    Returns
    -------
    list of str
        Its ``__all__`` where it has one, otherwise its public attributes that are
        not modules; sorted.
    """
    if hasattr(module, "__all__"):
        return sorted(module.__all__)
    return sorted(
        name
        for name in dir(module)
        if not name.startswith("_") and not inspect.ismodule(getattr(module, name))
    )


def _public_callables(value: object) -> list[str]:
    """Return the public attribute names of ``value`` whose attribute is callable.

    Parameters
    ----------
    value : object
        An exported family, copula or class.

    Returns
    -------
    list of str
        The names that do not start with ``_`` and whose attribute is callable,
        sorted.
    """
    return sorted(
        name
        for name in dir(value)
        if not name.startswith("_") and callable(getattr(value, name))
    )


def _public_modules(paths: Iterable[str] | None = None) -> set[str]:
    """Return the names of the public modules and subpackages of ``copulax``.

    :func:`pkgutil.iter_modules` lists a folder only when it holds an
    ``__init__.py``, but a folder of Python files without one still imports, as a
    namespace package, and the packaging ships it (``namespaces = true`` in
    ``pyproject.toml``), so such folders are listed too.

    Parameters
    ----------
    paths : iterable of str, optional
        The folders of the package.  Default: ``copulax.__path__``.

    Returns
    -------
    set of str
        The modules, subpackages and folders holding Python files directly under
        ``copulax`` whose names are identifiers that do not start with ``_``,
        except ``tests``.
    """
    paths = list(copulax.__path__ if paths is None else paths)
    names = {module.name for module in pkgutil.iter_modules(paths)}
    names |= {
        entry.name
        for folder in paths
        for entry in Path(folder).iterdir()
        if entry.is_dir() and entry.name.isidentifier() and any(entry.rglob("*.py"))
    }
    return {name for name in names if not name.startswith("_") and name != "tests"}


def _exports(
    namespaces: Iterable[str],
) -> tuple[dict[str, str], dict[tuple[str, str], str]]:
    """Classify every exported name and list the callables that need a case.

    Parameters
    ----------
    namespaces : iterable of str
        Prefixes of :data:`NAMESPACES` that name ``copulax`` or one of its modules.

    Returns
    -------
    kinds : dict of str to str
        The kind of every exported name, by its object name: ``"<namespace>.<name>"``,
        or ``"<name>"`` for one of ``copulax`` itself.  One of :data:`FUNCTION`,
        :data:`FAMILY`, :data:`CLASS_WITH_INSTANCE`, :data:`CLASS` and :data:`OTHER`.
    keyed : dict of (str, str) to str
        Each ``(object, callable)`` pair that needs a case or an ``EXEMPT`` line, with
        the kind of its object: ``"__call__"`` of a function, and every public
        callable of a family or copula and of a class without an exported instance.
        A class with an exported instance has none of its own: its instance has them.
    """
    from copulax._src._distributions import Distribution

    kinds: dict[str, str] = {}
    keyed: dict[tuple[str, str], str] = {}
    for prefix in namespaces:
        module = importlib.import_module(f"copulax.{prefix}" if prefix else "copulax")
        values = {name: getattr(module, name) for name in _exported_names(module)}
        instance_types = {
            type(value) for value in values.values() if isinstance(value, Distribution)
        }
        for name, value in values.items():
            obj = f"{prefix}.{name}" if prefix else name
            if isinstance(value, Distribution):
                kind, methods = FAMILY, _public_callables(value)
            elif inspect.isclass(value) and value in instance_types:
                kind, methods = CLASS_WITH_INSTANCE, []
            elif inspect.isclass(value):
                kind, methods = CLASS, _public_callables(value)
            elif callable(value):
                kind, methods = FUNCTION, ["__call__"]
            else:
                kind, methods = OTHER, []
            kinds[obj] = kind
            keyed.update({(obj, method): kind for method in methods})
    return kinds, keyed


def _file_stats(root: Path) -> dict[str, tuple[int, int]]:
    """Return the size and the modification time of every file under ``root``.

    Parameters
    ----------
    root : pathlib.Path
        A folder.

    Returns
    -------
    dict of str to (int, int)
        ``(size in bytes, modification time in nanoseconds)`` by the path relative to
        ``root``.
    """
    return {
        str(path.relative_to(root)): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _check(
    capsys: pytest.CaptureFixture[str], precision: str, root: Path, only: str
) -> tuple[list[Difference], str]:
    """Run ``check`` on the eval tier; return what it found and what it printed.

    The mode is :data:`CHECK_MODE`.  A failure message after ``check`` holds what it
    printed, its mode line and its last line among them: where a run does not show
    what a test printed, as with ``-s`` under xdist, the message is the only place
    they appear.

    Parameters
    ----------
    capsys : pytest.CaptureFixture
        The fixture that captures what ``check`` prints.
    precision : {"float64", "float32"}
        The precision of the comparison.
    root : pathlib.Path
        The store to compare with.
    only : str
        The substring of ``"<obj>/<case_id>"`` that selects the cases.

    Returns
    -------
    differences : list of Difference
        What ``check`` returned.
    printed : str
        ``"check printed:"`` and the lines it printed, for a failure message.
    """
    differences = check(
        precision=precision, tier="eval", root=root, mode=CHECK_MODE, only=only, jobs=1
    )
    return differences, f"check printed:\n{capsys.readouterr().out}"


def _check_one_object(precision: str, capsys: pytest.CaptureFixture[str]) -> None:
    """Run ``check`` of :data:`CHEAP_OBJECT` against ``DATA`` and assert no difference.

    The failure message holds what ``check`` printed, its mode line and its last line
    among them.  The sizes and modification times of the files under ``DATA`` must be
    the same afterwards.

    Parameters
    ----------
    precision : {"float64", "float32"}
        The precision of the comparison.
    capsys : pytest.CaptureFixture
        The fixture that captures what ``check`` prints.
    """
    before = _file_stats(DATA)
    differences, printed = _check(capsys, precision, DATA, f"{CHEAP_OBJECT}/")
    assert differences == [], (
        f"{len(differences)} outputs differ from the store; {printed}"
    )
    assert _file_stats(DATA) == before


def test_store_is_intact():
    """The manifest under ``DATA`` has the pinned digest."""
    digest = manifest_digest(DATA)
    assert digest == MANIFEST_DIGEST, (
        f"the manifest under {DATA} has the digest {digest}, not the pinned "
        f"{MANIFEST_DIGEST}.  The pin changes only with a recording, in the same "
        "commit: record, write the manifest of the last commit with 'git show "
        "HEAD:copulax/tests/_snapshots/data/manifest.json > old.json', run 'python "
        "-m copulax.tests._snapshots diff old.json "
        "copulax/tests/_snapshots/data/manifest.json', read every line it prints, "
        "then set MANIFEST_DIGEST in copulax/tests/test_snapshots.py to the new "
        "digest."
    )


def test_every_public_method_has_a_case_or_an_exemption():
    """Every public callable has a case or an ``EXEMPT`` line; every line names one."""
    problems: list[str] = []

    # The namespaces are copulax and its public modules, so that a new module fails
    # here until it is listed.
    modules = _public_modules()
    listed = {prefix for prefix in NAMESPACES if prefix}
    problems += [
        f"copulax.{name}: a public module that is not in NAMESPACES; add it there, "
        "then give each of its public callables a case or an EXEMPT line"
        for name in sorted(modules - listed)
    ]
    problems += [
        f"NAMESPACES lists {name!r}, which is not a public module of copulax; "
        "remove it or correct its name"
        for name in sorted(listed - modules)
    ]
    kinds, keyed = _exports(
        prefix for prefix in NAMESPACES if not prefix or prefix in modules
    )

    # Exports of another kind are the listed collections, so that an export of a new
    # kind fails here until its coverage is settled.
    others = {obj for obj, kind in kinds.items() if kind == OTHER}
    problems += [
        f"{obj}: exported, {OTHER}, and not in COLLECTIONS"
        for obj in sorted(others - COLLECTIONS)
    ]
    problems += [
        f"{obj}: in COLLECTIONS, but {kinds.get(obj, 'not exported')}"
        for obj in sorted(COLLECTIONS - others)
    ]

    # Every callable that needs a case has one or an EXEMPT line.  A method whose
    # cases are all in DROPPED has no case here, and EXEMPT_VALUES covers values of a
    # method's option, not the method.
    called = {(case.obj, case.method) for case in cases.all_cases()}
    problems += [
        f"{obj}.{method} ({kind}): no case and no EXEMPT line"
        for (obj, method), kind in sorted(keyed.items())
        if (obj, method) not in called and (obj, method) not in cases.EXEMPT
    ]

    # Every case and every line of the tables names one of those callables.
    every_case = cases.all_cases(include_dropped=True)
    method_of = {(case.obj, case.case_id): case.method for case in every_case}
    lines = [
        (f"a case of {obj}", (obj, method))
        for obj, method in sorted({(case.obj, case.method) for case in every_case})
    ]
    lines += [(f"the EXEMPT line {key}", key) for key in cases.EXEMPT]
    lines += [
        (f"the EXEMPT_VALUES line {key}", (key[0], key[1]))
        for key in cases.EXEMPT_VALUES
    ]
    for key in cases.DROPPED:
        if key in method_of:
            lines.append((f"the DROPPED line {key}", (key[0], method_of[key])))
        else:
            problems.append(f"the DROPPED line {key} names no case")
    problems += [
        f"{where} names {obj}.{method}, which is not a callable of an exported "
        f"object that needs a case ({obj}: {kinds.get(obj, 'not exported')})"
        for where, (obj, method) in lines
        if (obj, method) not in keyed
    ]

    assert not problems, (
        f"{len(problems)} problem(s).  A public callable needs a case in "
        "copulax/tests/_snapshots/cases.py, recorded, or an EXEMPT line with its "
        "reason; a case or a line of the tables must name such a callable:\n"
        + "\n".join(problems)
    )


def test_check_reports_exactly_one_difference_after_tampering(tmp_path, capsys):
    """A stored value moved on a copy of the store is the one difference reported."""
    precision = "float64"
    root = tmp_path / "store"
    shutil.copytree(DATA, root)
    selection = f"{CHEAP_OBJECT}/{TAMPERED_CASE}"
    differences, printed = _check(capsys, precision, root, selection)
    assert differences == [], (
        f"{len(differences)} outputs differ from the untouched copy; {printed}"
    )

    recorded = Fingerprint(**read_manifest(root)["fingerprint"])
    mode, _ = comparison_mode(recorded, current_fingerprint(), CHECK_MODE)
    outputs = read_outputs(root, precision, CHEAP_OBJECT)
    key = f"{TAMPERED_CASE}/value"
    stored = outputs[key]
    # A move the comparison is certain to report: one ulp where it is exact, three
    # tolerances where it is close.  Not two: the computed value may itself lie one
    # tolerance from the stored one, and so within tolerance of a value moved by two.
    if mode == "exact":
        outputs[key] = np.nextafter(stored, np.inf)
    else:
        rtol, atol = CLOSE_TOLERANCE[precision]
        outputs[key] = stored + 3.0 * (atol + rtol * np.abs(stored))
    write_outputs(root, precision, CHEAP_OBJECT, outputs)
    # The recorded fingerprint is kept, so that both checks run in the mode the
    # committed store is checked in on this machine.
    flags = {f"{case.obj}/{case.case_id}": case.portable for case in cases.all_cases()}
    write_manifest(root, recorded, flags)

    differences, printed = _check(capsys, precision, root, selection)
    expected = f"{precision}/{CHEAP_OBJECT}/{key}"
    message = f"one difference expected, at {expected}; {printed}"
    assert len(differences) == 1, message
    (difference,) = differences
    assert difference.key == expected, message
    assert difference.kind == "value", message


def test_check_refuses_an_empty_selection(capsys):
    """The command exits with 2 on a selection of no case and compares nothing."""
    arguments = ["--precision", "float64", "--tier", "eval", "--only", "no-such-case"]
    code = main(["check", *arguments])
    # Read before any assertion, so that a failure shows what was printed even
    # where the run itself does not, as with -s under xdist.
    captured = capsys.readouterr()
    printed = f"standard output:\n{captured.out}\nstandard error:\n{captured.err}"
    assert code == 2, f"exit code {code}, not 2; {printed}"
    assert "nothing selected" in captured.err, printed
    assert captured.out == "", printed


def test_public_modules_include_folders_without_an_init_file(tmp_path):
    """A folder of Python files without ``__init__.py`` counts as a public module.

    It imports as a namespace package and is packaged, so the coverage test must
    not miss it; private names, ``tests`` and folders without Python files do not
    count.
    """
    for name in ("package", "_private", "tests"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "__init__.py").write_text("")
    (tmp_path / "namespace" / "inner").mkdir(parents=True)
    (tmp_path / "namespace" / "inner" / "module.py").write_text("")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "table.csv").write_text("")
    (tmp_path / "module.py").write_text("")
    (tmp_path / "_hidden.py").write_text("")
    assert _public_modules([str(tmp_path)]) == {"module", "namespace", "package"}
    assert _public_modules() == {name for name in NAMESPACES if name}


def test_check_of_one_object_finds_no_difference(capsys):
    """The cheapest object, run again in float64, matches what is stored."""
    _check_one_object("float64", capsys)


@pytest.mark.float32
def test_check_of_one_object_finds_no_difference_in_float32(capsys):
    """The cheapest object, run again in float32, matches what is stored."""
    _check_one_object("float32", capsys)
