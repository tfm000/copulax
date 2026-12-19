"""Record and check the outputs of the library's public methods.

Run from the repository root::

    python -m copulax.tests._snapshots record --precision float64 --tier eval
        [--only SUBSTRING] [--root PATH] [--regenerate-inputs] [--jobs N]
        [--timings FILE]
    python -m copulax.tests._snapshots check --precision float64 --tier eval
        [--only SUBSTRING] [--root PATH] [--mode auto|exact|close] [--jobs N]
        [--timings FILE]
    python -m copulax.tests._snapshots diff OLD_MANIFEST NEW_MANIFEST

The precision is ``float64`` or ``float32`` and the tier ``eval``, ``fit`` or ``all``.
``--only`` keeps the cases whose ``"<obj>/<case_id>"`` contains the substring.  The
root defaults to :data:`copulax.tests._snapshots.DATA`.  ``--timings`` writes the
seconds of every case and of every fit configuration and the peak memory of every
child to a JSON file outside the root.  ``diff`` takes two store roots or two manifest
files under any name.

This process never computes.  It reads and writes NumPy arrays through the store
(:mod:`copulax.tests._snapshots.store`) and starts one child interpreter per object
(:func:`copulax.tests._isolated.run_isolated`), up to ``--jobs`` at a time; each child
sets ``jax_enable_x64`` for the requested precision before it imports the library, and
runs :func:`copulax.tests._snapshots.driver.child_main`.  The inputs are built by
children in float64.  Nothing here depends on this process's own ``jax_enable_x64``,
so :func:`check` can be called from inside a test run.

A recording completes or, unless it is interrupted while it merges, changes nothing.
Every child writes into a temporary root;
only when every child has ended and nothing is refused does :func:`record` merge the
outputs into the root, remove what the case list no longer has, and write the inputs
and the manifest.  A recording is refused when a case raises or keeps an exception
other than :data:`~copulax.tests._snapshots.cases.EXPECTED_ERRORS` says, when a case's
floating outputs leave the working precision other than
:data:`~copulax.tests._snapshots.cases.EXPECTED_DTYPES` says, when a child builds an
input that is stored already, or when it would mix two environments in one store.
The merge itself replaces the root's files one at a time, each in one step: a
recording interrupted while it merges leaves files that no longer match the manifest,
and every later ``record`` or ``check`` refuses that root as not sound.  Restore the
root from version control (``git checkout -- copulax/tests/_snapshots/data`` for the
default root), delete the files the merge created that version control does not track
(``git clean -f -- copulax/tests/_snapshots/data``: the file of an object new to the
store would otherwise stay, and the store would be refused as holding an unexpected
array) and record again.  The root and the timings file are resolved first:
the children start in the repository root, whatever the working folder of this
process, and the messages name the resolved paths.

Exit codes: 0 no difference, 1 differences, 2 nothing selected, a check that compares
no case (every selected case is non-portable and the mode is close), a store that is
not sound (a damaged archive included), a refused recording, or a child that failed
or ran out of time.  An exception of any other kind is not caught: Python prints its
traceback and the process ends with exit code 1, the code of differences, from which
only the traceback tells it apart.
"""

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from copulax.tests._isolated import run_isolated
from copulax.tests._snapshots import DATA, cases as snapshot_cases
from copulax.tests._snapshots.cases import Case
from copulax.tests._snapshots.store import (
    CLOSE_TOLERANCE,
    PRECISIONS,
    Difference,
    Fingerprint,
    case_of,
    compare,
    current_fingerprint,
    diff_manifests,
    read_inputs,
    read_manifest,
    read_manifest_file,
    read_outputs,
    remove_outputs,
    stored_objects,
    verify_store,
    write_inputs,
    write_manifest,
    write_outputs,
)

__all__ = [
    "CASE_SECONDS_LIMIT",
    "CHILD_MEMORY_LIMIT",
    "CHILD_TIMEOUT",
    "DECIDING_FIELDS",
    "PrunePlan",
    "SnapshotError",
    "check",
    "comparison_mode",
    "fingerprint_changes",
    "format_difference",
    "input_replacement_refusal",
    "last_line",
    "main",
    "nothing_compared_refusal",
    "partial_recording_refusal",
    "prune_plan",
    "record",
    "select_cases",
    "summary_refusals",
]

#: The tiers the command line accepts; ``all`` selects both.
TIER_CHOICES: tuple[str, ...] = ("eval", "fit", "all")

#: The comparison modes of :func:`check`.
MODES: tuple[str, ...] = ("auto", "exact", "close")

#: The fields of the fingerprint that decide whether a comparison is exact and
#: whether a partial recording may merge into a store.
DECIDING_FIELDS: tuple[str, ...] = (
    "system",
    "machine",
    "release",
    "cpus",
    "jax",
    "jaxlib",
)

#: Seconds a child may run.
CHILD_TIMEOUT = 1800.0

#: Seconds above which a case is reported as too slow to be recorded.
CASE_SECONDS_LIMIT = 300.0

#: Peak resident memory in bytes above which a child is reported as too large.
CHILD_MEMORY_LIMIT = 8 * 2**30

#: What reading the files of a store raises when they are damaged: the store's own
#: refusals of a malformed file (``ValueError``) or of an unsupported dtype
#: (``TypeError``), and what NumPy and :mod:`zipfile` raise for an archive that is
#: cut short, broken or cannot be read.  A store whose files raise one of them is
#: not sound.
_UNSOUND_STORE_ERRORS: tuple[type[Exception], ...] = (
    ValueError,
    TypeError,
    OSError,
    EOFError,
    zipfile.BadZipFile,
)

_CHILD_CODE = """\
import json
from copulax.tests._snapshots.driver import child_main
result = child_main(json.loads({request!r}))
"""


class SnapshotError(RuntimeError):
    """A condition that the command line answers with exit code 2.

    Nothing was selected, the store is not sound, the recording was refused, or a
    child failed or ran out of time.  The message says which, and why.
    """


# ---------------------------------------------------------------------------
# The parent's rules, as functions of plain data
# ---------------------------------------------------------------------------


def select_cases(cases: Iterable[Case], *, tier: str, only: str | None) -> list[Case]:
    """Return the cases of a tier whose ``"<obj>/<case_id>"`` contains ``only``.

    Parameters
    ----------
    cases : iterable of Case
        The case list.
    tier : {"eval", "fit", "all"}
        The tier; ``"all"`` keeps both.
    only : str or None
        The substring, or ``None`` to keep every case of the tier.

    Returns
    -------
    list of Case
        The selected cases, in their order.
    """
    return [
        case
        for case in cases
        if snapshot_cases.in_tier(case, tier)
        and (only is None or only in f"{case.obj}/{case.case_id}")
    ]


def fingerprint_changes(
    recorded: Fingerprint,
    current: Fingerprint,
    fields: Sequence[str] = DECIDING_FIELDS,
) -> list[str]:
    """List the fields of two fingerprints that differ.

    Parameters
    ----------
    recorded, current : Fingerprint
        The fingerprint of the recording and that of this environment.
    fields : sequence of str, optional
        The fields to compare.  Default: :data:`DECIDING_FIELDS`.

    Returns
    -------
    list of str
        ``"<field> <recorded> -> <current>"`` for each field that differs, in the
        order of ``fields``.
    """
    return [
        f"{name} {getattr(recorded, name)} -> {getattr(current, name)}"
        for name in fields
        if getattr(recorded, name) != getattr(current, name)
    ]


def comparison_mode(
    recorded: Fingerprint, current: Fingerprint, requested: str
) -> tuple[str, str]:
    """Decide the mode of a comparison and give the line that names it.

    ``auto`` is exact when the six fields of :data:`DECIDING_FIELDS` all equal the
    recorded values, and close otherwise; the Python and NumPy versions do not
    decide.

    Parameters
    ----------
    recorded, current : Fingerprint
        The fingerprint of the recording and that of this environment.
    requested : {"auto", "exact", "close"}
        The mode asked for.

    Returns
    -------
    mode : str
        ``"exact"`` or ``"close"``.
    line : str
        ``"mode: exact (auto: same environment as the recording)"``,
        ``"mode: close (auto: <field> <old> -> <new>, ...)"``, or
        ``"mode: exact (requested)"`` / ``"mode: close (requested)"``.

    Raises
    ------
    ValueError
        If ``requested`` is not a mode.
    """
    if requested in ("exact", "close"):
        return requested, f"mode: {requested} (requested)"
    if requested != "auto":
        raise ValueError(f"mode must be one of {', '.join(MODES)}, not {requested!r}")
    changes = fingerprint_changes(recorded, current)
    if not changes:
        return "exact", "mode: exact (auto: same environment as the recording)"
    return "close", f"mode: close (auto: {', '.join(changes)})"


def nothing_compared_refusal(
    n_selected: int, n_compared: int, mode_line: str
) -> str | None:
    """Say why a check that compares no case may not pass, or return ``None``.

    In close mode the non-portable cases are skipped.  When every selected case is
    non-portable, as every case of the fit tier is, nothing would be compared, and a
    check that compared nothing is not a pass.

    Parameters
    ----------
    n_selected : int
        The number of cases selected.
    n_compared : int
        The number of them the mode compares.
    mode_line : str
        The line that names the mode and why it was chosen, as
        :func:`comparison_mode` gives it.

    Returns
    -------
    str or None
        The reason for the refusal, or ``None`` when nothing is selected (refused
        on its own) or at least one case is compared.
    """
    if n_selected == 0 or n_compared > 0:
        return None
    selected = (
        "the one selected case is non-portable, and close mode does not compare it"
        if n_selected == 1
        else f"all {n_selected} selected cases are non-portable, and close mode "
        "compares none of them"
    )
    return (
        f"the check compares nothing: {selected} ({mode_line}); non-portable cases "
        "are compared with --mode exact in the environment that recorded them"
    )


def partial_recording_refusal(
    recorded: Fingerprint | None, current: Fingerprint, surviving: int
) -> str | None:
    """Say why a recording may not merge into the store, or return ``None``.

    A recording merges into what is stored.  When the store was recorded in another
    environment (one of :data:`DECIDING_FIELDS` differs) and stored outputs would
    stay beside the new ones, the store would mix two environments, so the recording
    is refused: everything is recorded again instead, into an empty root.

    Parameters
    ----------
    recorded : Fingerprint or None
        The fingerprint of the stored manifest, or ``None`` when nothing is stored.
    current : Fingerprint
        The fingerprint of this environment.
    surviving : int
        The number of stored outputs this recording would leave in place: those of
        the other precision, of the cases not selected, and of the other tier, but
        not those that it removes because the case list no longer has them.

    Returns
    -------
    str or None
        The reason for the refusal, or ``None`` when the recording may go ahead.
    """
    if recorded is None or surviving == 0:
        return None
    changes = fingerprint_changes(recorded, current)
    if not changes:
        return None
    return (
        "the store was recorded in another environment ("
        + ", ".join(changes)
        + f"), and this recording would leave {surviving} stored outputs of that "
        "environment beside the new ones; record everything again into an empty "
        "root instead"
    )


def input_replacement_refusal(
    stored: Collection[str], built: Collection[str]
) -> str | None:
    """Say why the built inputs may not join the stored ones, or return ``None``.

    A stored input is never built again and never replaced: the outputs recorded
    from it, and any input built from it, rest on its bytes.  Only
    ``--regenerate-inputs`` builds stored inputs again, and it takes those of the
    selected objects out of ``stored`` before anything is built.  A built input that
    has the name of a stored one is therefore refused, whatever made a child build
    it.

    Parameters
    ----------
    stored : collection of str
        The names of the stored inputs the recording keeps.
    built : collection of str
        The names of the inputs the children built.

    Returns
    -------
    str or None
        The reason for the refusal, naming every such input, or ``None`` when no
        built input has the name of a stored one.
    """
    replaced = sorted(set(stored) & set(built))
    if not replaced:
        return None
    return (
        f"{len(replaced)} inputs that are stored were built again: "
        + ", ".join(replaced)
        + "; a stored input is replaced only by --regenerate-inputs"
    )


def summary_refusals(
    precision: str,
    obj: str,
    case_ids: Collection[str],
    summary: Mapping[str, Any],
    expected_errors: Mapping[tuple[str, str, str], str],
    expected_dtypes: Mapping[tuple[str, str, str], str],
) -> list[str]:
    """List the refusals that follow from a child's summary and the two tables.

    Parameters
    ----------
    precision : str
        The precision of the recording.
    obj : str
        The object of the child.
    case_ids : collection of str
        The cases the child ran.  Entries of the tables for other cases are ignored.
    summary : Mapping
        The child's summary: ``"errors"`` maps a case to ``{"type", "message"}``,
        ``"off_precision"`` maps a case to ``{output: dtype name}`` for its floating
        outputs outside the working precision.
    expected_errors, expected_dtypes : Mapping
        :data:`~copulax.tests._snapshots.cases.EXPECTED_ERRORS` and
        :data:`~copulax.tests._snapshots.cases.EXPECTED_DTYPES`.

    Returns
    -------
    list of str
        One line per mismatch, in either direction: a case that raised and is not
        listed, a listed case that did not raise, a case that raised another type;
        a case with outputs outside the working precision that is not listed, a
        listed case without such outputs, a case whose outputs have another dtype
        than the listed one.  Empty when everything matches.
    """
    errors: Mapping[str, Mapping[str, str]] = summary["errors"]
    off: Mapping[str, Mapping[str, str]] = summary["off_precision"]
    refusals: list[str] = []
    for case_id in sorted(case_ids):
        key = (precision, obj, case_id)
        where = f"{precision}/{obj}/{case_id}"
        listed = expected_errors.get(key)
        raised = errors.get(case_id)
        if raised is None and listed is not None:
            refusals.append(f"{where}: listed to raise {listed}, but did not raise")
        elif raised is not None and listed is None:
            refusals.append(
                f"{where}: raised {raised['type']}, which EXPECTED_ERRORS does not "
                f"list: {_one_line(raised['message'])}"
            )
        elif raised is not None and raised["type"] != listed:
            refusals.append(
                f"{where}: raised {raised['type']} where {listed} is listed: "
                f"{_one_line(raised['message'])}"
            )
        outputs = off.get(case_id, {})
        dtype = expected_dtypes.get(key)
        if outputs and dtype is None:
            refusals.append(
                f"{where}: outputs outside the working precision, which "
                f"EXPECTED_DTYPES does not list: {_listing(outputs)}"
            )
        elif not outputs and dtype is not None:
            refusals.append(
                f"{where}: listed with {dtype} outputs, but has no output outside "
                "the working precision"
            )
        elif outputs and any(found != dtype for found in outputs.values()):
            refusals.append(
                f"{where}: outputs outside the working precision are not "
                f"{dtype} as listed: {_listing(outputs)}"
            )
    return refusals


@dataclass(frozen=True)
class PrunePlan:
    """What a recording removes because the case list no longer has it.

    Attributes
    ----------
    stale : dict of (str, str) to tuple of str
        By ``(precision, obj)``, the stored output keys whose case is gone.
    removed : tuple of (str, str)
        The ``(precision, obj)`` whose every stored case is gone: their files are
        removed instead of rewritten.
    """

    stale: dict[tuple[str, str], tuple[str, ...]]
    removed: tuple[tuple[str, str], ...]


def prune_plan(
    stored: Mapping[tuple[str, str], Collection[str]], known: Collection[str]
) -> PrunePlan:
    """Decide what a recording removes, given what is stored and the case list.

    Parameters
    ----------
    stored : Mapping of (str, str) to collection of str
        By ``(precision, obj)``, the stored output keys, ``"<case_id>/<output>"``.
    known : collection of str
        ``"<obj>/<case_id>"`` of every case of the case list, every tier.

    Returns
    -------
    PrunePlan
        The stale keys of each stored object, and the objects with no case left.
    """
    stale: dict[tuple[str, str], tuple[str, ...]] = {}
    removed: list[tuple[str, str]] = []
    for (precision, obj), keys in sorted(stored.items()):
        gone = tuple(
            sorted(key for key in keys if f"{obj}/{case_of(key)}" not in known)
        )
        if not gone:
            continue
        stale[(precision, obj)] = gone
        if len(gone) == len(keys):
            removed.append((precision, obj))
    return PrunePlan(stale=stale, removed=tuple(removed))


def last_line(
    *, mode: str, n_cases: int, n_outputs: int, n_skipped: int, n_differences: int
) -> str:
    """Return the last line of :func:`check`.

    Parameters
    ----------
    mode : {"exact", "close"}
        The mode of the comparison.
    n_cases : int
        The cases compared.
    n_outputs : int
        The outputs compared.
    n_skipped : int
        The non-portable cases skipped in close mode.
    n_differences : int
        The differences found, each of which :func:`check` prints on a line of its
        own (:func:`format_difference`): an output that differs, is missing or is
        unexpected, a stored output
        whose case the case list no longer has, and a selected case that was never
        recorded (one difference for the whole case, under the output ``*``).

    Returns
    -------
    str
        ``"checked N cases, M outputs: identical (exact mode)"``,
        ``"checked N cases, M outputs: within tolerance (close mode); skipped K
        non-portable cases"``, or ``"checked N cases: D differences"`` (``"1
        difference"`` for one).
    """
    if n_differences:
        noun = "difference" if n_differences == 1 else "differences"
        return f"checked {n_cases} cases: {n_differences} {noun}"
    if mode == "exact":
        return f"checked {n_cases} cases, {n_outputs} outputs: identical (exact mode)"
    return (
        f"checked {n_cases} cases, {n_outputs} outputs: within tolerance (close "
        f"mode); skipped {n_skipped} non-portable cases"
    )


def format_difference(difference: Difference) -> str:
    """Return the line of one difference.

    Parameters
    ----------
    difference : Difference
        A difference found by :func:`~copulax.tests._snapshots.store.compare`,
        :func:`~copulax.tests._snapshots.store.verify_store` or :func:`check`.

    Returns
    -------
    str
        For a ``"value"`` difference between two arrays, ``"<key>: value, <n>
        differing, largest absolute deviation <a>, largest relative deviation
        <r>"``.  For a ``"value"`` difference found from the hashes alone (its
        ``n_differing`` is -1, and it has no deviations), ``"<key>: value, its hash
        differs from the manifest's"``.  For every other kind, which has neither a
        count nor deviations, ``"<key>: <kind>"``.
    """
    if difference.kind != "value":
        return f"{difference.key}: {difference.kind}"
    if difference.n_differing < 0:
        return f"{difference.key}: value, its hash differs from the manifest's"
    return (
        f"{difference.key}: value, {difference.n_differing} differing, "
        f"largest absolute deviation {difference.max_abs:.6g}, largest relative "
        f"deviation {difference.max_rel:.6g}"
    )


def _one_line(text: str, limit: int = 400) -> str:
    """Return ``text`` on one line, cut to ``limit`` characters."""
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def _listing(outputs: Mapping[str, str]) -> str:
    """Return ``output: dtype`` pairs on one line."""
    return ", ".join(f"{name}: {dtype}" for name, dtype in sorted(outputs.items()))


# ---------------------------------------------------------------------------
# Children
# ---------------------------------------------------------------------------


@dataclass
class _ChildOutcome:
    """What one child returned, or why it failed."""

    obj: str
    seconds: float
    summary: dict | None
    failure: str | None


def _printed_before_the_timeout(error: subprocess.TimeoutExpired) -> str:
    """Return what a child printed before it ran out of time, for its failure.

    :class:`subprocess.TimeoutExpired` holds the output read so far.  On POSIX it is
    bytes, whatever the text mode of the run, or ``None`` for a stream that gave
    nothing.  On Windows :func:`subprocess.run` collects it after it has killed the
    child, with :meth:`subprocess.Popen.communicate`, which in text mode (the mode
    :func:`~copulax.tests._isolated.run_isolated` uses) gives text, the empty string
    for a stream that gave nothing; so bytes, text and ``None`` are all read here.  A
    child prints its summary only at its end, so this is mostly warnings on standard
    error.
    """
    parts = []
    for stream, captured in (("stdout", error.stdout), ("stderr", error.stderr)):
        text = (
            captured.decode("utf-8", errors="replace")
            if isinstance(captured, bytes)
            else (captured or "")
        )
        if text.strip():
            parts.append(f"{stream}:\n{text.rstrip()}")
    if not parts:
        return "; it printed nothing"
    return ", having printed:\n" + "\n".join(parts)


def _run_child(obj: str, request: Mapping[str, object], x64: bool) -> _ChildOutcome:
    """Run one child and return its summary, or the reason it failed.

    A child that fails is reported with what it printed; one that runs out of time
    with the limit and what it printed until then.
    """
    code = _CHILD_CODE.format(request=json.dumps(dict(request)))
    start = time.perf_counter()
    try:
        summary = run_isolated(code, x64=x64, timeout=CHILD_TIMEOUT)
    except subprocess.TimeoutExpired as error:
        return _ChildOutcome(
            obj,
            time.perf_counter() - start,
            None,
            f"the child of {obj} ran out of time after {CHILD_TIMEOUT:.0f} s"
            + _printed_before_the_timeout(error),
        )
    except RuntimeError as error:
        message = str(error)
        signal = re.search(r"exit code (-\d+)", message)
        note = (
            f" (it ended on signal {-int(signal.group(1))}; the system may have "
            "stopped it for its memory)"
            if signal
            else ""
        )
        return _ChildOutcome(
            obj,
            time.perf_counter() - start,
            None,
            f"the child of {obj} failed{note}:\n{message}",
        )
    return _ChildOutcome(obj, time.perf_counter() - start, summary, None)


def _run_children(
    requests: Sequence[tuple[str, Mapping[str, object]]],
    *,
    x64: bool,
    jobs: int,
    lines: Callable[[_ChildOutcome], list[str]],
) -> dict[str, _ChildOutcome]:
    """Run one child per object, up to ``jobs`` at a time.

    The lines of each object are printed in the order of ``requests`` whatever the
    order in which the children end: an object's lines are printed as soon as it
    and every object before it have ended.
    """
    outcomes: dict[str, _ChildOutcome] = {}
    order = [obj for obj, _ in requests]
    printed = 0
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {
            pool.submit(_run_child, obj, request, x64): obj for obj, request in requests
        }
        for future in as_completed(futures):
            outcome = future.result()
            outcomes[outcome.obj] = outcome
            while printed < len(order) and order[printed] in outcomes:
                for line in lines(outcomes[order[printed]]):
                    print(line, flush=True)
                printed += 1
    return outcomes


def _megabytes(peak: int) -> str:
    """Return a peak memory in bytes as text."""
    return "unknown" if peak < 0 else f"{peak / 2**20:.0f} MB"


def _warning_lines(per_case: Mapping[str, Sequence[Sequence[Any]]]) -> list[str]:
    """Return one line per distinct warning of an object, with where it occurred."""
    counts: dict[tuple[str, str], int] = {}
    places: dict[tuple[str, str], list[str]] = {}
    for case_id, entries in per_case.items():
        for category, message, count in entries:
            warning = (str(category), str(message))
            counts[warning] = counts.get(warning, 0) + int(count)
            places.setdefault(warning, []).append(case_id)
    return [
        f"    warning {category}: {_one_line(message)} ({counts[(category, message)]} "
        f"times in {len(where)} cases, first {where[0]})"
        for (category, message), where in places.items()
    ]


def _input_lines(outcome: _ChildOutcome) -> list[str]:
    """Return the lines of an input-building child."""
    if outcome.summary is None:
        return [f"{outcome.obj}: failed after {outcome.seconds:.1f} s"]
    summary = outcome.summary
    lines = [
        f"{outcome.obj}: built {len(summary['built'])} inputs, "
        f"{outcome.seconds:.1f} s, peak {_megabytes(summary['peak_bytes'])}"
    ]
    lines += _warning_lines({"inputs": summary["warnings"]})
    return lines


def _run_lines(outcome: _ChildOutcome) -> list[str]:
    """Return the lines of a recording or checking child."""
    if outcome.summary is None:
        return [f"{outcome.obj}: failed after {outcome.seconds:.1f} s"]
    summary = outcome.summary
    peak = int(summary["peak_bytes"])
    lines = [
        f"{outcome.obj}: {summary['n_cases']} cases, {summary['n_outputs']} outputs, "
        f"{outcome.seconds:.1f} s, peak {_megabytes(peak)}"
    ]
    for case_id, seconds in summary["seconds"].items():
        if seconds > CASE_SECONDS_LIMIT:
            lines.append(
                f"    over {CASE_SECONDS_LIMIT:.0f} s: {case_id} {seconds:.1f} s"
            )
    if peak > CHILD_MEMORY_LIMIT:
        lines.append(f"    peak memory over {CHILD_MEMORY_LIMIT / 2**30:.0f} GB")
    for case_id, error in summary["errors"].items():
        lines.append(
            f"    raised {case_id}: {error['type']}: {_one_line(error['message'])}"
        )
    for case_id, outputs in summary["reprs"].items():
        for name, text in outputs.items():
            lines.append(f"    repr {case_id}/{name} = {_one_line(text)}")
    lines += _warning_lines(summary["warnings"])
    return lines


def _failures(outcomes: Mapping[str, _ChildOutcome]) -> list[str]:
    """Return the failures of the children, in object order."""
    failures = []
    for obj in sorted(outcomes):
        failure = outcomes[obj].failure
        if failure is not None:
            failures.append(failure)
    return failures


def _resolved_paths(root: Path, timings: Path | None) -> tuple[Path, Path | None]:
    """Resolve the root and the timings file; refuse a timings file under the root.

    The children start in the repository root, not in this process's working
    folder, so a relative root handed to a child names another folder there and the
    child finds no stored inputs: a recording would build again the inputs that
    exist, and a check could not run its cases.  :func:`record` and :func:`check`
    resolve both paths before anything else.

    Raises
    ------
    SnapshotError
        If the timings file lies under the root, which a check must never write to.
    """
    root = Path(root).resolve()
    if timings is None:
        return root, None
    timings = Path(timings).resolve()
    if timings.is_relative_to(root):
        raise SnapshotError(f"the timings file {timings} must lie outside {root}")
    return root, timings


def _write_timings(
    timings: Path | None,
    command: str,
    precision: str,
    jobs: int,
    start: float,
    input_outcomes: Mapping[str, _ChildOutcome],
    run_outcomes: Mapping[str, _ChildOutcome] | None = None,
) -> None:
    """Write the measurements of a run's children to ``timings``, if it is given.

    The file holds the command, the precision, the number of children at a time,
    the wall seconds so far, and for each object its input-building child and its
    recording or checking child: the child's seconds, its peak resident memory in
    bytes (-1 when unknown), whether it failed, and for the second child the seconds
    of each case and of each fit configuration it made, compilation included.  The
    seconds of a configuration are also counted in those of the case that made it.
    """
    if timings is None:
        return

    def describe(outcome: _ChildOutcome, cases_too: bool) -> dict:
        """Return the measurements of one child, with its case seconds if asked."""
        summary = outcome.summary or {}
        entry: dict[str, object] = {
            "child_seconds": outcome.seconds,
            "peak_bytes": int(summary.get("peak_bytes", -1)),
            "failed": outcome.failure is not None,
        }
        if cases_too:
            entry["case_seconds"] = dict(summary.get("seconds", {}))
            entry["configuration_seconds"] = dict(
                summary.get("configuration_seconds", {})
            )
        return entry

    content = {
        "command": command,
        "precision": precision,
        "jobs": jobs,
        "wall_seconds": time.perf_counter() - start,
        "inputs": {
            obj: describe(outcome, False) for obj, outcome in input_outcomes.items()
        },
        "run": {
            obj: describe(outcome, True)
            for obj, outcome in (run_outcomes or {}).items()
        },
    }
    Path(timings).parent.mkdir(parents=True, exist_ok=True)
    Path(timings).write_text(
        json.dumps(content, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# The store
# ---------------------------------------------------------------------------


def _check_arguments(precision: str, tier: str, jobs: int) -> None:
    """Refuse a precision, a tier or a number of jobs that is not valid."""
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}")
    if tier not in TIER_CHOICES:
        raise ValueError(f"tier must be one of {', '.join(TIER_CHOICES)}")
    if not isinstance(jobs, int) or jobs < 1:
        raise ValueError(f"jobs must be a positive integer, not {jobs!r}")


def _by_object(cases: Iterable[Case]) -> dict[str, list[str]]:
    """Group the case ids by object, the objects sorted by name."""
    grouped: dict[str, list[str]] = {}
    for case in cases:
        grouped.setdefault(case.obj, []).append(case.case_id)
    return dict(sorted(grouped.items()))


def _stored_keys(root: Path) -> dict[tuple[str, str], list[str]]:
    """Return the stored output keys of every object, by ``(precision, obj)``."""
    return {
        (precision, obj): list(read_outputs(root, precision, obj))
        for precision in PRECISIONS
        for obj in stored_objects(root, precision)
    }


def _stored_inputs(root: Path) -> dict:
    """Return the stored inputs, or none when the store holds no inputs file."""
    try:
        return read_inputs(root)
    except FileNotFoundError:
        return {}


def _manifest_or_none(root: Path) -> dict | None:
    """Return the store's manifest, ``None`` when it has none.

    Raises
    ------
    SnapshotError
        If the manifest is malformed.
    """
    try:
        return read_manifest(root)
    except FileNotFoundError:
        return None
    except ValueError as error:
        raise SnapshotError(f"the store is not sound: {error}") from error


def _require_sound(root: Path) -> None:
    """Refuse a store whose files are malformed or do not match its manifest.

    Raises
    ------
    SnapshotError
        If the manifest or a stored file is malformed, a stored archive cannot be
        read (it is cut short, for one; see :data:`_UNSOUND_STORE_ERRORS`), a
        stored array has a dtype the store does not support, or the stored arrays
        differ from the manifest's entries.
    """
    try:
        differences = verify_store(root)
    except _UNSOUND_STORE_ERRORS as error:
        raise SnapshotError(f"the store under {root} is not sound: {error}") from error
    if differences:
        raise SnapshotError(
            f"the store under {root} is not sound: {len(differences)} arrays differ "
            "from its manifest:\n"
            + "\n".join(format_difference(difference) for difference in differences)
        )


def _portable_flags() -> dict[str, bool]:
    """Return the portable flag of every case, by ``"<obj>/<case_id>"``."""
    return {
        f"{case.obj}/{case.case_id}": case.portable
        for case in snapshot_cases.all_cases()
    }


def _missing_groups(cases: Sequence[Case], names: Collection[str]) -> list[str]:
    """Return the recipes the cases need whose inputs are not among ``names``."""
    return [
        group
        for group in snapshot_cases.required_inputs(cases)
        if not snapshot_cases.input_present(group, names)
    ]


def _without_inputs(cases: Iterable[Case], names: Collection[str]) -> list[Case]:
    """Return the cases that read an input not among ``names``: they cannot run."""
    recipes = snapshot_cases.input_recipes()
    return [
        case
        for case in cases
        if any(
            not snapshot_cases.input_present(
                snapshot_cases.input_group(name, recipes), names
            )
            for name in snapshot_cases.case_references(case)
        )
    ]


def _input_plan(
    inputs: Mapping[str, object], every_case: Sequence[Case]
) -> tuple[dict, list[str]]:
    """Split the inputs into those some case still reads and those none reads.

    Returns
    -------
    kept : dict
        The inputs whose recipe some case of the case list needs, by name.
    unread : list of str
        The names of the other inputs, sorted: a recording removes them.
    """
    recipes = snapshot_cases.input_recipes()
    needed = set(snapshot_cases.required_inputs(every_case))
    kept = {}
    unread = []
    for name in sorted(inputs):
        try:
            group: str | None = snapshot_cases.input_group(name, recipes)
        except KeyError:
            group = None
        if group in needed:
            kept[name] = inputs[name]
        else:
            unread.append(name)
    return kept, unread


def _prune(root: Path, known: Collection[str]) -> None:
    """Remove from the store what the case list no longer has; print each removal."""
    stored = _stored_keys(root)
    plan = prune_plan(stored, known)
    for (precision, obj), keys in plan.stale.items():
        if (precision, obj) in plan.removed:
            remove_outputs(root, precision, obj)
            print(f"removed {precision}/{obj}: no case of it is left", flush=True)
            continue
        outputs = read_outputs(root, precision, obj)
        gone = set(keys)
        for key in sorted(gone):
            print(f"removed {precision}/{obj}/{key}: its case is gone", flush=True)
        write_outputs(
            root,
            precision,
            obj,
            {key: array for key, array in outputs.items() if key not in gone},
        )


def _input_requests(
    objects: Iterable[str],
    every_case: Sequence[Case],
    stored_inputs: Collection[str],
    *,
    root: Path,
    build_root: Path,
    regenerate: bool,
) -> list[tuple[str, dict[str, object]]]:
    """Return the request of each input-building child a recording needs.

    An object needs one when a case of it, in any tier, reads an input whose recipe
    has no input among ``stored_inputs``.  Its child builds the inputs of every case
    of the object that are missing from ``root``, or all of them when ``regenerate``
    is given, into ``build_root / obj``.

    Parameters
    ----------
    objects : iterable of str
        The selected objects.
    every_case : sequence of Case
        The case list, every tier.
    stored_inputs : collection of str
        The names of the stored inputs the recording keeps.
    root : pathlib.Path
        The resolved root of the store, whose inputs the child reads.
    build_root : pathlib.Path
        The folder under which each child writes its inputs, one folder per object.
    regenerate : bool
        Whether the children build every input again, reading none of ``root``.

    Returns
    -------
    list of (str, dict)
        The object and the request of each child, in the order of ``objects``.
    """
    requests: list[tuple[str, dict[str, object]]] = []
    for obj in objects:
        object_cases = [case for case in every_case if case.obj == obj]
        if _missing_groups(object_cases, stored_inputs):
            requests.append(
                (
                    obj,
                    {
                        "task": "inputs",
                        "obj": obj,
                        "case_ids": [case.case_id for case in object_cases],
                        "inputs_root": None if regenerate else str(root),
                        "ignore_existing": regenerate,
                        "output_root": str(build_root / obj),
                    },
                )
            )
    return requests


def _run_requests(
    by_object: Mapping[str, Sequence[str]],
    *,
    precision: str,
    tier: str,
    inputs_root: Path | None,
    output_root: Path,
) -> list[tuple[str, dict[str, object]]]:
    """Return the request of each child that runs cases, for ``record`` and ``check``.

    Parameters
    ----------
    by_object : Mapping of str to sequence of str
        The ids of the cases to run, by object.
    precision : {"float64", "float32"}
        The precision the children run in.
    tier : {"eval", "fit", "all"}
        The tier of the cases.
    inputs_root : pathlib.Path or None
        The root whose ``inputs.npz`` the children read, or ``None`` when there are
        no inputs.
    output_root : pathlib.Path
        The temporary root the children write their outputs to.

    Returns
    -------
    list of (str, dict)
        The object and the request of each child, in the order of ``by_object``.
    """
    return [
        (
            obj,
            {
                "task": "run",
                "obj": obj,
                "precision": precision,
                "tier": tier,
                "case_ids": list(case_ids),
                "inputs_root": None if inputs_root is None else str(inputs_root),
                "output_root": str(output_root),
            },
        )
        for obj, case_ids in by_object.items()
    ]


def _merge_outputs(
    root: Path,
    produced_root: Path,
    precision: str,
    by_object: Mapping[str, Collection[str]],
    stored: Collection[tuple[str, str]],
) -> int:
    """Merge the outputs recorded now into the root; return how many there are.

    The file of each recorded object is replaced by its stored outputs of the cases
    not recorded now together with every output produced now.

    Parameters
    ----------
    root : pathlib.Path
        The root of the store.
    produced_root : pathlib.Path
        The temporary root the children wrote their outputs to.
    precision : {"float64", "float32"}
        The precision of the recording.
    by_object : Mapping of str to collection of str
        The ids of the cases recorded now, by object.
    stored : collection of (str, str)
        The ``(precision, obj)`` that had a file under ``root`` before the
        recording.

    Returns
    -------
    int
        The number of outputs produced now.
    """
    n_outputs = 0
    for obj, case_ids in by_object.items():
        produced = read_outputs(produced_root, precision, obj)
        n_outputs += len(produced)
        recorded_now = set(case_ids)
        kept = (
            {
                key: array
                for key, array in read_outputs(root, precision, obj).items()
                if case_of(key) not in recorded_now
            }
            if (precision, obj) in stored
            else {}
        )
        write_outputs(root, precision, obj, {**kept, **produced})
    return n_outputs


# ---------------------------------------------------------------------------
# record, check and diff
# ---------------------------------------------------------------------------


def record(
    *,
    precision: str,
    tier: str,
    root: Path = DATA,
    only: str | None = None,
    regenerate_inputs: bool = False,
    jobs: int = 1,
    timings: Path | None = None,
) -> None:
    """Record the outputs of the selected cases into the store.

    The missing inputs of the selected objects are built first, by children in
    float64; a stored input is never built again or replaced, unless
    ``regenerate_inputs`` is given.  Then one child per object runs its selected
    cases.  Only when every child has ended and nothing is refused are the outputs
    merged into ``root`` (replacing those of the selected cases only), what the case
    list no longer has removed, and the inputs and the manifest (for the whole
    store, with the flags of every case) written.  Otherwise ``root`` is left exactly
    as it was, and the exception says why: every reason found, with the output of
    each child that failed.

    Parameters
    ----------
    precision : {"float64", "float32"}
        The precision to record in.
    tier : {"eval", "fit", "all"}
        The tier of the cases to record.
    root : pathlib.Path, optional
        The root of the store; a relative path is taken from the working folder.
        Default: :data:`copulax.tests._snapshots.DATA`.
    only : str, optional
        Record only the cases whose ``"<obj>/<case_id>"`` contains this substring.
    regenerate_inputs : bool, optional
        Build every input of the selected objects again, even those stored.
        Refused together with ``only``.  Default ``False``.
    jobs : int, optional
        The number of children run at a time.  Default 1.
    timings : pathlib.Path, optional
        A JSON file outside ``root`` to write the seconds of every case and child
        and the peak memory of every child to, refused or not (see
        :func:`_write_timings`).  Default: none is written.

    Raises
    ------
    SnapshotError
        If nothing is selected, ``regenerate_inputs`` comes with ``only``, the store
        is not sound, the recording would mix two environments (see
        :func:`partial_recording_refusal`), a child that builds inputs failed or
        ran out of time, a built input has the name of a stored one (see
        :func:`input_replacement_refusal`), or, once every run child has ended, a
        run child failed or ran out of time, its exceptions or dtypes do not match
        :data:`~copulax.tests._snapshots.cases.EXPECTED_ERRORS` and
        :data:`~copulax.tests._snapshots.cases.EXPECTED_DTYPES`, or no case reads
        any input any more.  The message says which.  The reasons found once the
        run children have ended are all given, each beginning on a line of its own
        that starts with ``refused:``, and so is the refusal of a recording that
        would mix two environments; the failures of input-building children follow
        the message's first line.  A child that failed is named with what it printed,
        one that ran out of time with the limit and what it printed until then: the
        reason of either is a first line that names the child, followed by its
        output.  For a child that failed, that output begins with a line that gives
        its exit code, followed by its standard error and then any standard output;
        a child that exited with 0 without a result has instead a line that says
        so, followed by its standard error.  The reason of a child that ran out of
        time and printed nothing is a single line.  Among the reasons given once the
        run children have ended, only that first line starts with ``refused:``.
    """
    _check_arguments(precision, tier, jobs)
    root, timings = _resolved_paths(root, timings)
    start = time.perf_counter()
    if regenerate_inputs and only is not None:
        raise SnapshotError(
            "--regenerate-inputs is refused with --only: the other cases of the "
            "objects would keep outputs computed from the old inputs"
        )
    every_case = snapshot_cases.all_cases()
    selected = select_cases(every_case, tier=tier, only=only)
    if not selected:
        raise SnapshotError(
            f"nothing selected: no case of tier {tier!r} matches {only!r}"
        )
    manifest = _manifest_or_none(root)
    if manifest is not None:
        _require_sound(root)
    try:
        stored = _stored_keys(root)
        existing_inputs = _stored_inputs(root)
    except _UNSOUND_STORE_ERRORS as error:
        raise SnapshotError(f"the store under {root} is not sound: {error}") from error
    if manifest is None and (stored or existing_inputs):
        raise SnapshotError(
            f"the store under {root} holds outputs or inputs but no manifest: it is "
            "not sound"
        )
    by_object = _by_object(selected)
    known = set(_portable_flags())
    replaced = {(precision, case.obj, case.case_id) for case in selected}
    surviving = sum(
        1
        for (stored_precision, obj), keys in stored.items()
        for key in keys
        if f"{obj}/{case_of(key)}" in known
        and (stored_precision, obj, case_of(key)) not in replaced
    )
    current = current_fingerprint()
    recorded = None if manifest is None else Fingerprint(**manifest["fingerprint"])
    refusal = partial_recording_refusal(recorded, current, surviving)
    if refusal is not None:
        raise SnapshotError(f"refused: {refusal}")
    if regenerate_inputs:
        existing_inputs = {
            name: array
            for name, array in existing_inputs.items()
            if not any(name.startswith(obj + "/") for obj in by_object)
        }

    with tempfile.TemporaryDirectory(prefix="copulax-snapshots-") as scratch_name:
        scratch = Path(scratch_name)
        build_root = scratch / "inputs-build"
        inputs_requests = _input_requests(
            by_object,
            every_case,
            existing_inputs,
            root=root,
            build_root=build_root,
            regenerate=regenerate_inputs,
        )
        built: dict = {}
        input_outcomes: dict[str, _ChildOutcome] = {}
        if inputs_requests:
            print(
                f"building the inputs of {len(inputs_requests)} objects in float64",
                flush=True,
            )
            input_outcomes = _run_children(
                inputs_requests, x64=True, jobs=jobs, lines=_input_lines
            )
            failures = _failures(input_outcomes)
            if failures:
                _write_timings(
                    timings, "record", precision, jobs, start, input_outcomes
                )
                raise SnapshotError(
                    "the recording was refused: building the inputs failed; nothing "
                    f"under {root} changed\n" + "\n".join(failures)
                )
            for obj, outcome in input_outcomes.items():
                if outcome.summary and outcome.summary["built"]:
                    built.update(read_inputs(build_root / obj))
        replacement = input_replacement_refusal(existing_inputs, built)
        if replacement is not None:
            _write_timings(timings, "record", precision, jobs, start, input_outcomes)
            raise SnapshotError(
                f"the recording was refused: {replacement}; nothing under {root} "
                "changed"
            )
        inputs = {**existing_inputs, **built}
        if inputs:
            write_inputs(scratch, inputs)

        print(
            f"recording {len(selected)} cases of {len(by_object)} objects in "
            f"{precision}",
            flush=True,
        )
        run_requests = _run_requests(
            by_object,
            precision=precision,
            tier=tier,
            inputs_root=scratch if inputs else None,
            output_root=scratch,
        )
        outcomes = _run_children(
            run_requests, x64=precision == "float64", jobs=jobs, lines=_run_lines
        )
        _write_timings(
            timings, "record", precision, jobs, start, input_outcomes, outcomes
        )
        refusals = _failures(outcomes)
        for obj, case_ids in by_object.items():
            summary = outcomes[obj].summary
            if summary is not None:
                refusals += summary_refusals(
                    precision,
                    obj,
                    case_ids,
                    summary,
                    snapshot_cases.EXPECTED_ERRORS,
                    snapshot_cases.EXPECTED_DTYPES,
                )
        kept_inputs, unread_inputs = _input_plan(inputs, every_case)
        if inputs and not kept_inputs:
            refusals.append(
                "no case reads any stored input any more, and the store cannot remove "
                "its inputs file"
            )
        if refusals:
            raise SnapshotError(
                f"the recording was refused for {len(refusals)} reasons; nothing "
                f"under {root} changed:\n"
                + "\n".join(f"refused: {line}" for line in refusals)
            )

        n_outputs = _merge_outputs(root, scratch, precision, by_object, stored)
    _prune(root, known)
    for name in unread_inputs:
        print(f"removed input {name}: no case reads it", flush=True)
    if kept_inputs:
        write_inputs(root, kept_inputs)
    write_manifest(root, current, _portable_flags())
    print(
        f"recorded {len(selected)} cases, {n_outputs} outputs of {len(by_object)} "
        f"objects in {precision} in {time.perf_counter() - start:.1f} s",
        flush=True,
    )


def _compare_object(
    precision: str,
    obj: str,
    case_ids: Sequence[str],
    stored: Mapping,
    produced: Mapping,
    *,
    mode: str,
) -> tuple[list[Difference], int]:
    """Compare the outputs of the selected cases of one object, in both directions."""
    rtol, atol = CLOSE_TOLERANCE[precision] if mode == "close" else (0.0, 0.0)
    stored_by_case: dict[str, dict] = {}
    for key, array in stored.items():
        stored_by_case.setdefault(case_of(key), {})[key] = array
    produced_by_case: dict[str, dict] = {}
    for key, array in produced.items():
        produced_by_case.setdefault(case_of(key), {})[key] = array
    differences: list[Difference] = []
    n_outputs = 0
    for case_id in case_ids:
        expected = stored_by_case.get(case_id, {})
        actual = produced_by_case.get(case_id, {})
        for key in sorted(expected.keys() | actual.keys()):
            full_key = f"{precision}/{obj}/{key}"
            n_outputs += 1
            if key not in actual:
                differences.append(
                    Difference(full_key, "missing", 0, math.inf, math.inf)
                )
            elif key not in expected:
                differences.append(
                    Difference(full_key, "unexpected", 0, math.inf, math.inf)
                )
            else:
                found = compare(
                    expected[key],
                    actual[key],
                    mode=mode,
                    rtol=rtol,
                    atol=atol,
                    key=full_key,
                )
                if found is not None:
                    differences.append(found)
    return differences, n_outputs


def check(
    *,
    precision: str,
    tier: str,
    root: Path = DATA,
    mode: str = "auto",
    only: str | None = None,
    jobs: int = 1,
    timings: Path | None = None,
) -> list[Difference]:
    """Run the selected cases again and compare their outputs with the store.

    Never writes under ``root``.  The store must be sound first: its manifest
    exists, matches the stored arrays, and carries the portable flags of the case
    list for the selected cases.  In close mode the non-portable cases are skipped
    and counted.  Within a case the outputs are compared by name in both
    directions: a stored output that is not produced now is ``"missing"``, a
    produced output that is not stored ``"unexpected"``.  A selected case whose
    inputs are not stored has never been recorded and cannot run; it is one
    ``"unexpected"`` difference under the key ``"<precision>/<obj>/<case_id>/*"``.
    Prints one line per object, one line per difference (:func:`format_difference`),
    when something differs in exact mode one line per field of the fingerprint that
    differs from the recording's, the line of the mode and, last, the summary line of
    :func:`last_line`.

    Parameters
    ----------
    precision : {"float64", "float32"}
        The precision to check.
    tier : {"eval", "fit", "all"}
        The tier of the cases to check.
    root : pathlib.Path, optional
        The root of the store; a relative path is taken from the working folder.
        Default: :data:`copulax.tests._snapshots.DATA`.
    mode : {"auto", "exact", "close"}, optional
        The comparison; ``auto`` follows :func:`comparison_mode`.  Default
        ``"auto"``.
    only : str, optional
        Check only the cases whose ``"<obj>/<case_id>"`` contains this substring.
        Without it, a stored case of this precision that the case list no longer
        has is reported as ``"missing"``.
    jobs : int, optional
        The number of children run at a time.  Default 1.
    timings : pathlib.Path, optional
        A JSON file outside ``root`` to write the seconds of every case and child
        and the peak memory of every child to (see :func:`_write_timings`).
        Default: none is written.

    Returns
    -------
    list of Difference
        Every difference found, sorted by key; empty when everything matches.

    Raises
    ------
    SnapshotError
        If nothing is selected, the mode is close and every selected case is
        non-portable, so that nothing would be compared (see
        :func:`nothing_compared_refusal`), the store is not sound (a damaged
        archive included), or a child failed or ran out of time.  :func:`main`
        answers it with exit code 2; an exception of any other kind propagates, and
        :func:`main` does not catch it (see there).
    """
    _check_arguments(precision, tier, jobs)
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}, not {mode!r}")
    root, timings = _resolved_paths(root, timings)
    start = time.perf_counter()
    every_case = snapshot_cases.all_cases()
    selected = select_cases(every_case, tier=tier, only=only)
    if not selected:
        raise SnapshotError(
            f"nothing selected: no case of tier {tier!r} matches {only!r}"
        )
    manifest = _manifest_or_none(root)
    if manifest is None:
        raise SnapshotError(f"the store under {root} has no manifest: record first")
    _require_sound(root)
    stored_in_precision = set(stored_objects(root, precision))
    entries = manifest["entries"]
    mismatched = []
    for obj in _by_object(selected):
        if obj not in stored_in_precision:
            continue
        portable = {case.case_id: case.portable for case in selected if case.obj == obj}
        for key in read_outputs(root, precision, obj):
            case_id = case_of(key)
            if case_id in portable:
                full_key = f"{precision}/{obj}/{key}"
                if entries[full_key]["portable"] != portable[case_id]:
                    mismatched.append(full_key)
    if mismatched:
        raise SnapshotError(
            "the store is not sound: the portable flags of these outputs differ "
            "from the case list:\n" + "\n".join(mismatched)
        )

    current = current_fingerprint()
    recorded = Fingerprint(**manifest["fingerprint"])
    chosen, mode_line = comparison_mode(recorded, current, mode)
    compared = [case for case in selected if chosen == "exact" or case.portable]
    n_skipped = len(selected) - len(compared)
    refusal = nothing_compared_refusal(len(selected), len(compared), mode_line)
    if refusal is not None:
        raise SnapshotError(refusal)
    # A case whose inputs are not stored was never recorded and cannot be run: it
    # is one "unexpected" difference, under its case key with the output "*".
    unrecorded = _without_inputs(compared, set(_stored_inputs(root)))
    differences: list[Difference] = [
        Difference(
            f"{precision}/{case.obj}/{case.case_id}/*",
            "unexpected",
            0,
            math.inf,
            math.inf,
        )
        for case in unrecorded
    ]
    unrecorded_ids = {(case.obj, case.case_id) for case in unrecorded}
    by_object = _by_object(
        case for case in compared if (case.obj, case.case_id) not in unrecorded_ids
    )
    n_outputs = 0
    with tempfile.TemporaryDirectory(prefix="copulax-snapshots-") as scratch_name:
        scratch = Path(scratch_name)
        requests = _run_requests(
            by_object,
            precision=precision,
            tier=tier,
            inputs_root=root,
            output_root=scratch,
        )
        outcomes = _run_children(
            requests, x64=precision == "float64", jobs=jobs, lines=_run_lines
        )
        _write_timings(timings, "check", precision, jobs, start, {}, outcomes)
        failures = _failures(outcomes)
        if failures:
            raise SnapshotError("a child failed:\n" + "\n".join(failures))
        for obj, case_ids in by_object.items():
            stored = (
                read_outputs(root, precision, obj) if obj in stored_in_precision else {}
            )
            found, count = _compare_object(
                precision,
                obj,
                case_ids,
                stored,
                read_outputs(scratch, precision, obj),
                mode=chosen,
            )
            differences += found
            n_outputs += count
    if only is None:
        known = set(_portable_flags())
        for obj in sorted(stored_in_precision):
            for key in read_outputs(root, precision, obj):
                if f"{obj}/{case_of(key)}" not in known:
                    differences.append(
                        Difference(
                            f"{precision}/{obj}/{key}", "missing", 0, math.inf, math.inf
                        )
                    )
    differences.sort(key=lambda difference: difference.key)
    for difference in differences:
        print(format_difference(difference), flush=True)
    # In exact mode, whether asked for or chosen by auto, every field that differs is
    # named: auto chooses exact when the deciding fields are equal, so a difference
    # found then may come from the Python or NumPy version.
    if differences and chosen == "exact":
        for change in fingerprint_changes(
            recorded, current, fields=tuple(Fingerprint.__dataclass_fields__)
        ):
            print(f"the environment differs from the recording: {change}", flush=True)
    print(mode_line, flush=True)
    print(
        last_line(
            mode=chosen,
            n_cases=len(compared),
            n_outputs=n_outputs,
            n_skipped=n_skipped,
            n_differences=len(differences),
        ),
        flush=True,
    )
    return differences


def _read_any_manifest(path: Path) -> dict:
    """Read a manifest given as a store's root folder or as a file under any name."""
    try:
        return read_manifest(path) if path.is_dir() else read_manifest_file(path)
    except (FileNotFoundError, ValueError) as error:
        raise SnapshotError(f"cannot read the manifest {path}: {error}") from error


def _positive_int(text: str) -> int:
    """Read the value of ``--jobs``: a positive integer."""
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, not {text!r}")
    return value


def _parser() -> argparse.ArgumentParser:
    """Return the parser of the command line."""
    parser = argparse.ArgumentParser(
        prog="python -m copulax.tests._snapshots",
        description="Record and check the outputs of the library's public methods.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("record", "check"):
        command = commands.add_parser(name)
        command.add_argument("--precision", required=True, choices=PRECISIONS)
        command.add_argument("--tier", required=True, choices=TIER_CHOICES)
        command.add_argument("--only", default=None)
        command.add_argument("--root", type=Path, default=DATA)
        command.add_argument("--jobs", type=_positive_int, default=1)
        command.add_argument("--timings", type=Path, default=None)
        if name == "record":
            command.add_argument("--regenerate-inputs", action="store_true")
        else:
            command.add_argument("--mode", choices=MODES, default="auto")
    diff = commands.add_parser("diff")
    diff.add_argument("old", type=Path)
    diff.add_argument("new", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return its exit code.

    Parameters
    ----------
    argv : sequence of str, optional
        The arguments after the program name.  Default: ``sys.argv[1:]``.

    Returns
    -------
    int
        0 when nothing differs, 1 when something does, 2 when nothing was selected,
        a check would compare nothing, the store is not sound, the recording was
        refused, a child failed, or the arguments are not valid.

    Raises
    ------
    Exception
        Any exception other than :class:`SnapshotError`, which is answered with 2,
        is not caught.  Run as ``python -m copulax.tests._snapshots``, Python then
        prints its traceback and the process ends with exit code 1, the code of
        differences, from which only the traceback tells it apart.
    """
    try:
        arguments = _parser().parse_args(argv)
    except SystemExit as exit_:
        return exit_.code if isinstance(exit_.code, int) else 2
    try:
        if arguments.command == "record":
            record(
                precision=arguments.precision,
                tier=arguments.tier,
                root=arguments.root,
                only=arguments.only,
                regenerate_inputs=arguments.regenerate_inputs,
                jobs=arguments.jobs,
                timings=arguments.timings,
            )
            return 0
        if arguments.command == "check":
            differences = check(
                precision=arguments.precision,
                tier=arguments.tier,
                root=arguments.root,
                mode=arguments.mode,
                only=arguments.only,
                jobs=arguments.jobs,
                timings=arguments.timings,
            )
            return 1 if differences else 0
        lines = diff_manifests(
            _read_any_manifest(arguments.old), _read_any_manifest(arguments.new)
        )
        for line in lines:
            print(line)
        return 1 if lines else 0
    except SnapshotError as error:
        print(str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
