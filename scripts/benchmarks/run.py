"""Time the public methods of CopulAX, each case in a fresh process.

Usage, from the root of the repository::

    .venv/bin/python scripts/benchmarks/run.py --list
    .venv/bin/python scripts/benchmarks/run.py --out FILE.json --only ppf/normal
    .venv/bin/python scripts/benchmarks/run.py \\
        --out scripts/benchmarks/results/baseline-2026-12.json

``--list`` prints every case id in the order the cases run, their number, and the
configurations that are not run with their reasons.  ``--only SUBSTRING`` keeps the
cases (and the configurations not run) whose id contains ``SUBSTRING``, and the
smaller sizes that a later size of a stepped case needs (see below).  The cases are
described in ``cases.py`` beside this script.  Both first check that no case id,
run or not run, is contained in another, so that a whole id given to ``--only``
selects exactly its own case; if one is, the runner names the pair and exits with
2.

How a case is measured
----------------------
Every case runs in a fresh Python process, one at a time, with JAX's 64-bit mode
switched on and without a persistent compilation cache (``JAX_COMPILATION_CACHE_DIR``
is removed from its environment).  The record of each case holds:

``import_module`` and ``import_s``
    The public subpackage that holds the case's object, such as
    ``copulax.univariate``, and the seconds of importing it, after ``jax`` has been
    imported and its 64-bit mode switched on.  The import runs ``import copulax``
    first by itself; it is what a user of the case writes before the first call.
``first_call_s``
    The seconds of the first call of the timed method in the process, compilation
    included, until everything it returns is ready (``jax.block_until_ready``).
    The set-up that reads the parameters and draws the data runs before it and is
    not timed; a fit's set-up runs the object's sampler.
``run_s``, ``run_s_all`` and ``repeats``
    The further calls, each the same call with the same arguments: ``run_s_all``
    holds the seconds of each that ended, ``repeats`` their number and ``run_s``
    their median, null when none ended.  Five are planned, or nine in a
    ``fitter-repeat`` case; one if the first call took more than 60 seconds, and
    none if it took more than 600.
``repeats_planned``
    Written only where the first call ended and fewer further calls ended than
    were planned after it (a case stopped by a limit, or whose process raised or
    ended during a further call): the number planned.
``peak_rss_mb``
    The peak resident memory of the process over its whole life (the interpreter,
    the imports, the set-up and every call), from ``resource.getrusage``, whose
    ``ru_maxrss`` is in bytes on macOS and in kilobytes on Linux; written in MB of
    2**20 bytes.  Null for a process that was stopped, whose own peak is not known.
``rss_at_stop_mb``
    Written only for a process stopped by a limit: the resident memory, in MB, that
    the watch read when it stopped the process (null if it could not be read at
    that moment).
``fingerprint``
    ``copulax.tests._snapshots.store.current_fingerprint()`` in the process of the
    case: the system, the machine, the release of the operating system, the number
    of logical CPUs and the versions of Python, jax, jaxlib and numpy.

The two ``fitter-repeat`` cases also report ``peak_rss_after_call_mb``, the peak
resident memory of the process so far after each call, and
``peak_growth_mb_per_call``, the mean rise of that reading per call from the second
call on.  That is the memory a call leaves behind only as long as nothing is freed
between calls.

Limits, steps and order
-----------------------
This process reads the resident memory of each child four times a second and stops
a child above its limit, 8 GB (12 GB for the case of a million Frank draws), or one
that has run for more than 1,800 seconds.  A child that ends by itself with a peak
above its limit passed it between two readings and fails on memory in the same
way.  A case that fails on time or memory, or whose call raises, is written with
its error, the other cases still run, and the runner exits with 1.

The cases whose memory grows with their size are approached in steps, each size a
case of its own (``cases.py`` names them).  The first two sizes of such a case
always run.  Every later size runs only if the peak extrapolated from the peaks of
the two sizes before it, measured in this run (in proportion to the size for the
root-finding quantile and the Frank draws, to its square for Kendall's tau), times
the margin :data:`STEP_MARGIN`, is under its limit; otherwise it is refused: it is
listed under ``not_run`` with the two peaks, the extrapolated peak and the margin,
and in ``refused``, and the runner exits with 1, for the case was meant to run and
gave no figure.  Once a size has failed, been stopped or been refused, the larger
sizes of that case do not start; they are listed under ``not_run`` with that
reason.  A later size never starts without the peaks of the two sizes before it
from the same run: if ``--only`` selects it without its smaller sizes, they run
first, and the runner says so.

Multivariate and copula fits run at d = 2, then at d = 5, then at d = 10, and a
method whose case failed on time or memory at one dimension is not run at the
larger ones.  The configurations listed as not run before the run starts (in
``cases.py``) do not change the exit code.

The results
-----------
The JSON file named by ``--out`` holds the fingerprint, the load averages at the
start and at the end (``os.getloadavg``), the seconds of the whole run, every case,
``not_run`` and ``refused`` (the ids of the sizes refused on their extrapolated
peak).  The fingerprint is that of the process that lists the cases, with five
more fields: ``power_start`` and ``power_end``, the power state at the start and at
the end of the run where the system offers it (on macOS the source of ``pmset -g
batt`` and the ``powermode`` or ``lowpowermode`` line of ``pmset -g``; elsewhere
null); and, read once at the start, ``copulax``, the installed version of the
library (``importlib.metadata``), ``commit``, the full hash of the commit that the
repository of this script is at (``git rev-parse HEAD``), and ``tracked_changes``,
the number of tracked files that differ from that commit (the lines of ``git status
--porcelain --untracked-files=no``), the last two null where git or a work tree is
missing.  No path is written.  A baseline is taken at a commit with no tracked
change, and its results are committed after it.

The file is written again after every case, so that a run that is stopped keeps
what it has.  A markdown table with the same name and the suffix ``.md`` is written
beside it.  Paths in error texts are shortened to the path inside the repository,
and the home folder to ``~``.

The runner needs a Unix system: it reads the memory of its children with ``ps`` and
their peaks with the standard library's ``resource``.  It uses the standard library
only; the cases use NumPy, JAX and the package.
"""

import argparse
import importlib.metadata
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

#: This script, and the root of the repository it belongs to.
SCRIPT = Path(__file__).resolve()
REPOSITORY = SCRIPT.parents[2]

#: The longest a child may run, in seconds.
TIME_LIMIT_S = 1_800

#: The seconds between two readings of a child's resident memory.  A child has been
#: seen to grow by close to 2 GB in one second, so a reading a second would let it
#: pass its limit by as much before it is stopped.
POLL_S = 0.25

#: A first call longer than this many seconds leaves one further call, and one
#: longer than the second none.
SLOW_FIRST_CALL_S = 60
VERY_SLOW_FIRST_CALL_S = 600

#: The margin of a later size of a stepped case: it starts only if the peak
#: extrapolated from the two sizes before it, times this factor, is under its
#: limit.  It comes from the one under-prediction measured: in the first baseline,
#: of December 2026, the million Frank draws reached at least 13,569 MB, 1.36 times
#: the 9,968 MB extrapolated from the peaks at 10,000 and 100,000 draws.
STEP_MARGIN = 1.5

#: The longest a call of ``git`` that reads the commit of the code may take, in
#: seconds.
GIT_TIME_LIMIT_S = 60

#: The limits of the process that lists the cases: it imports the package and
#: builds small parameter sets only.
LISTING_LIMIT_MB = 8 * 1024
LISTING_TIME_LIMIT_S = 600

#: The longest error text written for a case, in characters.
ERROR_CHARACTERS = 1_000


# ---------------------------------------------------------------------------
# The child processes
# ---------------------------------------------------------------------------


def _peak_rss_mb() -> float:
    """Return the peak resident memory of this process so far, in MB of 2**20 bytes.

    Returns:
        ``ru_maxrss`` of ``resource.getrusage``, which is in bytes on macOS and in
        kilobytes on Linux, converted to MB.
    """
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def _repeats(planned: int, first_call_s: float) -> int:
    """Return the number of further calls after a first call of the given length.

    Args:
        planned: The number of further calls of the case.
        first_call_s: The seconds of the first call.

    Returns:
        ``planned``; one if the first call took more than 60 seconds; none if it
        took more than 600.
    """
    if first_call_s > VERY_SLOW_FIRST_CALL_S:
        return 0
    if first_call_s > SLOW_FIRST_CALL_S:
        return 1
    return planned


def _child(case_text: str, events_path: Path) -> int:
    """Run one case in this process and report it, event by event.

    The events are JSON lines appended to ``events_path`` and flushed one by one,
    so that a process stopped from outside leaves what it measured: ``import``,
    ``fingerprint``, one ``call`` per call that returned (its index, its seconds
    and the peak resident memory so far), and ``end`` with the final peak and, if
    something raised, the error.  The number of further calls follows from the
    first call by :func:`_repeats`, which the parent applies as well.

    Args:
        case_text: The case, as JSON.
        events_path: The file the events are appended to.

    Returns:
        0 if every call returned, 1 if something raised.
    """
    case = json.loads(case_text)
    with events_path.open("a", encoding="utf-8") as events:

        def emit(**fields: Any) -> None:
            events.write(json.dumps(fields) + "\n")
            events.flush()

        stage = "import"
        try:
            import importlib

            import jax

            jax.config.update("jax_enable_x64", True)
            started = time.perf_counter()
            importlib.import_module(case["import_module"])
            emit(event="import", import_s=time.perf_counter() - started)

            stage = "set-up"
            import dataclasses

            import cases as case_module

            from copulax.tests._snapshots import store

            fingerprint = dataclasses.asdict(store.current_fingerprint())
            emit(event="fingerprint", fingerprint=fingerprint)
            call = case_module.prepare(case)

            stage = "first call"
            started = time.perf_counter()
            jax.block_until_ready(call())
            first_call_s = time.perf_counter() - started
            emit(
                event="call", index=0, seconds=first_call_s, peak_rss_mb=_peak_rss_mb()
            )

            repeats = _repeats(case["further_calls"], first_call_s)
            for index in range(1, repeats + 1):
                stage = f"further call {index}"
                started = time.perf_counter()
                jax.block_until_ready(call())
                seconds = time.perf_counter() - started
                emit(
                    event="call",
                    index=index,
                    seconds=seconds,
                    peak_rss_mb=_peak_rss_mb(),
                )
        except Exception as exc:
            error = f"{stage}: {type(exc).__name__}: {exc}"
            emit(event="end", peak_rss_mb=_peak_rss_mb(), error=error)
            return 1
        emit(event="end", peak_rss_mb=_peak_rss_mb())
    return 0


def _list_child(path: Path) -> int:
    """List the cases in this process and write them, with the fingerprint, as JSON.

    Args:
        path: The file the listing is written to.

    Returns:
        0.
    """
    import dataclasses

    import jax

    jax.config.update("jax_enable_x64", True)

    import cases as case_module

    from copulax.tests._snapshots import store

    cases, not_run = case_module.list_cases()
    listing = {
        "fingerprint": dataclasses.asdict(store.current_fingerprint()),
        "cases": cases,
        "not_run": not_run,
    }
    path.write_text(json.dumps(listing), encoding="utf-8")
    return 0


# ---------------------------------------------------------------------------
# Watching a child
# ---------------------------------------------------------------------------


def _resident_mb(pid: int) -> float | None:
    """Return the resident memory of a process in MB, read with ``ps``.

    Args:
        pid: The process id.

    Returns:
        The resident set size in MB of 2**20 bytes (``ps`` gives kilobytes on
        macOS and on Linux), or None if the process has ended.
    """
    output = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True
    ).stdout.strip()
    return int(output) / 1024 if output else None


def _watch(
    command: list[str], *, limit_mb: int, time_limit_s: int, log_path: Path
) -> tuple[int, str | None, float | None]:
    """Run a child, reading its resident memory often, and stop it at a limit.

    The resident memory is read every ``POLL_S`` seconds.  The child's standard
    output and error go to ``log_path``.  The child is stopped through the handle
    this process holds, never by its name.

    Args:
        command: The child's command line.
        limit_mb: The resident memory above which the child is stopped, in MB.
        time_limit_s: The seconds after which the child is stopped.
        log_path: The file of the child's output.

    Returns:
        The child's exit code; why it was stopped, or None if it ended by itself;
        and the resident memory in MB of the reading at which it was stopped, or
        None if it ended by itself or that reading found no process.
    """
    env = {
        name: value
        for name, value in os.environ.items()
        if name != "JAX_COMPILATION_CACHE_DIR"
    }
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
        )
    started = time.monotonic()
    stop = None
    resident: float | None = None
    try:
        while True:
            try:
                process.wait(timeout=POLL_S)
                break
            except subprocess.TimeoutExpired:
                pass
            elapsed = time.monotonic() - started
            resident = _resident_mb(process.pid)
            if resident is not None and resident > limit_mb:
                stop = (
                    f"stopped by the memory limit: resident memory {resident:,.0f} MB "
                    f"after {elapsed:,.1f} s, above the limit of {limit_mb:,} MB"
                )
            elif elapsed > time_limit_s:
                stop = f"stopped by the time limit of {time_limit_s:,} s"
            if stop is not None:
                process.kill()
                process.wait()
                break
    except BaseException:
        process.kill()
        process.wait()
        raise
    return process.returncode, stop, resident if stop is not None else None


# ---------------------------------------------------------------------------
# One case, as seen from the parent
# ---------------------------------------------------------------------------


def _shorten(text: str) -> str:
    """Shorten paths in an error text and bound its length.

    Args:
        text: The error text.

    Returns:
        The text on one line, with the repository's root removed from the paths
        inside it, the home folder written as ``~``, and at most
        :data:`ERROR_CHARACTERS` characters.
    """
    text = text.replace(f"{REPOSITORY}{os.sep}", "").replace(str(REPOSITORY), ".")
    text = text.replace(str(Path.home()), "~")
    text = " ".join(text.split())
    if len(text) > ERROR_CHARACTERS:
        omitted = len(text) - ERROR_CHARACTERS
        text = f"{text[:ERROR_CHARACTERS]} [{omitted:,} characters omitted]"
    return text


def _read_events(path: Path) -> list[dict[str, Any]]:
    """Read the events a child wrote, up to a line cut short by a stop.

    Args:
        path: The child's events file.

    Returns:
        The events in the order they were written; none if the file is missing.
    """
    if not path.exists():
        return []
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return events


def _last_line(path: Path) -> str:
    """Return the last line of a child's output that is not empty, or ``""``."""
    if not path.exists():
        return ""
    lines = [line for line in path.read_text(errors="replace").splitlines() if line]
    return lines[-1] if lines else ""


def _seconds(value: float | None) -> float | None:
    """Round seconds to the microsecond, keeping None."""
    return None if value is None else round(value, 6)


def _megabytes(value: float | None) -> float | None:
    """Round megabytes to a tenth, keeping None."""
    return None if value is None else round(value, 1)


def _result(
    case: dict[str, Any],
    events: list[dict[str, Any]],
    code: int,
    stop: str | None,
    rss_at_stop: float | None,
    log_path: Path,
) -> tuple[dict[str, Any], str | None]:
    """Assemble the result of a case from its child's events and its end.

    A child that ended by itself with a peak above its limit has passed the limit
    between two readings of the watch: it fails on memory as a stopped child does,
    whatever the moment of the readings.

    Args:
        case: The case.
        events: The events its child wrote.
        code: The child's exit code.
        stop: Why the child was stopped, or None.
        rss_at_stop: The resident memory in MB of the reading at which the child
            was stopped, or None.
        log_path: The child's output, whose last line describes a child that
            ended without reporting its end.

    Returns:
        The case's id, ``import_module``, the five fields, ``repeats`` and
        ``run_s_all``, the memory after every call for a case that asks for it, and
        ``error`` where there is one.  ``repeats`` is the number of further calls
        that ended, so it always equals the length of ``run_s_all``; where the
        first call ended and fewer further calls ended than were planned after it,
        ``repeats_planned`` gives the number planned.  ``peak_rss_mb`` is the
        child's own final reading, so it is null for a child that was stopped or
        ended without reporting; a stopped child's record has ``rss_at_stop_mb``.
        Then why the case failed on time or memory, or None.
    """
    import_s: float | None = None
    first_call_s: float | None = None
    peak: float | None = None
    fingerprint: dict[str, str] | None = None
    error: str | None = None
    further: list[float] = []
    after_call: list[float] = []
    ended = False
    for event in events:
        kind = event["event"]
        if kind == "import":
            import_s = event["import_s"]
        elif kind == "fingerprint":
            fingerprint = event["fingerprint"]
        elif kind == "call":
            after_call.append(event["peak_rss_mb"])
            if event["index"] == 0:
                first_call_s = event["seconds"]
            else:
                further.append(event["seconds"])
        elif kind == "end":
            ended = True
            peak = event["peak_rss_mb"]
            error = event.get("error")
    failure = stop
    if stop is not None:
        peak, error = None, stop
    elif not ended:
        error = f"the process ended with exit code {code} before reporting its end"
        line = _last_line(log_path)
        if line:
            error = f"{error}; its last output: {line}"
    elif error is None and code != 0:
        error = f"the process reported its end but exited with code {code}"
    if failure is None and peak is not None and peak > case["limit_mb"]:
        failure = (
            f"its peak resident memory, {peak:,.0f} MB, passed the limit of "
            f"{case['limit_mb']:,} MB between two readings of the watch"
        )
        error = failure if error is None else f"{error}; {failure}"
    result: dict[str, Any] = {
        "id": case["id"],
        "import_module": case["import_module"],
        "import_s": _seconds(import_s),
        "first_call_s": _seconds(first_call_s),
        "run_s": _seconds(statistics.median(further)) if further else None,
        "peak_rss_mb": _megabytes(peak),
    }
    if stop is not None:
        result["rss_at_stop_mb"] = _megabytes(rss_at_stop)
    result["fingerprint"] = fingerprint
    result["repeats"] = len(further)
    if first_call_s is not None:
        planned = _repeats(case["further_calls"], first_call_s)
        if len(further) < planned:
            result["repeats_planned"] = planned
    result["run_s_all"] = [_seconds(seconds) for seconds in further]
    if case.get("per_call_memory"):
        result["peak_rss_after_call_mb"] = [_megabytes(mb) for mb in after_call]
        result["peak_growth_mb_per_call"] = (
            _megabytes((after_call[-1] - after_call[0]) / (len(after_call) - 1))
            if len(after_call) > 1
            else None
        )
    if error is not None:
        result["error"] = _shorten(error)
    return result, failure


def _run_case(
    case: dict[str, Any], work: Path, position: int
) -> tuple[dict[str, Any], str | None]:
    """Run one case in a fresh process under the limits, and return its result.

    Args:
        case: The case.
        work: A folder for the child's events and output.
        position: The case's position in the run, which names its files.

    Returns:
        The result and the failure on time or memory of :func:`_result`.
    """
    events_path = work / f"case-{position}.jsonl"
    log_path = work / f"case-{position}.log"
    command = [
        sys.executable,
        str(SCRIPT),
        "--child",
        json.dumps(case),
        "--events",
        str(events_path),
    ]
    code, stop, rss_at_stop = _watch(
        command,
        limit_mb=case["limit_mb"],
        time_limit_s=TIME_LIMIT_S,
        log_path=log_path,
    )
    return _result(case, _read_events(events_path), code, stop, rss_at_stop, log_path)


def _extrapolate(
    case: dict[str, Any], done: dict[str, dict[str, Any]]
) -> tuple[float, str]:
    """Extrapolate the peak of a later size of a stepped case, with the margin.

    The peak is taken as a constant plus a part in proportion to the size
    (``"linear"``) or to its square (``"square"``), through the peaks of the two
    sizes before it; a fall between the two counts as no growth.  The figure the
    runner compares with the limit is that peak times :data:`STEP_MARGIN`.

    Args:
        case: A size of a stepped case after its first two.
        done: The results of the cases run so far, by id.

    Returns:
        The extrapolated peak times the margin, in MB, and a sentence giving the
        two peaks, the extrapolated peak and the margin.

    Raises:
        RuntimeError: If either of the two sizes before it has no peak in this
            run.  The run prevents it: the smaller sizes run first, and a size that
            failed, was stopped or was refused keeps the larger ones from starting.
    """
    steps = case["steps"]
    index = steps["index"]
    peaks = []
    for step_id in steps["ids"][index - 2 : index]:
        result = done.get(step_id)
        if result is None or "error" in result or result["peak_rss_mb"] is None:
            raise RuntimeError(
                f"{case['id']} was about to be decided without the peak of the "
                f"smaller size {step_id} from this run"
            )
        peaks.append(result["peak_rss_mb"])
    power = 2 if steps["growth"] == "square" else 1
    small, middle, size = steps["sizes"][index - 2 : index + 1]
    slope = max(peaks[1] - peaks[0], 0.0) / (middle**power - small**power)
    predicted = peaks[1] + slope * (size**power - middle**power)
    margined = predicted * STEP_MARGIN
    growth = "its square" if power == 2 else "the size"
    sentence = (
        f"the peaks {peaks[0]:,.1f} MB at {small:,} and {peaks[1]:,.1f} MB at "
        f"{middle:,}, extrapolated in proportion to {growth}, give "
        f"{predicted:,.1f} MB at {size:,}; times the margin of {STEP_MARGIN:g}, "
        f"{margined:,.1f} MB"
    )
    return margined, sentence


def _reason_not_to_run(
    case: dict[str, Any],
    done: dict[str, dict[str, Any]],
    failed: dict[str, str],
    halted: dict[str, str],
) -> tuple[str | None, bool]:
    """Return why a case is not run, and whether it is refused.

    Args:
        case: The case.
        done: The results of the cases run so far, by id.
        failed: For each group (a method of a multivariate or copula fit) whose
            case failed on time or memory at a smaller dimension, which case and
            why.
        halted: For each stepped case (its ``series``) of which a size has
            failed, been stopped or been refused, which size and what happened.

    Returns:
        The reason, or None if the case runs; and whether the case is a later
        size of a stepped case refused on its extrapolated peak.
    """
    group = case.get("group")
    if group is not None and group in failed:
        return f"{failed[group]}, so the method is not run at a larger dimension", False
    steps = case.get("steps")
    if steps is None:
        return None, False
    if steps["series"] in halted:
        return f"{halted[steps['series']]}, so no larger size starts", False
    if steps["index"] < 2:
        return None, False
    margined, sentence = _extrapolate(case, done)
    limit = f"the limit of {case['limit_mb']:,} MB"
    if margined >= case["limit_mb"]:
        return f"{sentence}, not under {limit}", True
    print(f"         {case['id']}: {sentence}, under {limit}; it runs", flush=True)
    return None, False


# ---------------------------------------------------------------------------
# The machine's state, and the files of the results
# ---------------------------------------------------------------------------


def _power_state() -> dict[str, str] | None:
    """Read the power source and the energy mode, on macOS.

    Returns:
        ``{"source", "setting", "mode"}``: the source named on the first line of
        ``pmset -g batt`` (such as ``"AC Power"``), and the name and the value of
        the ``powermode`` or ``lowpowermode`` line of ``pmset -g``.  None on other
        systems, or if ``pmset`` cannot be read.
    """
    if sys.platform != "darwin" or shutil.which("pmset") is None:
        return None
    try:
        battery = subprocess.run(
            ["pmset", "-g", "batt"], capture_output=True, text=True, timeout=30
        ).stdout
        settings = subprocess.run(
            ["pmset", "-g"], capture_output=True, text=True, timeout=30
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    lines = battery.splitlines()
    if not lines:
        return None
    named = re.search(r"'([^']+)'", lines[0])
    source = named.group(1) if named else lines[0].strip()
    setting = mode = ""
    for line in settings.splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0] in ("powermode", "lowpowermode"):
            setting, mode = fields[0], fields[1]
            break
    return {"source": source, "setting": setting, "mode": mode}


def _load_average() -> list[float]:
    """Return the load averages over 1, 5 and 15 minutes, rounded to a hundredth."""
    return [round(load, 2) for load in os.getloadavg()]


def _git(*arguments: str) -> str | None:
    """Run ``git`` in the folder of this script and return its output.

    ``--no-optional-locks`` keeps ``git status`` from rewriting the index, which
    leaves its output unchanged.

    Args:
        *arguments: The command of ``git`` and its arguments.

    Returns:
        The standard output, or None if ``git`` is missing, fails (as it does
        outside a work tree) or takes longer than :data:`GIT_TIME_LIMIT_S`.
    """
    git = shutil.which("git")
    if git is None:
        return None
    try:
        completed = subprocess.run(
            [git, "--no-optional-locks", "-C", str(SCRIPT.parent), *arguments],
            capture_output=True,
            text=True,
            timeout=GIT_TIME_LIMIT_S,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout if completed.returncode == 0 else None


def _code_state() -> dict[str, Any]:
    """Read which code a run measures.

    Returns:
        ``{"copulax", "commit", "tracked_changes"}``: the installed version of the
        library, from ``importlib.metadata`` (None if it is not installed); the
        full hash of the commit the repository of this script is at, from ``git
        rev-parse HEAD``; and the number of tracked files that differ from that
        commit, the lines of ``git status --porcelain --untracked-files=no``.  The
        last two are None where git or a work tree is missing.  No path.
    """
    try:
        version: str | None = importlib.metadata.version("copulax")
    except importlib.metadata.PackageNotFoundError:
        version = None
    head = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no")
    if head is None or status is None:
        return {"copulax": version, "commit": None, "tracked_changes": None}
    return {
        "copulax": version,
        "commit": head.strip(),
        "tracked_changes": sum(1 for line in status.splitlines() if line.strip()),
    }


def _replace(path: Path, text: str) -> None:
    """Write a file under a temporary name beside it, then move it into place."""
    partial = path.with_name(f".{path.name}.partial")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, path)


def _cell(value: float | None, digits: str) -> str:
    """Format a number of the table, or an empty cell for None."""
    return "" if value is None else format(value, digits)


def _cases(count: int) -> str:
    """Return a number of cases in words, such as ``"1 case"`` or ``"3 cases"``."""
    return f"{count} case" if count == 1 else f"{count} cases"


def _power_sentence(start: dict[str, str] | None, end: dict[str, str] | None) -> str:
    """Describe the power state of a run for the heading of its table."""

    def describe(state: dict[str, str] | None) -> str:
        if state is None:
            return "not read"
        return f"{state['source']}, {state['setting']} {state['mode']}"

    if start is None and end is None and sys.platform != "darwin":
        return "Power: not read (it is read on macOS only)."
    if end is None:
        sentence = f"Power: {describe(start)} at the start."
    elif start == end:
        sentence = f"Power: {describe(start)}, at the start and at the end."
    else:
        sentence = (
            f"Power: {describe(start)} at the start, {describe(end)} at the end. "
            "The power state changed during the run, so its figures are not "
            "comparable with each other."
        )
    if any(state and "Battery" in state["source"] for state in (start, end)):
        sentence += (
            " Part of the run was on battery power, and figures taken on battery "
            "are not comparable with figures taken on mains."
        )
    return sentence


def _code_sentence(fingerprint: dict[str, Any]) -> str:
    """Describe the code a run measured for the heading of its table.

    Args:
        fingerprint: The fingerprint of the results, with ``copulax``, ``commit``
            and ``tracked_changes``.

    Returns:
        The installed version of the library, the first twelve characters of the
        commit, and, where tracked files differed from the commit, how many.
    """
    version = fingerprint["copulax"]
    sentence = (
        "copulax: no installed version found"
        if version is None
        else f"copulax {version}"
    )
    commit, changes = fingerprint["commit"], fingerprint["tracked_changes"]
    if commit is None:
        return f"{sentence}; no commit read (git or a work tree is missing)."
    sentence += f", commit {commit[:12]}"
    if changes == 0:
        return f"{sentence}."
    files = "file" if changes == 1 else "files"
    return (
        f"{sentence}, with changes to {changes} tracked {files}: the code measured "
        "is not the code of the commit."
    )


def _table(results: dict[str, Any]) -> str:
    """Return the markdown table of the results.

    Args:
        results: The contents of the JSON file.

    Returns:
        A heading that names the machine, the code measured, the power state and
        the load averages; one row per case; the memory after every call of the
        cases that report it; and the configurations not run.
    """
    fingerprint = results["fingerprint"]
    load = results["load_average"]
    cases = results["cases"]
    not_run = results["not_run"]
    failed = sum("error" in case for case in cases)
    lines = [
        "# CopulAX benchmarks",
        "",
        f"{fingerprint['system']} {fingerprint['release']} on "
        f"{fingerprint['machine']}, {fingerprint['cpus']} logical CPUs; Python "
        f"{fingerprint['python']}, jax {fingerprint['jax']}, jaxlib "
        f"{fingerprint['jaxlib']}, numpy {fingerprint['numpy']}.",
        _code_sentence(fingerprint),
        _power_sentence(fingerprint["power_start"], fingerprint["power_end"]),
        "Load average over 1, 5 and 15 minutes: "
        + ", ".join(f"{value:.2f}" for value in load["start"])
        + " at the start"
        + (
            "."
            if load["end"] is None
            else "; "
            + ", ".join(f"{value:.2f}" for value in load["end"])
            + " at the end."
        ),
    ]
    if results["total_s"] is None:
        lines.append(f"{_cases(len(cases))} run so far; the run has not ended.")
    else:
        lines.append(
            f"{_cases(len(cases))} run, {failed} with an error, "
            f"{_refused(len(results['refused']))} refused, {len(not_run)} not run "
            f"in all; {results['total_s']:,.0f} s in all."
        )
    lines += [
        "",
        "Seconds and MB (2**20 bytes).  `repeats` is the number of further calls "
        "that ended, written `k of m` where fewer than the m planned ended, and "
        "`run_s` is their median.",
        "",
        "| case | import_module | import_s | first_call_s | run_s | repeats | "
        "peak_rss_mb | error |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for case in cases:
        error = case.get("error", "").replace("|", "\\|")
        repeats = str(case["repeats"])
        if "repeats_planned" in case:
            repeats += f" of {case['repeats_planned']}"
        lines.append(
            f"| `{case['id']}` | `{case['import_module']}` | "
            f"{_cell(case['import_s'], '.4g')} | "
            f"{_cell(case['first_call_s'], '.4g')} | {_cell(case['run_s'], '.4g')} | "
            f"{repeats} | {_cell(case['peak_rss_mb'], ',.1f')} | {error} |"
        )
    repeated = [case for case in cases if "peak_rss_after_call_mb" in case]
    if repeated:
        lines += ["", "## Peak memory after every call", ""]
        for case in repeated:
            readings = ", ".join(f"{mb:,.1f}" for mb in case["peak_rss_after_call_mb"])
            growth = case["peak_growth_mb_per_call"]
            lines.append(
                f"- `{case['id']}`: {readings} MB; a rise of "
                f"{_cell(growth, ',.1f') or 'nothing measurable'} MB per call from "
                "the second call on."
            )
    lines += ["", "## Not run", ""]
    lines += [f"- `{entry['id']}`: {entry['reason']}" for entry in not_run] or ["None."]
    return "\n".join(lines) + "\n"


def _write(out: Path, results: dict[str, Any]) -> None:
    """Write the JSON file of the results and the markdown table beside it."""
    _replace(out, json.dumps(results, indent=2, allow_nan=False) + "\n")
    _replace(out.with_suffix(".md"), _table(results))


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def _listing(work: Path) -> dict[str, Any]:
    """List the cases in a child process under the limits.

    Args:
        work: A folder for the listing and the child's output.

    Returns:
        ``{"fingerprint", "cases", "not_run"}`` as :func:`_list_child` writes it.

    Raises:
        SystemExit: If the child fails, with its output.
    """
    path = work / "listing.json"
    log_path = work / "listing.log"
    code, stop, _ = _watch(
        [sys.executable, str(SCRIPT), "--list-to", str(path)],
        limit_mb=LISTING_LIMIT_MB,
        time_limit_s=LISTING_TIME_LIMIT_S,
        log_path=log_path,
    )
    if stop is not None or code != 0 or not path.exists():
        output = log_path.read_text(errors="replace")[-4_000:]
        raise SystemExit(
            f"listing the cases failed ({stop or f'exit code {code}'}):\n{output}"
        )
    listing: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return listing


def _selected(entries: list[dict[str, Any]], only: str | None) -> list[dict[str, Any]]:
    """Keep the entries whose id contains ``only``, or all of them."""
    return [entry for entry in entries if only is None or only in entry["id"]]


def _with_smaller_sizes(
    cases: list[dict[str, Any]], selected: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[str]]:
    """Add to the selected cases the smaller sizes that their later sizes need.

    A later size of a stepped case is decided on the peaks of the two sizes before
    it, measured in the same run, and the second of those on the two before it in
    turn: every smaller size of the case has to run first.

    Args:
        cases: Every case, in the order they run.
        selected: The cases ``--only`` selects.

    Returns:
        The cases to run, in the order they run, and one sentence for each later
        size selected without all of its smaller sizes, naming the ones added.
    """
    chosen = {case["id"] for case in selected}
    notes = []
    for case in selected:
        steps = case.get("steps")
        if steps is None or steps["index"] < 2:
            continue
        added = [
            step_id
            for step_id in steps["ids"][: steps["index"]]
            if step_id not in chosen
        ]
        if added:
            chosen.update(added)
            notes.append(
                f"--only selects {case['id']} without the smaller sizes on whose "
                "peaks in the same run it is decided, so they run first: "
                + ", ".join(added)
            )
    return [case for case in cases if case["id"] in chosen], notes


def _print_list(cases: list[dict[str, Any]], not_run: list[dict[str, Any]]) -> None:
    """Print every case id with its position, their number and the ones not run."""
    for position, case in enumerate(cases, 1):
        print(f"{position:4d}  {case['id']}")
    print(_cases(len(cases)))
    print(f"{len(not_run)} not run" + (":" if not_run else ""))
    for entry in not_run:
        print(f"      {entry['id']}: {entry['reason']}")


def _contained_ids(listing: dict[str, Any]) -> list[tuple[str, str]]:
    """Return every pair of listed ids, run or not run, of which one contains the other.

    Args:
        listing: The listing of :func:`_listing`.

    Returns:
        ``(contained, containing)`` pairs, in the order of the listing; none if a
        whole id given to ``--only`` selects exactly its own case.
    """
    ids = [entry["id"] for entry in [*listing["cases"], *listing["not_run"]]]
    return [
        (inner, outer)
        for inner in ids
        for outer in ids
        if inner != outer and inner in outer
    ]


def _refused(count: int) -> str:
    """Return a number of sizes refused in words, such as ``"1 size"``."""
    return f"{count} size" if count == 1 else f"{count} sizes"


def _check_ids(listing: dict[str, Any]) -> int | None:
    """Print the ids of which one contains the other, and return 2 if there are any.

    Args:
        listing: The listing of :func:`_listing`.

    Returns:
        2 if a listed id is contained in another, None otherwise.
    """
    pairs = _contained_ids(listing)
    for inner, outer in pairs:
        print(
            f"the case id {inner!r} is contained in the case id {outer!r}, so "
            "--only with the first would select both",
            file=sys.stderr,
        )
    return 2 if pairs else None


def _run(out: Path, only: str | None) -> int:
    """Run the cases one at a time and write the results after every case.

    Args:
        out: The JSON file of the results.
        only: The substring that selects the cases, or None for all.

    Returns:
        0 if every case that ran returned its calls and no size of a stepped case
        was refused; 1 if a case failed or was stopped, or a size was refused; 2
        if a listed id is contained in another or no case is selected.
    """
    started = time.monotonic()
    code_state = _code_state()
    power_start = _power_state()
    load_start = _load_average()
    with tempfile.TemporaryDirectory(prefix="copulax-benchmarks-") as folder:
        work = Path(folder)
        listing = _listing(work)
        code = _check_ids(listing)
        if code is not None:
            return code
        selected = _selected(listing["cases"], only)
        if not selected:
            print(f"no case id contains {only!r}", file=sys.stderr)
            return 2
        cases, notes = _with_smaller_sizes(listing["cases"], selected)
        for note in notes:
            print(note, flush=True)
        results: dict[str, Any] = {
            "fingerprint": {
                **listing["fingerprint"],
                **code_state,
                "power_start": power_start,
                "power_end": None,
            },
            "load_average": {"start": load_start, "end": None},
            "total_s": None,
            "cases": [],
            "not_run": _selected(listing["not_run"], only),
            "refused": [],
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        _write(out, results)
        done: dict[str, dict[str, Any]] = {}
        failed_groups: dict[str, str] = {}
        halted: dict[str, str] = {}
        for position, case in enumerate(cases, 1):
            label = f"[{position:3d}/{len(cases)}] {case['id']}"
            steps = case.get("steps")
            reason, refused = _reason_not_to_run(case, done, failed_groups, halted)
            if reason is not None:
                results["not_run"].append({"id": case["id"], "reason": reason})
                if refused:
                    results["refused"].append(case["id"])
                    halted[steps["series"]] = f"the size {case['id']} was refused"
                print(f"{label}: not run: {reason}", flush=True)
                _write(out, results)
                continue
            case_started = time.monotonic()
            result, failure = _run_case(case, work, position)
            results["cases"].append(result)
            done[case["id"]] = result
            if failure is not None and "group" in case:
                failed_groups[case["group"]] = (
                    f"{case['id']} failed on time or memory ({failure})"
                )
            if steps is not None and "error" in result:
                what = "was stopped" if "rss_at_stop_mb" in result else "failed"
                halted[steps["series"]] = (
                    f"the size {case['id']} {what} ({result['error']})"
                )
            _write(out, results)
            took = time.monotonic() - case_started
            if "error" in result:
                print(f"{label}: {result['error']} ({took:,.1f} s)", flush=True)
            else:
                print(
                    f"{label}: first {result['first_call_s']:.4g} s, run "
                    f"{_cell(result['run_s'], '.4g') or '-'} s, peak "
                    f"{result['peak_rss_mb']:,.1f} MB ({took:,.1f} s)",
                    flush=True,
                )
        results["fingerprint"]["power_end"] = _power_state()
        results["load_average"]["end"] = _load_average()
        results["total_s"] = round(time.monotonic() - started, 1)
        _write(out, results)
    failed = sum("error" in result for result in results["cases"])
    print(
        f"{_cases(len(results['cases']))} run, {failed} with an error, "
        f"{_refused(len(results['refused']))} refused, {len(results['not_run'])} "
        f"not run in all; {results['total_s']:,.1f} s",
        flush=True,
    )
    return 1 if failed or results["refused"] else 0


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and list the cases, run them, or run one child.

    Args:
        argv: The arguments, without the program's name; ``sys.argv[1:]`` if None.

    Returns:
        The exit code: 0; 1 if a case failed or was stopped, or a size of a
        stepped case was refused; 2 for a command line that cannot run, or a
        listed id contained in another.
    """
    parser = argparse.ArgumentParser(
        description="Time the public methods of CopulAX, each case in a fresh process."
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="the JSON file of the results; the markdown table is written beside it",
    )
    parser.add_argument(
        "--only",
        metavar="SUBSTRING",
        help=(
            "run only the cases whose id contains SUBSTRING, and the smaller sizes "
            "that a later size of a stepped case needs"
        ),
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="print every case id and their number, and the configurations not run",
    )
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument("--events", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--list-to", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.child is not None:
        if args.events is None:
            parser.error("--child needs --events")
        return _child(args.child, args.events)
    if args.list_to is not None:
        return _list_child(args.list_to)

    try:
        import resource  # noqa: F401
    except ImportError:
        print(
            "run.py needs a Unix system: it reads memory with the resource module "
            "and ps, which this system does not offer.",
            file=sys.stderr,
        )
        return 2
    if shutil.which("ps") is None:
        print("run.py needs the ps command to watch its children.", file=sys.stderr)
        return 2

    if args.list:
        with tempfile.TemporaryDirectory(prefix="copulax-benchmarks-") as folder:
            listing = _listing(Path(folder))
        code = _check_ids(listing)
        if code is not None:
            return code
        cases, notes = _with_smaller_sizes(
            listing["cases"], _selected(listing["cases"], args.only)
        )
        for note in notes:
            print(note)
        _print_list(cases, _selected(listing["not_run"], args.only))
        return 0
    if args.out is None:
        parser.error("--out is required unless --list is given")
    if args.out.suffix != ".json":
        parser.error("--out must name a .json file")
    return _run(args.out, args.only)


if __name__ == "__main__":
    sys.exit(main())
