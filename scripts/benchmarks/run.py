"""Time the public methods of CopulAX, each case in a fresh process.

Usage, from the root of the repository::

    .venv/bin/python scripts/benchmarks/run.py --list
    .venv/bin/python scripts/benchmarks/run.py --add-inputs
    .venv/bin/python scripts/benchmarks/run.py --out FILE.json --only ppf/normal
    .venv/bin/python scripts/benchmarks/run.py \\
        --out scripts/benchmarks/results/baseline-2026-12.json

``--list`` prints every case id in the order the cases run, their number, and the
configurations that are not run with their reasons.  ``--only SUBSTRING`` keeps the
cases (and the configurations not run) whose id contains ``SUBSTRING``, and the
smaller sizes that a later size of a stepped case needs (see below).  The cases are
described in ``cases.py`` beside this script.  Both first check that no case id,
run or not run, is contained in another, so that a whole id given to ``--only``
selects exactly its own case; if one is, the runner names the pair and stops.  Where
``--only`` keeps no case but some configurations not run, ``--list`` prints those
with their reasons and exits 0, and a run stops with exit code 2 before it measures
anything, saying how many configurations are not run; where it keeps nothing at all,
both stop with exit code 2.

The inputs
----------
The cases that fit data, and Kendall's tau, read them from files in the folder
:data:`INPUTS`, which ``cases.py`` names and describes; no measuring process calls a
sampler or draws a random number, except the Frank draws, whose call is the
sampler.  ``--add-inputs`` makes every file the cases name that does not exist, each
in a fresh process that the watch reads and stops as it does a case's (at the file's
memory limit and :data:`TIME_LIMIT_S`), and measures nothing.  Unlike a case, a
process that ends by itself with a peak above that limit, passed between two
readings, does not fail: the line of its file gives the peak.  A file that exists is
never opened for writing, and a new one is written under a temporary name in the
same folder and then linked to its name.  It prints one line
per file (added, present, or failed with the reason) and a count.  A run whose
cases need a file that does not exist stops before its first case and names the
files and the command that makes them.  The record of a case that reads a file names
it (``input``) and gives the SHA-256 of its bytes (``input_sha256``), read at the
start of the run; the process of the case checks the bytes it reads against it.

The bytecode
------------
Before it lists the cases, a run makes current the bytecode of everything a case can
import, so that no measuring process compiles a module it imports, whatever state the
environment was left in.  (The script itself is compiled from source at every start of
a child, as any script run as ``__main__`` is, the same amount in every run.)  The step
is one child process that runs the standard library's ``compileall``
(``python -m compileall -q -j 1 --invalidation-mode timestamp``, which compiles in that
one process and starts no workers, so that the watch reads the memory of all of the
step and its stop ends all of it) over the standard library, the
environment's packages (``purelib`` and ``platlib`` of ``sysconfig``), the folder of
the ``copulax`` package the cases import (found with ``importlib.util.find_spec``,
which does not import it) and the folder of this script.  For every source whose
bytecode is missing or out of date it writes the bytecode file into the
``__pycache__`` folder beside the source, or under the folder that
``PYTHONPYCACHEPREFIX`` names where that is set, as an import would, and it leaves
those files there.  A source that does not compile, or a folder that cannot be
written, is left as it is (an import from a folder that cannot be written compiles
its sources every time), and the exit code of ``compileall`` is not read.  The run
prints the seconds of the step, and stops before its first case if the step passes
:data:`BYTECODE_TIME_LIMIT_S` seconds or its process is stopped by the watch or ended
by a signal.  ``--list`` and ``--add-inputs`` do not run the step.

How a case is measured
----------------------
Every case runs in a fresh Python process, one at a time, with JAX's 64-bit mode
switched on and without a persistent compilation cache (``JAX_COMPILATION_CACHE_DIR``
is removed from its environment).  After the first call, one call is timed alone.
If it took :data:`MEASUREMENT_S` seconds or longer, or the case is a stepped one, it
is the first measurement, of one call.  Otherwise it calibrates the others: a
measurement is then as many calls as that call's time fits into
:data:`MEASUREMENT_S` seconds, rounded up and at most
:data:`MAX_CALLS_PER_MEASUREMENT`, made one after another, each waited for, with one
clock around them all.  ``cases.MEASUREMENTS`` measurements are planned, or
``cases.FITTER_MEASUREMENTS`` in a ``fitter-repeat`` case; one if the first call
took more than :data:`SLOW_FIRST_CALL_S` seconds, and none if it took more than
:data:`VERY_SLOW_FIRST_CALL_S`.  A case of the last kind ends without an error and
without a measurement (``run_s`` null); it does not change the exit code, and the last
line of the run counts and names it.  The record of each case holds:

``import_module`` and ``import_s``
    The public subpackage that holds the case's object, such as
    ``copulax.univariate``, and the seconds of importing it, after ``jax`` has been
    imported and its 64-bit mode switched on.  The import runs ``import copulax``
    first by itself; it is what a user of the case writes before the first call.
``first_call_s``
    The seconds of the first call of the timed method in the process, compilation
    included, until everything it returns is ready (``jax.block_until_ready``).
    The set-up that reads the parameters or the input file runs before it and is
    not timed.
``calls_per_measurement`` and ``calibration_s``
    The number of calls of a measurement, null where no call after the first was
    timed (none was planned, or the process ended first); and, only where a call
    calibrated it, the seconds of that call.
``run_s``, ``run_s_all`` and ``repeats``
    The seconds per call of each measurement that ended (``run_s_all``), their
    number (``repeats``) and their median (``run_s``, null when none ended).
``repeats_planned``
    Written only where the first call ended and fewer measurements ended than were
    planned after it (a case stopped by the runner, or whose process raised or
    ended during a later call): the number planned.
``peak_rss_after_setup_mb``
    The peak resident memory of the process so far, read by the process itself
    after the set-up, before the first call.
``peak_rss_after_first_call_mb``
    The same, after the first call.
``peak_rss_after_measurement_mb``
    The same, after each measurement that ended: a list.
``peak_growth_mb_per_call``
    The last figure of ``peak_rss_after_measurement_mb`` less
    ``peak_rss_after_first_call_mb``, divided by the number of calls made from the
    first call's end to the end of that measurement (a calibrating call included),
    to four decimal places; null when no measurement ended.  It is the rise of the
    process's peak per call after the first, and no more: it is not the memory a
    call needs, and zero does not mean that the calls keep nothing, since calls that
    stay under the peak of the first call read zero whatever they keep, while a first
    rise larger than the later ones raises the figure.
``peak_rss_mb``
    The peak resident memory of the process over its whole life (the interpreter,
    the imports, the set-up and every call), from ``resource.getrusage``, whose
    ``ru_maxrss`` is in bytes on macOS and in kilobytes on Linux.  Null for a
    process that was stopped, whose own peak is not known.
``rss_at_stop_mb``
    Written only for a process stopped by the runner: the resident memory that the
    watch read when it stopped the process (null if that reading gave no figure).
``input`` and ``input_sha256``
    Written only for a case that reads an input file (see above).
``fingerprint``
    ``copulax.tests._snapshots.store.current_fingerprint()`` in the process of the
    case: the system, the machine, the release of the operating system, the number
    of logical CPUs and the versions of Python, jax, jaxlib and numpy.

Every memory figure is in MB of 2**20 bytes.

Limits, steps and order
-----------------------
This process reads the resident memory of each child with ``ps`` every
:data:`POLL_S` seconds, each reading allowed :data:`PS_TIME_LIMIT_S` seconds, and
stops a child above the memory limit of its case (``limit_mb``:
``cases.MEMORY_LIMIT_MB``, or ``cases.FRANK_FULL_LIMIT_MB`` for the largest Frank
draws), one that has run for more than :data:`TIME_LIMIT_S` seconds, and one whose
memory :data:`MISSED_READINGS` readings in a row could not read while it ran.  A
child that ends by itself with a peak above its limit passed it between two
readings and fails on memory in the same way, and a child ended by a signal the
runner did not send fails with the signal named.  A case that fails, is stopped or
raises is written with its error, and the other cases still run.

The cases whose memory grows with their size are approached in steps, each size a
case of its own (``cases.py`` names them).  The first two sizes of such a case
always run.  Every later size runs only if the peak extrapolated from the peaks of
the two sizes before it, measured in this run (in proportion to the size for the
root-finding quantile and the Frank draws, to its square for Kendall's tau), times
the margin :data:`STEP_MARGIN`, is under its limit; otherwise it is refused: it is
listed under ``not_run`` with the two peaks, the extrapolated peak and the margin,
and in ``refused``.  Once a size has failed, been stopped or been refused, the
larger sizes of that case do not start; they are listed under ``not_run`` with that
reason.  A later size never starts without the peaks of the two sizes before it
from the same run: if ``--only`` selects it without its smaller sizes, they run
first, and the runner says so.

Multivariate and copula fits run at each dimension of ``cases.DIMENSIONS`` in turn,
and a method whose case was stopped, passed its memory limit or was ended by a
signal at one dimension is not run at the larger ones.  The configurations listed
as not run before the run starts (in ``cases.py``) do not change the exit code.

The results
-----------
The JSON file named by ``--out`` holds the fingerprint, the load averages at the
start and at the end (``os.getloadavg``), the seconds of the whole run, every case,
``not_run`` and ``refused`` (the ids of the sizes refused on their extrapolated
peak).  The fingerprint is that of the process that lists the cases, with six more
fields: ``package``, ``"repository"`` if the ``copulax`` that process imported lies
in the ``copulax`` folder of the repository of this script and ``"elsewhere"`` if not
(a copy installed without ``-e`` is elsewhere, even in an environment inside the
repository); ``power_start`` and
``power_end``, the power state at the start and at the end of the run where the
system offers it (on macOS the source of ``pmset -g batt`` and the ``powermode`` or
``lowpowermode`` line of ``pmset -g``; elsewhere null); and, read once at the start,
``copulax``, the installed version of the library (``importlib.metadata``),
``commit``, the full hash of the commit that the repository of this script is at
(``git rev-parse HEAD``), and ``tracked_changes``, the number of tracked files that
differ from that commit (the lines of ``git status --porcelain
--untracked-files=no``).  ``commit`` and ``tracked_changes`` are null where git or a
work tree is missing, and where ``package`` is ``"elsewhere"``.  No path is written.
A baseline is taken at a commit with no tracked change, and its results are
committed after it.

The file is written again after every case, so that a run that is stopped keeps
what it has.  A markdown table with the same name and the suffix ``.md`` is written
beside it.  Paths in error texts are shortened to the path inside the repository,
and the home folder to ``~``.

The runner needs a Unix system: it reads the memory of its children with ``ps`` and
their peaks with the standard library's ``resource``.  It uses the standard library
only; the cases use NumPy, JAX and the package.

Exit codes
----------
0
    Every selected case ran, none failed, and no size was refused; with
    ``--add-inputs``, every input file exists at the end; ``--list`` printed the
    cases and the configurations not run that its selection keeps.
1
    A case failed or was stopped, or the step that makes the bytecode current or the
    process that lists the cases failed; with ``--add-inputs``, a file could not be
    made.
2
    The command line, the inputs or the system: a selection with no case to run
    (with ``--out``), a selection with no case and no configuration not run (with
    ``--list``), a case id contained in another, an input file that does not exist,
    or a system without the ``resource`` module or the ``ps`` command, which
    ``--list``, ``--add-inputs`` and a run check for before anything else.
3
    No case failed, and at least one size of a stepped case was refused on its
    extrapolated memory.

A case whose first call took more than ``VERY_SLOW_FIRST_CALL_S`` seconds has no
measurement but has not failed: it changes neither 0 nor 3, and the last line of the
run counts and names it.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

#: This script, the root of the repository it belongs to, and the folder of the
#: input files of the cases.
SCRIPT = Path(__file__).resolve()
REPOSITORY = SCRIPT.parents[2]
INPUTS = SCRIPT.parent / "inputs"

#: The longest a child may run, in seconds.
TIME_LIMIT_S = 1_800

#: The seconds between two readings of a child's resident memory.  A child has been
#: seen to grow by close to 2 GB in one second, so a reading a second would let it
#: pass its limit by as much before it is stopped.
POLL_S = 0.25

#: The longest one reading of ``ps`` may take, in seconds, and the number of
#: readings in a row that may give no figure while the child runs before it is
#: stopped: a watch that cannot read the memory does not protect the machine.
PS_TIME_LIMIT_S = 5
MISSED_READINGS = 3

#: A first call longer than this many seconds leaves one measurement, and one
#: longer than the second none.
SLOW_FIRST_CALL_S = 60
VERY_SLOW_FIRST_CALL_S = 600

#: A call after the first that is shorter than ``MEASUREMENT_S`` seconds calibrates
#: the measurements: each is as many calls as fit into that time, at most
#: ``MAX_CALLS_PER_MEASUREMENT``.  One call of a millisecond is mostly dispatch and
#: scheduling, and a timing of it says little about the method.
MEASUREMENT_S = 0.1
MAX_CALLS_PER_MEASUREMENT = 100_000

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

#: The limits of the process that makes the bytecode current.  The step is that one
#: process (``compileall -j 1`` starts no workers), so the memory limit holds for all
#: of it and a stop of the watch ends all of it.
BYTECODE_LIMIT_MB = 8 * 1024
BYTECODE_TIME_LIMIT_S = 900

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


def _planned_measurements(planned: int, first_call_s: float) -> int:
    """Return the number of measurements after a first call of the given length.

    Args:
        planned: The number of measurements of the case.
        first_call_s: The seconds of the first call.

    Returns:
        ``planned``; one if the first call took more than
        :data:`SLOW_FIRST_CALL_S` seconds; none if it took more than
        :data:`VERY_SLOW_FIRST_CALL_S`.
    """
    if first_call_s > VERY_SLOW_FIRST_CALL_S:
        return 0
    if first_call_s > SLOW_FIRST_CALL_S:
        return 1
    return planned


def _calls_per_measurement(calibration_s: float) -> int:
    """Return the number of calls of a measurement after a calibrating call.

    Args:
        calibration_s: The seconds of the calibrating call, under
            :data:`MEASUREMENT_S`.

    Returns:
        :data:`MEASUREMENT_S` divided by ``calibration_s``, rounded up, and at
        most :data:`MAX_CALLS_PER_MEASUREMENT`; the most for a call that the clock
        did not see take any time.
    """
    if calibration_s <= 0:
        return MAX_CALLS_PER_MEASUREMENT
    return min(math.ceil(MEASUREMENT_S / calibration_s), MAX_CALLS_PER_MEASUREMENT)


def _child(case_text: str, events_path: Path) -> int:
    """Run one case in this process and report it, event by event.

    The events are JSON lines appended to ``events_path`` and flushed one by one,
    so that a process stopped from outside leaves what it measured: ``import``;
    ``fingerprint``; ``setup`` with the peak resident memory after the set-up;
    ``first_call`` with its seconds and the peak after it; ``calibration`` with
    the seconds of a calibrating call and the calls of a measurement, where a call
    calibrates them; one ``measurement`` per measurement that ended, with its
    index, its calls, its seconds per call and the peak after it; and ``end`` with
    the final peak and, if something raised, the error.  The number of
    measurements follows from the first call by :func:`_planned_measurements`,
    which the parent applies as well.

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
            emit(event="setup", peak_rss_mb=_peak_rss_mb())

            stage = "first call"
            started = time.perf_counter()
            jax.block_until_ready(call())
            first_call_s = time.perf_counter() - started
            emit(event="first_call", seconds=first_call_s, peak_rss_mb=_peak_rss_mb())

            planned = _planned_measurements(case["measurements"], first_call_s)
            if planned:
                stage = "second call"
                started = time.perf_counter()
                jax.block_until_ready(call())
                seconds = time.perf_counter() - started
                if "steps" in case or seconds >= MEASUREMENT_S:
                    calls, first_index = 1, 2
                    emit(
                        event="measurement",
                        index=1,
                        calls=1,
                        seconds=seconds,
                        peak_rss_mb=_peak_rss_mb(),
                    )
                else:
                    calls, first_index = _calls_per_measurement(seconds), 1
                    emit(event="calibration", seconds=seconds, calls=calls)
                for index in range(first_index, planned + 1):
                    stage = f"measurement {index}"
                    started = time.perf_counter()
                    for _ in range(calls):
                        jax.block_until_ready(call())
                    seconds = (time.perf_counter() - started) / calls
                    emit(
                        event="measurement",
                        index=index,
                        calls=calls,
                        seconds=seconds,
                        peak_rss_mb=_peak_rss_mb(),
                    )
        except Exception as exc:
            error = f"{stage}: {type(exc).__name__}: {exc}"
            emit(event="end", peak_rss_mb=_peak_rss_mb(), error=error)
            return 1
        emit(event="end", peak_rss_mb=_peak_rss_mb())
    return 0


def _input_child(spec_text: str, events_path: Path) -> int:
    """Make one input file in this process and report it as one ``end`` event.

    Args:
        spec_text: The input file of the listing, as JSON, with ``path`` (the file
            to make) and ``partial`` (the temporary name to write under).
        events_path: The file the event is appended to.

    Returns:
        0 if the file exists at the end, 1 if something raised.
    """
    spec = json.loads(spec_text)
    with events_path.open("a", encoding="utf-8") as events:

        def emit(**fields: Any) -> None:
            events.write(json.dumps(fields) + "\n")
            events.flush()

        try:
            import jax

            jax.config.update("jax_enable_x64", True)

            import cases as case_module

            outcome = case_module.write_input(spec, spec["path"], spec["partial"])
            size = Path(spec["path"]).stat().st_size
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            emit(event="end", peak_rss_mb=_peak_rss_mb(), error=error)
            return 1
        emit(event="end", outcome=outcome, bytes=size, peak_rss_mb=_peak_rss_mb())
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

    import copulax
    from copulax.tests._snapshots import store

    cases, not_run, inputs = case_module.list_cases()
    listing = {
        "fingerprint": dataclasses.asdict(store.current_fingerprint()),
        "package": _package_place(copulax.__file__),
        "cases": cases,
        "not_run": not_run,
        "inputs": inputs,
    }
    path.write_text(json.dumps(listing), encoding="utf-8")
    return 0


def _package_place(package_file: str | os.PathLike[str]) -> str:
    """Say whether a ``copulax`` package is the source folder of this repository.

    Args:
        package_file: The ``__init__.py`` of the package, as ``copulax.__file__``
            gives it.

    Returns:
        ``"repository"`` if the file lies in the ``copulax`` folder of the repository
        of this script, after symbolic links are resolved on both sides;
        ``"elsewhere"`` if not.  A copy installed without ``-e`` lies in an
        environment's ``site-packages``, which is elsewhere even when the
        environment is inside the repository.
    """
    package = Path(package_file).resolve()
    inside = package.is_relative_to(REPOSITORY / "copulax")
    return "repository" if inside else "elsewhere"


# ---------------------------------------------------------------------------
# Watching a child
# ---------------------------------------------------------------------------


def _resident_mb(pid: int) -> float | None:
    """Return the resident memory of a process in MB, read with ``ps``.

    Args:
        pid: The process id.

    Returns:
        The resident set size in MB of 2**20 bytes (``ps`` gives kilobytes on
        macOS and on Linux); None if the reading gives no figure: ``ps`` failed,
        printed nothing (as for a process that has ended) or took longer than
        :data:`PS_TIME_LIMIT_S` seconds.
    """
    try:
        completed = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=PS_TIME_LIMIT_S,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    output = completed.stdout.strip()
    if completed.returncode != 0 or not output:
        return None
    try:
        return int(output) / 1024
    except ValueError:
        return None


def _signal_name(number: int) -> str:
    """Name a signal by its number, such as ``"signal 9 (SIGKILL)"``."""
    try:
        return f"signal {number} ({signal.Signals(number).name})"
    except ValueError:
        return f"signal {number}"


def _watch(
    command: list[str], *, limit_mb: int, time_limit_s: int, log_path: Path
) -> tuple[int, str | None, float | None]:
    """Run a child, reading its resident memory often, and stop it at a limit.

    The resident memory is read every :data:`POLL_S` seconds.  A reading that
    gives no figure while the child still runs is a missed reading, and after
    :data:`MISSED_READINGS` of them in a row the child is stopped: the watch no
    longer protects the machine.  The child's standard output and error go to
    ``log_path``.  The child is stopped through the handle this process holds,
    never by its name.  Only the child itself is read and stopped, not processes
    it starts: a command run through this function must not start processes of its
    own (the bytecode step runs ``compileall -j 1`` for this reason).

    Args:
        command: The child's command line.
        limit_mb: The resident memory above which the child is stopped, in MB.
        time_limit_s: The seconds after which the child is stopped.
        log_path: The file of the child's output.

    Returns:
        The child's exit code (negative for a signal); why it was stopped, or None
        if it ended by itself or was ended by a signal this process did not send;
        and the resident memory in MB of the reading at which it was stopped, or
        None if it was not stopped or that reading gave no figure.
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
    missed = 0
    try:
        while True:
            try:
                process.wait(timeout=POLL_S)
                break
            except subprocess.TimeoutExpired:
                pass
            elapsed = time.monotonic() - started
            resident = _resident_mb(process.pid)
            if resident is None:
                if process.poll() is not None:
                    break
                missed += 1
                if missed >= MISSED_READINGS:
                    stop = (
                        "stopped because the watch could not read its resident "
                        f"memory in {missed} readings in a row, after {elapsed:,.1f} s"
                    )
            else:
                missed = 0
                if resident > limit_mb:
                    stop = (
                        f"stopped by the memory limit: resident memory "
                        f"{resident:,.0f} MB after {elapsed:,.1f} s, above the limit "
                        f"of {limit_mb:,} MB"
                    )
            if stop is None and elapsed > time_limit_s:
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
    """Round seconds to the nanosecond, keeping None."""
    return None if value is None else round(value, 9)


def _megabytes(value: float | None) -> float | None:
    """Round megabytes to a tenth, keeping None."""
    return None if value is None else round(value, 1)


def _with_last_line(text: str, log_path: Path) -> str:
    """Append the last line of a child's output to a description of its end.

    Args:
        text: How the child ended.
        log_path: The child's output, which is deleted with the run's temporary
            folder: its last line is often the only word on why a child crashed.

    Returns:
        ``text``, followed by ``; its last output:`` and that line if there is one.
    """
    line = _last_line(log_path)
    return f"{text}; its last output: {line}" if line else text


def _ended_without_report(code: int, log_path: Path) -> str:
    """Describe a child that ended without reporting its end, from its last output."""
    return _with_last_line(
        f"the process ended with exit code {code} before reporting its end", log_path
    )


def _ended_by_signal(code: int) -> str:
    """Describe a child ended by a signal the runner did not send.

    Args:
        code: The child's exit code, the negative number of the signal.

    Returns:
        A sentence that names the signal.
    """
    return (
        f"the process was ended by {_signal_name(-code)}, which the runner did not send"
    )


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
    whatever the moment of the readings.  A child ended by a signal this process
    did not send fails with that signal named, and its error text ends with the last
    line of the child's output where there is one, after any error the child
    reported before the signal; so does the error text of a child that ended
    without reporting its end.

    Args:
        case: The case.
        events: The events its child wrote.
        code: The child's exit code, negative for a signal.
        stop: Why the child was stopped, or None.
        rss_at_stop: The resident memory in MB of the reading at which the child
            was stopped, or None.
        log_path: The child's output, whose last line is added to the error text of
            a child that ended without reporting its end and of one ended by a
            signal this process did not send.

    Returns:
        The record of the case, with the fields the module docstring lists:
        ``repeats`` always equals the length of ``run_s_all``, ``repeats_planned``
        is written where the first call ended and fewer measurements ended than
        were planned after it, and a stopped child's record has ``rss_at_stop_mb``
        and a null ``peak_rss_mb``.  Then the failure that keeps the larger sizes
        of a stepped case and the larger dimensions of a method from starting (a
        stop, a peak above the limit, a signal from outside), or None.
    """
    import_s: float | None = None
    first_call_s: float | None = None
    calibration_s: float | None = None
    calls: int | None = None
    setup_peak: float | None = None
    first_call_peak: float | None = None
    peak: float | None = None
    fingerprint: dict[str, str] | None = None
    error: str | None = None
    measured: list[tuple[float, float]] = []
    ended = False
    for event in events:
        kind = event["event"]
        if kind == "import":
            import_s = event["import_s"]
        elif kind == "fingerprint":
            fingerprint = event["fingerprint"]
        elif kind == "setup":
            setup_peak = event["peak_rss_mb"]
        elif kind == "first_call":
            first_call_s, first_call_peak = event["seconds"], event["peak_rss_mb"]
        elif kind == "calibration":
            calibration_s, calls = event["seconds"], event["calls"]
        elif kind == "measurement":
            calls = event["calls"]
            measured.append((event["seconds"], event["peak_rss_mb"]))
        elif kind == "end":
            ended = True
            peak = event["peak_rss_mb"]
            error = event.get("error")
    failure = stop
    if stop is not None:
        peak, error = None, stop
    elif code < 0:
        failure = _ended_by_signal(code)
        signalled = _with_last_line(failure, log_path)
        error = signalled if error is None else f"{error}; {signalled}"
    elif not ended:
        error = _ended_without_report(code, log_path)
    elif error is None and code != 0:
        error = f"the process reported its end but exited with code {code}"
    if failure is None and peak is not None and peak > case["limit_mb"]:
        failure = (
            f"its peak resident memory, {peak:,.0f} MB, passed the limit of "
            f"{case['limit_mb']:,} MB between two readings of the watch"
        )
        error = failure if error is None else f"{error}; {failure}"
    run_s_all = [seconds for seconds, _ in measured]
    after_measurement = [peak_mb for _, peak_mb in measured]
    growth = None
    if measured and first_call_peak is not None and calls is not None:
        calls_after_first = (calibration_s is not None) + len(measured) * calls
        growth = round((after_measurement[-1] - first_call_peak) / calls_after_first, 4)
    result: dict[str, Any] = {"id": case["id"], "import_module": case["import_module"]}
    if "input" in case:
        result["input"] = case["input"]
        result["input_sha256"] = case["input_sha256"]
    result["import_s"] = _seconds(import_s)
    result["first_call_s"] = _seconds(first_call_s)
    if calibration_s is not None:
        result["calibration_s"] = _seconds(calibration_s)
    result["calls_per_measurement"] = calls
    result["run_s"] = _seconds(statistics.median(run_s_all)) if run_s_all else None
    result["run_s_all"] = [_seconds(seconds) for seconds in run_s_all]
    result["repeats"] = len(run_s_all)
    if first_call_s is not None:
        planned = _planned_measurements(case["measurements"], first_call_s)
        if len(run_s_all) < planned:
            result["repeats_planned"] = planned
    result["peak_rss_after_setup_mb"] = _megabytes(setup_peak)
    result["peak_rss_after_first_call_mb"] = _megabytes(first_call_peak)
    result["peak_rss_after_measurement_mb"] = [
        _megabytes(peak_mb) for peak_mb in after_measurement
    ]
    result["peak_growth_mb_per_call"] = growth
    result["peak_rss_mb"] = _megabytes(peak)
    if stop is not None:
        result["rss_at_stop_mb"] = _megabytes(rss_at_stop)
    result["fingerprint"] = fingerprint
    if error is not None:
        result["error"] = _shorten(error)
    return result, failure


def _run_case(
    case: dict[str, Any], work: Path, position: int
) -> tuple[dict[str, Any], str | None]:
    """Run one case in a fresh process under the limits, and return its result.

    Args:
        case: The case, with ``input_path`` and ``input_sha256`` where it reads a
            file.
        work: A folder for the child's events and output.
        position: The case's position in the run, which names its files.

    Returns:
        The record and the failure of :func:`_result`.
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
            case failed at a smaller dimension in a way that keeps the larger ones
            from starting, which case and why.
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
        fingerprint: The fingerprint of the results, with ``package``,
            ``copulax``, ``commit`` and ``tracked_changes``.

    Returns:
        The installed version of the library, the first twelve characters of the
        commit, and, where tracked files differed from the commit, how many; or
        why no commit is given.
    """
    version = fingerprint["copulax"]
    sentence = (
        "copulax: no installed version found"
        if version is None
        else f"copulax {version}"
    )
    if fingerprint["package"] != "repository":
        return (
            f"{sentence}, imported from outside the repository of the runner, so no "
            "commit is given."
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
        A heading that names the machine, the code measured, the power state, the
        load averages and what a measurement is; one row per case; and the
        configurations not run.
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
        "Seconds and MB (2**20 bytes).  After the first call one call is timed "
        f"alone: if it took {MEASUREMENT_S:g} s or longer, or the case is a stepped "
        "one, it is the first measurement, of one call; otherwise "
        "`calls_per_measurement` is as many calls as its time fits into "
        f"{MEASUREMENT_S:g} s, rounded up and at most "
        f"{MAX_CALLS_PER_MEASUREMENT:,}.  A measurement is that many calls under one "
        "clock, and its figure is its seconds per call.  `run_s` is the median of "
        "the figures, and `repeats` the number of measurements that ended, written "
        "`k of m` where fewer than the m planned ended.  "
        "`peak_rss_after_first_call_mb` is the peak resident memory of the process "
        "after the first call, and `peak_growth_mb_per_call` its rise from there to "
        "the last measurement, per call made after the first.",
        "",
        "| case | import_module | import_s | first_call_s | calls_per_measurement | "
        "run_s | repeats | peak_rss_after_first_call_mb | peak_growth_mb_per_call | "
        "peak_rss_mb | error |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for case in cases:
        error = case.get("error", "").replace("|", "\\|")
        repeats = str(case["repeats"])
        if "repeats_planned" in case:
            repeats += f" of {case['repeats_planned']}"
        calls = case["calls_per_measurement"]
        lines.append(
            f"| `{case['id']}` | `{case['import_module']}` | "
            f"{_cell(case['import_s'], '.4g')} | "
            f"{_cell(case['first_call_s'], '.4g')} | "
            f"{'' if calls is None else f'{calls:,}'} | "
            f"{_cell(case['run_s'], '.4g')} | {repeats} | "
            f"{_cell(case['peak_rss_after_first_call_mb'], ',.1f')} | "
            f"{_cell(case['peak_growth_mb_per_call'], ',.4f')} | "
            f"{_cell(case['peak_rss_mb'], ',.1f')} | {error} |"
        )
    lines += ["", "## Not run", ""]
    lines += [f"- `{entry['id']}`: {entry['reason']}" for entry in not_run] or ["None."]
    return "\n".join(lines) + "\n"


def _write(out: Path, results: dict[str, Any]) -> None:
    """Write the JSON file of the results and the markdown table beside it."""
    _replace(out, json.dumps(results, indent=2, allow_nan=False) + "\n")
    _replace(out.with_suffix(".md"), _table(results))


# ---------------------------------------------------------------------------
# The inputs
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    """Return the SHA-256 of a file's bytes, in hexadecimal."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _input_names(cases: list[dict[str, Any]]) -> list[str]:
    """Return the names of the input files the cases read, each once, in order."""
    return list(dict.fromkeys(case["input"] for case in cases if "input" in case))


def _make_input(
    spec: dict[str, Any], work: Path, position: int
) -> tuple[str, str, float | None]:
    """Make one input file in a fresh process under the limits of a case.

    Args:
        spec: The input file, as the listing describes it.
        work: A folder for the child's events and output.
        position: The file's position in the listing, which names the child's
            files.

    Returns:
        ``"added"``, ``"present"`` (a file of that name appeared meanwhile) or
        ``"failed"``; the details printed after it; and the peak resident memory
        of the child in MB, or None if the child did not report it.
    """
    path = INPUTS / spec["name"]
    partial = INPUTS / f".{spec['name']}.partial"
    partial.unlink(missing_ok=True)
    events_path = work / f"input-{position}.jsonl"
    log_path = work / f"input-{position}.log"
    command = [
        sys.executable,
        str(SCRIPT),
        "--input-child",
        json.dumps({**spec, "path": str(path), "partial": str(partial)}),
        "--events",
        str(events_path),
    ]
    try:
        code, stop, _ = _watch(
            command,
            limit_mb=spec["limit_mb"],
            time_limit_s=TIME_LIMIT_S,
            log_path=log_path,
        )
    finally:
        partial.unlink(missing_ok=True)
    end = next(
        (event for event in _read_events(events_path) if event["event"] == "end"),
        None,
    )
    peak = None if end is None else end["peak_rss_mb"]
    if stop is not None:
        return "failed", f": {stop}", None
    if code < 0:
        signalled = _with_last_line(_ended_by_signal(code), log_path)
        return "failed", f": {_shorten(signalled)}", None
    if end is None:
        return "failed", f": {_shorten(_ended_without_report(code, log_path))}", None
    if "error" in end:
        return "failed", f": {_shorten(end['error'])}", peak
    if code != 0:
        return (
            "failed",
            f": the process reported its end but exited with code {code}",
            peak,
        )
    return (
        end["outcome"],
        f", {end['bytes']:,} bytes, peak resident memory {peak:,.1f} MB",
        peak,
    )


def _add_inputs() -> int:
    """Make every input file the cases read that does not exist.

    Returns:
        0 if every input file exists at the end, 1 if one could not be made.
    """
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="copulax-benchmarks-") as folder:
        work = Path(folder)
        specs = _listing(work)["inputs"]
        INPUTS.mkdir(exist_ok=True)
        outcomes = {"added": 0, "present": 0, "failed": 0}
        peaks = []
        for position, spec in enumerate(specs, 1):
            label = f"[{position:3d}/{len(specs)}] {spec['name']}"
            if (INPUTS / spec["name"]).exists():
                outcomes["present"] += 1
                print(f"{label}: present", flush=True)
                continue
            file_started = time.monotonic()
            outcome, details, peak = _make_input(spec, work, position)
            outcomes[outcome] += 1
            if peak is not None:
                peaks.append(peak)
            took = time.monotonic() - file_started
            print(f"{label}: {outcome}{details} ({took:,.1f} s)", flush=True)
    existing = [INPUTS / spec["name"] for spec in specs]
    existing = [path for path in existing if path.exists()]
    total = sum(path.stat().st_size for path in existing)
    largest = (
        f"; the largest peak resident memory of a process that made one, "
        f"{max(peaks):,.1f} MB"
        if peaks
        else ""
    )
    print(
        f"{len(specs)} input files: {outcomes['added']} added, "
        f"{outcomes['present']} present, {outcomes['failed']} failed; "
        f"{len(existing)} exist, {total:,} bytes in all{largest}; "
        f"{time.monotonic() - started:,.1f} s",
        flush=True,
    )
    return 1 if outcomes["failed"] or len(existing) != len(specs) else 0


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def _bytecode_folders() -> list[str]:
    """Return the folders whose bytecode a run makes current, each once.

    The paths are those the children's import system uses, unresolved, so that
    under ``PYTHONPYCACHEPREFIX`` the bytecode lands where the children look for it.

    Returns:
        The standard library, the environment's ``purelib`` and ``platlib``, the
        folder of the ``copulax`` package this interpreter finds, and the folder of
        this script.

    Raises:
        SystemExit: If this interpreter cannot find the ``copulax`` package.
    """
    import importlib.util
    import sysconfig

    paths = sysconfig.get_paths()
    spec = importlib.util.find_spec("copulax")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("this interpreter cannot find the copulax package")
    folders = [
        paths["stdlib"],
        paths["purelib"],
        paths["platlib"],
        *spec.submodule_search_locations,
        str(SCRIPT.parent),
    ]
    return list(dict.fromkeys(folders))


def _make_bytecode_current(work: Path) -> float:
    """Make current the bytecode of everything a case can import, in a child process.

    The module docstring describes the step and what it writes.

    Args:
        work: A folder for the child's output.

    Returns:
        The seconds the step took.

    Raises:
        SystemExit: If the child passes :data:`BYTECODE_TIME_LIMIT_S` seconds or is
            stopped by the watch in another way, or a signal the runner did not send
            ends it; no case has run then.
    """
    log_path = work / "bytecode.log"
    command = [
        sys.executable,
        "-m",
        "compileall",
        "-q",
        "-j",
        "1",
        "--invalidation-mode",
        "timestamp",
        *_bytecode_folders(),
    ]
    started = time.monotonic()
    code, stop, _ = _watch(
        command,
        limit_mb=BYTECODE_LIMIT_MB,
        time_limit_s=BYTECODE_TIME_LIMIT_S,
        log_path=log_path,
    )
    if stop is not None or code < 0:
        why = stop or _with_last_line(_ended_by_signal(code), log_path)
        raise SystemExit(
            f"making the bytecode current failed ({_shorten(why)}); no case was run"
        )
    return time.monotonic() - started


def _listing(work: Path) -> dict[str, Any]:
    """List the cases in a child process under the limits.

    Args:
        work: A folder for the listing and the child's output.

    Returns:
        ``{"fingerprint", "package", "cases", "not_run", "inputs"}`` as
        :func:`_list_child` writes it.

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


def _empty_selection(only: str | None, not_run: int) -> int:
    """Say that nothing is selected to run or to list, and return its exit code, 2.

    A run is told that no case is selected and, where some configurations that are
    not run contain the substring, how many; a listing is stopped only where nothing
    at all contains it, so ``not_run`` is 0 in its message.

    Args:
        only: The substring that selected no case, or None.
        not_run: The number of configurations not run whose id contains ``only``,
            which a run says are not run; 0 where nothing, run or not run, matches.

    Returns:
        2.
    """
    if only is None:
        message = "no case is listed"
    elif not_run == 0:
        message = f"no case id and no id of a configuration not run contains {only!r}"
    else:
        which = (
            "1 configuration that contains it is"
            if not_run == 1
            else f"{not_run:,} configurations that contain it are"
        )
        message = (
            f"no case to run has an id containing {only!r}; {which} not run "
            f"(--list --only {shlex.quote(only)} prints the reasons)"
        )
    print(message, file=sys.stderr)
    return 2


def _run(out: Path, only: str | None) -> int:
    """Run the cases one at a time and write the results after every case.

    Args:
        out: The JSON file of the results.
        only: The substring that selects the cases, or None for all.

    Returns:
        The exit code of the module docstring: 0, 1, 2 or 3.
    """
    started = time.monotonic()
    code_state = _code_state()
    power_start = _power_state()
    load_start = _load_average()
    with tempfile.TemporaryDirectory(prefix="copulax-benchmarks-") as folder:
        work = Path(folder)
        bytecode_s = _make_bytecode_current(work)
        print(f"bytecode made current in {bytecode_s:,.1f} s", flush=True)
        listing = _listing(work)
        code = _check_ids(listing)
        if code is not None:
            return code
        selected = _selected(listing["cases"], only)
        if not selected:
            return _empty_selection(only, len(_selected(listing["not_run"], only)))
        cases, notes = _with_smaller_sizes(listing["cases"], selected)
        names = _input_names(cases)
        missing = [name for name in names if not (INPUTS / name).exists()]
        if missing:
            relative = os.path.relpath(SCRIPT)
            script = str(SCRIPT) if relative.startswith("..") else relative
            print(
                "the cases selected read input files that do not exist:\n  "
                + "\n  ".join(missing)
                + f"\nmake them with: python {script} --add-inputs",
                file=sys.stderr,
            )
            return 2
        digests = {name: _sha256(INPUTS / name) for name in names}
        for note in notes:
            print(note, flush=True)
        fingerprint = {
            **listing["fingerprint"],
            "package": listing["package"],
            **code_state,
            "power_start": power_start,
            "power_end": None,
        }
        if listing["package"] != "repository":
            fingerprint["commit"] = fingerprint["tracked_changes"] = None
        results: dict[str, Any] = {
            "fingerprint": fingerprint,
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
            if "input" in case:
                case = {
                    **case,
                    "input_path": str(INPUTS / case["input"]),
                    "input_sha256": digests[case["input"]],
                }
            case_started = time.monotonic()
            result, failure = _run_case(case, work, position)
            results["cases"].append(result)
            done[case["id"]] = result
            if failure is not None and "group" in case:
                failed_groups[case["group"]] = f"{case['id']} failed ({failure})"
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
                calls = result["calls_per_measurement"]
                print(
                    f"{label}: first {result['first_call_s']:.4g} s, run "
                    f"{_cell(result['run_s'], '.4g') or '-'} s"
                    + ("" if calls is None else f" over {calls:,} calls")
                    + f", peak {result['peak_rss_mb']:,.1f} MB ({took:,.1f} s)",
                    flush=True,
                )
        results["fingerprint"]["power_end"] = _power_state()
        results["load_average"]["end"] = _load_average()
        results["total_s"] = round(time.monotonic() - started, 1)
        _write(out, results)
    failed = sum("error" in result for result in results["cases"])
    # A case that ended without an error and without a measurement is one whose
    # first call took more than VERY_SLOW_FIRST_CALL_S seconds: it does not change
    # the exit code, so the last line names it.
    unmeasured = [
        result["id"]
        for result in results["cases"]
        if "error" not in result and result["run_s"] is None
    ]
    print(
        f"{_cases(len(results['cases']))} run, {failed} with an error, "
        f"{len(unmeasured)} without a measurement, "
        f"{_refused(len(results['refused']))} refused, {len(results['not_run'])} "
        f"not run in all; {results['total_s']:,.1f} s"
        + (
            f"; no measurement after a first call of more than "
            f"{VERY_SLOW_FIRST_CALL_S} s: " + ", ".join(unmeasured)
            if unmeasured
            else ""
        ),
        flush=True,
    )
    if failed:
        return 1
    return 3 if results["refused"] else 0


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and list the cases, make the inputs, or run them.

    Args:
        argv: The arguments, without the program's name; ``sys.argv[1:]`` if None.

    Returns:
        The exit code of the module docstring, which ``--help`` prints.
    """
    heading = "Exit codes\n----------\n"
    epilog = (
        __doc__[__doc__.index(heading) :] if __doc__ and heading in __doc__ else None
    )
    parser = argparse.ArgumentParser(
        description="Time the public methods of CopulAX, each case in a fresh process.",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--out",
        type=Path,
        help="the JSON file of the results; the markdown table is written beside it",
    )
    mode.add_argument(
        "--list",
        action="store_true",
        help="print every case id and their number, and the configurations not run",
    )
    mode.add_argument(
        "--add-inputs",
        action="store_true",
        help=(
            "make every input file the cases read that does not exist, and "
            "measure nothing"
        ),
    )
    parser.add_argument(
        "--only",
        metavar="SUBSTRING",
        help=(
            "run or list only the cases whose id contains SUBSTRING, and the "
            "smaller sizes that a later size of a stepped case needs; --list also "
            "prints the configurations not run whose id contains it"
        ),
    )
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument("--input-child", help=argparse.SUPPRESS)
    parser.add_argument("--events", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--list-to", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.child is not None or args.input_child is not None:
        if args.events is None:
            parser.error("--child and --input-child need --events")
        if args.child is not None:
            return _child(args.child, args.events)
        return _input_child(args.input_child, args.events)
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

    if args.add_inputs:
        if args.only is not None:
            parser.error("--add-inputs makes every input file and takes no --only")
        return _add_inputs()
    if args.list:
        with tempfile.TemporaryDirectory(prefix="copulax-benchmarks-") as folder:
            listing = _listing(Path(folder))
        code = _check_ids(listing)
        if code is not None:
            return code
        selected = _selected(listing["cases"], args.only)
        not_run = _selected(listing["not_run"], args.only)
        if not selected and not not_run:
            return _empty_selection(args.only, 0)
        cases, notes = _with_smaller_sizes(listing["cases"], selected)
        for note in notes:
            print(note)
        _print_list(cases, not_run)
        return 0
    if args.out is None:
        parser.error("--out is required unless --list or --add-inputs is given")
    if args.out.suffix != ".json":
        parser.error("--out must name a .json file")
    return _run(args.out, args.only)


if __name__ == "__main__":
    sys.exit(main())
