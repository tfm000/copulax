"""Tests of the Frank copula's frailty draws in chunks.

``FrankCopula._rvs_frailty`` draws the frailty V of the Marshall-Olkin algorithm
from the Logarithmic law truncated to its first 500 terms, as a categorical draw.
JAX computes a categorical draw of ``size`` rows over 500 classes as the arg-max
of a ``(size, 500)`` array of Gumbel noise plus the log-probabilities, so one call
over a million rows builds several arrays of four gigabytes each in double
precision.  Above 16,384 rows the draw is therefore made in chunks of 16,384 rows,
one key per chunk; at or below one chunk it is the single categorical draw it has
always been.

The sizes here are written as multiples of 16,384, the chunk size, and one test
checks that the module's constant has that value.
"""

import builtins
import io
import sys
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from copulax._src.copulas import _archimedean
from copulax.copulas import frank_copula
from copulax.tests._isolated import run_isolated

#: Number of terms of the truncated Logarithmic law the sampler draws from.
_K_MAX = 500


def _todays_log_pmf(theta: jax.Array) -> jax.Array:
    """Return the normalised log-pmf of the truncated law, as the sampler builds it.

    These are the lines of ``FrankCopula._rvs_frailty`` that precede the draw:
    p = 1 − e^{−|θ|}, log pmf(k) = k·log p − log k for k = 1, …, 500, normalised
    by its log-sum-exp.

    Parameters
    ----------
    theta : jax.Array
        The Frank parameter, a scalar.

    Returns
    -------
    jax.Array
        The 500 normalised log-probabilities.
    """
    p = -jnp.expm1(-jnp.abs(theta))
    ks = jnp.arange(1, _K_MAX + 1, dtype=float)
    log_pmf = ks * jnp.log(p) - jnp.log(ks)
    return log_pmf - jax.nn.logsumexp(log_pmf)


def _truncated_pmf(theta: float) -> np.ndarray:
    """Return the pmf of the Logarithmic law truncated to 500 terms, in NumPy.

    pmf(k) ∝ p^k / k for k = 1, …, 500, with p = 1 − e^{−|θ|}, normalised to
    sum 1.  Computed in double precision with NumPy, apart from the library.

    Parameters
    ----------
    theta : float
        The Frank parameter.

    Returns
    -------
    numpy.ndarray
        pmf(1), …, pmf(500).
    """
    p = -np.expm1(-abs(theta))
    ks = np.arange(1, _K_MAX + 1, dtype=np.float64)
    log_weights = ks * np.log(p) - np.log(ks)
    weights = np.exp(log_weights - log_weights.max())
    return weights / weights.sum()


@pytest.mark.parametrize("theta", [-5.0, 0.5, 8.0])
@pytest.mark.parametrize("size", [1, 16, 500, 16_384])
def test_small_sizes_are_todays_call(size, theta):
    """At or below one chunk of 16,384 rows the frailty is the single categorical draw.

    The frailty equals, bit for bit, ``random.categorical(key, log_pmf,
    shape=(size,))`` cast to float plus one, with ``log_pmf`` built here by the
    lines the sampler has always used, for sizes 1, 16, 500 and 16,384 (one
    chunk exactly) and θ = −5, 0.5 and 8.  The recorded outputs draw 16 and 500
    rows, so these sizes cover them.
    """
    key = jax.random.PRNGKey(0)
    theta_arr = jnp.asarray(theta)
    expected = np.asarray(
        jax.random.categorical(key, _todays_log_pmf(theta_arr), shape=(size,)).astype(
            float
        )
        + 1.0
    )
    observed = np.asarray(frank_copula._rvs_frailty(key, theta_arr, size))
    assert observed.shape == (size,)
    assert np.array_equal(observed, expected), (
        f"size {size}, θ = {theta}: {int(np.sum(observed != expected))} of {size} "
        "frailty values differ from the single categorical draw"
    )


def test_large_size_has_the_right_shape_and_no_repeated_chunk():
    """Above one chunk: exactly ``size`` values from 1 to 500, chunks not repeated.

    At ``size`` = 3·16,384 + 7 (θ = 8, a fixed key) the draw is made in four chunks,
    the last of which keeps 7 of its 16,384 rows.  The result has exactly ``size``
    values, all integers from 1 to 500, and no two chunks are equal (compared over
    their common length, so the 7 rows of the last chunk against the first 7 of each
    other; at θ = 8 two independent sets of 7 rows coincide with probability about
    1e-10).  The rows dropped from the last chunk are its trailing ones: the draw of
    3·16,384 + 7 rows is the first 3·16,384 + 7 rows of the draw of 4·16,384 rows
    with the same key, which is made of the same four chunks, and likewise the draw
    of 16,385 rows, just above one chunk, is the first 16,385 rows of the draw of
    2·16,384.  Last, the module's chunk size is 16,384.
    """
    key = jax.random.PRNGKey(1)
    theta = jnp.asarray(8.0)
    size = 3 * 16_384 + 7
    draws = np.asarray(frank_copula._rvs_frailty(key, theta, size))
    assert draws.shape == (size,)
    assert np.all(np.isfinite(draws))
    assert np.array_equal(draws, np.round(draws)), "frailty values are not integers"
    assert draws.min() >= 1.0 and draws.max() <= float(_K_MAX), (
        f"frailty values from {draws.min()} to {draws.max()}, outside 1 to {_K_MAX}"
    )

    chunks = [draws[start : start + 16_384] for start in range(0, size, 16_384)]
    assert [chunk.size for chunk in chunks] == [16_384, 16_384, 16_384, 7]
    for i in range(len(chunks)):
        for j in range(i + 1, len(chunks)):
            common = min(chunks[i].size, chunks[j].size)
            assert not np.array_equal(chunks[i][:common], chunks[j][:common]), (
                f"chunks {i} and {j} are equal over their first {common} rows"
            )

    whole = np.asarray(frank_copula._rvs_frailty(key, theta, 4 * 16_384))
    assert np.array_equal(draws, whole[:size]), (
        "the draw of 3·16,384 + 7 rows is not the first rows of the draw of 4·16,384"
    )
    just_above = np.asarray(frank_copula._rvs_frailty(key, theta, 16_385))
    two_chunks = np.asarray(frank_copula._rvs_frailty(key, theta, 2 * 16_384))
    assert just_above.shape == (16_385,)
    assert np.array_equal(just_above, two_chunks[:16_385]), (
        "the draw of 16,385 rows is not the first rows of the draw of 2·16,384"
    )

    assert _archimedean._FRANK_CHUNK_ROWS == 16_384


def test_large_size_follows_the_law():
    """Above one chunk the frailty follows the truncated Logarithmic law it targets.

    The draw has 10·16,384 + 7 = 163,847 rows (eleven chunks) at θ = 8 with a fixed
    key, so the test is deterministic.  The target is the law the sampler aims at,
    pmf(k) ∝ p^k / k for k = 1, …, 500 with p = 1 − e^{−8}, computed here with
    NumPy: mean Σ k·pmf(k) = 69.397, standard deviation 109.92, and pmf(1), …, pmf(5)
    = 0.15074, 0.07534, 0.05021, 0.03765, 0.03011.  The sample mean must lie within
    five standard errors of the mean (standard error 109.92/√163,847 = 0.272), and
    each of the first five relative frequencies within five binomial standard
    errors √(pmf(k)(1 − pmf(k))/163,847) of pmf(k) (0.00088, 0.00065, 0.00054,
    0.00047 and 0.00042).

    What it detects: a relative error of 5 % in pmf(1) is 0.0075, 8.5 standard
    errors, and fails the test for all but about 2 keys in 10,000; any shift of 7
    standard errors or more is caught for at least 97.7 % of keys, which is 4.1 %
    of pmf(1), 6.1 %, 7.5 %, 8.7 % and 9.8 % of pmf(2) to pmf(5), and 1.90 (2.7 %)
    of the mean.  What it cannot detect: shifts below five standard errors (2.9 % of
    pmf(1), 2.0 % of the mean); an error confined to terms beyond the fifth that
    moves the mean by less than that; dependence between rows, since only marginal
    frequencies are compared (repeated chunks are the previous test's subject); the
    truncation of the law at 500 terms itself, since the target here is the truncated
    law, while the Logarithmic law puts 17.1 % of its mass beyond 500 at θ = 8 (row
    D-4a-4a); and the steps of the algorithm after the frailty.
    """
    key = jax.random.PRNGKey(0)
    theta = 8.0
    size = 10 * 16_384 + 7
    draws = np.asarray(frank_copula._rvs_frailty(key, jnp.asarray(theta), size))
    assert draws.shape == (size,)
    assert np.all(np.isfinite(draws))

    pmf = _truncated_pmf(theta)
    ks = np.arange(1, _K_MAX + 1, dtype=np.float64)
    mean = float(np.sum(ks * pmf))
    sd = float(np.sqrt(np.sum(ks**2 * pmf) - mean**2))
    se_mean = sd / np.sqrt(size)
    z_mean = (float(draws.mean()) - mean) / se_mean
    assert abs(z_mean) <= 5.0, (
        f"sample mean {draws.mean():.4f} against {mean:.4f}: {z_mean:.2f} standard "
        f"errors of {se_mean:.4f}"
    )

    for k in range(1, 6):
        frequency = float(np.mean(draws == k))
        se = float(np.sqrt(pmf[k - 1] * (1.0 - pmf[k - 1]) / size))
        z = (frequency - pmf[k - 1]) / se
        assert abs(z) <= 5.0, (
            f"relative frequency of {k}: {frequency:.5f} against pmf {pmf[k - 1]:.5f}, "
            f"{z:.2f} binomial standard errors of {se:.5f}"
        )


#: The part of the million-draw snippet that reads the interpreter's peak resident
#: memory, a string of its own so that the tests of the reader run the very text the
#: snippet runs.  Each platform reads the figure that belongs to the interpreter
#: itself:
#:
#: * Linux reads ``VmHWM`` (kilobytes) from ``/proc/self/status``, the high-water
#:   mark of the process's own address space.  ``resource.getrusage`` is not used
#:   there: on Linux, ``ru_maxrss`` of a process that was started by fork or vfork
#:   and exec, which is how ``run_isolated`` starts the interpreter, also holds the
#:   peak of the process that started it (``exec_mmap`` in the kernel's
#:   ``fs/exec.c`` carries the old address space's mark over).  In this test that
#:   process is the pytest worker, whose residency on the CI heavy legs grows to
#:   several gigabytes, so the figure would depend on which tests that worker ran
#:   first.  The new address space's ``VmHWM`` starts from zero at exec.
#: * macOS reads ``ru_maxrss`` (bytes), which does not inherit the starting
#:   process's peak there: a child read 18 MiB both before and after its parent
#:   had grown to 630 MiB (measured on 19 December).
#: * Windows has no ``resource`` module and reads the peak working set of the
#:   process, ``PeakWorkingSetSize`` from ``GetProcessMemoryInfo``, which is the
#:   new process's own.
_PEAK_MEMORY_READER = """\
import sys


def vmhwm_bytes(status_text):
    for line in status_text.splitlines():
        if line.startswith("VmHWM:"):
            fields = line.split()
            if len(fields) != 3 or fields[2] != "kB":
                raise ValueError(f"unexpected VmHWM line: {line!r}")
            return int(fields[1]) * 1024
    raise ValueError("no VmHWM line in /proc/self/status")


def peak_resident_bytes():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        get_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process.restype = wintypes.HANDLE
        get_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_info.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        get_info.restype = wintypes.BOOL
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(ProcessMemoryCounters)
        if not get_info(get_process(), ctypes.byref(counters), counters.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return int(counters.PeakWorkingSetSize)
    if sys.platform.startswith("linux"):
        with open("/proc/self/status", encoding="ascii") as status:
            return vmhwm_bytes(status.read())
    import resource

    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return peak if sys.platform == "darwin" else peak * 1024
"""

#: The snippet of :func:`test_a_million_draws_stay_under_two_gigabytes`, run in a
#: fresh interpreter with 64-bit mode on.  It draws a million rows of the Frank
#: copula in two dimensions and reports their shape, dtype and range, the seconds
#: of the call, and the interpreter's peak resident memory in bytes, read by
#: ``_PEAK_MEMORY_READER``.
_MILLION_DRAWS_SNIPPET = (
    _PEAK_MEMORY_READER
    + """\
import time

import jax
import jax.numpy as jnp
import numpy as np

from copulax.copulas import frank_copula

start = time.perf_counter()
u = frank_copula.copula_rvs(
    size=1_000_000,
    params={"copula": {"theta": jnp.asarray(8.0)}},
    key=jax.random.PRNGKey(0),
    dim=2,
)
u = np.asarray(jax.block_until_ready(u))
seconds = time.perf_counter() - start
result = {
    "shape": list(u.shape),
    "dtype": str(u.dtype),
    "inside": bool(np.all((u > 0.0) & (u < 1.0))),
    "seconds": seconds,
    "peak_bytes": peak_resident_bytes(),
}
"""
)

#: Peak resident memory the million draws must stay below: 2 GiB, which is
#: 2,048 MB of 2**20 bytes.
_MILLION_DRAWS_PEAK_LIMIT_BYTES = 2 * 1024**3


def _peak_memory_reader() -> dict[str, Any]:
    """Run the text of ``_PEAK_MEMORY_READER`` here and return its namespace.

    Returns
    -------
    dict of str to Any
        The names the text defines: ``vmhwm_bytes`` and ``peak_resident_bytes``.
    """
    namespace: dict[str, Any] = {}
    exec(_PEAK_MEMORY_READER, namespace)
    return namespace


def test_vmhwm_is_read_from_a_proc_status_text():
    """The Linux reading turns the ``VmHWM`` line of a status text into bytes.

    ``/proc/self/status`` gives ``VmHWM`` in kilobytes of 1,024 bytes, as the
    line ``VmHWM:\\t  912340 kB`` among the other ``Vm`` lines.  ``vmhwm_bytes`` of
    a sample of that text, laid out as Linux writes it, returns 912,340 × 1,024,
    and not the figure of the similar ``VmRSS`` or ``VmPeak`` lines; it raises
    ``ValueError`` for a text with no ``VmHWM`` line and for a line whose unit is
    not ``kB``, rather than return a figure of the wrong size.  This test runs the
    parsing on every system; the read of the real ``/proc/self/status`` first runs
    on the ubuntu CI legs, in
    :func:`test_the_peak_memory_reader_returns_a_plausible_figure` and in the
    million-draw test.
    """
    vmhwm_bytes = _peak_memory_reader()["vmhwm_bytes"]
    sample = (
        "Name:\tpython\n"
        "State:\tR (running)\n"
        "VmPeak:\t 5040396 kB\n"
        "VmSize:\t 4978948 kB\n"
        "VmLck:\t       0 kB\n"
        "VmPin:\t       0 kB\n"
        "VmHWM:\t  912340 kB\n"
        "VmRSS:\t  844212 kB\n"
        "RssAnon:\t  700000 kB\n"
        "VmSwap:\t       0 kB\n"
        "Threads:\t12\n"
    )
    assert vmhwm_bytes(sample) == 912_340 * 1024
    assert vmhwm_bytes("VmHWM:\t1 kB") == 1024

    with pytest.raises(ValueError, match="no VmHWM line"):
        vmhwm_bytes("VmPeak:\t 5040396 kB\nVmRSS:\t  844212 kB\n")
    with pytest.raises(ValueError, match="unexpected VmHWM line"):
        vmhwm_bytes("VmHWM:\t  912340 MB\n")
    with pytest.raises(ValueError, match="unexpected VmHWM line"):
        vmhwm_bytes("VmHWM:\t  912340\n")


def test_the_linux_branch_reads_proc_self_status(monkeypatch):
    """On Linux ``peak_resident_bytes`` opens ``/proc/self/status`` and parses it.

    The reader is run here on any system with ``sys.platform`` set to ``"linux"``
    for the length of the call and ``open`` replaced, in the reader's own
    namespace only, by a function that returns a status text with
    ``VmHWM:\\t  2048 kB``.  The reader must open exactly ``/proc/self/status``
    and return 2,048 × 1,024 bytes, not the ``ru_maxrss`` of this process: so the
    choice of the file over ``resource.getrusage`` on Linux, and the way the file
    is opened and parsed, are run here.  That the kernel's own ``VmHWM`` is the
    process's alone is the point of the comment above ``_PEAK_MEMORY_READER``, and
    is first observed on the ubuntu heavy legs.
    """
    opened: list[object] = []

    def fake_open(path, *args, **kwargs):
        opened.append(path)
        return io.StringIO("Name:\tpython\nVmHWM:\t  2048 kB\nVmRSS:\t  1000 kB\n")

    namespace: dict[str, Any] = {"__builtins__": {**vars(builtins), "open": fake_open}}
    exec(_PEAK_MEMORY_READER, namespace)
    with monkeypatch.context() as patch:
        patch.setattr(sys, "platform", "linux")
        peak = namespace["peak_resident_bytes"]()
    assert opened == ["/proc/self/status"]
    assert peak == 2048 * 1024


def test_the_peak_memory_reader_returns_a_plausible_figure():
    """``peak_resident_bytes`` of this process is an integer number of bytes.

    This process has imported JAX, so its peak is hundreds of megabytes: the
    figure must lie between 10 MiB and 64 GiB.  A kilobyte figure taken for
    bytes, or the reverse, is a factor 1,024 away and falls outside that range.
    On Linux this is the read of ``/proc/self/status``, on macOS ``ru_maxrss``
    and on Windows the peak working set.
    """
    peak = _peak_memory_reader()["peak_resident_bytes"]()
    assert isinstance(peak, int)
    assert 10 * 2**20 < peak < 64 * 2**30, f"peak resident memory {peak} bytes"


@pytest.mark.heavy
def test_a_million_draws_stay_under_two_gigabytes():
    """A million Frank draws in two dimensions take less than 2 GiB of memory.

    ``frank_copula.copula_rvs`` at ``size`` = 1,000,000, d = 2, θ = 8 and a fixed
    key, in a fresh interpreter with 64-bit mode on (the snippet
    ``_MILLION_DRAWS_SNIPPET``): the draws have shape (1,000,000, 2), dtype
    float64 and every value strictly inside (0, 1), and the interpreter's peak
    resident memory, its imports included, stays below 2 GiB.  Drawn as one
    categorical call, the frailty alone needs arrays of 1,000,000 × 500 values, four
    gigabytes each, and the call was measured at more than 13 GB before it was
    stopped.  Marked heavy: the call draws half a billion Gumbel variates.
    """
    result = run_isolated(_MILLION_DRAWS_SNIPPET, x64=True)
    assert result["shape"] == [1_000_000, 2]
    assert result["dtype"] == "float64"
    assert result["inside"], "some draws are not strictly inside (0, 1)"
    peak = result["peak_bytes"]
    assert isinstance(peak, int)
    assert 0 < peak < _MILLION_DRAWS_PEAK_LIMIT_BYTES, (
        f"peak resident memory {peak / 2**20:.0f} MB, limit "
        f"{_MILLION_DRAWS_PEAK_LIMIT_BYTES / 2**20:.0f} MB; the call took "
        f"{result['seconds']:.1f} s"
    )


def test_size_must_be_static():
    """``size`` sets the shape of the draws, so under ``jax.jit`` it is static.

    The frailty's docstring carries the note that ``size`` must be a static
    argument under ``jax.jit``.  Jitted with ``size`` static and θ and the key
    traced, the frailty of 3·16,384 + 7 rows has that many values, all from 1 to
    500.  Jitted with ``size`` traced, ``frank_copula.copula_rvs`` raises
    ``jax.errors.ConcretizationTypeError``, both at a size of one chunk or less
    and above it, since the choice between one draw and chunks is made on the
    value of ``size`` before anything is drawn.
    """
    doc = " ".join((type(frank_copula)._rvs_frailty.__doc__ or "").split())
    assert (
        "If you intend to jit wrap this function, ensure that ``size`` is a static "
        "argument." in doc
    )

    key = jax.random.PRNGKey(2)
    size = 3 * 16_384 + 7
    jitted = jax.jit(frank_copula._rvs_frailty, static_argnames="size")
    draws = np.asarray(jitted(key, jnp.asarray(8.0), size=size))
    assert draws.shape == (size,)
    assert draws.min() >= 1.0 and draws.max() <= float(_K_MAX)

    params = {"copula": {"theta": jnp.asarray(8.0)}}

    def traced_size(n):
        return frank_copula.copula_rvs(size=n, params=params, key=key, dim=2)

    for n in (16, size):
        with pytest.raises(jax.errors.ConcretizationTypeError):
            jax.jit(traced_size)(jnp.asarray(n))
