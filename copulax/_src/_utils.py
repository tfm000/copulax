"""Contains utility functions for the copulax package."""

import functools
import os
import sys
import threading
from collections.abc import Callable
from types import ModuleType
from typing import Any

import jax
import jax.core
import jax.extend.core
import jax.numpy as jnp
from jax import Array, random
from jax.typing import DTypeLike


def _type_check_pos_int(value: int, name: str) -> None:
    """Check if the value is an integer."""
    if not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


###############################################################################
# Random Key Generation
###############################################################################
def _seed_dtype() -> DTypeLike:
    """Return the JAX-canonical signed int dtype for the current
    ``jax_enable_x64`` setting (``jnp.int64`` when on, ``jnp.int32`` when
    off — JAX's default)."""
    # JAX installs its flag attributes (``jax_enable_x64`` among them) onto
    # the ``Config`` singleton at import time, so the declared ``Config``
    # type does not carry them. Reading through a locally widened alias
    # keeps the attribute access itself unchanged rather than swapping in
    # ``Config.read``, whose availability for this flag varies across the
    # supported JAX range.
    config: Any = jax.config
    return jnp.int64 if config.jax_enable_x64 else jnp.int32


def _host_random_seed(bytestring_size: int) -> int:
    """Return a fresh seed from ``os.urandom``, reduced (mod) to the
    JAX-canonical signed int range (int64 with x64, int32 without).

    ``jax.random.key`` keeps only the low 32 bits of a larger integer when
    x64 is off, so a seed outside the range would lose its high bytes; the
    reduction keeps every seed in the range the key is made from."""
    byte_str: bytes = os.urandom(bytestring_size)
    seed: int = int.from_bytes(bytes=byte_str, byteorder=sys.byteorder, signed=True)

    bounds = jnp.iinfo(_seed_dtype())
    if not (bounds.min <= seed <= bounds.max):
        range_size: int = int(bounds.max) - int(bounds.min) + 1
        seed = int(bounds.min) + (seed - int(bounds.min)) % range_size
    return seed


_KEY_REQUIRED_MESSAGE: str = (
    "No random key was given inside a JAX transformation (jax.jit, jax.vmap, "
    "jax.grad or a jax.lax control-flow function). Pass "
    "key=jax.random.key(<seed>): a key made here would be fixed when the "
    "function is traced, and every later call would return the same draw."
)


def _find_get_opaque_trace_state(
    extend_core: ModuleType, core: ModuleType, jax_version: str
) -> Callable[[], object]:
    """Return jax's ``get_opaque_trace_state``, wherever this jax keeps it.

    The function identifies the trace the calling thread is in. Recent jax
    releases hold it in ``jax.extend.core``; older ones (0.6.1, for one) hold
    it in ``jax.core`` only, where it is deprecated from jax 0.10.0, served
    with a ``DeprecationWarning``, and removed in 0.11.0. ``extend_core`` is
    read first and ``core`` only when ``extend_core`` lacks the name, so the
    deprecated name is never read where the current one exists.

    Parameters
    ----------
    extend_core : ModuleType
        The module ``jax.extend.core``.
    core : ModuleType
        The module ``jax.core``.
    jax_version : str
        The installed jax version, named in the error.

    Returns
    -------
    Callable[[], object]
        The function with its ``convention`` argument given as ``None``.
        Called with no argument, it returns an object that compares equal to
        another such object exactly when both were taken in the same trace.

    Raises
    ------
    ImportError
        If neither module holds ``get_opaque_trace_state``.
    """
    for module in (extend_core, core):
        found = getattr(module, "get_opaque_trace_state", None)
        if found is not None:
            # ``convention`` is a required argument in jax 0.4.38 and is
            # ignored from jax 0.6.1 on (where it defaults to ``None``), so
            # it is always passed, here, in the one place the function is
            # bound: a call without it fails on the oldest jax allowed.
            return functools.partial(found, None)
    raise ImportError(
        "copulax needs jax.extend.core.get_opaque_trace_state, or "
        "jax.core.get_opaque_trace_state in older jax releases, to tell whether "
        f"a random key is made inside a JAX transformation; jax {jax_version} "
        "has neither."
    )


_get_opaque_trace_state: Callable[[], object] = _find_get_opaque_trace_state(
    jax.extend.core, jax.core, jax.__version__
)


@functools.cache
def _top_level_trace_state() -> object:
    """Return the trace state of a thread in which nothing is being traced.

    Trace state belongs to a thread, and a new thread starts at top level
    whatever the calling thread is doing, so the state is read in a new
    thread, which is joined before this returns. It is taken on first use and
    kept. It is not taken when this module is imported: copulax may first be
    imported inside a traced function, where the importing thread's state is
    that trace's.

    Returns
    -------
    object
        The value of ``get_opaque_trace_state()`` at top level.
    """
    states: list[object] = []
    errors: list[Exception] = []

    def read_state() -> None:
        try:
            states.append(_get_opaque_trace_state())
        except Exception as error:  # re-raised in the calling thread below
            errors.append(error)

    thread = threading.Thread(target=read_state, name="copulax-top-level-state")
    thread.start()
    thread.join()
    if errors:
        raise errors[0]
    return states[0]


def _in_jax_transformation() -> bool:
    """Report whether the calling thread is inside a JAX trace.

    The calling thread's trace state is compared with that of a thread at top
    level. The result is ``True`` while a function is traced: under
    ``jax.jit``, ``jax.vmap``, ``jax.grad``, ``jax.jacfwd``, ``jax.jacrev``,
    ``jax.checkpoint``, ``jax.export``, ``equinox.filter_jit`` and in the
    body of a ``jax.lax`` loop or branch, and inside
    ``jax.ensure_compile_time_eval()`` within a traced function, which folds
    constants but keeps the trace open. It is ``False`` in plain Python,
    under ``jax.disable_jit()``, under ``jax.ensure_compile_time_eval()`` at
    top level, in the host function of a callback and in a thread other than
    the one that traces.

    Returns
    -------
    bool
        ``True`` inside a JAX trace, ``False`` at top level.
    """
    return _get_opaque_trace_state() != _top_level_trace_state()


def get_random_key(bytestring_size: int = 7) -> Array:
    """Return a fresh JAX random key seeded from the operating system.

    At top level each call reads ``bytestring_size`` bytes from
    :func:`os.urandom` and returns ``jax.random.key`` of the integer they
    make, so every call gives a new key. The key is not reproducible: its
    seed is not recorded anywhere. For draws that can be repeated, make the
    key with ``jax.random.key(<seed>)`` and pass it to the sampler.

    Inside a JAX transformation the call raises ``ValueError``. That covers
    ``jax.jit``, ``jax.vmap``, ``jax.grad``, ``jax.jacfwd``, ``jax.jacrev``,
    ``jax.checkpoint``, ``jax.export``, ``equinox.filter_jit`` and the body of
    a ``jax.lax`` loop (``scan``, ``fori_loop``, ``while_loop``) or branch
    (``cond``, ``switch``), within ``jax.ensure_compile_time_eval()`` as
    well, since that context keeps the trace open. A transformed function is
    traced: its Python code runs once to record the computation, and what
    that code computes from Python values is recorded as a constant. A key
    made there would be such a constant, so every later call of a compiled
    function, every row of a ``vmap`` and every iteration of a loop would
    draw the same values. A function that samples inside a transformation
    takes a key as an argument instead, and splits it with
    ``jax.random.split`` where it needs several.

    Top level is wherever the calling thread is not tracing: plain Python,
    under ``jax.disable_jit()`` (where ``jax.jit`` runs the function
    eagerly), in the host function of a ``jax.pure_callback`` and in a thread
    other than one that is tracing.

    Parameters
    ----------
    bytestring_size : int, optional
        Number of bytes read from :func:`os.urandom`. The integer they make
        is reduced modulo the signed int range of the active precision:
        int64 when ``jax_enable_x64`` is on, int32 when it is off (JAX's
        default), which then allows at most 2**32 distinct keys. Default
        ``7``.

    Returns
    -------
    Array
        A new typed JAX random key.

    Raises
    ------
    TypeError
        If ``bytestring_size`` is not an integer.
    ValueError
        If ``bytestring_size`` is not positive, or if the call is made
        inside a JAX transformation.

    Examples
    --------
    >>> import jax
    >>> from copulax import get_random_key
    >>> from copulax.univariate import normal
    >>> params = normal.example_params()
    >>> draws = normal.rvs(size=(3,), params=params, key=get_random_key())
    >>> sample = jax.jit(lambda key: normal.rvs(size=(3,), params=params, key=key))
    >>> draws = sample(jax.random.key(0))
    """
    _type_check_pos_int(bytestring_size, "bytestring_size")
    if _in_jax_transformation():
        raise ValueError(_KEY_REQUIRED_MESSAGE)
    return random.key(_host_random_seed(bytestring_size))


def _resolve_key(key: Array | None) -> Array:
    """Return ``key``, or a fresh key from :func:`get_random_key` if it is
    ``None``.

    The samplers resolve their ``key`` argument here, so a sampler called
    without a key is random on every call at top level and raises
    ``ValueError`` inside a JAX transformation.

    Parameters
    ----------
    key : Array or None
        The key the caller gave, if any.

    Returns
    -------
    Array
        ``key`` itself when one is given, otherwise a new key.

    Raises
    ------
    ValueError
        If ``key`` is ``None`` and the call is made inside a JAX
        transformation.
    """
    if key is None:
        return get_random_key()
    return key
