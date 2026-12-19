"""Tests for ``copulax.get_random_key`` and the rule for sampling with no key.

With no key, sampling is random on every call at top level and raises
``ValueError`` inside a JAX transformation, where a key made while the
function is traced would be fixed into it.
"""

import re
import subprocess
import sys
import textwrap
import threading
import types
from collections.abc import Callable

import equinox as eqx
import jax
import jax.export  # explicit: not eagerly exposed by `import jax` on older jax
import jax.extend.core
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from copulax import get_random_key
from copulax._src import _utils
from copulax.tests._isolated import run_isolated
from copulax.univariate import normal as _normal

# The start of the message every refusal of a call with no key carries.
_NO_KEY_MATCH = "No random key was given inside a JAX transformation"


class TestGetRandomKey:
    """Tests for the public PRNG-key utility at top level."""

    def test_returns_valid_prng_key(self):
        """Output is a JAX PRNG key usable by ``jax.random.*``."""
        key = get_random_key()
        assert isinstance(key, jax.Array)
        _ = jr.normal(key, (3,))

    def test_successive_calls_outside_jit_differ(self):
        """Two unwrapped calls return distinct keys."""
        s1 = jr.normal(get_random_key(), (5,))
        s2 = jr.normal(get_random_key(), (5,))
        assert not jnp.allclose(s1, s2)

    @pytest.mark.parametrize("size", [1, 4, 7, 16])
    def test_accepts_custom_bytestring_size(self, size):
        """Positive ``bytestring_size`` values produce usable keys."""
        _ = jr.normal(get_random_key(bytestring_size=size), (2,))

    def test_rejects_non_integer_bytestring_size(self):
        """Non-integer ``bytestring_size`` raises ``TypeError``."""
        with pytest.raises(TypeError):
            get_random_key(bytestring_size=3.5)
        with pytest.raises(TypeError):
            get_random_key(bytestring_size="seven")

    @pytest.mark.parametrize("size", [0, -1, -7])
    def test_rejects_non_positive_bytestring_size(self, size):
        """Non-positive ``bytestring_size`` raises ``ValueError``."""
        with pytest.raises(ValueError):
            get_random_key(bytestring_size=size)

    def test_works_with_x64_disabled(self):
        """Regression: ``get_random_key`` must work in JAX's default
        x64=off mode, where the seed is reduced to the int32 range. The
        conftest forces x64 on for the rest of the suite, so this case is
        exercised in a fresh subprocess: two top-level calls give distinct,
        usable keys, and a call inside ``jax.jit`` raises."""
        script = textwrap.dedent(
            """
            import jax
            assert not jax.config.jax_enable_x64
            from copulax import get_random_key
            from jax.random import normal, split
            k1, k2 = get_random_key(), get_random_key()
            k, sk = split(k1)
            assert (normal(k1, (4,)) != normal(k2, (4,))).any()

            @jax.jit
            def f():
                return get_random_key()

            try:
                f()
            except ValueError as error:
                assert "No random key was given" in str(error)
            else:
                raise AssertionError("get_random_key inside jax.jit did not raise")
            print('OK')
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, (
            f"x64=off subprocess failed:\n"
            f"stdout: {result.stdout}\nstderr: {result.stderr}"
        )
        assert "OK" in result.stdout


# ---------------------------------------------------------------------------
# The rule: no key inside a transformation raises, at top level it is random
# ---------------------------------------------------------------------------


def _draw_through_get_random_key() -> jax.Array:
    """Five standard normal draws from a key made by ``get_random_key``."""
    return jr.normal(get_random_key(), (5,))


def _draw_through_rvs() -> jax.Array:
    """Five draws of ``normal.rvs`` with no key."""
    return _normal.rvs(size=(5,), params=_normal.example_params(), key=None)


_DRAWS: dict[str, Callable[[], jax.Array]] = {
    "get_random_key": _draw_through_get_random_key,
    "rvs": _draw_through_rvs,
}


def _float_spec() -> jax.ShapeDtypeStruct:
    """A scalar of the working float dtype, as an export input."""
    return jax.ShapeDtypeStruct((), jnp.result_type(float))


# name -> a function that runs ``draw`` inside that transformation.
_TRANSFORMATIONS: dict[str, Callable[[Callable[[], jax.Array]], object]] = {
    "jit": lambda draw: jax.jit(lambda x: x + draw())(1.0),
    "vmap": lambda draw: jax.vmap(lambda x: x + draw())(jnp.zeros(3)),
    "grad": lambda draw: jax.grad(lambda x: jnp.sum(x * draw()))(1.0),
    "jacfwd": lambda draw: jax.jacfwd(lambda x: x * draw())(1.0),
    "jacrev": lambda draw: jax.jacrev(lambda x: x * draw())(1.0),
    "scan_body": lambda draw: jax.lax.scan(
        lambda c, _: (c + jnp.sum(draw()), None), 0.0, None, length=3
    ),
    "fori_loop_body": lambda draw: jax.lax.fori_loop(
        0, 3, lambda i, c: c + jnp.sum(draw()), 0.0
    ),
    "while_loop_body": lambda draw: jax.lax.while_loop(
        lambda c: c[0] < 3, lambda c: (c[0] + 1, c[1] + jnp.sum(draw())), (0, 0.0)
    ),
    "cond_branch": lambda draw: jax.lax.cond(
        True, lambda x: x + jnp.sum(draw()), lambda x: x, 0.0
    ),
    "checkpoint_eager": lambda draw: jax.checkpoint(lambda x: x + draw())(1.0),
    "filter_jit": lambda draw: eqx.filter_jit(lambda x: x + draw())(jnp.asarray(1.0)),
    "export": lambda draw: jax.export.export(jax.jit(lambda x: x + draw()))(
        _float_spec()
    ),
}


@pytest.mark.parametrize("draw", list(_DRAWS))
@pytest.mark.parametrize("transformation", list(_TRANSFORMATIONS))
def test_no_key_inside_a_transformation_raises(transformation, draw):
    """A key made while a function is traced would be fixed into it, so a call
    with no key inside any JAX transformation raises ``ValueError`` with the
    message that says to pass a key."""
    with pytest.raises(ValueError, match=_NO_KEY_MATCH) as info:
        _TRANSFORMATIONS[transformation](_DRAWS[draw])
    assert str(info.value) == _utils._KEY_REQUIRED_MESSAGE


def test_no_key_under_compile_time_eval_inside_a_trace_raises():
    """``jax.ensure_compile_time_eval()`` folds constants but keeps the trace
    open, so within a traced function a call with no key raises there too."""

    def traced(x: jax.Array) -> jax.Array:
        with jax.ensure_compile_time_eval():
            return x + _draw_through_rvs()

    with pytest.raises(ValueError, match=_NO_KEY_MATCH):
        jax.jit(traced)(1.0)


def _twice_plainly(draw: Callable[[], jax.Array]) -> tuple[jax.Array, jax.Array]:
    return draw(), draw()


def _twice_under_disable_jit(
    draw: Callable[[], jax.Array],
) -> tuple[jax.Array, jax.Array]:
    with jax.disable_jit():
        return draw(), draw()


def _twice_through_jit_under_disable_jit(
    draw: Callable[[], jax.Array],
) -> tuple[jax.Array, jax.Array]:
    # Under ``disable_jit`` a jitted function is not traced: it runs eagerly.
    with jax.disable_jit():
        return jax.jit(draw)(), jax.jit(draw)()


def _twice_under_compile_time_eval(
    draw: Callable[[], jax.Array],
) -> tuple[jax.Array, jax.Array]:
    with jax.ensure_compile_time_eval():
        return draw(), draw()


def _twice_in_a_pure_callback(
    draw: Callable[[], jax.Array],
) -> tuple[jax.Array, jax.Array]:
    # The host function of a callback runs when the compiled function runs,
    # outside any trace.
    dtype = jnp.result_type(float)

    def host() -> np.ndarray:
        return np.stack([np.asarray(draw(), dtype=dtype) for _ in range(2)])

    both = jax.jit(
        lambda: jax.pure_callback(host, jax.ShapeDtypeStruct((2, 5), dtype))
    )()
    return both[0], both[1]


def _twice_in_a_thread_started_inside_a_trace(
    draw: Callable[[], jax.Array],
) -> tuple[jax.Array, jax.Array]:
    # Trace state belongs to a thread: a thread started while the main thread
    # traces is at top level.
    draws: list[jax.Array] = []
    errors: list[Exception] = []

    def other() -> None:
        try:
            draws.extend([draw(), draw()])
        except Exception as error:  # re-raised in the main thread below
            errors.append(error)

    def traced(x: jax.Array) -> jax.Array:
        thread = threading.Thread(target=other)
        thread.start()
        thread.join(timeout=120)
        assert not thread.is_alive(), "the second thread did not finish in 120 s"
        return x + 1.0

    jax.jit(traced)(1.0)
    if errors:
        raise errors[0]
    return draws[0], draws[1]


_TOP_LEVEL_CONTEXTS: dict[
    str, Callable[[Callable[[], jax.Array]], tuple[jax.Array, jax.Array]]
] = {
    "plain": _twice_plainly,
    "disable_jit": _twice_under_disable_jit,
    "jit_under_disable_jit": _twice_through_jit_under_disable_jit,
    "ensure_compile_time_eval": _twice_under_compile_time_eval,
    "pure_callback_host": _twice_in_a_pure_callback,
    "thread_started_inside_a_trace": _twice_in_a_thread_started_inside_a_trace,
}


@pytest.mark.parametrize("context", list(_TOP_LEVEL_CONTEXTS))
def test_no_key_at_top_level_is_random(context):
    """Where nothing is being traced, a call with no key makes a fresh key from
    the operating system, so two calls draw different values."""
    first, second = _TOP_LEVEL_CONTEXTS[context](_draw_through_rvs)
    first, second = np.asarray(first), np.asarray(second)
    assert first.shape == second.shape == (5,)
    assert np.all(np.isfinite(first)) and np.all(np.isfinite(second))
    assert not np.array_equal(first, second)


def test_a_key_inside_a_transformation_is_used():
    """A key passed inside a transformation decides the draw: the same key
    gives the same draw, another key another, and split keys under ``vmap``
    give distinct rows."""
    params = _normal.example_params()
    sample = jax.jit(lambda k: _normal.rvs(size=(5,), params=params, key=k))
    first = np.asarray(sample(jax.random.key(3)))
    again = np.asarray(sample(jax.random.key(3)))
    other = np.asarray(sample(jax.random.key(4)))
    assert first.shape == (5,) and np.all(np.isfinite(first))
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)

    keys = jax.random.split(jax.random.key(3), 4)
    rows = np.asarray(
        jax.vmap(lambda k: _normal.rvs(size=(5,), params=params, key=k))(keys)
    )
    assert rows.shape == (4, 5) and np.all(np.isfinite(rows))
    assert len({row.tobytes() for row in rows}) == 4


_FIRST_IMPORT_INSIDE_A_TRACE = """
import jax

def traced(x):
    import copulax

    copulax.get_random_key()
    return x + 1.0

try:
    jax.jit(traced)(1.0)
except ValueError as error:
    inside = str(error)
else:
    inside = None

import copulax

key = copulax.get_random_key()
draws = jax.random.normal(key, (3,))
result = {
    "inside": inside,
    "draws_finite": bool(jax.numpy.all(jax.numpy.isfinite(draws))),
    "keys_differ": bool(
        (jax.random.key_data(copulax.get_random_key())
         != jax.random.key_data(copulax.get_random_key())).any()
    ),
}
"""


def test_first_import_inside_a_trace_does_not_disarm_the_check():
    """The reference state is not taken at import: in a fresh interpreter whose
    first import of copulax happens inside a jitted function, a call there
    still raises, and calls at top level afterwards still make fresh keys."""
    result = run_isolated(_FIRST_IMPORT_INSIDE_A_TRACE, x64=True)
    assert result["inside"] is not None
    assert result["inside"].startswith(_NO_KEY_MATCH)
    assert result["draws_finite"] is True
    assert result["keys_differ"] is True


def test_reference_state_is_taken_in_another_thread():
    """The top-level state is taken in a new thread, so it is right even when
    the first call happens inside a trace: afterwards the check reads ``True``
    inside ``jax.jit`` and ``False`` at top level."""
    _utils._top_level_trace_state.cache_clear()
    seen: list[bool] = []

    def traced(x: jax.Array) -> jax.Array:
        seen.append(_utils._in_jax_transformation())
        return x + 1.0

    jax.jit(traced)(1.0)
    assert seen == [True]
    assert _utils._in_jax_transformation() is False
    jax.jit(traced)(jnp.zeros(2))
    assert seen == [True, True]
    assert _utils._in_jax_transformation() is False


# ---------------------------------------------------------------------------
# Where the trace-state function is found
# ---------------------------------------------------------------------------


def _module_with(name: str, **attributes: object) -> types.ModuleType:
    """A stand-in module holding ``attributes``."""
    module = types.ModuleType(name)
    for attribute, value in attributes.items():
        setattr(module, attribute, value)
    return module


def test_trace_state_function_comes_from_jax_extend_core_first():
    """Where both modules hold the function, the ``jax.extend.core`` one is
    taken and ``jax.core`` is not read, so the deprecated name is never
    touched on the jax releases that still serve it."""
    reads: list[str] = []
    given: list[object] = []

    # Like jax 0.4.38's function, this one has a required positional argument
    # and no default, so a call without it raises ``TypeError``.
    def through_extend(convention: object) -> object:
        given.append(convention)
        return "through jax.extend.core"

    def read_from_core(name: str) -> None:
        reads.append(name)

    # A module-level ``__getattr__`` is what serves a deprecated name.
    core = _module_with("jax.core", __getattr__=read_from_core)
    extend_core = _module_with("jax.extend.core", get_opaque_trace_state=through_extend)
    found = _utils._find_get_opaque_trace_state(extend_core, core, "0.0.0")
    assert found() == "through jax.extend.core"
    assert given == [None]
    assert reads == []


def test_trace_state_function_falls_back_to_jax_core(monkeypatch):
    """Where ``jax.extend.core`` lacks the function, the ``jax.core`` one is
    taken, and the check built on it still tells a trace from top level."""
    given: list[object] = []
    real = jax.extend.core.get_opaque_trace_state

    # Like jax 0.4.38's function, this one has a required positional argument
    # and no default, so a call without it raises ``TypeError``.
    def through_core(convention: object) -> object:
        given.append(convention)
        return real(convention)

    found = _utils._find_get_opaque_trace_state(
        _module_with("jax.extend.core"),
        _module_with("jax.core", get_opaque_trace_state=through_core),
        jax.__version__,
    )
    found()
    assert given == [None]

    monkeypatch.setattr(_utils, "_get_opaque_trace_state", found)
    _utils._top_level_trace_state.cache_clear()
    try:
        seen: list[bool] = []

        def traced(x: jax.Array) -> jax.Array:
            seen.append(_utils._in_jax_transformation())
            return x + 1.0

        jax.jit(traced)(1.0)
        assert seen == [True]
        assert _utils._in_jax_transformation() is False
        with pytest.raises(ValueError, match=_NO_KEY_MATCH):
            jax.jit(lambda x: x + _draw_through_rvs())(1.0)
        assert len(given) >= 4
        assert all(convention is None for convention in given)
    finally:
        _utils._top_level_trace_state.cache_clear()


def test_no_trace_state_function_raises_import_error_naming_the_jax_version():
    """Where neither module holds the function, the lookup that runs when
    copulax is imported raises ``ImportError`` naming the jax version."""
    with pytest.raises(ImportError, match=re.escape("jax 9.8.7")):
        _utils._find_get_opaque_trace_state(
            _module_with("jax.extend.core"), _module_with("jax.core"), "9.8.7"
        )
