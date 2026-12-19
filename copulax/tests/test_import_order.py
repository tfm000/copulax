"""Results do not depend on when 64-bit mode is switched on.

JAX computes in single precision unless ``jax_enable_x64`` is set. A JAX array
made while the library is imported takes the precision of that moment and
keeps it, so a program that switches 64-bit mode on after ``import copulax``
would compute with single-precision constants, and one that switches it off
after the import would receive double-precision arrays. The library therefore
makes no JAX array at import: its constants are NumPy sources, converted when
the function that reads them runs.

Each test runs fresh interpreters through
:func:`copulax.tests._isolated.run_isolated`, since the order of the flag and
the import can only be chosen in a process that has not imported the library
yet. The outputs come back as ``float.hex()`` strings with their dtype, so two
outputs compare equal only when their bits do.
"""

import pytest

from copulax.tests._isolated import run_isolated

#: Imports every public subpackage, so that every module of the library is
#: loaded before the flag changes, then defines ``encode``, which turns an
#: output into its dtype and the ``float.hex()`` strings of its elements.
_PRELUDE = """
import jax
import jax.numpy as jnp
import numpy as np

import copulax
import copulax.copulas
import copulax.multivariate
import copulax.preprocessing
import copulax.special
import copulax.stats
import copulax.timeseries
import copulax.univariate
"""

_ENCODE = """
def encode(value):
    array = np.asarray(value)
    return {"dtype": str(array.dtype), "hex": [float(v).hex() for v in array.ravel()]}


def encode_test(output):
    return {
        "statistic": encode(output["statistic"]),
        "p_value": encode(output["p_value"]),
        "crit_values": encode(output["crit_values"]),
    }
"""

_SWITCH_ON = 'jax.config.update("jax_enable_x64", True)\n'
_SWITCH_OFF = 'jax.config.update("jax_enable_x64", False)\n'

_SESSION = """
result = {"x64": bool(jax.config.jax_enable_x64), "out": out}
"""

#: The outputs compared, each the body of a snippet that assigns ``out``. The
#: first group differed before the library held its constants as NumPy sources
#: (B3-1 to B3-4, and ``crit_values`` came back in single precision); the last
#: three are controls that read no import-time constant.
OUTPUTS: dict[str, str] = {
    "gh.cdf": """
d = copulax.univariate.gh
out = encode(d.cdf(np.linspace(-3.0, 3.0, 9), d.example_params()))
""",
    "skewed_t.cdf": """
d = copulax.univariate.skewed_t
out = encode(d.cdf(np.linspace(-3.0, 3.0, 9), d.example_params()))
""",
    "nig.cdf": """
d = copulax.univariate.nig
out = encode(d.cdf(np.linspace(-3.0, 3.0, 9), d.example_params()))
""",
    "gig.cdf": """
d = copulax.univariate.gig
out = encode(d.cdf(np.linspace(0.2, 4.0, 9), d.example_params()))
""",
    "special.kv": """
x = np.array([1e-9, 0.3, 2.0, 15.0, 60.0])
out = [encode(copulax.special.kv(v, x)) for v in (0.0, 0.25, 1.5, 3.0, 20.0)]
""",
    "special.log_kv": """
x = np.array([1e-9, 0.3, 2.0, 15.0, 60.0])
out = [encode(copulax.special.log_kv(v, x)) for v in (0.0, 0.25, 1.5, 3.0, 20.0)]
""",
    "gh.ppf": """
d = copulax.univariate.gh
out = encode(d.ppf(np.array([0.01, 0.1, 0.5, 0.9, 0.99]), d.example_params()))
""",
    "gh.ppf(brent=True)": """
d = copulax.univariate.gh
q = np.array([0.01, 0.1, 0.5, 0.9, 0.99])
out = encode(d.ppf(q, d.example_params(), brent=True))
""",
    "adf": """
y = np.random.default_rng(0).standard_normal(200)
adf = copulax.timeseries.adf
out = {r: encode_test(adf(y, regression=r)) for r in ("n", "c", "ct")}
""",
    "kpss": """
y = np.random.default_rng(0).standard_normal(200)
out = {r: encode_test(copulax.timeseries.kpss(y, regression=r)) for r in ("c", "ct")}
""",
    "garch_skewed_t.loglikelihood": """
ts = copulax.timeseries
model = ts.ArmaGarch(
    (0, 0),
    ts.GARCH,
    (1, 1),
    residual_dist=copulax.univariate.skewed_t,
    phi=[],
    theta=[],
    mu=0.01,
    var_params={"omega": 0.05, "alpha": [0.08], "beta": [0.87]},
    residual_params={"nu": 6.0, "gamma": 0.3},
)
out = encode(model.loglikelihood(np.random.default_rng(2).standard_normal(300) * 0.8))
""",
    "control: student_t.cdf": """
d = copulax.univariate.student_t
out = encode(d.cdf(np.linspace(-3.0, 3.0, 9), d.example_params()))
""",
    "control: special.stdtr": """
out = encode(copulax.special.stdtr(3.5, np.array([-4.0, -0.5, 0.0, 1.3, 6.0])))
""",
    "control: normal.ppf": """
d = copulax.univariate.normal
out = encode(d.ppf(np.array([0.01, 0.1, 0.5, 0.9, 0.99]), d.example_params()))
""",
}

#: Outputs whose pair of interpreters takes more than about five seconds
#: (measured on 19 December 2026: gh.cdf 5.6 s, gig.cdf 5.3 s, gh.ppf 6.1 s
#: and gh.ppf(brent=True) 14.8 s).
_HEAVY_OUTPUTS = frozenset({"gh.cdf", "gig.cdf", "gh.ppf", "gh.ppf(brent=True)"})


def _program(body: str, *, switch: str = "") -> str:
    """Return a snippet that imports the library, runs ``switch``, then ``body``.

    Parameters
    ----------
    body : str
        Source that assigns ``out``, using ``encode`` and ``encode_test``.
    switch : str, optional
        Source run between the imports and ``body``: a change of the
        ``jax_enable_x64`` flag, or nothing.

    Returns
    -------
    str
        The source of the snippet, which assigns ``result`` with the flag's
        value when ``body`` ran and ``out``.
    """
    return _PRELUDE + switch + _ENCODE + body + _SESSION


@pytest.mark.parametrize("x64", [True, False], ids=["x64", "x32"])
def test_no_module_holds_a_jax_array_after_import(x64):
    """No global of a library module is a JAX array, or holds one directly.

    The walk reads the globals (``vars(module)``) of every loaded module named
    ``copulax`` or ``copulax.…`` outside ``copulax.tests``. It reports a global
    that is a ``jax.Array``, and an element of a global that is a tuple or list,
    or a value of a global that is a dict, that is a ``jax.Array``: one level
    deep, so a container inside such a container is not opened. It does not
    look inside any other object: the attributes of a class or of an instance
    (a distribution object's fields, for example), the defaults of a function,
    a closure's cells and a dict's keys are not checked.
    """
    code = (
        _PRELUDE
        + """
import sys

found = []
for name, module in sorted(sys.modules.items()):
    if name != "copulax" and not name.startswith("copulax."):
        continue
    if name == "copulax.tests" or name.startswith("copulax.tests."):
        continue
    for attribute, value in sorted(vars(module).items()):
        if isinstance(value, jax.Array):
            found.append(f"{name}.{attribute}")
        elif isinstance(value, (tuple, list)):
            for i, item in enumerate(value):
                if isinstance(item, jax.Array):
                    found.append(f"{name}.{attribute}[{i}]")
        elif isinstance(value, dict):
            for key, item in value.items():
                if isinstance(item, jax.Array):
                    found.append(f"{name}.{attribute}[{key!r}]")
modules = [n for n in sys.modules if n == "copulax" or n.startswith("copulax.")]
result = {"found": found, "modules": len(modules)}
"""
    )
    result = run_isolated(code, x64=x64)
    assert result["modules"] > 50, result["modules"]
    assert result["found"] == [], "\n".join(result["found"])


@pytest.mark.parametrize(
    "output",
    [
        pytest.param(name, marks=pytest.mark.heavy) if name in _HEAVY_OUTPUTS else name
        for name in OUTPUTS
    ],
)
def test_x64_before_or_after_import_gives_the_same_bits(output):
    """64-bit mode switched on after the import gives the bits of before it.

    Interpreter A switches 64-bit mode on before ``import copulax``,
    interpreter B after it; both compute the same output from the same NumPy
    float64 inputs, and the dtype and the bits of every element agree.
    """
    body = OUTPUTS[output]
    before = run_isolated(_program(body), x64=True)
    after = run_isolated(_program(body, switch=_SWITCH_ON), x64=False)
    assert before["x64"] is True and after["x64"] is True
    assert after["out"] == before["out"], output


@pytest.mark.heavy
def test_x64_on_at_import_then_off():
    """64-bit mode switched off after the import gives a single-precision session.

    Interpreter C switches 64-bit mode on before ``import copulax`` and off
    after it; interpreter D never switches it on. ``adf`` and ``kpss`` return
    the same statistic, p-value and ``crit_values`` in both, in ``float32``.
    """
    body = (
        OUTPUTS["adf"]
        + "adf = out\n"
        + OUTPUTS["kpss"]
        + 'out = {"adf": adf, "kpss": out}\n'
    )
    on_then_off = run_isolated(_program(body, switch=_SWITCH_OFF), x64=True)
    off_throughout = run_isolated(_program(body), x64=False)
    assert on_then_off["x64"] is False and off_throughout["x64"] is False
    for test, by_regression in on_then_off["out"].items():
        for regression, fields in by_regression.items():
            assert fields["crit_values"]["dtype"] == "float32", (test, regression)
    assert on_then_off["out"] == off_throughout["out"]
