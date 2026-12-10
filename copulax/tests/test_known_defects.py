"""Known defects of the library, with one failing test for each.

The status audit of December 2026 found defects that are fixed during the 4.0.0 work.
This module is their register inside the test suite: every defect has an identifier,
one sentence, and exactly one test that asserts the correct behaviour. Such a test
fails today, so it carries :func:`known_defect`, which marks it as an expected failure.

The convention:

* The commit that fixes a defect removes the mark from its test and moves the
  identifier from ``KNOWN_DEFECTS`` to ``FIXED``. The mark is strict: a test that starts
  to pass fails the suite until that is done.
* A known-defect test fails through ``assert`` only. Any other exception is a real
  failure, so that an expected failure cannot hide a test that is itself broken. A test
  of "this call must raise" therefore asserts :func:`raised`.
* No other test module marks expected failures; ``ALLOWED`` lists the exceptions.
* Every defect the audit registered is a key of exactly one of ``KNOWN_DEFECTS``,
  ``UNDECIDED``, ``NO_TEST`` and ``FIXED``. A defect that no test can serve is in
  ``NO_TEST`` with the reason, and one whose correct behaviour is still an open
  question is in ``UNDECIDED`` with the question.
"""

import re
from collections.abc import Callable
from itertools import combinations
from pathlib import Path
from typing import TypeVar

import pytest

_Test = TypeVar("_Test", bound=Callable[..., object])

# id -> one sentence. A defect that has a test in this module.
KNOWN_DEFECTS: dict[str, str] = {
    # Univariate families and shared numerics
    "D-4a-1a": "Interpolated quantile is wrong unless location ≈ 0 and scale ≈ 1.",
    "D-4a-10a": "A fit on data scaled by 100 returns its starting values.",
    "D-4a-10b": "A fit on data scaled by 1000 returns its starting values.",
    "D-4a-11": "On exactly symmetric data the fit returns ν=1e7, σ=1.3e-4.",
    "D-4a-12a": "The autodiff ν-derivative is wrong at γ=0.",
    "D-4a-12b": "The cdf gradient in ν has the wrong sign.",
    "D-4a-13": "In float32 the gradients in λ and χ are exactly 0.",
    "D-4a-14a": (
        "A q outside [1e-5, 1−1e-5] silently returns the 1e-5 or 1−1e-5 quantile."
    ),
    "D-4a-14b": (
        "The same clamp on the default path; removing it exposes a wrong tail "
        "interpolant."
    ),
    "D-4a-16a": "Returns zeros and negatives.",
    "D-4a-16b": "Catastrophic cancellation.",
    "D-4b-9a": "The default iteration budget stalls.",
    "D-4b-9b": "The default budget stalls.",
    "D-4b-9c": "The default budget stalls.",
    "D-4b-10": "The moment-targeted fit is unstable for ν ≤ 4.",
    "B2-1": "Interpolated tails are inaccurate even at standard parameters.",
    "B2-2": (
        "Real-line quantiles stop near ±6.4e5; this shows only once the `_EPS` clamp "
        "is removed."
    ),
    "B2-3": "The cdf is high by a constant 5.23e-11 for x ≥ 248.",
    "B2-4": "ppf(1e-20) returns 2.2e-308.",
    "B2-5": "ppf(1e-20) returns 0.0.",
    "B2-6": "Returns −inf below about 1e-16 in x64 (q ≤ 1e-8 in float32).",
    "B2-7": (
        "NaN at the median: on the default path for q and the parameters, on the Brent "
        "path for α."
    ),
    "B3-2": "Same.",
    "B3-3": "Same.",
    "B3-4": "The cdf shifts by 2.3e-8.",
    "A3-1": (
        "The autodiff ν-derivative of the t cdf is hard-coded to 0; the ppf's "
        "ν-derivative is also 0, through the implicit-function rule."
    ),
    "B3-1": "Import-time constants stay at float32 accuracy.",
    "B7-4": (
        "The Bessel order-derivative is wrong at small argument. It is the root cause "
        "of D-4a-12a/b, B7-5 and B7-6."
    ),
    # Copulas
    "D-4a-1b": "Copula sampling inherits the default-ppf error in its margins.",
    "D-4a-3a": "The Frank fit is inaccurate for positive dependence.",
    "D-4a-3b": "Any negative dependence is fitted as −100.",
    "D-4a-4a": "The sampler produces too little dependence at large θ.",
    "D-4a-4b": "Negative θ produces positive dependence.",
    "D-4a-5b": (
        "The fitted ν is not the likelihood maximiser; it stays at or near the moment "
        "start."
    ),
    "D-4a-5c": "A box caps ν near 10.",
    "D-4a-6a": (
        "The default fit never estimates P, and the inversion is biased under skewness."
    ),
    "D-4a-7a": "The density is clipped in the tails (u is clipped to [1e-4, 1−1e-4]).",
    "D-4a-7b": (
        "Every margin is truncated at its 1e-4 quantiles, with point masses at the "
        "bounds."
    ),
    "D-4a-8a": "Elliptical copula AIC/BIC count zero copula parameters.",
    "D-4a-8b": "Marginal parameters are never counted.",
    "D-4a-9": "Returns θ<1, outside Gumbel's parameter space, with no warning.",
    "D-4b-1": "The sampler for θ<0 does not produce the AMH copula.",
    "D-4b-2a": "The cdf exceeds 1 or overflows.",
    "D-4b-2b": "The density breaks at large θ.",
    "A3-2": (
        "The copula log-likelihood's ν-gradient has the wrong sign, because the "
        "quantile-transport term is missing."
    ),
    "B2-8": "Returns θ = 1.009, outside [−1, 1).",
    "B2-9": "Returns +inf at (1e-10, 1e-10).",
    "B2-10": "Returns NaN where the density is finite.",
    "B7-6": "Same root cause.",
    "B7-7": (
        "The default stays near its start, ends far below the maximum, and takes about "
        "4.4 minutes."
    ),
    "B7-8": (
        "Not identified: the density is unchanged under (χ, ψ, γ) → (χ/k, kψ, √k·γ)."
    ),
    # Multivariate, time series, other
    "D-4a-2": (
        "The default fit forces det Σ to the sample covariance's determinant and ends "
        "far below the maximum."
    ),
    "D-4a-17": "Raises, although the 3.0.0 changelog advertises it.",
    "D-4b-12": "No tie correction (tau-a).",
    "D-4b-13": "Returns γ, not the skewness.",
    "D-4b-14": 'd=1 fits crash ("Argument to jax.numpy.tril must be at least 2D").',
    "B1-1": (
        "A Σ that is not positive-definite (negative-definite or indefinite) gives a "
        "finite density."
    ),
    "B1-2": "A non-symmetric Σ gives a finite density.",
    "B1-3": "Sampling silently uses the lower triangle.",
    "B1-4": "The test `> 0` lets numerically zero eigenvalues through.",
    "B1-5": (
        "Returns a singular Σ (minimum eigenvalue 7.6e-16) with a finite logpdf of "
        "+14.54."
    ),
    "B7-5": (
        "Same root cause. Any gradient-based skewed-t fit sitting at γ = 0 exactly is "
        "affected."
    ),
    "D-4a-18a": "The forecast swaps α and γ relative to the fit.",
    "D-4a-18b": "Simulation swaps α and γ.",
    "D-4a-18c": "The joint-model forecast swaps α and γ.",
    "D-4a-18d": "Joint-model simulation swaps α and γ.",
    "D-4a-19": (
        "The joint fit depends on the series level, and every fit reports "
        "converged=True."
    ),
    "D-4a-20": (
        "Negative variances are clamped to a standard error of exactly 0, with no "
        "warning."
    ),
    "D-4a-21": (
        "About 5-7% of fits end at θ=±0.999999 with log-likelihood −inf; most report "
        "converged."
    ),
    "D-4a-22": (
        "Reports converged while 42 and 73 log-likelihood units short (2 of 3 seeds)."
    ),
    "D-4a-23": "Counts 6 parameters, not 5 (β=1−α is not free), so AIC is 2 too high.",
    "D-4a-24": "Standard errors become NaN on return-scale data.",
    "D-4a-25": (
        "The warning points to `copulax.timeseries.DataScaler`, which does not exist."
    ),
    "D-4b-4": (
        "Subtracts p+q degrees of freedom and rejects 23.5% of the time at a nominal "
        "5%."
    ),
    "D-4b-5": "Standard errors ignore the α+β=1 constraint (18% too large on ω).",
    "D-4b-6a": (
        "The same key means per-step variance in one method and cumulative variance in "
        "the other."
    ),
    "D-4b-6b": "The same split in the joint model.",
    "D-4b-7": "Save/load drops the convergence fields.",
    "D-4b-8": "Shape parameters are optimised unconstrained.",
    "D-4a-15": "Default keys repeat: identical draws on every iteration.",
    "D-4b-15": (
        "Imports any module named in the file and binds any callable, with no "
        "allow-list."
    ),
    "D-5-1": (
        "Extra keys are silently ignored, so Student-t parameters are accepted by "
        "`normal`."
    ),
}

# id -> the open question. A defect whose correct behaviour is a project decision still
# to be taken, so no test can assert it yet.
UNDECIDED: dict[str, str] = {}

# The reason shared by the defects of a copula fit method that 4.0.0 removes.
_REMOVED_FIT_METHOD = (
    "Concerns one of the four fit methods of the GH and skewed-t copulas that 4.0.0 "
    "removes (`mle`, `ecme`, `ecme_double_gamma`, `ecme_outer_gamma`). A test of its "
    "accuracy would be deleted, not turned green; a test that the names are rejected "
    "comes with the removal."
)

# id -> the reason. A defect that a test cannot serve.
NO_TEST: dict[str, str] = {
    "D-4a-6b": _REMOVED_FIT_METHOD,
    "D-4b-3": _REMOVED_FIT_METHOD,
    "B7-1": _REMOVED_FIT_METHOD,
    "B7-2": _REMOVED_FIT_METHOD,
    "B7-3": _REMOVED_FIT_METHOD,
    "B7-9": _REMOVED_FIT_METHOD,
    "B2-11": (
        "No input triggers it at this commit. It returns to `KNOWN_DEFECTS` if one is "
        "found."
    ),
}

# id -> one sentence. A defect that has been fixed; its test no longer carries the mark.
FIXED: dict[str, str] = {}

# The number of defects the status audit of December 2026 registered. Each is a key of
# exactly one of the four tables above.
REGISTER_ROWS = 89

# path under copulax/tests, in POSIX form -> the reason. The test files other than this
# module that may contain the word "xfail"; an entry is removed once its file no longer
# does.
ALLOWED: dict[str, str] = {
    "test_export.py": (
        "74 parametrised cases fail because a call without a key goes through a "
        "run-time callback that cannot be exported. They stay marked until 4.0.0 makes "
        "un-keyed sampling inside a transformation an error."
    ),
}

# id -> names of the tests that carry it, filled when the module is imported.
_CARRIERS: dict[str, list[str]] = {}


def known_defect(defect_id: str) -> Callable[[_Test], _Test]:
    """Mark a test as the one test of a known defect.

    Parameters
    ----------
    defect_id : str
        A key of ``KNOWN_DEFECTS``.

    Returns
    -------
    Callable
        A decorator. It records the test's name under ``defect_id`` and marks the test
        as a strict expected failure that only an ``AssertionError`` satisfies.

    Raises
    ------
    KeyError
        If ``defect_id`` is not a key of ``KNOWN_DEFECTS``.
    """
    if defect_id not in KNOWN_DEFECTS:
        raise KeyError(f"{defect_id!r} is not a key of KNOWN_DEFECTS")
    reason = f"{defect_id}: {KNOWN_DEFECTS[defect_id]}"
    mark = pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)

    def decorate(test: _Test) -> _Test:
        _CARRIERS.setdefault(defect_id, []).append(test.__name__)
        return mark(test)

    return decorate


def raised(fn: Callable[[], object], exc: type[BaseException] = Exception) -> bool:
    """Report whether calling ``fn`` raises ``exc``.

    A known-defect test of "this call must raise" asserts the result, so that it too
    fails through ``assert`` while the defect is present.

    Parameters
    ----------
    fn : Callable
        Called with no arguments.
    exc : type of BaseException
        The exception that counts. An exception of another type propagates.

    Returns
    -------
    bool
        True when ``fn()`` raised ``exc``, False when it returned.
    """
    try:
        fn()
    except exc:
        return True
    return False


# ---------------------------------------------------------------------------
# The rules that keep the register honest
# ---------------------------------------------------------------------------

# The four tables, by name.
_TABLES: dict[str, dict[str, str]] = {
    "KNOWN_DEFECTS": KNOWN_DEFECTS,
    "UNDECIDED": UNDECIDED,
    "NO_TEST": NO_TEST,
    "FIXED": FIXED,
}

# The form of an id: the prefix of its part of the audit, a row number and an optional
# letter.
_ID_FORM = re.compile(r"^(A3|B[1-9]|D-4a|D-4b|D-5|N)-[0-9]+[a-d]?$")


def test_every_defect_has_exactly_one_test():
    """Each key of ``KNOWN_DEFECTS`` is carried by exactly one test; no other id is."""
    problems: list[str] = []
    for defect_id in sorted(KNOWN_DEFECTS.keys() | _CARRIERS.keys()):
        names = _CARRIERS.get(defect_id, [])
        if defect_id not in KNOWN_DEFECTS:
            problems.append(
                f"{defect_id}: carried by {', '.join(names)}, but not a key of "
                "KNOWN_DEFECTS"
            )
        elif not names:
            problems.append(f"{defect_id}: no test")
        elif len(names) > 1:
            problems.append(f"{defect_id}: {len(names)} tests: {', '.join(names)}")
    assert not problems, (
        f"{len(problems)} problem(s). Each key of KNOWN_DEFECTS needs exactly one test "
        "in this module that carries known_defect(id); the id of a fixed defect moves "
        "to FIXED:\n" + "\n".join(problems)
    )


def test_the_four_tables_partition_the_register():
    """The four tables are pairwise disjoint and hold ``REGISTER_ROWS`` ids together."""
    problems = [
        f"{defect_id}: in {first} and in {second}"
        for (first, a), (second, b) in combinations(_TABLES.items(), 2)
        for defect_id in sorted(a.keys() & b.keys())
    ]
    held = sum(len(table) for table in _TABLES.values())
    if held != REGISTER_ROWS:
        problems.append(
            f"the four tables hold {held} ids; the register has {REGISTER_ROWS} rows"
        )
    assert not problems, (
        f"{len(problems)} problem(s). Every defect of the register is a key of exactly "
        "one of KNOWN_DEFECTS, UNDECIDED, NO_TEST and FIXED:\n" + "\n".join(problems)
    )


def test_expected_failure_marks_live_only_here():
    """Only the files of ``ALLOWED`` contain the word ``xfail``, and each still does."""
    this_module = Path(__file__).resolve()
    tests = this_module.parent
    containing = {
        path.relative_to(tests).as_posix()
        for path in tests.rglob("*.py")
        if path != this_module and "xfail" in path.read_text(encoding="utf-8")
    }
    problems = [
        f"{name}: contains the word 'xfail' and is not a key of ALLOWED"
        for name in sorted(containing - ALLOWED.keys())
    ]
    for name in sorted(ALLOWED):
        path = tests / name
        if not path.is_file():
            problems.append(
                f"ALLOWED lists {name}, which is not a file under copulax/tests"
            )
        elif "xfail" not in path.read_text(encoding="utf-8"):
            problems.append(
                f"ALLOWED lists {name}, which no longer contains the word 'xfail'"
            )
    assert not problems, (
        f"{len(problems)} problem(s). A test marks an expected failure through "
        "known_defect in this module. Another test file may contain the word 'xfail' "
        "only as a key of ALLOWED, with the reason, and leaves ALLOWED once it no "
        "longer does:\n" + "\n".join(problems)
    )


def test_known_defect_rejects_an_unknown_id():
    """``known_defect`` of an id that is not a key of ``KNOWN_DEFECTS`` raises."""
    assert raised(lambda: known_defect("no-such-id"), KeyError)


def test_the_mark_is_strict_and_satisfied_by_assertions_only():
    """``known_defect`` adds one strict ``xfail`` mark that only assertions satisfy."""
    assert KNOWN_DEFECTS, "KNOWN_DEFECTS is empty: there is no id to mark a test with"
    defect_id = next(iter(KNOWN_DEFECTS))
    carriers_before = {key: list(names) for key, names in _CARRIERS.items()}

    def carrier() -> None:
        """Stand in for the test of a defect; never called."""

    try:
        marked = known_defect(defect_id)(carrier)
        marks: list[pytest.Mark] = vars(marked)["pytestmark"]
        assert [mark.name for mark in marks] == ["xfail"]
        options = marks[0].kwargs
        assert options.get("strict") is True
        assert options.get("raises") is AssertionError
        assert str(options.get("reason")).startswith(defect_id)
    finally:
        # The local function is not a test of the id: forget it, so that it never
        # counts as a second test, whatever order the tests run in.
        _CARRIERS.clear()
        _CARRIERS.update(carriers_before)


def test_raised_reports_only_the_named_exception():
    """``raised`` is true for the named exception, false on return; others propagate."""
    assert raised(lambda: 1 / 0, ZeroDivisionError) is True
    assert raised(lambda: None) is False

    def naming_another_type() -> bool:
        return raised(lambda: 1 / 0, KeyError)

    # The ZeroDivisionError must leave raised(..., KeyError); the first assertion shows
    # that raised(..., ZeroDivisionError) then reports it.
    assert raised(naming_another_type, ZeroDivisionError) is True


def test_ids_and_sentences_are_well_formed():
    """Every key of the four tables is an id, and every value one non-empty line."""
    problems: list[str] = []
    for name, table in _TABLES.items():
        for key, value in table.items():
            if not (isinstance(key, str) and _ID_FORM.fullmatch(key)):
                problems.append(f"{name}: {key!r} is not an id of the register's form")
            if not (isinstance(value, str) and value.strip()):
                problems.append(f"{name}[{key!r}]: the value is not a non-empty string")
            elif value.splitlines() != [value]:
                # splitlines knows every line boundary, \r and the Unicode ones too.
                problems.append(f"{name}[{key!r}]: the value has a line break")
    assert not problems, (
        f"{len(problems)} problem(s). A key is an id of the register, such as "
        "'D-4a-1a', 'B2-11' or 'N-1', and a value is one non-empty line:\n"
        + "\n".join(problems)
    )
