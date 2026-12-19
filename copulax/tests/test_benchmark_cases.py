"""The length of the benchmark case list in ``scripts/benchmarks/cases.py``.

``list_cases`` builds the list of the benchmark runner from the library: the families
each subpackage exports, the fit methods each family supports and the dimensions each
copula accepts.  A family, a method or a dimension that disappears shortens the list,
and a run of ``scripts/benchmarks/run.py`` then measures less with the same exit code.
The test here holds the number of cases and the number of configurations not run, so
that a change of either is made on purpose, in the same commit as the change of the
list.

The counts are those of ``run.py --list`` (179 cases, 38 not run).  The baseline
``scripts/benchmarks/results/baseline-2026-12.json`` was measured from that list: it
holds 175 records of cases that ran, because 4 sizes of stepped cases were refused on
their extrapolated memory, and 42 entries under ``not_run``, the 38 configurations
listed as not run and the same 4 sizes.

``run.py --list`` needs the ``resource`` module and the ``ps`` command, which Windows
does not offer, so the cases are counted through ``cases.py`` itself, loaded from its
file under a name of its own: nothing is added to ``sys.path`` and nothing is
measured.  ``run.py`` lists the cases with JAX's 64-bit mode switched on, which is the
precision of the default session; the test does not run in the float32 session.
"""

import importlib.util
from types import ModuleType

from copulax.tests._isolated import REPO_ROOT

#: The file of the benchmark cases.
CASES_FILE = REPO_ROOT / "scripts" / "benchmarks" / "cases.py"

#: The number of cases ``list_cases`` returns, and of configurations not run.
N_CASES = 179
N_NOT_RUN = 38


def _case_module() -> ModuleType:
    """Load ``scripts/benchmarks/cases.py`` as a module of its own name."""
    spec = importlib.util.spec_from_file_location("copulax_benchmark_cases", CASES_FILE)
    assert spec is not None and spec.loader is not None, CASES_FILE
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_benchmark_case_list_has_its_length():
    """The case list has 179 cases and 38 configurations not run."""
    cases, not_run, _ = _case_module().list_cases()
    assert (len(cases), len(not_run)) == (N_CASES, N_NOT_RUN), (
        "the benchmark case list changed length: update N_CASES and N_NOT_RUN in "
        "the same commit as the change of the list"
    )
