"""Unit tests for the xdist grouping rule in ``_xdist_scopes``.

Under ``--dist loadscope`` every test class is one scheduling unit, so a
model fit that several classes of ``test_timeseries_arma_garch.py`` share
is repeated on every worker that happens to run one of those classes.
``fit_scope`` regroups the tests of that module by matrix label instead,
so each label's fit is paid on one worker.  These tests pin the rule
itself, on node ids alone: they build no model, fit nothing and need no
xdist worker, so they run in milliseconds on every tier and carry no
``heavy`` marker.
"""

from copulax.tests._timeseries_helpers import MATRIX_LABELS
from copulax.tests._xdist_scopes import fit_scope

LABELS = frozenset({"arma11_garch11_normal", "ma1_garch11_normal"})
M = "copulax/tests/test_timeseries_arma_garch.py"


def test_matrix_tests_are_grouped_by_label():
    assert (
        fit_scope(f"{M}::TestStats::test_mean[arma11_garch11_normal]", LABELS)
        == "matrix::arma11_garch11_normal"
    )
    assert (
        fit_scope(f"{M}::TestRvs::test_shape[arma11_garch11_normal]", LABELS)
        == "matrix::arma11_garch11_normal"
    )


def test_everything_else_keeps_the_loadscope_rule():
    assert fit_scope(f"{M}::TestStats::test_mean[other]", LABELS) == f"{M}::TestStats"
    assert fit_scope(f"{M}::TestStats::test_plain", LABELS) == f"{M}::TestStats"
    assert (
        fit_scope(
            "copulax/tests/test_ppf.py::TestX::test_y[arma11_garch11_normal]", LABELS
        )
        == "copulax/tests/test_ppf.py::TestX"
    )
    assert fit_scope("copulax/tests/test_ppf.py::test_z", LABELS) == (
        "copulax/tests/test_ppf.py"
    )


def test_all_eighteen_labels_are_known():
    assert len(MATRIX_LABELS) == 18 and len(set(MATRIX_LABELS)) == 18
