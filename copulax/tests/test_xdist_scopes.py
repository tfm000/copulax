"""Unit tests for the xdist grouping rule in ``_xdist_scopes``.

Under ``--dist loadscope`` every test class is one scheduling unit, so a
model fit that several classes of ``test_timeseries_arma_garch.py`` share
is repeated on every worker that happens to run one of those classes.
``fit_scope`` regroups the tests of that module whose bracket id is a matrix
label, so those tests fit their label on one worker.  These tests pin the
rule on node ids, the hook in ``conftest.py`` that installs the scheduler,
and the scheduler's dispatch of a small collection to two stand-in workers.
They build no model, fit nothing and start no xdist worker, so they run in
milliseconds on every tier and carry no ``heavy`` marker.
"""

from pathlib import Path
from types import SimpleNamespace

from copulax.tests._timeseries_helpers import MATRIX_LABELS
from copulax.tests._xdist_scopes import _MATRIX_MODULE, FitScopeScheduling, fit_scope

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
    # A run started inside copulax/tests/ gives node ids that begin with the
    # bare file name; the module is still recognised.
    assert (
        fit_scope(f"{_MATRIX_MODULE}::TestStats::test_mean[ma1_garch11_normal]", LABELS)
        == "matrix::ma1_garch11_normal"
    )
    # The rule names its module by a bare file name: were the module renamed,
    # no node id would match and the scheduler would group nothing.
    assert (Path(__file__).parent / _MATRIX_MODULE).is_file()


def test_everything_else_keeps_the_loadscope_rule():
    assert fit_scope(f"{M}::TestStats::test_mean[other]", LABELS) == f"{M}::TestStats"
    assert fit_scope(f"{M}::TestStats::test_plain", LABELS) == f"{M}::TestStats"
    # A composite id holds a label but is not one: it keeps its class unit.
    assert (
        fit_scope(
            f"{M}::TestConvergence::test_pairs[arma11_garch11_normal-0.05]", LABELS
        )
        == f"{M}::TestConvergence"
    )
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


class _StandInWorker:
    """What ``LoadScopeScheduling`` uses of an xdist worker, and no more.

    The scheduler reads ``gateway.id`` and ``shutting_down`` and calls
    ``send_runtest_some`` and ``shutdown``; those are the attributes of
    ``xdist.workermanage.WorkerController`` it touches in this test.  The
    indexes it sends are recorded in ``pending`` until the test reports them
    complete.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.gateway = SimpleNamespace(id=name)
        self.shutting_down = False
        self.pending: list[int] = []
        self.ran: list[int] = []

    def send_runtest_some(self, indexes: list[int]) -> None:
        self.pending.extend(indexes)

    def shutdown(self) -> None:
        self.shutting_down = True


def test_scheduler_sends_each_label_to_one_worker(pytestconfig):
    """The hook installs the grouping scheduler, which keeps a label together.

    The scheduler is obtained the way xdist's controller obtains it, through
    ``config.hook.pytest_xdist_make_scheduler``, from a stand-in
    configuration asking for ``--dist loadscope`` with two workers.  It is
    then driven through the protocol xdist's controller uses (``add_node``,
    ``add_node_collection``, ``schedule``, ``mark_test_complete``,
    ``tests_finished``) with two stand-in workers, over a collection in which
    each of two labels has tests in three classes.  Every test must run once,
    and all the tests of one label on the same worker.

    Besides the protocol, the test relies on these parts of xdist that are
    not its documented API: the configuration's ``getvalue("tx")`` and
    ``option.loadscopereorder`` (read by ``LoadScopeScheduling``) and the
    worker attributes described in :class:`_StandInWorker`.  A release that
    changes them fails this test loudly rather than leaving it vacuous.
    """
    config = SimpleNamespace(
        getoption=lambda name: {"dist": "loadscope"}[name],
        getvalue=lambda name: {"tx": ["2*popen"]}[name],
        option=SimpleNamespace(loadscopereorder=True),
    )
    scheduler = pytestconfig.hook.pytest_xdist_make_scheduler(config=config, log=None)
    assert type(scheduler) is FitScopeScheduling
    # Any other mode is left to xdist.  No test runs in the controller, whose
    # own implementation would answer here, so the conftest's ``None`` is
    # what comes back.
    other = SimpleNamespace(getoption=lambda name: {"dist": "load"}[name])
    assert pytestconfig.hook.pytest_xdist_make_scheduler(config=other, log=None) is None

    first, second = MATRIX_LABELS[0], MATRIX_LABELS[1]
    collection = [
        f"{M}::{cls}::test_{name}[{label}]"
        for cls in ("TestA", "TestB", "TestC")
        for name in ("x", "y")
        for label in (first, second)
    ]
    collection += [
        f"{M}::TestA::test_pairs[{first}-0.05]",
        f"{M}::TestD::test_plain",
        "copulax/tests/test_ppf.py::TestX::test_y",
        "copulax/tests/test_ppf.py::test_z",
    ]

    workers = [_StandInWorker("gw0"), _StandInWorker("gw1")]
    for worker in workers:
        scheduler.add_node(worker)
    for worker in workers:
        scheduler.add_node_collection(worker, collection)
    assert scheduler.collection_is_completed
    scheduler.schedule()

    for _ in range(len(collection) + 1):
        if not any(worker.pending for worker in workers):
            break
        for worker in workers:
            while worker.pending:
                index = worker.pending.pop(0)
                worker.ran.append(index)
                scheduler.mark_test_complete(worker, index)
    assert scheduler.tests_finished

    ran_by = {}
    for worker in workers:
        for index in worker.ran:
            assert collection[index] not in ran_by, f"{collection[index]} ran twice"
            ran_by[collection[index]] = worker.name
    assert sorted(ran_by) == sorted(collection)
    for label in (first, second):
        owners = {
            ran_by[nodeid] for nodeid in collection if nodeid.endswith(f"[{label}]")
        }
        assert len(owners) == 1, f"the tests of {label} ran on {sorted(owners)}"
