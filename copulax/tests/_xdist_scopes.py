"""xdist scheduling that keeps each ARMA-GARCH matrix fit on one worker.

Under ``--dist loadscope`` xdist treats every test class as one unit of
work and hands whole units to whichever worker is free.  The classes of
``test_timeseries_arma_garch.py`` are all parametrised over the same 18
matrix labels, and each label needs one expensive REFERENCE-tier joint fit.
:func:`copulax.tests._timeseries_helpers.shared_fit` memoises that fit, but
only inside one process, so a label whose tests are spread over several
workers is fitted again on each of them.  The status audit of December 2026
counted up to 72 matrix fits on four workers against 18 in a serial run,
and 218 distinct fits over the whole suite against 135 serially.

:func:`fit_scope` changes the grouping rule for that one module: all tests
whose bracket id is a matrix label form a single unit, ``matrix::<label>``,
whatever class they sit in, so those tests fit their label on one worker.
Every other test keeps xdist's own rule.  :class:`FitScopeScheduling` plugs
the rule into xdist, and the ``pytest_xdist_make_scheduler`` hook in
``conftest.py`` installs it when ``--dist loadscope`` is requested.

The rule does not make every fit happen once.  A test of that module
whose bracket id is not exactly a label, or that has none, keeps its class
unit: the 30 tests with composite ids such as
``[arma11_garch11_normal-0.05]``, and the 21 methods in 7 classes that take
the ``arma11_garch11_normal`` fit through the unparametrised ``base_fit``
fixture, so that label can still be fitted on up to n − 1 more workers of
a run with n workers (three more under ``-n 4``).
Fits made outside the matrix module are repeated on whichever workers take
their classes, so the sum over the workers' ``[fit-registry]`` lines of a
``-n 4 --dist loadscope`` run of the not-slow suite is not a fixed number:
it was 209 in one run before this scheduler and 164 and 170 in two runs
with it (December 2026), against 135 distinct fits in a serial run.

Only the grouping changes: ``--dist loadscope`` stays on the command line,
and every other ``--dist`` mode, as well as a run without xdist, is left
exactly as it was.

The module name does not match ``test_*.py``, so pytest never collects it.
"""

from __future__ import annotations

from xdist.scheduler.loadscope import LoadScopeScheduling

from copulax.tests._timeseries_helpers import MATRIX_LABELS

__all__ = ["FitScopeScheduling", "fit_scope"]

#: File name of the only test module whose tests are grouped by label.
_MATRIX_MODULE = "test_timeseries_arma_garch.py"

#: Prefix of the scope name of a matrix label.  No node id starts with it,
#: so a label's scope can never collide with a class or module scope.
_MATRIX_SCOPE_PREFIX = "matrix::"


def fit_scope(nodeid: str, labels: frozenset[str]) -> str:
    """Return the xdist scheduling scope of a test.

    A test is grouped by label when it lives in
    ``test_timeseries_arma_garch.py`` and its bracket id is exactly one of
    ``labels``.  The module is recognised by the file name at the end of
    the path part of the node id (the part before the first ``::``), so the
    rule holds whatever directory pytest was started from.  The bracket id
    is the whole text between the last ``[`` and the closing ``]``: a
    composite id such as ``[arma11_garch11_normal-0.05]`` is not a label
    and keeps xdist's own rule.

    Parameters
    ----------
    nodeid : str
        A pytest node id, for example
        ``"copulax/tests/test_x.py::TestA::test_b[c]"``.
    labels : frozenset of str
        The matrix labels whose tests are grouped.

    Returns
    -------
    str
        ``"matrix::" + label`` for a grouped test; otherwise
        ``nodeid.rsplit("::", 1)[0]``, which is the scope xdist's
        ``--dist loadscope`` gives it (its class, or its module for a test
        function).
    """
    path = nodeid.split("::", 1)[0]
    if path.rpartition("/")[2] == _MATRIX_MODULE and nodeid.endswith("]"):
        start = nodeid.rfind("[")
        label = nodeid[start + 1 : -1]
        if start != -1 and label in labels:
            return _MATRIX_SCOPE_PREFIX + label
    return nodeid.rsplit("::", 1)[0]


class FitScopeScheduling(LoadScopeScheduling):
    """``--dist loadscope`` scheduling that keeps each matrix fit on one worker.

    Identical to :class:`xdist.scheduler.loadscope.LoadScopeScheduling`
    except that :meth:`_split_scope` applies :func:`fit_scope`, so the
    tests of one matrix label form one unit of work.

    Attributes
    ----------
    labels : frozenset of str
        The labels passed to :func:`fit_scope`; by default every label of
        :data:`copulax.tests._timeseries_helpers.MATRIX_LABELS`.
    """

    labels: frozenset[str] = frozenset(MATRIX_LABELS)

    def _split_scope(self, nodeid: str) -> str:
        """Return the scope of ``nodeid``, as :func:`fit_scope` defines it.

        Parameters
        ----------
        nodeid : str
            A pytest node id.

        Returns
        -------
        str
            The scope, which xdist uses as the unit of work.
        """
        return fit_scope(nodeid, self.labels)
