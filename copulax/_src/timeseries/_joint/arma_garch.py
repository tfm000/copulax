r"""ARMA(p, q) - GARCH-family(p', q') joint composite estimator.

Single composite class fitting the mean and variance equations
under one MLE objective:

.. math::

    y_t       &= \mu + \sum_{i=1}^p \phi_i\, (y_{t-i} - \mu)
                     + \sum_{j=1}^q \theta_j\, \varepsilon_{t-j}
                     + \varepsilon_t,\\
    \varepsilon_t &= \sigma_t\, z_t,
                  \quad z_t \sim f_z\,(\text{mean}=0, \mathrm{var}=1),\\
    \sigma^2_t &\;=\;
        \mathrm{variance\_recursion}(\varepsilon, \theta_{\mathrm{var}}).

The mean equation uses the centred (Box-Jenkins / Hamilton)
convention — :math:`\mu` is the unconditional mean of the level
series.  This matches rugarch and statsmodels.

The variance equation can be any of the GARCH-family variants:
``GARCH``, ``IGARCH``, ``GJR_GARCH``, ``EGARCH``, ``TGARCH``,
``QGARCH``.  Each variant exposes a uniform ``_ag_*`` backend
interface (pack / unpack / recursion / cold-start / forecast-step
/ rvs-step + flags for analytical-h-step support and
terminal-state class) that this composite consumes — so the joint
fit reuses each variant's existing kernel and reparameterisation
without duplication.

The joint conditional log-likelihood (Bollerslev 1986):

.. math::

    \ell(\theta) = \sum_t \bigl[
        \log f_z(\varepsilon_t / \sigma_t) - \log \sigma_t
      \bigr],

minimised over the combined unconstrained parameter vector via
:func:`projected_gradient`.  Standard errors are correct under
joint MLE — see :class:`copulax._src.timeseries._se` and the
``cov_matrix`` / ``standard_errors`` / ``summary`` methods.

API:

.. code-block:: python

    from copulax.timeseries import ArmaGarch, GJR_GARCH
    from copulax.univariate import skewed_t
    fit = ArmaGarch(
        mean_order=(1, 1),
        var_model=GJR_GARCH,
        var_order=(1, 1),
        residual_dist=skewed_t,
    ).fit(y)

``fit`` defaults to ``init="separable"``: the joint MLE is seeded at
the two-stage separable warm start (ARMA fitted on ``y``, the
standalone variance model fitted on its residuals), so with
best-iterate tracking the joint log-likelihood is never below the
two-stage one.  Cold-start seeds (``"analytical"``, ``"backcast"``,
``"sample"``) remain available as cheaper single-start alternatives,
and ``n_starts > 1`` widens the fit to the multi-start candidate set.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar, cast

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from copulax._src._distributions import Univariate
from copulax._src._utils import _resolve_key
from copulax._src.timeseries._base import TerminalState, TimeSeriesModel
from copulax._src.timeseries._diagnostics import (
    acf as _diag_acf,
    arch_lm as _diag_arch_lm,
    ljung_box as _diag_ljung_box,
    pacf as _diag_pacf,
)
from copulax._src.timeseries._init import (
    arma_pre_sample_state,
    init_arma_params,
)
from copulax._src.timeseries._mean.arma import ARMA
from copulax._src.timeseries._recursions import run_arma, run_arma_garch_rvs_path
from copulax._src.timeseries._residuals._standardise import StandardisedResidual
from copulax._src.timeseries._se import (
    compute_param_cov,
    flat_to_params,
    params_to_flat,
)
from copulax._src.timeseries._stationarity import (
    ar_to_raw,
    ma_to_raw,
    raw_to_ar,
    raw_to_ma,
)
from copulax._src.timeseries._summary import (
    ParamSection,
    build_diagnostic_rows,
    display_residual_name,
    format_summary,
    iter_param_rows,
    residual_section,
)
from copulax._src.timeseries._unit_root import adf as _diag_adf, kpss as _diag_kpss
from copulax._src.timeseries._variance._garch_base import (
    _COLD_START_MODES,
    GARCHBase,
    _ordered_cold_start_modes,
)
from copulax._src.timeseries._variance.garch import GARCH
from copulax._src.typing import Scalar

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    # matplotlib enters through the plotting helpers' own deferred
    # imports; annotating the axes arguments must not pull it forward.
    from matplotlib.axes import Axes

_VAR_FLOOR: float = 1e-12
_SIGMA_FLOOR: float = 1e-6

#: Whitelist of variance models supported by the joint composite.
#: GARCH-M is excluded because it has its own mean equation that
#: would conflict with the ARMA mean here.
_SUPPORTED_VAR_MODELS: tuple = ()  # populated lazily; see _is_supported_var.


def _is_supported_var(var_model_cls: type) -> bool:
    """Whitelist check; populated lazily to avoid circular imports."""
    from copulax._src.timeseries._variance.egarch import EGARCH
    from copulax._src.timeseries._variance.gjr_garch import GJR_GARCH
    from copulax._src.timeseries._variance.igarch import IGARCH
    from copulax._src.timeseries._variance.qgarch import QGARCH
    from copulax._src.timeseries._variance.tgarch import TGARCH

    return var_model_cls in (
        GARCH,
        IGARCH,
        GJR_GARCH,
        EGARCH,
        TGARCH,
        QGARCH,
    )


class ArmaGarchTerminalState(TerminalState):
    r"""Composite terminal state — ARMA carry plus a variant-specific
    variance carry.

    ``y_lags`` and ``eps_lags`` come from the ARMA recursion;
    ``var_state`` is a variant-specific tuple matching the carry
    layout the chosen GARCH-family kernel consumes (e.g. for vanilla
    GARCH it's ``(eps_sq_lags, var_lags)``; for GJR it's
    ``(eps_sq_lags, neg_eps_sq_lags, var_lags)``).
    """

    y_lags: Array
    eps_lags: Array
    var_state: tuple


class ArmaGarch(TimeSeriesModel):
    r"""Joint ARMA(p, q) - GARCH-family(p', q') composite estimator.

    See module docstring for the model and the API contract.

    The mean equation uses the centred (Box-Jenkins / Hamilton) form
    (:math:`\mu` is the unconditional mean); the variance equation is any
    of the reviewed GARCH-family variants, whose kernel and
    reparameterisation the composite reuses.  The joint conditional
    log-likelihood is minimised over the combined parameter vector.

    Note:
        The joint free-parameter count for the ARMA-IGARCH combination is
        corrected under CR-01 (owned by Plan 09): the variance section
        must be counted via the variant's own free-parameter accounting
        (IGARCH's :math:`\sum \alpha + \sum \beta = 1` constraint removes
        one degree of freedom) rather than by summing natural-value sizes.

    References
    ----------
    .. [1] Box, G.E.P. & Jenkins, G.M. (1970); Hamilton, J.D. (1994),
       ch. 3-5 — the centred ARMA(p, q) mean equation.
    .. [2] Bollerslev, T. (1986). *Generalized autoregressive conditional
       heteroskedasticity*. Journal of Econometrics, 31(3), 307-327 — the
       joint conditional log-likelihood :math:`\sum_t [\log f_z(
       \varepsilon_t / \sigma_t) - \log \sigma_t]`.  The variance
       recursion follows the selected variant's source (Bollerslev 1986;
       Engle-Bollerslev 1986; GJR 1993; Nelson 1991; Zakoian 1994;
       Sentana 1995).  Standard errors: Bollerslev-Wooldridge (1992) and
       Pagan-Newey; see :mod:`copulax._src.timeseries._se`.
    """

    # ---- static configuration -------------------------------------------
    mean_order: tuple = eqx.field(static=True)  # (p, q)
    var_order: tuple = eqx.field(static=True)  # (p', q')
    var_model: type = eqx.field(static=True)  # GARCH-family class

    # ---- residual distribution (traced PyTree) -------------------------
    # Pre-fit: user template singleton; post-fit: the fitted
    # standardised (mean=0, var=1) residual distribution — see
    # the analogous field in ``ARMABase`` for the full contract.
    residual_dist: Univariate | None = None

    # ---- traced fitted parameters --------------------------------------
    phi: Array | None = None
    theta: Array | None = None
    mu: Array | None = None
    var_params: dict | None = None
    residual_params: dict | None = None
    terminal_state: ArmaGarchTerminalState | None = None

    # ---- diagnostics ---------------------------------------------------
    n_train_: int | None = None
    cov_matrix_: Array | None = None
    standard_errors_: dict | None = None

    # ---- post-fit residual diagnostics (cached default-arg results) ----
    # Single canonical bundle of every fit-time scalar / array / test
    # result on the joint-fit standardised residuals.  Schema:
    #
    # * ``"loglikelihood"``, ``"aic"``, ``"bic"`` — model-fit scalars.
    # * ``"acf"``, ``"pacf"`` — shape ``(21,)`` autocorrelation arrays
    #   at the default ``lags=20`` (PACF uses ``method="yule_walker"``).
    # * ``"ljung_box"``, ``"ljung_box_sq"``, ``"arch_lm"``, ``"adf"``,
    #   ``"kpss"`` — standardised hypothesis-test result dicts.
    #
    # All ``y=None`` defaults across the diagnostic accessors and
    # ``summary()`` read from this dict.
    residual_diagnostics_: dict | None = None

    # ---- convergence-status leaves (D-09, plain-named per HARD-06) ------
    # JIT-safe array leaves populated at fit time from the solver result;
    # plain-named (NO trailing underscore).  See ``GARCHBase`` for the
    # field contract.
    converged: Array | None = None
    grad_norm: Array | None = None
    n_iterations: Array | None = None
    nan_encountered: Array | None = None
    n_finite_candidates: Array | None = None
    best_candidate: Array | None = None

    _supported_methods: ClassVar[frozenset] = frozenset(
        {"separable", "analytical", "backcast", "sample", "warm"}
    )

    def __init__(
        self,
        mean_order: tuple = (0, 0),
        var_model: type = GARCH,
        var_order: tuple = (0, 0),
        *,
        residual_dist: Univariate | None = None,
        name: str = "ArmaGarch",
        phi: ArrayLike | None = None,
        theta: ArrayLike | None = None,
        mu: Scalar | None = None,
        var_params: dict | None = None,
        residual_params: dict | None = None,
        terminal_state: ArmaGarchTerminalState | None = None,
        n_train_: int | None = None,
        cov_matrix_: ArrayLike | None = None,
        standard_errors_: dict | None = None,
        residual_diagnostics_: dict | None = None,
        converged: Scalar | None = None,
        grad_norm: Scalar | None = None,
        n_iterations: Scalar | None = None,
        nan_encountered: Scalar | None = None,
        n_finite_candidates: Scalar | None = None,
        best_candidate: Scalar | None = None,
    ):
        if not _is_supported_var(var_model):
            raise NotImplementedError(
                f"ArmaGarch does not support {var_model.__name__!r} as a "
                "variance variant.  Supported: GARCH, IGARCH, GJR_GARCH, "
                "EGARCH, TGARCH, QGARCH.  GARCH-M has its own mean "
                "equation and is incompatible with the ARMA mean — fit it "
                "as a standalone model instead."
            )
        if (not isinstance(mean_order, tuple)) or len(mean_order) != 2:
            raise ValueError(f"mean_order must be a (p, q) tuple; got {mean_order!r}.")
        if (not isinstance(var_order, tuple)) or len(var_order) != 2:
            raise ValueError(f"var_order must be a (p, q) tuple; got {var_order!r}.")
        super().__init__(name=name)
        self.mean_order = (int(mean_order[0]), int(mean_order[1]))
        self.var_order = (int(var_order[0]), int(var_order[1]))
        self.var_model = var_model
        if residual_dist is None:
            from copulax._src.univariate.normal import normal as _normal

            residual_dist = _normal
        self.residual_dist = residual_dist
        self.phi = (
            jnp.asarray(phi, dtype=float).reshape(-1) if phi is not None else None
        )
        self.theta = (
            jnp.asarray(theta, dtype=float).reshape(-1) if theta is not None else None
        )
        self.mu = jnp.asarray(mu, dtype=float).reshape(()) if mu is not None else None
        self.var_params = (
            {k: jnp.asarray(v, dtype=float) for k, v in var_params.items()}
            if var_params is not None
            else None
        )
        # Key the migration guard on the STABLE family identifier
        # (``type(self).__name__``), never the mutable display ``name`` —
        # see :meth:`TimeSeriesModel._guard_residual_params` (WR-01).
        self.residual_params = self._guard_residual_params(
            type(self).__name__, residual_params
        )
        self.terminal_state = terminal_state
        self.n_train_ = int(n_train_) if n_train_ is not None else None
        self.cov_matrix_ = (
            jnp.asarray(cov_matrix_, dtype=float) if cov_matrix_ is not None else None
        )
        self.standard_errors_ = (
            dict(standard_errors_) if standard_errors_ is not None else None
        )
        self.residual_diagnostics_ = (
            dict(residual_diagnostics_) if residual_diagnostics_ is not None else None
        )
        # Convergence-status leaves (D-09) — coerced to typed array leaves.
        self.converged = self._coerce_status_leaf(converged, bool)
        self.grad_norm = self._coerce_status_leaf(grad_norm, float)
        self.n_iterations = self._coerce_status_leaf(n_iterations, jnp.int32)
        self.nan_encountered = self._coerce_status_leaf(nan_encountered, bool)
        self.n_finite_candidates = self._coerce_status_leaf(
            n_finite_candidates, jnp.int32
        )
        self.best_candidate = self._coerce_status_leaf(best_candidate, jnp.int32)

    # ------------------------------------------------------------------
    # Order accessors / variance backend
    # ------------------------------------------------------------------
    @property
    def p(self) -> int:
        return self.mean_order[0]

    @property
    def q(self) -> int:
        return self.mean_order[1]

    @property
    def p_var(self) -> int:
        return self.var_order[0]

    @property
    def q_var(self) -> int:
        return self.var_order[1]

    @property
    def _var_backend(self) -> GARCHBase:
        r"""Unfitted variance instance providing the ``_ag_*`` backend.

        Cheap to construct (just static fields); reconstructed on
        every call rather than stored as a field so the ArmaGarch
        instance stays a clean PyTree.
        """
        return self.var_model(
            p=self.p_var,
            q=self.q_var,
            residual_dist=self.residual_dist,
        )

    # ------------------------------------------------------------------
    # params property
    # ------------------------------------------------------------------
    @property
    def _stored_params(self) -> dict | None:
        r"""Canonical parameter dict.

        Schema (variant-dependent for the variance section):

        ``{
            "phi":       (p,),
            "theta":     (q,),
            "mu":        (),
            <variance keys: variant-specific>,
            "residual":  {<shape-only dict>},
        }``

        ``mu`` is the unconditional mean of the level series under
        the centred-form ARMA recursion.
        """
        if (
            self.phi is None
            or self.theta is None
            or self.mu is None
            or self.var_params is None
            or self.residual_params is None
        ):
            return None
        return {
            "phi": self.phi,
            "theta": self.theta,
            "mu": self.mu,
            **self.var_params,
            "residual": dict(self.residual_params),
        }

    @property
    def n_params(self) -> int:
        wrapper = StandardisedResidual(cast("Univariate", self.residual_dist))
        # phi(p) + theta(q) + c(1) + variance natural params + residual shape
        n_var = sum(
            jnp.atleast_1d(jnp.asarray(v, dtype=float)).size
            for v in self._var_backend._ag_cold_start(
                jnp.zeros((10,), dtype=float),  # placeholder
                "backcast",
                None,
                wrapper,
            ).values()
        )
        return self.p + self.q + 1 + int(n_var) + wrapper.n_shape_params

    def _wrapper(self) -> StandardisedResidual:
        return StandardisedResidual(cast("Univariate", self.residual_dist))

    # ------------------------------------------------------------------
    # Pack / unpack — ARMA section + variance section + residual section
    # ------------------------------------------------------------------
    def _pack_x0(
        self,
        params_dict: dict,
        wrapper: StandardisedResidual,
    ) -> Array:
        r"""Layout: ``[raw_phi(p), raw_theta(q), mu(1), var_section,
        raw_residual_shape]``."""
        backend = self._var_backend
        phi = jnp.asarray(params_dict["phi"], dtype=float).reshape(-1)
        theta = jnp.asarray(params_dict["theta"], dtype=float).reshape(-1)
        mu = jnp.asarray(params_dict["mu"], dtype=float).reshape(())
        residual = params_dict.get("residual", {}) or {}
        # Extract variance-specific keys.
        var_keys = backend._ag_var_keys()
        var_dict = {k: params_dict[k] for k in var_keys}

        raw_phi = ar_to_raw(phi) if self.p > 0 else jnp.zeros((0,), dtype=float)
        raw_theta = ma_to_raw(theta) if self.q > 0 else jnp.zeros((0,), dtype=float)
        raw_var = backend._ag_pack_x0(var_dict, wrapper, residual)
        raw_residual = wrapper.shape_params_to_array(residual)
        return jnp.concatenate(
            [raw_phi, raw_theta, mu.reshape((1,)), raw_var, raw_residual]
        )

    def _unpack_raw(
        self,
        raw: Array,
        wrapper: StandardisedResidual,
    ) -> tuple[Array, Array, Array, dict, dict]:
        r"""Inverse of :meth:`_pack_x0`.

        Returns ``(phi, theta, mu, var_dict, residual_dict)``.
        """
        backend = self._var_backend
        idx = 0
        raw_phi = raw[idx : idx + self.p]
        idx += self.p
        raw_theta = raw[idx : idx + self.q]
        idx += self.q
        mu = raw[idx]
        idx += 1
        n_var_raw = backend._ag_n_raw(wrapper)
        raw_var = raw[idx : idx + n_var_raw]
        idx += n_var_raw
        raw_residual = raw[idx : idx + wrapper.n_shape_params]

        phi = raw_to_ar(raw_phi) if self.p > 0 else jnp.zeros((0,), dtype=float)
        theta = raw_to_ma(raw_theta) if self.q > 0 else jnp.zeros((0,), dtype=float)
        residual = wrapper.shape_params_from_array(raw_residual)
        var_dict = backend._ag_unpack_raw(raw_var, wrapper, residual)
        return phi, theta, mu, var_dict, residual

    # ------------------------------------------------------------------
    # Recursion (ARMA → variance) using the backend
    # ------------------------------------------------------------------
    def _run_recursion(
        self,
        y: Array,
        phi: Array,
        theta: Array,
        mu: Array,
        var_params: dict,
        residual_params: dict,
        init_y_lags: Array,
        init_eps_lags: Array,
        init_var_state: tuple,
    ) -> tuple[Array, Array, Array, ArmaGarchTerminalState]:
        backend = self._var_backend
        mu_seq, eps_seq, arma_terminal = run_arma(
            y=y,
            phi=phi,
            theta=theta,
            mu=mu,
            init_y_lags=init_y_lags,
            init_eps_lags=init_eps_lags,
        )
        var_seq, var_terminal_tuple = backend._ag_run_recursion(
            eps_seq,
            var_params,
            residual_params,
            init_var_state,
        )
        terminal_state = ArmaGarchTerminalState(
            y_lags=arma_terminal[0],
            eps_lags=arma_terminal[1],
            var_state=var_terminal_tuple,
        )
        return mu_seq, eps_seq, var_seq, terminal_state

    # ------------------------------------------------------------------
    # Initial state for the recursion
    # ------------------------------------------------------------------
    def _build_initial_state(
        self,
        y: Array,
        mode: str,
        backcast_length: int | None,
        residual_params: dict,
    ) -> tuple[Array, Array, tuple]:
        init_y_lags, init_eps_lags = arma_pre_sample_state(
            y,
            p=self.p,
            q=self.q,
            mode=mode,
            backcast_length=backcast_length,
        )
        init_var_state = self._var_backend._ag_initial_state(
            y,
            mode=mode,
            backcast_length=backcast_length,
            residual_params=residual_params,
        )
        return init_y_lags, init_eps_lags, init_var_state

    # ------------------------------------------------------------------
    # Cold-start
    # ------------------------------------------------------------------
    def _build_cold_start(
        self,
        y: Array,
        wrapper: StandardisedResidual,
        init: str,
        backcast_length: int | None,
    ) -> dict:
        arma_seed = init_arma_params(y, p=self.p, q=self.q, mode=init)
        if self.p > 0:
            y_arr = jnp.asarray(y, dtype=float).reshape(-1)
            y_centred = y_arr - jnp.mean(y_arr)
            n = int(y_arr.shape[0])
            r = jnp.zeros((n,), dtype=float)
            for i in range(self.p):
                r = r.at[i + 1 :].add(-arma_seed["phi"][i] * y_centred[: n - (i + 1)])
            r = r + y_centred
            eps_proxy = r
        else:
            eps_proxy = jnp.asarray(y, dtype=float).reshape(-1) - jnp.mean(
                jnp.asarray(y, dtype=float)
            )
        var_seed = self._var_backend._ag_cold_start(
            eps_proxy,
            mode=init,
            backcast_length=backcast_length,
            wrapper=wrapper,
        )
        return {
            "phi": arma_seed["phi"],
            "theta": arma_seed["theta"],
            "mu": arma_seed["mu"],
            **var_seed,
            "residual": wrapper.example_shape_params(),
        }

    def _separable_warm_start(
        self,
        y: Array,
        wrapper: StandardisedResidual,
        backcast_length: int | None,
        maxiter: int,
        lr: float,
    ) -> dict:
        r"""Two-stage separable solution as a joint-fit warm start.

        Fits the ARMA mean on ``y``, takes its residuals, fits the
        standalone variance model on those residuals, and combines the two
        parameter sets into a single joint-parameter dict.  This is the
        default fit seed (``init="separable"``) and the dominant candidate
        in the HARD-04 multi-start set: because the joint MLE is run from
        this exact point and the solver keeps the best iterate it sees,
        the joint log-likelihood is structurally at least the
        log-likelihood of the two-stage point (dossier section 6) —
        making ``joint_ll >= separable_ll`` a property of the fit rather
        than a solver coincidence.

        The two sub-fits are ordinary ``projected_gradient`` fits, so this
        construction traces cleanly under ``jax.jit(fit)``.
        """
        arma_fit = ARMA(
            p=self.p,
            q=self.q,
            residual_dist=self.residual_dist,
        ).fit(y, init="analytical", maxiter=maxiter, lr=lr)
        eps = arma_fit.residuals(y)["residuals"]
        var_fit = self.var_model(
            p=self.p_var,
            q=self.q_var,
            residual_dist=self.residual_dist,
        ).fit(eps, init="analytical", maxiter=maxiter, lr=lr)
        var_keys = self._var_backend._ag_var_keys()
        return {
            "phi": cast("dict", arma_fit.params)["phi"],
            "theta": cast("dict", arma_fit.params)["theta"],
            "mu": cast("dict", arma_fit.params)["mu"],
            **{k: var_fit.params[k] for k in var_keys},
            "residual": dict(var_fit.params["residual"]),
        }

    def _cold_start_x0_batch(
        self,
        y: Array,
        wrapper: StandardisedResidual,
        backcast_length: int | None,
        maxiter: int,
        lr: float,
        init: str,
        n_starts: int,
    ) -> list:
        r"""Candidate start vectors for the joint fit, in priority order.

        The chosen ``init`` mode's seed is always candidate 0 — it is the
        seed a single-start fit runs — so truncating the priority list to
        ``n_starts`` always preserves the single-start seed and adds
        lower-priority candidates only when more starts are requested.

        With ``init="separable"`` (the default) the priority order is:

          0. the two-stage separable warm start
             (:meth:`_separable_warm_start`) — the joint MLE run from it
             (with best-iterate tracking) makes
             ``joint_ll >= separable_ll`` structural (dossier section 6);
          1. onward: the cold-start init modes in their
             :data:`_COLD_START_MODES` order (``analytical``,
             ``backcast``, ``sample``).

        With a cold ``init`` mode the chosen seed stays candidate 0 — a
        single-start cold fit therefore skips the two separable sub-fits
        entirely (the cheap escape hatch) — followed by:

          1. the two-stage separable warm start;
          2. onward: the remaining cold-start init modes.

        The list is truncated to ``n_starts`` (capped at the 4 available
        joint candidates).  Every candidate packs to the same flat
        joint-parameter layout so they stack into one batch; the
        multi-start fit runs them and returns the finite-likelihood argmax.
        """
        if init == "separable":
            # Candidate 0: the separable warm start — the default seed.
            starts = [
                self._pack_x0(
                    self._separable_warm_start(
                        y,
                        wrapper,
                        backcast_length=backcast_length,
                        maxiter=maxiter,
                        lr=lr,
                    ),
                    wrapper,
                )
            ]
            extra_modes = _COLD_START_MODES
        else:
            # Candidate 0: the chosen cold init-mode seed.
            starts = [
                self._pack_x0(
                    self._build_cold_start(
                        y,
                        wrapper,
                        init=init,
                        backcast_length=backcast_length,
                    ),
                    wrapper,
                )
            ]
            if n_starts > 1:
                # Candidate 1: the separable warm start (built only now —
                # the ARMA + standalone-variance sub-fits are the cost a
                # single-start cold fit deliberately avoids).
                starts.append(
                    self._pack_x0(
                        self._separable_warm_start(
                            y,
                            wrapper,
                            backcast_length=backcast_length,
                            maxiter=maxiter,
                            lr=lr,
                        ),
                        wrapper,
                    )
                )
            extra_modes = _ordered_cold_start_modes(init)[1:]

        # Remaining candidates: cold-start init modes, built only while
        # slots remain under ``n_starts``.
        for mode in extra_modes:
            if len(starts) >= n_starts:
                break
            starts.append(
                self._pack_x0(
                    self._build_cold_start(
                        y,
                        wrapper,
                        init=mode,
                        backcast_length=backcast_length,
                    ),
                    wrapper,
                )
            )
        return starts[:n_starts]

    # ------------------------------------------------------------------
    # Fit objective
    # ------------------------------------------------------------------
    def _make_objective(
        self,
        wrapper: StandardisedResidual,
    ) -> Callable[[Array, Array, Array, Array, tuple], Array]:
        def objective(
            raw: Array,
            y: Array,
            init_y_lags: Array,
            init_eps_lags: Array,
            init_var_state: tuple,
        ) -> Array:
            phi, theta, mu, var_dict, residual = self._unpack_raw(raw, wrapper)
            _, eps_seq, var_seq, _ = self._run_recursion(
                y,
                phi,
                theta,
                mu,
                var_dict,
                residual,
                init_y_lags,
                init_eps_lags,
                init_var_state,
            )
            sigma_seq = jnp.sqrt(jnp.maximum(var_seq, _VAR_FLOOR))
            z = eps_seq / sigma_seq
            logpdf = wrapper.logpdf(z, residual) - jnp.log(sigma_seq)
            finite = jnp.isfinite(logpdf)
            safe_logpdf = jnp.where(finite, logpdf, 0.0)
            invalid_penalty = 1e6 * (~finite).mean()
            return -safe_logpdf.mean() + invalid_penalty

        return objective

    # ------------------------------------------------------------------
    # Public fit
    # ------------------------------------------------------------------
    def fit(
        self,
        y: ArrayLike,
        *,
        init: str = "separable",
        init_params: dict | None = None,
        n_starts: int = 1,
        backcast_length: int | None = None,
        maxiter: int = 300,
        lr: float = 0.05,
        name: str | None = None,
    ) -> ArmaGarch:
        r"""Fit the joint ARMA-GARCH composite to a level series ``y``.

        Single MLE over the combined parameter vector.

        Note:
            If you intend to jit wrap this function, ensure that
            ``init``, ``n_starts``, ``maxiter`` and ``backcast_length``
            are static arguments.

        Args:
            y: shape ``(n,)`` — the level series to fit.
            init: One of ``"separable"`` (default — seed the joint MLE at
                the two-stage separable warm start: the ARMA mean is
                fitted on ``y``, the standalone variance model on its
                residuals, and the joint optimisation starts from the
                combined point, so the joint log-likelihood is never
                below the two-stage one), the cold-start modes
                ``"analytical"``, ``"backcast"``, ``"sample"``
                (closed-form seeds; a single-start cold fit skips the
                separable sub-fits), or ``"warm"`` (explicit parameters
                via ``init_params``).
            init_params: Warm-start parameter dict; required when
                ``init="warm"``.
            n_starts: Number of optimiser starts.  The default ``1`` fits
                from the chosen ``init`` seed alone.  Values ``> 1`` run a
                multi-start fit over the candidate priority list — the
                chosen seed first, then the two-stage separable warm start
                (for a cold ``init``) and the remaining cold-start modes
                (under the default ``init="separable"``: the separable
                warm start, then ``analytical``, ``backcast``,
                ``sample``) — returning the best finite-likelihood
                result; the count is capped at the number of available
                candidates.  Ignored when ``init="warm"``.
            backcast_length: Pre-sample window; ``None`` uses the full
                series.
            maxiter: Adam iterations.
            lr: Adam learning rate.
            name: Optional custom name for the fitted instance.
        """
        self._check_method(init)
        n_starts = self._validate_n_starts(n_starts)
        wrapper = StandardisedResidual(cast("Univariate", self.residual_dist))
        backend = self._var_backend
        var_keys = backend._ag_var_keys()
        y_arr = self._validate_series(y)
        n = int(y_arr.shape[0])
        self._validate_backcast_length(backcast_length, n)

        # Assemble the candidate start set.  The default init="separable"
        # seeds candidate 0 at the two-stage separable warm start; a cold
        # init mode seeds candidate 0 at its closed-form seed (no separable
        # sub-fits at n_starts==1 — the cheap escape hatch).  n_starts>1
        # extends the priority list with the remaining candidates;
        # ``init="warm"`` is a single explicit-parameter start.
        if init == "warm":
            if init_params is None:
                raise ValueError(
                    "init='warm' requires init_params (a parameter dict "
                    "matching the schema returned by `model.params`)."
                )
            cold = dict(init_params)
            for key in ("phi", "theta", "mu", "residual"):
                if key not in cold:
                    raise KeyError(
                        f"Warm-start init_params missing required key {key!r}."
                    )
            for key in var_keys:
                if key not in cold:
                    raise KeyError(
                        f"Warm-start init_params missing variance key {key!r}."
                    )
            starts = [self._pack_x0(cold, wrapper)]
        else:
            starts = self._cold_start_x0_batch(
                y_arr,
                wrapper,
                backcast_length=backcast_length,
                maxiter=maxiter,
                lr=lr,
                init=init,
                n_starts=n_starts,
            )

        # Pre-sample state — shared across every candidate so they are all
        # scored on the identical likelihood surface (the backcast
        # pre-sample; the ``"sample"`` param seed is still a candidate
        # start, just evaluated on the same pre-sample state).  The
        # residual arg is unused by every variant's pre-sample builder, so
        # a canonical example is passed.
        init_y_lags, init_eps_lags, init_var_state = self._build_initial_state(
            y_arr,
            mode="backcast",
            backcast_length=backcast_length,
            residual_params=wrapper.example_shape_params(),
        )

        objective = self._make_objective(wrapper)
        obj_kwargs = {
            "y": y_arr,
            "init_y_lags": init_y_lags,
            "init_eps_lags": init_eps_lags,
            "init_var_state": init_var_state,
        }
        # HARD-04: vmap the candidate starts through the best-iterate
        # projected_gradient and keep the finite-likelihood argmax.  The
        # default init="separable" seeds candidate 0 at the two-stage
        # separable point, so joint_ll >= separable_ll holds by
        # construction for every default fit (dossier section 6); a cold
        # init recovers the same dominance once n_starts>1 puts the
        # separable warm start back in the candidate set.
        res, candidate_stats = self._multi_start_fit(
            objective,
            starts,
            obj_kwargs,
            lr=lr,
            maxiter=maxiter,
        )
        x_opt = res["x"]
        phi, theta, mu, var_dict, residual = self._unpack_raw(x_opt, wrapper)

        # D-09: convergence status from the solver result (with the real
        # multi-start candidate aggregates).
        status = self._compute_convergence_status(
            res,
            objective,
            x_opt,
            (y_arr, init_y_lags, init_eps_lags, init_var_state),
            maxiter,
            candidate_stats=candidate_stats,
        )
        # D-10: fire the convergence / data-scale warnings host-side.
        self._deliver_fit_warnings(status, jnp.var(y_arr))

        _, eps_seq, var_seq, terminal = self._run_recursion(
            y_arr,
            phi,
            theta,
            mu,
            var_dict,
            residual,
            init_y_lags,
            init_eps_lags,
            init_var_state,
        )

        # Joint-fit standardised residuals (reused for the raw LL below and
        # the cached diagnostics).
        sigma_train = jnp.sqrt(jnp.maximum(var_seq, _VAR_FLOOR))
        z_train = eps_seq / sigma_train

        # WR-05: report the RAW NaN-propagating log-likelihood sum at the
        # fitted params, not the penalised optimiser objective (which floors
        # non-finite contributions).  A degenerate joint fit reports NaN.
        loglike = self._raw_ll_sum(
            wrapper,
            z_train,
            jnp.log(sigma_train),
            residual,
        )
        # n_params: phi + theta + c + variance + residual.
        n_var = sum(
            jnp.atleast_1d(jnp.asarray(v, dtype=float)).size for v in var_dict.values()
        )
        n_params_total = self.p + self.q + 1 + int(n_var) + wrapper.n_shape_params
        aic = 2.0 * n_params_total - 2.0 * loglike
        bic = n_params_total * jnp.log(jnp.asarray(n, dtype=float)) - 2.0 * loglike

        # Compute joint robust SE in natural-parameter space.
        params_dict_for_se = {
            "phi": phi,
            "theta": theta,
            "mu": mu,
            **var_dict,
            "residual": residual,
        }
        cov_const, _, se_dict = self._compute_se(
            params_dict=params_dict_for_se,
            wrapper=wrapper,
            y_arr=y_arr,
            init_y_lags=init_y_lags,
            init_eps_lags=init_eps_lags,
            init_var_state=init_var_state,
            n_obs=n,
        )

        # Cache the five default-arg residual diagnostics on the
        # joint-fit standardised residuals so ``summary()`` and the
        # ``*_residuals(y=None)`` accessors return them without
        # recomputation (``z_train`` computed above alongside the raw LL).
        diagnostics = self._compute_residual_diagnostics(
            z_train,
            loglikelihood=loglike,
            aic=aic,
            bic=bic,
        )

        # Promote the unfitted template to the fitted standardised
        # distribution so ``fit.residual_dist`` is the canonical
        # accessor.
        fitted_residual_dist = wrapper.to_distribution(
            residual,
            name=f"{cast('Univariate', self.residual_dist).name}-stdresid",
        )

        if name is None:
            name = (
                f"FittedArmaGarch(({self.p},{self.q})x"
                f"({self.p_var},{self.q_var}))-{self.var_model.__name__}"
                f"-{cast('Univariate', self.residual_dist).name}"
            )
        return type(self)(
            mean_order=self.mean_order,
            var_model=self.var_model,
            var_order=self.var_order,
            residual_dist=fitted_residual_dist,
            name=name,
            phi=phi,
            theta=theta,
            mu=mu,
            var_params=var_dict,
            residual_params=residual,
            terminal_state=terminal,
            n_train_=n,
            cov_matrix_=cov_const,
            standard_errors_=se_dict,
            residual_diagnostics_=diagnostics,
            converged=status["converged"],
            grad_norm=status["grad_norm"],
            n_iterations=status["n_iterations"],
            nan_encountered=status["nan_encountered"],
            n_finite_candidates=status["n_finite_candidates"],
            best_candidate=status["best_candidate"],
        )

    # ------------------------------------------------------------------
    # Conditional moments / residuals
    # ------------------------------------------------------------------
    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise ValueError(
                f"Model {self.name!r} is not fitted; call `.fit(y)` first."
            )

    def _require_cached_diagnostics(self) -> None:
        r"""Guard the cached ``y=None`` fast paths (WR-04).

        ``_require_fitted`` only checks that parameters are present; a
        fitted instance can still carry ``residual_diagnostics_ is None``
        (manual construction, ``_fitted_instance``-style reconstruction,
        or a ``.cpx`` saved without the diagnostics bundle).  The cached
        ``loglikelihood()/aic()/bic()`` fast paths subscript that bundle,
        so without this guard they raise a bare ``TypeError: 'NoneType'
        object is not subscriptable``.  Raise the informative
        ``ValueError`` instead, matching the sibling accessors.
        """
        self._require_fitted()
        if self.residual_diagnostics_ is None:
            raise ValueError(
                f"Model {self.name!r} has no cached residual diagnostics; "
                "only the default-argument (`y=None`) result is cached at "
                "fit time.  Refit the model, load a checkpoint that "
                "includes the diagnostics bundle, or pass a series `y` to "
                "recompute."
            )

    def _recursion_inputs(
        self,
        y: ArrayLike,
        init: str,
        backcast_length: int | None,
    ) -> tuple[Array, tuple]:
        y_arr = self._validate_series(y)
        n = int(y_arr.shape[0])
        self._validate_backcast_length(backcast_length, n)
        state = self._build_initial_state(
            y_arr,
            mode=init,
            backcast_length=backcast_length,
            residual_params=cast("dict", self.residual_params),
        )
        return y_arr, state

    def conditional_mean(
        self,
        y: ArrayLike,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> Array:
        self._require_fitted()
        y_arr, (init_y_lags, init_eps_lags, init_var_state) = self._recursion_inputs(
            y, init, backcast_length
        )
        mu_seq, _, _, _ = self._run_recursion(
            y_arr,
            cast("Array", self.phi),
            cast("Array", self.theta),
            cast("Array", self.mu),
            cast("dict", self.var_params),
            cast("dict", self.residual_params),
            init_y_lags,
            init_eps_lags,
            init_var_state,
        )
        return mu_seq

    def conditional_variance(
        self,
        y: ArrayLike,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> Array:
        self._require_fitted()
        y_arr, (init_y_lags, init_eps_lags, init_var_state) = self._recursion_inputs(
            y, init, backcast_length
        )
        _, _, var_seq, _ = self._run_recursion(
            y_arr,
            cast("Array", self.phi),
            cast("Array", self.theta),
            cast("Array", self.mu),
            cast("dict", self.var_params),
            cast("dict", self.residual_params),
            init_y_lags,
            init_eps_lags,
            init_var_state,
        )
        return var_seq

    def residuals(
        self,
        y: ArrayLike,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> dict:
        r"""Innovations and standardised residuals from the joint fit.

        Returns ``{"residuals": ε_t, "standardised_residuals": z_t}``
        where :math:`\varepsilon_t = y_t - \mu_t` and
        :math:`z_t = \varepsilon_t / \sigma_t`.  The dict return
        shape is uniform across ARMA / GARCH / ArmaGarch so user
        code does not need per-family branching.

        Requires ``y``; the model does not retain the training
        series — pass it explicitly.
        """
        self._require_fitted()
        y_arr, (init_y_lags, init_eps_lags, init_var_state) = self._recursion_inputs(
            y, init, backcast_length
        )
        _, eps_seq, var_seq, _ = self._run_recursion(
            y_arr,
            cast("Array", self.phi),
            cast("Array", self.theta),
            cast("Array", self.mu),
            cast("dict", self.var_params),
            cast("dict", self.residual_params),
            init_y_lags,
            init_eps_lags,
            init_var_state,
        )
        sigma_seq = jnp.sqrt(jnp.maximum(var_seq, _VAR_FLOOR))
        return {
            "residuals": eps_seq,
            "standardised_residuals": eps_seq / sigma_seq,
        }

    def terminal_state_from(
        self,
        y: ArrayLike,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> ArmaGarchTerminalState:
        self._require_fitted()
        y_arr, (init_y_lags, init_eps_lags, init_var_state) = self._recursion_inputs(
            y, init, backcast_length
        )
        _, _, _, terminal = self._run_recursion(
            y_arr,
            cast("Array", self.phi),
            cast("Array", self.theta),
            cast("Array", self.mu),
            cast("dict", self.var_params),
            cast("dict", self.residual_params),
            init_y_lags,
            init_eps_lags,
            init_var_state,
        )
        return terminal

    # ------------------------------------------------------------------
    # Loglikelihood / aic / bic
    # ------------------------------------------------------------------
    def _log_likelihood_on_series(
        self,
        y: ArrayLike,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> Array:
        self._require_fitted()
        wrapper = self._wrapper()
        y_arr, (init_y_lags, init_eps_lags, init_var_state) = self._recursion_inputs(
            y, init, backcast_length
        )
        _, eps_seq, var_seq, _ = self._run_recursion(
            y_arr,
            cast("Array", self.phi),
            cast("Array", self.theta),
            cast("Array", self.mu),
            cast("dict", self.var_params),
            cast("dict", self.residual_params),
            init_y_lags,
            init_eps_lags,
            init_var_state,
        )
        sigma_seq = jnp.sqrt(jnp.maximum(var_seq, _VAR_FLOOR))
        z = eps_seq / sigma_seq
        logpdf = wrapper.logpdf(z, cast("dict", self.residual_params)) - jnp.log(
            sigma_seq
        )
        return jnp.sum(logpdf)

    def loglikelihood(
        self,
        y: ArrayLike | None = None,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> Array:
        r"""Log-likelihood of the fitted model.

        With ``y=None`` (default) returns the cached fit-time
        value ``residual_diagnostics_["loglikelihood"]``; pass
        ``y`` to recompute on a held-out series.
        """
        if y is None:
            self._require_cached_diagnostics()
            return cast("dict", self.residual_diagnostics_)["loglikelihood"]
        return self._log_likelihood_on_series(
            y,
            init=init,
            backcast_length=backcast_length,
        )

    def aic(
        self,
        y: ArrayLike | None = None,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> Array:
        r"""Akaike Information Criterion.

        Returns ``residual_diagnostics_["aic"]`` when ``y`` is
        omitted; recomputes against ``y`` otherwise.
        """
        if y is None:
            self._require_cached_diagnostics()
            return cast("dict", self.residual_diagnostics_)["aic"]
        ll = self._log_likelihood_on_series(
            y,
            init=init,
            backcast_length=backcast_length,
        )
        return 2.0 * self.n_params - 2.0 * ll

    def bic(
        self,
        y: ArrayLike | None = None,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> Array:
        r"""Bayesian Information Criterion.

        Returns ``residual_diagnostics_["bic"]`` when ``y`` is
        omitted; recomputes against ``y`` otherwise.
        """
        if y is None:
            self._require_cached_diagnostics()
            return cast("dict", self.residual_diagnostics_)["bic"]
        y_arr = self._validate_series(y)
        ll = self._log_likelihood_on_series(
            y_arr,
            init=init,
            backcast_length=backcast_length,
        )
        n_obs = jnp.asarray(int(y_arr.shape[0]), dtype=float)
        return self.n_params * jnp.log(n_obs) - 2.0 * ll

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------
    def stats(self) -> dict:
        r"""Analytic, parameter-only diagnostics for the joint composite.

        Mean side: ARMA stationarity / AR-root moduli.  Variance
        side: defers to the variance backend's ``.stats()`` (a
        temporary fitted instance is constructed for the call).
        """
        self._require_fitted()
        from copulax._src.timeseries._stationarity import (
            ar_is_stationary,
            ar_polynomial_roots,
            ma_is_invertible,
            ma_polynomial_roots,
        )

        ar_roots = ar_polynomial_roots(cast("Array", self.phi))
        ma_roots = (
            ma_polynomial_roots(cast("Array", self.theta))
            if self.q > 0
            else jnp.zeros((0,), dtype=jnp.complex64)
        )
        mean_is_stat = ar_is_stationary(cast("Array", self.phi))
        mean_is_inv = (
            ma_is_invertible(cast("Array", self.theta))
            if self.q > 0
            else jnp.asarray(True)
        )
        # Centred-form ARMA: μ IS the unconditional mean.
        unconditional_mean = self.mu

        # Build a fitted variance instance to query its stats() directly.
        var_helper_fitted = self.var_model(
            p=self.p_var,
            q=self.q_var,
            residual_dist=self.residual_dist,
            **dict(cast("dict", self.var_params)),
            residual_params=self.residual_params,
        )
        var_stats = var_helper_fitted.stats()
        return {
            "unconditional_mean": unconditional_mean,
            **{f"var_{k}": v for k, v in var_stats.items()},
            "mean_is_stationary": mean_is_stat,
            "mean_is_invertible": mean_is_inv,
            "ar_root_moduli": jnp.abs(ar_roots),
            "ma_root_moduli": jnp.abs(ma_roots),
        }

    # ------------------------------------------------------------------
    # Forecast
    # ------------------------------------------------------------------
    def forecast(
        self,
        h: int,
        *,
        method: str = "analytical",
        n_paths: int = 0,
        key: Array | None = None,
        u: ArrayLike | None = None,
        last_state: ArmaGarchTerminalState | None = None,
    ) -> dict:
        r"""``h``-step-ahead conditional moments and simulated paths.

        Note:
            If you intend to jit wrap this function, ensure that
            ``h`` and ``n_paths`` are static arguments.

        Args:
            h: Forecast horizon (number of steps ahead), ``> 0``.
            method: ``'analytical'`` (closed-form conditional moments,
                where supported) or ``'simulation'`` (Monte Carlo).
            n_paths: Number of Monte Carlo paths for
                ``method='simulation'`` when ``u`` is not supplied.
            key: JAX PRNG key for the simulated paths. If ``None``, a new random
                key is taken from the operating system on every call, so repeated
                calls return different values; pass a key to make the result
                reproducible. Inside a JAX transformation (``jax.jit``,
                ``jax.vmap``, ``jax.grad`` and the ``jax.lax`` control-flow
                functions) a key must be passed: a call with ``key=None`` raises
                ``ValueError`` there.
                The key is ignored when ``u`` is supplied.
            u: Optional pre-drawn uniform ``(0, 1)`` samples for
                ``method='simulation'``.  When provided, the uniforms
                are forwarded through the identical ppf path as
                :py:meth:`rvs` (``self.rvs(u=u, last_state=state)``),
                giving full parity between ``forecast(u=U)`` and
                ``rvs(u=U)``.  ``u`` may be 1D (a single path of shape
                ``(h,)``) or 2D (``(n_paths, h)``).  This is the entry
                point for feeding copula-drawn uniforms through the
                forecast (Phase 4 ``TimeSeriesCopula`` pipeline).
            last_state: Terminal state to forecast from.  Defaults to
                the fitted model's ``terminal_state``.

        Returns:
            dict with keys ``"mean"``, ``"variance"``, ``"paths"``.
            For ``method='simulation'`` (internal sampling or ``u``)
            ``paths`` is the ``(n_paths, h)`` / ``(h,)`` simulated level
            series and ``mean`` / ``variance`` are its per-step Monte
            Carlo moments.
        """
        self._require_fitted()
        h = int(h)
        if h <= 0:
            raise ValueError(f"forecast horizon h must be > 0; got {h}.")
        state = last_state if last_state is not None else self.terminal_state
        if state is None:
            raise ValueError(
                "No terminal state available; pass `last_state` explicitly "
                "or fit on a series first."
            )
        backend = self._var_backend

        if method == "analytical":
            if h >= 2 and not backend._ag_supports_analytical_h_step():
                raise ValueError(
                    f"{self.var_model.__name__} variance does not support "
                    f"analytical forecasts at h>=2 (closed-form moments "
                    "of the residual law are unavailable).  Use "
                    "method='simulation' instead."
                )
            # Centred-form ARMA mean rollout: ε_t replaced by 0 for
            # unobserved future.
            mu_path = []
            y_lags = state.y_lags
            eps_lags = state.eps_lags
            for _ in range(h):
                ar_term = (
                    jnp.dot(cast("Array", self.phi), y_lags - cast("Array", self.mu))
                    if self.p > 0
                    else 0.0
                )
                ma_term = (
                    jnp.dot(cast("Array", self.theta), eps_lags) if self.q > 0 else 0.0
                )
                mu_t = cast("Array", self.mu) + ar_term + ma_term
                mu_path.append(mu_t)
                if self.p > 0:
                    y_lags = jnp.concatenate([mu_t.reshape((1,)), y_lags[:-1]])
                if self.q > 0:
                    eps_lags = jnp.concatenate(
                        [jnp.zeros((1,), dtype=float), eps_lags[:-1]]
                    )
            mean = jnp.stack(mu_path)
            # Variance rollout via backend forecast step.
            var_path = []
            var_state = state.var_state
            for _ in range(h):
                var_t, var_state = backend._ag_forecast_step(
                    cast("dict", self.var_params),
                    cast("dict", self.residual_params),
                    var_state,
                )
                var_path.append(var_t)
            variance = jnp.stack(var_path)
            return {"mean": mean, "variance": variance, "paths": None}

        elif method == "simulation":
            if u is not None:
                # Forward pre-drawn uniforms through the identical ppf
                # path as rvs(u=) — full parity.  The variance recursion,
                # ppf, and state resolution are all owned by rvs; forecast
                # only reduces the resulting paths to Monte Carlo moments.
                paths = self.rvs(u=u, last_state=state)
            else:
                if n_paths <= 0:
                    raise ValueError(
                        "method='simulation' requires n_paths > 0 (or "
                        "pre-drawn uniforms via u=)."
                    )
                key = _resolve_key(key)
                paths = self.rvs(
                    size=(int(n_paths), h),
                    key=key,
                    last_state=state,
                )
            return {
                "mean": jnp.mean(paths, axis=0),
                "variance": jnp.var(paths, axis=0),
                "paths": paths,
            }

        else:
            raise ValueError(
                f"Unknown forecast method {method!r}; expected "
                "'analytical' or 'simulation'."
            )

    # ------------------------------------------------------------------
    # rvs — simulate y (level series)
    # ------------------------------------------------------------------
    def _roll_path(
        self,
        z: Array,
        state: ArmaGarchTerminalState,
    ) -> Array:
        r"""Roll a single innovation path ``z`` forward through the joint
        ARMA-GARCH recursion to produce a level-series path.

        Delegates the *mean* rollout to the hoisted top-level kernel
        :func:`copulax._src.timeseries._recursions.run_arma_garch_rvs_path`
        (HARD-07): ``self.mu`` / ``self.phi`` / ``self.theta`` and the
        variance / residual parameter dicts enter as explicit arguments
        rather than being closed over in a per-call ``step`` closure, so a
        single XLA trace serves distinct fitted instances of the same order.
        The variance step keeps delegating to the backend's
        ``_ag_rvs_step`` (passed as ``var_step_fn``) — the delegation is
        preserved, not collapsed.  Behaviour-preserving: the synthesised
        path is identical to the previous in-method closure.
        """
        backend = self._var_backend
        return run_arma_garch_rvs_path(
            z,
            cast("Array", self.mu),
            cast("Array", self.phi),
            cast("Array", self.theta),
            cast("dict", self.var_params),
            cast("dict", self.residual_params),
            backend._ag_rvs_step,
            state.y_lags,
            state.eps_lags,
            state.var_state,
            self.p,
            self.q,
        )

    def rvs(
        self,
        size: int | tuple | None = None,
        *,
        key: Array | None = None,
        u: ArrayLike | None = None,
        last_state: ArmaGarchTerminalState | None = None,
    ) -> Array:
        r"""Simulate synthetic level paths from the fitted joint model.

        See :class:`copulax._src.timeseries._base.TimeSeriesModel` for
        the full ``size`` / ``key`` / ``u`` / ``last_state`` contract.

        Note:
            If you intend to jit wrap this function, ensure that
            ``size`` is a static argument.

        Args:
            key: JAX PRNG key. If ``None``, a new random key is taken from the
                operating system on every call, so repeated calls return
                different values; pass a key to make the result reproducible.
                Inside a JAX transformation (``jax.jit``, ``jax.vmap``,
                ``jax.grad`` and the ``jax.lax`` control-flow functions) a key
                must be passed: a call with ``key=None`` raises ``ValueError``
                there.
        """
        self._require_fitted()
        wrapper = self._wrapper()
        state = last_state if last_state is not None else self.terminal_state
        if state is None:
            raise ValueError(
                "No terminal state available; pass `last_state` explicitly "
                "or fit on a series first."
            )

        if u is not None:
            u_arr = jnp.asarray(u, dtype=float)
            shape = u_arr.shape
            if u_arr.ndim == 1:
                z = wrapper.ppf(u_arr, cast("dict", self.residual_params))
                return self._roll_path(z, state)
            elif u_arr.ndim == 2:
                z = wrapper.ppf(
                    u_arr.reshape(-1), cast("dict", self.residual_params)
                ).reshape(shape)
                return jax.vmap(lambda zi: self._roll_path(zi, state))(z)
            else:
                raise ValueError(f"u must have ndim 1 or 2; got ndim={u_arr.ndim}.")

        if size is None:
            raise ValueError(
                "rvs requires either `size` or `u` to determine output shape."
            )
        if isinstance(size, int):
            shape = (size,)
        else:
            shape = tuple(int(s) for s in size)
        key = _resolve_key(key)

        if len(shape) == 1:
            h = shape[0]
            z = wrapper.rvs(
                size=(h,), shape_params=cast("dict", self.residual_params), key=key
            )
            return self._roll_path(z, state)
        elif len(shape) == 2:
            n_paths, h = shape
            keys = jax.random.split(key, n_paths)
            z_batch = jax.vmap(
                lambda k: wrapper.rvs(
                    size=(h,), shape_params=cast("dict", self.residual_params), key=k
                )
            )(keys)
            return jax.vmap(lambda z: self._roll_path(z, state))(z_batch)
        else:
            raise ValueError(f"size must be 1- or 2-dimensional; got {shape}.")

    # ------------------------------------------------------------------
    # Standard errors
    # ------------------------------------------------------------------
    def _natural_objective_closures(
        self,
        wrapper: StandardisedResidual,
        y_arr: Array,
        init_y_lags: Array,
        init_eps_lags: Array,
        init_var_state: tuple,
    ) -> tuple[Callable, Callable, list]:
        backend = self._var_backend
        var_keys = backend._ag_var_keys()
        # Schema from a canonical example params dict.
        example_var = backend._ag_cold_start(
            jnp.zeros((100,), dtype=float),  # dummy series
            "backcast",
            None,
            wrapper,
        )
        example_params = {
            "phi": jnp.zeros((self.p,), dtype=float),
            "theta": jnp.zeros((self.q,), dtype=float),
            "mu": jnp.asarray(0.0, dtype=float),
            **example_var,
            "residual": wrapper.example_shape_params(),
        }
        _, schema = params_to_flat(example_params)

        def per_obs_nll(flat: Array) -> Array:
            params = flat_to_params(flat, schema)
            phi_ = params["phi"]
            theta_ = params["theta"]
            mu_ = params["mu"]
            var_dict_ = {k: params[k] for k in var_keys}
            residual_ = params.get("residual", {}) or {}
            _, eps_seq, var_seq, _ = self._run_recursion(
                y_arr,
                phi_,
                theta_,
                mu_,
                var_dict_,
                residual_,
                init_y_lags,
                init_eps_lags,
                init_var_state,
            )
            sigma_seq = jnp.sqrt(jnp.maximum(var_seq, _VAR_FLOOR))
            z = eps_seq / sigma_seq
            logpdf = wrapper.logpdf(z, residual_) - jnp.log(sigma_seq)
            return -jnp.where(jnp.isfinite(logpdf), logpdf, 0.0)

        def nll_total(flat: Array) -> Array:
            return jnp.sum(per_obs_nll(flat))

        return nll_total, per_obs_nll, schema

    def _compute_se(
        self,
        params_dict: dict,
        wrapper: StandardisedResidual,
        y_arr: Array,
        init_y_lags: Array,
        init_eps_lags: Array,
        init_var_state: tuple,
        n_obs: int,
        cov_type: str = "robust",
    ) -> tuple[Array, Array, dict]:
        nll_total, per_obs_nll, schema = self._natural_objective_closures(
            wrapper,
            y_arr,
            init_y_lags,
            init_eps_lags,
            init_var_state,
        )
        params_flat, _ = params_to_flat(params_dict)
        cov = compute_param_cov(
            nll_total=nll_total,
            per_obs_nll=per_obs_nll,
            params_flat=params_flat,
            n_obs=n_obs,
            cov_type=cov_type,
        )
        se_flat = jnp.sqrt(jnp.maximum(jnp.diag(cov), 0.0))
        se_dict = flat_to_params(se_flat, schema)
        return cov, se_flat, se_dict

    def _compute_residual_diagnostics(
        self,
        z: Array,
        *,
        loglikelihood: ArrayLike,
        aic: ArrayLike,
        bic: ArrayLike,
    ) -> dict:
        r"""Build the canonical fit-time diagnostics bundle used by
        every cached default-arg accessor and by :meth:`summary`.

        Combines:

        * the model-fit scalars ``loglikelihood`` / ``aic`` / ``bic``;
        * the standardised-residual autocorrelation arrays
          ``acf`` / ``pacf`` at the convenience-wrapper defaults
          (``lags=20``, PACF ``method="yule_walker"``);
        * the five hypothesis-test result dicts
          (``ljung_box``, ``ljung_box_sq``, ``arch_lm``, ``adf``,
          ``kpss``).

        Dof corrections mirror the convenience-wrapper defaults:
        ``ljung_box`` on ``z`` uses ``lags - p_arma - q_arma``;
        ``ljung_box`` on ``z²`` uses ``lags - p_var - q_var``.
        """
        return {
            "loglikelihood": loglikelihood,
            "aic": aic,
            "bic": bic,
            "acf": _diag_acf(z, 20),
            "pacf": _diag_pacf(z, 20, method="yule_walker"),
            "ljung_box": _diag_ljung_box(
                z,
                10,
                dof=max(10 - self.p - self.q, 1),
            ),
            "ljung_box_sq": _diag_ljung_box(
                z * z,
                10,
                dof=max(10 - self.p_var - self.q_var, 1),
            ),
            "arch_lm": _diag_arch_lm(z, 5),
            "adf": _diag_adf(z, regression="c"),
            "kpss": _diag_kpss(z, regression="c"),
        }

    def cov_matrix(
        self,
        y: ArrayLike | None = None,
        *,
        cov_type: str = "robust",
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> Array:
        self._require_fitted()
        if y is None and cov_type == "robust":
            return cast("Array", self.cov_matrix_)
        if y is None:
            raise ValueError(
                f"cov_type={cov_type!r} requires explicit y for recomputation."
            )
        return self._recompute_se(
            y,
            init=init,
            backcast_length=backcast_length,
            cov_type=cov_type,
        )[0]

    def standard_errors(
        self,
        y: ArrayLike | None = None,
        *,
        cov_type: str = "robust",
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> dict:
        self._require_fitted()
        if y is None and cov_type == "robust":
            return cast("dict", self.standard_errors_)
        if y is None:
            raise ValueError(
                f"cov_type={cov_type!r} requires explicit y for recomputation."
            )
        return self._recompute_se(
            y,
            init=init,
            backcast_length=backcast_length,
            cov_type=cov_type,
        )[2]

    def _recompute_se(
        self,
        y: ArrayLike,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
        cov_type: str = "robust",
    ) -> tuple[Array, Array, dict]:
        wrapper = self._wrapper()
        y_arr, (init_y_lags, init_eps_lags, init_var_state) = self._recursion_inputs(
            y, init, backcast_length
        )
        n_obs = int(y_arr.shape[0])
        return self._compute_se(
            params_dict=cast("dict", self.params),
            wrapper=wrapper,
            y_arr=y_arr,
            init_y_lags=init_y_lags,
            init_eps_lags=init_eps_lags,
            init_var_state=init_var_state,
            n_obs=n_obs,
            cov_type=cov_type,
        )

    def confidence_intervals(self, alpha: float = 0.05) -> dict:
        self._require_fitted()
        if self.standard_errors_ is None or self.params is None:
            raise ValueError(
                "Confidence intervals require both `standard_errors_` "
                "and `params` to be populated."
            )
        from jax.scipy.stats import norm

        z = float(norm.ppf(1.0 - alpha / 2.0))
        cis: dict = {}
        for key, val in self.params.items():
            if isinstance(val, dict):
                cis[key] = {
                    sub: (
                        jnp.asarray(val[sub], dtype=float)
                        - z * jnp.asarray(self.standard_errors_[key][sub], dtype=float),
                        jnp.asarray(val[sub], dtype=float)
                        + z * jnp.asarray(self.standard_errors_[key][sub], dtype=float),
                    )
                    for sub in val
                }
            else:
                v = jnp.asarray(val, dtype=float)
                s = jnp.asarray(self.standard_errors_[key], dtype=float)
                cis[key] = (v - z * s, v + z * s)
        return cis

    def summary(
        self,
        y: ArrayLike | None = None,
        *,
        alpha: float = 0.05,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> str:
        r"""Render a printable parameter / diagnostics table.

        Three labelled sections (mean equation + variance equation +
        residual distribution) plus a residual-diagnostics sub-table,
        all framed by an inline-labelled dashed-separator layout.
        See :mod:`copulax._src.timeseries._summary` for the visual
        contract.

        With ``y=None`` (default) uses the cached ``standard_errors_``
        / ``residual_diagnostics_`` populated at fit time.  Pass
        ``y`` to recompute SEs and diagnostics against an alternate
        series.
        """
        self._require_fitted()

        if y is None:
            # Mirror ARMABase.summary()/GARCHBase.summary(): the cached
            # ``y=None`` render needs BOTH the SE bundle and the
            # diagnostics bundle.  Guard here so a fitted-but-cacheless
            # instance raises an informative ValueError instead of a bare
            # ``TypeError: 'NoneType' object is not subscriptable`` on the
            # first ``standard_errors_`` / ``residual_diagnostics_``
            # subscript (WR-04).
            if self.standard_errors_ is None or self.residual_diagnostics_ is None:
                raise ValueError(
                    f"summary() for model {self.name!r} requires cached "
                    "`standard_errors_` and `residual_diagnostics_`.  "
                    "Refit the model, load a checkpoint that includes "
                    "these fields, or pass a series `y` to recompute them."
                )
            se = self.standard_errors_
            ll = float(self.residual_diagnostics_["loglikelihood"])
            aic_v = float(self.residual_diagnostics_["aic"])
            bic_v = float(self.residual_diagnostics_["bic"])
            diagnostics = self.residual_diagnostics_
        else:
            _, _, se = self._recompute_se(
                y,
                init=init,
                backcast_length=backcast_length,
            )
            ll = float(
                self.loglikelihood(y, init=init, backcast_length=backcast_length)
            )
            aic_v = float(self.aic(y, init=init, backcast_length=backcast_length))
            bic_v = float(self.bic(y, init=init, backcast_length=backcast_length))
            z = self._standardised_residuals(y, init, backcast_length)
            diagnostics = self._compute_residual_diagnostics(
                z,
                loglikelihood=ll,
                aic=aic_v,
                bic=bic_v,
            )

        backend = self._var_backend
        var_keys = backend._ag_var_keys()
        rd = cast("Univariate", self.residual_dist)

        mean_section = ParamSection(
            label=f"Mean equation — ARMA({self.p}, {self.q})",
            rows=iter_param_rows(
                {k: cast("dict", self.params)[k] for k in ("phi", "theta", "mu")},
                {k: se[k] for k in ("phi", "theta", "mu")},
                vector_keys=("phi", "theta"),
            ),
        )
        var_section = ParamSection(
            label=(
                f"Variance equation — {self.var_model.__name__}"
                f"({self.p_var}, {self.q_var})"
            ),
            rows=iter_param_rows(
                {k: cast("dict", self.params)[k] for k in var_keys},
                {k: se[k] for k in var_keys},
                vector_keys=(
                    "alpha",
                    "beta",
                    "gamma",
                    "alpha_pos",
                    "alpha_neg",
                ),
            ),
        )
        res_section = residual_section(
            cast("dict", self.params)["residual"],
            se["residual"],
            dist_name=display_residual_name(rd.name),
        )
        header = (
            f"ArmaGarch({self.p},{self.q}) × "
            f"{self.var_model.__name__}({self.p_var},{self.q_var}) — "
            f"{display_residual_name(rd.name)} residuals"
        )
        return format_summary(
            header=header,
            param_sections=[mean_section, var_section, res_section],
            diagnostic_rows=build_diagnostic_rows(diagnostics),
            loglikelihood=ll,
            aic=aic_v,
            bic=bic_v,
            n_train=int(cast("int", self.n_train_)),
            alpha=alpha,
            convergence=self._render_convergence_line(),
        )

    # ------------------------------------------------------------------
    # Diagnostics — on the joint composite's standardised residuals
    # ------------------------------------------------------------------
    def _standardised_residuals(
        self,
        y: ArrayLike,
        init: str,
        backcast_length: int | None,
    ) -> Array:
        return self.residuals(
            y,
            init=init,
            backcast_length=backcast_length,
        )["standardised_residuals"]

    def acf(
        self,
        y: ArrayLike | None = None,
        lags: int = 20,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> Array:
        r"""Sample ACF of the joint composite's standardised residuals.

        With ``y=None`` (default) AND ``lags`` at its default,
        returns the cached value from
        ``residual_diagnostics_["acf"]`` populated at fit time.
        Pass ``y`` to recompute against an alternate series;
        non-default ``lags`` requires ``y`` explicitly.
        """
        if y is None:
            self._require_fitted()
            if lags == 20 and self.residual_diagnostics_ is not None:
                return self.residual_diagnostics_["acf"]
            raise ValueError(
                "y is required when overriding the default kwargs of "
                "acf() — only the default-arg result is cached."
            )
        return _diag_acf(
            self._standardised_residuals(y, init, backcast_length),
            lags,
        )

    def pacf(
        self,
        y: ArrayLike | None = None,
        lags: int = 20,
        method: str = "yule_walker",
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> Array:
        r"""Sample PACF of the joint composite's standardised residuals.

        With ``y=None`` (default) AND ``lags`` / ``method`` at
        their defaults, returns the cached value from
        ``residual_diagnostics_["pacf"]`` populated at fit time.
        Pass ``y`` to recompute against an alternate series;
        non-default kwargs require ``y`` explicitly.
        """
        if y is None:
            self._require_fitted()
            if (
                lags == 20
                and method == "yule_walker"
                and self.residual_diagnostics_ is not None
            ):
                return self.residual_diagnostics_["pacf"]
            raise ValueError(
                "y is required when overriding the default kwargs of "
                "pacf() — only the default-arg result is cached."
            )
        return _diag_pacf(
            self._standardised_residuals(y, init, backcast_length),
            lags,
            method=method,
        )

    def ljung_box(
        self,
        y: ArrayLike | None = None,
        lags: int = 10,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
        on: str = "residuals",
        dof_correction: bool = True,
    ) -> dict:
        r"""Ljung-Box Q-test on standardised residuals (mean-stage check)
        or squared standardised residuals (variance-stage check).

        ``on="residuals"`` with ``dof_correction=True`` adjusts the
        :math:`\chi^2` reference to :math:`\chi^2(lags - p_{ARMA}
        - q_{ARMA})` to account for the fitted ARMA parameters.
        ``on="squared_residuals"`` adjusts to
        :math:`\chi^2(lags - p_{var} - q_{var})` for the variance
        parameters.

        With ``y=None`` and every other kwarg at its default, returns
        the cached value from ``residual_diagnostics_``.

        Returns the standardised result dict from
        :func:`copulax.timeseries.ljung_box` —
        ``{"statistic", "p_value", "used_lag", "n_obs", "dof"}``.
        """
        if on not in ("residuals", "squared_residuals"):
            raise ValueError(
                f"on must be 'residuals' or 'squared_residuals'; got {on!r}."
            )
        if y is None:
            self._require_fitted()
            if (
                lags == 10
                and dof_correction is True
                and self.residual_diagnostics_ is not None
            ):
                key = "ljung_box" if on == "residuals" else "ljung_box_sq"
                return self.residual_diagnostics_[key]
            raise ValueError(
                "y is required when overriding the default kwargs of "
                "ljung_box() — only the default-arg result is cached."
            )
        z = self._standardised_residuals(y, init, backcast_length)
        series = z if on == "residuals" else z * z
        if dof_correction:
            if on == "residuals":
                dof = lags - self.p - self.q
            else:
                dof = lags - self.p_var - self.q_var
        else:
            dof = lags
        return _diag_ljung_box(series, lags, dof=dof)

    def arch_lm(
        self,
        y: ArrayLike | None = None,
        lags: int = 5,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> dict:
        r"""Engle's ARCH-LM test on the standardised residuals of the
        joint ARMA-GARCH fit.

        With ``y=None`` and ``lags=5``, returns the cached value from
        ``residual_diagnostics_["arch_lm"]``.

        Returns the standardised result dict from
        :func:`copulax.timeseries.arch_lm` —
        ``{"statistic", "p_value", "used_lag", "n_obs", "dof"}``.
        """
        if y is None:
            self._require_fitted()
            if lags == 5 and self.residual_diagnostics_ is not None:
                return self.residual_diagnostics_["arch_lm"]
            raise ValueError(
                "y is required when overriding the default kwargs of "
                "arch_lm() — only the default-arg result is cached."
            )
        return _diag_arch_lm(
            self._standardised_residuals(y, init, backcast_length),
            lags,
        )

    def adf_residuals(
        self,
        y: ArrayLike | None = None,
        *,
        regression: str = "c",
        lags: int | None = None,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> dict:
        r"""Augmented Dickey-Fuller test on the joint composite's
        standardised residuals.

        Cached default-arg behaviour mirrors :meth:`ljung_box`.
        """
        if y is None:
            self._require_fitted()
            if (
                regression == "c"
                and lags is None
                and self.residual_diagnostics_ is not None
            ):
                return self.residual_diagnostics_["adf"]
            raise ValueError(
                "y is required when overriding the default kwargs of "
                "adf_residuals() — only the default-arg result is cached."
            )
        z = self._standardised_residuals(y, init, backcast_length)
        return _diag_adf(z, regression=regression, lags=lags)

    def kpss_residuals(
        self,
        y: ArrayLike | None = None,
        *,
        regression: str = "c",
        lags: int | None = None,
        lags_choice: str = "short",
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> dict:
        r"""KPSS stationarity test on the joint composite's
        standardised residuals.

        Cached default-arg behaviour mirrors :meth:`ljung_box`.
        """
        if y is None:
            self._require_fitted()
            if (
                regression == "c"
                and lags is None
                and lags_choice == "short"
                and self.residual_diagnostics_ is not None
            ):
                return self.residual_diagnostics_["kpss"]
            raise ValueError(
                "y is required when overriding the default kwargs of "
                "kpss_residuals() — only the default-arg result is cached."
            )
        z = self._standardised_residuals(y, init, backcast_length)
        return _diag_kpss(
            z,
            regression=regression,
            lags=lags,
            lags_choice=lags_choice,
        )

    def plot_acf(
        self,
        y: ArrayLike | None = None,
        lags: int = 20,
        alpha: float = 0.05,
        ax: Axes | None = None,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> Axes:
        r"""ACF stem plot for the joint composite's standardised
        residuals.

        With ``y=None`` (default) AND ``lags`` at its default,
        renders from the cached ``residual_diagnostics_["acf"]``
        array.  Pass ``y`` to recompute against an alternate
        series; non-default ``lags`` requires ``y`` explicitly.
        """
        from copulax._src.timeseries._diagnostics import (
            plot_acf as _plot_acf,
            plot_acf_from_corr as _plot_acf_from_corr,
        )

        if y is None:
            self._require_fitted()
            if lags == 20 and self.residual_diagnostics_ is not None:
                return _plot_acf_from_corr(
                    self.residual_diagnostics_["acf"],
                    n_obs=int(cast("int", self.n_train_)),
                    alpha=alpha,
                    ax=ax,
                )
            raise ValueError(
                "y is required when overriding the default kwargs of "
                "plot_acf() — only the default-arg result is cached."
            )
        return _plot_acf(
            self._standardised_residuals(y, init, backcast_length),
            lags=lags,
            alpha=alpha,
            ax=ax,
        )

    def plot_pacf(
        self,
        y: ArrayLike | None = None,
        lags: int = 20,
        method: str = "yule_walker",
        alpha: float = 0.05,
        ax: Axes | None = None,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> Axes:
        r"""PACF stem plot for the joint composite's standardised
        residuals.

        With ``y=None`` (default) AND ``lags`` / ``method`` at
        their defaults, renders from the cached
        ``residual_diagnostics_["pacf"]`` array.  Pass ``y`` to
        recompute against an alternate series; non-default kwargs
        require ``y`` explicitly.
        """
        from copulax._src.timeseries._diagnostics import (
            plot_pacf as _plot_pacf,
            plot_pacf_from_corr as _plot_pacf_from_corr,
        )

        if y is None:
            self._require_fitted()
            if (
                lags == 20
                and method == "yule_walker"
                and self.residual_diagnostics_ is not None
            ):
                return _plot_pacf_from_corr(
                    self.residual_diagnostics_["pacf"],
                    n_obs=int(cast("int", self.n_train_)),
                    alpha=alpha,
                    ax=ax,
                )
            raise ValueError(
                "y is required when overriding the default kwargs of "
                "plot_pacf() — only the default-arg result is cached."
            )
        return _plot_pacf(
            self._standardised_residuals(y, init, backcast_length),
            lags=lags,
            method=method,
            alpha=alpha,
            ax=ax,
        )

    # ------------------------------------------------------------------
    # Model-fit plots — composite (mean overlay + variance bands)
    # ------------------------------------------------------------------
    def plot_timeseries(
        self,
        y: ArrayLike,
        h: int = 0,
        m: int = 5,
        show_rolling: bool = True,
        alpha: tuple = (0.05, 0.95),
        axes: Any = None,
    ) -> tuple:
        r"""Two-panel time-series chart: top = ``y`` with conditional-
        mean overlay (and optional ``h``-step extension); bottom =
        ``ε_t`` with VaR bands.  Returns ``(ax_mean, ax_vol)``."""
        from copulax._src.timeseries._plotting import plot_timeseries_joint

        return plot_timeseries_joint(
            self,
            y,
            h=h,
            m=m,
            show_rolling=show_rolling,
            alpha=alpha,
            axes=axes,
        )

    def plot_scatter(
        self,
        y: ArrayLike,
        m: int = 5,
        axes: Any = None,
    ) -> tuple:
        r"""Three-panel diagnostic: actual-vs-forecast scatter,
        :math:`\sigma_t` scatter, and Q-Q plot of standardised
        residuals.  Returns ``(ax_mean, ax_vol, ax_qq)``."""
        from copulax._src.timeseries._plotting import plot_scatter_joint

        return plot_scatter_joint(self, y, m=m, axes=axes)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------
    def _serialise_static(self) -> dict:
        return {
            "mean_order": list(self.mean_order),
            "var_order": list(self.var_order),
            "var_model_class": self.var_model.__name__,
            "residual_dist_class": type(self.residual_dist).__name__,
        }

    @classmethod
    def _deserialise(
        cls,
        metadata: dict,
        arrays: dict,
        residual_dist: Univariate,
        name: str | None = None,
    ) -> ArmaGarch:
        r"""Reconstruct an ArmaGarch fitted instance from saved state.

        The saved ``params`` dict has variance-keys flattened to the
        top level (matching the canonical ``params`` schema users
        read), so we re-nest them into ``var_params`` here using the
        backend's ``_ag_var_keys`` to know which keys belong to the
        variance section.
        """
        from copulax._src.timeseries._se import flat_to_params

        # Look up the variance class from its name.
        var_model_name = metadata["var_model_class"]
        var_class_table = _variance_class_table()
        if var_model_name not in var_class_table:
            raise ValueError(
                f"Unknown variance class {var_model_name!r}.  Update "
                "`_variance_class_table` in arma_garch.py."
            )
        var_model_class = var_class_table[var_model_name]

        kwargs: dict = {
            "mean_order": tuple(metadata["mean_order"]),
            "var_order": tuple(metadata["var_order"]),
            "var_model": var_model_class,
            "residual_dist": residual_dist,
        }
        if name is not None:
            kwargs["name"] = name

        if "params_schema" in metadata:
            schema = [(k, tuple(s)) for k, s in metadata["params_schema"]]
            params = flat_to_params(arrays["params_flat"], schema)
            kwargs["phi"] = params.get("phi")
            kwargs["theta"] = params.get("theta")
            kwargs["mu"] = params.get("mu")
            if "residual" in params:
                kwargs["residual_params"] = params["residual"]
                # Promote template → fitted instance so the
                # round-tripped ``residual_dist.params`` matches the
                # original joint fit.
                from copulax._src.timeseries._residuals._standardise import (
                    StandardisedResidual,
                )

                kwargs["residual_dist"] = StandardisedResidual(
                    residual_dist,
                ).to_distribution(
                    params["residual"],
                    name=f"{residual_dist.name}-stdresid",
                )
            # Re-nest variance keys via the backend's var_keys.
            unfitted = var_model_class(
                p=metadata["var_order"][0],
                q=metadata["var_order"][1],
                residual_dist=residual_dist,
            )
            var_keys = unfitted._ag_var_keys()
            kwargs["var_params"] = {k: params[k] for k in var_keys if k in params}

        if "ts_n_leaves" in metadata:
            n_leaves = int(metadata["ts_n_leaves"])
            leaves = [arrays[f"ts_{i}"] for i in range(n_leaves)]
            # ArmaGarchTerminalState fields: y_lags, eps_lags, var_state.
            # First two are arrays, var_state is a tuple of arrays.
            y_lags = leaves[0]
            eps_lags = leaves[1]
            var_state = tuple(leaves[2:])
            kwargs["terminal_state"] = ArmaGarchTerminalState(
                y_lags=y_lags,
                eps_lags=eps_lags,
                var_state=var_state,
            )

        if "diag_n_train_" in arrays:
            kwargs["n_train_"] = arrays["diag_n_train_"]

        if "cov_matrix_" in arrays:
            kwargs["cov_matrix_"] = arrays["cov_matrix_"]
        if "se_flat" in arrays and "se_schema" in metadata:
            se_schema = [(k, tuple(s)) for k, s in metadata["se_schema"]]
            kwargs["standard_errors_"] = flat_to_params(
                arrays["se_flat"],
                se_schema,
            )

        from copulax._src.timeseries._base import (
            _deserialise_residual_diagnostics,
        )

        diagnostics = _deserialise_residual_diagnostics(arrays, metadata)
        if diagnostics is not None:
            kwargs["residual_diagnostics_"] = diagnostics

        return cls(**kwargs)


def _variance_class_table() -> dict[str, type]:
    r"""Resolve the supported variance-class names to classes.

    Used at deserialisation time to map a saved ``var_model_class``
    string back to the actual class.
    """
    from copulax._src.timeseries._variance.egarch import EGARCH
    from copulax._src.timeseries._variance.gjr_garch import GJR_GARCH
    from copulax._src.timeseries._variance.igarch import IGARCH
    from copulax._src.timeseries._variance.qgarch import QGARCH
    from copulax._src.timeseries._variance.tgarch import TGARCH

    return {
        "GARCH": GARCH,
        "IGARCH": IGARCH,
        "GJR_GARCH": GJR_GARCH,
        "EGARCH": EGARCH,
        "TGARCH": TGARCH,
        "QGARCH": QGARCH,
    }
