"""Shared scaffolding for GARCH-family conditional-variance models.

The :class:`GARCHBase` class implements the full variance-model
contract on a vanilla σ²-form GARCH(p, q) recursion (Bollerslev 1986).
Concrete singletons in :mod:`.garch`, :mod:`.igarch`, :mod:`.gjr_garch`,
etc. inherit from this base and override the per-family pieces:

* :meth:`_pack_x0` / :meth:`_unpack_raw` — the bound-enforcing
  reparameterisation.  The vanilla GARCH layout in this base is
  ``[raw_omega, raw_persistence, raw_weights, raw_residual_shape]``;
  IGARCH drops ``raw_persistence`` (pinned to 1), GJR adds the
  asymmetric-weights chunk plus the residual-law-dependent
  :math:`\\kappa = \\mathbb{E}[z^2 \\mathbf{1}\\{z<0\\}]` rescale.
* :meth:`_run_recursion` — wraps the family-specific kernel from
  :mod:`copulax._src.timeseries._recursions` and returns the per-step
  conditional variance plus a typed terminal carry.

The base provides:

* :meth:`fit` — Adam-driven negative-log-likelihood minimisation
  through :func:`copulax._src.optimize.projected_gradient`, JIT-
  compatible end-to-end.
* :meth:`conditional_variance`, :meth:`conditional_mean`,
  :meth:`residuals`, :meth:`standardised_residuals` — pure
  functions of ``(params, eps)`` reusing the same kernel as the
  fit.
* :meth:`stats` — analytic, parameter-only quantities:
  unconditional variance :math:`\\omega / (1 - \\sum \\alpha_i -
  \\sum \\beta_j)`, persistence, half-life :math:`\\log 1/2 / \\log
  \\text{persistence}`, stationarity flag.
* :meth:`forecast` — h-step analytical and simulation forecasts.
  The analytical path rolls the σ²-recursion forward replacing
  unknown future :math:`\\varepsilon^2` with their conditional
  expectation (which is the σ² from the same loop), so the
  forecast is exact under the GARCH specification.
* :meth:`rvs` — simulate paths from the fitted model with the
  full ``size`` / ``key`` / ``u`` / ``last_state`` contract used by
  the rest of the subpackage.
* :meth:`loglikelihood`, :meth:`aic`, :meth:`bic` — scalar
  diagnostics with the (``y=None`` → stored value, otherwise
  recompute) dispatch the rest of the family uses.

The variance-stage standard-error machinery (observed information,
Pagan-Newey two-stage sandwich) lives in a forthcoming ``_se.py``;
this base exposes the fit/forecast/residual surface only.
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
from copulax._src.timeseries._base import TerminalState, VarianceModel
from copulax._src.timeseries._diagnostics import (
    acf as _diag_acf,
    arch_lm as _diag_arch_lm,
    ljung_box as _diag_ljung_box,
    pacf as _diag_pacf,
)
from copulax._src.timeseries._init import (
    garch_pre_sample_state,
    garch_presample_warmup,
    init_garch_params,
)
from copulax._src.timeseries._recursions import run_garch, run_garch_rvs_path
from copulax._src.timeseries._residuals._standardise import StandardisedResidual
from copulax._src.timeseries._se import (
    compute_param_cov,
    flat_to_params,
    params_to_flat,
)
from copulax._src.timeseries._stationarity import (
    garch_simplex,
    garch_unsimplex,
    positive_to_raw,
    raw_to_positive,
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
from copulax._src.typing import Scalar

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    # matplotlib enters through the plotting helpers' own deferred
    # imports; annotating the axes arguments must not pull it forward.
    from matplotlib.axes import Axes

_VAR_FLOOR: float = 1e-12
_SIGMA_FLOOR: float = 1e-6

#: Cold-start init modes available to the HARD-04 multi-start candidate
#: set.  Each seeds a different basin of the multi-optima GARCH likelihood
#: surface.  A single-start fit (the default, ``n_starts=1``) uses only the
#: caller's chosen mode; a multi-start fit (``n_starts>1``) draws additional
#: candidates from the remaining modes in this order and returns the best
#: finite-likelihood candidate (dossier section 6).
_COLD_START_MODES: tuple = ("analytical", "backcast", "sample")


def _ordered_cold_start_modes(chosen: str) -> tuple:
    r"""Cold-start init modes in candidate-priority order for ``chosen``.

    The multi-start candidate priority ranks the caller's chosen init mode
    first (it is the seed a single-start fit would use), then the remaining
    modes in their :data:`_COLD_START_MODES` order.  Truncating this tuple
    to ``n_starts`` therefore always keeps the chosen mode and adds the
    next-priority modes only when more starts are requested.
    """
    rest = tuple(m for m in _COLD_START_MODES if m != chosen)
    return (chosen, *rest)


###############################################################################
# Per-family terminal state for σ²-form recursions
###############################################################################
class GARCHTerminalState(TerminalState):
    r"""Constant-size carry for σ²-form GARCH ``forecast(h)``.

    Stores the last ``p`` squared residuals and the last ``q``
    conditional variances — exactly what :func:`run_garch` consumes
    as initial state.  ``O(max(p, q))`` in size; serialises trivially.
    """

    eps_sq_lags: Array
    var_lags: Array


###############################################################################
# GARCHBase
###############################################################################
class GARCHBase(VarianceModel):
    r"""Vanilla GARCH(p, q) conditional-variance model (Bollerslev 1986).

    Recursion:

    .. math::

        \sigma^2_t = \omega
                   + \sum_{i=1}^p \alpha_i\, \varepsilon^2_{t-i}
                   + \sum_{j=1}^q \beta_j\, \sigma^2_{t-j},
        \qquad
        \omega > 0,\quad \alpha_i \ge 0,\quad \beta_j \ge 0,
        \quad \sum \alpha_i + \sum \beta_j < 1.

    Innovations follow the chosen standardised residual law
    :math:`z_t \sim f_z\,(\text{mean}=0, \mathrm{var}=1)` with
    :math:`\varepsilon_t = \sigma_t z_t`.  The likelihood is

    .. math::

        \ell = \sum_t \bigl[\log f_z(z_t) - \log \sigma_t \bigr],
        \qquad z_t = \varepsilon_t / \sigma_t.

    Concrete subclasses (``GARCH``, ``IGARCH``, ...) inherit this
    base and override only the reparameterisation-pack/unpack and
    (where the recursion shape differs) the kernel call.
    """

    # ---- static configuration -------------------------------------------
    p: int = eqx.field(static=True)
    q: int = eqx.field(static=True)

    # ---- residual distribution (traced PyTree) -------------------------
    # Pre-fit: user template singleton; post-fit: the fitted
    # standardised (mean=0, var=1) residual distribution — see
    # the analogous field in ``ARMABase`` for the full contract.
    residual_dist: Univariate | None = None

    # ---- traced fitted parameters ---------------------------------------
    omega: Array | None = None
    alpha: Array | None = None
    beta: Array | None = None
    residual_params: dict | None = None

    # ---- per-fit terminal carry + sample size --------------------------
    terminal_state: TerminalState | None = None
    n_train_: int | None = None

    # ---- post-fit standard errors (observed-Hessian / "classic") -------
    cov_matrix_: Array | None = None
    standard_errors_: dict | None = None

    # ---- post-fit residual diagnostics (cached default-arg results) ----
    # Single canonical bundle of every fit-time scalar / array / test
    # result on the standardised training residuals.  Schema:
    #
    # * ``"loglikelihood"``, ``"aic"``, ``"bic"`` — model-fit scalars.
    # * ``"acf"``, ``"pacf"`` — shape ``(21,)`` autocorrelation arrays
    #   at the default ``lags=20`` (PACF uses ``method="yule_walker"``).
    # * ``"ljung_box"``, ``"ljung_box_sq"``, ``"arch_lm"``, ``"adf"``,
    #   ``"kpss"`` — standardised hypothesis-test result dicts.
    #
    # ``eps=None`` defaults across :meth:`loglikelihood`, :meth:`aic`,
    # :meth:`bic`, :meth:`acf`, :meth:`pacf`, :meth:`ljung_box`,
    # :meth:`arch_lm`, :meth:`adf_residuals`, :meth:`kpss_residuals`,
    # :meth:`plot_acf`, :meth:`plot_pacf` all read from this dict.
    residual_diagnostics_: dict | None = None

    # ---- convergence-status leaves (D-09, plain-named per HARD-06) ------
    # JIT-safe array leaves populated at fit time from the solver result.
    # Plain-named (NO trailing underscore) to mark them as the stable
    # convergence-status schema, distinct from the mutating fitted-only
    # leaves above.  ``best_candidate`` / ``n_finite_candidates`` are
    # single-start placeholders this plan; Plan 10 fills them with real
    # multi-start aggregates.
    converged: Array | None = None
    grad_norm: Array | None = None
    n_iterations: Array | None = None
    nan_encountered: Array | None = None
    n_finite_candidates: Array | None = None
    best_candidate: Array | None = None

    _supported_methods: ClassVar[frozenset] = frozenset(
        {"analytical", "backcast", "sample", "warm"}
    )

    def __init__(
        self,
        name: str = "GARCH",
        *,
        p: int = 0,
        q: int = 0,
        residual_dist: Univariate | None = None,
        omega: Scalar | None = None,
        alpha: ArrayLike | None = None,
        beta: ArrayLike | None = None,
        residual_params: dict | None = None,
        terminal_state: TerminalState | None = None,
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
        super().__init__(name=name)
        self.p = int(p)
        self.q = int(q)
        if residual_dist is None:
            from copulax._src.univariate.normal import normal as _normal

            residual_dist = _normal
        self.residual_dist = residual_dist
        self.omega = (
            jnp.asarray(omega, dtype=float).reshape(()) if omega is not None else None
        )
        self.alpha = (
            jnp.asarray(alpha, dtype=float).reshape(-1) if alpha is not None else None
        )
        self.beta = (
            jnp.asarray(beta, dtype=float).reshape(-1) if beta is not None else None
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
    # params property
    # ------------------------------------------------------------------
    @property
    def _stored_params(self) -> dict | None:
        """Canonical parameter dict, or ``None`` for an unfitted instance.

        Schema:

        ``{
            "omega":     (),
            "alpha":     (p,),
            "beta":      (q,),
            "residual":  {<shape-only dict>},
        }``
        """
        if (
            self.omega is None
            or self.alpha is None
            or self.beta is None
            or self.residual_params is None
        ):
            return None
        return {
            "omega": self.omega,
            "alpha": self.alpha,
            "beta": self.beta,
            "residual": dict(self.residual_params),
        }

    @property
    def n_params(self) -> int:
        r"""Number of free fitted parameters in the model."""
        wrapper = StandardisedResidual(cast("Univariate", self.residual_dist))
        return 1 + self.p + self.q + wrapper.n_shape_params

    def _wrapper(self) -> StandardisedResidual:
        return StandardisedResidual(cast("Univariate", self.residual_dist))

    # ------------------------------------------------------------------
    # ArmaGarch backend interface
    # ------------------------------------------------------------------
    # Each GARCH-family variant exposes a uniform interface used by the
    # ``ArmaGarch`` joint composite to run its variance section without
    # duplicating recursion / reparameterisation code.  Default
    # implementations here cover vanilla GARCH(p, q); subclasses
    # override for variants whose pack/unpack/recursion shape differs.

    def _ag_var_keys(self) -> tuple:
        r"""Names of the variance natural-parameter keys.

        Vanilla GARCH and IGARCH both have ``("omega", "alpha", "beta")``.
        """
        return ("omega", "alpha", "beta")

    def _ag_n_raw(self, wrapper: StandardisedResidual) -> int:
        r"""Number of entries the variance section of the joint
        unconstrained vector occupies."""
        # raw_omega + raw_persistence + raw_weights(p+q)
        return 1 + 1 + self.p + self.q

    def _ag_pack_x0(
        self,
        var_params: dict,
        wrapper: StandardisedResidual,
        residual_params: dict,
    ) -> Array:
        r"""Pack the variance natural params (no residual) into the
        flat raw section for the joint optimiser-state vector.
        """
        omega = jnp.asarray(var_params["omega"], dtype=float).reshape(())
        alpha = jnp.asarray(var_params["alpha"], dtype=float).reshape(-1)
        beta = jnp.asarray(var_params["beta"], dtype=float).reshape(-1)
        raw_omega = positive_to_raw(jnp.maximum(omega, _SIGMA_FLOOR))
        raw_persistence, raw_weights = garch_unsimplex(alpha, beta)
        return jnp.concatenate(
            [raw_omega.reshape((1,)), raw_persistence.reshape((1,)), raw_weights]
        )

    def _ag_unpack_raw(
        self,
        raw_section: Array,
        wrapper: StandardisedResidual,
        residual_params: dict,
    ) -> dict:
        r"""Inverse of :meth:`_ag_pack_x0` — natural variance params dict."""
        idx = 0
        raw_omega = raw_section[idx]
        idx += 1
        raw_persistence = raw_section[idx]
        idx += 1
        raw_weights = raw_section[idx : idx + self.p + self.q]
        omega = raw_to_positive(raw_omega)
        alpha, beta = garch_simplex(raw_persistence, raw_weights, p=self.p)
        return {"omega": omega, "alpha": alpha, "beta": beta}

    def _ag_initial_state(
        self,
        eps_proxy: Array,
        mode: str,
        backcast_length: int | None,
        residual_params: dict,
    ) -> tuple:
        r"""Pre-sample state for the variance recursion in the joint fit.

        Returns the family-specific carry tuple consumed by
        :meth:`_ag_run_recursion`.
        """
        return garch_pre_sample_state(
            eps_proxy,
            p=self.p,
            q=self.q,
            mode=mode,
            backcast_length=backcast_length,
        )

    def _ag_run_recursion(
        self,
        eps_seq: Array,
        var_params: dict,
        residual_params: dict,
        init_state: tuple,
    ) -> tuple[Array, tuple]:
        r"""Run the variance recursion on ``eps_seq``.

        Returns ``(var_seq, terminal_tuple)`` — both downstream of the
        ARMA innovation series in the joint composite.
        """
        omega = var_params["omega"]
        alpha = var_params["alpha"]
        beta = var_params["beta"]
        eps_sq_lags, var_lags = init_state
        var_seq, terminal = run_garch(
            eps=eps_seq,
            omega=omega,
            alpha=alpha,
            beta=beta,
            init_eps_sq_lags=eps_sq_lags,
            init_var_lags=var_lags,
        )
        return var_seq, terminal

    def _ag_cold_start(
        self,
        eps_proxy: Array,
        mode: str,
        backcast_length: int | None,
        wrapper: StandardisedResidual,
    ) -> dict:
        r"""Cold-start variance natural-params dict (no residual)."""
        seed = init_garch_params(
            eps_proxy,
            p=self.p,
            q=self.q,
            mode=mode,
            backcast_length=backcast_length,
        )
        return {
            "omega": seed["omega"],
            "alpha": seed["alpha"],
            "beta": seed["beta"],
        }

    def _ag_forecast_step(
        self,
        var_params: dict,
        residual_params: dict,
        terminal_state: tuple,
    ) -> tuple[Array, tuple]:
        r"""One analytical forecast step.

        Substitutes :math:`\mathbb{E}[\varepsilon^2_\tau] =
        \mathbb{E}[\sigma^2_\tau]` for unobserved future shocks —
        the textbook GARCH analytical-forecast trick.

        Returns ``(var_next, new_terminal_state)``.
        """
        omega = var_params["omega"]
        alpha = var_params["alpha"]
        beta = var_params["beta"]
        eps_sq_lags, var_lags = terminal_state
        ar_term = jnp.dot(alpha, eps_sq_lags) if self.p > 0 else 0.0
        ma_term = jnp.dot(beta, var_lags) if self.q > 0 else 0.0
        var_next = jnp.maximum(omega + ar_term + ma_term, _VAR_FLOOR)
        new_eps_sq_lags = (
            jnp.concatenate([var_next.reshape((1,)), eps_sq_lags[:-1]])
            if self.p > 0
            else eps_sq_lags
        )
        new_var_lags = (
            jnp.concatenate([var_next.reshape((1,)), var_lags[:-1]])
            if self.q > 0
            else var_lags
        )
        return var_next, (new_eps_sq_lags, new_var_lags)

    def _ag_rvs_step(
        self,
        var_params: dict,
        residual_params: dict,
        terminal_state: tuple,
        z_t: Array,
    ) -> tuple[Array, Array, tuple]:
        r"""One simulation step given a standardised innovation ``z_t``.

        Computes :math:`\sigma^2_t` from the carry, draws
        :math:`\varepsilon_t = \sigma_t z_t`, and advances the carry.
        ``var_t`` is structurally independent of ``z_t`` (only the
        state advance consumes it), which the joint composite relies
        on for a single-pass scan.

        Returns ``(var_t, eps_t, new_terminal_state)``.
        """
        omega = var_params["omega"]
        alpha = var_params["alpha"]
        beta = var_params["beta"]
        eps_sq_lags, var_lags = terminal_state
        ar_term = jnp.dot(alpha, eps_sq_lags) if self.p > 0 else 0.0
        ma_term = jnp.dot(beta, var_lags) if self.q > 0 else 0.0
        var_t = jnp.maximum(omega + ar_term + ma_term, _VAR_FLOOR)
        sigma_t = jnp.sqrt(var_t)
        eps_t = sigma_t * z_t
        new_eps_sq_lags = (
            jnp.concatenate([(eps_t * eps_t).reshape((1,)), eps_sq_lags[:-1]])
            if self.p > 0
            else eps_sq_lags
        )
        new_var_lags = (
            jnp.concatenate([var_t.reshape((1,)), var_lags[:-1]])
            if self.q > 0
            else var_lags
        )
        return var_t, eps_t, (new_eps_sq_lags, new_var_lags)

    @staticmethod
    def _ag_supports_analytical_h_step() -> bool:
        r"""Whether the variant supports analytical h-step forecasts.

        ``True`` for σ²-form variants whose recursion is closed under
        the ``E[ε²]=σ²`` substitution (vanilla GARCH, IGARCH, GJR,
        QGARCH).  ``False`` for log-/σ-form variants where the
        substitution requires moments of ``z`` that lack closed form
        under non-Normal residuals (EGARCH, TGARCH).
        """
        return True

    def _ag_var_terminal_state_class(self) -> type:
        r"""TerminalState subclass appropriate for this variance variant.

        Used by the joint composite when reconstructing a typed
        terminal-state field from a flat carry tuple.
        """
        return GARCHTerminalState

    # ------------------------------------------------------------------
    # Reparameterisation pack / unpack
    # ------------------------------------------------------------------
    def _pack_x0(
        self,
        params_dict: dict,
        wrapper: StandardisedResidual,
    ) -> Array:
        r"""Pack a constrained ``params_dict`` into the unconstrained
        flat optimiser-state vector.

        Layout: ``[raw_omega (1,), raw_persistence (1,),
        raw_weights (p+q,), raw_residual_shape (n_shape_params,)]``.
        """
        omega = jnp.asarray(params_dict["omega"], dtype=float).reshape(())
        alpha = jnp.asarray(params_dict["alpha"], dtype=float).reshape(-1)
        beta = jnp.asarray(params_dict["beta"], dtype=float).reshape(-1)
        residual = params_dict.get("residual", {}) or {}

        raw_omega = positive_to_raw(jnp.maximum(omega, _SIGMA_FLOOR))
        raw_persistence, raw_weights = garch_unsimplex(alpha, beta)
        raw_residual = wrapper.shape_params_to_array(residual)
        return jnp.concatenate(
            [
                raw_omega.reshape((1,)),
                raw_persistence.reshape((1,)),
                raw_weights,
                raw_residual,
            ]
        )

    def _unpack_raw(
        self,
        raw: Array,
        wrapper: StandardisedResidual,
    ) -> tuple[Array, Array, Array, dict]:
        r"""Inverse of :meth:`_pack_x0`.

        Returns ``(omega, alpha, beta, residual_shape_dict)`` — every
        component already in its constrained / feasible form.
        """
        idx = 0
        raw_omega = raw[idx]
        idx += 1
        raw_persistence = raw[idx]
        idx += 1
        raw_weights = raw[idx : idx + self.p + self.q]
        idx += self.p + self.q
        raw_residual = raw[idx : idx + wrapper.n_shape_params]

        omega = raw_to_positive(raw_omega)
        alpha, beta = garch_simplex(raw_persistence, raw_weights, p=self.p)
        residual = wrapper.shape_params_from_array(raw_residual)
        return omega, alpha, beta, residual

    # ------------------------------------------------------------------
    # Recursion call — overridden by variants whose kernel differs
    # ------------------------------------------------------------------
    def _run_recursion(
        self,
        eps: Array,
        omega: Array,
        alpha: Array,
        beta: Array,
        init_eps_sq_lags: Array,
        init_var_lags: Array,
        n_warmup: int = 0,
        warmup_var: ArrayLike = 0.0,
    ) -> tuple[Array, GARCHTerminalState]:
        """Run the σ²-recursion and wrap the terminal carry.

        ``n_warmup`` / ``warmup_var`` default to the no-op (0) so every
        existing caller is unaffected; the ``"squared"`` pre-sample mode
        supplies ``max(p, q)`` / ``mean(eps^2)`` to fix the leading
        conditional variances (rugarch ``rec.init`` convention).
        """
        var_seq, terminal = run_garch(
            eps=eps,
            omega=omega,
            alpha=alpha,
            beta=beta,
            init_eps_sq_lags=init_eps_sq_lags,
            init_var_lags=init_var_lags,
            n_warmup=n_warmup,
            warmup_var=warmup_var,
        )
        terminal_state = GARCHTerminalState(
            eps_sq_lags=terminal[0],
            var_lags=terminal[1],
        )
        return var_seq, terminal_state

    # ------------------------------------------------------------------
    # Fit objective
    # ------------------------------------------------------------------
    def _make_objective(
        self,
        wrapper: StandardisedResidual,
    ) -> Callable[[Array, Array, Array, Array], Array]:
        r"""Build a closure over the residual wrapper that
        :func:`projected_gradient` JIT-compiles cleanly.

        Returns:
            Callable ``(raw, eps, init_eps_sq_lags, init_var_lags) ->
            scalar`` — negative mean log-likelihood under the GARCH +
            standardised-residual specification:

            .. math::

                \\ell(\\theta; \\varepsilon)
                    = \\sum_t \\bigl[
                        \\log f_z(\\varepsilon_t / \\sigma_t)
                        - \\log \\sigma_t
                      \\bigr],
                \\quad
                \\sigma_t = \\sqrt{\\sigma^2_t}.

            Non-finite contributions are masked to a large penalty
            (matches ``Univariate._mle_objective``).
        """

        def objective(
            raw: Array,
            eps: Array,
            init_eps_sq_lags: Array,
            init_var_lags: Array,
        ) -> Array:
            omega, alpha, beta, residual_shape = self._unpack_raw(raw, wrapper)
            var_seq, _ = self._run_recursion(
                eps,
                omega,
                alpha,
                beta,
                init_eps_sq_lags,
                init_var_lags,
            )
            sigma_seq = jnp.sqrt(jnp.maximum(var_seq, _VAR_FLOOR))
            z = eps / sigma_seq
            logpdf = wrapper.logpdf(z, residual_shape) - jnp.log(sigma_seq)
            finite = jnp.isfinite(logpdf)
            safe_logpdf = jnp.where(finite, logpdf, 0.0)
            invalid_penalty = 1e6 * (~finite).mean()
            return -safe_logpdf.mean() + invalid_penalty

        return objective

    # ------------------------------------------------------------------
    # Natural-parameter NLL closures + SE machinery
    # ------------------------------------------------------------------
    def _natural_objective_closures(
        self,
        wrapper: StandardisedResidual,
        params_dict: dict,
        eps_arr: Array,
        init_state: tuple,
    ) -> tuple[
        Callable[[Array], Array],
        Callable[[Array], Array],
        list[tuple[str, tuple[int, ...]]],
    ]:
        r"""Per-observation / sum negative-log-likelihood closures over
        the **flat natural-parameter vector** at the constrained MLE.

        Drives the observed-Hessian SE pipeline.  Variants whose NLL
        structure deviates from vanilla GARCH (e.g. :class:`GARCH_M`,
        which adds a variance-in-mean term) override this method.
        Variants whose only difference is the variance recursion
        (:class:`GJR_GARCH`, :class:`EGARCH`, :class:`TGARCH`,
        :class:`QGARCH`, :class:`IGARCH`) inherit it unchanged — the
        recursion dispatches via :meth:`_ag_run_recursion`.

        Args:
            wrapper: Standardised-residual wrapper.
            params_dict: Constrained-natural-params dict at the MLE.
            eps_arr: shape ``(n,)`` — input innovation series.
            init_state: Pre-sample carry tuple matching whatever
                shape the variant's recursion expects (computed at
                fit time and passed through).

        Returns:
            ``(nll_total, per_obs_nll, schema)``.
        """
        _, schema = params_to_flat(params_dict)
        var_keys = self._ag_var_keys()

        def per_obs_nll(flat: Array) -> Array:
            params = flat_to_params(flat, schema)
            residual_ = params.get("residual", {}) or {}
            var_dict = {k: params[k] for k in var_keys if k in params}
            var_seq, _ = self._ag_run_recursion(
                eps_seq=eps_arr,
                var_params=var_dict,
                residual_params=residual_,
                init_state=init_state,
            )
            sigma_seq = jnp.sqrt(jnp.maximum(var_seq, _VAR_FLOOR))
            z = eps_arr / sigma_seq
            logpdf = wrapper.logpdf(z, residual_) - jnp.log(sigma_seq)
            return -jnp.where(jnp.isfinite(logpdf), logpdf, 0.0)

        def nll_total(flat: Array) -> Array:
            return jnp.sum(per_obs_nll(flat))

        return nll_total, per_obs_nll, schema

    def _compute_se(
        self,
        params_dict: dict,
        wrapper: StandardisedResidual,
        eps_arr: Array,
        init_state: tuple,
        n_obs: int,
    ) -> tuple[Array, Array, dict]:
        r"""Observed-Hessian asymptotic covariance + standard errors.

        Uses ``cov_type="classic"`` — inverse observed Hessian, no
        Bollerslev-Wooldridge sandwich.  Standalone variance fits
        assume the residual law is correctly specified; the QMLE
        sandwich is unnecessary for this case (if you need it, fit
        via :class:`copulax.timeseries.ArmaGarch` whose default is
        the robust sandwich).
        """
        nll_total, per_obs_nll, schema = self._natural_objective_closures(
            wrapper,
            params_dict,
            eps_arr,
            init_state,
        )
        params_flat, _ = params_to_flat(params_dict)
        cov = compute_param_cov(
            nll_total=nll_total,
            per_obs_nll=per_obs_nll,
            params_flat=params_flat,
            n_obs=n_obs,
            cov_type="classic",
        )
        se_flat = jnp.sqrt(jnp.maximum(jnp.diag(cov), 0.0))
        se_dict = flat_to_params(se_flat, schema)
        return cov, se_flat, se_dict

    def _post_fit_se_and_diagnostics(
        self,
        params_dict: dict,
        wrapper: StandardisedResidual,
        eps_arr: Array,
        init_state: tuple,
        z_train: Array,
        *,
        loglikelihood: Array,
        aic: Array,
        bic: Array,
    ) -> tuple[Array, dict, dict]:
        r"""Helper used by every variant's ``fit()`` to compute the
        post-fit SE / CI / diagnostics state in one call.

        Returns ``(cov_matrix, std_err_dict, residual_diagnostics_dict)``
        — feed these directly into the fitted-instance constructor.
        The diagnostics bundle includes the fit-time
        ``loglikelihood`` / ``aic`` / ``bic`` scalars passed in by
        the caller alongside the autocorrelation arrays and the
        five hypothesis-test result dicts.
        """
        cov, _, se_dict = self._compute_se(
            params_dict=params_dict,
            wrapper=wrapper,
            eps_arr=eps_arr,
            init_state=init_state,
            n_obs=int(eps_arr.shape[0]),
        )
        diagnostics = self._compute_residual_diagnostics(
            z_train,
            loglikelihood=loglikelihood,
            aic=aic,
            bic=bic,
        )
        return cov, se_dict, diagnostics

    def _build_fitted_instance(
        self,
        params_dict: dict,
        *,
        wrapper: StandardisedResidual,
        terminal_state: TerminalState,
        n_train: int,
        cov_matrix: Array,
        standard_errors: dict,
        residual_diagnostics: dict,
        name: str | None,
        status: dict | None = None,
    ) -> GARCHBase:
        r"""Construct the fitted instance returned by ``fit()``.

        Single source of truth for the fitted-model construction tail
        shared by :meth:`GARCHBase.fit` and every variant ``fit``
        override (GJR / EGARCH / TGARCH / QGARCH / GARCH-M).  Promotes
        the unfitted residual template to the fitted standardised
        (mean = 0, var = 1) distribution via
        :meth:`StandardisedResidual.to_distribution`, so that
        ``fit.residual_dist`` is always a parameterised instance
        supporting ``.cdf`` / ``.ppf`` / ``.sample`` post-fit, then
        threads every model parameter in ``params_dict`` into the
        subclass constructor.

        Args:
            params_dict: Canonical fitted parameter dict — the same
                dict fed to :meth:`_post_fit_se_and_diagnostics`.
                Contains the variant's model-parameter keys (matching
                its ``__init__`` keyword names, e.g. ``alpha_pos`` /
                ``alpha_neg`` for TGARCH, ``mu`` / ``lambda_m`` for
                GARCH-M) plus the ``"residual"`` shape-parameter
                sub-dict.
            wrapper: The fit's :class:`StandardisedResidual` wrapper
                around the pre-fit residual template.
            terminal_state: Variant terminal-state carry from the
                final recursion pass.
            n_train: Training-series length.
            cov_matrix: Asymptotic covariance from :meth:`_compute_se`.
            standard_errors: SE dict mirroring the params schema.
            residual_diagnostics: Diagnostics bundle from
                :meth:`_compute_residual_diagnostics`.
            name: User-supplied name, or ``None`` for the canonical
                ``Fitted{Class}({p},{q})-{residual}`` auto-name.
            status: Convergence-status leaf dict from
                :meth:`_compute_convergence_status`, or ``None`` (all
                status leaves left unset — used by variant refit paths
                that do not thread status).

        Returns:
            A fitted instance of ``type(self)``.

        Note:
            Distinct from :meth:`TimeSeriesModel._fitted_instance`
            (the serialisation-oriented reconstructor): this helper
            performs the residual-template promotion and maps the
            ``"residual"`` key to the ``residual_params=`` constructor
            kwarg.
        """
        residual = params_dict["residual"]
        model_kwargs = {k: v for k, v in params_dict.items() if k != "residual"}
        rd = cast("Univariate", self.residual_dist)
        fitted_residual_dist = wrapper.to_distribution(
            residual,
            name=f"{rd.name}-stdresid",
        )
        cls = type(self)
        if name is None:
            name = f"Fitted{cls.__name__}({self.p},{self.q})-{rd.name}"
        status = status or {}
        return cls(
            name=name,
            p=self.p,
            q=self.q,
            residual_dist=fitted_residual_dist,
            residual_params=residual,
            terminal_state=terminal_state,
            n_train_=n_train,
            cov_matrix_=cov_matrix,
            standard_errors_=standard_errors,
            residual_diagnostics_=residual_diagnostics,
            converged=status.get("converged"),
            grad_norm=status.get("grad_norm"),
            n_iterations=status.get("n_iterations"),
            nan_encountered=status.get("nan_encountered"),
            n_finite_candidates=status.get("n_finite_candidates"),
            best_candidate=status.get("best_candidate"),
            **model_kwargs,
        )

    def _recompute_se(
        self,
        eps: ArrayLike,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> tuple[Array, Array, dict]:
        r"""Recompute SEs against an alternate ``eps`` series.

        Used by :meth:`standard_errors` / :meth:`cov_matrix` when an
        explicit series is supplied.
        """
        wrapper = self._wrapper()
        eps_arr = self._validate_series(eps)
        n_obs = int(eps_arr.shape[0])
        init_state = self._ag_initial_state(
            eps_proxy=eps_arr,
            mode=("sample" if init == "sample" else "backcast"),
            backcast_length=backcast_length,
            residual_params=self.residual_params or {},
        )
        return self._compute_se(
            params_dict=cast("dict", self.params),
            wrapper=wrapper,
            eps_arr=eps_arr,
            init_state=init_state,
            n_obs=n_obs,
        )

    # ------------------------------------------------------------------
    # Residual-diagnostic caching
    # ------------------------------------------------------------------
    def _compute_residual_diagnostics(
        self,
        z: Array,
        *,
        loglikelihood: Array,
        aic: Array,
        bic: Array,
    ) -> dict:
        r"""Build the canonical fit-time diagnostics bundle used by
        every cached default-arg accessor and by ``summary()``.

        Combines:

        * the model-fit scalars ``loglikelihood`` / ``aic`` / ``bic``;
        * the standardised-residual autocorrelation arrays
          ``acf`` / ``pacf`` at the convenience-wrapper defaults
          (``lags=20``, PACF ``method="yule_walker"``);
        * the five hypothesis-test result dicts on the standardised
          residuals: ``ljung_box`` / ``ljung_box_sq`` / ``arch_lm``
          / ``adf`` / ``kpss``.

        The dof correction on the squared-residual Ljung-Box matches
        the convenience wrapper's default (``lags - p - q``, floored
        at 1) since the fitted GARCH parameters bias the χ² reference
        for ``z²`` autocorrelation (Box-Jenkins-Reinsel §8.2.2).
        Plain Ljung-Box on ``z`` keeps ``dof=lags`` because the
        variance recursion does not induce serial autocorrelation in
        ``z`` itself under correct specification.
        """
        return {
            "loglikelihood": loglikelihood,
            "aic": aic,
            "bic": bic,
            "acf": _diag_acf(z, 20),
            "pacf": _diag_pacf(z, 20, method="yule_walker"),
            "ljung_box": _diag_ljung_box(z, 10),
            "ljung_box_sq": _diag_ljung_box(
                z * z,
                10,
                dof=max(10 - self.p - self.q, 1),
            ),
            "arch_lm": _diag_arch_lm(z, 5),
            "adf": _diag_adf(z, regression="c"),
            "kpss": _diag_kpss(z, regression="c"),
        }

    # ------------------------------------------------------------------
    # Cold-start parameter dict
    # ------------------------------------------------------------------
    def _build_cold_start(
        self,
        eps: Array,
        wrapper: StandardisedResidual,
        init: str,
        backcast_length: int | None,
    ) -> dict:
        r"""Cold-start parameter dict for the chosen ``init`` mode.

        For all three non-warm modes we lean on
        :func:`init_garch_params` for ``(omega, alpha, beta)`` and
        seed the residual half from the wrapper's
        :meth:`example_shape_params` (a moment-feasible default).
        """
        garch_seed = init_garch_params(
            eps,
            p=self.p,
            q=self.q,
            mode=init,
            backcast_length=backcast_length,
        )
        return {
            "omega": garch_seed["omega"],
            "alpha": garch_seed["alpha"],
            "beta": garch_seed["beta"],
            "residual": wrapper.example_shape_params(),
        }

    def _cold_start_x0_batch(
        self,
        eps: Array,
        wrapper: StandardisedResidual,
        backcast_length: int | None,
        init: str,
        n_starts: int,
        pack: Callable[[dict, StandardisedResidual], Array] | None = None,
    ) -> list:
        r"""Candidate start vectors for the fit, in priority order.

        Assembles one packed ``x0`` per cold-start init mode, truncated to
        ``n_starts`` and ordered so the caller's chosen ``init`` mode comes
        first (see :func:`_ordered_cold_start_modes`).

        With ``n_starts == 1`` (the default) this returns only the chosen
        mode's seed — a single-start fit.  With ``n_starts > 1`` the next
        candidate modes (each seeding a different basin of the multi-optima
        GARCH surface) are appended, capped at the number of available modes
        (3); the multi-start fit runs them all and keeps the best finite
        candidate (dossier section 6).

        Args:
            eps: The mean-corrected series the seeds are built from.
            wrapper: The standardised-residual wrapper supplying the
                residual-distribution shape-parameter block.
            backcast_length: Window for the EWMA backcast under
                ``init="backcast"``.  ``None`` uses the full series.
            init: The caller's chosen cold-start mode; it always heads the
                candidate order.
            n_starts: Number of candidates to assemble.
            pack: Parameter-vector packer to use.  ``None`` selects the
                σ²-form :meth:`_pack_x0`; the asymmetric and in-mean
                variants each carry a different raw layout and pass their
                own packer.  ``_build_cold_start`` is already a per-variant
                override, so the seed dicts need no such parameter.
        """
        packer = self._pack_x0 if pack is None else pack
        modes = _ordered_cold_start_modes(init)[:n_starts]
        return [
            packer(
                self._build_cold_start(
                    eps,
                    wrapper,
                    init=mode,
                    backcast_length=backcast_length,
                ),
                wrapper,
            )
            for mode in modes
        ]

    # ------------------------------------------------------------------
    # Public fit
    # ------------------------------------------------------------------
    def fit(
        self,
        eps: ArrayLike,
        *,
        init: str = "analytical",
        init_params: dict | None = None,
        n_starts: int = 1,
        backcast_length: int | None = None,
        maxiter: int = 200,
        lr: float = 0.05,
        name: str | None = None,
    ) -> GARCHBase:
        r"""Fit the GARCH(p, q) model to a mean-corrected innovation series.

        Orders ``(p, q)`` and the residual distribution are set at
        construction time — see :meth:`__init__`.  ``fit`` itself is
        data-only.

        Args:
            eps: shape ``(n,)`` — mean-corrected innovation series.
                Pass returns directly if you trust the data is
                already mean-zero, or pre-subtract the sample mean /
                the residuals from a fitted ARMA mean model.  For
                proper joint estimation use the forthcoming
                ``ArmaGarch`` composite.
            init: One of ``"analytical"`` (industry α=0.05, β=0.9
                prior, default), ``"backcast"``, ``"sample"``, or
                ``"warm"``.
            init_params: Warm-start parameter dict; required when
                ``init="warm"``.
            n_starts: Number of optimiser starts.  The default ``1`` fits
                from the single ``init`` seed.  Values ``> 1`` run a
                multi-start fit that additionally seeds from the other
                cold-start init modes and returns the best finite-likelihood
                result; the count is capped at the number of available
                candidates.  Ignored when ``init="warm"`` (a warm start is
                always a single explicit-parameter start).
            backcast_length: Window for the EWMA backcast under
                ``init="backcast"``.  ``None`` uses the full series.
            maxiter: Adam iterations.
            lr: Adam learning rate.
            name: Optional custom name for the fitted instance.

        Returns:
            A fitted instance with ``params``, ``terminal_state``,
            ``n_train_``, ``cov_matrix_`` / ``standard_errors_``,
            and the consolidated ``residual_diagnostics_`` bundle
            (which holds ``loglikelihood`` / ``aic`` / ``bic`` /
            ``acf`` / ``pacf`` plus the five hypothesis-test
            result dicts) populated.
        """
        self._check_method(init)
        n_starts = self._validate_n_starts(n_starts)
        wrapper = StandardisedResidual(cast("Univariate", self.residual_dist))
        eps_arr = self._validate_series(eps)
        n = int(eps_arr.shape[0])
        self._validate_backcast_length(backcast_length, n)

        # Assemble the candidate start set.  For a cold start the candidates
        # are the chosen init-mode seed plus (only when n_starts>1) the
        # next-priority init modes; ``init="warm"`` is a single
        # explicit-parameter start.  n_starts==1 (the default) => one start.
        if init == "warm":
            if init_params is None:
                raise ValueError(
                    "init='warm' requires init_params (a parameter dict "
                    "matching the schema returned by `model.params`)."
                )
            cold = dict(init_params)
            for key in ("omega", "alpha", "beta", "residual"):
                if key not in cold:
                    raise KeyError(
                        f"Warm-start init_params missing required key {key!r}."
                    )
            starts = [self._pack_x0(cold, wrapper)]
        else:
            starts = self._cold_start_x0_batch(
                eps_arr,
                wrapper,
                backcast_length=backcast_length,
                init=init,
                n_starts=n_starts,
            )

        # Recursion's pre-sample state — shared across every candidate so
        # they are all scored on the identical likelihood surface (the
        # backcast pre-sample; the ``"sample"`` param seed is still a
        # candidate start, just evaluated on the same pre-sample state).
        init_eps_sq_lags, init_var_lags = garch_pre_sample_state(
            eps_arr,
            p=self.p,
            q=self.q,
            mode="backcast",
            backcast_length=backcast_length,
        )

        objective = self._make_objective(wrapper)
        obj_kwargs = {
            "eps": eps_arr,
            "init_eps_sq_lags": init_eps_sq_lags,
            "init_var_lags": init_var_lags,
        }
        # HARD-04: vmap the candidate starts through the best-iterate
        # projected_gradient and keep the finite-likelihood argmax.
        res, candidate_stats = self._multi_start_fit(
            objective,
            starts,
            obj_kwargs,
            lr=lr,
            maxiter=maxiter,
        )
        x_opt = res["x"]
        omega, alpha, beta, residual = self._unpack_raw(x_opt, wrapper)

        # D-09: pack the convergence-status leaves from the solver result
        # (grad norm at the returned best iterate + nan_encountered flag +
        # the real multi-start candidate aggregates).
        status = self._compute_convergence_status(
            res,
            objective,
            x_opt,
            (eps_arr, init_eps_sq_lags, init_var_lags),
            maxiter,
            candidate_stats=candidate_stats,
        )
        # D-10: fire the convergence / data-scale warnings host-side.
        self._deliver_fit_warnings(status, jnp.var(eps_arr))

        # Final pass at the optimum for terminal state.
        var_seq, terminal = self._run_recursion(
            eps=eps_arr,
            omega=omega,
            alpha=alpha,
            beta=beta,
            init_eps_sq_lags=init_eps_sq_lags,
            init_var_lags=init_var_lags,
        )
        # Standardised training-window residuals for the cached
        # diagnostic suite + observed-Hessian SEs at the MLE.
        sigma_train = jnp.sqrt(jnp.maximum(var_seq, _VAR_FLOOR))
        z_train = eps_arr / sigma_train

        # WR-05: report the RAW NaN-propagating log-likelihood sum at the
        # fitted params, not the penalised optimiser objective (which
        # floors non-finite contributions and would report -2e9-scale for a
        # degenerate fit).  A degenerate fit now reports NaN — the honest
        # signal that keeps AIC/BIC from looking plausible-but-wrong.
        loglike = self._raw_ll_sum(
            wrapper,
            z_train,
            jnp.log(sigma_train),
            residual,
        )
        # AIC/BIC free-parameter count k.  Routed through the
        # ``n_params`` property so each variant contributes its own free
        # count: vanilla GARCH is 1 + p + q + n_shape (the base property),
        # while a constrained variant overrides it.  IGARCH pins
        # sum(alpha) + sum(beta) = 1, removing one degree of freedom, so
        # IGARCH.n_params returns 1 + (p + q - 1) + n_shape; using the
        # property here makes the cached fit-time AIC/BIC agree with the
        # recompute path aic(eps)/bic(eps) (which already use
        # self.n_params) instead of overcounting IGARCH by exactly 2.0
        # (AIC) / log(n) (BIC).  The formula itself is unchanged; only the
        # source of k moved from a hardcoded expression to the property.
        n_params_total = self.n_params
        aic = 2.0 * n_params_total - 2.0 * loglike
        bic = n_params_total * jnp.log(jnp.asarray(n, dtype=float)) - 2.0 * loglike

        params_dict = {
            "omega": omega,
            "alpha": alpha,
            "beta": beta,
            "residual": residual,
        }
        cov, se_dict, diagnostics = self._post_fit_se_and_diagnostics(
            params_dict=params_dict,
            wrapper=wrapper,
            eps_arr=eps_arr,
            init_state=(init_eps_sq_lags, init_var_lags),
            z_train=z_train,
            loglikelihood=loglike,
            aic=aic,
            bic=bic,
        )

        return self._build_fitted_instance(
            params_dict,
            wrapper=wrapper,
            terminal_state=terminal,
            n_train=n,
            cov_matrix=cov,
            standard_errors=se_dict,
            residual_diagnostics=diagnostics,
            name=name,
            status=status,
        )

    # ------------------------------------------------------------------
    # Conditional moments / residuals
    # ------------------------------------------------------------------
    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise ValueError(
                f"Model {self.name!r} is not fitted; call `.fit(eps)` first."
            )

    def _recursion_inputs(
        self,
        eps: ArrayLike,
        init: str,
        backcast_length: int | None,
    ) -> tuple[Array, Array, Array, int, Array]:
        eps_arr = self._validate_series(eps)
        n = int(eps_arr.shape[0])
        self._validate_backcast_length(backcast_length, n)
        init_eps_sq_lags, init_var_lags = garch_pre_sample_state(
            eps_arr,
            p=self.p,
            q=self.q,
            mode=init,
            backcast_length=backcast_length,
        )
        n_warmup, warmup_var = garch_presample_warmup(
            eps_arr,
            p=self.p,
            q=self.q,
            mode=init,
        )
        return eps_arr, init_eps_sq_lags, init_var_lags, n_warmup, warmup_var

    def conditional_variance(
        self,
        eps: ArrayLike,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> Array:
        r"""One-step-ahead conditional variance trajectory ``σ²_t``."""
        self._require_fitted()
        eps_arr, init_eps_sq_lags, init_var_lags, n_warmup, warmup_var = (
            self._recursion_inputs(eps, init, backcast_length)
        )
        var_seq, _ = self._run_recursion(
            eps_arr,
            cast("Array", self.omega),
            cast("Array", self.alpha),
            cast("Array", self.beta),
            init_eps_sq_lags=init_eps_sq_lags,
            init_var_lags=init_var_lags,
            n_warmup=n_warmup,
            warmup_var=warmup_var,
        )
        return var_seq

    def conditional_mean(self, eps: ArrayLike) -> Array:
        r"""Zero — variance models do not parameterise the mean.

        Returned as a length-``n`` array of zeros (rather than a
        scalar) so callers composing mean and variance trajectories
        do not need to broadcast manually.
        """
        eps_arr = self._validate_series(eps)
        return jnp.zeros_like(eps_arr)

    def residuals(
        self,
        eps: ArrayLike,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> dict:
        r"""Mean-corrected innovations and standardised residuals.

        Returns ``{"residuals": ε_t, "standardised_residuals": z_t}``
        where :math:`z_t = \varepsilon_t / \sigma_t`.  Variance
        models are fit on a mean-corrected series, so
        ``"residuals"`` here is the input ``eps`` (returned for
        symmetry with ARMA / ArmaGarch which compute innovations
        from a raw level series).

        The dict return shape is uniform across ARMA / GARCH /
        ArmaGarch so user code does not need per-family branching.

        Requires ``eps``; the model does not retain the training
        series — pass it explicitly.
        """
        self._require_fitted()
        eps_arr, init_eps_sq_lags, init_var_lags, n_warmup, warmup_var = (
            self._recursion_inputs(eps, init, backcast_length)
        )
        var_seq, _ = self._run_recursion(
            eps_arr,
            cast("Array", self.omega),
            cast("Array", self.alpha),
            cast("Array", self.beta),
            init_eps_sq_lags=init_eps_sq_lags,
            init_var_lags=init_var_lags,
            n_warmup=n_warmup,
            warmup_var=warmup_var,
        )
        sigma_seq = jnp.sqrt(jnp.maximum(var_seq, _VAR_FLOOR))
        return {
            "residuals": eps_arr,
            "standardised_residuals": eps_arr / sigma_seq,
        }

    def standardised_residuals(
        self,
        eps: ArrayLike,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> Array:
        r"""Just the ``z_t = ε_t / σ_t`` half of :meth:`residuals`."""
        return self.residuals(
            eps,
            init=init,
            backcast_length=backcast_length,
        )["standardised_residuals"]

    def terminal_state_from(
        self,
        eps: ArrayLike,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> TerminalState:
        r"""Build a terminal state from a (possibly new) series — used
        to roll :meth:`forecast` from a window other than the one
        the model was fit on."""
        self._require_fitted()
        eps_arr, init_eps_sq_lags, init_var_lags, n_warmup, warmup_var = (
            self._recursion_inputs(eps, init, backcast_length)
        )
        _, terminal = self._run_recursion(
            eps_arr,
            cast("Array", self.omega),
            cast("Array", self.alpha),
            cast("Array", self.beta),
            init_eps_sq_lags=init_eps_sq_lags,
            init_var_lags=init_var_lags,
            n_warmup=n_warmup,
            warmup_var=warmup_var,
        )
        return terminal

    # ------------------------------------------------------------------
    # Forecast + sampling
    # ------------------------------------------------------------------
    def _analytical_forecast(
        self,
        h: int,
        state: TerminalState,
    ) -> Array:
        r"""Analytical h-step variance forecast.

        At step :math:`\\tau \\in \\{t+1, \\ldots, t+h\\}` future
        :math:`\\varepsilon^2_{\\tau-i}` for :math:`\\tau - i > t` is
        unobserved; we substitute :math:`\\mathbb{E}[\\varepsilon^2_{
        \\tau-i}] = \\mathbb{E}[\\sigma^2_{\\tau-i}]` (the same
        forecast value in the loop), giving the closed-form
        recursion that converges geometrically to the unconditional
        variance.

        Returns:
            shape ``(h,)`` array of ``E[σ²_{t+τ}]``.
        """
        var_path = []
        eps_sq_lags = cast("GARCHTerminalState", state).eps_sq_lags  # (p,)
        var_lags = cast("GARCHTerminalState", state).var_lags  # (q,)
        for _ in range(h):
            ar_term = (
                jnp.dot(cast("Array", self.alpha), eps_sq_lags) if self.p > 0 else 0.0
            )
            ma_term = jnp.dot(cast("Array", self.beta), var_lags) if self.q > 0 else 0.0
            var_t = cast("Array", self.omega) + ar_term + ma_term
            var_t = jnp.maximum(var_t, _VAR_FLOOR)
            var_path.append(var_t)
            # Substitute E[eps²] = E[σ²] for unknown future steps.
            if self.p > 0:
                eps_sq_lags = jnp.concatenate([var_t.reshape((1,)), eps_sq_lags[:-1]])
            if self.q > 0:
                var_lags = jnp.concatenate([var_t.reshape((1,)), var_lags[:-1]])
        return jnp.stack(var_path)

    def forecast(
        self,
        h: int,
        *,
        method: str = "analytical",
        n_paths: int = 0,
        key: Array | None = None,
        u: ArrayLike | None = None,
        last_state: TerminalState | None = None,
    ) -> dict:
        r"""``h``-step-ahead conditional moments.

        See :class:`copulax._src.timeseries._base.TimeSeriesModel.forecast`
        for the contract.  ``mean`` is identically zero for a pure
        variance model; the ``variance`` trajectory is the analytic
        h-step σ² forecast (or its Monte Carlo estimate under
        ``method='simulation'``).

        Note:
            If you intend to jit wrap this function, ensure that
            ``h`` and ``n_paths`` are static arguments.

        Args:
            h: Forecast horizon (number of steps ahead), ``> 0``.
            method: ``'analytical'`` or ``'simulation'``.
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
                ``rvs(u=U)``.  ``u`` may be 1D (``(h,)``) or 2D
                (``(n_paths, h)``).
            last_state: Terminal state to forecast from.  Defaults to
                the fitted model's ``terminal_state``.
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
        mean = jnp.zeros((h,), dtype=float)

        if method == "analytical":
            variance = self._analytical_forecast(h, state)
            return {"mean": mean, "variance": variance, "paths": None}

        elif method == "simulation":
            if u is not None:
                # Forward pre-drawn uniforms through the identical ppf
                # path as rvs(u=) — full parity.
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
            mc_mean = jnp.mean(paths, axis=0)
            mc_var = jnp.var(paths, axis=0)
            return {"mean": mc_mean, "variance": mc_var, "paths": paths}

        else:
            raise ValueError(
                f"Unknown forecast method {method!r}; expected "
                "'analytical' or 'simulation'."
            )

    def rvs(
        self,
        size: int | tuple | None = None,
        *,
        key: Array | None = None,
        u: ArrayLike | None = None,
        last_state: TerminalState | None = None,
    ) -> Array:
        r"""Simulate synthetic ``ε_t`` paths from the fitted model.

        Returns the innovation series (not a level series — variance
        models do not parameterise the mean).  Use the joint
        ``arma_garch`` composite when level paths are needed.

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

    def _roll_path(self, z: Array, state: TerminalState) -> Array:
        r"""Roll a single path of standardised innovations through the
        σ²-recursion to produce ``ε_t = σ_t z_t``.

        Delegates to the hoisted top-level kernel
        :func:`copulax._src.timeseries._recursions.run_garch_rvs_path`
        (HARD-07): passing ``self.omega`` / ``self.alpha`` / ``self.beta``
        as explicit arguments — rather than closing over them in a per-call
        ``step`` closure — keeps a single XLA trace across distinct fitted
        instances of the same order.  Behaviour-preserving: the synthesised
        path is identical to the previous in-method closure.
        """
        return run_garch_rvs_path(
            z,
            cast("Array", self.omega),
            cast("Array", self.alpha),
            cast("Array", self.beta),
            cast("GARCHTerminalState", state).eps_sq_lags,
            cast("GARCHTerminalState", state).var_lags,
            self.p,
            self.q,
        )

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------
    def stats(self) -> dict:
        r"""Analytic, parameter-only diagnostics.

        Returns:
            ``{
                "unconditional_variance":  ω / (1 - persistence),
                "persistence":             Σα + Σβ,
                "half_life":               log(0.5) / log(persistence),
                "is_stationary":           persistence < 1,
            }``
        """
        self._require_fitted()
        persistence = jnp.sum(cast("Array", self.alpha)) + jnp.sum(
            cast("Array", self.beta)
        )
        is_stat = persistence < 1.0
        denom = jnp.where(persistence < 1.0, 1.0 - persistence, _VAR_FLOOR)
        unconditional_variance = jnp.where(
            is_stat, cast("Array", self.omega) / denom, jnp.inf
        )
        # Half-life: number of steps for an σ²-shock to decay to half
        # its size under the AR(1)-on-σ² approximation.
        log_pers = jnp.log(jnp.maximum(persistence, _VAR_FLOOR))
        half_life = jnp.where(
            jnp.logical_and(is_stat, persistence > 0.0),
            jnp.log(0.5) / log_pers,
            jnp.inf,
        )
        return {
            "unconditional_variance": unconditional_variance,
            "persistence": persistence,
            "half_life": half_life,
            "is_stationary": is_stat,
        }

    # ------------------------------------------------------------------
    # Loglikelihood / AIC / BIC
    # ------------------------------------------------------------------
    def _log_likelihood_on_series(
        self,
        eps: ArrayLike,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> Array:
        self._require_fitted()
        wrapper = self._wrapper()
        eps_arr, init_eps_sq_lags, init_var_lags, n_warmup, warmup_var = (
            self._recursion_inputs(eps, init, backcast_length)
        )
        var_seq, _ = self._run_recursion(
            eps_arr,
            cast("Array", self.omega),
            cast("Array", self.alpha),
            cast("Array", self.beta),
            init_eps_sq_lags=init_eps_sq_lags,
            init_var_lags=init_var_lags,
            n_warmup=n_warmup,
            warmup_var=warmup_var,
        )
        sigma_seq = jnp.sqrt(jnp.maximum(var_seq, _VAR_FLOOR))
        z = eps_arr / sigma_seq
        logpdf = wrapper.logpdf(z, cast("dict", self.residual_params)) - jnp.log(
            sigma_seq
        )
        return jnp.sum(logpdf)

    def loglikelihood(
        self,
        eps: ArrayLike | None = None,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> Array:
        r"""Log-likelihood of the fitted model.

        With ``eps=None`` (default) returns the cached fit-time
        value ``residual_diagnostics_["loglikelihood"]``; pass
        ``eps`` to recompute on a held-out series.
        """
        if eps is None:
            self._require_fitted()
            return cast("dict", self.residual_diagnostics_)["loglikelihood"]
        return self._log_likelihood_on_series(
            eps,
            init=init,
            backcast_length=backcast_length,
        )

    def aic(
        self,
        eps: ArrayLike | None = None,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> Array:
        r"""Akaike Information Criterion.

        Returns ``residual_diagnostics_["aic"]`` when ``eps`` is
        omitted; recomputes against ``eps`` otherwise.
        """
        if eps is None:
            self._require_fitted()
            return cast("dict", self.residual_diagnostics_)["aic"]
        ll = self._log_likelihood_on_series(
            eps, init=init, backcast_length=backcast_length
        )
        return 2.0 * self.n_params - 2.0 * ll

    def bic(
        self,
        eps: ArrayLike | None = None,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> Array:
        r"""Bayesian Information Criterion.

        Returns ``residual_diagnostics_["bic"]`` when ``eps`` is
        omitted; recomputes against ``eps`` otherwise.
        """
        if eps is None:
            self._require_fitted()
            return cast("dict", self.residual_diagnostics_)["bic"]
        eps_arr = self._validate_series(eps)
        ll = self._log_likelihood_on_series(
            eps_arr, init=init, backcast_length=backcast_length
        )
        n = jnp.asarray(int(eps_arr.shape[0]), dtype=float)
        return self.n_params * jnp.log(n) - 2.0 * ll

    # ------------------------------------------------------------------
    # Diagnostics — route through ``_diagnostics`` on standardised
    # residuals ``z_t = ε_t / σ_t``
    # ------------------------------------------------------------------
    def acf(
        self,
        eps: ArrayLike | None = None,
        lags: int = 20,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> Array:
        r"""Sample ACF of the standardised residuals.

        With ``eps=None`` (default) AND ``lags`` at its default,
        returns the cached value from
        ``residual_diagnostics_["acf"]`` populated at fit time.
        Pass ``eps`` to recompute against an alternate series;
        non-default ``lags`` requires ``eps`` explicitly.
        """
        if eps is None:
            self._require_fitted()
            if lags == 20 and self.residual_diagnostics_ is not None:
                return self.residual_diagnostics_["acf"]
            raise ValueError(
                "eps is required when overriding the default kwargs of "
                "acf() — only the default-arg result is cached."
            )
        z = self.standardised_residuals(
            eps,
            init=init,
            backcast_length=backcast_length,
        )
        return _diag_acf(z, lags)

    def pacf(
        self,
        eps: ArrayLike | None = None,
        lags: int = 20,
        method: str = "yule_walker",
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> Array:
        r"""Sample PACF of the standardised residuals.

        With ``eps=None`` (default) AND ``lags`` / ``method`` at
        their defaults, returns the cached value from
        ``residual_diagnostics_["pacf"]`` populated at fit time.
        Pass ``eps`` to recompute against an alternate series;
        non-default kwargs require ``eps`` explicitly.
        """
        if eps is None:
            self._require_fitted()
            if (
                lags == 20
                and method == "yule_walker"
                and self.residual_diagnostics_ is not None
            ):
                return self.residual_diagnostics_["pacf"]
            raise ValueError(
                "eps is required when overriding the default kwargs of "
                "pacf() — only the default-arg result is cached."
            )
        z = self.standardised_residuals(
            eps,
            init=init,
            backcast_length=backcast_length,
        )
        return _diag_pacf(z, lags, method=method)

    def ljung_box(
        self,
        eps: ArrayLike | None = None,
        lags: int = 10,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
        on: str = "residuals",
        dof_correction: bool = True,
    ) -> dict:
        r"""Ljung-Box Q-test on the standardised residuals.

        ``on="residuals"`` (default) tests the standardised residual
        series :math:`z_t = \varepsilon_t / \sigma_t` for white noise
        — H0 confirms the IID assumption of the residual law.  Under
        a correctly-specified variance model the GARCH parameters do
        not generate autocorrelation in :math:`z_t`, so the
        asymptotic dof remains ``lags`` even when ``dof_correction``
        is ``True``.

        ``on="squared_residuals"`` tests :math:`z^2_t` for remaining
        ARCH effects.  Under H0 (no remaining ARCH), with
        ``dof_correction=True`` the asymptotic
        :math:`\chi^2(lags - p - q)` accounts for the fitted
        :math:`\alpha_i` / :math:`\beta_j` coefficients
        (Bollerslev 1986; Box-Jenkins-Reinsel §8.2.2).

        With ``eps=None`` and every other kwarg at its default,
        returns the cached default-arg value from
        ``residual_diagnostics_["ljung_box"]`` (or
        ``["ljung_box_sq"]`` for ``on="squared_residuals"``).

        Returns the standardised result dict from
        :func:`copulax.timeseries.ljung_box` —
        ``{"statistic", "p_value", "used_lag", "n_obs", "dof"}``.
        """
        if on not in ("residuals", "squared_residuals"):
            raise ValueError(
                f"on must be 'residuals' or 'squared_residuals'; got {on!r}."
            )
        if eps is None:
            self._require_fitted()
            if (
                lags == 10
                and dof_correction is True
                and self.residual_diagnostics_ is not None
            ):
                key = "ljung_box" if on == "residuals" else "ljung_box_sq"
                return self.residual_diagnostics_[key]
            raise ValueError(
                "eps is required when overriding the default kwargs of "
                "ljung_box() — only the default-arg result is cached."
            )
        z = self.standardised_residuals(
            eps,
            init=init,
            backcast_length=backcast_length,
        )
        series = z if on == "residuals" else z * z
        if dof_correction and on == "squared_residuals":
            dof = lags - self.p - self.q
        else:
            dof = lags
        return _diag_ljung_box(series, lags, dof=dof)

    def arch_lm(
        self,
        eps: ArrayLike | None = None,
        lags: int = 5,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> dict:
        r"""Engle's ARCH-LM test on the standardised residuals.

        H0: no remaining ARCH effect.  Passing means the variance
        model captured all the heteroskedasticity; failing
        motivates a richer variance specification (higher orders,
        an asymmetric variant, or a different residual law).

        Cached default-arg behaviour: ``eps=None`` returns
        ``residual_diagnostics_["arch_lm"]``.

        Returns the standardised result dict from
        :func:`copulax.timeseries.arch_lm` —
        ``{"statistic", "p_value", "used_lag", "n_obs", "dof"}``.
        """
        if eps is None:
            self._require_fitted()
            if lags == 5 and self.residual_diagnostics_ is not None:
                return self.residual_diagnostics_["arch_lm"]
            raise ValueError(
                "eps is required when overriding the default kwargs of "
                "arch_lm() — only the default-arg result is cached."
            )
        z = self.standardised_residuals(
            eps,
            init=init,
            backcast_length=backcast_length,
        )
        return _diag_arch_lm(z, lags)

    def adf_residuals(
        self,
        eps: ArrayLike | None = None,
        *,
        regression: str = "c",
        lags: int | None = None,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> dict:
        r"""Augmented Dickey-Fuller test on the standardised residuals.

        Sanity check that the variance model has captured the
        heteroskedasticity in the input — for a healthy fit, ADF
        on standardised residuals should reject the unit-root null.

        Cached default-arg behaviour mirrors :meth:`ljung_box`.
        """
        if eps is None:
            self._require_fitted()
            if (
                regression == "c"
                and lags is None
                and self.residual_diagnostics_ is not None
            ):
                return self.residual_diagnostics_["adf"]
            raise ValueError(
                "eps is required when overriding the default kwargs of "
                "adf_residuals() — only the default-arg result is cached."
            )
        z = self.standardised_residuals(
            eps,
            init=init,
            backcast_length=backcast_length,
        )
        return _diag_adf(z, regression=regression, lags=lags)

    def kpss_residuals(
        self,
        eps: ArrayLike | None = None,
        *,
        regression: str = "c",
        lags: int | None = None,
        lags_choice: str = "short",
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> dict:
        r"""KPSS stationarity test on the standardised residuals.

        Complements :meth:`adf_residuals` — for a healthy fit, KPSS
        should fail to reject the stationarity null.

        Cached default-arg behaviour mirrors :meth:`ljung_box`.
        """
        if eps is None:
            self._require_fitted()
            if (
                regression == "c"
                and lags is None
                and lags_choice == "short"
                and self.residual_diagnostics_ is not None
            ):
                return self.residual_diagnostics_["kpss"]
            raise ValueError(
                "eps is required when overriding the default kwargs of "
                "kpss_residuals() — only the default-arg result is cached."
            )
        z = self.standardised_residuals(
            eps,
            init=init,
            backcast_length=backcast_length,
        )
        return _diag_kpss(
            z,
            regression=regression,
            lags=lags,
            lags_choice=lags_choice,
        )

    # ------------------------------------------------------------------
    # Standard errors / confidence intervals / summary
    # ------------------------------------------------------------------
    def cov_matrix(
        self,
        eps: ArrayLike | None = None,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> Array:
        r"""Asymptotic covariance matrix of the natural-parameter MLE.

        Inverse observed Hessian (``cov_type="classic"``) — assumes
        the residual law is correctly specified.  Use
        :class:`copulax.timeseries.ArmaGarch` for the
        Bollerslev-Wooldridge sandwich form on a joint MLE.

        With ``eps=None`` returns the cached ``cov_matrix_``.
        """
        self._require_fitted()
        if eps is None:
            return cast("Array", self.cov_matrix_)
        return self._recompute_se(
            eps,
            init=init,
            backcast_length=backcast_length,
        )[0]

    def standard_errors(
        self,
        eps: ArrayLike | None = None,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> dict:
        r"""Asymptotic standard errors structured to mirror :attr:`params`."""
        self._require_fitted()
        if eps is None:
            return cast("dict", self.standard_errors_)
        return self._recompute_se(
            eps,
            init=init,
            backcast_length=backcast_length,
        )[2]

    def confidence_intervals(self, alpha: float = 0.05) -> dict:
        r"""``(lower, upper)`` confidence intervals at significance
        ``alpha`` for every fitted parameter, structured to mirror
        :attr:`params`."""
        self._require_fitted()
        if self.standard_errors_ is None or self.params is None:
            raise ValueError(
                "Confidence intervals require both `standard_errors_` "
                "and `params` to be populated."
            )
        from jax.scipy.stats import norm

        z_crit = float(norm.ppf(1.0 - alpha / 2.0))
        cis: dict = {}
        for key, val in self.params.items():
            if key == "residual":
                cis[key] = {}
                for sub_key, sub_val in val.items():
                    sub_se = self.standard_errors_[key][sub_key]
                    sub_arr = jnp.asarray(sub_val, dtype=float)
                    sub_se_arr = jnp.asarray(sub_se, dtype=float)
                    cis[key][sub_key] = (
                        sub_arr - z_crit * sub_se_arr,
                        sub_arr + z_crit * sub_se_arr,
                    )
            else:
                est = jnp.asarray(val, dtype=float)
                se = jnp.asarray(self.standard_errors_[key], dtype=float)
                cis[key] = (est - z_crit * se, est + z_crit * se)
        return cis

    def summary(self) -> str:
        r"""Render a printable parameter / diagnostics table.

        Sections (variance equation + residual distribution +
        residual diagnostics) are separated by inline-labelled
        dashed lines; empty sections (e.g. residual distribution
        under ``normal``-law fits, where there are no free shape
        parameters) are silently suppressed.
        """
        self._require_fitted()
        if self.standard_errors_ is None or self.residual_diagnostics_ is None:
            raise ValueError(
                "summary() requires `standard_errors_` and "
                "`residual_diagnostics_` to be populated.  Refit the "
                "model on a recent CopulAX version."
            )
        var_keys = [k for k in cast("dict", self.params) if k != "residual"]
        var_section = ParamSection(
            label=self._variance_section_label(),
            rows=iter_param_rows(
                {k: cast("dict", self.params)[k] for k in var_keys},
                {k: self.standard_errors_[k] for k in var_keys},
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
            self.standard_errors_["residual"],
            dist_name=display_residual_name(
                cast("Univariate", self.residual_dist).name
            ),
        )
        return format_summary(
            header=self._summary_header(),
            param_sections=[var_section, res_section],
            diagnostic_rows=build_diagnostic_rows(self.residual_diagnostics_),
            loglikelihood=float(self.residual_diagnostics_["loglikelihood"]),
            aic=float(self.residual_diagnostics_["aic"]),
            bic=float(self.residual_diagnostics_["bic"]),
            n_train=int(cast("int", self.n_train_)),
            convergence=self._render_convergence_line(),
        )

    def _summary_header(self) -> str:
        r"""Top-line of :meth:`summary` — class-name driven, so every
        variant gets the right label out of the box."""
        rd = cast("Univariate", self.residual_dist)
        return (
            f"{type(self).__name__}({self.p}, {self.q}) — "
            f"{display_residual_name(rd.name)} residuals"
        )

    def _variance_section_label(self) -> str:
        r"""Label embedded in the variance-equation section's
        separator line."""
        return f"Variance equation — {type(self).__name__}({self.p}, {self.q})"

    def plot_acf(
        self,
        eps: ArrayLike | None = None,
        lags: int = 20,
        alpha: float = 0.05,
        ax: Axes | None = None,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> Axes:
        r"""ACF stem plot for the standardised residuals.

        With ``eps=None`` (default) AND ``lags`` at its default,
        renders the plot from the cached
        ``residual_diagnostics_["acf"]`` array (no recursion).
        Pass ``eps`` to recompute against an alternate series;
        non-default ``lags`` requires ``eps`` explicitly.
        """
        from copulax._src.timeseries._diagnostics import (
            plot_acf as _plot_acf,
            plot_acf_from_corr as _plot_acf_from_corr,
        )

        if eps is None:
            self._require_fitted()
            if lags == 20 and self.residual_diagnostics_ is not None:
                return _plot_acf_from_corr(
                    self.residual_diagnostics_["acf"],
                    n_obs=int(cast("int", self.n_train_)),
                    alpha=alpha,
                    ax=ax,
                )
            raise ValueError(
                "eps is required when overriding the default kwargs of "
                "plot_acf() — only the default-arg result is cached."
            )
        z = self.standardised_residuals(
            eps,
            init=init,
            backcast_length=backcast_length,
        )
        return _plot_acf(z, lags=lags, alpha=alpha, ax=ax)

    def plot_pacf(
        self,
        eps: ArrayLike | None = None,
        lags: int = 20,
        method: str = "yule_walker",
        alpha: float = 0.05,
        ax: Axes | None = None,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> Axes:
        r"""PACF stem plot for the standardised residuals.

        With ``eps=None`` (default) AND ``lags`` / ``method`` at
        their defaults, renders the plot from the cached
        ``residual_diagnostics_["pacf"]`` array.  Pass ``eps`` to
        recompute against an alternate series; non-default kwargs
        require ``eps`` explicitly.
        """
        from copulax._src.timeseries._diagnostics import (
            plot_pacf as _plot_pacf,
            plot_pacf_from_corr as _plot_pacf_from_corr,
        )

        if eps is None:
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
                "eps is required when overriding the default kwargs of "
                "plot_pacf() — only the default-arg result is cached."
            )
        z = self.standardised_residuals(
            eps,
            init=init,
            backcast_length=backcast_length,
        )
        return _plot_pacf(z, lags=lags, method=method, alpha=alpha, ax=ax)

    # ------------------------------------------------------------------
    # Model-fit plots
    # ------------------------------------------------------------------
    def plot_timeseries(
        self,
        eps: ArrayLike,
        m: int = 5,
        alpha: tuple = (0.05, 0.95),
        show_rolling: bool = True,
        ax: Axes | None = None,
    ) -> Axes:
        r"""Time-series chart with VaR bands derived from the fitted
        residual law's quantiles times :math:`\sigma_t`."""
        from copulax._src.timeseries._plotting import plot_timeseries_variance

        return plot_timeseries_variance(
            self,
            eps,
            m=m,
            alpha=alpha,
            show_rolling=show_rolling,
            ax=ax,
        )

    def plot_scatter(
        self,
        eps: ArrayLike,
        m: int = 5,
        axes: Any = None,
    ) -> tuple:
        r"""Two-panel diagnostic: model :math:`\sigma_t` vs rolling
        :math:`\sigma`, plus a Q-Q plot of standardised residuals.
        Returns ``(ax_sigma, ax_qq)``."""
        from copulax._src.timeseries._plotting import plot_scatter_variance

        return plot_scatter_variance(self, eps, m=m, axes=axes)

    # ------------------------------------------------------------------
    # Deserialisation
    # ------------------------------------------------------------------
    @classmethod
    def _deserialise(
        cls,
        metadata: dict,
        arrays: dict,
        residual_dist: Univariate,
        name: str | None = None,
    ) -> GARCHBase:
        r"""Reconstruct a fitted variance-model instance from saved
        state.  The default mapping handles vanilla GARCH / IGARCH
        (param keys ``omega``, ``alpha``, ``beta``); subclasses
        whose ``params`` dict introduces extra keys (e.g. ``gamma``
        for GJR/EGARCH, ``alpha_neg`` for TGARCH, ``psi`` for
        QGARCH, ``mu``/``lambda_m`` for GARCH-M) override only the
        ``_deserialise_extra_kwargs`` hook to thread their
        variant-specific keys into the constructor.
        """
        from copulax._src.timeseries._se import flat_to_params

        kwargs: dict = {
            "p": int(metadata["p"]),
            "q": int(metadata["q"]),
            "residual_dist": residual_dist,
        }
        if name is not None:
            kwargs["name"] = name

        if "params_schema" in metadata:
            schema = [(k, tuple(s)) for k, s in metadata["params_schema"]]
            params = flat_to_params(arrays["params_flat"], schema)
            # Only thread schema keys that are actually present — variants
            # whose schema diverges from the canonical (omega, alpha, beta)
            # set (e.g. TGARCH uses alpha_pos / alpha_neg instead of alpha)
            # rely on ``_deserialise_extra_kwargs`` to supply their kwargs,
            # and would otherwise receive ``kwargs[k] = None`` for a
            # constructor parameter that doesn't exist.
            for k in ("omega", "alpha", "beta"):
                if k in params:
                    kwargs[k] = params[k]
            if "residual" in params:
                kwargs["residual_params"] = params["residual"]
                # Promote template → fitted instance so the
                # round-tripped ``residual_dist.params`` matches the
                # original fit (and ``residual_distribution`` is
                # gone, the field is the only accessor).
                kwargs["residual_dist"] = StandardisedResidual(
                    residual_dist,
                ).to_distribution(
                    params["residual"],
                    name=f"{residual_dist.name}-stdresid",
                )
            kwargs.update(cls._deserialise_extra_kwargs(params))

        if "ts_n_leaves" in metadata:
            ts_class_name = metadata["ts_class"]
            ts_class = _lookup_terminal_state_class(ts_class_name)
            n_leaves = int(metadata["ts_n_leaves"])
            leaves = [arrays[f"ts_{i}"] for i in range(n_leaves)]
            kwargs["terminal_state"] = ts_class(*leaves)

        if "diag_n_train_" in arrays:
            kwargs["n_train_"] = arrays["diag_n_train_"]

        if "cov_matrix_" in arrays:
            kwargs["cov_matrix_"] = arrays["cov_matrix_"]
        if "se_schema" in metadata and "se_flat" in arrays:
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

    @classmethod
    def _deserialise_extra_kwargs(cls, params: dict) -> dict:
        r"""Hook for variant-specific kwargs at deserialisation.

        Vanilla GARCH / IGARCH have no extras; subclasses override
        to map ``params`` dict keys to additional ``__init__``
        kwargs (e.g. GJR maps ``params["gamma"]`` → ``gamma=``).
        """
        return {}


def _lookup_terminal_state_class(name: str) -> type:
    r"""Look up a TerminalState subclass by name across the
    timeseries subpackage.  Used by the deserialisation path.
    """
    from copulax._src.timeseries._joint.arma_garch import ArmaGarchTerminalState
    from copulax._src.timeseries._mean._arma_base import ARMATerminalState
    from copulax._src.timeseries._variance._garch_base import GARCHTerminalState
    from copulax._src.timeseries._variance.egarch import EGARCHTerminalState
    from copulax._src.timeseries._variance.gjr_garch import GJRTerminalState
    from copulax._src.timeseries._variance.qgarch import QGARCHTerminalState
    from copulax._src.timeseries._variance.tgarch import TGARCHTerminalState

    table = {
        "ARMATerminalState": ARMATerminalState,
        "GARCHTerminalState": GARCHTerminalState,
        "EGARCHTerminalState": EGARCHTerminalState,
        "GJRTerminalState": GJRTerminalState,
        "QGARCHTerminalState": QGARCHTerminalState,
        "TGARCHTerminalState": TGARCHTerminalState,
        "ArmaGarchTerminalState": ArmaGarchTerminalState,
    }
    if name not in table:
        raise ValueError(
            f"Unknown TerminalState class {name!r}.  Add a new entry to "
            "_lookup_terminal_state_class in "
            "copulax/_src/timeseries/_variance/_garch_base.py."
        )
    return table[name]
