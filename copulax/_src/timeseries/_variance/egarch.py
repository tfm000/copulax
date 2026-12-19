r"""EGARCH(p, q) — exponential GARCH (Nelson 1991).

The recursion is on log-variance, eliminating positivity constraints
on the parameters:

.. math::

    \log \sigma^2_t = \omega
                   + \sum_{i=1}^p \alpha_i\, z_{t-i}
                   + \sum_{i=1}^p \gamma_i\, (|z_{t-i}| - \mathbb{E}|z|)
                   + \sum_{j=1}^q \beta_j\, \log \sigma^2_{t-j},

where :math:`z_t = \varepsilon_t / \sigma_t` is the standardised
residual under the chosen unit-variance residual law.  Centring the
:math:`|z_{t-i}|` term by :math:`\mathbb{E}|z|` ensures the
unconditional log-variance equals
:math:`\omega / (1 - \sum \beta_j)`.

The :math:`\alpha_i z_{t-i}` term captures sign-dependent asymmetry
(the "leverage" effect; negative shocks raise volatility more than
equally-sized positive ones, which appears as a negative fitted
:math:`\alpha`).  The :math:`\gamma_i (|z_{t-i}| - \mathbb{E}|z|)`
term captures shock-magnitude effects.

.. note::
    There is a real convention split for EGARCH parameter labels in
    the literature: rugarch (R) and copulax assign :math:`\alpha` to
    leverage and :math:`\gamma` to size; arch (Python) uses the
    opposite convention (:math:`\alpha` to size, :math:`\gamma` to
    leverage).  Both implementations claim Nelson (1991) compatibility.
    When cross-validating against arch, swap the labels:
    ``copulax.alpha <-> arch.gamma`` and
    ``copulax.gamma <-> arch.alpha``.

Stationarity reduces to the AR-polynomial-roots-outside-unit-circle
condition on :math:`\beta`; we enforce it via the same reflection-
coefficient reparameterisation used by the AR / MA mean models.
:math:`\omega`, :math:`\alpha`, and :math:`\gamma` are
unconstrained.

Reference:
    Nelson, D.B. (1991).  *Conditional heteroskedasticity in asset
    returns: a new approach*.  Econometrica, 59(2), 347-370.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from copulax._src._distributions import Univariate
from copulax._src.timeseries._base import TerminalState
from copulax._src.timeseries._init import (
    garch_pre_sample_state,
    garch_presample_warmup,
)
from copulax._src.timeseries._recursions import run_egarch
from copulax._src.timeseries._residuals._standardise import StandardisedResidual
from copulax._src.timeseries._stationarity import (
    ar_to_raw,
    raw_to_ar,
)
from copulax._src.timeseries._variance._garch_base import GARCHBase
from copulax._src.typing import Scalar

_VAR_FLOOR: float = 1e-12
_SIGMA_FLOOR: float = 1e-6


###############################################################################
# Per-family terminal state
###############################################################################
class EGARCHTerminalState(TerminalState):
    r"""Constant-size carry for EGARCH ``forecast(h)``.

    Stores the last ``p`` standardised residuals
    :math:`(z_{n}, \ldots, z_{n-p+1})` and the last ``q``
    log-variances :math:`(\log \sigma^2_n, \ldots, \log \sigma^2_{n-q+1})`
    — exactly what :func:`run_egarch` consumes as initial state.
    """

    z_lags: Array
    log_var_lags: Array


###############################################################################
# EGARCH
###############################################################################
class EGARCH(GARCHBase):
    r"""EGARCH(p, q) log-variance recursion (Nelson 1991).

    Construct with the desired orders and residual law:

    .. code-block:: python

        from copulax.timeseries import EGARCH
        from copulax.univariate import normal
        fit = EGARCH(p=1, q=1, residual_dist=normal).fit(eps)

    Inherits :meth:`residuals` / :meth:`stats` etc. from
    :class:`GARCHBase` (with overrides where the recursion shape
    differs).

    Note:
        **Parameter-label convention (documented, do not change).**
        copulax and rugarch assign :math:`\alpha` to the *leverage*
        (sign-sensitive) coefficient and :math:`\gamma` to the *size*
        (:math:`|z| - \mathbb{E}|z|`) coefficient; Nelson (1991) and
        the Python ``arch`` library use the opposite labels.  Both
        claim Nelson compatibility.  When cross-validating against
        ``arch``, swap ``copulax.alpha <-> arch.gamma``.  The
        :meth:`stats` ``unconditional_variance`` returns the geometric
        mean :math:`\exp(\omega / (1 - \sum \beta))` (matching
        rugarch's ``uncvariance``), not the arithmetic
        :math:`\mathbb{E}[\sigma^2_t]`.

    References
    ----------
    .. [1] Nelson, D.B. (1991). *Conditional heteroskedasticity in
       asset returns: a new approach*. Econometrica, 59(2), 347-370,
       eq. (2.6) (the log-variance recursion) and eq. (2.16) (the
       :math:`h \geq 2` forecast MGF, closed-form only under normal
       residuals).
    """

    gamma: Array | None = None
    terminal_state: EGARCHTerminalState | None = None

    def __init__(
        self,
        p: int = 0,
        q: int = 0,
        *,
        residual_dist: Univariate | None = None,
        name: str = "EGARCH",
        omega: Scalar | None = None,
        alpha: ArrayLike | None = None,
        gamma: ArrayLike | None = None,
        beta: ArrayLike | None = None,
        residual_params: dict | None = None,
        terminal_state: EGARCHTerminalState | None = None,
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
        super().__init__(
            name=name,
            p=p,
            q=q,
            residual_dist=residual_dist,
            omega=omega,
            alpha=alpha,
            beta=beta,
            residual_params=residual_params,
            terminal_state=terminal_state,
            n_train_=n_train_,
            cov_matrix_=cov_matrix_,
            standard_errors_=standard_errors_,
            residual_diagnostics_=residual_diagnostics_,
            converged=converged,
            grad_norm=grad_norm,
            n_iterations=n_iterations,
            nan_encountered=nan_encountered,
            n_finite_candidates=n_finite_candidates,
            best_candidate=best_candidate,
        )
        self.gamma = (
            jnp.asarray(gamma, dtype=float).reshape(-1) if gamma is not None else None
        )

    # ------------------------------------------------------------------
    # params property
    # ------------------------------------------------------------------
    @property
    def _stored_params(self) -> dict | None:
        r"""Canonical parameter dict, or ``None`` for an unfitted instance.

        Schema:

        ``{
            "omega":     (),
            "alpha":     (p,),
            "gamma":     (p,),
            "beta":      (q,),
            "residual":  {<shape-only dict>},
        }``
        """
        if (
            self.omega is None
            or self.alpha is None
            or self.beta is None
            or self.gamma is None
            or self.residual_params is None
        ):
            return None
        return {
            "omega": self.omega,
            "alpha": self.alpha,
            "gamma": self.gamma,
            "beta": self.beta,
            "residual": dict(self.residual_params),
        }

    @property
    def n_params(self) -> int:
        r"""Number of free fitted parameters: ω + α (p) + γ (p) + β (q) + residual."""
        wrapper = StandardisedResidual(cast("Univariate", self.residual_dist))
        return 1 + 2 * self.p + self.q + wrapper.n_shape_params

    # ------------------------------------------------------------------
    # Reparameterisation pack / unpack
    # ------------------------------------------------------------------
    def _pack_x0_egarch(
        self,
        params_dict: dict,
        wrapper: StandardisedResidual,
    ) -> Array:
        r"""Pack EGARCH params to flat raw vector.

        Layout: ``[omega (1,), alpha (p,), gamma (p,), raw_beta (q,),
        raw_residual_shape (n_shape,)]`` — ``omega``, ``alpha``,
        ``gamma`` are unconstrained (no positivity needed under log-
        variance form); ``beta`` uses the reflection-coefficient
        reparam to enforce stationarity.
        """
        omega = jnp.asarray(params_dict["omega"], dtype=float).reshape(())
        alpha = jnp.asarray(params_dict["alpha"], dtype=float).reshape(-1)
        gamma = jnp.asarray(params_dict["gamma"], dtype=float).reshape(-1)
        beta = jnp.asarray(params_dict["beta"], dtype=float).reshape(-1)
        residual = params_dict.get("residual", {}) or {}

        raw_beta = ar_to_raw(beta) if self.q > 0 else jnp.zeros((0,), dtype=float)
        raw_residual = wrapper.shape_params_to_array(residual)
        return jnp.concatenate(
            [omega.reshape((1,)), alpha, gamma, raw_beta, raw_residual]
        )

    def _unpack_raw_egarch(
        self,
        raw: Array,
        wrapper: StandardisedResidual,
    ) -> tuple[Array, Array, Array, Array, dict]:
        r"""Inverse of :meth:`_pack_x0_egarch`.

        Returns ``(omega, alpha, gamma, beta, residual_shape_dict)``.
        """
        idx = 0
        omega = raw[idx]
        idx += 1
        alpha = raw[idx : idx + self.p]
        idx += self.p
        gamma = raw[idx : idx + self.p]
        idx += self.p
        raw_beta = raw[idx : idx + self.q]
        idx += self.q
        raw_residual = raw[idx : idx + wrapper.n_shape_params]

        beta = raw_to_ar(raw_beta) if self.q > 0 else jnp.zeros((0,), dtype=float)
        residual = wrapper.shape_params_from_array(raw_residual)
        return omega, alpha, gamma, beta, residual

    # ------------------------------------------------------------------
    # Recursion + initial state
    # ------------------------------------------------------------------
    def _initial_state_egarch(
        self,
        eps: Array,
        mode: str,
        backcast_length: int | None,
    ) -> tuple[Array, Array]:
        r"""Pre-sample state for EGARCH: zero ``z`` lags + ``log
        var_anchor`` repeated for ``log σ²`` lags.

        We reuse the σ²-form backcast from
        :func:`garch_pre_sample_state` and convert to log-space.  For
        the standardised-residual lag buffer we use zeros (the
        recursion is mean-zero in ``z`` under correct
        specification).
        """
        eps_sq_lags, var_lags = garch_pre_sample_state(
            eps,
            p=self.p,
            q=self.q,
            mode=mode,
            backcast_length=backcast_length,
        )
        # log of the variance anchor — both var_lags entries are
        # equal (set to the same anchor in the helper).
        var_anchor = jnp.maximum(
            var_lags[0] if self.q > 0 else eps_sq_lags[0], _VAR_FLOOR
        )
        log_var_lags = jnp.full((self.q,), jnp.log(var_anchor))
        z_lags = jnp.zeros((self.p,), dtype=float)
        return z_lags, log_var_lags

    def _run_recursion_egarch(
        self,
        eps: Array,
        omega: Array,
        alpha: Array,
        gamma: Array,
        beta: Array,
        expected_abs_z: Array,
        init_state: tuple[Array, Array],
        n_warmup: int = 0,
        warmup_var: ArrayLike = 0.0,
    ) -> tuple[Array, EGARCHTerminalState]:
        r"""Run EGARCH and return ``(σ²_seq, terminal_state)``.

        :func:`run_egarch` produces a log-variance sequence; we
        exponentiate to surface σ² in the standard interface.
        ``n_warmup`` / ``warmup_var`` implement the ``"squared"``
        pre-sample mode (rugarch ``rec.init``): the σ²-space level is
        converted to ``log σ²`` inside :func:`run_egarch`.
        """
        z_lags, log_var_lags = init_state
        log_var_seq, terminal = run_egarch(
            eps=eps,
            omega=omega,
            alpha=alpha,
            gamma=gamma,
            beta=beta,
            expected_abs_z=expected_abs_z,
            init_z_lags=z_lags,
            init_log_var_lags=log_var_lags,
            n_warmup=n_warmup,
            warmup_var=warmup_var,
        )
        var_seq = jnp.exp(log_var_seq)
        return var_seq, EGARCHTerminalState(
            z_lags=terminal[0],
            log_var_lags=terminal[1],
        )

    # ------------------------------------------------------------------
    # Cold-start
    # ------------------------------------------------------------------
    def _build_cold_start(
        self,
        eps: Array,
        wrapper: StandardisedResidual,
        init: str,
        backcast_length: int | None,
    ) -> dict:
        r"""Cold-start params for EGARCH.

        ω is set to ``log(var(eps)) · (1 − 0.95)`` so the implied
        unconditional log-variance equals the sample log-variance
        under a default β=0.95 prior.  α and γ start at zero
        (symmetric / no-shock-effect baseline); β at 0.95.
        """
        sample_log_var = jnp.log(jnp.maximum(jnp.var(eps), _VAR_FLOOR))
        alpha = jnp.zeros((self.p,), dtype=float)
        gamma = jnp.zeros((self.p,), dtype=float)
        if self.q > 0:
            beta = jnp.full((self.q,), 0.95 / max(self.q, 1), dtype=float)
            persistence = jnp.sum(beta)
            omega = sample_log_var * (1.0 - persistence)
        else:
            beta = jnp.zeros((0,), dtype=float)
            omega = sample_log_var
        return {
            "omega": omega,
            "alpha": alpha,
            "gamma": gamma,
            "beta": beta,
            "residual": wrapper.example_shape_params(),
        }

    def _make_objective_egarch(
        self,
        wrapper: StandardisedResidual,
    ) -> Callable[[Array, Array, Array, Array], Array]:
        def objective(
            raw: Array,
            eps: Array,
            init_z_lags: Array,
            init_log_var_lags: Array,
        ) -> Array:
            omega, alpha, gamma, beta, residual_shape = self._unpack_raw_egarch(
                raw,
                wrapper,
            )
            expected_abs_z = wrapper.expected_abs_z(residual_shape)
            var_seq, _ = self._run_recursion_egarch(
                eps,
                omega,
                alpha,
                gamma,
                beta,
                expected_abs_z,
                init_state=(init_z_lags, init_log_var_lags),
            )
            sigma_seq = jnp.sqrt(jnp.maximum(var_seq, _VAR_FLOOR))
            z = eps / sigma_seq
            logpdf = wrapper.logpdf(z, residual_shape) - jnp.log(sigma_seq)
            finite = jnp.isfinite(logpdf)
            safe_logpdf = jnp.where(finite, logpdf, 0.0)
            invalid_penalty = 1e6 * (~finite).mean()
            return -safe_logpdf.mean() + invalid_penalty

        return objective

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
    ) -> EGARCH:
        r"""Fit EGARCH(p, q) to a mean-corrected innovation series.

        Identical contract to :meth:`GARCHBase.fit`.

        Note:
            If you intend to jit wrap this function, ensure that
            ``n_starts`` is a static argument.

        Args:
            eps: shape ``(n,)`` — mean-corrected innovation series.
            init: One of ``"analytical"``, ``"backcast"``, ``"sample"``
                or ``"warm"``.
            init_params: Warm-start parameter dict; required when
                ``init="warm"``.
            n_starts: Number of optimiser starts.  The default ``1`` fits
                from the single ``init`` seed.  Values ``> 1`` run a
                multi-start fit that additionally seeds from the other
                cold-start init modes and returns the best
                finite-likelihood result; the count is capped at the
                number of available candidates.  Ignored when
                ``init="warm"`` (a warm start is always a single
                explicit-parameter start).  **EGARCH's cold-start seed
                is a fixed prior that does not vary with the init mode,
                so its extra candidates currently coincide with the
                first one: ``n_starts > 1`` costs additional compute and
                cannot change the result.  Left at the default it is
                free.**
            backcast_length: Window for the EWMA backcast under
                ``init="backcast"``.  ``None`` uses the full series.
            maxiter: Adam iterations.
            lr: Adam learning rate.
            name: Optional custom name for the fitted instance.

        Returns:
            A fitted ``EGARCH`` instance.
        """
        self._check_method(init)
        n_starts = self._validate_n_starts(n_starts)
        wrapper = StandardisedResidual(cast("Univariate", self.residual_dist))
        eps_arr = self._validate_series(eps)
        n = int(eps_arr.shape[0])
        self._validate_backcast_length(backcast_length, n)

        if init == "warm":
            if init_params is None:
                raise ValueError(
                    "init='warm' requires init_params (a parameter dict "
                    "matching the schema returned by `model.params`)."
                )
            cold = dict(init_params)
            for key in ("omega", "alpha", "gamma", "beta", "residual"):
                if key not in cold:
                    raise KeyError(
                        f"Warm-start init_params missing required key {key!r}."
                    )
            starts = [self._pack_x0_egarch(cold, wrapper)]
        else:
            starts = self._cold_start_x0_batch(
                eps_arr,
                wrapper,
                backcast_length=backcast_length,
                init=init,
                n_starts=n_starts,
                pack=self._pack_x0_egarch,
            )

        # The pre-sample state is keyed on the CALLER's chosen init mode and
        # shared across every candidate, so all candidates are scored on the
        # identical likelihood surface and only the start point varies.
        _state_mode = "sample" if init == "sample" else "backcast"
        init_z_lags, init_log_var_lags = self._initial_state_egarch(
            eps_arr,
            mode=_state_mode,
            backcast_length=backcast_length,
        )

        objective = self._make_objective_egarch(wrapper)
        # HARD-04: vmap the candidate starts through the best-iterate
        # projected_gradient and keep the finite-likelihood argmax.
        res, candidate_stats = self._multi_start_fit(
            objective,
            starts,
            {
                "eps": eps_arr,
                "init_z_lags": init_z_lags,
                "init_log_var_lags": init_log_var_lags,
            },
            lr=lr,
            maxiter=maxiter,
        )
        x_opt = res["x"]
        omega, alpha, gamma, beta, residual = self._unpack_raw_egarch(x_opt, wrapper)

        # D-09: convergence status from the solver result, including the
        # real multi-start candidate aggregates.
        status = self._compute_convergence_status(
            res,
            objective,
            x_opt,
            (eps_arr, init_z_lags, init_log_var_lags),
            maxiter,
            candidate_stats=candidate_stats,
        )
        # D-10: fire the convergence / data-scale warnings host-side.
        self._deliver_fit_warnings(status, jnp.var(eps_arr))

        expected_abs_z = wrapper.expected_abs_z(residual)
        var_seq, terminal = self._run_recursion_egarch(
            eps_arr,
            omega,
            alpha,
            gamma,
            beta,
            expected_abs_z,
            init_state=(init_z_lags, init_log_var_lags),
        )
        # Standardised training-window residuals + observed-Hessian
        # SEs.  ``_ag_run_recursion`` is EGARCH-aware (consults
        # ``residual_params`` to compute ``expected_abs_z`` internally).
        sigma_train = jnp.sqrt(jnp.maximum(var_seq, 1e-12))
        z_train = eps_arr / sigma_train

        # WR-05: raw NaN-propagating log-likelihood sum at the fitted
        # params (degenerate fit -> NaN, not the penalised -2e9 objective).
        loglike = self._raw_ll_sum(
            wrapper,
            z_train,
            jnp.log(sigma_train),
            residual,
        )
        n_params_total = 1 + 2 * self.p + self.q + wrapper.n_shape_params
        aic = 2.0 * n_params_total - 2.0 * loglike
        bic = n_params_total * jnp.log(jnp.asarray(n, dtype=float)) - 2.0 * loglike

        params_dict = {
            "omega": omega,
            "alpha": alpha,
            "gamma": gamma,
            "beta": beta,
            "residual": residual,
        }
        cov, se_dict, diagnostics = self._post_fit_se_and_diagnostics(
            params_dict=params_dict,
            wrapper=wrapper,
            eps_arr=eps_arr,
            init_state=(init_z_lags, init_log_var_lags),
            z_train=z_train,
            loglikelihood=loglike,
            aic=aic,
            bic=bic,
        )

        fitted = self._build_fitted_instance(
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
        return cast("EGARCH", fitted)

    # ------------------------------------------------------------------
    # Conditional variance / residuals
    # ------------------------------------------------------------------
    def _egarch_recursion_inputs(
        self,
        eps: ArrayLike,
        init: str,
        backcast_length: int | None,
    ) -> tuple[Array, tuple[Array, Array], int, Array]:
        eps_arr = self._validate_series(eps)
        n = int(eps_arr.shape[0])
        self._validate_backcast_length(backcast_length, n)
        init_state = self._initial_state_egarch(
            eps_arr,
            mode=init,
            backcast_length=backcast_length,
        )
        n_warmup, warmup_var = garch_presample_warmup(
            eps_arr,
            p=self.p,
            q=self.q,
            mode=init,
        )
        return eps_arr, init_state, n_warmup, warmup_var

    def conditional_variance(
        self,
        eps: ArrayLike,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> Array:
        self._require_fitted()
        wrapper = self._wrapper()
        eps_arr, init_state, n_warmup, warmup_var = self._egarch_recursion_inputs(
            eps, init, backcast_length
        )
        expected_abs_z = wrapper.expected_abs_z(cast("dict", self.residual_params))
        var_seq, _ = self._run_recursion_egarch(
            eps_arr,
            cast("Array", self.omega),
            cast("Array", self.alpha),
            cast("Array", self.gamma),
            cast("Array", self.beta),
            expected_abs_z,
            init_state,
            n_warmup=n_warmup,
            warmup_var=warmup_var,
        )
        return var_seq

    def residuals(
        self,
        eps: ArrayLike,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> dict:
        self._require_fitted()
        wrapper = self._wrapper()
        eps_arr, init_state, n_warmup, warmup_var = self._egarch_recursion_inputs(
            eps, init, backcast_length
        )
        expected_abs_z = wrapper.expected_abs_z(cast("dict", self.residual_params))
        var_seq, _ = self._run_recursion_egarch(
            eps_arr,
            cast("Array", self.omega),
            cast("Array", self.alpha),
            cast("Array", self.gamma),
            cast("Array", self.beta),
            expected_abs_z,
            init_state,
            n_warmup=n_warmup,
            warmup_var=warmup_var,
        )
        sigma_seq = jnp.sqrt(jnp.maximum(var_seq, _VAR_FLOOR))
        return {
            "residuals": eps_arr,
            "standardised_residuals": eps_arr / sigma_seq,
        }

    def terminal_state_from(
        self,
        eps: ArrayLike,
        *,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> EGARCHTerminalState:
        self._require_fitted()
        wrapper = self._wrapper()
        eps_arr, init_state, n_warmup, warmup_var = self._egarch_recursion_inputs(
            eps, init, backcast_length
        )
        expected_abs_z = wrapper.expected_abs_z(cast("dict", self.residual_params))
        _, terminal = self._run_recursion_egarch(
            eps_arr,
            cast("Array", self.omega),
            cast("Array", self.alpha),
            cast("Array", self.gamma),
            cast("Array", self.beta),
            expected_abs_z,
            init_state,
            n_warmup=n_warmup,
            warmup_var=warmup_var,
        )
        return terminal

    # ------------------------------------------------------------------
    # Loglikelihood / aic / bic
    # ------------------------------------------------------------------
    def _log_likelihood_on_series(
        self,
        eps: ArrayLike,
        init: str = "backcast",
        backcast_length: int | None = None,
    ) -> Array:
        self._require_fitted()
        wrapper = self._wrapper()
        eps_arr, init_state, n_warmup, warmup_var = self._egarch_recursion_inputs(
            eps, init, backcast_length
        )
        expected_abs_z = wrapper.expected_abs_z(cast("dict", self.residual_params))
        var_seq, _ = self._run_recursion_egarch(
            eps_arr,
            cast("Array", self.omega),
            cast("Array", self.alpha),
            cast("Array", self.gamma),
            cast("Array", self.beta),
            expected_abs_z,
            init_state,
            n_warmup=n_warmup,
            warmup_var=warmup_var,
        )
        sigma_seq = jnp.sqrt(jnp.maximum(var_seq, _VAR_FLOOR))
        z = eps_arr / sigma_seq
        logpdf = wrapper.logpdf(z, cast("dict", self.residual_params)) - jnp.log(
            sigma_seq
        )
        return jnp.sum(logpdf)

    # ------------------------------------------------------------------
    # Forecast — h=1 closed form; h>=2 deferred to simulation
    # ------------------------------------------------------------------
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
        r"""``h``-step-ahead conditional moments for EGARCH.

        Note:
            ``method="analytical"`` is supported only at ``h = 1``.
            For ``h >= 2`` the analytical forecast requires
            ``E[exp(α(|z| - E|z|) + γz)]``, which has a closed form
            only under normal residuals (Nelson 1991, eqn 2.16) and
            is not implemented in v1.  Use ``method="simulation"``
            for any horizon.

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

        Raises:
            ValueError: When ``method == "analytical"`` and ``h >= 2``,
                regardless of residual law.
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
            if h == 1:
                wrapper = self._wrapper()
                expected_abs_z = wrapper.expected_abs_z(
                    cast("dict", self.residual_params)
                )
                # ``last_state`` states the base's family-agnostic contract;
                # the fields read below are this family's own schema.
                vstate = cast("EGARCHTerminalState", state)
                ar_term = (
                    jnp.dot(
                        cast("Array", self.alpha),
                        jnp.abs(vstate.z_lags) - expected_abs_z,
                    )
                    if self.p > 0
                    else 0.0
                )
                asymm_term = (
                    jnp.dot(cast("Array", self.gamma), vstate.z_lags)
                    if self.p > 0
                    else 0.0
                )
                ma_term = (
                    jnp.dot(cast("Array", self.beta), vstate.log_var_lags)
                    if self.q > 0
                    else 0.0
                )
                log_var_t1 = cast("Array", self.omega) + ar_term + asymm_term + ma_term
                variance = jnp.exp(log_var_t1).reshape((1,))
                return {"mean": mean, "variance": variance, "paths": None}
            raise ValueError(
                "EGARCH analytical forecast for h>=2 requires the closed-form "
                "MGF of the residual law, which is implemented only under "
                "normal residuals (Nelson 1991, eqn 2.16) and is not yet "
                "provided in copulax.timeseries.  Use method='simulation' "
                "for h>=2."
            )

        elif method == "simulation":
            from copulax._src._utils import _resolve_key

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

    # ------------------------------------------------------------------
    # rvs roll-path
    # ------------------------------------------------------------------
    def _roll_path(self, z: Array, state: TerminalState) -> Array:
        vstate = cast("EGARCHTerminalState", state)
        wrapper = self._wrapper()
        expected_abs_z = wrapper.expected_abs_z(cast("dict", self.residual_params))
        omega = cast("Array", self.omega)
        alpha = cast("Array", self.alpha)
        gamma = cast("Array", self.gamma)
        beta = cast("Array", self.beta)

        def step(
            carry: tuple[Array, Array],
            z_t: Array,
        ) -> tuple[tuple[Array, Array], Array]:
            z_lags, log_var_lags = carry
            ar_term = (
                jnp.dot(alpha, jnp.abs(z_lags) - expected_abs_z) if self.p > 0 else 0.0
            )
            asymm_term = jnp.dot(gamma, z_lags) if self.p > 0 else 0.0
            ma_term = jnp.dot(beta, log_var_lags) if self.q > 0 else 0.0
            log_var_t = omega + ar_term + asymm_term + ma_term
            sigma_t = jnp.exp(0.5 * log_var_t)
            sigma_t = jnp.maximum(sigma_t, _SIGMA_FLOOR)
            eps_t = sigma_t * z_t
            new_z_lags = (
                jnp.concatenate([z_t.reshape((1,)), z_lags[:-1]])
                if self.p > 0
                else z_lags
            )
            new_log_var_lags = (
                jnp.concatenate([log_var_t.reshape((1,)), log_var_lags[:-1]])
                if self.q > 0
                else log_var_lags
            )
            return (new_z_lags, new_log_var_lags), eps_t

        init_carry = (vstate.z_lags, vstate.log_var_lags)
        _, eps_seq = jax.lax.scan(step, init_carry, z)
        return eps_seq

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------
    def stats(self) -> dict:
        r"""Analytic, parameter-only diagnostics for EGARCH.

        Persistence under the log-variance recursion is
        :math:`\sum \beta_j` (the :math:`\alpha`, :math:`\gamma`
        terms are mean-zero contributions).  Stationarity requires
        the AR polynomial in the lag operator on
        :math:`\log \sigma^2` to have all roots outside the unit
        circle — for ``q = 1`` this reduces to :math:`|\beta| < 1`.
        """
        self._require_fitted()
        from copulax._src.timeseries._stationarity import ar_is_stationary

        persistence = (
            jnp.sum(cast("Array", self.beta)) if self.q > 0 else jnp.asarray(0.0)
        )
        is_stat = (
            ar_is_stationary(cast("Array", self.beta))
            if self.q > 0
            else jnp.asarray(True)
        )
        # Unconditional log-variance for q=1 simplification
        denom = jnp.where(jnp.abs(1.0 - persistence) < 1e-12, 1e-12, 1.0 - persistence)
        unconditional_log_variance = jnp.where(
            is_stat,
            cast("Array", self.omega) / denom,
            jnp.inf,
        )
        unconditional_variance = jnp.where(
            is_stat,
            jnp.exp(unconditional_log_variance),
            jnp.inf,
        )
        log_pers = jnp.log(jnp.maximum(jnp.abs(persistence), _VAR_FLOOR))
        half_life = jnp.where(
            jnp.logical_and(is_stat, jnp.abs(persistence) > 0.0),
            jnp.log(0.5) / log_pers,
            jnp.inf,
        )
        return {
            "unconditional_variance": unconditional_variance,
            "unconditional_log_variance": unconditional_log_variance,
            "persistence": persistence,
            "half_life": half_life,
            "is_stationary": is_stat,
        }

    # ------------------------------------------------------------------
    # ArmaGarch backend — EGARCH-specific overrides
    # ------------------------------------------------------------------
    def _ag_var_keys(self) -> tuple:
        return ("omega", "alpha", "gamma", "beta")

    def _ag_n_raw(self, wrapper: StandardisedResidual) -> int:
        # omega(1) + alpha(p) + gamma(p) + raw_beta(q) — log-form has
        # no positivity / persistence simplex.
        return 1 + self.p + self.p + self.q

    def _ag_pack_x0(
        self,
        var_params: dict,
        wrapper: StandardisedResidual,
        residual_params: dict,
    ) -> Array:
        omega = jnp.asarray(var_params["omega"], dtype=float).reshape(())
        alpha = jnp.asarray(var_params["alpha"], dtype=float).reshape(-1)
        gamma = jnp.asarray(var_params["gamma"], dtype=float).reshape(-1)
        beta = jnp.asarray(var_params["beta"], dtype=float).reshape(-1)
        raw_beta = ar_to_raw(beta) if self.q > 0 else jnp.zeros((0,), dtype=float)
        return jnp.concatenate([omega.reshape((1,)), alpha, gamma, raw_beta])

    def _ag_unpack_raw(
        self,
        raw_section: Array,
        wrapper: StandardisedResidual,
        residual_params: dict,
    ) -> dict:
        idx = 0
        omega = raw_section[idx]
        idx += 1
        alpha = raw_section[idx : idx + self.p]
        idx += self.p
        gamma = raw_section[idx : idx + self.p]
        idx += self.p
        raw_beta = raw_section[idx : idx + self.q]
        beta = raw_to_ar(raw_beta) if self.q > 0 else jnp.zeros((0,), dtype=float)
        return {"omega": omega, "alpha": alpha, "gamma": gamma, "beta": beta}

    def _ag_initial_state(
        self,
        eps_proxy: Array,
        mode: str,
        backcast_length: int | None,
        residual_params: dict,
    ) -> tuple:
        return self._initial_state_egarch(
            eps_proxy,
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
        omega = var_params["omega"]
        alpha = var_params["alpha"]
        gamma = var_params["gamma"]
        beta = var_params["beta"]
        z_lags, log_var_lags = init_state
        expected_abs_z = self._wrapper().expected_abs_z(residual_params)
        log_var_seq, terminal = run_egarch(
            eps=eps_seq,
            omega=omega,
            alpha=alpha,
            gamma=gamma,
            beta=beta,
            expected_abs_z=expected_abs_z,
            init_z_lags=z_lags,
            init_log_var_lags=log_var_lags,
        )
        var_seq = jnp.exp(log_var_seq)
        return var_seq, (terminal[0], terminal[1])

    def _ag_cold_start(
        self,
        eps_proxy: Array,
        mode: str,
        backcast_length: int | None,
        wrapper: StandardisedResidual,
    ) -> dict:
        base = self._build_cold_start(
            eps_proxy,
            wrapper,
            init=mode,
            backcast_length=backcast_length,
        )
        return {k: v for k, v in base.items() if k != "residual"}

    def _ag_forecast_step(
        self,
        var_params: dict,
        residual_params: dict,
        terminal_state: tuple,
    ) -> tuple[Array, tuple]:
        r"""1-step closed-form log-variance forecast.

        At ``h ≥ 2`` the recursion requires the MGF
        :math:`\mathbb{E}[\exp(\alpha(|z| - \mathbb{E}|z|) +
        \gamma z)]`, which has no closed form for non-Normal
        residuals (Nelson 1991, eqn 2.16).  ArmaGarch detects this
        via :meth:`_ag_supports_analytical_h_step` and routes
        ``h ≥ 2`` to simulation.
        """
        wrapper = self._wrapper()
        expected_abs_z = wrapper.expected_abs_z(residual_params)
        omega = var_params["omega"]
        alpha = var_params["alpha"]
        gamma = var_params["gamma"]
        beta = var_params["beta"]
        z_lags, log_var_lags = terminal_state
        ar_term = (
            jnp.dot(alpha, jnp.abs(z_lags) - expected_abs_z) if self.p > 0 else 0.0
        )
        asymm_term = jnp.dot(gamma, z_lags) if self.p > 0 else 0.0
        ma_term = jnp.dot(beta, log_var_lags) if self.q > 0 else 0.0
        log_var_next = omega + ar_term + asymm_term + ma_term
        var_next = jnp.exp(log_var_next)
        # New z_lag is 0 (E[z_{t+1}] = 0); new log_var_lag is the
        # 1-step value.  These updates are correct only at h=1.
        new_z_lags = (
            jnp.concatenate([jnp.zeros((1,), dtype=float), z_lags[:-1]])
            if self.p > 0
            else z_lags
        )
        new_log_var_lags = (
            jnp.concatenate([log_var_next.reshape((1,)), log_var_lags[:-1]])
            if self.q > 0
            else log_var_lags
        )
        return var_next, (new_z_lags, new_log_var_lags)

    def _ag_rvs_step(
        self,
        var_params: dict,
        residual_params: dict,
        terminal_state: tuple,
        z_t: Array,
    ) -> tuple[Array, Array, tuple]:
        wrapper = self._wrapper()
        expected_abs_z = wrapper.expected_abs_z(residual_params)
        omega = var_params["omega"]
        alpha = var_params["alpha"]
        gamma = var_params["gamma"]
        beta = var_params["beta"]
        z_lags, log_var_lags = terminal_state
        ar_term = (
            jnp.dot(alpha, jnp.abs(z_lags) - expected_abs_z) if self.p > 0 else 0.0
        )
        asymm_term = jnp.dot(gamma, z_lags) if self.p > 0 else 0.0
        ma_term = jnp.dot(beta, log_var_lags) if self.q > 0 else 0.0
        log_var_t = omega + ar_term + asymm_term + ma_term
        sigma_t = jnp.maximum(jnp.exp(0.5 * log_var_t), _SIGMA_FLOOR)
        var_t = sigma_t**2
        eps_t = sigma_t * z_t
        # State advance: z_lags carries z_t directly, log_var_lags carries log σ²_t.
        new_z_lags = (
            jnp.concatenate([z_t.reshape((1,)), z_lags[:-1]]) if self.p > 0 else z_lags
        )
        new_log_var_lags = (
            jnp.concatenate([log_var_t.reshape((1,)), log_var_lags[:-1]])
            if self.q > 0
            else log_var_lags
        )
        return var_t, eps_t, (new_z_lags, new_log_var_lags)

    @staticmethod
    def _ag_supports_analytical_h_step() -> bool:
        return False  # Only h=1 closed form; h≥2 needs MGF.

    def _ag_var_terminal_state_class(self) -> type:
        return EGARCHTerminalState

    @classmethod
    def _deserialise_extra_kwargs(cls, params: dict) -> dict:
        return {"gamma": params.get("gamma")}
