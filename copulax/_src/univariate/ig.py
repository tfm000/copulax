"""File containing the copulAX implementation of the Inverse Gamma distribution."""

from typing import Any

import jax.numpy as jnp
from jax import Array, lax, scipy
from jax.typing import ArrayLike

from copulax._src._distributions import Univariate
from copulax._src._utils import _resolve_key
from copulax._src.optimize import projected_gradient
from copulax._src.special import igammacinv
from copulax._src.typing import Scalar
from copulax._src.univariate._utils import _univariate_input
from copulax._src.univariate.gamma import gamma


class IG(Univariate):
    r"""The inverse gamma distribution is a two-parameter continuous family
    on :math:`(0, \infty)` describing the reciprocal of a gamma-distributed
    variate. The parameterisation matches McNeil et al (2005) and is
    consistent with :class:`Gamma`: if
    :math:`X \sim \text{Gamma}(\alpha, \beta)` under the rate
    parameterisation used here, then
    :math:`1 / X \sim \text{IG}(\alpha, \beta)` with the same
    :math:`\beta` value.

    The PDF is

    .. math::

        f(x | \alpha, \beta) =
            \frac{\beta^{\alpha}}{\Gamma(\alpha)}\,
            x^{-\alpha - 1} e^{-\beta / x},
        \qquad x > 0

    where :math:`\alpha > 0` is the shape parameter and
    :math:`\beta > 0` enters the kernel as :math:`\exp(-\beta / x)` —
    i.e. a scale parameter in :math:`x`'s own units. The mean is
    :math:`\beta / (\alpha - 1)` for :math:`\alpha > 1`.

    https://en.wikipedia.org/wiki/Inverse-gamma_distribution
    """

    alpha: Array | None = None
    beta: Array | None = None

    def __init__(
        self,
        name: str = "IG",
        *,
        alpha: Scalar | None = None,
        beta: Scalar | None = None,
    ) -> None:
        """Initialize the Inverse Gamma distribution.

        Args:
            name: Display name for the distribution.
            alpha: Shape parameter.
            beta: Scale parameter.
        """
        super().__init__(name)
        self.alpha = (
            jnp.asarray(alpha, dtype=float).reshape(()) if alpha is not None else None
        )
        self.beta = (
            jnp.asarray(beta, dtype=float).reshape(()) if beta is not None else None
        )

    @property
    def _stored_params(self) -> dict | None:
        """Return stored parameters if all are set, else None."""
        if self.alpha is None or self.beta is None:
            return None
        return {"alpha": self.alpha, "beta": self.beta}

    @classmethod
    def _params_dict(cls, alpha: Scalar, beta: Scalar) -> dict:
        """Create a parameter dictionary from alpha (shape) and beta (scale)."""
        d: dict = {"alpha": alpha, "beta": beta}
        return cls._args_transform(d)

    def _params_to_tuple(self, params: dict) -> tuple:
        """Extract (alpha, beta) from the parameter dictionary."""
        params = self._args_transform(params)
        return params["alpha"], params["beta"]

    def example_params(self, *args: Any, **kwargs: Any) -> dict:
        return self._params_dict(alpha=1.0, beta=1.0)

    @classmethod
    def _support(cls, *args: Any, **kwargs: Any) -> Array:
        """Return the support ``(0, inf)``."""
        return jnp.array([0.0, jnp.inf])

    def _stable_logpdf(self, stability: Scalar, x: ArrayLike, params: dict) -> Array:
        """Compute the numerically stabilized log-PDF of the Inverse Gamma
        distribution."""
        x, xshape = _univariate_input(x)
        alpha, beta = self._params_to_tuple(params)

        logpdf: Array = (
            alpha * jnp.log(beta + stability)
            - lax.lgamma(alpha)
            - (alpha + 1) * jnp.log(x)
            - (beta / x)
        )
        return logpdf.reshape(xshape)

    def cdf(self, x: ArrayLike, params: dict | None = None) -> Array:
        """Compute the CDF via the upper regularized incomplete gamma function."""
        params = self._resolve_params(params)
        x, xshape = _univariate_input(x)
        alpha, beta = self._params_to_tuple(params)
        cdf: Array = scipy.special.gammaincc(a=alpha, x=(beta / x))
        return self._enforce_support_on_cdf(x=x, cdf=cdf.reshape(xshape), params=params)

    # ppf
    def _ppf(self, q: ArrayLike, params: dict, *args: Any, **kwargs: Any) -> Array:
        """Compute the PPF via ``igammacinv``."""
        alpha, beta = self._params_to_tuple(params)
        return beta / igammacinv(a=alpha, p=q)

    # sampling
    def rvs(
        self, size: tuple | Scalar, params: dict | None = None, key: Array | None = None
    ) -> Array:
        """Generate random variates as the reciprocal of Gamma variates.

        Note:
            If you intend to jit wrap this function, ensure that ``size`` is a
            static argument.

        Args:
            size: Shape of the output array.
            params: Distribution parameters. Uses stored parameters if None.
            key: JAX PRNG key. If ``None``, a new random key is taken from the
                operating system on every call, so repeated calls return
                different values; pass a key to make the result reproducible.
                Inside a JAX transformation (``jax.jit``, ``jax.vmap``,
                ``jax.grad`` and the ``jax.lax`` control-flow functions) a key
                must be passed: a call with ``key=None`` raises ``ValueError``
                there.
        """
        params = self._resolve_params(params)
        key = _resolve_key(key)
        return 1.0 / gamma.rvs(size=size, key=key, params=params)

    # stats
    def stats(self, params: dict | None = None) -> dict:
        """Compute distribution statistics.

        Returns NaN for moments that are undefined given the current alpha.
        """
        params = self._resolve_params(params)
        alpha, beta = self._params_to_tuple(params)
        mean: Array = jnp.where(alpha > 1.0, beta / (alpha - 1), jnp.inf)
        mode: Array = beta / (alpha + 1)
        variance: Array = jnp.where(
            alpha > 2.0,
            lax.pow(beta, 2) / (lax.pow(alpha - 1, 2) * (alpha - 2)),
            jnp.inf,
        )
        std: Array = jnp.sqrt(variance)
        skewness: Array = jnp.where(
            alpha > 3.0, 4 * jnp.sqrt(alpha - 2) / (alpha - 3), jnp.nan
        )
        kurtosis: Array = jnp.where(
            alpha > 4.0, 6 * (5 * alpha - 11) / ((alpha - 3) * (alpha - 4)), jnp.nan
        )
        return self._scalar_transform(
            {
                "mean": mean,
                "mode": mode,
                "variance": variance,
                "std": std,
                "skewness": skewness,
                "kurtosis": kurtosis,
            }
        )

    # fitting
    def _fit_mle(self, x: Array, lr: float, maxiter: int) -> dict:
        """Fit (alpha, beta) via projected-gradient MLE, initialised at
        the method-of-moments estimates ``alpha0 = 2 + mean(x)^2 / var(x)``,
        ``beta0 = mean(x) * (alpha0 - 1)``."""
        alpha0 = 2 + (x.mean() ** 2) / x.var()
        beta0 = x.mean() * (alpha0 - 1)

        params0: Array = jnp.array([alpha0, beta0])

        res = projected_gradient(
            f=self._mle_objective,
            x0=params0,
            x=x,
            lr=lr,
            maxiter=maxiter,
            projection_method="projection_non_negative",
        )

        alpha, beta = res["x"]
        return self._params_dict(alpha=alpha, beta=beta)  # , res["fun"]

    _supported_methods = frozenset({"mle"})

    def fit(
        self, x: ArrayLike, lr: float = 0.1, maxiter: int = 100, name: str | None = None
    ) -> "IG":
        r"""Fit the Inverse Gamma distribution to data via **numerical**
        MLE (projected gradient on the negative log-likelihood).

        Args:
            x: Input data to fit.
            lr: Learning rate for optimization.
            maxiter: Maximum number of iterations.
            name: Optional custom name for the fitted instance.

        Returns:
            IG: A fitted ``IG`` instance.
        """
        x = _univariate_input(x)[0]
        return self._fitted_instance(
            self._fit_mle(x=x, lr=lr, maxiter=maxiter), name=name
        )


ig = IG("IG")
