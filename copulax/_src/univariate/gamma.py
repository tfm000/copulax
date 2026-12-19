"""File containing the copulAX implementation of the Gamma distribution."""

from collections.abc import Sequence
from typing import Any, cast

import jax.numpy as jnp
from jax import Array, lax, random, scipy
from jax.typing import ArrayLike

from copulax._src._distributions import Univariate
from copulax._src._utils import _resolve_key
from copulax._src.optimize import projected_gradient
from copulax._src.special import igammainv
from copulax._src.typing import Scalar
from copulax._src.univariate._utils import _univariate_input


class Gamma(Univariate):
    r"""The gamma distribution is a two-parameter continuous family on
    :math:`(0, \infty)` that includes the exponential, Erlang, and
    chi-squared distributions as special cases. The rate parameterisation
    of McNeil et al (2005) is used.

    The PDF is

    .. math::

        f(x | \alpha, \beta) =
            \frac{\beta^{\alpha}}{\Gamma(\alpha)}\,
            x^{\alpha - 1} e^{-\beta x},
        \qquad x > 0

    where :math:`\alpha > 0` is the shape parameter and
    :math:`\beta > 0` is the rate parameter (so the mean is
    :math:`\alpha / \beta`).

    https://en.wikipedia.org/wiki/Gamma_distribution
    """

    alpha: Array | None = None
    beta: Array | None = None

    def __init__(
        self,
        name: str = "Gamma",
        *,
        alpha: Scalar | None = None,
        beta: Scalar | None = None,
    ) -> None:
        """Initialize the Gamma distribution.

        Args:
            name: Display name for the distribution.
            alpha: Shape parameter.
            beta: Rate parameter.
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
        """Create a parameter dictionary from alpha (shape) and beta (rate)."""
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
        """Return the support ``[0, inf)``."""
        return jnp.array([0.0, jnp.inf])

    def _stable_logpdf(self, stability: Scalar, x: ArrayLike, params: dict) -> Array:
        """Compute the numerically stabilized log-PDF of the Gamma distribution."""
        x, xshape = _univariate_input(x)
        alpha, beta = self._params_to_tuple(params)

        logpdf: Array = (
            alpha * jnp.log(beta + stability)
            - lax.lgamma(alpha)
            + (alpha - 1) * jnp.log(x)
            - beta * x
        )
        return logpdf.reshape(xshape)

    def cdf(self, x: ArrayLike, params: dict | None = None) -> Array:
        """Compute the CDF via the regularized incomplete gamma function."""
        params = self._resolve_params(params)
        x, xshape = _univariate_input(x)
        alpha, beta = self._params_to_tuple(params)
        cdf: Array = scipy.special.gammainc(a=alpha, x=beta * x)
        return self._enforce_support_on_cdf(x=x, cdf=cdf.reshape(xshape), params=params)

    # ppf
    def _ppf(self, q: ArrayLike, params: dict, *args: Any, **kwargs: Any) -> Array:
        """Compute the percent-point function (inverse CDF) via ``igammainv``."""
        alpha, beta = self._params_to_tuple(params)
        return igammainv(a=alpha, p=q) / beta

    # sampling
    def rvs(
        self, size: tuple | Scalar, params: dict | None = None, key: Array | None = None
    ) -> Array:
        """Generate random variates from the Gamma distribution.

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
        alpha, beta = self._params_to_tuple(params)
        # ``jax.random`` canonicalises a bare integer size at runtime, but
        # its ``Shape`` alias only spells the sequence form, so the scalar
        # half of the documented ``tuple | Scalar`` contract needs the cast.
        unscales_rvs: Array = random.gamma(
            key, shape=cast(Sequence[int], size), a=alpha
        )
        return unscales_rvs / beta

    # stats
    def stats(self, params: dict | None = None) -> dict:
        """Compute distribution statistics (mean, mode, variance, std,
        skewness, kurtosis)."""
        params = self._resolve_params(params)
        alpha, beta = self._params_to_tuple(params)
        mean: Array = alpha / beta
        mode: Array = jnp.where(alpha >= 1.0, (alpha - 1) / beta, 0.0)
        variance: Array = alpha / (beta**2)
        std: Array = jnp.sqrt(variance)
        skewness: Array = 2.0 / jnp.sqrt(alpha)
        kurtosis: Array = 6.0 / alpha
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
    @staticmethod
    def _sample_moments(x: Array) -> tuple:
        """Method-of-moments (alpha, beta) under the rate parameterisation:
        ``beta = mean(x) / var(x)``, ``alpha = mean(x) * beta``."""
        eps: float = 1e-8
        m: Array = jnp.maximum(x.mean(), eps)
        v: Array = jnp.maximum(x.var(), eps)
        beta0: Array = m / v
        alpha0: Array = m * beta0
        return alpha0, beta0

    def _fit_mle(self, x: Array, lr: float, maxiter: int) -> dict:
        """Fit alpha and beta via projected gradient MLE."""
        alpha0, beta0 = self._sample_moments(x)
        params0: Array = jnp.array([alpha0, beta0])

        res = projected_gradient(
            f=self._mle_objective,
            x0=params0,
            projection_method="projection_non_negative",
            x=x,
            lr=lr,
            maxiter=maxiter,
        )
        alpha, beta = res["x"]
        return self._params_dict(alpha=alpha, beta=beta)  # , res['fun']

    _supported_methods = frozenset({"mle"})

    def fit(
        self, x: ArrayLike, lr: float = 0.1, maxiter: int = 100, name: str | None = None
    ) -> "Gamma":
        r"""Fit the Gamma distribution to data via **numerical** MLE
        (projected gradient on the negative log-likelihood).

        Args:
            x (ArrayLike): The input data to fit the distribution to.
            lr (float): Learning rate for the fitting process.
            maxiter (int): Maximum number of iterations for the fitting process.
            name (str): Optional custom name for the fitted instance.

        Returns:
            Gamma: A fitted ``Gamma`` instance.
        """
        x = _univariate_input(x)[0]
        return self._fitted_instance(
            self._fit_mle(x=x, lr=lr, maxiter=maxiter), name=name
        )


gamma = Gamma("Gamma")
