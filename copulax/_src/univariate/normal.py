"""File containing the copulAX implementation of the normal distribution."""

from collections.abc import Sequence
from typing import Any, cast

import jax.numpy as jnp
from jax import Array, lax, random
from jax.scipy import special
from jax.typing import ArrayLike

from copulax._src._distributions import Univariate
from copulax._src._utils import _resolve_key
from copulax._src.typing import Scalar
from copulax._src.univariate._utils import _univariate_input


class Normal(Univariate):
    r"""The normal / Gaussian distribution is a continuous 'bell shaped' 2
    parameter family.

    The normal distribution is defined as:

    .. math::

        f(x|\mu, \sigma) = \frac{1}{\sqrt{2\pi\sigma^2}}
            \exp\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)

    where :math:`\mu` is the mean and :math:`\sigma` the standard deviation
    of the data.

    https://en.wikipedia.org/wiki/Normal_distribution
    """

    mu: Array | None = None
    sigma: Array | None = None

    def __init__(
        self,
        name: str = "Normal",
        *,
        mu: Scalar | None = None,
        sigma: Scalar | None = None,
    ) -> None:
        """Initialize the Normal distribution.

        Args:
            name: Display name for the distribution.
            mu: Location parameter (mean). If provided, stored on the instance.
            sigma: Scale parameter (standard deviation). If provided,
                stored on the instance.
        """
        super().__init__(name)
        self.mu = jnp.asarray(mu, dtype=float).reshape(()) if mu is not None else None
        self.sigma = (
            jnp.asarray(sigma, dtype=float).reshape(()) if sigma is not None else None
        )

    @property
    def _stored_params(self) -> dict | None:
        """Return stored parameters if all are set, else None."""
        if self.mu is None or self.sigma is None:
            return None
        return self._params_dict(self.mu, self.sigma)

    @classmethod
    def _params_dict(cls, mu: Scalar, sigma: Scalar) -> dict:
        """Create a parameter dictionary from mu and sigma values."""
        d: dict = {"mu": mu, "sigma": sigma}
        return cls._args_transform(d)

    def _params_to_tuple(self, params: dict) -> tuple:
        """Extract (mu, sigma) from the parameter dictionary."""
        params = self._args_transform(params)
        return params["mu"], params["sigma"]

    def example_params(self, *args: Any, **kwargs: Any) -> dict:
        r"""Example parameters for the normal distribution.

        This is a two parameter family, with the normal / gaussian being
        defined by its mean and standard deviation.
        """
        return self._params_dict(mu=0.0, sigma=1.0)

    @classmethod
    def _standardise_params(cls, params: dict) -> dict:
        r"""Return parameters for a unit-variance, zero-mean Normal.

        For :math:`X \sim \mathcal{N}(\mu, \sigma^2)`:
        :math:`\mathbb{E}[X] = \mu` and :math:`\mathrm{Var}[X] = \sigma^2`.
        Setting both targets gives the closed-form trivial standardisation
        ``μ = 0``, ``σ = 1`` — the supplied ``params`` are therefore not
        consulted (the standardised Normal has *no* free fitting
        parameters). Provided for symmetry with the rest of the residual
        whitelist used by :mod:`copulax.timeseries`, where every
        distribution exposes ``_standardise_params`` so the time-series
        fit objective can compose the standardisation with the residual
        log-density without dispatching on residual class.

        Args:
            params: Ignored — kept for API uniformity.

        Returns:
            ``{"mu": 0.0, "sigma": 1.0}`` as JAX scalars.
        """
        del params  # standardised Normal has no free shape parameters
        return cls._params_dict(
            mu=jnp.asarray(0.0, dtype=float),
            sigma=jnp.asarray(1.0, dtype=float),
        )

    @classmethod
    def _support(cls, *args: Any, **kwargs: Any) -> Array:
        """Return the support ``[-inf, inf]``."""
        return jnp.array([-jnp.inf, jnp.inf])

    def logpdf(self, x: ArrayLike, params: dict | None = None) -> Array:
        """Compute the log probability density function.

        Args:
            x: Input values at which to evaluate the log-PDF.
            params: Distribution parameters. Uses stored parameters if None.

        Returns:
            Log-PDF values with the same shape as ``x``.
        """
        params = self._resolve_params(params)
        x, xshape = _univariate_input(x)
        mu, sigma = self._params_to_tuple(params)

        const: Array = -0.5 * jnp.log(2 * jnp.pi)
        c: Array = lax.sub(const, jnp.log(sigma))
        e: Array = lax.div(lax.pow(lax.sub(x, mu), 2), 2 * lax.pow(sigma, 2))
        logpdf: Array = lax.sub(c, e)
        return self._enforce_support_on_logpdf(
            x=x, logpdf=logpdf.reshape(xshape), params=params
        )

    def logcdf(self, x: ArrayLike, params: dict | None = None) -> Array:
        """Compute the log cumulative distribution function.

        Args:
            x: Input values at which to evaluate the log-CDF.
            params: Distribution parameters. Uses stored parameters if None.

        Returns:
            Log-CDF values with the same shape as ``x``.
        """
        params = self._resolve_params(params)
        x, xshape = _univariate_input(x)
        mu, sigma = self._params_to_tuple(params)

        z: Array = lax.div(lax.sub(x, mu), sigma)
        logcdf: Array = special.log_ndtr(z)
        return logcdf.reshape(xshape)

    def cdf(self, x: ArrayLike, params: dict | None = None) -> Array:
        """Compute the cumulative distribution function.

        Args:
            x: Input values at which to evaluate the CDF.
            params: Distribution parameters. Uses stored parameters if None.

        Returns:
            CDF values with the same shape as ``x``.
        """
        params = self._resolve_params(params)
        x, xshape = _univariate_input(x)
        mu, sigma = self._params_to_tuple(params)

        z: Array = lax.div(lax.sub(x, mu), sigma)
        cdf: Array = special.ndtr(z)
        return self._enforce_support_on_cdf(x=x, cdf=cdf.reshape(xshape), params=params)

    # ppf
    def _ppf(self, q: ArrayLike, params: dict, *args: Any, **kwargs: Any) -> Array:
        """Compute the percent-point function (inverse CDF) via ``ndtri``.

        Args:
            q: Input quantiles at which to evaluate the PPF.
            params: Distribution parameters. Uses stored parameters if None.

        Returns:
            PPF values with the same shape as ``q``.
        """
        mu, sigma = self._params_to_tuple(params)
        z: Array = jnp.asarray(special.ndtri(q), dtype=float)
        return lax.add(mu, lax.mul(sigma, z))

    # sampling
    def rvs(
        self,
        size: tuple | Scalar,
        params: dict | None = None,
        key: Array | None = None,
    ) -> Array:
        """Generate random variates from the normal distribution.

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

        Returns:
            Array of random samples.
        """
        params = self._resolve_params(params)
        key = _resolve_key(key)
        mu, sigma = self._params_to_tuple(params)
        # ``jax.random`` canonicalises a bare integer size at runtime, but
        # its ``Shape`` alias only spells the sequence form, so the scalar
        # half of the documented ``tuple | Scalar`` contract needs the cast.
        return random.normal(key=key, shape=cast(Sequence[int], size)) * sigma + mu

    # stats
    def stats(self, params: dict | None = None) -> dict:
        params = self._resolve_params(params)
        mu, sigma = self._params_to_tuple(params)
        return self._scalar_transform(
            {
                "mean": mu,
                "median": mu,
                "mode": mu,
                "variance": lax.pow(sigma, 2),
                "std": sigma,
                "skewness": 0.0,
                "kurtosis": 0.0,
            }
        )

    # fitting
    _supported_methods = frozenset({"mle"})

    def fit(
        self, x: ArrayLike, *args: Any, name: str | None = None, **kwargs: Any
    ) -> "Normal":
        r"""Fit the distribution to data via **closed-form** MLE:
        ``μ̂ = mean(x)``, ``σ̂ = std(x)``.

        The closed-form estimator takes no tuning parameters.

        Args:
            x: Input data to fit.
            name: Optional custom name for the fitted instance.

        Returns:
            Normal: A fitted ``Normal`` instance.
        """
        x = _univariate_input(x)[0]
        mu: Array = x.mean()
        sigma: Array = x.std()
        return self._fitted_instance(self._params_dict(mu=mu, sigma=sigma), name=name)


normal = Normal("Normal")
