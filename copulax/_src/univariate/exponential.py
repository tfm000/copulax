"""File containing the copulAX implementation of the exponential distribution."""

from collections.abc import Sequence
from typing import Any, cast

import jax.numpy as jnp
from jax import Array, random
from jax.typing import ArrayLike

from copulax._src._distributions import Univariate
from copulax._src._utils import _resolve_key
from copulax._src.typing import Scalar
from copulax._src.univariate._utils import _univariate_input


class Exponential(Univariate):
    r"""The exponential distribution is a continuous distribution that
    describes the time between events in a Poisson process.

    The exponential distribution is defined as:

    .. math::

        f(x|\lambda) = \lambda e^{-\lambda x}

    where :math:`\lambda` is the rate parameter of the distribution.

    https://en.wikipedia.org/wiki/Exponential_distribution
    """

    lamb: Array | None = None

    def __init__(
        self, name: str = "Exponential", *, lamb: Scalar | None = None
    ) -> None:
        """Initialize the Exponential distribution.

        Args:
            name: Display name for the distribution.
            lamb: Rate parameter (lambda). If provided, stored on the instance.
        """
        super().__init__(name)
        self.lamb = (
            jnp.asarray(lamb, dtype=float).reshape(()) if lamb is not None else None
        )

    @property
    def _stored_params(self) -> dict | None:
        """Return stored parameters if all are set, else None."""
        if self.lamb is None:
            return None
        return self._params_dict(self.lamb)

    @classmethod
    def _params_dict(cls, lamb: Scalar) -> dict:
        """Create a parameter dictionary from the rate value."""
        d: dict = {"lamb": lamb}
        return cls._args_transform(d)

    def _params_to_tuple(self, params: dict) -> tuple:
        """Convert a parameter dictionary to a tuple of parameters."""
        return (params["lamb"],)

    def example_params(self, *args: Any, **kwargs: Any) -> dict:
        r"""Return example parameters for the distribution.

        This is a single parameter family defined by the rate parameter
        lambda.
        """
        return self._params_dict(lamb=1.0)

    @classmethod
    def _support(cls, *args: Any, **kwargs: Any) -> Array:
        r"""Return the support of the distribution."""
        return jnp.array([0.0, jnp.inf])

    def logpdf(self, x: ArrayLike, params: dict | None = None) -> Array:
        r"""Compute the log probability density function.

        Args:
            x: Input values at which to evaluate the log-PDF.
            params: Distribution parameters. Uses stored parameters if None.

        Returns:
            Log-PDF values with the same shape as ``x``.
        """
        params = self._resolve_params(params)
        x, xshape = _univariate_input(x)
        lamb = self._params_to_tuple(params)[0]

        logpdf: Array = jnp.log(lamb) - lamb * x
        return self._enforce_support_on_logpdf(
            x=x, logpdf=logpdf.reshape(xshape), params=params
        )

    def cdf(self, x: ArrayLike, params: dict | None = None) -> Array:
        r"""Compute the cumulative distribution function.

        Args:
            x: Input values at which to evaluate the CDF.
            params: Distribution parameters. Uses stored parameters if None.

        Returns:
            CDF values with the same shape as ``x``.
        """
        params = self._resolve_params(params)
        x, xshape = _univariate_input(x)
        lamb = self._params_to_tuple(params)[0]

        cdf: Array = 1 - jnp.exp(-lamb * x)
        return self._enforce_support_on_cdf(x=x, cdf=cdf.reshape(xshape), params=params)

    # ppf
    def _ppf(self, q: ArrayLike, params: dict, *args: Any, **kwargs: Any) -> Array:
        r"""Compute the percent point function (inverse CDF).

        Args:
            q: Input quantiles at which to evaluate the PPF.
            params: Distribution parameters. Uses stored parameters if None.

        Returns:
            PPF values with the same shape as ``q``.
        """
        params = self._resolve_params(params)
        q, qshape = _univariate_input(q)
        lamb = self._params_to_tuple(params)[0]

        ppf: Array = -jnp.log1p(-q) / lamb
        return ppf.reshape(qshape)

    # sampling
    def rvs(
        self,
        size: tuple | Scalar,
        params: dict | None = None,
        key: Array | None = None,
    ) -> Array:
        r"""Generate random variates from the exponential distribution
        via inverse transform sampling.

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
        # ``jax.random`` canonicalises a bare integer size at runtime, but
        # its ``Shape`` alias only spells the sequence form, so the scalar
        # half of the documented ``tuple | Scalar`` contract needs the cast.
        uniform_samples = random.uniform(key=key, shape=cast(Sequence[int], size))
        return self.ppf(uniform_samples, params=params)

    # stats
    def stats(self, params: dict | None = None) -> dict:
        params = self._resolve_params(params)
        lamb = self._params_to_tuple(params)[0]

        mean = 1 / lamb
        median = jnp.log(2) / lamb
        mode = 0.0
        variance = 1 / (lamb**2)
        skewness = 2.0
        kurtosis = 6.0
        return self._scalar_transform(
            {
                "mean": mean,
                "median": median,
                "mode": mode,
                "variance": variance,
                "skewness": skewness,
                "kurtosis": kurtosis,
            }
        )

    # fitting
    _supported_methods = frozenset({"mle"})

    def fit(
        self, x: ArrayLike, *args: Any, name: str | None = None, **kwargs: Any
    ) -> "Exponential":
        r"""Fit the distribution to data using maximum likelihood estimation.

        Args:
            x: Input data to fit.
            name: Optional name for the fitted distribution instance.

        Returns:
            A new Exponential instance with fitted parameters.
        """
        x = _univariate_input(x)[0]
        x_positive = jnp.where(x >= 0, x, jnp.nan)
        lamb_hat = 1 / jnp.mean(x_positive)  # MLE for lambda is 1/mean
        return self._fitted_instance(self._params_dict(lamb=lamb_hat), name=name)


exponential = Exponential("Exponential")
