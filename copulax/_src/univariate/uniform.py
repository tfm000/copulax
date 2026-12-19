"""File containing the copulAX implementation of the continuous uniform
distribution."""

from collections.abc import Sequence
from typing import Any, cast

import jax.numpy as jnp
from jax import Array, lax, random
from jax.typing import ArrayLike

from copulax._src._distributions import Univariate
from copulax._src._utils import _resolve_key
from copulax._src.typing import Scalar
from copulax._src.univariate._utils import _univariate_input


class Uniform(Univariate):
    r"""The continuous uniform distribution.

    The continuous uniform distribution is defined as:

    .. math::

        f(x|a, b) = \frac{1}{b - a}

    where :math:`a` is the lower bound of the distribution and :math:`b` is the
    upper bound.
    """

    a: Array | None = None
    b: Array | None = None

    def __init__(
        self,
        name: str = "Uniform",
        *,
        a: Scalar | None = None,
        b: Scalar | None = None,
    ) -> None:
        """Initialize the Uniform distribution.

        Args:
            name: Display name for the distribution.
            a: Lower bound of the interval.
            b: Upper bound of the interval.
        """
        super().__init__(name)
        self.a = jnp.asarray(a, dtype=float).reshape(()) if a is not None else None
        self.b = jnp.asarray(b, dtype=float).reshape(()) if b is not None else None

    @property
    def _stored_params(self) -> dict | None:
        """Return stored parameters if all are set, else None."""
        if self.a is None or self.b is None:
            return None
        return {"a": self.a, "b": self.b}

    @classmethod
    def _params_dict(cls, a: Scalar, b: Scalar) -> dict:
        """Create a parameter dictionary from lower bound ``a`` and upper
        bound ``b``."""
        d: dict = {"a": a, "b": b}
        return cls._args_transform(d)

    @classmethod
    def _params_to_tuple(cls, params: dict) -> tuple:
        """Extract (a, b) from the parameter dictionary."""
        params = cls._args_transform(params)
        return params["a"], params["b"]

    def example_params(self, *args: Any, **kwargs: Any) -> dict:
        return self._params_dict(a=0.0, b=1.0)

    @classmethod
    def _support(cls, params: dict) -> Array:
        """Return the support ``[a, b]`` from the given parameters."""
        a, b = cls._params_to_tuple(params)
        return jnp.array([a, b])

    def logpdf(self, x: ArrayLike, params: dict | None = None) -> Array:
        """Compute the log probability density function.

        Returns ``log(1 / (b - a))`` inside the support, ``-inf`` outside.
        """
        params = self._resolve_params(params)
        x, xshape = _univariate_input(x)
        a, b = self._params_to_tuple(params)

        log_pdf: Array = -jnp.log(lax.sub(b, a))
        log_pdf = jnp.where(jnp.logical_and(x >= a, x <= b), log_pdf, -jnp.inf)
        return log_pdf.reshape(xshape)

    def logcdf(self, x: ArrayLike, params: dict | None = None) -> Array:
        """Compute the log cumulative distribution function."""
        params = self._resolve_params(params)
        return jnp.log(self.cdf(x=x, params=params))

    def cdf(self, x: ArrayLike, params: dict | None = None) -> Array:
        """Compute the cumulative distribution function."""
        params = self._resolve_params(params)
        x, xshape = _univariate_input(x)
        a, b = self._params_to_tuple(params)

        cdf: Array = (x - a) / (b - a)
        return self._enforce_support_on_cdf(x=x, cdf=cdf.reshape(xshape), params=params)

    # ppf
    def _ppf(self, q: ArrayLike, params: dict, *args: Any, **kwargs: Any) -> Array:
        """Compute the percent-point function (inverse CDF) via linear interpolation."""
        q, qshape = _univariate_input(q)
        a, b = self._params_to_tuple(params)

        ppf_values: Array = lax.add(a, lax.mul(q, lax.sub(b, a)))
        ppf_values = jnp.where(jnp.logical_and(q >= 0, q <= 1), ppf_values, jnp.nan)
        return ppf_values.reshape(qshape)

    # sampling
    def rvs(
        self,
        size: tuple | Scalar,
        params: dict | None = None,
        key: Array | None = None,
    ) -> Array:
        """Generate random variates from the uniform distribution.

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
            Array of random samples in ``[a, b)``.
        """
        params = self._resolve_params(params)
        key = _resolve_key(key)
        a, b = self._params_to_tuple(params)
        # ``jax.random`` canonicalises a bare integer size at runtime, but
        # its ``Shape`` alias only spells the sequence form, so the scalar
        # half of the documented ``tuple | Scalar`` contract needs the cast.
        return random.uniform(
            key=key, shape=cast(Sequence[int], size), minval=a, maxval=b
        )

    # stats
    def stats(self, params: dict | None = None) -> dict:
        """Compute distribution statistics (mean, median, variance, std,
        skewness, kurtosis)."""
        params = self._resolve_params(params)
        a, b = self._params_to_tuple(params)

        mean: Array = (a + b) / 2
        variance: Array = lax.pow(b - a, 2) / 12
        std: Array = jnp.sqrt(variance)
        return self._scalar_transform(
            {
                "mean": mean,
                "median": mean,
                "variance": variance,
                "std": std,
                "skewness": 0.0,
                "kurtosis": -6 / 5,
            }
        )

    # fitting
    _supported_methods = frozenset({"mle"})

    def fit(
        self, x: ArrayLike, *args: Any, name: str | None = None, **kwargs: Any
    ) -> "Uniform":
        r"""Fit the distribution to data via **closed-form** MLE:
        ``â = min(x)``, ``b̂ = max(x)``.

        The closed-form estimator takes no tuning parameters.

        Args:
            x: Input data to fit.
            name: Optional custom name for the fitted instance.

        Returns:
            Uniform: A fitted ``Uniform`` instance.
        """
        x = _univariate_input(x)[0]
        a: Array = jnp.min(x)
        b: Array = jnp.max(x)
        return self._fitted_instance(self._params_dict(a=a, b=b), name=name)


uniform = Uniform("Uniform")
