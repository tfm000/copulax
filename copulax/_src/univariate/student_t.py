"""File containing the copulAX implementation of the student-T distribution."""

from collections.abc import Sequence
from typing import Any, cast

import jax.numpy as jnp
from jax import Array, lax, random
from jax.scipy import special
from jax.typing import ArrayLike

from copulax._src._distributions import Univariate
from copulax._src._utils import _resolve_key
from copulax._src.optimize import projected_gradient
from copulax._src.special import stdtr
from copulax._src.typing import Scalar
from copulax._src.univariate._utils import _univariate_input


class StudentT(Univariate):
    r"""The Student's t distribution is a three-parameter continuous family
    that generalises the normal by allowing heavier tails; as
    :math:`\nu \to \infty` the density converges to the normal. The
    location-scale form adopted here is standard in quantitative finance
    (McNeil et al 2005).

    The PDF is

    .. math::

        f(x | \nu, \mu, \sigma) =
            \frac{\Gamma\!\left((\nu + 1)/2\right)}
                 {\sqrt{\nu \pi}\, \sigma\, \Gamma(\nu / 2)}
            \left(1 + \frac{1}{\nu}
                \left(\frac{x - \mu}{\sigma}\right)^2\right)^{-(\nu + 1)/2}

    where :math:`\nu > 0` is the degrees of freedom (controlling tail
    weight; the :math:`k`-th moment exists only for :math:`k < \nu`),
    :math:`\mu \in \mathbb{R}` is the location, and :math:`\sigma > 0` is
    the scale.

    https://en.wikipedia.org/wiki/Student%27s_t-distribution
    """

    nu: Array | None = None
    mu: Array | None = None
    sigma: Array | None = None

    def __init__(
        self,
        name: str = "Student-T",
        *,
        nu: Scalar | None = None,
        mu: Scalar | None = None,
        sigma: Scalar | None = None,
    ) -> None:
        """Initialize the Student-T distribution.

        Args:
            name: Display name for the distribution.
            nu: Degrees of freedom parameter.
            mu: Location parameter.
            sigma: Scale parameter.
        """
        super().__init__(name)
        self.nu = jnp.asarray(nu, dtype=float).reshape(()) if nu is not None else None
        self.mu = jnp.asarray(mu, dtype=float).reshape(()) if mu is not None else None
        self.sigma = (
            jnp.asarray(sigma, dtype=float).reshape(()) if sigma is not None else None
        )

    @property
    def _stored_params(self) -> dict | None:
        """Return stored parameters if all are set, else None."""
        if self.nu is None or self.mu is None or self.sigma is None:
            return None
        return {"nu": self.nu, "mu": self.mu, "sigma": self.sigma}

    @classmethod
    def _params_dict(cls, nu: Scalar, mu: Scalar, sigma: Scalar) -> dict:
        """Create a parameter dictionary from nu, mu, and sigma values."""
        d: dict = {"nu": nu, "mu": mu, "sigma": sigma}
        return cls._args_transform(d)

    def _params_to_tuple(self, params: dict) -> tuple:
        """Extract (nu, mu, sigma) from the parameter dictionary."""
        params = self._args_transform(params)
        return params["nu"], params["mu"], params["sigma"]

    def example_params(self, *args: Any, **kwargs: Any) -> dict:
        return self._params_dict(nu=2.5, mu=0.0, sigma=1.0)

    @classmethod
    def _standardise_params(cls, params: dict) -> dict:
        r"""Return parameters for a unit-variance, zero-mean Student-T.

        For :math:`X \sim t_\nu(\mu, \sigma)`:
        :math:`\mathbb{E}[X] = \mu` (for :math:`\nu > 1`) and
        :math:`\mathrm{Var}[X] = \sigma^2 \cdot \nu / (\nu - 2)` (for
        :math:`\nu > 2`).  Setting :math:`\mathbb{E}[X] = 0`,
        :math:`\mathrm{Var}[X] = 1` yields the closed form

        .. math::

            \mu_\mathrm{std}    = 0,
            \qquad
            \sigma_\mathrm{std} = \sqrt{\frac{\nu - 2}{\nu}},
            \qquad \nu > 2.

        The free fitting parameter under this standardisation is just
        :math:`\nu`; ``μ`` and ``σ`` are derived.  Variance only exists
        for :math:`\nu > 2`, so callers that may briefly visit
        :math:`\nu \le 2` during optimisation should reparameterise
        :math:`\nu = 2 + \varepsilon + \mathrm{softplus}(\mathrm{raw}_\nu)`
        upstream — the floor here keeps :math:`\sigma_\mathrm{std}^2`
        finite under traced execution but degenerates the
        log-likelihood, which is correct since variance does not
        exist there.

        Args:
            params: Parameter dict; only ``nu`` is consulted.

        Returns:
            ``{"nu": nu, "mu": 0.0, "sigma": sigma_std}``.
        """
        params = cls._args_transform(params)
        nu = params["nu"]
        nu_minus_two = jnp.maximum(nu - 2.0, 1e-12)
        nu_safe = jnp.maximum(nu, 1e-12)
        sigma_std = jnp.sqrt(nu_minus_two / nu_safe)
        return cls._params_dict(
            nu=nu,
            mu=jnp.asarray(0.0, dtype=float),
            sigma=sigma_std,
        )

    @classmethod
    def _support(cls, *args: Any, **kwargs: Any) -> Array:
        """Return the support ``[-inf, inf]``."""
        return jnp.array([-jnp.inf, jnp.inf])

    def _stable_logpdf(self, stability: Scalar, x: ArrayLike, params: dict) -> Array:
        """Compute the numerically stabilized log-PDF of the Student-T distribution."""
        x, xshape = _univariate_input(x)
        nu, mu, sigma = self._params_to_tuple(params)

        z: Array = lax.div(lax.sub(x, mu), sigma)

        const: Array = (
            special.gammaln(0.5 * (nu + 1))
            - special.gammaln(0.5 * nu)
            - 0.5 * lax.log(stability + (nu * jnp.pi))
            - lax.log(sigma + stability)
        )
        e: Array = lax.mul(
            lax.log(stability + lax.add(1.0, lax.div(lax.pow(z, 2.0), nu))),
            -0.5 * (nu + 1),
        )
        logpdf = lax.add(const, e)
        return logpdf.reshape(xshape)

    def cdf(
        self,
        x: ArrayLike,
        params: dict | None = None,
    ) -> Array:
        """Compute the cumulative distribution function via ``stdtr``.

        Args:
            x: Input values at which to evaluate the CDF.
            params: Distribution parameters. Uses stored parameters if None.

        Returns:
            CDF values with the same shape as ``x``.
        """
        params = self._resolve_params(params)
        x, xshape = _univariate_input(x)
        nu, mu, sigma = self._params_to_tuple(params)

        t = lax.div(lax.sub(x, mu), sigma)
        cdf = stdtr(nu, t)
        return self._enforce_support_on_cdf(x=x, cdf=cdf.reshape(xshape), params=params)

    # sampling
    def rvs(
        self, size: tuple | Scalar, params: dict | None = None, key: Array | None = None
    ) -> Array:
        """Generate random variates from the Student-T distribution.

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
        nu, mu, sigma = self._params_to_tuple(params)
        # ``jax.random`` canonicalises a bare integer size at runtime, but
        # its ``Shape`` alias only spells the sequence form, so the scalar
        # half of the documented ``tuple | Scalar`` contract needs the cast.
        z: Array = random.t(key=key, df=nu, shape=cast(Sequence[int], size))
        return lax.add(lax.mul(z, sigma), mu)

    # stats
    def stats(self, params: dict | None = None) -> dict:
        """Statistics conditional on degrees of freedom ``nu``; NaN where undefined."""
        params = self._resolve_params(params)
        nu, mu, sigma = self._params_to_tuple(params)
        mean: Array = jnp.where(nu > 1, mu, jnp.nan)
        variance: Array = jnp.where(nu > 2, sigma**2 * nu / (nu - 2), jnp.nan)
        std: Array = jnp.sqrt(variance)
        skewness: Array = jnp.where(nu > 3, 0.0, jnp.nan)
        kurtosis: Array = jnp.where(nu > 4, 6 / (nu - 4), jnp.inf)
        kurtosis = jnp.where(nu <= 2, jnp.nan, kurtosis)

        return self._scalar_transform(
            {
                "mean": mean,
                "median": mu,
                "mode": mu,
                "variance": variance,
                "std": std,
                "skewness": skewness,
                "kurtosis": kurtosis,
            }
        )

    # fitting
    @staticmethod
    def _sample_moments(x: Array) -> tuple:
        """Compute method-of-moments initial estimates for (nu, mu, sigma).

        Uses sample mean, variance, and excess kurtosis to invert the
        analytical moment expressions:
            mu = mean(x)
            nu = 4 + 6 / kurtosis   (when kurtosis > 0)
            sigma = std(x) * sqrt((nu - 2) / nu)
        """
        mu0 = jnp.mean(x)
        s2 = jnp.var(x)
        # Excess kurtosis (Fisher) — unbiased estimator
        m4 = jnp.mean((x - mu0) ** 4)
        kurt = m4 / (s2**2) - 3.0
        # Invert kurtosis = 6 / (nu - 4) => nu = 4 + 6 / kurt
        nu0 = jnp.where(kurt > 0.05, 4.0 + 6.0 / kurt, 10.0)
        nu0 = jnp.clip(nu0, 4.0, 100.0)
        sigma0 = jnp.sqrt(s2 * (nu0 - 2.0) / nu0)
        return nu0, mu0, sigma0

    def _fit_mle(self, x: Array, lr: float, maxiter: int) -> dict:
        """Fit all three parameters via projected gradient MLE."""
        eps = 1e-8
        constraints: tuple = (
            jnp.array([[eps, -jnp.inf, eps]]).T,
            jnp.array([[jnp.inf, jnp.inf, jnp.inf]]).T,
        )

        projection_options: dict = {"lower": constraints[0], "upper": constraints[1]}
        nu0, mu0, sigma0 = self._sample_moments(x)
        params0: Array = jnp.array([nu0, mu0, sigma0])

        res = projected_gradient(
            f=self._mle_objective,
            x0=params0,
            projection_method="projection_box",
            projection_options=projection_options,
            x=x,
            lr=lr,
            maxiter=maxiter,
        )
        nu, mu, sigma = res["x"]

        return self._params_dict(nu=nu, mu=mu, sigma=sigma)

    def _ldmle_objective(
        self,
        params_arr: Array,
        x: Array,
        sample_mean: Scalar,
        sample_var: Scalar,
    ) -> Array:
        """LDMLE objective that optimizes nu, with mu fixed to the sample
        mean and sigma pinned to sqrt(sample_var * (nu - 2) / nu)."""
        nu = params_arr.squeeze()
        sigma = jnp.sqrt(sample_var * (nu - 2) / nu)
        return self._mle_objective(params_arr=jnp.array([nu, sample_mean, sigma]), x=x)

    def _fit_ldmle(self, x: Array, lr: float, maxiter: int) -> dict:
        """Fit via low-dimensional MLE, fixing mu to the sample mean."""
        eps = 1e-8
        constraints: tuple = (
            jnp.array([[2 + eps]]).T,
            jnp.array([[jnp.inf]]).T,
        )

        projection_options: dict = {"lower": constraints[0], "upper": constraints[1]}
        nu0, mu0, _sigma0 = self._sample_moments(x)
        params0: Array = jnp.array([nu0])

        sample_mean: Array = mu0
        sample_var: Array = x.var()
        res = projected_gradient(
            f=self._ldmle_objective,
            x0=params0,
            projection_method="projection_box",
            projection_options=projection_options,
            x=x,
            sample_mean=sample_mean,
            sample_var=sample_var,
            lr=lr,
            maxiter=maxiter,
        )
        nu = res["x"]
        sigma = jnp.sqrt(sample_var * (nu - 2) / nu)

        return self._params_dict(nu=nu, mu=sample_mean, sigma=sigma)

    _supported_methods = frozenset({"mle", "ldmle"})

    def fit(
        self,
        x: ArrayLike,
        method: str = "ldmle",
        lr: float = 0.1,
        maxiter: int = 100,
        name: str | None = None,
    ) -> "StudentT":
        r"""Fit the distribution to the input data via numerical MLE.

        Note:
            If you intend to jit wrap this function, ensure that
            ``method`` is a static argument.

        Args:
            x (ArrayLike): The input data to fit the distribution to.
            method (str): The fitting method to use.  One of:
                ``'mle'`` — full maximum likelihood estimation;
                ``'ldmle'`` — low-dimensional maximum likelihood
                estimation.  Defaults to ``'ldmle'``.
            lr (float): Learning rate for the fitting process.
            maxiter (int): Maximum number of iterations for the fitting
                process.
            name (str): Optional custom name for the fitted instance.

        Returns:
            StudentT: A fitted ``StudentT`` instance.

        Raises:
            ValueError: If ``method`` is not one of the accepted
                strings listed above.
        """
        self._check_method(method)
        x = _univariate_input(x)[0]
        if method == "mle":
            return self._fitted_instance(
                self._fit_mle(x, lr=lr, maxiter=maxiter), name=name
            )
        elif method == "ldmle":
            return self._fitted_instance(
                self._fit_ldmle(x, lr=lr, maxiter=maxiter), name=name
            )
        else:
            raise ValueError(
                f"Unknown Student-T fit method {method!r}. "
                f"Expected one of: {sorted(self._supported_methods)}."
            )


student_t = StudentT("Student-T")
