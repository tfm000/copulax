"""Correlation and covariance matrix estimation with optional denoising.

Provides 12 correlation estimators (4 base methods x 3 denoising
variants) and corresponding pseudo-covariance estimators, plus random
PSD matrix generation utilities.

Public API:
    corr              — correlation matrix estimation
    cov               — covariance matrix estimation
    random_correlation — generate a random valid correlation matrix
    random_covariance  — generate a random valid covariance matrix
"""

from collections.abc import Callable
from itertools import combinations
from typing import Any

import equinox as eqx
import jax.numpy as jnp
import jax.scipy.stats as stats
from jax import Array, dtypes, jit, lax, random, vmap
from jax.typing import ArrayLike

from copulax._src._utils import _resolve_key
from copulax._src.typing import Scalar
from copulax._src.univariate._utils import _univariate_input


class Correlation(eqx.Module):
    r"""Class for computing correlation matrices."""

    # Standard correlation matrix implementations
    def _ensure_valid(self, A: Array) -> Array:
        """Enforce symmetry and unit diagonal on a correlation matrix."""
        lower_triangular: Array = jnp.tril(A)
        return jnp.fill_diagonal(
            lower_triangular + lower_triangular.T, 1.0, inplace=False
        )

    def pearson(self, x: Array) -> Array:
        r"""Pearson correlation matrix."""
        pearson: Array = jnp.corrcoef(x, rowvar=False)
        return self._ensure_valid(pearson)

    def spearman(self, x: Array) -> Array:
        r"""Spearman-rank correlation matrix."""
        ranks: Array = stats.rankdata(x, axis=0)
        return self.pearson(ranks)

    @staticmethod
    def _kendall_limbs(n: int) -> tuple[int, int] | None:
        r"""Return how the counts of Kendall's tau are summed at sample size ``n``.

        Every count of :meth:`_kendall_counts` is a sum over the rows of a
        per-row count in :math:`[0, n)`.  Where the number of pairs
        :math:`n (n - 1) / 2` fits the default integer dtype (always with
        64-bit mode on; with it off, for :math:`n \le 65{,}536`) each count
        is summed as it is.  Otherwise each per-row count is split into
        limbs of ``width`` bits, ``width`` the largest with
        :math:`n (2^{width} - 1)` no larger than the largest default
        integer, so that the sum of each limb over the rows is exact.

        Parameters
        ----------
        n : int
            The sample size, a Python integer.

        Returns
        -------
        tuple of (int, int) or None
            ``None`` where the counts fit the default integer dtype;
            otherwise the limb width and the number of limbs, enough limbs
            to hold :math:`n - 1`.
        """
        largest = int(jnp.iinfo(dtypes.canonicalize_dtype(jnp.int64)).max)
        if n * (n - 1) // 2 <= largest:
            return None
        width = 1
        while n * ((1 << (width + 1)) - 1) <= largest:
            width += 1
        number = -(-(n - 1).bit_length() // width)
        return width, number

    @staticmethod
    @jit
    def _kendall_counts(x_col: Array, y_col: Array) -> tuple[Array, ...]:
        r"""Count the pairs, the tied pairs and the discordant pairs of two columns.

        Knight's (1966) algorithm, in sorts and searches of static shape.
        The rows are ordered by ``x`` and then by ``y``.  The pairs tied in
        ``x`` are found from the runs of equal ``x`` in that order, the pairs
        tied in both from the runs of equal ``(x, y)``.  A pair not tied in
        ``x`` is discordant exactly when ``y`` falls from the earlier row to
        the later one, so the discordant pairs are the strict inversions of
        ``y`` in that order.  They are counted bottom-up, by merging sorted
        blocks of doubling width: in each pass, every element of a right
        block counts the elements of its left block that are greater (a
        binary search), and the pair of blocks is then sorted into one.
        The merge leaves ``y`` sorted, and the pairs tied in ``y`` are found
        from its runs.

        Each count is the sum over the rows of a per-row count in
        :math:`[0, n)`: for :math:`n_0`, the number of earlier rows; for a
        tie count, the number of earlier rows in the row's run; for the
        discordant pairs, the number of earlier rows with a greater ``y``.

        Parameters
        ----------
        x_col, y_col : Array
            The two columns, of shape ``(n,)``.  A missing or infinite
            value leaves the counts meaningless; the caller returns NaN for
            them.

        Returns
        -------
        tuple of Array
            ``(n0, n1, n2, n3, discordant)``: the number of pairs
            :math:`n (n - 1) / 2`, the pairs tied in ``x``, the pairs tied
            in ``y``, the pairs tied in both, and the pairs ordered one way
            in ``x`` and the other way in ``y``.  Where
            :meth:`_kendall_limbs` returns ``None`` each is a 0-d array of
            the default integer dtype.  Otherwise each is a 1-D array of
            its exact limb sums, low limb first: the count equals
            ``sum(sums[k] * 2**(width * k))``.

        Notes
        -----
        The time is :math:`O(n \log^2 n)`: one sort of the rows, then
        :math:`\lceil \log_2 n \rceil` passes, each a binary search per
        element and a sort of each pair of blocks.  The memory is
        :math:`O(n)`.
        """
        n = x_col.shape[0]
        layout = Correlation._kendall_limbs(n)
        index = jnp.arange(n)

        def total(per_row: Array) -> Array:
            """Sum per-row counts exactly: as they are, or limb by limb."""
            if layout is None:
                return jnp.sum(per_row)
            width, number = layout
            mask = (1 << width) - 1
            return jnp.stack(
                [jnp.sum((per_row >> (width * k)) & mask) for k in range(number)]
            )

        def run_positions(*columns: Array) -> Array:
            """Return each row's position in its run of equal sorted rows."""
            starts = index == 0
            for column in columns:
                starts = starts | jnp.concatenate(
                    [starts[:1], column[1:] != column[:-1]]
                )
            return index - lax.cummax(jnp.where(starts, index, 0))

        # the rows ordered by x, then by y
        xs, ys = lax.sort((x_col, y_col), num_keys=2)

        # strict inversions of ys, per element, by a bottom-up merge; the
        # padding at the end is no smaller than any value, so it is never
        # counted as greater than an element and adds no inversion
        size = 1 << max(1, (n - 1).bit_length())
        if jnp.issubdtype(ys.dtype, jnp.floating):
            fill = jnp.inf
        else:
            fill = jnp.iinfo(ys.dtype).max
        values = jnp.concatenate([ys, jnp.full(size - n, fill, ys.dtype)])
        above = jnp.zeros(size, index.dtype)
        block = 1
        while block < size:
            pairs = values.reshape(-1, 2, block)
            # method="scan" keeps the search linear in memory: "compare_all"
            # would form a (block, block) array for every pair of blocks
            not_above = vmap(
                lambda a, v: jnp.searchsorted(a, v, side="right", method="scan")
            )(pairs[:, 0], pairs[:, 1])
            above = (
                above.reshape(-1, 2, block)
                .at[:, 1]
                .add((block - not_above).astype(above.dtype))
            )
            values, above = lax.sort(
                (pairs.reshape(-1, 2 * block), above.reshape(-1, 2 * block)),
                dimension=1,
                num_keys=1,
            )
            values, above = values.reshape(-1), above.reshape(-1)
            block *= 2

        n0 = total(index)
        n1 = total(run_positions(xs))
        n2 = total(run_positions(values[:n]))
        n3 = total(run_positions(xs, ys))
        discordant = total(above)
        return n0, n1, n2, n3, discordant

    @staticmethod
    @jit
    def _kendall_pair_vectorized(x_col: Array, y_col: Array) -> Array:
        r"""Compute Kendall's tau-a of a pair of variables.

        The statistic is

        .. math::

            \tau_a = \frac{2}{n (n - 1)} \sum_{i < j}
            \operatorname{sign}(x_i - x_j) \operatorname{sign}(y_i - y_j)
            = \frac{S}{n_0},
            \qquad S = n_0 - n_1 - n_2 + n_3 - 2 n_d,

        with :math:`n_0 = n (n - 1) / 2` the number of pairs, :math:`n_1`,
        :math:`n_2` and :math:`n_3` the pairs tied in ``x``, in ``y`` and
        in both, and :math:`n_d` the discordant pairs
        (:meth:`_kendall_counts`).  It is tau-a: a pair tied in either
        column adds nothing to :math:`S` and stays in the denominator, so
        ties pull the value towards zero, and a constant column gives 0.

        The counts are exact integers.  :math:`S` is formed from them as
        ``n0 - n1 - n2 + n3 - nd - nd``, each step a count of pairs that
        fits the default integer dtype, converted once to the result dtype,
        multiplied by 2 and divided by :math:`n (n - 1)`.  With 64-bit mode
        off and :math:`n > 65{,}536`, where :math:`n_0` passes the largest
        32-bit integer, the counts arrive as exact limb sums; they are
        carried into base :math:`2^{width}` digits, and :math:`S` is formed
        digit by digit in integers and carried again, so that it is exact.
        It is then rounded to the result dtype once: its 26 leading bits are
        kept, the last of them set when any bit below them is set (rounding
        to odd), and the conversion of that integer rounds to nearest.  A
        rounding to odd at two bits more than the target precision,
        followed by a rounding to nearest, is the rounding to nearest of the
        exact value (Boldo and Melquiond, 2008), so the float :math:`S` is
        :math:`S` correctly rounded.  Rounding is monotone, so
        :math:`|S| \le n_0` gives a float :math:`S` no larger in magnitude
        than the rounded :math:`n_0`, and :math:`|\tau_a| \le 1`.  With
        64-bit mode off and :math:`n \ge 46{,}342`, :math:`n (n - 1)` passes
        the largest 32-bit integer and the divisor is that number as a
        float.

        The time is :math:`O(n \log^2 n)` and the memory :math:`O(n)`: no
        array of :math:`n \times n` elements is formed.

        Parameters
        ----------
        x_col, y_col : Array
            The two columns, of shape ``(n,)``.

        Returns
        -------
        Array
            Kendall's tau-a, a scalar of the dtype that promotes the two
            input dtypes with the default float dtype.  It is NaN if either
            column holds a NaN or an infinite value, and NaN (0 / 0) for one
            observation.

        References
        ----------
        S. Boldo and G. Melquiond, "Emulation of FMA and correctly rounded
        sums: proved algorithms using rounding to odd", IEEE Transactions on
        Computers 57(4), 462-471, 2008.
        """
        n = x_col.shape[0]
        result_dtype = jnp.promote_types(
            jnp.promote_types(x_col.dtype, y_col.dtype),
            dtypes.canonicalize_dtype(jnp.float64),
        )
        n0, n1, n2, n3, discordant = Correlation._kendall_counts(x_col, y_col)
        layout = Correlation._kendall_limbs(n)
        if layout is None:
            s = (n0 - n1 - n2 + n3 - discordant - discordant).astype(result_dtype)
        else:
            width, number = layout
            mask = (1 << width) - 1

            def digits(sums: Array) -> list[Array]:
                """Carry limb sums into base 2**width digits, the last unbounded."""
                out = []
                carry = jnp.zeros((), sums.dtype)
                for k in range(number - 1):
                    low = (sums[k] & mask) + carry
                    out.append(low & mask)
                    carry = (sums[k] >> width) + (low >> width)
                out.append(sums[number - 1] + carry)
                return out

            def normalised(signed: list[Array]) -> list[Array]:
                """Carry signed digits so each below the top is in [0, 2**width)."""
                out = []
                carry = jnp.zeros((), signed[0].dtype)
                for digit in signed[:-1]:
                    value = digit + carry
                    out.append(value & mask)
                    # an arithmetic shift: the floor of value / 2**width
                    carry = value >> width
                out.append(signed[-1] + carry)
                return out

            s_digits = normalised(
                [
                    a - b - c + d - e - e
                    for a, b, c, d, e in zip(
                        *(digits(count) for count in (n0, n1, n2, n3, discordant)),
                        strict=True,
                    )
                ]
            )
            # |S| in normalised digits: those of S, or of -S where S < 0
            negative = s_digits[-1] < 0
            magnitude = [
                jnp.where(negative, minus, plus)
                for plus, minus in zip(
                    s_digits, normalised([-digit for digit in s_digits]), strict=True
                )
            ]
            # |S| = high * 2**31 + low, both in [0, 2**31): |S| <= n0 < 2**61;
            # the digits hold disjoint bits, so the pieces add without a carry
            high = jnp.zeros((), magnitude[0].dtype)
            low = jnp.zeros((), magnitude[0].dtype)
            for k, digit in enumerate(magnitude):
                shift = width * k
                if shift >= 31:
                    high = high + (digit << (shift - 31))
                else:
                    high = high + (digit >> (31 - shift))
                    low = low + ((digit & ((1 << (31 - shift)) - 1)) << shift)
            # Round |S| once.  Keep its 26 leading bits and set the last of them
            # when a bit below is set (rounding to odd at two bits more than
            # the 24 of a float32); the conversion of that integer then rounds
            # to nearest as |S| itself would (Boldo and Melquiond, 2008).
            length = jnp.where(high > 0, 31 + (32 - lax.clz(high)), 32 - lax.clz(low))
            dropped = jnp.maximum(length - 26, 0)
            high_dropped = jnp.maximum(dropped - 31, 0)
            low_dropped = jnp.minimum(dropped, 31)
            kept = ((high >> high_dropped) << (31 - low_dropped)) | (low >> low_dropped)
            sticky = (low != (low >> low_dropped) << low_dropped) | (
                high != (high >> high_dropped) << high_dropped
            )
            scale = (1 << jnp.minimum(dropped, 30)).astype(result_dtype) * (
                1 << jnp.maximum(dropped - 30, 0)
            ).astype(result_dtype)
            rounded = (kept | sticky.astype(kept.dtype)).astype(result_dtype) * scale
            s = jnp.where(negative, -rounded, rounded)
        largest = int(jnp.iinfo(dtypes.canonicalize_dtype(jnp.int64)).max)
        divisor: int | float = n * (n - 1)
        if divisor > largest:
            divisor = float(divisor)
        tau = s * 2.0 / divisor
        finite = jnp.all(jnp.isfinite(x_col)) & jnp.all(jnp.isfinite(y_col))
        return jnp.where(finite, tau, jnp.nan)

    def kendall(self, x: Array) -> Array:
        r"""Kendall's tau correlation matrix.

        Each entry off the diagonal is Kendall's tau-a of its two columns
        (:meth:`_kendall_pair_vectorized`): the pairs of rows are not
        visited one by one; the rows are sorted and the tied and discordant
        pairs are counted from the sorted order, in
        :math:`O(n \log^2 n)` time and :math:`O(n)` memory for one pair of
        columns.  All :math:`d (d - 1) / 2` pairs of columns are mapped at
        once with ``vmap``, so the memory of the whole matrix is
        :math:`O(d^2 n)`.

        Parameters
        ----------
        x : Array
            The sample, of shape ``(n, d)``.

        Returns
        -------
        Array
            The ``(d, d)`` matrix, symmetric with a unit diagonal.
        """
        _n, d = x.shape
        indices = jnp.array(list(combinations(range(d), 2)))

        # Pre-extract column pairs: (num_pairs, n)
        cols_i = x[:, indices[:, 0]].T
        cols_j = x[:, indices[:, 1]].T

        taus = vmap(self._kendall_pair_vectorized)(cols_i, cols_j)

        # fill symmetric matrix
        kendall = jnp.eye(d)
        kendall = kendall.at[indices[:, 0], indices[:, 1]].set(taus)
        kendall = kendall.at[indices[:, 1], indices[:, 0]].set(taus)
        return self._ensure_valid(kendall)

    # Alternative correlation matrix implementations
    def pp_kendall(self, x: Array) -> Array:
        """Pseudo-Pearson Kendall correlation matrix.

        Note:
            This assumes that the data is elliptically distributed and
            hence has no skewness. It does however provide a method of
            estimating the correlation matrix when variances/covariances
            are undefined or infinate.
        """
        kendall: Array = self.kendall(x)
        pp_kendall: Array = jnp.sin(0.5 * jnp.pi * kendall)
        return self._ensure_valid(pp_kendall)

    # Rousseeuw and Molenberghs's denoising technique
    def _rm_denoising(self, A: Array, delta: Scalar) -> tuple:
        """Rousseeuw-Molenberghs eigenvalue denoising.

        Replaces non-positive eigenvalues with `delta` to ensure
        positive semi-definiteness.

        Args:
            A: Input matrix.
            delta: Replacement value for non-positive eigenvalues.

        Returns:
            Tuple of (clamped eigenvalues, eigenvectors).
        """
        eigenvalues, eigenvectors = jnp.linalg.eigh(A)
        positive_eigenvalues = jnp.where(eigenvalues > 0.0, eigenvalues, delta)
        return positive_eigenvalues.real, eigenvectors.real

    def _rm_incomplete(self, A: Array, delta: Scalar) -> Array:
        """Rousseeuw-Molenberghs denoising without enforcing unit diagonal."""
        positive_eigenvalues, eigenvectors = self._rm_denoising(A, delta)
        new_A: Array = eigenvectors @ jnp.diag(positive_eigenvalues) @ eigenvectors.T
        return new_A

    def _rm(self, A: Array, delta: Scalar) -> Array:
        """Full Rousseeuw-Molenberghs denoising with valid correlation output.

        Uses diagonal rescaling (Rebonato-Jackel, 1999) to restore unit
        diagonal. This is a congruence transformation (D⁻¹AD⁻¹) which
        is guaranteed to preserve positive semi-definiteness.
        """
        new_A: Array = self._rm_incomplete(A, delta)
        return self._corr_from_cov(new_A)

    def rm_pearson(self, x: Array, delta: Scalar = 1e-5) -> Array:
        """Denoised Pearson correlation matrix via Rousseeuw-Molenberghs."""
        return self._rm(self.pearson(x), delta)

    def rm_spearman(self, x: Array, delta: Scalar = 1e-5) -> Array:
        """Denoised Spearman correlation matrix via Rousseeuw-Molenberghs."""
        return self._rm(self.spearman(x), delta)

    def rm_kendall(self, x: Array, delta: Scalar = 1e-5) -> Array:
        """Denoised Kendall correlation matrix via Rousseeuw-Molenberghs."""
        return self._rm(self.kendall(x), delta)

    def rm_pp_kendall(self, x: Array, delta: Scalar = 1e-5) -> Array:
        """Denoised pseudo-Pearson Kendall matrix via Rousseeuw-Molenberghs."""
        return self._rm(self.pp_kendall(x), delta)

    # Laloux et al.'s denoising technique
    def _laloux(self, x: Array, A: Array, delta: Scalar) -> Array:
        """Laloux et al. random-matrix-theory denoising.

        Eigenvalues inside the Marchenko-Pastur bulk are replaced by
        their mean, while signal eigenvalues above the bulk upper
        bound are preserved.

        Args:
            x: Input data of shape (n, d), used to compute Q = n/d.
            A: Correlation matrix to denoise.
            delta: Floor for non-positive eigenvalues.

        Returns:
            Denoised correlation matrix.
        """
        # performing RM denoising
        positive_eigenvalues, eigenvectors = self._rm_denoising(A, delta)

        # calculating the Bulk
        n, d = x.shape
        Q: Scalar = n / d
        bulk_ub: Array = (1 + jnp.pow(Q, -0.5)) ** 2

        # replacing eigenvalues with mean
        cond: Array = positive_eigenvalues > bulk_ub
        k: Array = jnp.sum(cond)
        denominator: Array = jnp.where(d - k > 0, d - k, 1.0)
        fill_val: Array = (
            jnp.where(~cond, positive_eigenvalues, 0.0).sum() / denominator
        )
        new_eigenvalues: Array = jnp.where(cond, positive_eigenvalues, fill_val)

        # reconstructing the matrix
        laloux: Array = eigenvectors @ jnp.diag(new_eigenvalues) @ eigenvectors.T
        return self._corr_from_cov(laloux)

    def laloux_pearson(self, x: Array, delta: Scalar = 1e-5) -> Array:
        """Denoised Pearson correlation matrix via Laloux et al."""
        return self._laloux(x, self.pearson(x), delta)

    def laloux_spearman(self, x: Array, delta: Scalar = 1e-5) -> Array:
        """Denoised Spearman correlation matrix via Laloux et al."""
        return self._laloux(x, self.spearman(x), delta)

    def laloux_kendall(self, x: Array, delta: Scalar = 1e-5) -> Array:
        """Denoised Kendall correlation matrix via Laloux et al."""
        return self._laloux(x, self.kendall(x), delta)

    def laloux_pp_kendall(self, x: Array, delta: Scalar = 1e-5) -> Array:
        """Denoised pseudo-Pearson Kendall matrix via Laloux et al."""
        return self._laloux(x, self.pp_kendall(x), delta)

    # helper functions
    def _corr_from_cov(self, C: Array) -> Array:
        """Convert covariance matrix to correlation matrix."""
        sigma_inv: Array = 1.0 / jnp.sqrt(jnp.diag(C))
        R: Array = C * jnp.outer(sigma_inv, sigma_inv)
        return R

    def _cov_from_vars(self, vars: Array, R: Array) -> Array:
        """Convert variances and correlation matrix to covariance matrix."""
        # calculating the diagonal matrix of standard deviations
        sigma_diag: Array = jnp.diag(jnp.sqrt(vars.flatten()))

        # returning the implied pseudo covariance matrix
        return sigma_diag @ R @ sigma_diag

    def _cov_from_corr(self, x: ArrayLike, R: Array) -> Array:
        """Convert correlation matrix to covariance matrix."""
        # calculating the variances of the input data
        vars: Array = jnp.var(x, axis=0, ddof=1)
        return self._cov_from_vars(vars=vars, R=R)


_corr: Correlation = Correlation()


def corr(x: ArrayLike, method: str = "pearson", **kwargs: Any) -> Array:
    r"""Compute the correlation matrix of the input data.

    Returns a symmetric, positive semi-definite matrix with unit
    diagonal and entries in [-1, 1].

    Four base estimators are available, each optionally combined with
    one of two eigenvalue-denoising techniques:

    **Base estimators:**

    - ``'pearson'`` — standard linear (Pearson) correlation.
    - ``'spearman'`` — Spearman rank correlation (Pearson applied to
      ranks).
    - ``'kendall'`` — Kendall's tau, a concordance-based rank
      correlation. More robust to outliers than Pearson/Spearman.
    - ``'pp_kendall'`` — pseudo-Pearson Kendall: converts Kendall's
      tau to Pearson via the elliptical identity
      :math:`\rho = \sin(\pi \tau / 2)`. Useful when
      variances/covariances are undefined or infinite (e.g. heavy-
      tailed elliptical distributions).

    **Denoising variants** (prefix + base estimator name):

    - ``'rm_*'`` — Rousseeuw-Molenberghs (1993) denoising. Clamps
      non-positive eigenvalues to ``delta`` (default 1e-5), then
      rescales to restore unit diagonal. Guarantees positive semi-
      definiteness. Use when the raw estimator may produce a non-PSD
      matrix (e.g. Kendall/Spearman on small samples).
    - ``'laloux_*'`` — Laloux et al. (1999) random-matrix-theory
      denoising. Eigenvalues inside the Marchenko-Pastur noise bulk
      are replaced by their mean; signal eigenvalues above the bulk
      upper bound :math:`(1 + \sqrt{d/n})^2` are preserved. Use when
      n/d is moderate and you want to separate signal from sampling
      noise.

    Both denoising methods accept a ``delta`` keyword argument
    (default 1e-5) controlling the eigenvalue floor.

    Args:
        x (ArrayLike): Input data of shape ``(n, d)`` where ``n`` is
            the number of observations and ``d`` is the number of
            variables.
        method (str): Correlation method. One of ``'pearson'``,
            ``'spearman'``, ``'kendall'``, ``'pp_kendall'``,
            ``'rm_pearson'``, ``'rm_spearman'``, ``'rm_kendall'``,
            ``'rm_pp_kendall'``, ``'laloux_pearson'``,
            ``'laloux_spearman'``, ``'laloux_kendall'``,
            ``'laloux_pp_kendall'``.
        **kwargs: Passed to the underlying method (e.g. ``delta``
            for denoised variants).

    Returns:
        Array: Correlation matrix of shape ``(d, d)``.

    Raises:
        ValueError: If ``method`` is not a recognised method name.

    Note:
        If you intend to jit wrap this function, ensure that ``method``
        is a static argument.
    """
    method = method.lower().strip()
    func: Callable | None = getattr(_corr, method, None)
    if func is None:
        raise ValueError(f"Unknown correlation method '{method}'.")
    return func(x=x, **kwargs)


def cov(x: ArrayLike, method: str = "pearson", **kwargs: Any) -> Array:
    r"""Compute the covariance matrix of the input data.

    Constructs the covariance matrix as
    :math:`\Sigma = D \, R \, D` where :math:`R` is the correlation
    matrix from :func:`corr` and :math:`D = \text{diag}(\hat\sigma)`
    is the diagonal matrix of sample standard deviations (``ddof=1``).

    When ``method='pearson'`` this is equivalent to the standard
    sample covariance matrix (i.e. ``numpy.cov(x, rowvar=False)``).
    For non-Pearson methods the result is a *pseudo-covariance*:
    sample variances combined with an alternative correlation
    estimator.

    Args:
        x (ArrayLike): Input data of shape ``(n, d)`` where ``n`` is
            the number of observations and ``d`` is the number of
            variables.
        method (str): Correlation method passed to :func:`corr`.
            See :func:`corr` for available options.
        **kwargs: Passed to :func:`corr` (e.g. ``delta`` for denoised
            variants).

    Returns:
        Array: Covariance matrix of shape ``(d, d)``.

    Raises:
        ValueError: If ``method`` is not a recognised method name.

    Note:
        If you intend to jit wrap this function, ensure that ``method``
        is a static argument.
    """
    # calculating correlation matrix
    corr_matrix: Array = corr(x=x, method=method, **kwargs)

    # returning the implied pseudo covariance matrix
    return _corr._cov_from_corr(x=x, R=corr_matrix)


def random_correlation(size: int, key: Array | None = None) -> Array:
    r"""Generate a random positive-definite correlation matrix.

    Produces a symmetric matrix with unit diagonal, entries in
    [-1, 1], and strictly positive eigenvalues. Useful for testing,
    simulation, and initialisation of multivariate models.

    Uses the factors method: :math:`C = W W^\top + D` where
    :math:`W \sim \text{Uniform}(-1, 1)^{d \times d}` and
    :math:`D` is diagonal with entries in [0, 1]. The PSD matrix
    :math:`C` is then rescaled to a correlation matrix via
    :math:`R_{ij} = C_{ij} / \sqrt{C_{ii} C_{jj}}`.

    Args:
        size (int): Dimension ``d`` of the ``(d, d)`` output matrix.
        key (jax.random.PRNGKey, optional): JAX PRNG key. If ``None``,
            a key is generated automatically.

    Returns:
        Array: Random correlation matrix of shape ``(size, size)``.

    Note:
        If you intend to jit wrap this function, ensure that ``size``
        is a static argument.
    """
    key = _resolve_key(key)
    # generating random covariance matrix
    key, subkey = random.split(key)
    W: Array = random.uniform(key=key, shape=(size, size), minval=-1.0, maxval=1.0)
    D: Array = jnp.diag(
        random.uniform(key=subkey, shape=(size,), minval=0.0, maxval=1.0)
    )
    C: Array = W @ W.T + D

    # converting covariance matrix to correlation matrix
    R: Array = _corr._corr_from_cov(C=C)
    return R


def random_covariance(vars: Array, key: Array | None = None) -> Array:
    r"""Generate a random positive-definite covariance matrix with
    prescribed variances.

    Constructs :math:`\Sigma = D \, R \, D` where :math:`R` is a
    random correlation matrix from :func:`random_correlation` and
    :math:`D = \text{diag}(\sqrt{\text{vars}})`. The diagonal of the
    output equals the input ``vars``.

    Args:
        vars (Array): Variances of each variable. A 1-d array of
            length ``d``; the output shape will be ``(d, d)``.
        key (jax.random.PRNGKey, optional): JAX PRNG key. If ``None``,
            a key is generated automatically.

    Returns:
        Array: Random covariance matrix of shape ``(d, d)``.
    """
    key = _resolve_key(key)
    # we could simply use the same approach as in random_correlation,
    # to generate the covariance matrix C. However, whilst this would
    # be more efficient and would negate the need for the vars argument,
    # the scale of the covariances in C can become large and disjoint
    # from any relevant data distribution.
    vars, _ = _univariate_input(vars)
    R: Array = random_correlation(size=vars.size, key=key)
    return _corr._cov_from_vars(vars=vars, R=R)
