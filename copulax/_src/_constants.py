"""Numerical constants held as NumPy sources and converted at each call.

No module of the library makes a JAX array when it is imported. An array made
then takes the floating-point precision JAX has at that moment and keeps it:
a program that calls ``jax.config.update("jax_enable_x64", True)`` after
``import copulax`` would compute with single-precision constants, and one that
switches 64-bit mode off after the import would receive double-precision
arrays in a single-precision session.

A constant is held instead as a NumPy float64 array or a Python float, under a
name ending ``_SRC``, and the function that reads it converts it with
:func:`as_working_float`. The conversion happens when the function runs, or
when :func:`jax.jit` traces it, so the constant has the precision of the
session at that time. No converted array is kept between calls: one made
inside a trace must not outlive it.

Where rounding the double-precision source to single precision would not give
the bits a single-precision session computes (a product of two tables, for
example), the reader converts each source and repeats the operation in the
working dtype instead.
"""

import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike


def as_working_float(source: ArrayLike) -> Array:
    """Convert a constant's source to the session's default floating dtype.

    The dtype is :func:`jax.numpy.result_type` of ``float`` at the time of the
    call: ``float64`` when 64-bit mode is on and ``float32`` otherwise. It is
    never taken from the inputs of the calling function, so a ``float32``
    input in a 64-bit session meets ``float64`` constants and is promoted by
    them.

    Parameters
    ----------
    source : ArrayLike
        The constant's source: a NumPy float64 array, a NumPy float64 scalar or
        a Python float.

    Returns
    -------
    Array
        ``source`` rounded to the session's default floating dtype, with the
        shape of ``source``.

    Examples
    --------
    >>> import numpy as np
    >>> from copulax._src._constants import as_working_float
    >>> as_working_float(np.log(2.0)).dtype in ("float32", "float64")
    True
    """
    return jnp.asarray(source, dtype=jnp.result_type(float))
