r"""The eight interval maps of quadax, held in the library.

Four forward maps carry a point ``t`` of ``[-1, 1]`` to a point ``x`` of an
interval ``[a, b]`` that is finite, half-infinite or the whole real line, and
return it together with the derivative ``w = dx/dt``.  Four inverse maps carry
a point ``x`` of the interval back to ``t``.  ``MAPFUNS`` and ``MAPFUNS_INV``
list the forward and the inverse maps, and the position of a map in its list
is the bitmask of the interval, ``isinf(a) + 2 * isinf(b)``:

* 0: ``a`` and ``b`` finite, ``_map_linear``;
* 1: ``a = -inf``, ``_map_ninfb``;
* 2: ``b = +inf``, ``_map_ainf``;
* 3: both infinite, ``_map_ninfinf``.

The functions and the two lists are copied unchanged from ``quadax.utils`` of
quadax 0.2.13 (``quadax/utils.py``, lines 25 to 82: ``_map_linear`` to
``MAPFUNS_INV``): the names, the order of the arguments, the order of the
operations inside every expression and the docstrings are the source's.  The
one addition is the return annotation on each ``def`` line, which the
repository's type checker requires and which changes no value.  An expression
written in another order would give the same number only up to rounding, and
the values the library computes through these maps are held to the last bit,
so nothing in them is rewritten.  They are held here so that the library's
values do not depend on a private module of another package, whose later
releases move or change them.  quadax is distributed under the MIT licence
reproduced in the attribution block at the bottom of this file.
"""

import jax
import jax.numpy as jnp


def _map_linear(
    t: jax.Array, a: jax.Array, b: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Map a point t in [-1, 1] to x in [a, b]."""
    c = (b - a) / 2
    d = (b + a) / 2
    x = d + c * t
    w = c * jnp.ones_like(t)
    return x.squeeze(), w.squeeze()


def _map_linear_inv(x: jax.Array, a: jax.Array, b: jax.Array) -> jax.Array:
    """Map a point x in [a, b] to t in [-1, 1]."""
    c = (b - a) / 2
    d = (b + a) / 2
    t = (x - d) / c
    return t.squeeze()


def _map_ninfinf(
    t: jax.Array, a: jax.Array, b: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Map a point t in [-1, 1] to x in [-inf, inf]."""
    x = jnp.tan(t * jnp.pi / 2)
    w = jnp.pi / 2 / jnp.cos(jnp.pi * t / 2) ** 2
    return x.squeeze(), w.squeeze()


def _map_ninfinf_inv(x: jax.Array, a: jax.Array, b: jax.Array) -> jax.Array:
    """Map a point x in [-inf, inf] to t in [-1, 1]."""
    t = jnp.arctan(x) / (jnp.pi / 2)
    return t.squeeze()


def _map_ainf(t: jax.Array, a: jax.Array, b: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Map a point t in [-1, 1] to x in [a, inf]."""
    x = a - 1 + 2 / (1 - t)
    w = 2 / (1 - t) ** 2
    return x.squeeze(), w.squeeze()


def _map_ainf_inv(x: jax.Array, a: jax.Array, b: jax.Array) -> jax.Array:
    """Map a point x in [a, inf] to t in [-1, 1]."""
    t = (a - x + 1) / (a - x - 1)
    return t.squeeze()


def _map_ninfb(t: jax.Array, a: jax.Array, b: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Map a point t in [-1, 1] to x in [-inf, b]."""
    x = b + 1 - 2 / (t + 1)
    w = 2 / (t + 1) ** 2
    return x.squeeze(), w.squeeze()


def _map_ninfb_inv(x: jax.Array, a: jax.Array, b: jax.Array) -> jax.Array:
    """Map a point x in [-inf, b] to t in [-1, 1]."""
    t = (x - b + 1) / (b - x + 1)
    return t.squeeze()


MAPFUNS = [_map_linear, _map_ninfb, _map_ainf, _map_ninfinf]
MAPFUNS_INV = [_map_linear_inv, _map_ninfb_inv, _map_ainf_inv, _map_ninfinf_inv]


__all__ = ["MAPFUNS", "MAPFUNS_INV"]


# =====================================================================
# Attribution
# =====================================================================
# The functions and lists above are copied unchanged from
# ``quadax.utils`` (quadax 0.2.13, ``quadax/utils.py``).  quadax is
# distributed under the MIT licence reproduced below; its condition
# that the copyright notice and the permission notice be included in
# all copies or substantial portions of the Software is met here.
#
# MIT License
#
# Copyright (c) 2020 Daniel Dudt, Rory Conlin, Dario Panici, Egemen Kolemen
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
