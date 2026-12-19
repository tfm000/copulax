Getting Started
===============

Installation
------------

CopulAX is available on PyPI:

.. code-block:: bash

   pip install copulax

To install with documentation build dependencies:

.. code-block:: bash

   pip install copulax[docs]

To reproduce the development environment of the maintainers, clone the repository and
install the exact versions recorded in the committed ``uv.lock`` with
`uv <https://docs.astral.sh/uv/>`_:

.. code-block:: bash

   uv sync --frozen --extra dev

Documentation
-------------

- Read the Docs: https://copulax.readthedocs.io/en/latest/
- API Reference: https://copulax.readthedocs.io/en/latest/api/index.html

Requirements
------------

- Python >= 3.11 (3.11 to 3.14 are supported)
- JAX >= 0.4.38
- equinox >= 0.13.0
- optax >= 0.2.4
- quadax >= 0.2.8
- interpax >= 0.3.7
- matplotlib >= 3.9.2

Quick Start
-----------

Univariate fitting
^^^^^^^^^^^^^^^^^^

.. code-block:: python

   import jax.random as jr
   from copulax.univariate import univariate_fitter, normal

   key = jr.PRNGKey(0)

   # Fit a normal distribution
   data = jr.normal(key, shape=(500,))
   fitted = normal.fit(data)
   print(fitted.stats())

   # Automatic distribution selection
   best_idx, results = univariate_fitter(data)

Multivariate fitting
^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   import jax.random as jr
   from copulax.multivariate import mvt_normal

   key = jr.PRNGKey(1)
   data = jr.normal(key, shape=(500, 3))
   fitted = mvt_normal.fit(data)
   samples = fitted.rvs(size=50)  # random on every call; see "Random keys"

Copula fitting
^^^^^^^^^^^^^^

.. code-block:: python

   import jax.random as jr
   from copulax.copulas import gaussian_copula

   key = jr.PRNGKey(2)
   data = jr.normal(key, shape=(500, 3))
   fitted = gaussian_copula.fit(data)
   samples = fitted.rvs(size=50)  # random on every call; see "Random keys"

Archimedean copulas
^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   from copulax.copulas import clayton_copula
   from copulax import get_random_key

   # a fresh random key (see "Random keys" below); the same call with
   # key=jax.random.key(seed) would make the sample reproducible
   key = get_random_key()

   # sample from a Clayton copula
   params = clayton_copula.example_params(dim=3)
   u = clayton_copula.copula_rvs(size=200, params=params, key=key)

   # evaluate copula CDF, PDF and log-PDF
   cdf = clayton_copula.copula_cdf(u, params=params)
   pdf = clayton_copula.copula_pdf(u, params=params)

   # fit a copula to uniform data
   fitted = clayton_copula.fit_copula(u)

   # model selection with AIC / BIC
   aic = clayton_copula.aic(u, params=params)
   bic = clayton_copula.bic(u, params=params)

Random keys
^^^^^^^^^^^

A call that samples (``rvs``, ``sample``, ``copula_rvs``, ``copula_sample``,
a time-series forecast by simulation) takes an optional ``key``. With no key
the sample is random on every call, so two calls return different values.
Pass ``key=jax.random.key(seed)`` to make a sample reproducible: the same key
gives the same sample. ``copulax.get_random_key()`` returns such a key made
fresh from the operating system, for the case where the key is wanted by
itself.

.. code-block:: python

   import jax
   from copulax.univariate import normal

   params = {"mu": 0.0, "sigma": 1.0}
   a = normal.rvs(size=(100,), params=params)  # different on every call
   b = normal.rvs(size=(100,), params=params, key=jax.random.key(0))
   c = normal.rvs(size=(100,), params=params, key=jax.random.key(0))  # b == c

Inside a JAX transformation (``jax.jit``, ``jax.vmap``, ``jax.grad`` and the
``jax.lax`` control-flow functions) a key must be passed. A transformed
function is traced once, and a key made inside it would be a constant of the
recorded computation: every later call, every row of a ``vmap`` and every
iteration of a loop would draw the same values. A call with ``key=None`` there
raises ``ValueError``, and so does ``copulax.get_random_key()``. Make the key
outside, pass it in, and split it where several draws are needed.

.. code-block:: python

   # jax.jit: the key is an argument
   @jax.jit
   def draw(key):
       return normal.rvs(size=(100,), params=params, key=key)

   x = draw(jax.random.key(0))

.. code-block:: python

   # jax.vmap: one key per batch member
   keys = jax.random.split(jax.random.key(0), 8)
   draws = jax.vmap(lambda k: normal.rvs(size=(100,), params=params, key=k))(keys)

.. code-block:: python

   # jax.lax.fori_loop (and scan, while_loop): a new key from each index
   def step(i, total):
       k = jax.random.fold_in(jax.random.key(0), i)
       return total + normal.rvs(size=(100,), params=params, key=k).sum()

   total = jax.lax.fori_loop(0, 5, step, 0.0)

.. code-block:: python

   # jax.grad: the key is made outside and closed over
   key = jax.random.key(0)
   g = jax.grad(lambda mu: normal.rvs(size=(100,), params={"mu": mu, "sigma": 1.0},
                                      key=key).mean())(0.0)

Preprocessing — DataScaler
^^^^^^^^^^^^^^^^^^^^^^^^^^

``DataScaler`` is a jittable, autodiff-compatible affine rescaler with
support for z-score, min-max, robust, and max-abs methods.  It accepts
arbitrary n-dimensional input (axis 0 is the sample axis) and is
serialisable to ``.cpx`` via the same ``copulax.load`` entry point used
for distributions.

.. code-block:: python

   import jax.random as jr
   from copulax.multivariate import mvt_normal
   from copulax.preprocessing import DataScaler

   key = jr.PRNGKey(3)
   data = jr.normal(key, shape=(500, 3))

   # Fit the scaler and transform in one step
   scaler, data_scaled = DataScaler("zscore").fit_transform(data)

   # Round-trip
   data_back = scaler.inverse_transform(data_scaled)

   # Save / load
   scaler.save("my_scaler.cpx")
   import copulax
   loaded_scaler = copulax.load("my_scaler.cpx")

Saving and loading distributions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Fitted distributions can be saved to disk and loaded back in a later
session.  All distribution types — univariate, multivariate, and copula
— are supported.  Files use the ``.cpx`` format and are cross-platform
(Windows, macOS, Linux).

.. code-block:: python

   import copulax
   from copulax.univariate import normal

   # Fit and save
   fitted = normal.fit(data)
   fitted.save("my_model.cpx")

   # Load (same or different session)
   loaded = copulax.load("my_model.cpx")
   loaded.logpdf(data)  # identical output

The ``name`` keyword on ``load`` lets you rename the instance on load:

.. code-block:: python

   loaded = copulax.load("my_model.cpx", name="production_model")

Copulas (including their fitted marginals) are saved and loaded in
exactly the same way:

.. code-block:: python

   from copulax.copulas import gaussian_copula

   fitted_cop = gaussian_copula.fit(data)
   fitted_cop.save("copula_model.cpx")
   loaded_cop = copulax.load("copula_model.cpx")

Testing efficiently
-------------------

The full test suite can take time. During development, run only affected tests
and prefer single test functions while iterating.

.. code-block:: bash

   # specific test function
   pytest copulax/tests/test_copulas_mv.py::TestCopulaFitting::test_fit_returns_valid_params -v

   # affected file only
   pytest copulax/tests/test_copulas_mv.py -v -m "not slow"

.. code-block:: powershell

   # keep an append-only log while iterating
   pytest copulax/tests/test_copulas_mv.py -v -m "not slow" *>&1 `
     | Tee-Object -FilePath copula_test_results.txt -Append
