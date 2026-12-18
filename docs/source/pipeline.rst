==================
Analysis Pipelines
==================

.. _pipeline:

The Pipeline class provides a simple pythonic interface for doing analyses. In
general, a Pipeline is simply a set of likelihood and theory codes, optionally
with a set of (non-flat) priors.

The main way in which a pipeline can be initialized, is to simply pass a list
of components, e.g.:

.. code-block:: python

    like = cuneifit.Likelihood(...)
    theory = cuneifit.Theory(...)
    pipeline = cuneifit.Pipeline(like, theory)

If the likelihood and theory code both depend on some set of parameters, then
the pipeline object will automatically manage these parameters internally, and
expose only the parameters that are of interest. For example, if the theory
code requires some cosmological parameters, and the likelihood requires some
calibration factors, then the full set of parameters might be

.. code-block:: python

    >>> pipeline.parameters
    ["ombh2", "omch2", "H0", "cal90", "cal150"]

Passing a vector like :code:`theta = [0.022, 0.117, 67.5, 1.03, 0.992]` will
automatically be split up and sorted in the correct order for each of the
components.


Including Priors
================

Prior contributions can be included in two ways. For flat priors (or prior
bounds) on parameters, see the section on :ref:`parameter bounds <bounding>`
below.

For priors without hard bounds, you can add your own informative priors to a
pipeline by use of the :code:`Prior` class. These priors can easily be added
using the :ref:`Prior <priors>` class listed below.


Defaults
--------

Certain likelihood and theory codes may come with their own informative prior
contributions. In these cases, that component will have them added to their
own :code:`default_priors` member. Setting this value to :code:`None` before
creating the pipeline will remove these priors.


Fixing Parameters
=================

If a likelihood or theory component relies on some parameters that you would
prefer to keep fixed during your analysis, then you can call the
:code:`restrict` function with a dictionary of parameters and their values. For
example, if you would like to keep both calibration parameters in the previous
example fixed to unity throughout the analysis, then you could do:

.. code-block:: python

    >>> pipeline.parameters
    ["ombh2", "omch2", "H0", "cal90", "cal150"]
    >>> pipeline.restrict({"cal90": 1.0, "cal150": 1.0})
    >>> pipeline.parameters
    ["ombh2", "omch2", "H0"]

Any of the functions from now on will only take these parameters as inputs, and
the *restricted* parameters will always be kept at the given fiducial values,
with their derivatives not propagated. A future call to :code:`restrict` will
**overwrite** the settings from previous calls.


Defaults
--------

Certain likelihoods or theory codes may come with their own defaults for fixed
parameters. The optional flag :code:`include_defaults` (default: :code:`True`)
will enable/disable the inclusion of these defaults. You can have a look at
the full set of defaults using the :code:`pipeline.get_default_restrictions()`
function, which will return a dictionary with the default fixed parameters in
it.

Any user-provided fixed parameters take precedence over the default fixed
parameters, so the user can overwrite these numbers if they so choose, without
having to worry about having to deal with the other defaults.


Bounded Parameters
==================

.. _bounding:

Hard parameter bounds are non-differentiable and can thus interfere with the
auto-differentiation of parameters. It is not uncommon however, that a
parameter is bounded by some definition or physical limit.

In this case, you want to set **parameter bounds**, rather than imposing some
non-differentiable prior on the parameter. Cuneifit pipelines handle these
bounds internally by transforming parameters through smooth functions.

The function :code:`Pipeline.bound()` works the same as the
:code:`Pipeline.restrict()` function we discussed before, except that the
dictionary now includes :code:`(a,b)` tuples of lower and upper bounds. Setting
either (or both) of these values to :code:`None` will flag the parameter as
unbounded on either side, for example to impose a positivity prior.

Functions that include a :code:`bounded: bool` parameter will allow the user
to explicitly include or ignore the bounding contribution. For example, a
Fisher estimate will compute the Fisher matrix in the bounded parameter space,
then compute the Jacobian to transform it into a physical Fisher estimate. The
result may differ when switching this flag on or of, as a Fisher estimate
computed near a boundary may be affected by this parameter transform.


Defaults
--------

Certain likelihoods or theory codes may come with their own defaults for
bounded parameters. The optional flag :code:`include_defaults` (default:
:code:`True`) will enable/disable the inclusion of these defaults. You can have
a look at the full set of defaults using the
:code:`pipeline.get_default_bounds()` function, which will return a dictionary
with the default bounds on parameters in it.

If multiple components, or the user, provide bounds on the same parameters,
then those bounds are combined. For example, setting a positivity prior on a
parameter that is already bounded from above will combine these into a bound
:code:`(0, b)`.


Computing log-posteriors
========================

The pipeline has three main functions, to compute the log-likelihood, log-prior,
and log-posterior, with the latter being simply the sum of the first two. We
can trivially compute these:

.. code-block:: python

    >>> logp = pipeline.logposterior(theta)


Autodifferentiation
-------------------

The functions provided are all auto-differentiable through jax. For example, we
can compute the log-posterior at some point :math:`\theta`, but we can also
use jax to compute the gradient :math:`\nabla_\theta \ln P`

.. code-block:: python

    >>> logp = pipeline.logposterior(theta)
    >>> grad = jax.grad(pipeline.logposterior)
    >>> dlogp = grad(theta)

This function :code:`grad` will now be a :math:`\mathbb{R}^n \to \mathbb{R}^n`
function that gives the gradient of the log-posterior.

We can also access the model jacobians: for each likelihood, the data will be
somehow modelled by a function :math:`\mu(\theta)`, and this function is
differentiable and we can access its jacobian :math:`\mathbf{J}_\mu(\theta)`,
either manually or through the pipeline:

.. code-block:: python

    >>> jac = jax.jacfwd(like.get_model)
    >>> jacs = pipeline.get_jacobians()

Here, the function `jac` might depend on some computation products that need
to be manually added into the full jacobian, while the pipeline automatically
includes them: the final :code:`jacs` return value is a list of functions that
directly compute the full model jacobian.


Fisher forecasting
------------------

The use of autodifferentiation is clear when trying to compute fisher forecasts:
mathematically, the fisher matrix at some fiducial :math:`\theta` equals
:math:`\mathbf{F}_{ij} = -\partial^2 \ln P / \partial \theta_i \partial \theta_j|_{\theta}`.
Using autodifferentiation, we could simply evaluate the Hessian of the
log-posterior function, and in theory you can compute this easily as:

.. code-block:: python

    H = jax.hessian(pipeline.logposterior)
    F = -H(theta)

However, for some likelihood forms, the fisher matrix might be simpler to
compute. For example, for a Gaussian likelihood, the fisher matrix can be
approximated as :math:`\mathbf{F} = -\mathbf{J} \mathbf{\Sigma}^{-1} \mathbf{J}`,
where :math:`\mathbf{J}` is the model Jacobian. As such, a built-in
:code:`fisher` function exists that might optimize the full fisher computation:

.. code-block:: python

    F = pipeline.fisher(theta)

Note that a lot of these functions cache some results as well: calling them the
first time will make jax propagate derivatives, but the results are then jit
compiled and stored internally, re-using them the next function call.


.. rubric:: Module overview

.. autoclass:: cuneifit.pipeline.Pipeline
    :members:
    :exclude-members: minimize, sample, recompute_bound_functions, coordinate_transform


Prior Contributions
===================

.. _priors:


.. autoclass:: cuneifit.prior.Prior
    :members:
