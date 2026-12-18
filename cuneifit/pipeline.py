from functools import partial
import logging
import math
from typing import Callable, Optional

import jax
import jax.numpy as jnp
import jax.scipy as jsc
from jax.sharding import NamedSharding, PartitionSpec
import numpy as np

from .likelihood import Likelihood, GaussianLikelihood
from .prior import Prior
from .theory import Theory


class Pipeline:
    """ Posterior pipeline that automatically manages parameter and product
    dependencies.
    """
    def __init__(self, *components):
        """ Create a pipeline object.

        Parameters
        ----------
        components : list
            A list of components (i.e. Theory and Likelihood objects).
        """
        self.logger = logging.getLogger("pipeline")

        used_components = []
        for comp in components:
            if (isinstance(comp, Prior) or isinstance(comp, Likelihood)
               or isinstance(comp, Theory)):
                used_components.append(comp)
            else:
                raise ValueError(f"What am I to do with {comp}?")

        components = used_components
        self.components = components
        self.theories = [comp for comp in self.components
                         if isinstance(comp, Theory)]
        self.likelihoods = [comp for comp in self.components
                            if isinstance(comp, Likelihood)]
        self.priors = (
            [comp for comp in self.components if isinstance(comp, Prior)]
            + [comp.default_priors
               for comp in self.likelihoods + self.theories
               if comp.default_priors is not None]
        )

        self.parameters_full = list(dict.fromkeys(
            p for comp in self.components for p in comp.parameters
        ))
        self.parameters = self.parameters_full.copy()
        self.theta_default = jnp.array([jnp.nan for _ in self.parameters_full])
        self.free_to_full = jnp.array(range(len(self.parameters)), dtype=int)

        self.prior = None
        for prior in self.priors:
            self.prior = prior + self.prior

        self.prior_indices = jnp.array([])
        self.prior_free_indices = jnp.array([])
        if self.prior is not None:
            self.prior_indices = jnp.array([
                self.parameters_full.index(i) for i in self.prior.parameters
            ], dtype=int)
            self.prior_free_indices = self.prior_indices.copy()

        self.th_indices = [
            jnp.array([
                self.parameters_full.index(i) for i in th.parameters
            ], dtype=int) for th in self.theories
        ]

        self.like_indices = [
            jnp.array([
                self.parameters_full.index(p) for p in like.parameters
            ], dtype=int) for like in self.likelihoods
        ]
        self.like_free_indices = [
            idx.copy() for idx in self.like_indices
        ]

        self.th_jacobians = None
        self.like_jacobians = None
        self.like_models = None

        self.bound({}, include_defaults=True)
        # A small value by which we clip our numbers away from the bounds, to
        # ensure no floating point blowup.
        self.bounds_eps = 1e-6

        self.restrict({}, include_defaults=True)
        self.jeffreys = False

    def bound(self, bounds: dict[str, tuple], include_defaults: bool = True):
        r""" Set bounds on parameters, either one-sided or two-sided.

        If the `bounds` dictionary contains an entry (of the form
        `bounds[p] = (lower, upper)`), then the parameter `p` will be bounded
        on the open range (lower, upper). If either lower or upper (or both)
        is +/- inf or None, then the parameter will be unbounded (either
        one-sided or two-sided unbounded). If an entry is not provided, then
        the parameter will be considered unbounded.

        Boundary effects are included via transformation objects. When asking
        for a Fisher matrix, best-fit minimum, or posterior distribution, the
        Pipeline will perform the a parameter transformation:

        ..code-block :: math

            \theta = \eta \quad \text{if } \theta \text{ is unbounded}, \\
            \theta = a + \log(1 + \exp(\eta - a)) \quad \text{if }
            \theta \in (a, \infty), \\
            \theta = b - \log(1 + \exp(b - \eta)) \quad \text{if }
            \theta \in (-\infty, b), \\
            \theta = a + (b - a) (\tanh((2 \eta - (a + b)) / (b - a)) + 1) / 2
            \quad \text{if } \theta \in (a, b).

        These transformations are chosen so that in the limit where
        :math:`\theta` is far away from a bound, then $\eta \to \theta$ and
        $\partial \eta / \partial \theta \to 1$.

        Parameters
        ----------
        bounds : dict[str, tuple]
            A dictionary of key-value pairs
        include_defaults : bool
            If set (defaults to True), then all Components are first asked
            what their default bounds are, before the user-provided bounds are
            added.

        Notes
        -----
        If multiple components provide bounds on the same parameter, or if the
        user provides bounds on a parameter that is bounded by default, then
        the two bounds are combined into the widest bound that adheres to both.
        E.g., the bounds (0, inf) and (-inf, 1) on the same parameter will be
        combined into a single (0, 1) bound.
        """
        self.bounds = {}
        if include_defaults:
            self.bounds.update(self.get_default_bounds())

        self.bounds.update({
            p: bounds[p] for p in bounds if p in self.parameters_full
        })

        # Clear the Jacobians cache (they should be re-built).
        self.th_jacobians = None
        self.like_jacobians = None
        self.th_models = None

        # Clear the jax cache (forces re-computation of jitted functions).
        jax.clear_caches()

        self.recompute_bound_functions()

    def get_default_bounds(self) -> dict:
        bound = {}
        for component in self.likelihoods + self.theories:
            for p in component.default_bounds:
                xmin, xmax = bound.get(p, (-jnp.inf, jnp.inf))
                ymin, ymax = component.default_bounds[p]

                if ymin is None:
                    ymin = -jnp.inf
                if ymax is None:
                    ymax = jnp.inf

                bound[p] = (max([xmin, ymin]), min([xmax, ymax]))

        return bound

    def recompute_bound_functions(self):
        r""" Recompute the boundary transformation functions. I.e., build the
        functions that transform from an unbounded parameter :math:`\eta` to
        the bounded parameters :math:`\theta`.

        In general, you should not have to call this function, it's called
        internally when it needs to be called.
        """
        def eta_to_theta(eta):
            theta = []
            for i, p in enumerate(self.parameters):
                a, b = map(float, self.bounds.get(p, (-np.inf, np.inf)))

                if math.isinf(a) and math.isinf(b):
                    theta.append(eta[i])
                elif math.isinf(b):
                    theta.append(a + jax.nn.softplus(eta[i] - a))
                elif math.isinf(a):
                    theta.append(b - jax.nn.softplus(b - eta[i]))
                else:
                    m = (a + b) / 2.
                    h = (b - a) / 2.
                    theta.append(
                        a + (b - a) * jax.nn.sigmoid(2. * (eta[i] - m) / h)
                    )
            return jnp.array(theta)

        def theta_to_eta(theta):
            eta = []
            for i, p in enumerate(self.parameters):
                a, b = map(float, self.bounds.get(p, (-np.inf, np.inf)))

                if math.isinf(a) and math.isinf(b):
                    eta.append(theta[i])
                elif math.isinf(b):
                    y = jnp.clip(theta[i] - a, self.bounds_eps, jnp.inf)
                    eta.append(a + y + jnp.log(-jnp.expm1(-y)))
                elif math.isinf(a):
                    y = jnp.clip(b - theta[i], self.bounds_eps, jnp.inf)
                    eta.append(b - y - jnp.log(-jnp.expm1(-y)))
                else:
                    y = jnp.clip(
                        theta[i], a + self.bounds_eps, b - self.bounds_eps
                    )
                    m = (a + b) / 2.
                    h = (b - a) / 2.
                    eta.append(m + h * (jnp.log(y - a) - jnp.log(b - y)) / 2.)

            return jnp.array(eta)

        def dtheta_deta(eta):
            J = []
            for i, p in enumerate(self.parameters):
                a, b = map(float, self.bounds.get(p, (-np.inf, np.inf)))

                if math.isinf(a) and math.isinf(b):
                    J.append(1.)
                elif math.isinf(b):
                    J.append(jax.nn.sigmoid(eta[i] - a))
                elif math.isinf(a):
                    J.append(jax.nn.sigmoid(b - eta[i]))
                else:
                    m = (a + b) / 2.
                    h = (b - a) / 2.
                    s = jax.nn.sigmoid(2. * (eta[i] - m) / h)
                    J.append(4. * s * (1. - s))

            return jnp.array(J)

        def log_jac(eta):
            lJ = 0.
            for i, p in enumerate(self.parameters):
                a, b = map(float, self.bounds.get(p, (-np.inf, np.inf)))

                if math.isinf(a) and math.isinf(b):
                    continue
                elif math.isinf(b):
                    lJ += jax.nn.log_sigmoid(eta[i] - a)
                elif math.isinf(a):
                    lJ += jax.nn.log_sigmoid(b - eta[i])
                else:
                    m = (a + b) / 2.
                    h = (b - a) / 2.
                    s = 2. * (eta[i] - m) / h
                    lJ += (jnp.log(4.) + jax.nn.log_sigmoid(s)
                           + jax.nn.log_sigmoid(-s))

            return lJ

        def log_jac_curv(eta):
            J = []
            for i, p in enumerate(self.parameters):
                a, b = map(float, self.bounds.get(p, (-np.inf, np.inf)))

                if math.isinf(a) and math.isinf(b):
                    J.append(0.)
                elif math.isinf(b):
                    s = jax.nn.sigmoid(eta[i] - a)
                    J.append(s * (1. - s))
                elif math.isinf(a):
                    s = jax.nn.sigmoid(b - eta[i])
                    J.append(s * (1. - s))
                else:
                    m = (a + b) / 2.
                    h = (b - a) / 2.
                    s = jax.nn.sigmoid(2. * (eta[i] - m) / h)
                    J.append(8. * s * (1. - s) / (h ** 2.))

            return jnp.array(J)

        self.eta_to_theta = eta_to_theta
        self.theta_to_eta = theta_to_eta
        self.dtheta_deta = dtheta_deta
        self.log_jac = log_jac
        self.log_jac_curv = log_jac_curv

    def coordinate_transform(self, bounded):
        """ Return the functions related to coordinate transforms, which are
        used when dealing with parameter bounds.

        In general, you should not need to use this function, Cuneifit deals
        with this internally.

        :meta private:
        """
        if bounded:
            return (self.eta_to_theta, self.theta_to_eta, self.log_jac,
                    self.log_jac_curv)

        return (lambda eta: eta, lambda theta: theta, lambda eta: 0,
                lambda eta: jnp.zeros_like(eta))

    def restrict(self, theta_fixed: dict, include_defaults: bool = True):
        """ Mark any set of parameters as "fixed" for gradient computation.

        Sometimes, a set of parameters is degenerate, or too complicated, or
        unnecessary for the computation of the full posterior. In this case,
        *fixing* these parameters will make the Pipeline not request their
        values, and instead use the given fixed values from the last call
        to `restrict`.

        Parameters
        ----------
        theta_fixed : dict
            A dictionary of name-value pairs for parameters that should be kept
            fixed in this analysis.
        include_defaults : bool
            If set, include the default restrictions requested by the
            likelihood and theory codes.
        """
        restrict = {}
        if include_defaults:
            restrict |= self.get_default_restrictions()

        restrict |= theta_fixed

        self.parameters = self.parameters_full.copy()
        for p in restrict:
            self.parameters.remove(p)

        self.theta_default = jnp.array([
            restrict.get(p, jnp.nan) for p in self.parameters_full
        ])
        self.free_to_full = jnp.array([
            self.parameters_full.index(p) for p in self.parameters
        ], dtype=int)
        self.like_free_indices = [
            jnp.array([
                like.parameters.index(p)
                for p in like.parameters
                if p in self.parameters
            ], dtype=int)
            for like in self.likelihoods
        ]
        if self.prior is not None:
            self.prior_free_indices = jnp.array([
                self.parameters.index(p)
                for p in self.prior.parameters
                if p in self.parameters
            ], dtype=int)

        # Clear the Jacobians cache (they should be re-built).
        self.th_jacobians = None
        self.like_jacobians = None
        self.th_models = None

        # Clear the jax cache (forces re-computation of jitted functions).
        jax.clear_caches()

        self.recompute_bound_functions()

    def get_default_restrictions(self) -> dict:
        restrict = {}
        for component in self.likelihoods + self.theories:
            restrict |= component.default_restrictions
        return restrict

    def params_to_vec(self, params: dict) -> jax.Array:
        """ Create a parameter vector from a dictionary.

        Parameters
        ----------
        params : dict
            A dictionary of parameters. The result is a vector that can be
            used directly as `theta` in other functions.
        """
        return jnp.array([params[p] for p in self.parameters])

    def vec_to_params(self, theta: jax.Array) -> dict:
        """ Create a vector into a dictionary of parameters.

        Parameters
        ----------
        theta : jax.Array
            A vector of values to be turned into a dictionary. The result is a
            dictionary with key-value pairs.
        """
        return {p: theta[i] for i, p in enumerate(self.parameters)}

    @partial(jax.jit, static_argnums=(0,))
    def expand(self, theta_free: jax.Array) -> jax.Array:
        if theta_free.shape == self.theta_default.shape:
            # This vector has already been expanded, so don't do it again!
            return theta_free

        return self.theta_default.at[self.free_to_full].set(theta_free)

    @partial(jax.jit, static_argnums=(0,))
    def compute(self, theta: jax.Array, /, **products) -> dict:
        """ Iterate through all Theory objects and compute their products.

        Parameters
        ----------
        theta : jax.Array | dict
            A list of scalar parameters used by this function. The meaning of
            each entry should match the name given by this class' `parameters`
            member. If presented as a dictionary of key-value pairs, this
            internally converts it
        """
        theta_full = self.expand(theta)
        left_to_compute = list(enumerate(self.theories))
        while len(left_to_compute) > 0:
            computed_something = False
            for i, th in left_to_compute:
                if all([x in products for x in th.inputs]):
                    th_theta = theta_full[self.th_indices[i]]
                    products |= th.compute(th_theta, **products)
                    left_to_compute.remove((i, th))
                    computed_something = True
                    break

            if not computed_something and len(left_to_compute) > 0:
                unresolved = []
                for name, th in left_to_compute:
                    missing = [x for x in th.inputs if x not in products]
                    if missing:
                        unresolved.append(
                            f"{th!r} requires {', '.join(missing)}"
                        )
                raise RuntimeError("Failed to compute everything - "
                                   "Did you check your theory dependencies?"
                                   "Unresolved dependencies: "
                                   + "; ".join(unresolved))

        return products

    @partial(jax.jit, static_argnums=(0,))
    def logprior(self, theta: jax.Array) -> float:
        """ Compute the log-prior contribution.

        Parameters
        ----------
        theta : jax.Array
            A list of scalar parameters used by this function. The meaning of
            each entry should match the name given by this class' `parameters`
            member.
        """
        logpi = 0.0
        if self.prior is not None:
            theta_full = self.expand(theta)
            logpi += self.prior.logprior(theta_full[self.prior_indices])

        if self.jeffreys:
            F = self.fisher(theta, bounded=False)
            F = (F + F.T) / 2.
            sgn, det = jnp.linalg.slogdet(F)
            logpi += jnp.where(sgn > 0, det / 2., -jnp.inf)

        return logpi

    @partial(jax.jit, static_argnums=(0,))
    def loglike(self, theta: jax.Array, /, **products) -> float:
        """ Compute all likelihood values and yield the log-likelihood.

        Parameters
        ----------
        theta : jax.Array
            A list of scalar parameters used by this function. The meaning of
            each entry should match the name given by this class' `parameters`
            member.
        """
        theta_full = self.expand(theta)
        products = self.compute(theta, **products)

        loglike = jnp.sum(jnp.array([
            like.loglike(theta_full[idx], **products)
            for idx, like in zip(self.like_indices, self.likelihoods)
        ]))

        return loglike

    @partial(jax.jit, static_argnums=(0,))
    def logposterior(self, theta: jax.Array, /, **products) -> float:
        """ Alias for `logprior(theta) + loglike(theta)`.

        Parameters
        ----------
        theta : jax.Array
            A list of scalar parameters used by this function. The meaning of
            each entry should match the name given by this class' `parameters`
            member.
        """
        return self.logprior(theta) + self.loglike(theta, **products)

    @partial(jax.jit, static_argnums=(0,))
    def logposterior_dict(self, params: dict) -> float:
        """ Compute the log-posterior, using a dictionary as input. Useful for
            jax pytree functions.

        Parameters
        ----------
        params : dict
            A dictionary of parameters. Only the entries matching the
            Pipeline's `parameters` member will be used.
        """
        theta = self.params_to_vec(params)
        return self.logposterior(theta)

    def get_likelihood_models(self) -> list[Callable]:
        """ Get a list of data model functions for all likelihoods (if such
            a function exists).
        """
        if self.like_models is None:
            def make_model(like, idx):
                def model(x):
                    x_f = self.expand(x)
                    products = self.compute(x)
                    return like.get_model(x_f[idx], **products)
                return model

            self.like_models = []

            for idx, like in zip(self.like_indices, self.likelihoods):
                self.like_models.append(jax.jit(make_model(like, idx)))

        return self.like_models

    def get_likelihood_jacobians(self) -> list[Callable]:
        """ Get a list of model jacobian functions for all likelihoods (if such
            a function exists).
        """
        if self.like_jacobians is None:
            models = self.get_likelihood_models()
            self.like_jacobians = []

            for mod, like in zip(models, self.likelihoods):
                self.like_jacobians.append(jax.jit(jax.jacfwd(mod)))

        return self.like_jacobians

    @partial(jax.jit, static_argnums=(0,),
             static_argnames=("temperature", "bounded",))
    def fisher(self, theta: jax.Array, temperature: float = 1.0,
               bounded: bool = True) -> jax.Array:
        """ Compute the Fisher matrix of this pipeline at a given parameter
            set.

        Parameters
        ----------
        theta : jax.Array
            A list of scalar parameters used by this function. The meaning of
            each entry should match the name given by this class' `parameters`
            member.
        temperature : float
            A temperature to temper the likelihoods (default: 1)
        bounded : bool
            Include a correction for the parameter bounds (default: True)
        """
        F = jnp.zeros((theta.size, theta.size))

        theta_full = self.expand(theta)
        products = self.compute(theta_full)
        jac = self.get_likelihood_jacobians()

        if self.prior is not None:
            idx = self.prior_free_indices
            F_prior = self.prior.fisher(theta_full[self.prior_indices])
            F = F.at[jnp.ix_(idx, idx)].add(F_prior)

        for idx, J, f_idx, like in zip(self.like_indices, jac,
                                       self.like_free_indices,
                                       self.likelihoods):
            if isinstance(like, GaussianLikelihood):
                L = like.get_covariance_cholesky(theta_full[idx], **products)
                W = jsc.linalg.solve_triangular(L, J(theta), lower=True)

                F = F + (W.T @ W) / temperature
            else:
                F_like = like.fisher(theta_full[idx], **products)
                F = F.at[jnp.ix_(f_idx, f_idx)].add(
                    F_like[jnp.ix_(f_idx, f_idx)] / temperature
                )

        if bounded:
            d = self.dtheta_deta(self.theta_to_eta(theta))
            F = F * d[:, None] * d[None, :]

        return F

    def minimize(self, theta_start: jax.Array, *, num_runs: int = 1,
                 method: str = "adam", patience: int = 1,
                 min_steps: Optional[int] = None,
                 max_steps: Optional[int] = None, start_spread: float = 0.0,
                 rng_key=None, rtol: float = 0.0, atol: float = 1e-2,
                 gtol: float = 0.0, tqdm=None, opt_args: dict = None,
                 bounded: bool = True) -> jax.Array | list[jax.Array]:
        """ Minimize the log-posterior function using an optax algorithm (e.g.
        Adam).

        Parameters
        ----------
        theta_start : jax.Array
            The starting point of the minimizer(s). By default, the first
            minimizer will start at this point, while all other minimzers will
            start at a random point near this starting point (controlled by
            the :code:`start_spread` parameter).
        num_runs : int
            How many minimzers to run. Defaults to only one runner.
        method : str
            The method to use. Must be a valid
            `optax <https://optax.readthedocs.io/en/latest/>`_ class. Defaults
            to use the Adam optimizer.
        min_steps : int | None
            The minimum number of steps to run each minimizer for. If set to
            some positive number, each minimizer will run for at least this
            many steps.
        max_steps : int | None
            The maximum number of steps to run each minimizer for. If set to
            :code:`None`, the minimizer will run until the log-posterior stops
            improving (see :code:`patience` parameter).
        start_spread : float
            If set to a number > 0, will start each minimizer after the first
            from a region around the starting point given by the fisher matrix
            around the starting point. The start_spread parameter scales the
            sampling range. Can help converge on a slightly better minimum.
        rng_key
            If given, a random number generator for :code:`jax`. Defaults to a
            system random seed.
        patience : int
            How many steps to wait before closing out of the loop if the
            log-posterior does not improve. The minimizer will stop if the
            log-posterior does not improve the best-fit beyond
            :math:`a + r |\\log(p)|_{\\rm best}` for :code:`patience` steps in
            a row.
        rtol : float
            The relative tolerance of the stopping criterion.
        atol : float
            The absolute tolerance of the stopping criterion.
        gtol : float
            The tolerance on the gradient for the stopping criterion.
        tqdm
        opt_args : dict
            Any arguments that get passed to the :code:`optax` optimizer class.
        bounded : bool
            Adhere to parameter bounds.

        Return
        ------
        logpost, thetas : tuple[list[float], list[jax.Array]]
            A pair of lists for minima found (one pair per run).
        """
        import optax

        if num_runs < 1:
            raise ValueError("num_runs must be at least 1.")
        if rng_key is None:
            import secrets
            rng_key = jax.random.key(secrets.randbits(32))
        if opt_args is None:
            opt_args = {"learning_rate": 0.1}
        if min_steps is None:
            min_steps = 1
        if max_steps is None:
            max_steps = jnp.inf

        assert patience >= 1, "Patience should be at least 1."
        assert max_steps > min_steps, ("Maximum number of steps should be "
                                       "higher than minimum number.")

        starting_points = [jnp.zeros_like(theta_start)] * num_runs

        eta_to_theta, theta_to_eta, _, _ = self.coordinate_transform(bounded)
        eta_start = theta_to_eta(theta_start)
        F = self.fisher(theta_start, bounded=bounded)
        # Regularized inversion.
        F = (F + F.T) / 2.
        lam, vec = jnp.linalg.eigh(F)
        lam = jnp.maximum(lam, 1e-8 * jnp.max(lam))
        L = vec / jnp.sqrt(lam)[None, :]

        if start_spread > 0.0:
            init_key, rng_key = jax.random.split(rng_key, 2)
            gn = jax.random.normal(init_key,
                                   shape=(num_runs-1, eta_start.size))
            for i in range(1, num_runs):
                starting_points[i] = (starting_points[i]
                                      + start_spread * gn[i-1])

        it_runs = range(num_runs)
        if num_runs > 1 and tqdm is not None:
            it_runs = tqdm(it_runs, desc="Minimizers")

        is_lbfgs = (method == "lbfgs")

        minima = []

        theta_from_z = lambda z: eta_to_theta(eta_start + L @ z)  # noqa: E731
        loss = lambda z: -self.logposterior(theta_from_z(z))  # noqa: E731

        if is_lbfgs:
            value_and_grad = jax.jit(optax.value_and_grad_from_state(loss))
        else:
            value_and_grad = jax.jit(jax.value_and_grad(loss))

        # TODO: vmap this loop
        for i in it_runs:
            z = starting_points[i]

            try:
                optimizer = getattr(optax, method)(**opt_args)
            except AttributeError:
                raise RuntimeError(f"Optimizer method {method} unknown. "
                                   "Please check the optax documentation for "
                                   "a valid method.")
            state = optimizer.init(z)

            best = z
            best_lp = loss(best)
            wait = 0
            steps = 0

            tbar = None
            if tqdm is not None:
                tbar = tqdm(total=max_steps, leave=False)

            # TODO: lax.while_loop
            while True:
                steps += 1
                if is_lbfgs:
                    v, g = value_and_grad(z, state=state)
                else:
                    v, g = value_and_grad(z)

                if not jnp.isfinite(v):
                    self.logger.debug("Non-finite log-posterior.")
                    break
                if not jnp.all(jnp.isfinite(g)):
                    self.logger.debug("Non-finite gradient.")
                    break

                delta_logp = best_lp - v
                tol = rtol * jnp.abs(best_lp) + atol
                gn = jnp.linalg.norm(g, ord=jnp.inf)

                if v < best_lp:
                    best_lp = v
                    best = z

                if delta_logp > tol:
                    wait = 0
                else:
                    wait += 1

                if steps >= min_steps:
                    if wait >= patience or steps >= max_steps:
                        self.logger.debug(f"Best-fit found: {best}.")
                        break
                    if gn <= gtol:
                        self.logger.debug("Gradient converged.")
                        break

                if is_lbfgs:
                    updates, state = optimizer.update(g, state, z, value=v,
                                                      grad=g, value_fn=loss)
                else:
                    updates, state = optimizer.update(g, state, z)
                z = optax.apply_updates(z, updates)

                if not jnp.all(jnp.isfinite(z)):
                    self.logger.debug("Non-finite theta.")
                    break

                if tbar is not None:
                    tbar.update()
                    tbar.set_description(f"log-post = {v:.3f} / "
                                         f"best = {best_lp:.3f}")

            if tbar is not None:
                tbar.close()

            minima.append((best_lp, theta_from_z(best)))

        thetas = [theta for _, theta in sorted(minima, key=lambda x: x[0])]
        logpost = [logp for logp, _ in sorted(minima, key=lambda x: x[0])]

        return logpost, thetas

    def sample(self, theta_start: jax.Array, num_steps: int = None,
               check_every: int = None, converge_target: dict = None,
               num_samplers: int = 2, method: str = "nuts", rng_key=None,
               kernel_args=None, warmup_steps: int = 0,
               start_spread: float = 0.2, tqdm=None, output: str = None,
               plot: bool = False, prior_samples: int = 0,
               temperature: float = 1.0, bounded: bool = True
               ) -> "xarray.DataTree":  # noqa: F821
        """Sample a chain using a BlackJAX sampler (e.g. NUTS or HMC).

        Parameters
        ----------
        theta_start : jax.Array
            The starting point of the samplers.
        warmup_steps : int
            How many warm-up steps are to be used to condition the sampler.
        num_steps : int
            How many steps each sampler should take. If not set, sets this to
            `(len(parameters) + 5) * check_every`.
        check_every : int
            How often we should check for convergence.
        converge_target : dict
            The target for the convergence checks. Can contain a maximum value
            for `Rhatm1`, and minimum values for `bfmi`, `ess_bulk` and
            `ess_tail`. The chain is considered converged if each of these
            conditions is met. Defaults to `{'Rhatm1': 0.01}`.
        num_samplers : int
            The number of samplers to be run. You must run at least two
            samplers.
        start_spread : float
            If set to a number > 0, will start each sampler from a region
            around the starting point given by the fisher matrix at the
            starting point. The start_spread parameter scales the initial
            sampling range. Can help explore the local region better.
        method : str
            A `blackjax <https://blackjax-devs.github.io/blackjax/>`_ sampler
            class to be used. Defaults to use the No U-Turn Sampler (NUTS).
        kernel_args : dict
            If given and no warmup is used, use these parameters for
            initialization. See the :code:`blackjax` documentation for more
            information.
        rng_key
            A jax random generator key. If not given, will generate a random
            key.
        tqdm : Callable
            A callback function for a tqdm progress bar. If not given, will
            not show a progress bar.
        plot : bool
            Generate arviz plots on the fly.
        prior_samples : int
            Include a number of samples from the prior volume to estimate the
            prior contribution.
        bounded : bool
            Whether to adhere to parameter bounds (defaults to `True`)

        Return
        ------
        chain : xarray.DataTree
            The chain data.
        """
        import blackjax
        import arviz as az

        if rng_key is None:
            import secrets
            rng_key = jax.random.key(secrets.randbits(32))
        if kernel_args is None:
            kernel_args = {}
        if tqdm is None:
            def tqdm(x, **kwargs):
                return x
        if check_every is None:
            check_every = 10 * len(self.parameters)
        if num_steps is None:
            num_steps = check_every * (len(self.parameters) + 5)
        if converge_target is None:
            converge_target = {"Rhatm1": 1e-2}

        assert num_samplers > 1, "Must run at least 2 samplers."

        # Setup coordinate normalization.
        eta_to_theta, theta_to_eta, log_jac, curv = \
            self.coordinate_transform(bounded)

        if bounded:
            # We need to make sure the starting point is well inside the
            # bounded regime - if we start the sampler too close to the bounds,
            # then the gradient may vanish in that direction and the sampler
            # will struggle to explore the full posterior. We're going to make
            # sure we're at least 1 sigma away from the bounds.
            F = self.fisher(theta_start, bounded=False)
            err = jnp.sqrt(jnp.diag(jnp.linalg.inv(F)))
            th = []

            for i, p in enumerate(self.parameters):
                a, b = map(float, self.bounds.get(p, (-np.inf, np.inf)))
                x = theta_start[i]
                sigma = err[i]
                if math.isinf(a) and math.isinf(b):
                    pass
                elif math.isinf(b):
                    x = jnp.maximum(x, a + sigma)
                elif math.isinf(a):
                    x = jnp.minimum(x, b - sigma)
                else:
                    sigma = jnp.minimum(0.1 * (b - a), sigma)
                    x = jnp.clip(x, a + sigma, b - sigma)
                th.append(x)
            theta = jnp.array(th)
            self.logger.info(f"Moving starting point from {theta_start} "
                             f"-> {theta}.")
            theta_start = theta

        eta_start = theta_to_eta(theta_start)
        F = self.fisher(theta_start, temperature=temperature, bounded=bounded)
        F = F + jnp.diag(curv(eta_start))
        F = (F + F.T) / 2.

        lam, vec = jnp.linalg.eigh(F)
        lam = jnp.maximum(lam, 1e-8 * jnp.max(lam))
        L = vec / jnp.sqrt(lam)[None, :]
        eta_off = eta_start

        @jax.jit
        def logprior_z(z):
            theta = eta_to_theta(L @ z + eta_off)
            return self.logprior(theta)

        @jax.jit
        def log_jac_z(z):
            eta = L @ z + eta_off
            return log_jac(eta)

        @jax.jit
        def logpost_z(z):
            theta = eta_to_theta(L @ z + eta_off)
            return (self.loglike(theta) / temperature + self.logprior(theta)
                    + log_jac_z(z))

        z0 = jnp.zeros_like(theta_start)

        if not hasattr(blackjax, method):
            raise RuntimeError(f"Sampling method {method} not found in "
                               "blackjax.")

        chain_output = None
        if output is not None:
            chain_output = output + ".%d.txt"

        if warmup_steps > 0:
            # Do a warmup run.
            self.logger.info(f"Running {warmup_steps} warm-up steps.")

            warmup = blackjax.window_adaptation(
                getattr(blackjax, method), logpost_z,
                is_mass_matrix_diagonal=True,
            )

            rng_key, warmup_key = jax.random.split(rng_key, 2)
            with blackjax.progress_bar(label="Warm-up"):
                (state, parameters), adapt = warmup.run(
                    warmup_key, z0, num_steps=warmup_steps
                )

            eps = float(parameters["step_size"])
            ndiv = int(adapt.info.is_divergent.sum())
            self.logger.info(f"Warm-up done: step size = {eps:.3g}")
            self.logger.info(f"  divergent steps: {ndiv} / {warmup_steps}")
            if not np.isfinite(eps) or eps < 1e-4:
                raise RuntimeError(
                    f"Warm-up collapsed (step size = {eps:.3g}); check that "
                    "the log-posterior and its gradients are finite near "
                    "the start."
                )

            sampler = getattr(blackjax, method)(logpost_z, **parameters)
        else:
            # Don't do a warmup run - the user may provide some settings.
            sampler = getattr(blackjax, method)(
                logpost_z,
                inverse_mass_matrix=jnp.eye(len(self.parameters)),
                **kernel_args
            )
            state = sampler.init(z0)

        # Run multiple chains in parallel using JAX sharding.
        devices = jax.devices()
        n_devices = len(devices)
        if num_samplers % n_devices != 0:
            new_samplers = (
                num_samplers + (n_devices - num_samplers % n_devices)
            )

            self.logger.warning(
                f"The number of chain samplers = {num_samplers} must be "
                f"divisible by the number of available devices = {n_devices}. "
                f"I am increasing the number of samplers to {new_samplers} to "
                "make it fit."
            )

            num_samplers = new_samplers

        self.logger.info(f"Starting {num_samplers} {method} samplers across "
                         f"{n_devices} devices.")

        # Create starting states.
        if start_spread > 0.0:
            self.logger.info(f"Giving samplers {start_spread} sigma random "
                             "offset.")
            init_key, rng_key = jax.random.split(rng_key, 2)
            gn = jax.random.normal(
                init_key, shape=(num_samplers, state.position.size)
            )
            theta_start = state.position + start_spread * gn
            states = jax.vmap(sampler.init)(theta_start)
        else:
            states = [
                sampler.init(state.position) for _ in range(num_samplers)
            ]

        chain_keys = jax.random.split(rng_key, num_samplers)

        total_steps = 0
        done = False

        all_data = None
        all_infos = None

        # Initialize sharding setup.
        mesh = jax.make_mesh((n_devices,), ("chain",))
        chain_sharding = NamedSharding(mesh, PartitionSpec("chain"))
        chain_keys = jax.device_put(chain_keys, chain_sharding)
        states = jax.tree.map(
            lambda x: jax.device_put(x, chain_sharding), states
        )

        # Function to parse the sampler information information.
        info_keys = [
            "acceptance_rate", "energy", "is_divergent",
            "num_integration_steps",
        ]

        def process_info(info):
            return {key: getattr(info, key, None) for key in info_keys}

        # Convergence test function.
        def test_convergence(data):
            post = data["posterior"].to_dataset()
            diagnostics = {}

            Rhat = az.rhat(post, method="rank")
            diagnostics["Rhatm1"] = (
                np.max(np.asarray(Rhat.to_array().values)) - 1.
            )

            ess = az.ess(post, method="bulk")
            diagnostics["ess_bulk"] = np.min(np.asarray(ess.to_array().values))

            ess = az.ess(post, method="tail")
            diagnostics["ess_tail"] = np.min(np.asarray(ess.to_array().values))

            bfmi = az.bfmi(data)
            diagnostics["bfmi"] = np.min(
                np.asarray(bfmi.to_dataset()["energy"].values)
            )

            if (Rhat_target := converge_target.get("Rhatm1")) is not None:
                if diagnostics["Rhatm1"] > Rhat_target:
                    return diagnostics, False
            if (ess_target := converge_target.get("ess_bulk")) is not None:
                if diagnostics["ess_bulk"] < ess_target:
                    return diagnostics, False
            if (ess_target := converge_target.get("ess_tail")) is not None:
                if diagnostics["ess_tail"] < ess_target:
                    return diagnostics, False
            if (bfmi_target := converge_target.get("bfmi")) is not None:
                if diagnostics["bfmi"] < bfmi_target:
                    return diagnostics, False
            return diagnostics, True

        # The runner function.
        def run_loop(key, kernel, state, num_samples):
            def step(state, _):
                state, key = state
                key, sample_key = jax.random.split(key)
                state, info = kernel(sample_key, state)
                info = process_info(info)

                logpost = state.logdensity - log_jac_z(state.position)
                logprior = logprior_z(state.position)
                loglike = (logpost - logprior) * temperature

                result = (logpost, loglike, logprior, state.position, info)

                return (state, key), result

            (state, key), (logp, logl, logpi, pos, info) = jax.lax.scan(
                step, (state, key), None, length=num_samples
            )
            return key, state, logp, logl, logpi, pos, info

        def shard_chains(keys, local_states):
            return jax.vmap(
                lambda k, s: run_loop(k, sampler.step, s, check_every),
                in_axes=(0, 0),
            )(keys, local_states)

        state_spec = jax.tree.map(
            lambda _: PartitionSpec("chain"), states
        )

        info_spec = {
            key: PartitionSpec("chain", None)
            for key in info_keys
        }

        # The actual sharder: it maps from (starting) states to
        # an output array of [logp, theta] per chain.
        parallel_sampling = jax.jit(
            jax.shard_map(
                shard_chains, mesh=mesh,
                in_specs=(PartitionSpec("chain"), state_spec),
                out_specs=(
                    PartitionSpec("chain"),
                    state_spec,
                    PartitionSpec("chain", None),
                    PartitionSpec("chain", None),
                    PartitionSpec("chain", None),
                    PartitionSpec("chain", None, None),
                    info_spec,
                ),
                check_vma=False,
            )
        )

        while not done:
            # Sampling!
            with blackjax.progress_bar(label="Sampling"):
                results = parallel_sampling(chain_keys, states)
                chain_keys, states, logpost, loglike, logpi, positions, \
                    infos = results
                positions.block_until_ready()

            th_pos = jax.vmap(jax.vmap(eta_to_theta))(
                positions @ L.T + eta_off
            )

            total_steps += check_every
            infos = jax.tree.map(np.asarray, infos)

            data = {
                "loglike": np.asarray(loglike),
                "logpost": np.asarray(logpost),
                "logprior": np.asarray(logpi),
                "positions": np.asarray(th_pos)
            }

            if all_data is None:
                all_data = data
                all_infos = infos
            else:
                all_data = {
                    key: np.concatenate((all_data[key], data[key]), axis=1)
                    for key in all_data
                }

                all_infos = {
                    key: np.concatenate((all_infos[key], infos[key]), axis=1)
                    for key in info_keys
                }

            chain_data = {
                "posterior": {
                    p: all_data["positions"][..., i]
                    for i, p in enumerate(self.parameters)
                },
                "sample_stats": {
                    "lp": all_data["logpost"],
                    "energy": all_infos["energy"],
                    "diverging": all_infos["is_divergent"],
                    "acceptance_rate": all_infos["acceptance_rate"],
                    "n_steps": all_infos["num_integration_steps"],
                },
                "log_likelihood": {
                    "obs": all_data["loglike"],
                },
                "log_prior": {
                    "obs": all_data["logprior"],
                },
            }

            chain_data = az.from_dict(chain_data)

            if chain_output is not None:
                chain_data.to_netcdf(output + ".nc")

            if plot:
                fig = az.plot_trace_dist(chain_data, compact=False, kind="kde")
                fig.savefig(output + "_trace.pdf", bbox_inches="tight")

                fig = az.plot_rank(chain_data)
                fig.savefig(output + "_rank.pdf", bbox_inches="tight")

                fig = az.plot_convergence_dist(chain_data)
                fig.savefig(output + "_converge.pdf", bbox_inches="tight")

            # Perform a full convergence check and post output.
            diagnostics, converged = test_convergence(chain_data)

            mean_acc_rate = np.mean(infos["acceptance_rate"])
            mean_int_steps = np.mean(infos["num_integration_steps"])

            self.logger.info(f"Convergence check at {total_steps} samples: ")

            self.logger.info(f"    Rhat-1: {diagnostics['Rhatm1']:.3f}")
            self.logger.info(f"    BFMI: {diagnostics['bfmi']:.2f}")
            self.logger.info(f"    ESS (bulk): {diagnostics['ess_bulk']:.2f}")
            self.logger.info(f"    ESS (tail): {diagnostics['ess_tail']:.2f}")
            self.logger.info(f"    Acceptance rate: {mean_acc_rate:.1%}")
            self.logger.info(
                f"    No. integration steps: {mean_int_steps:.1f}"
            )

            if converged:
                self.logger.info("Converged.")
                done = True

            if total_steps >= num_steps:
                self.logger.info("Maximum step count reached.")
                done = True

        return chain_data
