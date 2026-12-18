from abc import abstractmethod

import jax
import jax.numpy as jnp
import jax.scipy as jsc

from .component import Component


class Likelihood(Component):
    """Any Bayesian Likelihood object :math:`\\mathcal{L}(d|\\theta)`.
    """
    @abstractmethod
    def get_model(self, theta: jax.Array, /, **kwargs):
        """The model function :math:`\\mu(\\theta)`.

        Parameters
        ----------
        theta : jax.Array
            A list of scalar parameters used by this function. The meaning of
            each entry should match the name given by this class' `parameters`
            member.
        """
        ...

    @abstractmethod
    def loglike(self, theta: jax.Array, /, **kwargs) -> float:
        """The log-likelihood function of this object.

        Parameters
        ----------
        theta : jax.Array
            A list of scalar parameters used by this function. The meaning of
            each entry should match the name given by this class' `parameters`
            member.
        """
        ...

    @abstractmethod
    def fisher(self, theta: jax.Array, /, **kwargs) -> jax.Array:
        """A shorthand for the Fisher matrix :math:`F = -H[\\ln \\mathcal{L}]`.

        Parameters
        ----------
        theta : jax.Array
            A list of scalar parameters used by this function. The meaning of
            each entry should match the name given by this class' `parameters`
            member.
        """
        ...

    @property
    def inputs(self) -> tuple[str]:
        return ()


class GaussianLikelihood(Likelihood):
    r"""A Gaussian likelihood class.

    This likelihood is a specialization of the form
    :math:`\ln\mathcal{L} \propto -(d - \mu(\theta)^T \Sigma(\theta)^{-1}
    (d - \mu(\theta)) / 2`,
    with a series of associated functions to improve computational speed.
    """
    data_vec: jax.Array
    covariance: jax.Array
    logp_const: float

    def get_covariance(self, theta: jax.Array, /, **kwargs):
        return self.covariance

    def get_covariance_cholesky(self, theta: jax.Array, /, **kwargs):
        covariance = self.get_covariance(theta, **kwargs)
        return jnp.linalg.cholesky(covariance)

    def whiten(self, a: jax.Array, theta: jax.Array, /, **kwargs):
        L = self.get_covariance_cholesky(theta, **kwargs)
        return jsc.linalg.solve_triangular(L, a, lower=True)

    def loglike(self, theta: jax.Array, /, **kwargs):
        return -0.5 * self.chisquare(theta, **kwargs) + self.logp_const

    def chisquare(self, theta: jax.Array, /, **kwargs):
        """Compute the chi square
        :math:`\\chi^2 = (d - \\mu(\\theta)^T \\Sigma^{-1} (d - \\mu(\\theta))`

        Parameters
        ----------
        theta : jax.Array
            A list of scalar parameters used by this function. The meaning of
            each entry should match the name given by this class' `parameters`
            member.
        """
        mu = self.get_model(theta, **kwargs)
        r = self.data_vec - mu
        w = self.whiten(r, theta, **kwargs)
        return jnp.sum(w ** 2)

    def fisher(self, theta: jax.Array, /, **kwargs):
        J = jax.jacfwd(lambda x: self.get_model(x, **kwargs))(theta)
        W = self.whiten(J, theta, **kwargs)

        return W.T @ W
