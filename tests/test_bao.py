import cuneifit
from cuneifit.quantities import BAODistances
import utilities

import jax
import jax.numpy as jnp


def test_bao_init():
    cuneifit.BAO("desi_dr1")
    cuneifit.BAO("desi_dr2")


def test_distances():
    # Really dumb distance measure approximations.
    z = jnp.linspace(0.0, 5.0, 100)
    # These shapes *roughly* match real-life distance measures.
    dm_over_rs = 26. * jnp.minimum(z, jnp.sqrt(z))
    dh_over_rs = 26. * jnp.minimum(1., 0.7 / z)
    BAODistances(z=z, dm_over_rs=dm_over_rs, dh_over_rs=dh_over_rs)


def test_loglike():
    z = jnp.linspace(0.0, 5.0, 100)
    dm_over_rs = 26. * jnp.minimum(z, jnp.sqrt(z))
    dh_over_rs = 26. * jnp.minimum(1., 0.7 / z)
    distances = BAODistances(z=z, dm_over_rs=dm_over_rs, dh_over_rs=dh_over_rs)

    like = cuneifit.BAO("desi_dr2")
    theta = jnp.array([])

    logl = like.loglike(theta, distances=distances)
    assert jnp.isclose(logl, utilities.test_desi_dr2_loglike)

    chi2 = like.chisquare(theta, distances=distances)
    assert jnp.isclose(chi2, utilities.test_desi_dr2_chi2)
