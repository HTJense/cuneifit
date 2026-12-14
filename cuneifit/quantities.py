from dataclasses import dataclass, field

import jax


@jax.tree_util.register_dataclass
@dataclass
class BAODistances:
    z: jax.Array
    dm: jax.Array
    dh: jax.Array


@jax.tree_util.register_dataclass
@dataclass
class CMB:
    spectra: dict


@jax.tree_util.register_dataclass
@dataclass
class Foregrounds:
    spectra: dict
    experiments: tuple = field(metadata={"static": True})
