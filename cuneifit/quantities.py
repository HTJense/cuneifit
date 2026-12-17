from dataclasses import dataclass, field, fields, replace

import jax
import jax.numpy as jnp

_REGISTRY: dict[str, type] = {}


def quantity_from_name(name: str):
    try:
        return _REGISTRY[name]
    except KeyError as err:
        raise LookupError(f"Quantity {name} not known.") from err


def quantity(cls=None, /, *, name=None, frozen=True):
    """A decorator that ensures a quantity is a Dataclass and a JAX PyTree object.

    Example use:

    .. code-block:: python

        @quantity(name="cls")
        class CMB:
            spectra: dict

        @quantity(name="distances")
        class BAODistances:
            z: jax.Array = modes()
            dm_over_rs: jax.Array
            dh_over_rs: jax.Array
    """
    def wrap(c):
        c = dataclass(frozen=frozen)(c)
        c = jax.tree_util.register_dataclass(c)
        c.__cuneifit_quantity__ = True
        c.serialize = _serialize
        c.name = name or c.__name__.lower()

        _REGISTRY[c.name] = c

        return c

    return wrap if cls is None else wrap(cls)


# TODO: the idea is that if we have some (n,) array for modes, and some (n,m)
# array for quantities, then a jax.vmap over the quantity should iterate over
# the length-m axis, and the modes should be kept fixed for every call.
# Maybe there's a way in which we can implement this?
def modes(**kwargs):
    """Identify a quantity as the coordinate modes (e.g. redshifts at which the
    quantity has been measured or multipole indices).
    """
    return field(metadata={"modes": True}, **kwargs)


def identifier(**kwargs):
    """Identifiable metadata that is useful to be stored in the jax pytree.
    For example, the Foreground modes are stored in a dense array, and the
    experiments identifier is used to identify which index refers to which
    experimental array observing the sky.

    Simply flags this field as "static", so that JAX knows it won't change
    between calls.
    """
    return field(metadata={"static": True}, **kwargs)


def is_quantity(cls) -> bool:
    """Utility function to check whether a type is a registered quantity.
    """
    return (isinstance(cls, type)
            and getattr(cls, "__cuneifit_quantity__", False))

def get_modes(cls) -> tuple[str]:
    cls = cls if isinstance(cls, type) else type(cls)
    return tuple(f.name for f in fields(cls) if f.metadata.get("modes"))

def channels(cls) -> tuple[str]:
    def _flatten(d, p=""):
        result = []
        for k in d:
            n = (f"{p}.{k}" if p else str(k))
            if isinstance(d[k], dict):
                result.append(_flatten(d[k], n))
            else:
                result.append(n)
        return result

    result = []
    for f in fields(cls):
        if f.metadata.get("modes", False) or f.metadata.get("static", False):
            continue
        if isinstance(f, dict):
            result += _flatten(f)
        else:
            result.append(f.name)
    return tuple(result)

def _serialize(self) -> dict:
    """Serialize a quantity into a dictionary.
    """
    def _flatten(d, p=""):
        result = {}
        for k in d:
            n = (f"{p}.{k}" if p else str(k))
            if isinstance(d[k], dict):
                result.update(_flatten(d[k], n))
            else:
                result[n] = d[k]
        return result

    result = {}
    for f in fields(self):
        if f.metadata.get("modes", False) or f.metadata.get("static", False):
            continue

        v = getattr(self, f.name)
        if isinstance(v, dict):
            result.update(_flatten(v, f.name))
        else:
            result[f.name] = v
    return result


def stack(quantities):
    """Stacks quantities along every axis except coordinate axes.
    This should be modified such that, an array of BAODistances will be stacked into a BAODistance
    with a single redshift array and a 2D array of distance measures, but for vmapping the current
    stacked redshift array is needed."""
    result = jax.tree.map(lambda *qs: jnp.stack(qs), *quantities)
    return result


@quantity(name="distances")
class BAODistances:
    z: jax.Array = modes()
    dm_over_rs: jax.Array
    dh_over_rs: jax.Array


@quantity(name="cls")
class CMB:
    spectra: dict


@quantity
class Foregrounds:
    spectra: dict
    experiments: tuple = identifier()
