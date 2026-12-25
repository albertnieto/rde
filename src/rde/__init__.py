"""RDE: a universal toolbox for representation discovery and experimental mathematics.

RDE is a set of independent tools that work on plain arrays. Pick the ones
you need and combine them in your own code:

- ``rde.base``: shared pieces (backends, interfaces, search engine, numeric helpers)
- ``rde.features``: arrays in, numbers out
- ``rde.expression``: a small expression language, scored in batches
- ``rde.descriptors``: parameterised feature templates
- ``rde.stats``: bootstrap, multiple testing, splits, power, scaling fits
- ``rde.representation``: representations, transforms and certificates
- ``rde.symbolic``: symbolic regression and program search
- ``rde.latent``: PCA, autoencoders, manifolds, dynamics
- ``rde.recovery``, ``rde.synthesis``, ``rde.substrate``: search for structure
  under a budget

The array library is chosen by name, as in ``qcml``::

    import rde
    rde.set_backend("mlx")   # or "numpy" (default), "torch", "auto"
"""

from rde.base.backend import (
    ArrayBackend,
    current_backend,
    get_backend,
    list_backends,
    register_backend,
    set_backend,
)
from rde.base.machine import machine_profile

__all__ = [
    "ArrayBackend",
    "current_backend",
    "get_backend",
    "list_backends",
    "machine_profile",
    "register_backend",
    "set_backend",
]

__version__ = "0.2.0"
