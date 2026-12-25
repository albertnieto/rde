"""Find plug-ins that other packages install: domains (and backends).

A package adds a domain by announcing a function in the ``rde.domains``
entry-point group, for example in its ``pyproject.toml``::

    [project.entry-points."rde.domains"]
    my_domain = "mypackage.plugin:register"

``register(registry, **kwargs)`` receives a :class:`~rde.base.interfaces.Registry`
and adds its domains, descriptors and metrics to it. Backends use the
``rde.backends`` group instead (see :mod:`rde.base.backend`).
"""

from __future__ import annotations

from importlib.metadata import entry_points
from typing import Any, Callable

from rde.base.interfaces import Registry

DOMAIN_GROUP = "rde.domains"


def list_domain_plugins() -> list[str]:
    """Names of every installed domain plug-in."""
    return sorted(ep.name for ep in entry_points(group=DOMAIN_GROUP))


def load_domain_plugin(name: str, registry: Registry | None = None, **kwargs: Any) -> Registry:
    """Run the plug-in ``name`` against ``registry`` (a new one if omitted) and return it.

    Raises:
        KeyError: no installed plug-in has that name.
    """
    reg = Registry() if registry is None else registry
    for ep in entry_points(group=DOMAIN_GROUP):
        if ep.name == name:
            register: Callable[..., None] = ep.load()
            register(reg, **kwargs)
            return reg
    raise KeyError(f"No RDE domain plug-in named {name!r}. Installed: {list_domain_plugins()}")
