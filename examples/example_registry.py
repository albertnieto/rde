"""Build an RDE registry holding the example domains (no installation needed)."""

from __future__ import annotations

from rde.base.interfaces import Registry
from rde.features import register_builtin_descriptors, register_builtin_metrics


def build_registry(domain_id: str | None = None, **kwargs) -> Registry:
    """A registry with the built-in descriptors/metrics and every example domain.

    ``domain_id`` is only checked: a ``KeyError`` is raised if no example
    provides it.
    """
    from hsp_functions.plugin import register as register_hsp
    from tsp.plugin import register as register_tsp

    reg = Registry()
    register_builtin_descriptors(reg)
    register_builtin_metrics(reg)
    register_hsp(reg, **kwargs)
    register_tsp(reg, **kwargs)
    if domain_id is not None:
        reg.get_domain(domain_id)
    return reg
