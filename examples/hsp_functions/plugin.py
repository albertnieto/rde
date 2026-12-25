"""Register the hidden-subgroup example domain in an RDE registry."""

from __future__ import annotations

from typing import Any

from rde.base.interfaces import Registry


def register(reg: Registry, **_kwargs: Any) -> None:
    """Register the ``hsp_functions`` domain and its metrics."""
    from hsp_functions import hsp_functions_domain
    from hsp_functions.metrics import register_hsp_functions_metrics

    reg.register_domain(hsp_functions_domain())
    register_hsp_functions_metrics(reg)
