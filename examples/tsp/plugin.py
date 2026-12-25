"""Register the TSP example domains in an RDE registry."""

from __future__ import annotations

from typing import Any

from rde.base.interfaces import Registry


def register(reg: Registry, *, max_bruteforce_n: int | None = None, **_kwargs: Any) -> None:
    """Register every TSP example domain (and the landscape-stats metrics)."""
    from tsp import (
        DEFAULT_MAX_BRUTEFORCE_N,
        circulant_symmetry_domain,
        clustered_domain,
        cost_landscape_domain,
        landscape_stats_domain,
        uniform_control_domain,
    )
    from tsp.landscape_stats_metrics import register_landscape_stats_metrics

    cap = DEFAULT_MAX_BRUTEFORCE_N if max_bruteforce_n is None else max_bruteforce_n
    reg.register_domain(clustered_domain(max_bruteforce_n=cap))
    reg.register_domain(uniform_control_domain(max_bruteforce_n=cap))
    reg.register_domain(circulant_symmetry_domain())
    reg.register_domain(cost_landscape_domain())
    reg.register_domain(landscape_stats_domain(max_bruteforce_n=cap))
    register_landscape_stats_metrics(reg)
