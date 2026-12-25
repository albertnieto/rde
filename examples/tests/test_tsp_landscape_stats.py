"""`tsp_landscape_stats`'s `repr.best_complexity` wiring.

Domain-integration gap closure: `tsp.representations` already
ran `rde.representation` against real TSP distance profiles as exploratory
tooling (no contract, no predictor column). This wires the same mechanism
into `TspLandscapeStatsDomain.primitive_features` as a real, contract-tracked
predictor -- same pattern as `hsp_functions`'s `repr.best_complexity`
(`examples/hsp_functions/domain.py`).
"""

from __future__ import annotations

import numpy as np

from example_registry import build_registry
from tsp.landscape_stats import TspLandscapeStatsDomain


def test_repr_best_complexity_present_and_finite_across_sizes():
    dom = TspLandscapeStatsDomain()
    for size in (4, 6, 9):
        [inst] = dom.generate(n=1, size=size, seed=5)
        cache = dom.prepare_instance(inst)
        feats = dom.primitive_features(inst, cache=cache)
        assert "repr.best_complexity" in feats
        assert np.isfinite(feats["repr.best_complexity"])


def test_repr_best_complexity_never_reads_tour_costs():
    """Computed purely from D -- must be identical whether or not `costs` was ever touched."""
    dom = TspLandscapeStatsDomain()
    [inst] = dom.generate(n=1, size=5, seed=9)
    cache = dom.prepare_instance(inst)
    feats_with_costs = dom.primitive_features(inst, cache=cache)

    d = cache["D"]
    fake_cache = {"D": d, "costs": np.full_like(cache["costs"], np.nan)}
    feats_without_real_costs = dom.primitive_features(inst, cache=fake_cache)
    assert (
        feats_with_costs["repr.best_complexity"] == feats_without_real_costs["repr.best_complexity"]
    )


def test_domain_registered_via_plugin_loader():
    reg = build_registry("tsp_landscape_stats")
    dom = reg.get_domain("tsp_landscape_stats")
    assert dom.domain_id == "tsp_landscape_stats"
