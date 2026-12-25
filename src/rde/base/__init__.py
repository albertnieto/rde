"""Shared pieces every RDE tool may use. Nothing in here imports a tool.

- ``backend``: :class:`ArrayBackend` and ``get_backend`` / ``set_backend``
- ``machine``: what this machine can run (MLX, PyTorch) and a machine profile
- ``interfaces``: ``Domain``, ``Descriptor``, ``Metric``, ``Registry``, ...
- ``plugins``: load domains other packages install (``rde.domains`` entry points)
- ``search``: enumerate -> verify -> holdout -> rank engine
- ``archive``: a MAP-Elites style archive that keeps diverse good candidates
- ``numeric``: NaN-safe correlation, R², moments, imputation
- ``table``: ``FeatureTable`` and helpers for rows of numeric features
- ``progress``, ``events``, ``resilience``, ``jsonio``: progress callbacks,
  structured logs, soft-fail helpers, safe JSON writes
"""

from rde.base.backend import (
    ArrayBackend,
    BackendUnavailable,
    current_backend,
    get_backend,
    list_backends,
    register_backend,
    set_backend,
)
from rde.base.interfaces import (
    CallableDescriptor,
    CallableMetric,
    Descriptor,
    Domain,
    FamilySlice,
    InstanceRecord,
    Metric,
    QueryIntent,
    QueryTape,
    RecoveryDomain,
    RecoveryProtocol,
    Registry,
    SimpleFamilySlice,
    SynthesisDomain,
    SynthesisSolution,
)
from rde.base.search import HoldoutSearchResult, VerifyResult, search_with_holdout

__all__ = [
    "ArrayBackend",
    "BackendUnavailable",
    "CallableDescriptor",
    "CallableMetric",
    "Descriptor",
    "Domain",
    "FamilySlice",
    "HoldoutSearchResult",
    "InstanceRecord",
    "Metric",
    "QueryIntent",
    "QueryTape",
    "RecoveryDomain",
    "RecoveryProtocol",
    "Registry",
    "SimpleFamilySlice",
    "SynthesisDomain",
    "SynthesisSolution",
    "VerifyResult",
    "current_backend",
    "get_backend",
    "list_backends",
    "register_backend",
    "search_with_holdout",
    "set_backend",
]
