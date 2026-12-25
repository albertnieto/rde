"""Representations as first-class objects, and tools to search and check them.

An object (a vector, a matrix, ...) can be written in many representations.
Moving between them is a transformation with its own cost and exactness.
This package makes that explicit and searchable. Nothing in it is tied to a
research area; domains supply their own data.

Main pieces:

- ``object``, ``representation``, ``transformation``, ``equivalence``,
  ``certificate``, ``complexity``: the basic types and round-trip checks
- ``graph``: representations as nodes, transformations as costed edges,
  cheapest-path search
- ``array_backend``, ``grammar``, ``search``: a fixed set of batched
  primitives (DFT, DCT, differences, sorting, polynomial bases, ...) and
  exhaustive ranking of them on a batch of data
- ``layered``, ``program_search``: compositions of primitives (depth 2 and
  depth K), always ranked on an independent holdout batch
- ``adaptive``: a data-fitted (PCA/KLT) basis compared on holdout data
- ``holdout``: checks that a ranking does not claim compression it lacks
- ``pareto``: multi-objective ranking (complexity, cost, error)
- ``cost``: asymptotic operation-count estimate per primitive
- ``operator``, ``operator_discovery``: move a linear operator between
  representations; recover an unknown operator from samples
- ``structure``: checks for sparsity, periodicity, low rank, separability,
  conservation, duality
- ``equivalence_types``: exact equality, linear isomorphism, isometry,
  unitary equivalence, graph structure-preserving maps
- ``symbolic``, ``topology``: exact (SymPy) proofs and a topological
  homeomorphism check, kept separate from numeric certificates
- ``report``: JSON reports of search results
"""

from __future__ import annotations

from rde.representation.adaptive import (
    KltHoldoutComparison,
    KltNoiseSensitivityPoint,
    build_klt_representation,
    fit_klt_basis,
    low_rank_factor_batch,
    run_klt_holdout_comparison,
    run_klt_noise_sensitivity,
)
from rde.representation.array_backend import (
    ArraySearchBackend,
    MlxSearchBackend,
    NumpySearchBackend,
    get_array_backend,
)
from rde.representation.certificate import Certificate, certify_roundtrip
from rde.representation.complexity import ComplexityModel, serialized_size_complexity
from rde.representation.cost import computational_cost
from rde.representation.equivalence import EquivalenceResult, check_roundtrip
from rde.representation.equivalence_types import (
    EquivalenceClaim,
    StructurePreservingMapClaim,
    check_exact_equality,
    check_isometry,
    check_linear_isomorphism,
    check_structure_preserving_map,
    check_unitary_equivalence,
)
from rde.representation.grammar import build_primitive_representations, primitive_names
from rde.representation.graph import RepresentationGraph, TransformationPath
from rde.representation.holdout import HoldoutAudit, audit_holdout
from rde.representation.layered import (
    build_layered_representations,
    compose_layers,
    stage2_primitive_names,
)
from rde.representation.object import Object
from rde.representation.operator import (
    DiagonalizationCandidate,
    linear_probe_matrices,
    off_diagonal_energy,
    probe_encode_matrix,
    rank_by_diagonalization,
    transport_operator,
)
from rde.representation.operator_discovery import (
    OperatorRecovery,
    discover_and_rank_diagonalization,
    discover_linear_operator,
)
from rde.representation.pareto import (
    OBJECTIVE_NAMES,
    ParetoResult,
    canonical_representation,
    dominance_matrix,
    objectives_from_candidates,
    pareto_rank,
    weighted_score,
)
from rde.representation.program_search import (
    ChainSearchResult,
    atomic_registry,
    enumerate_chains,
    search_chains,
)
from rde.representation.report import (
    diagonalization_report_payload,
    search_report_payload,
    write_diagonalization_report,
    write_search_report,
)
from rde.representation.representation import Representation
from rde.representation.search import SearchCandidate, best_representation, rank_representations
from rde.representation.structure import (
    StructureClaim,
    check_conservation,
    check_duality,
    check_low_rank,
    check_periodicity,
    check_separability,
    check_sparsity,
)
from rde.representation.symbolic import (
    FormalCertificate,
    discover_parity_claim,
    prove_vandermonde_inverse,
)
from rde.representation.topology import (
    HomeomorphismClaim,
    canonical_representative,
    check_map_continuity_sampled,
    check_naive_branch_inverse_discontinuous,
    check_quotient_injective_sampled,
    check_quotient_well_defined,
    prove_rotation_quotient_injective,
    prove_rotation_quotient_well_defined,
)
from rde.representation.transformation import Transformation

__all__ = [
    "ArraySearchBackend",
    "Certificate",
    "ChainSearchResult",
    "ComplexityModel",
    "DiagonalizationCandidate",
    "EquivalenceClaim",
    "EquivalenceResult",
    "FormalCertificate",
    "HoldoutAudit",
    "HomeomorphismClaim",
    "KltHoldoutComparison",
    "KltNoiseSensitivityPoint",
    "MlxSearchBackend",
    "NumpySearchBackend",
    "OBJECTIVE_NAMES",
    "Object",
    "OperatorRecovery",
    "ParetoResult",
    "Representation",
    "RepresentationGraph",
    "SearchCandidate",
    "StructureClaim",
    "StructurePreservingMapClaim",
    "Transformation",
    "TransformationPath",
    "atomic_registry",
    "audit_holdout",
    "best_representation",
    "build_klt_representation",
    "build_layered_representations",
    "build_primitive_representations",
    "canonical_representation",
    "canonical_representative",
    "certify_roundtrip",
    "check_conservation",
    "check_duality",
    "check_exact_equality",
    "check_isometry",
    "check_linear_isomorphism",
    "check_low_rank",
    "check_map_continuity_sampled",
    "check_naive_branch_inverse_discontinuous",
    "check_periodicity",
    "check_quotient_injective_sampled",
    "check_quotient_well_defined",
    "check_roundtrip",
    "check_separability",
    "check_sparsity",
    "check_structure_preserving_map",
    "check_unitary_equivalence",
    "compose_layers",
    "computational_cost",
    "diagonalization_report_payload",
    "discover_and_rank_diagonalization",
    "discover_linear_operator",
    "discover_parity_claim",
    "dominance_matrix",
    "enumerate_chains",
    "fit_klt_basis",
    "get_array_backend",
    "linear_probe_matrices",
    "low_rank_factor_batch",
    "objectives_from_candidates",
    "off_diagonal_energy",
    "pareto_rank",
    "primitive_names",
    "probe_encode_matrix",
    "prove_rotation_quotient_injective",
    "prove_rotation_quotient_well_defined",
    "prove_vandermonde_inverse",
    "rank_by_diagonalization",
    "rank_representations",
    "run_klt_holdout_comparison",
    "run_klt_noise_sensitivity",
    "search_chains",
    "search_report_payload",
    "serialized_size_complexity",
    "stage2_primitive_names",
    "transport_operator",
    "weighted_score",
    "write_diagonalization_report",
    "write_search_report",
]
