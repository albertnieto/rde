"""Query-tape recovery: recover a hidden object from a limited number of queries.

A ``RecoveryDomain`` plants a hidden object and answers queries; a
``RecoveryProtocol`` sees only the ``QueryTape`` (the queries and answers)
and must return the hidden object exactly, within a query budget. This
package holds generic extractors, an enumerated program catalog, and the
search that scores programs on a discovery split and confirms them on a
held-out split. Divide/combine recurrences are in ``rde.synthesis``.
"""

from rde.base.interfaces import QueryTape, RecoveryDomain, RecoveryProtocol
from rde.recovery.extractors import (
    AdditiveGcdExtractor,
    AdditiveSumExtractor,
    XorCollisionExtractor,
    default_extractor_catalog,
)
from rde.recovery.programs import (
    ConfidentCollisionProgram,
    GroupClosureProgram,
    NearCollisionProgram,
    PairCombine,
    enumerate_recovery_programs,
)
from rde.recovery.search import RecoveryReport, RecoveryRow, evaluate_protocols
from rde.recovery.search_space import (
    RecoveryChainResult,
    enumerate_recovery_chains,
    search_recovery_chains,
)

__all__ = [
    "AdditiveGcdExtractor",
    "AdditiveSumExtractor",
    "ConfidentCollisionProgram",
    "GroupClosureProgram",
    "NearCollisionProgram",
    "PairCombine",
    "QueryTape",
    "RecoveryChainResult",
    "RecoveryDomain",
    "RecoveryProtocol",
    "RecoveryReport",
    "RecoveryRow",
    "XorCollisionExtractor",
    "default_extractor_catalog",
    "enumerate_recovery_chains",
    "enumerate_recovery_programs",
    "evaluate_protocols",
    "search_recovery_chains",
]
