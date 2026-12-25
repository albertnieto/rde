"""Write representation-search and diagonalization results as JSON reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from rde.representation.operator import DiagonalizationCandidate
from rde.representation.search import SearchCandidate



def search_report_payload(candidates: Sequence[SearchCandidate]) -> dict[str, Any]:
    """JSON-serializable payload for a `search.rank_representations` result."""
    return {
        "kind": "representation_search_report",
        "candidates": [
            {
                "representation_id": c.representation_id,
                "complexity": c.complexity,
                "conversion_cost": c.conversion_cost,
                "certificate": c.certificate.to_payload(),
            }
            for c in candidates
        ],
    }


def write_search_report(candidates: Sequence[SearchCandidate], path: str | Path) -> Path:
    """Write `search_report_payload(candidates)` to `path` as indented JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(search_report_payload(candidates), indent=2))
    return out


def diagonalization_report_payload(candidates: Sequence[DiagonalizationCandidate]) -> dict[str, Any]:
    """JSON-serializable payload for an `operator.rank_by_diagonalization` result.

    Excludes `transported_operator` (a NumPy array, and reconstructible from
    the representation id + the original operator) — only the ranked
    summary is durable, not a redundant copy of derived data.
    """
    return {
        "kind": "operator_diagonalization_report",
        "candidates": [
            {"representation_id": c.representation_id, "off_diagonal_energy": c.off_diagonal_energy}
            for c in candidates
        ],
    }


def write_diagonalization_report(
    candidates: Sequence[DiagonalizationCandidate], path: str | Path
) -> Path:
    """Write `diagonalization_report_payload(candidates)` to `path` as indented JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(diagonalization_report_payload(candidates), indent=2))
    return out
