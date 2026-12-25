"""The HSP protocol-search campaign verdict (moved from the library)."""

from __future__ import annotations

from hsp_functions.protocol_campaign import (
    CONFIRMATORY_SIZES,
    PIPELINE_PROTOCOL_BY_FAMILY,
    assess_protocol_search,
)
from rde.recovery.search import RecoveryRow


def _pipeline_rows() -> list[RecoveryRow]:
    rows: list[RecoveryRow] = []
    for size in CONFIRMATORY_SIZES:
        for family, proto in PIPELINE_PROTOCOL_BY_FAMILY.items():
            for seed in (0, 1):
                rows.append(RecoveryRow(proto, family, size, seed, True, 1, 1, 64))
    return rows


def test_assess_protocol_search_null_without_discovery_lead():
    rows = _pipeline_rows()
    for size in CONFIRMATORY_SIZES:
        rows.append(
            RecoveryRow("xor_collision_mode", "heisenberg_noncentral", size, 1, False, None, 2, 64)
        )
    verdict = assess_protocol_search(rows)
    assert verdict.pipeline_ok is True
    assert verdict.verdict == "NULL"
    assert verdict.grade == 0


def test_assess_protocol_search_signal_when_new_protocol_confirms():
    rows = _pipeline_rows()
    for size in CONFIRMATORY_SIZES:
        for seed in (0, 1):
            rows.append(RecoveryRow("xor_mode_high_half", "heisenberg_noncentral", size, seed, True, 3, 3, 64))
    verdict = assess_protocol_search(rows)
    assert verdict.verdict == "SIGNAL"
    assert verdict.confirmed == ("xor_mode_high_half",)
