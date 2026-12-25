"""Tests for obstruction harness (v0.2)."""

from __future__ import annotations

from rde.stats.obstructions import panel_summary, witness_panel
from rde.stats.scaling import fit_log_scaling
from tests.rde.helpers import obstruction_rows


def test_witness_panel_finds_columns():
    rows = obstruction_rows([4, 6, 8])
    panel = witness_panel(rows, "metric.log_slice_rank")
    assert len(panel) >= 2


def test_scaling_detects_exponential():
    rows = obstruction_rows([4, 6, 8, 10])
    fit = fit_log_scaling(rows, "dynamics.slice_rank_end")
    assert fit is not None
    assert fit.exponential_growth



def test_panel_summary_negative_outcome():
    rows = obstruction_rows([4, 6, 8, 10])
    summary = panel_summary(witness_panel(rows, "metric.log_slice_rank"))
    assert summary["n_witnesses"] >= 1
