"""The toolbox tour script runs end to end and finds what it should."""

from __future__ import annotations

import pytest

import rde
from toolbox_tour import main


@pytest.fixture(autouse=True)
def _restore_backend():
    previous = rde.current_backend()
    yield
    rde.set_backend(previous)


def test_toolbox_tour_runs_and_finds_the_snr_signal(capsys):
    result = main()
    out = capsys.readouterr().out
    assert [line[:3] for line in out.splitlines()] == ["[1]", "[2]", "[3]", "[4]", "[5]", "[6]"]
    assert result["n_significant"] >= 1
    assert abs(result["best_r"]) > 0.8
    assert result["formula_r2"] > 0.5
    assert result["simplest"][0] in {"dft", "dft_full", "dct"}
