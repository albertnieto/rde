"""Soft-fail / skip-one resilience: one bad item must not abort RDE stages."""

from __future__ import annotations

import numpy as np

from rde.symbolic.rediscovery import assess_rediscovery
from rde.expression.ast import Expr
from rde.expression.batch import evaluate_chunk, score_expression
from rde.base.resilience import soft_call, soft_map


def test_soft_call_returns_fallback_and_records_error():
    errors: list[dict] = []
    out = soft_call("boom", lambda: (_ for _ in ()).throw(RecursionError("deep")), fallback=42, errors=errors)
    assert out == 42
    assert errors and errors[0]["stage"] == "boom"
    assert "RecursionError" in errors[0]["error"]


def test_soft_map_skips_bad_items():
    def fn(x: int) -> int:
        if x == 3:
            raise ValueError("bad")
        return x * 2

    out = soft_map("items", [1, 2, 3, 4], fn, skip_value=None)
    assert out == [2, 4, None, 8]


def test_score_expression_skips_recursion_error(monkeypatch):
    import rde.expression.batch as batch

    def boom(*_a, **_k):
        raise RecursionError("too deep")

    monkeypatch.setattr(batch, "_eval_values", boom)
    env = {"x": np.arange(8, dtype=float)}
    target = np.arange(8, dtype=float)
    assert score_expression(Expr.var("x"), env, target, backend="numpy") is None


def test_ranker_safe_chunk_degrades_to_per_expression(monkeypatch):
    import rde.expression.ranker as ranker_mod
    from rde.expression.ranker import ConjectureRanker

    ranker = ConjectureRanker(target_column="y", min_abs_r=0.0)
    env = {"x": np.linspace(0, 1, 16)}
    target = env["x"] * 2
    real_eval = evaluate_chunk

    def selective(*args, **kwargs):
        # Multi-expr chunk fails; single-expr retries succeed.
        if len(args[0]) > 1:
            raise RuntimeError("chunk failed")
        return real_eval(*args, **kwargs)

    monkeypatch.setattr(ranker_mod, "evaluate_chunk", selective)
    hits = ranker._safe_evaluate_chunk(
        [Expr.var("x"), Expr("add", left=Expr.var("x"), right=Expr.const(1.0))],
        env,
        target,
        backend="numpy",
        mlx_env=None,
        torch_env=None,
        target_mlx=None,
        force_gpu=False,
    )
    assert hits  # at least one candidate survives


def test_assess_rediscovery_soft_fails(monkeypatch):
    import rde.symbolic.rediscovery as red

    monkeypatch.setattr(
        red,
        "_assess_rediscovery_inner",
        lambda *_a, **_k: (_ for _ in ()).throw(RecursionError("seed boom")),
    )
    rows = [{"x": float(i), "target": float(i)} for i in range(40)]
    assessment = assess_rediscovery(
        rows,
        "target",
        programs=[{"expression": "x", "fitness": 0.9, "pearson_r": 0.9}],
        variables=["x"],
        n_splits=3,
    )
    assert assessment.rediscovered is False
    assert assessment.criteria.get("soft_failed") is True
