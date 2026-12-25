"""Expression-evaluator backend names: strict GPU aliases, defaults follow rde.set_backend."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

import rde
from rde.base.machine import GpuBackendError, default_expr_backend, resolve_expr_backend
from rde.expression.ast import Expr
from rde.expression.batch import prepare_device_envs


def test_explicit_numpy_allowed():
    assert resolve_expr_backend("numpy") == "numpy"


def test_cpu_aliases_mean_torch_on_cpu():
    assert resolve_expr_backend("cpu") == "torch"
    assert resolve_expr_backend("torch_cpu") == "torch"
    assert resolve_expr_backend("torch_mps") == "torch_mps"


def test_unknown_name_fails_loudly():
    with pytest.raises(ValueError):
        resolve_expr_backend("abacus")


@patch("rde.base.machine.mlx_usable", return_value=False)
def test_gpu_alias_raises_without_mlx(_mock):
    with pytest.raises(GpuBackendError):
        resolve_expr_backend("metal")
    with pytest.raises(GpuBackendError):
        resolve_expr_backend("mlx")


@patch("rde.base.machine.mlx_usable", return_value=True)
def test_gpu_alias_resolves_to_mlx(_mock):
    assert resolve_expr_backend("mps") == "mlx"
    assert resolve_expr_backend("auto") == "mlx"


def test_default_follows_library_backend():
    previous = rde.current_backend()
    try:
        rde.set_backend("numpy")
        assert default_expr_backend() == "numpy"
        assert resolve_expr_backend(None) == "numpy"
    finally:
        rde.set_backend(previous)


@patch("rde.base.machine.mlx_usable", return_value=True)
def test_require_gpu_keeps_mlx_on_small_rows(_mock):
    pytest.importorskip("mlx")
    env = {"x": np.array([1.0, 2.0, 3.0])}
    backend, *_rest, reason = prepare_device_envs(
        env,
        "mlx",
        3,
        np.array([0.1, 0.2, 0.3]),
        require_gpu=True,
        requested_backend="mlx",
    )
    assert backend == "mlx"
    assert reason is None


def test_numpy_dispatch_matches_direct_eval():
    from rde.expression.evaluate import evaluate_expr

    env = {"a": np.array([1.0, 2.0]), "b": np.array([3.0, 4.0])}
    expr = Expr("add", left=Expr.var("a"), right=Expr.var("b"))
    np.testing.assert_allclose(evaluate_expr(expr, env), [4.0, 6.0])
