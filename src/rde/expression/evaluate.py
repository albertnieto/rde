"""Evaluate expression trees on descriptor columns."""

from __future__ import annotations

import numpy as np

from rde.base.numeric import (  # noqa: F401  (part of the expression API)
    pearson_r,
    predictive_r_squared,
    r_squared,
    regression_r_squared,
)
from rde.expression.ast import Expr
from rde.expression.dispatch import evaluate_expr_with_backend


class _NumpyExprBackend:
    def env_len(self, env: dict[str, np.ndarray]) -> int:
        return len(next(iter(env.values()))) if env else 1

    def const(self, value: float, n: int) -> np.ndarray:
        return np.full(n, value)

    def var(self, key: str, env: dict[str, np.ndarray]) -> np.ndarray:
        if key not in env:
            raise KeyError(f"Unknown variable: {key!r}")
        return np.asarray(env[key], dtype=float)

    def neg(self, x: np.ndarray) -> np.ndarray:
        return -x

    def abs(self, x: np.ndarray) -> np.ndarray:
        return np.abs(x)

    def sqrt(self, x: np.ndarray) -> np.ndarray:
        return np.sqrt(np.maximum(x, 0.0))

    def log(self, x: np.ndarray) -> np.ndarray:
        return np.log(np.maximum(x, 1e-300))

    def exp(self, x: np.ndarray) -> np.ndarray:
        return np.exp(np.clip(x, -700, 700))

    def add(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a + b

    def sub(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a - b

    def mul(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        # Expression search can multiply two already-huge finite values
        # (e.g. clipped exp outputs ~1e304); keep IEEE inf without warning,
        # matching pow()'s overflow policy.
        with np.errstate(over="ignore", invalid="ignore"):
            return np.multiply(a, b)

    def div(self, num: np.ndarray, denom: np.ndarray) -> np.ndarray:
        return num / np.where(np.abs(denom) < 1e-12, np.nan, denom)

    def pow(self, base: np.ndarray, expn: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore", over="ignore"):
            return np.power(base, expn)


_NUMPY_BACKEND = _NumpyExprBackend()


def evaluate_expr(expr: Expr, env: dict[str, np.ndarray]) -> np.ndarray:
    """Vectorized evaluation; env maps variable names to equal-length arrays."""
    return evaluate_expr_with_backend(expr, env, _NUMPY_BACKEND)
