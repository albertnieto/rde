"""NaN-safe numeric helpers: correlation, R², moments and imputation.

Every function returns ``NaN`` instead of raising or warning when a value is
undefined (too few finite points, constant input, extreme magnitude)."""

from __future__ import annotations

import math

import numpy as np


def safe_pearson_r(x: np.ndarray, y: np.ndarray, *, min_count: int = 2) -> float:
    """Pearson r, or NaN when undefined (no NumPy RuntimeWarning).

    Correlation is undefined when either series is non-finite, shorter than
    ``min_count``, has extreme magnitude, or has zero sample standard deviation.
    """
    xv = np.asarray(x, dtype=float).ravel()
    yv = np.asarray(y, dtype=float).ravel()
    if xv.size != yv.size or xv.size < min_count:
        return float("nan")
    mask = np.isfinite(xv) & np.isfinite(yv)
    if int(mask.sum()) < min_count:
        return float("nan")
    xs = xv[mask]
    ys = yv[mask]
    if not np.all(np.abs(xs) < 1e100) or not np.all(np.abs(ys) < 1e100):
        return float("nan")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        xstd = float(np.std(xs))
        ystd = float(np.std(ys))
        if not np.isfinite(xstd) or not np.isfinite(ystd) or xstd == 0.0 or ystd == 0.0:
            return float("nan")
        r = float(np.corrcoef(xs, ys)[0, 1])
    return r if np.isfinite(r) else float("nan")


def safe_skew(values: np.ndarray) -> float:
    """Sample skewness, or NaN for constant / too-short inputs."""
    from scipy import stats as sp_stats

    arr = np.asarray(values, dtype=float).ravel()
    if arr.size < 3 or float(np.std(arr)) == 0.0:
        return float("nan")
    return float(sp_stats.skew(arr))


def safe_kurtosis(values: np.ndarray) -> float:
    """Sample excess kurtosis, or NaN for constant / too-short inputs."""
    from scipy import stats as sp_stats

    arr = np.asarray(values, dtype=float).ravel()
    if arr.size < 4 or float(np.std(arr)) == 0.0:
        return float("nan")
    return float(sp_stats.kurtosis(arr))


def impute_matrix(X: np.ndarray) -> np.ndarray:
    """Replace NaN with column means (0 when column is all-NaN)."""
    out = np.asarray(X, dtype=float).copy()
    finite = np.isfinite(out)
    counts = finite.sum(axis=0)
    totals = np.sum(np.where(finite, out, 0.0), axis=0)
    means = np.divide(
        totals,
        counts,
        out=np.zeros_like(totals, dtype=float),
        where=counts > 0,
    )
    out[~finite] = np.broadcast_to(means, out.shape)[~finite]
    return out


def impute_column(col: np.ndarray) -> np.ndarray:
    """Replace NaN in a 1-D column."""
    out = np.asarray(col, dtype=float).copy()
    mask = np.isfinite(out)
    if not mask.all():
        fill = float(np.nanmean(out[mask])) if mask.any() else 0.0
        out[~mask] = fill
    return out


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    return safe_pearson_r(x, y, min_count=3)


def regression_r_squared(x: np.ndarray, y: np.ndarray) -> float:
    """Ordinary least-squares R² (not squared Pearson correlation)."""
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 3:
        return float("nan")
    xv = np.asarray(x[mask], dtype=float)
    yv = np.asarray(y[mask], dtype=float)
    # Expression search can emit huge magnitudes; reject before std/lstsq warns.
    if not np.all(np.abs(xv) < 1e100) or not np.all(np.abs(yv) < 1e100):
        return float("nan")
    with np.errstate(over="ignore", invalid="ignore"):
        xstd = float(np.std(xv))
    if not np.isfinite(xstd) or xstd == 0.0:
        return float("nan")
    design = np.column_stack([xv, np.ones_like(xv)])
    try:
        coef, _, rank, _ = np.linalg.lstsq(design, yv, rcond=None)
    except np.linalg.LinAlgError:
        return float("nan")
    if int(rank) < 2:
        return float("nan")
    pred = design @ coef
    if not np.all(np.isfinite(pred)):
        return float("nan")
    ss_res = float(np.sum((yv - pred) ** 2))
    ss_tot = float(np.sum((yv - np.mean(yv)) ** 2))
    if not np.isfinite(ss_res) or not np.isfinite(ss_tot) or ss_tot <= 0.0:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def r_squared(x: np.ndarray, y: np.ndarray) -> float:
    r = pearson_r(x, y)
    return float("nan") if math.isnan(r) else float(r * r)


def predictive_r_squared(predicted: np.ndarray, actual: np.ndarray) -> float:
    """Held-out R²: compare fixed predictions to actual targets (no refit)."""
    mask = np.isfinite(predicted) & np.isfinite(actual)
    if int(mask.sum()) < 3:
        return float("nan")
    pred = np.asarray(predicted[mask], dtype=float)
    actual_vals = np.asarray(actual[mask], dtype=float)
    if not np.all(np.abs(pred) < 1e100) or not np.all(np.abs(actual_vals) < 1e100):
        return float("nan")
    ss_res = float(np.sum((actual_vals - pred) ** 2))
    ss_tot = float(np.sum((actual_vals - np.mean(actual_vals)) ** 2))
    if not np.isfinite(ss_res) or not np.isfinite(ss_tot) or ss_tot <= 0.0:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)
