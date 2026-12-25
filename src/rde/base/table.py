"""Tables of numeric features: a columnar ``FeatureTable`` and row helpers.

Rows are plain dictionaries (one per instance or sample). ``FeatureTable``
stores their numeric columns as one matrix so many columns can be scored
against a target without rescanning the rows. The helpers below answer
common questions about such rows: which columns are numeric, which columns
correlate with a target, whether a correlation keeps its sign across sizes,
and simple summaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import math

import numpy as np

from rde.base.numeric import pearson_r, regression_r_squared, safe_pearson_r


@dataclass
class FeatureTable:
    """Numeric columns stored as a single matrix with name indexing."""

    columns: list[str]
    data: np.ndarray
    rows: list[dict[str, Any]]
    _index: dict[str, int] = field(default_factory=dict, repr=False)
    _correlate_cache: dict[tuple[str, float], list[dict[str, Any]]] = field(
        default_factory=dict, repr=False
    )

    def __post_init__(self) -> None:
        self._index = {name: i for i, name in enumerate(self.columns)}

    @classmethod
    def from_rows(
        cls,
        rows: list[dict[str, Any]],
        *,
        columns: list[str] | None = None,
        target: str | None = None,
    ) -> FeatureTable:
        cols = list(columns or numeric_columns(rows, exclude=set()))
        if target and target not in cols:
            cols.append(target)
        if not rows:
            return cls(columns=cols, data=np.zeros((0, len(cols))), rows=[])
        if not cols:
            return cls(columns=[], data=np.zeros((len(rows), 0)), rows=rows)
        data = np.column_stack(
            [
                np.asarray(
                    [row.get(column, float("nan")) for row in rows],
                    dtype=float,
                )
                for column in cols
            ]
        )
        return cls(columns=cols, data=data, rows=rows)

    def __len__(self) -> int:
        return self.data.shape[0]

    def take(self, indices: np.ndarray | list[int]) -> FeatureTable:
        """Return a row subset without rematerializing numeric columns."""
        selected = np.asarray(indices)
        if selected.dtype == bool:
            if selected.ndim != 1 or selected.size != len(self):
                raise ValueError("boolean indices must match the table row count")
            selected = np.flatnonzero(selected)
        selected = selected.astype(int, copy=False).reshape(-1)
        return FeatureTable(
            columns=list(self.columns),
            data=self.data[selected],
            rows=[self.rows[int(index)] for index in selected],
        )

    def has_column(self, name: str) -> bool:
        return name in self._index

    def column(self, name: str) -> np.ndarray:
        if name not in self._index:
            return np.full(len(self), float("nan"), dtype=float)
        return self.data[:, self._index[name]]

    def env(self, variables: list[str]) -> dict[str, np.ndarray]:
        return {var: self.column(var) for var in variables}

    def correlate_with_target(
        self,
        target: str,
        *,
        min_abs_r: float = 0.3,
        exclude: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        cache_key = (target, min_abs_r)
        if cache_key in self._correlate_cache:
            return list(self._correlate_cache[cache_key])

        skip = (exclude or set()) | {target}
        y = self.column(target)
        if np.isfinite(y).sum() < 3:
            return []

        groups = group_indices_by_size(self.rows)
        results: list[dict[str, Any]] = []
        for col in self.columns:
            if col in skip:
                continue
            x = self.column(col)
            mask = np.isfinite(x) & np.isfinite(y)
            if mask.sum() < 3:
                continue
            xv, yv = x[mask], y[mask]
            if float(np.std(xv)) == 0.0 or float(np.std(yv)) == 0.0:
                continue
            r = safe_pearson_r(xv, yv)
            if abs(r) >= min_abs_r:
                results.append(
                    {
                        "column": col,
                        "pearson_r": r,
                        "r_squared": regression_r_squared(x, y),
                        "cross_n_sign_stability": cross_n_sign_stability(
                            self.rows,
                            col,
                            target,
                            groups=groups,
                            x=x,
                            y=y,
                        ),
                        "n": int(mask.sum()),
                    }
                )
        results.sort(key=lambda d: -abs(d["pearson_r"]))
        self._correlate_cache[cache_key] = results
        return list(results)


def numeric_columns(rows: list[dict[str, Any]], *, exclude: set[str] | None = None) -> list[str]:
    skip = exclude or set()
    keys: set[str] = set()
    for row in rows:
        keys.update(row.keys())
    out: list[str] = []
    for key in sorted(keys):
        if key in skip:
            continue
        vals = [row.get(key) for row in rows]
        if all(isinstance(v, (int, float)) or v is None for v in vals):
            out.append(key)
    return out


def group_indices_by_size(rows: list[dict[str, Any]]) -> dict[Any, np.ndarray]:
    """Bucket row indices by ``size``.

    Callers that check cross-size stability for many candidates against the
    same ``rows`` (e.g. one ranking pass over hundreds of templates or
    thousands of GP candidates) should compute this once and reuse it,
    instead of rescanning ``rows`` per candidate.
    """
    groups: dict[Any, list[int]] = {}
    for i, row in enumerate(rows):
        size = row.get("size")
        if size is not None:
            groups.setdefault(size, []).append(i)
    return {size: np.array(idxs, dtype=int) for size, idxs in groups.items()}


def default_train_test_split(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray] | None:
    """Default extrapolation split: train on the smaller sizes, test on the larger ones.

    Returns ``None`` when fewer than two distinct sizes are present. Compute
    once per ranking pass and reuse across candidates via
    ``extrapolation_r_squared(..., split=...)``.
    """
    all_sizes = sorted({int(row["size"]) for row in rows if row.get("size") is not None})
    if len(all_sizes) < 2:
        return None
    n_split = max(1, len(all_sizes) // 2)
    train_sizes = set(all_sizes[:n_split])
    test_sizes = set(all_sizes[n_split:])
    train_idx = np.array([i for i, row in enumerate(rows) if row.get("size") in train_sizes], dtype=int)
    test_idx = np.array([i for i, row in enumerate(rows) if row.get("size") in test_sizes], dtype=int)
    return train_idx, test_idx


def cross_n_sign_stability(
    rows: list[dict[str, Any]],
    column: str,
    target: str,
    *,
    groups: dict[Any, np.ndarray] | None = None,
    x: np.ndarray | None = None,
    y: np.ndarray | None = None,
) -> float:
    """Fraction of size groups whose correlation sign matches the global sign.

    ``groups`` lets callers pass a precomputed ``group_indices_by_size(rows)``
    when scoring many columns/candidates against the same ``rows`` in one
    pass, instead of rescanning ``rows`` per call.

    ``x`` and ``y`` let columnar callers reuse arrays they already materialized
    instead of rebuilding both vectors from row dictionaries.
    """
    if x is None:
        x = np.array([row.get(column, float("nan")) for row in rows], dtype=float)
    else:
        x = np.asarray(x, dtype=float)
    if y is None:
        y = np.array([row.get(target, float("nan")) for row in rows], dtype=float)
    else:
        y = np.asarray(y, dtype=float)
    global_r = pearson_r(x, y)
    if not np.isfinite(global_r) or global_r == 0.0:
        return float("nan")
    if groups is None:
        groups = group_indices_by_size(rows)
    if len(groups) < 2:
        return float("nan")
    signs: list[float] = []
    global_sign = np.sign(global_r)
    for idxs in groups.values():
        if len(idxs) < 3:
            continue
        xv = x[idxs]
        yv = y[idxs]
        r = pearson_r(xv, yv)
        if np.isfinite(r) and r != 0.0:
            signs.append(float(np.sign(r) == global_sign))
    return float(np.mean(signs)) if signs else float("nan")


def correlate_with_target(
    rows: list[dict[str, Any]],
    target: str,
    *,
    min_abs_r: float = 0.3,
    exclude: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Regression R² and Pearson r of each numeric column against target."""
    return FeatureTable.from_rows(rows, target=target).correlate_with_target(
        target,
        min_abs_r=min_abs_r,
        exclude=exclude,
    )


def cross_n_report(
    rows: list[dict[str, Any]],
    target: str,
    *,
    min_abs_r: float = 0.2,
) -> list[dict[str, Any]]:
    """Columns correlated with target, ranked by cross-size sign stability."""
    hits = correlate_with_target(rows, target, min_abs_r=min_abs_r)
    stable = [h for h in hits if np.isfinite(h.get("cross_n_sign_stability", float("nan")))]
    stable.sort(
        key=lambda d: (
            -float(d.get("cross_n_sign_stability", 0.0)),
            -abs(d["pearson_r"]),
        )
    )
    stable_ids = {id(h) for h in stable}
    unstable = [h for h in hits if id(h) not in stable_ids]
    return stable + unstable


def correlation_matrix(
    rows: list[dict[str, Any]],
    columns: list[str],
) -> dict[str, Any]:
    """Pearson correlation matrix for selected numeric columns."""
    if not rows or not columns:
        return {"columns": [], "matrix": []}
    arrays = {
        col: np.array([row.get(col, float("nan")) for row in rows], dtype=float) for col in columns
    }
    n = len(columns)
    mat = np.full((n, n), float("nan"))
    for i, ci in enumerate(columns):
        for j, cj in enumerate(columns):
            if j < i:
                mat[i, j] = mat[j, i]
                continue
            xi, xj = arrays[ci], arrays[cj]
            mask = np.isfinite(xi) & np.isfinite(xj)
            if mask.sum() < 3:
                continue
            xv, yv = xi[mask], xj[mask]
            if float(np.std(xv)) == 0.0 or float(np.std(yv)) == 0.0:
                mat[i, j] = 1.0 if i == j else float("nan")
            else:
                mat[i, j] = safe_pearson_r(xv, yv)
            if i != j:
                mat[j, i] = mat[i, j]
    return {"columns": columns, "matrix": mat.tolist()}


def top_correlation_matrix(
    rows: list[dict[str, Any]],
    target: str,
    *,
    top_k: int = 12,
    min_abs_r: float = 0.2,
) -> dict[str, Any]:
    """Correlation matrix among target and top correlated columns."""
    hits = correlate_with_target(rows, target, min_abs_r=min_abs_r)
    cols = [target] + [h["column"] for h in hits[:top_k] if h["column"] != target]
    return correlation_matrix(rows, cols)


def distribution_summary(
    rows: list[dict[str, Any]],
    column: str,
    *,
    group_by: str | None = "size",
) -> list[dict[str, Any]]:
    """Mean/std/min/max of column, optionally grouped."""
    if group_by:

        def key(row: dict[str, Any]) -> Any:
            return row.get(group_by)

        groups: dict[Any, list[float]] = {}
        for row in rows:
            val = row.get(column)
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                groups.setdefault(key(row), []).append(float(val))
        out: list[dict[str, Any]] = []
        for gkey in sorted(groups, key=lambda k: (str(k), k)):
            vals = np.array(groups[gkey], dtype=float)
            out.append(
                {
                    group_by: gkey,
                    "column": column,
                    "count": int(vals.size),
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                }
            )
        return out

    vals = np.array(
        [float(row[column]) for row in rows if isinstance(row.get(column), (int, float))],
        dtype=float,
    )
    if vals.size == 0:
        return []
    return [
        {
            "column": column,
            "count": int(vals.size),
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
    ]


def outlier_rows(
    rows: list[dict[str, Any]],
    column: str,
    *,
    z_threshold: float = 2.5,
) -> list[dict[str, Any]]:
    """Return rows where column value exceeds z_threshold standard deviations."""
    vals = np.array([row.get(column, float("nan")) for row in rows], dtype=float)
    mask = np.isfinite(vals)
    if mask.sum() < 3:
        return []
    mu = float(np.mean(vals[mask]))
    sigma = float(np.std(vals[mask]))
    if sigma <= 0:
        return []
    out: list[dict[str, Any]] = []
    for row, val in zip(rows, vals):
        if not math.isfinite(float(val)):
            continue
        z = abs(float(val) - mu) / sigma
        if z >= z_threshold:
            tagged = dict(row)
            tagged["z_score"] = z
            tagged["outlier_column"] = column
            out.append(tagged)
    out.sort(key=lambda r: -float(r["z_score"]))
    return out
