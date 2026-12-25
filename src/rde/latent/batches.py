"""Plain data containers for the latent-variable tools, and row-to-matrix helpers.

These hold arrays the caller already has. Loading them from files or a
database is up to the caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np

from rde.base.table import FeatureTable


def upper_triangle_flat(q: np.ndarray) -> np.ndarray:
    """Upper triangle (with diagonal) of a square matrix, as a flat vector."""
    q = np.asarray(q, dtype=float)
    if q.ndim != 2 or q.shape[0] != q.shape[1]:
        raise ValueError(f"matrix must be square 2D, got shape {q.shape}")
    idx = np.triu_indices(q.shape[0])
    return q[idx]


def build_feature_matrix_from_rows(
    rows: list[dict[str, Any]],
    *,
    columns: list[str] | None = None,
    target: str | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Build ``(X, column_names)`` from feature rows."""
    table = FeatureTable.from_rows(rows, columns=columns, target=target)
    return table.data, table.columns


def split_rows_by_size(
    rows: list[dict[str, Any]],
) -> dict[int, list[dict[str, Any]]]:
    groups: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        size = row.get("size")
        if size is not None:
            groups.setdefault(int(size), []).append(row)
    return groups


@dataclass
class InstanceQBatch:
    """One input vector per instance (``q_vectors``) with one target value each."""

    instance_ids: list[str]
    q_vectors: np.ndarray
    targets: np.ndarray
    sizes: np.ndarray


@dataclass
class StatePairBatch:
    """Pairs of consecutive state vectors ``state_r -> state_{r+1}``."""

    prev_states: np.ndarray
    next_states: np.ndarray
    instance_ids: list[str]
    r_indices: list[int]


@dataclass
class RepresentationBatch:
    """Per-sample inputs ``(q_vector, r)`` with the state vector to reconstruct."""

    instance_ids: list[str]
    r_indices: np.ndarray
    sizes: np.ndarray
    q_vectors: np.ndarray
    state_vectors: np.ndarray

    @property
    def n_samples(self) -> int:
        return int(self.state_vectors.shape[0]) if self.state_vectors.size else 0

    @property
    def state_dim(self) -> int:
        return int(self.state_vectors.shape[1]) if self.state_vectors.ndim == 2 and self.state_vectors.size else 0


@dataclass
class FeatureDataset:
    """In-memory dataset: features matrix, target vector, column names, source rows."""

    features: np.ndarray
    target: np.ndarray
    columns: list[str]
    rows: list[dict[str, Any]]

    def __len__(self) -> int:
        return int(self.features.shape[0])

    def batches(self, batch_size: int = 64) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        n = len(self)
        if n == 0:
            return iter(())
        bs = max(1, batch_size)
        for start in range(0, n, bs):
            end = min(start + bs, n)
            yield self.features[start:end], self.target[start:end]


def build_feature_dataset(
    rows: list[dict[str, Any]],
    *,
    target: str,
    feature_columns: list[str] | None = None,
    exclude_prefixes: tuple[str, ...] = ("metric.", "run_id"),
    exclude: set[str] | None = None,
) -> FeatureDataset:
    """Turn feature rows into a :class:`FeatureDataset` (features matrix + target).

    Without ``feature_columns``, every numeric column except the target, the
    ``exclude`` set and columns starting with ``exclude_prefixes`` is used.
    """
    X, cols = build_feature_matrix_from_rows(rows, target=target)
    skip = set(exclude or ())
    use_cols = feature_columns or [
        c
        for c in cols
        if c != target and c not in skip and not any(c.startswith(p) for p in exclude_prefixes)
    ]
    idx = [cols.index(c) for c in use_cols if c in cols]
    target_arr = np.array([row.get(target, float("nan")) for row in rows], dtype=float)
    return FeatureDataset(X[:, idx], target_arr, use_cols, rows)


def broadcast_instance_latents(
    rows: list[dict[str, Any]],
    instance_ids: list[str],
    latent_codes: np.ndarray,
    columns: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Expand per-instance latent codes to one row per (instance, r) feature row."""
    if not rows or latent_codes.size == 0:
        return np.zeros((len(rows), latent_codes.shape[1] if latent_codes.ndim == 2 else 0)), columns
    lookup = {iid: latent_codes[i] for i, iid in enumerate(instance_ids)}
    dim = latent_codes.shape[1]
    out = np.full((len(rows), dim), np.nan, dtype=float)
    for i, row in enumerate(rows):
        code = lookup.get(str(row.get("instance_id", "")))
        if code is not None:
            out[i] = code
    return out, columns


def build_torch_dataset(
    dataset: FeatureDataset,
) -> Any | None:
    """Optional PyTorch ``TensorDataset`` wrapper; None if torch unavailable."""
    try:
        import torch
        from torch.utils.data import TensorDataset
    except ImportError:
        return None
    x = torch.tensor(np.nan_to_num(dataset.features, nan=0.0), dtype=torch.float32)
    y = torch.tensor(np.nan_to_num(dataset.target, nan=0.0), dtype=torch.float32)
    return TensorDataset(x, y)
