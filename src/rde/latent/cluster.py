"""K-means clustering of feature rows."""

from __future__ import annotations

from typing import Any

import numpy as np

from rde.base.numeric import impute_matrix
from rde.base.table import FeatureTable


def kmeans_clusters(
    rows: list[dict[str, Any]],
    columns: list[str],
    *,
    k: int = 3,
    max_iter: int = 50,
    seed: int = 0,
) -> dict[str, Any]:
    """Simple k-means on selected columns on selected numeric columns of ``rows``."""
    if not rows or not columns or k < 1:
        return {"k": k, "labels": [], "centroids": []}
    rng = np.random.default_rng(seed)
    X = impute_matrix(FeatureTable.from_rows(rows, columns=columns).data)
    n = X.shape[0]
    k = min(k, n)
    if k == 0:
        return {"k": 0, "labels": [], "centroids": []}
    centroids = X[rng.choice(n, size=k, replace=False)]
    labels = np.zeros(n, dtype=int)
    for _ in range(max_iter):
        dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        new_centroids = np.array([X[labels == j].mean(axis=0) if (labels == j).any() else centroids[j] for j in range(k)])
        if np.allclose(new_centroids, centroids):
            break
        centroids = new_centroids
    return {
        "k": k,
        "labels": labels.tolist(),
        "centroids": centroids.tolist(),
        "columns": columns,
    }
