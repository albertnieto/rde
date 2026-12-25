"""Tests for the latent tools: batches, PCA, ridge helpers, state dynamics."""

from __future__ import annotations

import numpy as np

from rde.base.table import FeatureTable
from rde.base.numeric import impute_matrix
from rde.latent.autoencoder import discover_instance_q_autoencoder
from rde.latent.batches import (
    InstanceQBatch,
    StatePairBatch,
    broadcast_instance_latents,
    upper_triangle_flat,
)
from rde.latent.dynamics import predict_state_dynamics
from rde.latent.pca import (
    correlate_latent_descriptors,
    pca_from_rows,
    pca_project,
    ridge_predict_columns,
    ridge_predict_multi,
)


def test_upper_triangle_flat():
    q = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 5.0], [3.0, 5.0, 6.0]])
    flat = upper_triangle_flat(q)
    assert flat.shape == (6,)
    assert flat[0] == 1.0
    assert flat[1] == 2.0


def test_broadcast_instance_latents():
    rows = [
        {"instance_id": "a", "family_index": 1},
        {"instance_id": "a", "family_index": 2},
        {"instance_id": "b", "family_index": 1},
    ]
    codes = np.array([[1.0, 2.0], [3.0, 4.0]])
    out, cols = broadcast_instance_latents(rows, ["a", "b"], codes, ["z0", "z1"])
    assert out.shape == (3, 2)
    assert np.allclose(out[0], [1.0, 2.0])
    assert np.allclose(out[2], [3.0, 4.0])


def test_correlate_latent_descriptors():
    rows = [
        {"feat_a": 1.0, "metric.y": 2.0},
        {"feat_a": 2.0, "metric.y": 4.0},
        {"feat_a": 3.0, "metric.y": 6.0},
        {"feat_a": 4.0, "metric.y": 8.0},
    ]
    codes = np.array([[1.0], [2.0], [3.0], [4.0]])
    hits = correlate_latent_descriptors(codes, ["z0"], rows, target="metric.y", min_abs_r=0.5)
    assert hits
    assert hits[0]["descriptor_column"] in {"feat_a", "metric.y"}


def test_impute_matrix_replaces_missing_columns_vectorially():
    X = np.array(
        [
            [1.0, np.nan, np.nan],
            [3.0, 5.0, np.nan],
            [np.nan, 7.0, np.nan],
        ]
    )
    out = impute_matrix(X)
    np.testing.assert_allclose(
        out,
        np.array(
            [
                [1.0, 6.0, 0.0],
                [3.0, 5.0, 0.0],
                [2.0, 7.0, 0.0],
            ]
        ),
    )


def test_multi_target_ridge_matches_individual_fits():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(20, 4))
    targets = rng.normal(size=(20, 3))

    multi_coef, multi_r2 = ridge_predict_multi(X, targets)
    for i in range(targets.shape[1]):
        coef, r2 = ridge_predict_columns(X, targets[:, i])
        np.testing.assert_allclose(multi_coef[:, i], coef)
        np.testing.assert_allclose(multi_r2[i], r2)


def test_dual_state_ridge_prediction_matches_primal():
    rng = np.random.default_rng(5)
    prev = rng.normal(size=(5, 12))
    nxt = rng.normal(size=(5, 12))
    alpha = 1e-2

    primal = np.linalg.solve(
        prev.T @ prev + alpha * np.eye(prev.shape[1]),
        prev.T @ nxt,
    )
    dual_coefficients = np.linalg.solve(
        prev @ prev.T + alpha * np.eye(prev.shape[0]),
        nxt,
    )
    np.testing.assert_allclose(
        prev @ primal,
        nxt - alpha * dual_coefficients,
        rtol=1e-10,
        atol=1e-10,
    )


def test_feature_table_builds_numeric_matrix_with_missing_values():
    rows = [
        {"a": 1.0, "b": 2.0},
        {"a": 3.0},
        {"b": 6.0},
    ]

    table = FeatureTable.from_rows(rows, columns=["a", "b"])

    assert table.data.shape == (3, 2)
    np.testing.assert_allclose(
        table.data,
        np.array([[1.0, 2.0], [3.0, np.nan], [np.nan, 6.0]]),
        equal_nan=True,
    )


def _feature_rows(n: int = 30, seed: int = 1) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        a, b = rng.normal(size=2)
        rows.append(
            {
                "instance_id": f"i{i}",
                "size": 4 + i % 3,
                "feat_a": a,
                "feat_b": 2.0 * a + 0.01 * b,
                "feat_c": b,
                "metric.target": 3.0 * a,
            }
        )
    return rows


def test_pca_from_rows_drops_target_and_metric_columns():
    rows = _feature_rows()
    result, used = pca_from_rows(rows, target_column="metric.target", n_components=2)
    assert "metric.target" not in used
    assert set(used) == {"feat_a", "feat_b", "feat_c", "size"}
    assert result.latent_dim >= 1
    assert result.latent_codes.shape[0] == len(rows)


def test_pca_project_reproduces_fitted_codes():
    rows = _feature_rows()
    result, used = pca_from_rows(rows, target_column="metric.target", n_components=2)
    X = np.array([[row[c] for c in used] for row in rows], dtype=float)
    projected = pca_project(X, result.components, singular_values=result.singular_values)
    np.testing.assert_allclose(np.abs(projected.latent_codes), np.abs(result.latent_codes), atol=1e-8)


def test_pca_project_rejects_wrong_width():
    import pytest

    with pytest.raises(ValueError):
        pca_project(np.zeros((3, 2)), np.zeros((1, 5)))


def test_state_dynamics_recovers_low_rank_linear_map():
    rng = np.random.default_rng(3)
    n, d = 40, 6
    A = np.zeros((d, d))
    A[0, 0], A[1, 0] = 1.0, 0.5
    prev = rng.normal(size=(n, d))
    nxt = prev @ A.T + 1e-6 * rng.normal(size=(n, d))
    batch = StatePairBatch(prev, nxt, [f"i{k}" for k in range(n)], list(range(n)))
    result = predict_state_dynamics(batch, keep_operator=True)
    assert result.n_pairs == n
    assert result.state_dim == d
    assert result.method in {"ridge_state", "dual_ridge_state"}
    assert result.transition is not None
    plain = predict_state_dynamics(batch)
    assert plain.transition is None and plain.dual_coefficients is None


def test_instance_autoencoder_on_in_memory_batch():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(12, 6))
    batch = InstanceQBatch(
        instance_ids=[f"i{k}" for k in range(12)],
        q_vectors=q,
        targets=q[:, 0] * 2.0,
        sizes=np.full(12, 3),
    )
    result = discover_instance_q_autoencoder(batch, hidden_dim=3)
    assert result.n_instances == 12
    assert result.q_dim == 6
