"""Tests for parameterized descriptor generators."""

from __future__ import annotations

import numpy as np

from rde.descriptors.compute import evaluate_template
from rde.descriptors.enumerate import enumerate_descriptor_templates
from rde.descriptors.materialize import materialize_template_column
from rde.descriptors.rank import rank_descriptor_generators
from rde.descriptors.spec import DescriptorTemplate


def test_template_spectral_sv_ratio():
    template = DescriptorTemplate(
        template_id="test.ratio",
        family="spectral",
        key="gen.spectral.sv_ratio_0_1",
        params={"kind": "sv_ratio", "i": 0, "j": 1},
    )
    arr = np.array([3.0, 2.0, 1.0, 0.5])
    val = evaluate_template(template, arr)
    assert np.isclose(val, 3.0 / 2.0)


def test_template_fourier_band_energy_power_of_two():
    templates = [t for t in enumerate_descriptor_templates() if t.family == "fourier"]
    assert templates
    n = 8
    arr = np.linspace(-1.0, 1.0, n)
    vals = [evaluate_template(t, arr) for t in templates[:3]]
    assert all(np.isfinite(v) for v in vals)
    assert all(0.0 <= v <= 1.0 for v in vals)


def test_rank_descriptor_generators_on_in_memory_arrays():
    """Templates are scored from per-row arrays the caller provides (no store)."""
    rng = np.random.default_rng(11)
    rows: list[dict] = []
    arrays: dict[tuple[str, int], np.ndarray] = {}
    for i in range(24):
        arr = rng.normal(size=16) * (1.0 + i / 6.0)
        iid = f"inst_{i}"
        arrays[(iid, 0)] = arr
        rows.append(
            {
                "instance_id": iid,
                "family_index": 0,
                "size": 4 + (i % 3) * 2,
                "seed": i,
                "stats.mean": float(np.mean(arr)),
                "stats.std": float(np.std(arr)),
                "target": float(np.linalg.norm(arr)),
            }
        )
    templates = enumerate_descriptor_templates(max_templates=40)
    ranked = rank_descriptor_generators(
        rows,
        arrays=arrays,
        target="target",
        templates=templates,
        max_derived=200,
        max_derived_depth=2,
        min_abs_r=0.0,
        max_results=5,
        include_derived=True,
    )
    assert ranked
    assert ranked[0].key
    assert {c.kind for c in ranked} <= {"template", "derived"}
    assert any(c.kind == "template" for c in ranked)


def test_rank_descriptor_generators_without_arrays_skips_templates():
    rows = [{"size": 4, "a": float(i), "b": float(i % 3), "target": 2.0 * i} for i in range(12)]
    ranked = rank_descriptor_generators(
        rows,
        target="target",
        templates=enumerate_descriptor_templates(max_templates=5),
        max_derived=50,
        min_abs_r=0.0,
    )
    assert ranked
    assert all(c.kind == "derived" for c in ranked)


def test_materialize_reduction_column_vectorized_matches_per_row():
    """_materialize_reduction_column batches rows by raveled array shape;
    verify that against a naive per-row reference, including ragged shapes
    (mixed array lengths) and a row with no matching array (NaN)."""
    rows = [
        {"instance_id": "a", "family_index": 0},
        {"instance_id": "b", "family_index": 0},
        {"instance_id": "c", "family_index": 1},
        {"instance_id": "d", "family_index": 1},
        {"instance_id": "missing", "family_index": 0},
    ]
    arrays = {
        ("a", 0): np.array([1.0, -2.0, 3.0]),
        ("b", 0): np.array([-4.0, 5.0, -6.0]),
        ("c", 1): np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
        ("d", 1): np.array([-1.0, -2.0, -3.0, -4.0, -5.0]),
    }

    def expected(template):
        out = []
        for row in rows:
            key = (str(row["instance_id"]), int(row["family_index"]))
            arr = arrays.get(key)
            if arr is None:
                out.append(np.nan)
                continue
            arr = np.asarray(arr, dtype=float)
            if template.family == "norm":
                p = template.params["p"]
                if p == float("inf"):
                    out.append(np.max(np.abs(arr)))
                else:
                    out.append(np.sum(np.abs(arr) ** p) ** (1.0 / p))
            elif template.params["kind"] == "quantile":
                out.append(np.quantile(arr, template.params["q"]))
            elif template.params["kind"] == "mad":
                med = np.median(arr)
                out.append(np.median(np.abs(arr - med)))
            elif template.params["kind"] == "iqr":
                q1, q3 = np.quantile(arr, [0.25, 0.75])
                out.append(q3 - q1)
        return np.array(out)

    templates = [
        DescriptorTemplate(template_id="t1", family="norm", key="gen.norm.l2", params={"p": 2.0}),
        DescriptorTemplate(template_id="t2", family="norm", key="gen.norm.linf", params={"p": float("inf")}),
        DescriptorTemplate(
            template_id="t3",
            family="stats",
            key="gen.stats.quantile_50",
            params={"kind": "quantile", "q": 0.5},
        ),
        DescriptorTemplate(template_id="t4", family="stats", key="gen.stats.mad", params={"kind": "mad"}),
        DescriptorTemplate(template_id="t5", family="stats", key="gen.stats.iqr", params={"kind": "iqr"}),
    ]
    for template in templates:
        values = materialize_template_column(rows, template, arrays)
        np.testing.assert_allclose(values, expected(template), equal_nan=True)


def test_materialize_sv_ratio_out_of_range_is_nan_not_crash():
    """Massive catalog asks for sv_ratio i,j up to 6; N=2 arrays have dim 4."""
    rows = [
        {"instance_id": "a", "family_index": 0},
        {"instance_id": "b", "family_index": 0},
    ]
    arrays = {
        ("a", 0): np.linspace(0.1, 1.0, 4),
        ("b", 0): np.linspace(0.2, 0.9, 4),
    }
    template = DescriptorTemplate(
        template_id="spectral_oob",
        family="massive_spectral",
        key="gen.massive.svd.ratio_4_5",
        params={"kind": "sv_ratio", "i": 4, "j": 5},
    )
    values = materialize_template_column(rows, template, arrays)
    assert values.shape == (2,)
    assert np.all(np.isnan(values))
    expected = np.array(
        [evaluate_template(template, arrays[(row["instance_id"], 0)]) for row in rows]
    )
    np.testing.assert_allclose(values, expected, equal_nan=True)


def test_materialize_transform_columns_match_per_row():
    rows = [
        {"instance_id": "a", "family_index": 0},
        {"instance_id": "b", "family_index": 0},
        {"instance_id": "c", "family_index": 0},
        {"instance_id": "missing", "family_index": 0},
    ]
    arrays = {
        ("a", 0): np.array([0.0, 1.0, 0.5, 0.25, 0.75, 0.0, 1.0, 0.5]),
        ("b", 0): np.array([-1.0, 0.5, 2.0, -0.25, 0.75, 1.0, -0.5, 0.25]),
        ("c", 0): np.array([[2.0, 1.0], [0.5, -1.0]]),
    }
    templates = [
        DescriptorTemplate(
            template_id="fourier",
            family="fourier",
            key="gen.fourier.band",
            params={"lo": 1, "hi": 4},
        ),
        DescriptorTemplate(
            template_id="spectral_vector",
            family="spectral",
            key="gen.spectral.vector_top",
            params={"kind": "top_k_energy", "k": 2},
        ),
        DescriptorTemplate(
            template_id="spectral_matrix",
            family="spectral",
            key="gen.spectral.matrix_ratio",
            params={"kind": "sv_ratio", "i": 0, "j": 1},
        ),
        DescriptorTemplate(
            template_id="autocorr",
            family="autocorr",
            key="gen.autocorr.lag1",
            params={"lag": 1},
        ),
        DescriptorTemplate(
            template_id="trimmed",
            family="stats",
            key="gen.stats.trimmed",
            params={"kind": "trimmed_mean", "frac": 0.25},
        ),
    ]
    for template in templates:
        values = materialize_template_column(rows, template, arrays)
        expected = np.array(
            [
                evaluate_template(template, arrays[(row["instance_id"], 0)])
                if (row["instance_id"], 0) in arrays
                else np.nan
                for row in rows
            ]
        )
        np.testing.assert_allclose(values, expected, equal_nan=True)
