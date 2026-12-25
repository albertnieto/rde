"""A short tour: chain five RDE tools on one small dataset.

The data: noisy sine waves of different lengths. Each signal has a hidden
signal-to-noise ratio (SNR). We pretend we do not know how the SNR shows up
in the data, and use RDE to find out.

1. backend         choose the array library
2. features        turn each signal into a row of numbers
3. stats           which numbers track the SNR? (with an FDR correction
                   and a bootstrap confidence interval)
4. expression      search small formulas that predict the SNR
5. representation  which representation makes the clean signals simplest?
6. latent          does PCA over the numbers recover the SNR on its own?

Run from the repository root:

    .venv/bin/python examples/toolbox_tour.py
"""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr

import rde
from rde.base.table import correlate_with_target
from rde.expression import enumerate_expressions
from rde.expression.ranker import ConjectureRanker
from rde.features.spectral import descriptor as spectral_descriptor
from rde.latent.pca import pca_from_rows
from rde.representation import rank_representations
from rde.stats.statistics import benjamini_hochberg, cluster_bootstrap_pearson

TARGET = "metric.snr"


def make_signals(n_per_size: int = 40, sizes=(16, 32, 64), seed: int = 0):
    """Noisy sines. Returns (list of (instance_id, size, snr, signal), clean batch)."""
    rng = np.random.default_rng(seed)
    out = []
    for n in sizes:
        t = np.arange(n) / n
        for i in range(n_per_size):
            snr = float(rng.uniform(0.2, 5.0))
            freq = int(rng.integers(1, 4))
            clean = np.sin(2 * np.pi * freq * t + rng.uniform(0, 2 * np.pi))
            noisy = clean + rng.normal(scale=1.0 / snr, size=n)
            out.append((f"n{n}_{i}", n, snr, noisy))
    t = np.arange(32) / 32
    clean_batch = np.stack([np.sin(2 * np.pi * k * t) for k in (1, 2, 3)])
    return out, clean_batch


def feature_rows(signals) -> list[dict]:
    """Step 2: spectral descriptors of each signal's Fourier magnitudes."""
    rows = []
    for instance_id, n, snr, x in signals:
        magnitudes = np.abs(np.fft.rfft(x))[1:]  # drop the constant term
        row = {"instance_id": instance_id, "size": n, TARGET: snr}
        row.update(spectral_descriptor(None, None, magnitudes))
        rows.append(row)
    return rows


def main() -> dict:
    # 1. Backend: "auto" means MLX on Apple Silicon, NumPy elsewhere.
    rde.set_backend("auto")
    print(f"[1] backend: {rde.get_backend().name}  ({rde.machine_profile().profile_id})")

    signals, clean_batch = make_signals()
    rows = feature_rows(signals)
    features = sorted(k for k in rows[0] if k.startswith("spectral."))
    print(f"[2] features: {len(rows)} signals x {len(features)} numbers")

    # 3. Stats: correlation of every feature with the SNR, then a
    #    Benjamini-Hochberg correction because we tested many features.
    hits = correlate_with_target(rows, TARGET, min_abs_r=0.0, exclude={"size"})
    y = np.array([r[TARGET] for r in rows])
    p_values = [pearsonr([r[h["column"]] for r in rows], y).pvalue for h in hits]
    fdr = benjamini_hochberg(p_values, alpha=0.05)
    significant = [h for h, (_, _, keep) in zip(hits, fdr) if keep]
    best = max(significant, key=lambda h: abs(h["pearson_r"]))
    ci = cluster_bootstrap_pearson(rows, best["column"], TARGET, n_bootstrap=300)
    print(
        f"[3] stats: {len(significant)}/{len(hits)} features pass FDR 5%; "
        f"best {best['column']} r={best['pearson_r']:+.2f} "
        f"(95% CI {ci['ci_low']:+.2f}..{ci['ci_high']:+.2f})"
    )

    # 4. Expression search: small formulas over the top features.
    top = [h["column"] for h in sorted(significant, key=lambda h: -abs(h["pearson_r"]))[:3]]
    ranker = ConjectureRanker(target_column=TARGET, min_abs_r=0.3, max_results=3)
    candidates = list(enumerate_expressions(top, max_depth=2, max_candidates=2000))
    conjectures = ranker.rank_expressions(rows, candidates, variables=top)
    formula = conjectures[0]
    print(f"[4] best formula: {formula.expression}  (R²={formula.r_squared:.2f})")

    # 5. Representation search on clean sines: the Fourier-type
    #    representations should come out simplest.
    ranked = rank_representations(clean_batch, n=clean_batch.shape[1])
    simplest = [c.representation_id for c in ranked[:3]]
    print(f"[5] simplest representations of clean sines: {', '.join(simplest)}")

    # 6. Latent: PCA over the features only (the SNR is left out).
    pca, used = pca_from_rows(rows, target_column=TARGET, n_components=3, exclude={"size"})
    pc_r = max(pca.target_correlations.values(), key=abs)
    print(
        f"[6] PCA over {len(used)} features: "
        f"first component explains {pca.explained_variance_ratio[0]:.0%} of variance; "
        f"best component vs SNR r={pc_r:+.2f}"
    )

    return {
        "backend": rde.get_backend().name,
        "best_feature": best["column"],
        "best_r": best["pearson_r"],
        "n_significant": len(significant),
        "formula": formula.expression,
        "formula_r2": formula.r_squared,
        "simplest": simplest,
        "pca_r": pc_r,
    }


if __name__ == "__main__":
    main()
