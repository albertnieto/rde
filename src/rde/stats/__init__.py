"""Statistics tools. Each module stands alone; import the one you need.

- ``statistics``: cluster bootstrap of Pearson r, Benjamini-Hochberg FDR, permutation max-statistic
- ``controls``: null baselines (size-and-index-only R², per-group median, permuted target)
- ``splits``: deterministic grouped train/test/holdout splits
- ``power_plan``: simulation-based power planning
- ``scaling``: log-scaling fits of a quantity against size
- ``baselines``: compare fitted scalings against known baselines
- ``obstructions``: find columns that grow fast with size (obstruction witnesses)
- ``calibration``: how well a measure separates known groups
"""
