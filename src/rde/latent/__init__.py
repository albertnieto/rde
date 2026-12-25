"""Latent-variable tools: compress features and learn how states change.

- ``pca``: PCA, ridge regression helpers, latent-to-feature correlations
- ``autoencoder``: autoencoders on MLX, PyTorch or random features
- ``encoder``: encoder/decoder search from inputs to state vectors
- ``dynamics``: step predictors and linear state-to-state operators
- ``trajectory``, ``operator``, ``coordinates``, ``manifold``, ``cluster``:
  trajectory prediction, update predictors, linear coordinates, 2-D
  embeddings, k-means
- ``batches``: plain containers for the arrays these tools take
"""
