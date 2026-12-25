# Library tests

One folder per package in `src/rde/` (`base/`, `stats/`, `latent/`, ...).
These tests never import the examples.

Helpers used by several tests:

- `synthetic_poly.py`, `block_separable.py`: two small toy domains
- `vm_toy.py`: an end-to-end program-search demonstration for `rde.substrate`
- `helpers.py`: a ready-made registry

`test_import_boundaries.py` enforces which packages may import which.

```bash
.venv/bin/python -m pytest -n auto tests/rde
```
