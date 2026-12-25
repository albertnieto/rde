# RDE repository instructions

## Git and environment

Work on `main` directly. Do not create branches, PRs, or commits unless the
user explicitly asks. Preserve unrelated changes and never use destructive
reset/checkout commands.

Use the repository environment for every command:

```bash
.venv/bin/python3 -c "import rde; print(rde.machine_profile())"
.venv/bin/python3 -m pytest -n auto
```

Never debug project dependencies with system Python. Before backend or GPU
claims, use the detected `profile_id`: `apple_silicon_mac` uses MLX as the
primary backend; `intel_mac` and `linux` use NumPy/CPU unless torch/CUDA is
requested.

## What RDE is

RDE (`src/rde/`) is a universal toolbox library: independent tools on a small
shared base, in the style of `qcml` (abstract classes, backend chosen by name
with `rde.set_backend`). Read
[`docs/design/2026-12-25-toolbox-refactor.md`](docs/design/2026-12-25-toolbox-refactor.md)
before structural changes.

- No CLI, run pipeline, run store, outcome grades or experiment gates in the
  library. Methodology is built later as a separate layer; the old
  methodology docs are in [`docs/methodology/`](docs/methodology/).
- No research-area bias: no QPFA, QUBO, coined-walk, HSP or TSP code or
  wording in `src/rde/`.
- Import rules between packages are enforced by
  `tests/rde/test_import_boundaries.py`. Update the table there and in the
  design doc together.
- Third-party backends plug in through the `rde.backends` entry-point group;
  domains through `rde.domains`. The library never imports them.

## Examples

`examples/` holds the HSP (`hsp_functions`) and TSP (`tsp`) domains and their
tests (`examples/tests/`). They are not part of the installed package. Library
tests (`tests/rde/`) must never import them.

## Engineering rules

- Optimization-first: vectorize, batch, cache, workers where safe
- Backend/dtype/shape/memory/numerical semantics are contracts — add regression tests
- Mask non-finite data, guard denominators, reject constant inputs, keep `NaN`
- Tools take in-memory data (arrays, rows, batches); no hidden file I/O
- Test real boundaries: backend selection, entry points, plugin loading
- Do not turn finite-size results into universal claims

For recurring corrections see
[`docs/engineering/agent-correction-playbook.md`](docs/engineering/agent-correction-playbook.md).
