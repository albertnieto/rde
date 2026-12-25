# RDE repository agent guide

RDE is a universal toolbox library for representation discovery and
experimental mathematics. See [`README.md`](README.md) for the tools and
[`docs/design/2026-12-25-toolbox-refactor.md`](docs/design/2026-12-25-toolbox-refactor.md)
for the layout and import rules.

## Layout

- [`src/rde/`](src/rde/) — the library (`rde` on PyPI); `rde.base` plus
  independent tool packages
- [`examples/`](examples/) — HSP and TSP domains with their tests; not installed
- [`tests/rde/`](tests/rde/) — library tests, one folder per package; never
  import the examples
- [`docs/`](docs/) — design notes, theory notes, and the archived methodology

## Environment

- Work on `main`; do not create branches or PRs unless requested
- Preserve unrelated changes; inspect `git status` and diff before editing
- Run project code with `.venv/bin/python3`, never system Python
- Session start:

  ```bash
  .venv/bin/python3 -c "import rde; print(rde.machine_profile())"
  ```

  Bind backend claims to `profile_id`: MLX on `apple_silicon_mac`, NumPy on
  `intel_mac`.

## Rules

- The library stays neutral: no domain, methodology or private-package code
  or imports in `src/rde/`
- New packages or new cross-package imports: update
  `tests/rde/test_import_boundaries.py` and the design doc together
- New hot paths: vectorize, batch, cache shared work, MLX on Apple Silicon;
  NumPy parity tests for every fast path
- Mask non-finite data, guard denominators, preserve `NaN` for undefined stats
- Do not generalize finite-size search outcomes to universal claims

For recurring engineering corrections see
[`docs/engineering/agent-correction-playbook.md`](docs/engineering/agent-correction-playbook.md).
