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

This file is the only one with instructions for agents; do not add a second one
(`CLAUDE.md`, `GEMINI.md`, ...). The Cursor rules in `.cursor/rules/` only point
to the rules here and may not contradict them.

## When you finish a task

When you finish a task, send the user a push notification, if your tool can send
one: one line that says what is done and what needs a decision.

## Git and environment

- Work on `main`; do not create branches, PRs or commits unless requested
- Preserve unrelated changes; inspect `git status` and diff before editing, and
  never use destructive reset or checkout commands
- Run project code with `.venv/bin/python3`, never system Python. Tests:
  `.venv/bin/python3 -m pytest -n auto`
- Session start:

  ```bash
  .venv/bin/python3 -c "import rde; print(rde.machine_profile())"
  ```

  Bind backend claims to `profile_id`: MLX on `apple_silicon_mac`, NumPy/CPU on
  `intel_mac` and `linux` unless torch/CUDA is requested.

## Rules

- The library stays neutral: no domain, methodology or private-package code
  or imports in `src/rde/`, and no QPFA, QUBO, coined-walk, HSP or TSP wording
- No CLI, run pipeline, run store, outcome grades or experiment gates in the
  library. Methodology is built later as a separate layer; the old methodology
  docs are in [`docs/methodology/`](docs/methodology/)
- Third-party backends plug in through the `rde.backends` entry-point group,
  domains through `rde.domains`; the library never imports them
- Tools take in-memory data (arrays, rows, batches); no hidden file I/O
- Backend, dtype, shape, memory and numerical semantics are contracts: add
  regression tests, and test real boundaries (backend selection, entry points,
  plugin loading)
- New packages or new cross-package imports: update
  `tests/rde/test_import_boundaries.py` and the design doc together
- New hot paths: vectorize, batch, cache shared work, use workers where
  safe, MLX on Apple Silicon; NumPy parity tests for every fast path
- Mask non-finite data, guard denominators, reject constant inputs,
  preserve `NaN` for undefined stats
- Do not generalize finite-size search outcomes to universal claims

For recurring engineering corrections see
[`docs/engineering/agent-correction-playbook.md`](docs/engineering/agent-correction-playbook.md).

## Exact sources

Every implementation names the source it comes from, in its doc comment or docstring:
a paper with its version and the equation or algorithm number, or a repository with its
full commit, file and function. It says whether it follows the source exactly, or where
it differs and why. Code with no source says "own design". Never write a reference from
memory: read the place first.
