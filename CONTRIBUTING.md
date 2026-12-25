# Contributing

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -U pip
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -c "import rde; print(rde.machine_profile())"
```

## Tests and lint

```bash
.venv/bin/python -m pytest -n auto          # library + examples
.venv/bin/python -m pytest -m slow          # optional stress tests
.venv/bin/ruff check .
```

## Adding code

- A new tool goes in the package that fits, or a new package under `src/rde/`.
  A new package, or a new import between packages, needs an update to the
  table in `tests/rde/test_import_boundaries.py` and in
  `docs/design/2026-12-25-toolbox-refactor.md`.
- Domain-specific code goes in your own project or in `examples/`, never in
  `src/rde/`.

## Build

```bash
.venv/bin/python -m pip install build
.venv/bin/python -m build
```
