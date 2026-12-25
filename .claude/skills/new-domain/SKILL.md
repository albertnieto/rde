---
name: new-domain
description: Add a new example domain under examples/ — Domain class, plugin register function, tests, and README update.
---

# New example domain

Use when adding a domain beyond HSP/TSP to `examples/`. Domain code never
goes in `src/rde/`.

## Checklist

1. **Package** — create `examples/<slug>/` with `domain.py` implementing
   `rde.base.Domain` (`generate`, `size_of`, `materialize`, ...), plus
   metrics and generators as needed.
2. **Plugin** — add `examples/<slug>/plugin.py` with
   `register(reg: Registry, **kwargs)`, and call it from
   `examples/example_registry.py`.
3. **Tests** — add `examples/tests/test_<slug>_*.py`.
4. **README** — add a row to `examples/README.md`.
5. **Optimization-first** — vectorize hot paths; NumPy reference parity tests
   for any fast path.

## Verify

```bash
.venv/bin/python3 -m pytest examples/tests/test_<slug>_*.py -q
.venv/bin/python3 -m pytest tests/rde/test_import_boundaries.py -q
```

To ship the domain as its own package, give it a `pyproject.toml` with
`[project.entry-points."rde.domains"] <slug> = "<package>.plugin:register"`.
