# Agent Correction Playbook

Durable engineering memory for RDE work. `AGENTS.md` is the repository guide;
`CLAUDE.md` is the environment policy. Cursor rules in `.cursor/rules/` point
here.

## Before editing

1. Classify work as **library** (`src/rde/`) or **example** (`examples/`). The
   library must not import examples, domains or private packages.
2. Read `AGENTS.md`, `CLAUDE.md`, the relevant RDE docs, then inspect `git
   status` and the current diff. Preserve unrelated changes.
3. Use `.venv/bin/python3` for every project command.
4. Run `.venv/bin/python3 -c "import rde; print(rde.machine_profile())"` before backend/GPU work.
5. **Optimization-first:** new hot paths ship with MLX/vectorization/batching
   from the first commit.
6. Add or update regression tests with the implementation.

## Backend and device contracts

- Array backends are chosen through `rde.base.backend` (`rde.set_backend`).
  Expression evaluation resolves its own names with
  `rde.base.machine.resolve_expr_backend` and
  `rde.expression.batch.prepare_device_envs`.
- Detect the active machine with `rde.machine_profile()`. Never assume Intel vs
  Apple Silicon from static docs.
- On `intel_mac`, NumPy/CPU is default. On `apple_silicon_mac`, MLX is primary.
- Record requested backend, effective backend, and fallback reason.
- MLX work: batch, evaluate once, synchronize once, copy to NumPy at boundaries.
- NumPy remains the precision reference path.

## RDE performance rules

- Row dictionaries are an I/O boundary. Materialize once with
  `FeatureTable.from_rows`; do not rebuild arrays inside loops.
- Vectorize over rows, assignments, and candidates. Batch equal-shape inputs only.
- Avoid Python loops over \(2^N\) assignments unless a documented small-\(N\)
  exception.
- Reuse domain caches via `prepare_instance` for expensive shared primitives.
- Bound memory: chunked pools, streaming JSONL, observable sequential fallback.
- Long-running tools accept a progress callback (`rde.base.progress`).

## Numerical and data-integrity rules

- Mask non-finite pairs, guard denominators, preserve `NaN` for undefined stats.
- Report the requested and the effective backend when a fallback happens.

## Tests

- Test real boundaries: backend selection, entry points, plugin loading.
- An option is not implemented until it changes what the tool computes.
- Run focused tests first, then the full suite under `.venv`.

## Pre-handoff checklist

- [ ] Existing user changes preserved.
- [ ] Backend choice and fallback behavior explicit and tested.
- [ ] No avoidable host/device transfer or Python array loop remains.
- [ ] Shapes, dtypes, masks, denominators, and NaN semantics tested.
- [ ] Import rules still hold (`tests/rde/test_import_boundaries.py`).
- [ ] Focused and relevant full tests ran under `.venv`.
