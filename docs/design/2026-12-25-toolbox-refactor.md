# Design: RDE as a universal toolbox library

Date: 2026-12-25. Status: implemented.

## Why

RDE grew as one fixed research method: numbered phases, a run pipeline,
campaigns, preregistration gates and G0–G5 outcome grades. Using any one tool
meant pulling in most of that method. The goal now is a **universal library**
in the style of `qcml`: generic abstract classes, a backend chosen by name,
and many small tools that the user combines freely. Methods ("methodologies")
and domain-specific work are built later, on top, in other packages or repos.

## Goals

- Every tool usable on its own, with plain NumPy arrays in and out.
- One backend system: `rde.set_backend("mlx")`, `get_backend()`,
  `RDE_BACKEND=...`, and third-party backends through the `rde.backends`
  entry-point group (for example a private `realsv` backend).
- Domains plug in through the `rde.domains` entry-point group.
- No bias towards one research area: no QPFA, QUBO, coined-walk, HSP or TSP
  code or wording in the library.

## Non-goals (for now)

- No command-line tool. No run pipeline, campaign runner or run store.
- No experiment gates, preregistration, leak audit or G0–G5 grading. These are
  methodology and come back later as a separate layer.
- No change to the maths of the tools that stay.

## Anti-goals

- A tool that silently imports a methodology or a domain.
- Import cycles between packages.
- Keeping deprecated aliases "just in case": git history keeps the old code.

## Approaches considered

1. **Fully standalone files**: every tool imports nothing from `rde`. Rejected:
   shared helpers (safe statistics, backend choice) would be copied many times.
2. **Strict layers** (base → tools → pipelines → methodology inside `rde`).
   Rejected: it bakes one way of combining tools into the library.
3. **Flat toolbox on a small shared base** (chosen). `rde.base` holds only the
   shared pieces. Tools import `rde.base`, plus a few explicitly listed tool
   dependencies (for example `symbolic` uses `expression`). A test enforces
   the allowed list, so there are no cycles and no hidden coupling.

## Layout

```
src/rde/
  __init__.py      version, set_backend / get_backend / current_backend /
                   list_backends, machine_profile
  base/            shared pieces only
    backend.py     ArrayBackend (ABC); numpy, mlx, torch; registry + entry points
    machine.py     machine profile (Apple Silicon → MLX, otherwise NumPy)
    interfaces.py  Domain, FamilySlice, Descriptor, Metric, SynthesisDomain,
                   RecoveryDomain, QueryTape, InstanceRecord, Registry, limits
    plugins.py     entry-point loading for domains and backends
    search.py      generic enumerate → verify → holdout-rank engine
    numeric.py     NaN-safe statistics, imputation
    table.py       FeatureTable, numeric column helpers
    jsonio.py      atomic JSON writes, JSON defaults
    events.py      structured JSONL logging
    resilience.py  soft-fail helpers
    progress.py    progress callbacks and heartbeats
    archive.py     quality-diversity archive (MAP-Elites style)
  features/        array → numbers (Fourier, boolean, spectral, graph, …)
  expression/      expression language, batch scoring on backends, ranking
  descriptors/     parameterised descriptor templates
  stats/           bootstrap, FDR, permutation, splits, controls, power, scaling
  representation/  representations, grammar, transforms, certificates
  symbolic/        symbolic regression, genetic programs, Walsh synthesis
  latent/          PCA, autoencoders, manifolds, coordinates, dynamics
  recovery/        query-budget recovery programs
  synthesis/       recurrence solver, algorithm skeletons
  substrate/       tiny resource-bounded program machine
examples/
  hsp_functions/, tsp/   domain adapters as examples
  tests/                 their tests (run with the main suite)
  archive/EXP-001_…      archived experiment record (not runnable)
docs/
  design/                this document
  methodology/           the old pipeline/methodology docs, kept for a future layer
  theory/                representation-synthesis theory notes
```

Allowed imports between tool packages (anything not listed is forbidden):

| Package | May import |
|---|---|
| `base` | nothing in `rde` |
| `features`, `stats`, `representation`, `recovery`, `synthesis`, `substrate`, `latent` | `base` |
| `expression` | `base` |
| `descriptors` | `base`, `features`, `expression` |
| `symbolic` | `base`, `features`, `expression` |

## Deleted

`cli`, `__main__`, `runtime` (pipeline, campaign, worker, admission,
progress, heartbeat; `resilience` moves to base), `experiment`, the discovery
loop and phase modules (`loop`, `phase4/5/6`, `promote*`, `report`,
`context`, `checkpoint`, `datasets` loaders), `analyze.outcome`,
`analyze.certify`, `analyze.leak_audit`, `analyze.query`, `core` contracts,
schema, resources, primitives and the pipeline plugin builder, `io` (console,
store, seal, retention), the trajectory `backends` used only by the pipeline,
`generators`, the toy pipeline domains in `testing`, and
`stats.replication` (built on G0/G1 grades and gate reports).

## Left to the builder

Exact names inside modules, which store-loading wrappers to drop, and where
small helpers end up, as long as the import table holds and the tests pass.

## Notes from the implementation

- The test `tests/rde/test_import_boundaries.py` enforces the import table,
  checks that every package is listed in it, and checks that the library never
  imports a domain, an example or a private package.
- `representation.get_array_backend()` follows `rde.set_backend()` when no
  backend is named. Its kernels exist for NumPy and MLX only.
- Functions that used to read from the run store now take in-memory data
  (rows, arrays, batches). For example `latent.pca_from_rows`,
  `latent.predict_state_dynamics(batch)` and
  `descriptors.rank_descriptor_generators(rows, arrays=...)`.
- The HSP example's preregistered check read its family list from a shared
  constant that grew later, so it no longer reproduced its recorded result.
  The original six families are now pinned in that module.
- Follow-up: `recovery/campaign.py` (HSP family names, fixed sizes, verdicts)
  and the HSP family lists in `recovery/programs.py` moved to
  `examples/hsp_functions/protocol_campaign.py`. `features.boolean` keys now
  default to `boolean_sample.*` / `boolean_oracle.*` with a `prefix`
  argument (the HSP example passes `hsp_sample` / `hsp_oracle`). A test in
  `tests/rde/test_import_boundaries.py` now fails if domain-specific words
  (HSP, TSP, QPFA, QUBO, family names) appear anywhere in `src/rde/`.
