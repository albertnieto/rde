<p align="center">
  <img src="docs/assets/rde-logo.jpg" alt="RDE — Representation Discovery Engine" width="100%">
</p>

# RDE — Representation Discovery Engine

RDE is a Python toolbox for finding structure in data: which numbers describe
an object well, which representation (Fourier, sorted, differenced, a learned
basis, ...) makes it simple, and which short formula or program explains a
measured quantity.

It is a **library of independent tools**, not a fixed method. Each tool takes
plain arrays (or lists of dicts for tables) and returns plain results. You
choose the tools and combine them in your own code. Research methods, domain
code and experiment rules are meant to live on top of it, in your own project.

Nothing in the library is tied to one research area.

## Install

```bash
git clone https://github.com/albertnieto/rde.git
cd rde
python3 -m venv .venv
.venv/bin/python -m pip install -U pip
.venv/bin/python -m pip install -e ".[dev]"
```

Optional extras:

| Extra | What it adds |
|---|---|
| `mlx` | Apple Silicon GPU backend (macOS on arm64 only) |
| `torch` | PyTorch backend (CUDA, Apple `mps`, or CPU) |
| `symbolic` | symbolic-regression engines (`pyoperon`, `pysr`) |
| `dev` | `pytest`, `pytest-xdist`, `ruff`, `coverage` |

Example: `pip install -e ".[dev,torch]"`.

## Choosing the array library (backend)

RDE picks the array library by name, in the same way as `qcml`:

```python
import rde

print(rde.list_backends())       # ['mlx', 'numpy', 'torch', ...]
rde.set_backend("numpy")         # the default
b = rde.get_backend()            # an ArrayBackend object
x = b.asarray([1.0, 2.0, 3.0])
print(b.to_numpy(b.xp.cumsum(x)))
```

- `"auto"` means MLX if it works on this machine, otherwise NumPy.
- The environment variable `RDE_BACKEND` sets the default at start-up.
- `rde.machine_profile()` tells you what kind of machine this is and which
  backend is recommended.

### Adding your own backend

Write a subclass of `rde.ArrayBackend`, then either call
`rde.register_backend(MyBackend)` or announce it from your own package, so it
is found automatically:

```toml
# in your package's pyproject.toml
[project.entry-points."rde.backends"]
mybackend = "my_package.backend:MyBackend"
```

This is how a separate (also private) package can add a backend without RDE
knowing about it.

## The tools

| Package | What it does |
|---|---|
| `rde.base` | shared pieces: backends, machine profile, interfaces (`Domain`, `Descriptor`, `Metric`, ...), `Registry`, a generic search-with-holdout engine, NaN-safe statistics, `FeatureTable` |
| `rde.features` | array in, numbers out: Fourier, spectral, boolean, graph, matrix and other descriptors |
| `rde.expression` | a small expression language, evaluated in batches on any backend, plus a ranker |
| `rde.descriptors` | parameterised descriptor templates and their ranking against a target |
| `rde.stats` | cluster bootstrap, FDR, permutation tests, grouped splits, null baselines, power planning, scaling fits |
| `rde.representation` | representations as objects, a grammar of transforms, exhaustive search, holdout checks, Pareto ranking, operator transport, exact symbolic proofs |
| `rde.symbolic` | symbolic regression, genetic programs, Walsh-basis synthesis, scaling-rule fits |
| `rde.latent` | PCA, autoencoders, manifolds, coordinates, state dynamics, clustering |
| `rde.recovery` | query-budget recovery programs and their search |
| `rde.synthesis` | recurrence solving and algorithm-skeleton search |
| `rde.substrate` | a tiny resource-bounded program machine and program enumeration |

Each package only imports `rde.base` (plus a few listed neighbours), so you can
use one without the others. A test (`tests/rde/test_import_boundaries.py`)
keeps it that way.

### A short example

Which representation makes a batch of smooth signals simplest?

```python
import numpy as np
from rde.representation import rank_representations

t = np.linspace(0, 1, 16)
batch = np.stack([np.sin(2 * np.pi * k * t) for k in (1, 2, 3)])
for cand in rank_representations(batch, n=16)[:3]:
    print(cand.representation_id, round(cand.complexity, 3), cand.certificate.status)
```

### A longer example

[`examples/toolbox_tour.py`](examples/toolbox_tour.py) chains five tools on
one small dataset (noisy sine waves with a hidden signal-to-noise ratio):
features → statistics with an FDR correction → formula search →
representation search → PCA. Run it with
`.venv/bin/python examples/toolbox_tour.py`.

## Domains

A *domain* is a source of problem instances (for example random graphs, or
functions with hidden structure). Domains implement the `rde.base.Domain`
interface and can be loaded by name from other packages through the
`rde.domains` entry-point group (`rde.base.plugins.load_domain_plugin`).

The folder [`examples/`](examples/) holds two full domains, kept outside the
library on purpose: hidden-subgroup functions (`hsp_functions`) and
Euclidean TSP (`tsp`). See [`examples/README.md`](examples/README.md).

## Tests

```bash
.venv/bin/python -m pytest -n auto          # library + examples
.venv/bin/python -m pytest tests/rde        # library only
.venv/bin/python -m pytest -m slow          # optional stress tests
```

## Documentation

- [`docs/design/2026-12-25-toolbox-refactor.md`](docs/design/2026-12-25-toolbox-refactor.md):
  why the library is organised this way, and the import rules
- [`docs/theory/`](docs/theory/): notes on representation synthesis
- [`docs/methodology/`](docs/methodology/): the old research pipeline and its
  rules (G0–G5 grades, gates, preregistration), kept for a future methodology
  layer; the code they describe was removed

## License

MIT — see [`LICENSE`](LICENSE).
