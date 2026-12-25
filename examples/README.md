# Examples

Two complete domains built on RDE. They live here, not in the library, so
that the library stays free of any one research area.

| Folder | What it is |
|---|---|
| `toolbox_tour.py` | a short script chaining five library tools on one dataset; start here |
| `hsp_functions/` | Boolean functions with a hidden subgroup structure, observed through a bounded number of queries |
| `tsp/` | Euclidean travelling-salesman instances: clustered, uniform, circulant-symmetric, cost landscapes |
| `tests/` | tests for both (run with the main suite) |
| `archive/EXP-001_…` | record of an old experiment run on the removed pipeline; kept for reference, not runnable |

## Using them

The folder is not an installed package. Put it on the import path, then build
a registry that holds both domains:

```python
import sys
sys.path.insert(0, "examples")

from example_registry import build_registry

reg = build_registry()
domain = reg.get_domain("tsp_clustered")
instances = domain.generate(4, 6, 0)   # 4 instances of size 6, seed 0
```

Each domain package has a `plugin.py` with `register(registry, **kwargs)`.
To make a domain loadable by name from another project, add an entry point in
that project's `pyproject.toml`:

```toml
[project.entry-points."rde.domains"]
my_domain = "my_package.plugin:register"
```

and load it with `rde.base.plugins.load_domain_plugin("my_domain")`.
