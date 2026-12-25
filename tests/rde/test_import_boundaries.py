"""The import rules that keep RDE a toolbox (see docs/design/2026-12-25-toolbox-refactor.md).

- ``rde.base`` imports nothing else from ``rde``.
- Each tool package imports only ``rde.base`` and the tools listed for it.
- The library never imports a domain, an example, or a private package.
- Core tests never import the examples.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "rde"

ALLOWED: dict[str, set[str]] = {
    "base": set(),
    "features": {"base"},
    "stats": {"base"},
    "representation": {"base"},
    "recovery": {"base"},
    "synthesis": {"base"},
    "substrate": {"base"},
    "latent": {"base"},
    "expression": {"base"},
    "descriptors": {"base", "features", "expression"},
    "symbolic": {"base", "features", "expression"},
}

FORBIDDEN_TOP_LEVEL = {"rde_domains", "qpfa", "realsv", "hsp_functions", "tsp", "examples", "tests"}


def _imports(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            out.append((node.lineno, node.module))
    return out


def test_every_tool_package_is_listed():
    packages = {p.name for p in SRC.iterdir() if (p / "__init__.py").exists()}
    assert packages == set(ALLOWED), "update ALLOWED (and the design doc) when adding a package"


def test_packages_import_only_what_they_are_allowed_to():
    violations: list[str] = []
    for package, allowed in ALLOWED.items():
        for py_file in sorted((SRC / package).rglob("*.py")):
            for lineno, module in _imports(py_file):
                parts = module.split(".")
                if parts[0] != "rde" or len(parts) < 2:
                    continue
                target = parts[1]
                if target in {package, *allowed}:
                    continue
                violations.append(f"{py_file.relative_to(ROOT)}:{lineno} imports {module}")
    assert violations == [], "forbidden imports between tools:\n" + "\n".join(violations)


def test_library_never_imports_domains_or_private_packages():
    violations: list[str] = []
    for py_file in sorted(SRC.rglob("*.py")):
        for lineno, module in _imports(py_file):
            if module.split(".")[0] in FORBIDDEN_TOP_LEVEL:
                violations.append(f"{py_file.relative_to(ROOT)}:{lineno} imports {module}")
    assert violations == [], "\n".join(violations)


def test_core_tests_do_not_import_examples():
    violations: list[str] = []
    for py_file in sorted((ROOT / "tests" / "rde").rglob("*.py")):
        for lineno, module in _imports(py_file):
            if module.split(".")[0] in {"hsp_functions", "tsp", "examples", "rde_domains"}:
                violations.append(f"{py_file.relative_to(ROOT)}:{lineno} imports {module}")
    assert violations == [], "\n".join(violations)


# Words that tie the library to one research area. Matched case-insensitively
# on whole words in every library file (code, comments and docstrings).
DOMAIN_WORDS = (
    "hsp",
    "tsp",
    "qpfa",
    "qubo",
    "coined",
    "simon",
    "shor",
    "kuperberg",
    "heisenberg",
    "dihedral",
    "quaternion",
)


def test_library_has_no_domain_specific_wording():
    import re

    pattern = re.compile(r"\b(" + "|".join(DOMAIN_WORDS) + r")(_\w+)?\b", re.IGNORECASE)
    hits: list[str] = []
    for py_file in sorted(SRC.rglob("*.py")):
        for lineno, line in enumerate(py_file.read_text(encoding="utf-8").splitlines(), 1):
            match = pattern.search(line)
            if match:
                hits.append(f"{py_file.relative_to(ROOT)}:{lineno}: {match.group(0)}")
    assert hits == [], "domain-specific wording in the library:\n" + "\n".join(hits)
