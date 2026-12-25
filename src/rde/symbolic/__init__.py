"""Symbolic search: find formulas and small programs that explain a target.

- ``regression``: symbolic regression (PySR / Operon when installed,
  built-in genetic programming and templates otherwise)
- ``programs``: genetic programming over expression trees
- ``walsh``: Walsh generating-function search with a growing program library
- ``rediscovery``: does the same formula win on independent data splits?
- ``scaling_rule``: fit one rule per size, then a rule that works across sizes
"""
