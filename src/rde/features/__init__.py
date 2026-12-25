"""Feature extractors: arrays in, numbers out.

Each module is independent and works on plain NumPy arrays. Modules that also
expose a ``descriptor(instance, slice, cache)`` function can be registered as
a :class:`~rde.base.interfaces.Descriptor` with :func:`register_builtin_descriptors`.
"""

from rde.base.interfaces import CallableDescriptor, Registry
from rde.features import compress, dynamics, fourier, graph, landscape, matrix, metrics, spectral, stats

__all__ = [
    "compress",
    "dynamics",
    "fourier",
    "graph",
    "landscape",
    "matrix",
    "metrics",
    "register_builtin_descriptors",
    "register_builtin_metrics",
    "spectral",
    "stats",
]


def register_builtin_descriptors(registry: Registry) -> None:
    """Register the built-in descriptors (spectral, stats, compress, fourier, matrix, graph, landscape)."""
    for name, module in (
        ("spectral", spectral),
        ("stats", stats),
        ("compress", compress),
        ("fourier", fourier),
        ("matrix", matrix),
        ("graph", graph),
        ("landscape", landscape),
    ):
        registry.register_descriptor(CallableDescriptor(name, module.descriptor))


def register_builtin_metrics(registry: Registry) -> None:
    """Register the composite metrics from :mod:`rde.features.metrics`."""
    metrics.register_composite_metrics(registry)
