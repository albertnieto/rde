"""Array backends: one abstract class, several implementations, chosen by name.

Every numeric tool in RDE can run on more than one array library. This module
is the single place that knows which libraries exist and which one is the
current default.

Choosing a backend (same idea as ``qcml``)::

    import rde
    rde.set_backend("mlx")          # default for everything created afterwards
    xp = rde.get_backend().xp       # the array module (numpy, mlx.core, torch)
    rde.get_backend("numpy")        # ask for one backend explicitly

The default is ``"numpy"``. It can also be set with the ``RDE_BACKEND``
environment variable. The special name ``"auto"`` means "MLX when it works on
this machine, otherwise NumPy".

Adding a backend from another package: subclass :class:`ArrayBackend` and
announce it through the ``rde.backends`` entry-point group, for example in
that package's ``pyproject.toml``::

    [project.entry-points."rde.backends"]
    mybackend = "mypackage.rde_backend:MyBackend"

RDE never imports such a package itself; it only finds it when it is
installed. This is how a private backend can plug into this public library.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from importlib.metadata import entry_points
from typing import Any

import numpy as np

ENTRY_POINT_GROUP = "rde.backends"
ENV_VAR = "RDE_BACKEND"


class BackendUnavailable(ImportError):
    """A known backend was requested but cannot run on this machine."""


class ArrayBackend(ABC):
    """What every array backend provides.

    Subclasses set ``name`` and implement :meth:`is_available`,
    :attr:`xp`, :meth:`asarray` and :meth:`to_numpy`. Everything else has a
    working default written in terms of those.
    """

    name: str = ""
    install_hint: str = ""

    @classmethod
    @abstractmethod
    def is_available(cls) -> bool:
        """True when this backend can actually run here (library installed, device usable)."""

    @property
    @abstractmethod
    def xp(self) -> Any:
        """The array module, used like ``numpy`` (``xp.sum``, ``xp.exp``, ...)."""

    @abstractmethod
    def asarray(self, value: Any, dtype: Any = None) -> Any:
        """Convert ``value`` to an array of this backend."""

    @abstractmethod
    def to_numpy(self, value: Any) -> np.ndarray:
        """Copy an array of this backend back to a NumPy array."""

    def zeros(self, shape: Any, dtype: Any = None) -> Any:
        return self.asarray(np.zeros(shape), dtype=dtype)

    def ones(self, shape: Any, dtype: Any = None) -> Any:
        return self.asarray(np.ones(shape), dtype=dtype)

    def synchronize(self, value: Any = None) -> None:
        """Wait until pending work is done (lazy/GPU backends). No-op by default."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


class NumpyBackend(ArrayBackend):
    """NumPy on the CPU. Always available; the default."""

    name = "numpy"

    @classmethod
    def is_available(cls) -> bool:
        return True

    @property
    def xp(self) -> Any:
        return np

    def asarray(self, value: Any, dtype: Any = None) -> np.ndarray:
        return np.asarray(value, dtype=dtype)

    def to_numpy(self, value: Any) -> np.ndarray:
        return np.asarray(value)


class MlxBackend(ArrayBackend):
    """Apple MLX (Apple Silicon GPU). Works in ``float32``."""

    name = "mlx"
    install_hint = 'pip install "rde[mlx]"  (Apple Silicon only)'

    @classmethod
    def is_available(cls) -> bool:
        from rde.base.machine import mlx_usable

        return mlx_usable()

    @property
    def xp(self) -> Any:
        import mlx.core as mx

        return mx

    def asarray(self, value: Any, dtype: Any = None) -> Any:
        mx = self.xp
        if dtype is None:
            arr = np.asarray(value)
            dtype = mx.float32 if arr.dtype.kind == "f" else None
            return mx.array(arr, dtype=dtype) if dtype is not None else mx.array(arr)
        return mx.array(np.asarray(value), dtype=dtype)

    def to_numpy(self, value: Any) -> np.ndarray:
        self.xp.eval(value)
        return np.array(value)

    def synchronize(self, value: Any = None) -> None:
        if value is not None:
            self.xp.eval(value)


class TorchBackend(ArrayBackend):
    """PyTorch. Uses CUDA, then Apple MPS, then the CPU, whichever works first.

    MPS has no ``float64``, so floats are ``float32`` there and ``float64``
    elsewhere.
    """

    name = "torch"
    install_hint = 'pip install "rde[torch]"'

    def __init__(self, device: str | None = None) -> None:
        self._device_name = device

    @classmethod
    def is_available(cls) -> bool:
        from rde.base.machine import torch_usable

        return torch_usable()

    @property
    def xp(self) -> Any:
        import torch

        return torch

    @property
    def device(self) -> Any:
        import torch

        if self._device_name is not None:
            return torch.device(self._device_name)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def asarray(self, value: Any, dtype: Any = None) -> Any:
        import torch

        device = self.device
        if isinstance(value, torch.Tensor):
            return value.to(device=device, dtype=dtype) if dtype is not None else value.to(device)
        arr = np.asarray(value)
        if dtype is None and arr.dtype.kind == "f":
            dtype = torch.float32 if device.type == "mps" else torch.float64
        return torch.as_tensor(arr, dtype=dtype, device=device)

    def to_numpy(self, value: Any) -> np.ndarray:
        from rde.base.machine import torch_to_numpy

        return torch_to_numpy(value)


_BUILTIN: dict[str, type[ArrayBackend]] = {
    "numpy": NumpyBackend,
    "mlx": MlxBackend,
    "torch": TorchBackend,
}
_registered: dict[str, type[ArrayBackend]] = {}
_entry_points_loaded = False
_current = os.environ.get(ENV_VAR, "numpy").strip().lower() or "numpy"


def register_backend(backend: type[ArrayBackend], *, name: str | None = None) -> None:
    """Make ``backend`` selectable by name (``name`` defaults to ``backend.name``)."""
    if not (isinstance(backend, type) and issubclass(backend, ArrayBackend)):
        raise TypeError(f"{backend!r} is not an ArrayBackend subclass")
    key = (name or backend.name).strip().lower()
    if not key:
        raise ValueError("a backend needs a non-empty name")
    if key == "auto":
        raise ValueError('"auto" is reserved')
    _registered[key] = backend


def _load_entry_points() -> None:
    global _entry_points_loaded
    if _entry_points_loaded:
        return
    _entry_points_loaded = True
    for ep in entry_points(group=ENTRY_POINT_GROUP):
        if ep.name.lower() in _registered or ep.name.lower() in _BUILTIN:
            continue
        try:
            loaded = ep.load()
        except Exception as exc:  # a broken plug-in must not break RDE
            import warnings

            warnings.warn(f"could not load RDE backend {ep.name!r}: {exc}", stacklevel=2)
            continue
        register_backend(loaded, name=ep.name)


def _classes() -> dict[str, type[ArrayBackend]]:
    _load_entry_points()
    return {**_BUILTIN, **_registered}


def list_backends(*, available_only: bool = False) -> list[str]:
    """Names of all known backends, or only those that can run here."""
    classes = _classes()
    names = sorted(classes)
    if available_only:
        names = [n for n in names if classes[n].is_available()]
    return names


def resolve_backend_name(name: str | None = None) -> str:
    """Turn ``None`` / ``"auto"`` / a name into a concrete, known backend name.

    Raises:
        ValueError: unknown name.
    """
    key = (_current if name is None else name).strip().lower()
    if key == "auto":
        return "mlx" if MlxBackend.is_available() else "numpy"
    if key not in _classes():
        raise ValueError(f"Unknown RDE backend {key!r}. Known: {', '.join(list_backends())}, auto.")
    return key


def get_backend(name: str | None = None) -> ArrayBackend:
    """Create the backend ``name`` (or the current default).

    Raises:
        ValueError: unknown name.
        BackendUnavailable: the backend exists but cannot run here.
    """
    key = resolve_backend_name(name)
    cls = _classes()[key]
    if not cls.is_available():
        hint = f" Install it with: {cls.install_hint}" if cls.install_hint else ""
        raise BackendUnavailable(f"The RDE backend {key!r} cannot run on this machine.{hint}")
    return cls()


def set_backend(name: str) -> None:
    """Set the default backend for everything that does not name one explicitly."""
    global _current
    key = name.strip().lower()
    if key != "auto":
        resolve_backend_name(key)  # validates
    _current = key


def current_backend() -> str:
    """The default backend name as set (may be ``"auto"``)."""
    return _current
