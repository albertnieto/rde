"""What this machine can run: MLX and PyTorch checks, and a machine profile.

``machine_profile()`` says which kind of machine this is and which backend is
recommended on it (MLX on Apple Silicon when it works, otherwise NumPy).
Agents and scripts should check it before making claims about GPU speed.

This module also holds the backend-name rules used by the expression
evaluator (``"numpy"``, ``"mlx"``, ``"torch"``, ``"torch_mps"``).
"""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

ExprBackendName = Literal["numpy", "mlx", "torch", "torch_mps"]

_EXPR_BACKENDS: tuple[str, ...] = ("numpy", "mlx", "torch", "torch_mps")
_GPU_ALIASES: frozenset[str] = frozenset({"mps", "gpu", "apple", "metal", "accelerator"})
_GPU_EXPR_BACKENDS: frozenset[str] = frozenset({"mlx", "torch", "torch_mps"})


class GpuBackendError(RuntimeError):
    """A GPU backend was requested but is not usable here."""


class TorchDeviceUnavailable(RuntimeError):
    """A specific PyTorch device (``mps`` / ``cuda``) was required but is missing."""


# --- MLX -------------------------------------------------------------------


def mlx_usable() -> bool:
    """True when MLX is installed *and* can run a tiny computation (Metal works)."""
    try:
        import mlx.core as mx
    except ImportError:
        return False
    try:
        probe = mx.array([1.0], dtype=mx.float32)
        mx.eval(probe)
        return True
    except RuntimeError:
        return False


def require_mlx(*, context: str = "MLX GPU backend") -> None:
    """Raise :class:`GpuBackendError` unless MLX is usable."""
    if mlx_usable():
        return
    raise GpuBackendError(
        f"{context} requires MLX with Metal GPU access. "
        "Install mlx on Apple Silicon or choose a CPU backend (numpy)."
    )


# --- PyTorch ---------------------------------------------------------------


def torch_to_numpy(tensor: Any) -> np.ndarray:
    """Copy a tensor to a float64 NumPy array.

    Some PyTorch wheels are built against NumPy 1.x and their ``.numpy()``
    bridge fails under NumPy 2.x. In that case the tensor's memory is copied
    directly (one bulk copy, not a per-element loop).
    """
    import torch

    t = tensor.detach().cpu().contiguous().to(torch.float64).view(-1)
    try:
        return t.numpy(force=True).astype(float, copy=False).reshape(tensor.shape)
    except (RuntimeError, TypeError):
        import ctypes

        nbytes = t.numel() * t.element_size()
        buf = (ctypes.c_byte * nbytes).from_address(t.data_ptr())
        return np.frombuffer(bytes(buf), dtype=np.float64).copy().reshape(tensor.shape)


def torch_usable() -> bool:
    """True when PyTorch imports and tensors convert back to NumPy."""
    try:
        import torch

        torch_to_numpy(torch.zeros(1, dtype=torch.float64))
        return True
    except Exception:
        return False


def torch_mps_usable() -> bool:
    """True when PyTorch works and Apple MPS is available."""
    if not torch_usable():
        return False
    try:
        import torch

        return bool(torch.backends.mps.is_available())
    except Exception:
        return False


def torch_device(requested: str, *, strict: bool = False) -> Any:
    """``torch.device`` for ``"mps"``, ``"cuda"`` or ``"cpu"``.

    With ``strict=True`` a missing ``mps`` / ``cuda`` raises
    :class:`TorchDeviceUnavailable`; otherwise it falls back to the CPU.
    """
    import torch

    if requested == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if strict and requested in {"mps", "cuda"}:
        raise TorchDeviceUnavailable(f"PyTorch device {requested!r} unavailable")
    return torch.device("cpu")


# --- Machine profile -------------------------------------------------------


@dataclass(frozen=True)
class MachineProfile:
    """The machine running this process and the backend recommended on it."""

    platform_system: str
    platform_machine: str
    profile_id: str
    mlx_usable: bool
    torch_usable: bool
    recommended_backend: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def machine_profile() -> MachineProfile:
    """Detect the machine.

    ``profile_id`` is ``"apple_silicon_mac"``, ``"intel_mac"``, ``"linux"``,
    ``"windows"`` or ``"other"``. ``recommended_backend`` is ``"mlx"`` when
    MLX works here, otherwise ``"numpy"``.
    """
    machine = platform.machine().lower()
    system = sys.platform
    if system == "darwin" and machine == "arm64":
        profile_id = "apple_silicon_mac"
    elif system == "darwin":
        profile_id = "intel_mac"
    elif system.startswith("linux"):
        profile_id = "linux"
    elif system.startswith("win"):
        profile_id = "windows"
    else:
        profile_id = "other"
    mlx_ok = mlx_usable()
    return MachineProfile(
        platform_system=system,
        platform_machine=machine,
        profile_id=profile_id,
        mlx_usable=mlx_ok,
        torch_usable=torch_usable(),
        recommended_backend="mlx" if mlx_ok else "numpy",
    )


def format_machine_profile(*, as_json: bool = False) -> str:
    """The machine profile as JSON or as ``key=value`` lines."""
    profile = machine_profile()
    if as_json:
        return json.dumps(profile.to_dict(), indent=2, sort_keys=True) + "\n"
    return "".join(f"{key}={value}\n" for key, value in profile.to_dict().items())


# --- Expression-evaluator backend names ------------------------------------


def _normalize_key(name: str) -> str:
    return name.lower().strip()


def is_gpu_expr_backend(name: str) -> bool:
    return _normalize_key(name) in _GPU_EXPR_BACKENDS | _GPU_ALIASES


def expr_backend_choices() -> list[str]:
    return list(_EXPR_BACKENDS)


def default_expr_backend() -> ExprBackendName:
    """Follows the library default (``rde.set_backend``)."""
    from rde.base.backend import current_backend

    current = current_backend()
    if current == "auto":
        return "mlx" if mlx_usable() else "numpy"  # type: ignore[return-value]
    if current in _EXPR_BACKENDS:
        return current  # type: ignore[return-value]
    return "numpy"


def resolve_expr_backend(name: str | None) -> ExprBackendName:
    """Resolve an expression-evaluation backend name.

    ``None`` follows the library default. ``gpu`` / ``mps`` / ``metal`` mean
    MLX and fail loudly when MLX is not usable. ``cpu`` / ``torch_cpu`` mean
    PyTorch on the CPU (``"torch"``); ``torch_mps`` means PyTorch on MPS.
    """
    if name is None:
        return default_expr_backend()
    key = _normalize_key(name)
    if key == "auto":
        return "mlx" if mlx_usable() else "numpy"  # type: ignore[return-value]
    if key in _GPU_ALIASES:
        require_mlx(context="GPU expression backend alias (gpu/mps/metal)")
        return "mlx"  # type: ignore[return-value]
    if key == "mlx":
        require_mlx(context="expression backend mlx")
        return "mlx"  # type: ignore[return-value]
    if key in {"torch_cpu", "cpu"}:
        return "torch"  # type: ignore[return-value]
    if key in _EXPR_BACKENDS:
        return key  # type: ignore[return-value]
    raise ValueError(f"Unknown expression backend {name!r}. Expected one of {_EXPR_BACKENDS}.")
