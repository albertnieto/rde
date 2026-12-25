"""The backend system: choose an array library by name, plug in new ones."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

import rde
from rde.base import backend as backend_mod
from rde.base.backend import (
    ArrayBackend,
    BackendUnavailable,
    NumpyBackend,
    get_backend,
    list_backends,
    register_backend,
    resolve_backend_name,
    set_backend,
)


@pytest.fixture(autouse=True)
def _restore_default_backend():
    previous = rde.current_backend()
    registered = dict(backend_mod._registered)
    yield
    set_backend(previous)
    backend_mod._registered.clear()
    backend_mod._registered.update(registered)


def test_numpy_is_always_available_and_round_trips():
    b = get_backend("numpy")
    assert isinstance(b, NumpyBackend)
    assert b.xp is np
    arr = b.asarray([1, 2, 3], dtype=float)
    np.testing.assert_array_equal(b.to_numpy(b.xp.cumsum(arr)), [1.0, 3.0, 6.0])
    assert b.zeros((2, 3)).shape == (2, 3)


def test_builtin_names_are_listed():
    names = list_backends()
    assert {"numpy", "mlx", "torch"} <= set(names)
    assert "numpy" in list_backends(available_only=True)


def test_set_backend_changes_the_default():
    set_backend("numpy")
    assert rde.current_backend() == "numpy"
    assert get_backend().name == "numpy"


def test_names_are_case_and_space_insensitive():
    set_backend("  NumPy ")
    assert rde.current_backend() == "numpy"
    assert get_backend(" NUMPY").name == "numpy"


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match="Unknown RDE backend"):
        get_backend("abacus")
    with pytest.raises(ValueError):
        set_backend("abacus")


def test_auto_picks_numpy_when_mlx_is_not_usable():
    with patch("rde.base.machine.mlx_usable", return_value=False):
        assert resolve_backend_name("auto") == "numpy"
        set_backend("auto")
        assert rde.current_backend() == "auto"
        assert get_backend().name == "numpy"


def test_auto_picks_mlx_when_usable():
    with patch("rde.base.machine.mlx_usable", return_value=True):
        assert resolve_backend_name("auto") == "mlx"


def test_unavailable_backend_raises_with_install_hint():
    with patch("rde.base.machine.mlx_usable", return_value=False):
        with pytest.raises(BackendUnavailable, match="rde\\[mlx\\]"):
            get_backend("mlx")


class _ListBackend(ArrayBackend):
    """A toy third-party backend that stores arrays as Python lists."""

    name = "lists"

    @classmethod
    def is_available(cls) -> bool:
        return True

    @property
    def xp(self):
        return np

    def asarray(self, value, dtype=None):
        return np.asarray(value, dtype=dtype).tolist()

    def to_numpy(self, value):
        return np.asarray(value)


def test_register_backend_makes_it_selectable():
    register_backend(_ListBackend)
    assert "lists" in list_backends()
    set_backend("lists")
    b = get_backend()
    assert isinstance(b, _ListBackend)
    assert b.asarray([1, 2]) == [1, 2]
    np.testing.assert_array_equal(b.to_numpy([1, 2]), [1, 2])


def test_register_backend_rejects_bad_input():
    with pytest.raises(TypeError):
        register_backend(object)  # type: ignore[arg-type]

    class _NoName(_ListBackend):
        name = ""

    with pytest.raises(ValueError):
        register_backend(_NoName)
    with pytest.raises(ValueError):
        register_backend(_ListBackend, name="auto")


def test_entry_point_backends_are_discovered(monkeypatch):
    class _EP:
        name = "fromplugin"

        @staticmethod
        def load():
            return _ListBackend

    monkeypatch.setattr(backend_mod, "_entry_points_loaded", False)
    monkeypatch.setattr(backend_mod, "entry_points", lambda group: [_EP()] if group == "rde.backends" else [])
    assert "fromplugin" in list_backends()
    assert isinstance(get_backend("fromplugin"), _ListBackend)


def test_broken_entry_point_warns_but_does_not_break(monkeypatch):
    class _BadEP:
        name = "broken"

        @staticmethod
        def load():
            raise ImportError("missing private dependency")

    monkeypatch.setattr(backend_mod, "_entry_points_loaded", False)
    monkeypatch.setattr(backend_mod, "entry_points", lambda group: [_BadEP()])
    with pytest.warns(UserWarning, match="broken"):
        names = list_backends()
    assert "broken" not in names
    assert "numpy" in names


def test_abstract_backend_cannot_be_instantiated():
    with pytest.raises(TypeError):
        ArrayBackend()  # type: ignore[abstract]


def test_torch_backend_round_trip_when_available():
    if "torch" not in list_backends(available_only=True):
        pytest.skip("torch not usable here")
    b = get_backend("torch")
    t = b.asarray(np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(b.to_numpy(t * 2), [2.0, 4.0, 6.0])


def test_mlx_backend_round_trip_when_available():
    if "mlx" not in list_backends(available_only=True):
        pytest.skip("MLX not usable here")
    b = get_backend("mlx")
    a = b.asarray(np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(b.to_numpy(a * 2), [2.0, 4.0, 6.0], rtol=1e-6)


def test_top_level_package_exposes_backend_api():
    for name in ("set_backend", "get_backend", "current_backend", "list_backends", "register_backend"):
        assert hasattr(rde, name)
