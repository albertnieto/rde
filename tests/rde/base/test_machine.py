"""Machine profile: which kind of machine this is and which backend is recommended."""

from __future__ import annotations

import json
import platform
import sys

from rde.base.machine import format_machine_profile, machine_profile


def test_machine_profile_matches_platform():
    profile = machine_profile()
    machine = platform.machine().lower()
    assert profile.platform_machine == machine
    if sys.platform == "darwin" and machine == "arm64":
        assert profile.profile_id == "apple_silicon_mac"
    elif sys.platform == "darwin":
        assert profile.profile_id == "intel_mac"
    elif sys.platform.startswith("linux"):
        assert profile.profile_id == "linux"
    assert profile.recommended_backend == ("mlx" if profile.mlx_usable else "numpy")


def test_format_machine_profile_json_roundtrip():
    payload = json.loads(format_machine_profile(as_json=True))
    assert payload == machine_profile().to_dict()


def test_format_machine_profile_text_lists_every_field():
    text = format_machine_profile()
    for key in machine_profile().to_dict():
        assert f"{key}=" in text
