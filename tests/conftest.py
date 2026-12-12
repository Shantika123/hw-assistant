"""Shared fixtures: a 'simulated laptop' that feeds saved command output to the tools."""

from pathlib import Path

import pytest

from hwqa import executor as ex

FIX = Path(__file__).parent.parent / "hwqa" / "sample_data"
from hwqa.simulate import FILES, INLINE, sample_output

SAMPLES = {k: sample_output(k) for k in [*FILES, *INLINE]}


def read(path):
    p = FIX / path
    return p.read_text() if p.exists() else ""


@pytest.fixture
def laptop(monkeypatch):
    """Pretend every allow-listed command succeeded with the sample output."""
    def fake_run(key, timeout=5):
        if key not in ex.ALLOWED_COMMANDS:
            return ex.CommandResult(False, error_kind="rejected")
        return ex.CommandResult(True, SAMPLES[key])
    monkeypatch.setattr(ex, "run_command", fake_run)
    monkeypatch.setattr(ex, "available_commands", lambda: {k: True for k in ex.ALLOWED_COMMANDS})
    return SAMPLES


@pytest.fixture
def laptop_no_root(laptop, monkeypatch):
    """Same laptop, but sudo is not configured, so dmidecode is refused."""
    original = ex.run_command

    def fake_run(key, timeout=5):
        if key == "dmidecode_memory":
            return ex.CommandResult(False, stderr="sudo: a password is required", error_kind="permission")
        return original(key, timeout)
    monkeypatch.setattr(ex, "run_command", fake_run)
