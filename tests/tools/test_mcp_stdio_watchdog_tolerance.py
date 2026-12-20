"""The stdio watchdog must not kill a live MCP server over float noise in the parent's start time."""
import os
from types import SimpleNamespace

import tools.mcp_stdio_watchdog as wd


def _fake_psutil(create_time):
    return SimpleNamespace(pid_exists=lambda pid: True, Process=lambda pid: SimpleNamespace(create_time=lambda: create_time),
                           Error=Exception)


def test_tiny_start_time_difference_is_not_orphaned(monkeypatch):
    monkeypatch.setattr(wd, "psutil", _fake_psutil(1797748526.5800002))
    assert wd._is_orphaned(42, 1797748526.58, getppid=lambda: 42) is False


def test_reused_pid_with_other_start_time_is_orphaned(monkeypatch):
    monkeypatch.setattr(wd, "psutil", _fake_psutil(1797749000.0))
    assert wd._is_orphaned(42, 1797748526.58, getppid=lambda: 42) is True


def test_parent_changed_is_orphaned(monkeypatch):
    monkeypatch.setattr(wd, "psutil", _fake_psutil(1797748526.58))
    assert wd._is_orphaned(42, 1797748526.58, getppid=lambda: 1) is True
