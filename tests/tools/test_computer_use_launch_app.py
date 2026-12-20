"""computer_use(action='launch_app'): start a desktop app without the terminal.

Webtop benchmark (Dec 2026): "open a text editor on the webtop and type a
line" took 23 model calls / 56 s because computer_use could not start apps,
so the model probed users, DISPLAY and D-Bus from the terminal first.
"""

import json
import os
from unittest.mock import patch

import pytest


@pytest.fixture(autouse=True)
def _noop_backend():
    from tools.computer_use.tool import reset_backend_for_tests
    reset_backend_for_tests()
    with patch.dict(os.environ, {"HERMES_COMPUTER_USE_BACKEND": "noop"}, clear=False):
        yield
    reset_backend_for_tests()


def _backend():
    from tools.computer_use.tool import _get_backend
    return _get_backend()


def test_schema_lists_launch_app_and_urls():
    from tools.computer_use.schema import COMPUTER_USE_SCHEMA
    props = COMPUTER_USE_SCHEMA["parameters"]["properties"]
    assert "launch_app" in props["action"]["enum"]
    assert props["urls"]["type"] == "array"


def test_launch_app_starts_app_and_targets_its_window():
    from tools.computer_use.tool import handle_computer_use
    backend = _backend()
    out = json.loads(handle_computer_use({"action": "launch_app", "app": "mousepad"}))
    assert out.get("ok") is True
    assert out.get("action") == "launch_app"
    assert "Untitled 1 - Mousepad" in out.get("message", "")
    assert ("launch_app", {"name": "mousepad", "urls": None}) in backend.calls
    assert backend._active_window_id == 77
    assert backend._last_app == "Mousepad"


def test_launch_app_requires_app_or_urls():
    from tools.computer_use.tool import handle_computer_use
    out = json.loads(handle_computer_use({"action": "launch_app"}))
    assert "error" in out


def test_launch_app_accepts_single_url_string():
    from tools.computer_use.tool import handle_computer_use
    backend = _backend()
    handle_computer_use({"action": "launch_app", "urls": "https://example.com"})
    assert ("launch_app", {"name": None, "urls": ["https://example.com"]}) in backend.calls


def test_launch_app_unsupported_backend_reports_error():
    from tools.computer_use.tool import handle_computer_use
    backend = _backend()
    with patch.object(type(backend), "launch_app", None):
        out = json.loads(handle_computer_use({"action": "launch_app", "app": "x"}))
    assert "not supported" in out["error"]


def test_launch_app_needs_approval_like_other_mutations():
    from tools.computer_use import tool
    assert "launch_app" in tool._DESTRUCTIVE_ACTIONS


def test_guidance_mentions_launch_app():
    from agent.prompt_builder import computer_use_guidance
    assert "launch_app" in computer_use_guidance("linux")
