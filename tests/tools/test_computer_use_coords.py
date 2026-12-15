"""Normalized (0-1000) coordinate support for computer_use."""

from __future__ import annotations

import base64
import json
import struct
import zlib

import pytest

from tools.computer_use import coords
from tools.computer_use import tool as cu_tool
from tools.computer_use.backend import ActionResult, CaptureResult


def _png(w: int, h: int) -> str:
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    raw = b"".join(b"\x00" + b"\x00" * w for _ in range(h))
    data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return base64.b64encode(data).decode()


class _Rec:
    """Minimal backend recording click/drag/scroll args."""

    def __init__(self, w=1568, h=882):
        self.w, self.h, self.calls = w, h, []

    def capture(self, mode="som", app=None):
        return CaptureResult(mode=mode, width=self.w, height=self.h,
                             png_b64=_png(self.w, self.h), elements=[], app="", window_title="")

    def click(self, **kw):
        self.calls.append(("click", kw)); return ActionResult(ok=True, action="click")

    def drag(self, **kw):
        self.calls.append(("drag", kw)); return ActionResult(ok=True, action="drag")

    def scroll(self, **kw):
        self.calls.append(("scroll", kw)); return ActionResult(ok=True, action="scroll")


@pytest.fixture(autouse=True)
def _native_vision(monkeypatch):
    # Keep the screenshot on the multimodal path (no aux-vision LLM call).
    monkeypatch.setattr(cu_tool, "_should_route_through_aux_vision", lambda: False)


@pytest.fixture
def norm(monkeypatch):
    monkeypatch.setenv("HERMES_COMPUTER_USE_COORDINATE_SPACE", "normalized_1000")


def test_resolve_defaults_to_pixels(monkeypatch):
    monkeypatch.delenv("HERMES_COMPUTER_USE_COORDINATE_SPACE", raising=False)
    assert coords.resolve_coordinate_space("anything", {}) == coords.PIXELS


def test_resolve_per_model_exact_and_glob(monkeypatch):
    monkeypatch.delenv("HERMES_COMPUTER_USE_COORDINATE_SPACE", raising=False)
    cfg = {"coordinate_space": "pixels",
           "model_coordinate_space": {"local": "normalized_1000", "qwen*-vl*": "0-1000"}}
    assert coords.resolve_coordinate_space("local", cfg) == coords.NORM1000
    assert coords.resolve_coordinate_space("LOCAL", cfg) == coords.NORM1000
    assert coords.resolve_coordinate_space("qwen3-vl-32b", cfg) == coords.NORM1000
    assert coords.resolve_coordinate_space("claude-sonnet", cfg) == coords.PIXELS
    cfg["coordinate_space"] = "normalized"
    assert coords.resolve_coordinate_space("claude-sonnet", cfg) == coords.NORM1000


def test_env_overrides_config(monkeypatch):
    monkeypatch.setenv("HERMES_COMPUTER_USE_COORDINATE_SPACE", "pixels")
    cfg = {"model_coordinate_space": {"local": "normalized_1000"}}
    assert coords.resolve_coordinate_space("local", cfg) == coords.PIXELS


def test_to_screenshot_pixels():
    assert coords.to_screenshot_pixels(0, 0, (1568, 882)) == (0, 0)
    assert coords.to_screenshot_pixels(500, 500, (1568, 882)) == (784, 441)
    assert coords.to_screenshot_pixels(1000, 1000, (1568, 882)) == (1567, 881)
    with pytest.raises(ValueError):
        coords.to_screenshot_pixels(1, 2, None)


def test_click_converted_from_last_capture(norm):
    b = _Rec(1568, 858)
    cu_tool._dispatch(b, "capture", {"action": "capture", "mode": "vision"})
    out = json.loads(cu_tool._dispatch(b, "click", {"action": "click", "coordinate": [250, 750]}))
    assert out["ok"] is True
    assert "normalized" in out["message"]
    kw = b.calls[-1][1]
    assert (kw["x"], kw["y"]) == (392, 644)


def test_drag_and_scroll_converted(norm):
    b = _Rec(1000, 500)
    cu_tool._dispatch(b, "capture", {"action": "capture", "mode": "vision"})
    cu_tool._dispatch(b, "drag", {"action": "drag", "from_coordinate": [100, 100],
                                  "to_coordinate": [900, 900]})
    assert b.calls[-1][1]["from_xy"] == (100, 50) and b.calls[-1][1]["to_xy"] == (900, 450)
    cu_tool._dispatch(b, "scroll", {"action": "scroll", "coordinate": [500, 500]})
    assert (b.calls[-1][1]["x"], b.calls[-1][1]["y"]) == (500, 250)


def test_norm_click_without_capture_errors(norm):
    b = _Rec()
    out = json.loads(cu_tool._dispatch(b, "click", {"action": "click", "coordinate": [1, 1]}))
    assert "capture" in out["error"]
    assert b.calls == []


def test_pixel_mode_unchanged(monkeypatch):
    monkeypatch.setenv("HERMES_COMPUTER_USE_COORDINATE_SPACE", "pixels")
    b = _Rec()
    cu_tool._dispatch(b, "capture", {"action": "capture", "mode": "vision"})
    cu_tool._dispatch(b, "click", {"action": "click", "coordinate": [250, 750]})
    assert (b.calls[-1][1]["x"], b.calls[-1][1]["y"]) == (250, 750)


def test_capture_summary_and_schema_in_norm_mode(norm):
    b = _Rec()
    resp = cu_tool._dispatch(b, "capture", {"action": "capture", "mode": "vision"})
    assert "normalized 0-1000" in resp["text_summary"]
    ov = coords.dynamic_schema_overrides()
    assert "0 to 1000" in ov["parameters"]["properties"]["coordinate"]["description"]
    assert "never pixels" in ov["description"]
    assert coords.guidance_note()


def test_pixel_mode_has_no_overrides(monkeypatch):
    monkeypatch.setenv("HERMES_COMPUTER_USE_COORDINATE_SPACE", "pixels")
    assert coords.dynamic_schema_overrides() == {}
    assert coords.guidance_note() == ""


# ── cua-driver backend: Linux window pick + window_id on x/y actions ──────

_LINUX_WINDOWS = [  # _NET_CLIENT_LIST order, no z_index (cua-driver-rs on X11)
    {"app_name": "", "pid": 460, "window_id": 1, "is_on_screen": True, "title": "Desktop"},
    {"app_name": "", "pid": 2116, "window_id": 2, "is_on_screen": True,
     "title": "Docker docs - Google Chrome"},
    {"app_name": "", "pid": 442, "window_id": 3, "is_on_screen": True, "title": "xfce4-panel"},
]


def _backend(windows):
    from unittest.mock import MagicMock
    from tools.computer_use.cua_backend import CuaDriverBackend
    b = CuaDriverBackend()
    b._session = MagicMock()
    b._session.call_tool.return_value = {
        "data": "", "images": [], "structuredContent": {"windows": windows}, "isError": False,
    }
    return b


def test_linux_bare_capture_prefers_app_window_over_desktop():
    b = _backend(_LINUX_WINDOWS)
    b.capture(mode="som")
    assert b._active_window_id == 2


def test_linux_app_filter_matches_title_when_app_name_empty():
    b = _backend(_LINUX_WINDOWS)
    b.capture(mode="som", app="chrome")
    assert b._active_window_id == 2


def test_xy_click_and_drag_carry_window_id():
    b = _backend(_LINUX_WINDOWS)
    b.capture(mode="som")
    b.click(x=10, y=20)
    args = b._session.call_tool.call_args[0][1]
    assert args["window_id"] == 2 and (args["x"], args["y"]) == (10, 20)
    b.drag(from_xy=(1, 2), to_xy=(3, 4))
    assert b._session.call_tool.call_args[0][1]["window_id"] == 2
