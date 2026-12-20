"""The MCP layer remembers the last full screenshot each server returned, for tools/screen_click.py to reuse."""
import base64
import io
from types import SimpleNamespace

from PIL import Image

from tools import mcp_tool


def _img_block(w, h):
    b = io.BytesIO(); Image.new("RGB", (w, h), (9, 9, 9)).save(b, "PNG")
    return SimpleNamespace(type="image", data=base64.b64encode(b.getvalue()).decode(), mimeType="image/png")


def test_full_screenshot_is_remembered_with_its_size(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    mcp_tool._last_screens.pop("srvls", None)
    mcp_tool._mcp_content_to_result([_img_block(320, 200)], None, image_canvas=None, server_name="srvls")
    s = mcp_tool.last_screen("srvls")
    assert s and (s["w"], s["h"]) == (320, 200)
    assert Image.open(s["path"]).size == (320, 200)


def test_zoom_crops_and_old_screenshots_are_not_used(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    mcp_tool._last_screens.pop("srvz", None)
    zoom = SimpleNamespace(type="text", text='[zoom {"x0": 0, "y0": 0, "side": 100}]')
    mcp_tool._mcp_content_to_result([zoom, _img_block(320, 200)], None, image_canvas=None, server_name="srvz")
    assert mcp_tool.last_screen("srvz") is None
    mcp_tool.remember_screen("srvz", "/x.png", 10, 10, at=0)
    assert mcp_tool.last_screen("srvz", max_age_s=20) is None
