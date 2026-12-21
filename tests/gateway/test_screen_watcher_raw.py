"""Watch mode keeps the full-size screenshot too, so a click on a voice request can reuse it."""
import asyncio
import base64
import io
from types import SimpleNamespace

from PIL import Image

from gateway.screen_watcher import ScreenWatcher


def test_snapshot_keeps_the_full_size_image(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    b = io.BytesIO(); Image.new("RGB", (640, 400), (1, 2, 3)).save(b, "PNG")
    img = SimpleNamespace(data=base64.b64encode(b.getvalue()).decode(), mimeType="image/png")
    info = SimpleNamespace(text='{"fg": {"windowId": 7, "app": "x"}, "windows": [], "changed": true}')

    class Session:
        async def call_tool(self, name, args):
            return SimpleNamespace(content=[info, img])

    w = ScreenWatcher("ssh", [], canvas=1302)
    asyncio.run(w._once(Session()))
    snap = w.latest
    assert (snap["w"], snap["h"]) == (640, 400)
    assert Image.open(snap["raw_path"]).size == (640, 400)


def test_a_still_screen_keeps_its_screenshot_current(monkeypatch, tmp_path):
    """Nothing is captured while the screen is still; a loop that saw no change keeps the last image valid."""
    import time
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    b = io.BytesIO(); Image.new("RGB", (64, 40), (1, 2, 3)).save(b, "PNG")
    img = SimpleNamespace(data=base64.b64encode(b.getvalue()).decode(), mimeType="image/png")
    replies = [[SimpleNamespace(text='{"fg": {"windowId": 7}, "windows": [], "changed": true}'), img],
               [SimpleNamespace(text='{"fg": {"windowId": 7}, "windows": [], "changed": false}')]]

    class Session:
        async def call_tool(self, name, args):
            return SimpleNamespace(content=replies.pop(0))

    w = ScreenWatcher("ssh", [], canvas=None)
    asyncio.run(w._once(Session()))
    w.latest["at"] -= 120                                  # captured two minutes ago
    assert w.current() is None
    asyncio.run(w._once(Session()))                        # ... and still unchanged now
    assert w.current() is not None
    assert time.time() - w.current()["checked_at"] < 5


def test_another_window_in_front_does_not_refresh_the_old_screenshot(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    b = io.BytesIO(); Image.new("RGB", (64, 40), (1, 2, 3)).save(b, "PNG")
    img = SimpleNamespace(data=base64.b64encode(b.getvalue()).decode(), mimeType="image/png")
    replies = [[SimpleNamespace(text='{"fg": {"windowId": 7}, "windows": [], "changed": true}'), img],
               [SimpleNamespace(text='{"fg": {"windowId": 8}, "windows": [], "changed": false}')]]

    class Session:
        async def call_tool(self, name, args):
            return SimpleNamespace(content=replies.pop(0))

    w = ScreenWatcher("ssh", [], canvas=None)
    asyncio.run(w._once(Session()))
    w.latest["at"] -= 120
    asyncio.run(w._once(Session()))
    assert w.current() is None
