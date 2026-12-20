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
