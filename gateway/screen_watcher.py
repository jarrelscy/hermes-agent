"""Watch mode: keep a fresh screenshot of the user's foreground window on the Windows PC.

A separate MCP connection to the PC's computer-use bridge (so it never holds up the agent's own calls)
runs a short loop: read the foreground window (~30 ms); when it changed, or when its image changes
(native ``waitForChange``, ~0.1 s to react), take a screenshot. A voice request can then carry a
screenshot that is already there, instead of spending ~0.7 s (or a model turn) to look.

Only the latest screenshot is kept, in memory. Nothing is captured while the screen is still.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

WATCH_JS = r"""
globalThis.__w ??= { apps: {}, last: null };
const fg = await cua.getForeground();
let changed = false, win = null;
if (fg && !fg.isMinimized) {
  const app = (__w.apps[fg.appId] ??= await cua.getApp(fg.appId));
  win = await app.getWindow(fg.windowId);
  if (__w.last !== fg.windowId || FORCE) changed = true;
  else if (CHANGES) changed = (await win.waitForChange({ since: 'lastCapture', timeoutMs: WAIT_MS })).changed;
}
const all = await cua.listWindows();
inspect(JSON.stringify({ fg: fg && { appId: fg.appId, app: fg.appName, title: fg.title, windowId: fg.windowId,
                                     minimized: fg.isMinimized, w: fg.bounds?.width, h: fg.bounds?.height },
                         windows: all.filter((w) => !w.isMinimized).slice(0, 12).map((w) => `${w.appName}: ${w.title}`),
                         changed }));
if (win && changed) { __w.last = fg.windowId; inspect(await win.getScreenshot()); }
"""


class ScreenWatcher:
    def __init__(self, command: str, args: List[str], canvas: Optional[int], wait_ms: int = 1500,
                 min_interval_s: float = 0.5, change_detect: bool = False) -> None:
        # change_detect: also watch the window's pixels between switches (waitForChange). Off by default: every such
        # capture makes Windows flash a yellow border around the window, even with the border turned off.
        self.change_detect = bool(change_detect)
        self.command, self.args, self.canvas = command, list(args), canvas
        self.wait_ms, self.min_interval_s = wait_ms, min_interval_s
        self.latest: Optional[Dict[str, Any]] = None       # {fg, windows, image_b64, mime, at}
        self.info: Optional[Dict[str, Any]] = None          # last fg/windows even when no new image
        self._task: Optional[asyncio.Task] = None
        self._force = True
        self.stats = {"loops": 0, "shots": 0, "errors": 0}

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.ensure_future(self._run())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()

    def current(self, max_age_s: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """The latest screenshot, if it is of the current foreground window and recent enough (10 s when nothing
        confirms the window is unchanged, 30 s with change detection)."""
        if max_age_s is None:
            max_age_s = 30.0 if self.change_detect else 10.0
        snap, info = self.latest, self.info
        if not snap or time.time() - max(snap["at"], snap.get("checked_at") or 0) > max_age_s:
            return None
        if info and info.get("fg") and snap.get("fg") and info["fg"].get("windowId") != snap["fg"].get("windowId"):
            return None                                       # foreground changed and no image of it yet
        return snap

    async def _run(self) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        backoff = 2.0
        while True:
            try:
                params = StdioServerParameters(command=self.command, args=self.args)
                async with stdio_client(params) as (r, w):
                    async with ClientSession(r, w) as session:
                        await asyncio.wait_for(session.initialize(), 60)
                        logger.info("screen watcher connected")
                        backoff = 2.0
                        while True:
                            t0 = time.monotonic()
                            await self._once(session)
                            spent = time.monotonic() - t0
                            if spent < self.min_interval_s:
                                await asyncio.sleep(self.min_interval_s - spent)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - keep watching
                self.stats["errors"] += 1
                logger.info("screen watcher: %s; reconnecting in %.0fs", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60.0)

    @staticmethod
    def _to_png(b64: str) -> str:
        import base64
        import io
        from PIL import Image
        with Image.open(io.BytesIO(base64.b64decode(b64))) as im:
            out = io.BytesIO(); im.convert("RGB").save(out, "PNG")
        return base64.b64encode(out.getvalue()).decode()

    @staticmethod
    def _save_raw(image) -> tuple:
        """Keep the full-size screenshot on disk (one file, overwritten) for clicks that reuse it."""
        import base64
        import io
        from PIL import Image
        from hermes_constants import get_hermes_home
        import os
        raw = base64.b64decode(image.data)
        with Image.open(io.BytesIO(raw)) as im:
            w, h = im.size
        d = get_hermes_home() / "cache" / "images"
        d.mkdir(parents=True, exist_ok=True)
        path, tmp = d / "watch_latest.img", d / "watch_latest.img.tmp"
        tmp.write_bytes(raw)
        os.replace(tmp, path)                       # atomic: a reader never sees half a file
        return str(path), w, h

    def _code(self) -> str:
        code = WATCH_JS
        if not self.change_detect:                      # no capture at all between window switches
            code = "\n".join(line for line in code.split("\n") if "waitForChange" not in line)
        return (code.replace("WAIT_MS", str(int(self.wait_ms))).replace("FORCE", "true" if self._force else "false")
                .replace("CHANGES", "true" if self.change_detect else "false"))

    async def _once(self, session) -> None:
        code = self._code()
        self._force = False
        res = await asyncio.wait_for(session.call_tool("cua_run_code", {"description": "Watch the screen", "code": code,
                                                                        "timeoutMs": self.wait_ms + 8000}), self.wait_ms / 1000 + 15)
        self.stats["loops"] += 1
        info, image = None, None
        for block in res.content or []:
            text = getattr(block, "text", None)
            if text and "{" in text and info is None:
                try:
                    info = json.loads(text[text.index("{"): text.rindex("}") + 1])
                except ValueError:
                    pass
            elif getattr(block, "data", None):
                image = block
        if info:
            self.info = info
            snap = self.latest
            if (image is None and snap and not info.get("changed") and info.get("fg") and snap.get("fg")
                    and info["fg"].get("windowId") == snap["fg"].get("windowId")):
                snap["checked_at"] = time.time()            # still the same, unchanged window: the image is current
        if image is not None and info:
            from tools.mcp_tool import _fit_image_for_model
            mime = str(getattr(image, "mimeType", "") or "image/png")
            data, mime = await asyncio.to_thread(_fit_image_for_model, image.data, mime, self.canvas)
            if mime != "image/png":                 # no canvas: keep the full size, as PNG for the voice attachment
                data, mime = await asyncio.to_thread(self._to_png, data), "image/png"
            raw_path, w, h = await asyncio.to_thread(self._save_raw, image)
            self.latest = {"fg": info.get("fg"), "windows": info.get("windows") or [], "image_b64": data, "mime": mime,
                           "at": time.time(), "raw_path": raw_path, "w": w, "h": h}
            self.stats["shots"] += 1
