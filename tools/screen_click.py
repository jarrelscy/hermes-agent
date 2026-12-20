"""Precise clicks on a computer-use screen from pixels only.

A vision model's first point is usually on or near the right element but often 5-30 px off a small
icon or link. ``refine`` crops a square around that point, enlarges it, outlines the shapes it finds
in the pixels as numbered boxes, asks the model which number is the target, and returns the centre
of that box. Choosing a number is much easier for the model than pointing: on a 93-target test set
this took clicks from ~70% to ~84% inside the target.

``make_click_handler`` wraps this as a tool for an MCP computer-use server whose ``cua_run_code``
tool runs DeepSeek-Harness programs: look at the window, refine the point, click, look again.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import math
import re
import time
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

Box = Tuple[int, int, int, int]                     # x, y, width, height in screen pixels
CROP_SIDE = 400                                     # screen pixels around the first point
CROP_OUT = 900                                      # enlarged size sent to the model (as accurate as 1300, faster)
MAX_MARKS = 60


def find_elements(image) -> List[Box]:
    """Boxes around the separate shapes (words, icons, buttons) in ``image``, from edges only."""
    import cv2
    import numpy as np
    gray = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 30, 90)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)))   # join letters into words
    _n, _labels, stats, _c = cv2.connectedComponentsWithStats(edges, 8)
    return [tuple(int(v) for v in s[:4]) for s in stats[1:]
            if max(s[2], s[3]) >= 8 and min(s[2], s[3]) >= 2 and s[2] <= 420 and s[3] <= 110]


def _distance(box: Box, x: float, y: float) -> float:
    bx, by, bw, bh = box
    return math.hypot(max(bx - x, 0, x - bx - bw), max(by - y, 0, y - by - bh))


def _marked_crop(image, x: float, y: float, side: int = CROP_SIDE):
    from PIL import ImageDraw, ImageFont
    w, h = image.size
    x0 = int(min(max(0, x - side / 2), max(0, w - side)))
    y0 = int(min(max(0, y - side / 2), max(0, h - side)))
    x1, y1 = min(w, x0 + side), min(h, y0 + side)
    boxes = [b for b in find_elements(image.crop((x0, y0, x1, y1)))]
    boxes = sorted(((b[0] + x0, b[1] + y0, b[2], b[3]) for b in boxes), key=lambda b: _distance(b, x, y))[:MAX_MARKS]
    scale = CROP_OUT / side
    crop = image.crop((x0, y0, x1, y1)).convert("RGB")
    crop = crop.resize((max(1, int((x1 - x0) * scale)), max(1, int((y1 - y0) * scale))))
    draw = ImageDraw.Draw(crop)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    for i, (bx, by, bw, bh) in enumerate(boxes, 1):
        left, top = (bx - x0) * scale, (by - y0) * scale
        draw.rectangle([left, top, left + bw * scale, top + bh * scale], outline=(255, 0, 0), width=2)
        draw.rectangle([left, top - 17, left + 9 * len(str(i)) + 4, top], fill=(255, 0, 0))
        draw.text((left + 2, top - 17), str(i), fill=(255, 255, 255), font=font)
    return crop, boxes


def refine(image, x: float, y: float, target: str,
           chooser: Callable[[Any, str, int], Optional[int]]) -> Tuple[float, float, Dict[str, Any]]:
    """Return a better point for ``target`` near (x, y) in ``image`` pixels, and what was done."""
    try:
        crop, boxes = _marked_crop(image, x, y)
        if not boxes:
            return x, y, {"box": 0, "boxes": 0}
        choice = chooser(crop, target, len(boxes))
        if choice and 1 <= int(choice) <= len(boxes):
            bx, by, bw, bh = boxes[int(choice) - 1]
            return bx + bw / 2, by + bh / 2, {"box": int(choice), "boxes": len(boxes)}
        return x, y, {"box": 0, "boxes": len(boxes)}
    except Exception as exc:  # noqa: BLE001 - fall back to the model's own point
        logger.info("screen_click refine failed: %s", exc)
        return x, y, {"box": 0, "error": str(exc)}


def model_chooser(timeout: float = 20.0) -> Callable[[Any, str, int], Optional[int]]:
    """Ask the configured main model which numbered box is the target (thinking off)."""
    from hermes_cli.config import load_config
    model = (load_config() or {}).get("model") or {}
    base_url, key, name = str(model.get("base_url") or "").rstrip("/"), model.get("api_key") or "", model.get("default")

    def choose(crop, target: str, count: int) -> Optional[int]:
        buf = io.BytesIO(); crop.save(buf, "PNG")
        body = {
            "model": name, "max_tokens": 200, "temperature": 0,
            "chat_template_kwargs": {"thinking": False, "enable_thinking": False},
            "tools": [{"type": "function", "function": {
                "name": "choose", "description": "Choose the numbered box that is the target.",
                "parameters": {"type": "object", "properties": {"number": {"type": "integer"}}, "required": ["number"]}}}],
            "tool_choice": "required",
            "messages": [
                {"role": "system", "content": "You operate the user's computer by looking at screenshots and clicking."},
                {"role": "user", "content": [
                    {"type": "text", "text": f"Click: {target}. This is an enlarged part of the screen. Elements are marked "
                                             f"with numbered red boxes (1-{count}). Choose the number of the box on the "
                                             "target. If no box is on it, choose 0."},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}}]}],
        }
        req = urllib.request.Request(base_url + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        reply = json.load(urllib.request.urlopen(req, timeout=timeout))
        call = reply["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
        return int(json.loads(call)["number"])

    return choose


SCHEMA_DESCRIPTION = (
    "Click something on the Windows PC precisely. Give a short description of the target as you see it "
    "(e.g. 'the X that closes the Welcome tab', 'the Bookmarks link') and your best point for it, as 0-1000 of "
    "the square screenshot you saw, like H.tap. The tool zooms in around your point, picks the exact element and "
    "clicks it, then returns the window's new screenshot. Use it for every single click; use H.do for typing, keys "
    "and batches."
)


def schema(name: str) -> Dict[str, Any]:
    return {"name": name, "description": SCHEMA_DESCRIPTION, "parameters": {
        "type": "object",
        "properties": {
            "target": {"type": "string", "description": "What to click, as it looks on screen."},
            "x": {"type": "number", "description": "0-1000 across the square screenshot."},
            "y": {"type": "number", "description": "0-1000 down the square screenshot."},
            "action": {"type": "string", "enum": ["click", "double", "right"], "description": "Default click."},
            "window": {"type": "string", "description": "JavaScript for the window, default FG.win."},
        },
        "required": ["target", "x", "y"],
    }}


def _result_text(raw: Any) -> Tuple[str, Optional[str]]:
    """(text, error) from a cua_run_code handler result (JSON string or multimodal envelope)."""
    payload = raw.get("text_summary") if isinstance(raw, dict) else raw
    try:
        data = json.loads(payload)
    except (TypeError, ValueError):
        return str(payload or ""), None
    if isinstance(data, dict) and data.get("error"):
        return "", str(data["error"])
    result = data.get("result") if isinstance(data, dict) else data
    return (result if isinstance(result, str) else json.dumps(result)), None


def _with_note(raw: Any, note: str) -> Any:
    """Put ``note`` in front of the result text the model reads."""
    def edit(payload: str) -> str:
        try:
            data = json.loads(payload)
            if isinstance(data, dict) and isinstance(data.get("result"), str):
                data["result"] = note + "\n" + data["result"]
                return json.dumps(data, ensure_ascii=False)
        except (TypeError, ValueError):
            pass
        return payload
    if isinstance(raw, dict) and raw.get("_multimodal"):
        out = dict(raw)
        out["text_summary"] = edit(raw.get("text_summary") or "")
        out["content"] = [dict(c, text=edit(c["text"])) if c.get("type") == "text" else c for c in raw.get("content", [])]
        return out
    return edit(raw)


def make_click_handler(run: Callable[..., Any], canvas: Optional[int],
                       chooser: Optional[Callable[[Any, str, int], Optional[int]]] = None,
                       screen_source: Optional[Callable[[], Optional[Dict[str, Any]]]] = None) -> Callable[..., Any]:
    """Tool handler: refine the point for the target on a screenshot, click it, look again.

    ``run(args)`` runs a cua_run_code program (the MCP tool handler). ``screen_source()`` returns the last
    full screenshot the model was shown (``{path, w, h}``) or None; the point the model gave refers to that
    image, so reusing it saves a round trip to the PC. The click program first checks that the window still
    has that size; if not (another window, resized), it does not click and the handler looks again.
    Points are 0-1000 of the square screenshot, as in the helpers.
    """
    from PIL import Image

    def look(win: str):
        res = run({"description": "Look before clicking", "timeoutMs": 30000, "code": (
            f"const w = {win};\n"
            "const s = globalThis.H ? await H.look(w) : await w.getScreenshot();\n"
            "inspect(JSON.stringify({ w: s.width, h: s.height }));\ninspect(s);")})
        text, err = _result_text(res)
        if err:
            return None, f"Could not look at the window: {err}"
        dims = re.search(r'\{"w":\s*(\d+),\s*"h":\s*(\d+)\}', text)
        media = re.search(r"MEDIA:(\S+)", text)
        if not dims or not media:
            return None, "Could not look at the window (no screenshot)."
        return {"path": media.group(1), "w": int(dims.group(1)), "h": int(dims.group(2))}, None

    def handler(args: Dict[str, Any], **_kw) -> Any:
        target = str(args.get("target") or "").strip() or "the target"
        win = str(args.get("window") or "FG.win")
        action = str(args.get("action") or "click")
        button = "right" if action == "right" else "left"
        count = 2 if action == "double" else 1
        t0 = time.monotonic()
        snap = None
        try:
            snap = screen_source() if screen_source else None
        except Exception:  # noqa: BLE001
            snap = None
        reused = bool(snap)
        for attempt in range(2):
            if not snap:
                snap, err = look(win)
                if err:
                    return json.dumps({"error": err})
            w, h = int(snap["w"]), int(snap["h"])
            side = max(w, h)
            px, py = float(args["x"]) / 1000 * side, float(args["y"]) / 1000 * side
            image = Image.open(snap["path"]).convert("RGB")
            t_choose = time.monotonic()
            rx, ry, info = refine(image, px, py, target, chooser or model_chooser())
            t_click = time.monotonic()
            rx, ry = int(round(min(max(rx, 0), w - 1))), int(round(min(max(ry, 0), h - 1)))
            guard = "false"
            if reused and attempt == 0:      # the reused screenshot must still match the window
                guard = (f"(() => {{ const b = __wins.find((x) => x.windowId === w.windowId)?.bounds; "
                         f"return !!b && (Math.abs(b.width - {w}) > 24 || Math.abs(b.height - {h}) > 24); }})()")
            after = run({"description": f"Click {target}"[:80], "timeoutMs": 30000, "code": (
                f"const w = {win};\n"
                + ("const __wins = await cua.listWindows();\n" if guard != "false" else "")
                + f"if ({guard}) {{\n  inspect('STALE');\n}} else {{\n"
                f"  await w.click([{rx}, {ry}], {{ mouseButton: '{button}', clickCount: {count} }});\n"
                "  if (globalThis.H) await H.settle(w, 800); else await new Promise((r) => setTimeout(r, 500));\n"
                "  inspect(globalThis.H ? await H.look(w) : await w.getScreenshot());\n}")})
            text, err2 = _result_text(after)
            if not err2 and guard and text.lstrip().startswith("STALE"):
                snap, reused = None, False             # the window changed: look and try once more
                continue
            logger.info("screen_click %r: %s screenshot, look+prep %.2fs, choose %.2fs, click+look %.2fs, box %s",
                        target[:60], "reused" if reused else "new", t_choose - t0, t_click - t_choose,
                        time.monotonic() - t_click, info.get("box"))
            moved = "kept your point" if not info.get("box") else f"box {info['box']} of {info.get('boxes')}"
            note = (f"Clicked {target} at ({rx}, {ry}) window px ({moved}, {time.monotonic() - t0:.1f}s). "
                    "Check the screenshot below before the next step.")
            if err2:
                return json.dumps({"error": f"{note} The click failed: {err2}"})
            return _with_note(after, note)
        return json.dumps({"error": "The window kept changing; look at it and try again."})

    return handler
