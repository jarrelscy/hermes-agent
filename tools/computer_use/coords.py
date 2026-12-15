"""Coordinate convention for `computer_use` pixel targets.

Two conventions are supported for the `coordinate` / `from_coordinate` /
`to_coordinate` arguments:

* ``pixels`` (default, legacy): integers in the pixel space of the last
  capture's screenshot, i.e. the image the model actually saw. cua-driver
  maps screenshot pixels back to real window pixels itself (it downsizes
  captures to ``max_image_dimension`` and scales clicks back up).

* ``normalized_1000``: integers 0-1000 relative to the last screenshot,
  (0, 0) = top-left, (1000, 1000) = bottom-right. Many grounding models
  (Qwen-VL, DeepSeek-VL, UI-TARS, ...) are trained on this and are far more
  accurate with it than with raw pixels. Hermes converts to screenshot
  pixels using the dimensions of the last capture before handing the click
  to the backend, so it is invariant to any downscaling done by cua-driver
  or by the agent before the image reaches the model.

Selection (first match wins), all under ``computer_use`` in config.yaml::

    computer_use:
      coordinate_space: pixels            # global default
      model_coordinate_space:             # per-model overrides
        local: normalized_1000            # exact name or fnmatch glob,
        "qwen*-vl*": normalized_1000      # case-insensitive

The env var ``HERMES_COMPUTER_USE_COORDINATE_SPACE`` overrides both.
"""

from __future__ import annotations

import fnmatch
import logging
import os
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

PIXELS = "pixels"
NORM1000 = "normalized_1000"
NORM_SCALE = 1000

_ALIASES = {
    "pixels": PIXELS, "pixel": PIXELS, "px": PIXELS, "screenshot": PIXELS,
    "normalized_1000": NORM1000, "normalised_1000": NORM1000,
    "normalized": NORM1000, "normalised": NORM1000, "norm1000": NORM1000,
    "norm": NORM1000, "0-1000": NORM1000, "1000": NORM1000,
}


def canonical(value: Any) -> Optional[str]:
    """Map a user-supplied setting to PIXELS / NORM1000, or None if unknown."""
    if value is None:
        return None
    key = str(value).strip().lower()
    if not key:
        return None
    out = _ALIASES.get(key)
    if out is None:
        logger.warning("computer_use: unknown coordinate_space %r; using pixels", value)
    return out


def _main_model() -> str:
    try:
        from agent.auxiliary_client import _read_main_model
        return _read_main_model() or ""
    except Exception:
        return ""


def _cu_config() -> Dict[str, Any]:
    try:
        from hermes_cli.config import load_config_readonly
        cfg = load_config_readonly()
    except Exception:
        return {}
    section = cfg.get("computer_use") if isinstance(cfg, dict) else None
    return section if isinstance(section, dict) else {}


def resolve_coordinate_space(model: Optional[str] = None,
                             cu_cfg: Optional[Dict[str, Any]] = None) -> str:
    """Return PIXELS or NORM1000 for the active (or given) model."""
    env = canonical(os.environ.get("HERMES_COMPUTER_USE_COORDINATE_SPACE"))
    if env:
        return env
    cu_cfg = _cu_config() if cu_cfg is None else cu_cfg
    model = (_main_model() if model is None else model).strip().lower()
    per_model = cu_cfg.get("model_coordinate_space")
    if model and isinstance(per_model, dict):
        # Exact match first, then globs, so `local` never loses to `l*`.
        for pattern, space in per_model.items():
            if str(pattern).strip().lower() == model:
                return canonical(space) or PIXELS
        for pattern, space in per_model.items():
            if fnmatch.fnmatchcase(model, str(pattern).strip().lower()):
                return canonical(space) or PIXELS
    return canonical(cu_cfg.get("coordinate_space")) or PIXELS


def to_screenshot_pixels(x: Any, y: Any, size: Optional[Tuple[int, int]]) -> Tuple[int, int]:
    """Convert a 0-1000 point to pixels of a ``size=(w, h)`` screenshot.

    Raises ValueError when no capture size is known (the model must capture
    first) or the inputs are not numbers.
    """
    if not size or not size[0] or not size[1]:
        raise ValueError(
            "normalized coordinates need a screenshot to be relative to; "
            "call computer_use action='capture' first"
        )
    w, h = int(size[0]), int(size[1])
    fx, fy = float(x), float(y)
    px = int(round(fx / NORM_SCALE * w))
    py = int(round(fy / NORM_SCALE * h))
    # (1000, 1000) is the bottom-right edge; keep it on the last pixel.
    return max(0, min(w - 1, px)), max(0, min(h - 1, py))


# ---------------------------------------------------------------------------
# Model-facing text
# ---------------------------------------------------------------------------

NORM_COORD_DESC = (
    "Point [x, y] in NORMALIZED coordinates from 0 to 1000 relative to the "
    "last capture's screenshot: (0, 0) is the top-left corner and "
    "(1000, 1000) the bottom-right, whatever the image size. Do NOT give "
    "pixel coordinates. Prefer `element` when an index is available."
)

NORM_SUMMARY_NOTE = (
    "coordinates: give click/drag/scroll points as [x, y] normalized 0-1000 "
    "over this screenshot ((0,0)=top-left, (1000,1000)=bottom-right), not pixels"
)

NORM_GUIDANCE = (
    "## Coordinates\n"
    "When you click, drag or scroll by position, give `coordinate` "
    "(and `from_coordinate` / `to_coordinate`) as [x, y] in normalized "
    "0-1000 coordinates over the most recent screenshot: (0, 0) is the "
    "top-left corner and (1000, 1000) the bottom-right, regardless of the "
    "image's pixel size. Never give raw pixel coordinates. Hermes converts "
    "them to screen pixels for you.\n"
)


def dynamic_schema_overrides() -> Dict[str, Any]:
    """Registry hook: rewrite coordinate descriptions for the active mode."""
    if resolve_coordinate_space() != NORM1000:
        return {}
    from tools.computer_use.schema import COMPUTER_USE_SCHEMA
    import copy
    params = copy.deepcopy(COMPUTER_USE_SCHEMA["parameters"])
    props = params["properties"]
    for key in ("coordinate", "from_coordinate", "to_coordinate"):
        if key in props:
            props[key]["description"] = NORM_COORD_DESC + (
                "" if key == "coordinate" else
                (" Drag source." if key == "from_coordinate" else " Drag target.")
            )
    description = COMPUTER_USE_SCHEMA["description"].replace(
        "Pixel coordinates are supported for models trained on them.",
        "Positions are normalized 0-1000 over the screenshot "
        "((0,0) top-left, (1000,1000) bottom-right), never pixels.",
    )
    return {"description": description, "parameters": params}


def guidance_note() -> str:
    """Extra system-prompt text for the active mode ('' for pixels)."""
    return NORM_GUIDANCE if resolve_coordinate_space() == NORM1000 else ""
