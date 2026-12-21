"""Adaptive reasoning per request (``agent.reasoning_adaptive_by_platform.<platform>``).

A request starts with the session's reasoning setting (for voice-driven computer use: thinking off, so the
first action lands in ~2 s). When it struggles, the rest of the request runs with thinking on: after a tool
error, a refused program or a failed program, or after more than ``after_steps`` model calls. Easy requests
stay fast; hard ones get to plan instead of trying one idea after another.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

DEFAULTS = {"escalate_to": "low", "after_steps": 6, "on_error": True}
_ERROR_MARKERS = ("Refused by mcp_servers", "Refused: this program", "code run failed", "returned error")


def settings_for_platform(agent_cfg: Dict[str, Any], platform: Optional[str]) -> Optional[Dict[str, Any]]:
    by = (agent_cfg or {}).get("reasoning_adaptive_by_platform")
    if not platform or not isinstance(by, dict) or not isinstance(by.get(str(platform)), dict):
        return None
    return {**DEFAULTS, **by[str(platform)]}


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    try:
        return json.dumps(content, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(content)


def _last_results_failed(messages: List[Dict[str, Any]]) -> bool:
    """True when a tool result after the last assistant message reports an error."""
    for msg in reversed(messages or []):
        role = msg.get("role")
        if role == "assistant":
            return False
        if role != "tool":
            continue
        text = _text(msg.get("content"))
        if '{"error"' in text[:600] or any(m in text[:4000] for m in _ERROR_MARKERS):   # results may be wrapped
            return True
    return False


def apply_adaptive_reasoning(agent: Any, step: int, messages: List[Dict[str, Any]]) -> None:
    """Set ``agent.reasoning_config`` for model call number ``step`` (1-based) of the current request."""
    cfg = getattr(agent, "_adaptive_reasoning", None)
    if not cfg:
        return
    state = getattr(agent, "_adaptive_state", None)
    if state is None:
        state = agent._adaptive_state = {}
    if step <= 1:
        if state.get("escalated") and agent.reasoning_config is state.get("config"):
            agent.reasoning_config = state.get("base")          # undo the previous request's switch
        state.clear()
        state["base"] = agent.reasoning_config
        return
    if not state.get("escalated"):
        failed = bool(cfg.get("on_error", True)) and _last_results_failed(messages)
        if failed or step > int(cfg.get("after_steps", 6)):
            from hermes_constants import parse_reasoning_effort
            new = parse_reasoning_effort(cfg.get("escalate_to", "low"))
            if new is None:
                return
            state.update(escalated=True, config=new, reason="error" if failed else "steps")
            agent.reasoning_config = new
