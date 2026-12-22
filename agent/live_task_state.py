"""What a running agent turn is doing right now, for answering the user while it works.

The tool executor and the conversation loop record a few cheap facts on the agent as they go (``note_*``);
``snapshot`` copies them out (any thread, never blocks or changes the running turn) and ``format_task_state``
turns a snapshot into the short text the voice quick reply reads.  Everything here is best effort: a missing
attribute means "unknown", never an exception into the agent loop.
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections import deque
from typing import Any, Dict, List, Optional

MAX_STEPS = 8                   # finished tool calls kept per turn
ARGS_CHARS = 120
RESULT_CHARS = 200
_ARG_KEYS = ("description", "url", "command", "target", "query", "action", "path", "file_path", "name", "text", "keys", "x",
             "y", "selector", "element", "goal", "task", "prompt", "skill", "content")
_SPAN_RE = re.compile(r"\[Audio from the user\]\s*(\S.*?)(?:\n\n|\Z)", re.S)
_UNTRUSTED_RE = re.compile(r"^\s*<untrusted_tool_result[^>]*>.*?\n\n|</untrusted_tool_result>\s*$", re.S)
_MEDIA_RE = re.compile(r"MEDIA:\S+")
_LOCK = threading.Lock()


def _clip(text: Any, n: int) -> str:
    s = re.sub(r"\s+", " ", str(text if text is not None else "")).strip()
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def summarize_args(args: Any, n: int = ARGS_CHARS) -> str:
    """``url=…, command=…``: the arguments that say what the call is about, first."""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            return _clip(args, n)
    if not isinstance(args, dict):
        return _clip(args, n)
    keys = [k for k in _ARG_KEYS if k in args] + [k for k in args if k not in _ARG_KEYS]
    parts = []
    for k in keys:
        v = args[k]
        if v in (None, "", [], {}):
            continue
        parts.append(f"{k}={v if isinstance(v, (str, int, float, bool)) else json.dumps(v, ensure_ascii=False)}")
    return _clip(", ".join(parts), n)


def summarize_result(result: Any, n: int = RESULT_CHARS) -> str:
    if isinstance(result, list):           # multimodal blocks
        result = " ".join(str(b.get("text") or "") if isinstance(b, dict) else "" for b in result) or "(image)"
    s = str(result if result is not None else "")
    s = _UNTRUSTED_RE.sub("", s).strip()
    if s.lstrip().startswith("{"):
        try:                                # tool JSON: prefer its error / output / result field
            d = json.loads(s)
            if isinstance(d, dict):
                for k in ("error", "output", "result", "message", "content", "text", "status"):
                    if d.get(k) not in (None, ""):
                        s = f"{k}: {d[k]}" if k == "error" else str(d[k])
                        break
        except Exception:
            pass
    s = _MEDIA_RE.sub("[screenshot]", s)
    return _clip(s, n)


def _state(agent) -> Dict[str, Any]:
    st = getattr(agent, "_live_task_state", None)
    if st is None:
        with _LOCK:
            st = getattr(agent, "_live_task_state", None)
            if st is None:
                st = {"started_at": 0.0, "request": "", "messages": None, "turn_idx": 0,
                      "steps": deque(maxlen=MAX_STEPS), "running": {}}
                try:
                    agent._live_task_state = st
                except Exception:
                    pass
    return st


def note_turn_start(agent, messages: Optional[list], user_message: Any, turn_idx: Optional[int] = None) -> None:
    try:
        st = _state(agent)
        st.update(started_at=time.time(), request=str(user_message or ""), messages=messages,
                  turn_idx=int(turn_idx if turn_idx is not None else max(0, len(messages or []) - 1)),
                  steps=deque(maxlen=MAX_STEPS), running={})
    except Exception:
        pass


def note_tool_start(agent, messages: Optional[list], call_id: Any, name: str, args: Any) -> None:
    try:
        st = _state(agent)
        if messages is not None:
            st["messages"] = messages
        st["running"][str(call_id or name)] = {"name": str(name), "args": summarize_args(args),
                                                "started_at": time.time()}
    except Exception:
        pass


def note_tool_end(agent, call_id: Any, name: str, args: Any, result: Any, duration: Optional[float] = None,
                  error: bool = False) -> None:
    try:
        st = _state(agent)
        started = st["running"].pop(str(call_id or name), None)
        if duration is None and started:
            duration = time.time() - started["started_at"]
        res = summarize_result(result)
        st["steps"].append({"name": str(name), "args": started["args"] if started else summarize_args(args),
                            "result": res, "duration_s": round(float(duration or 0.0), 1),
                            "error": bool(error) or res.lower().startswith(("error", "[tool execution cancelled"))})
    except Exception:
        pass


def request_span(text: str) -> str:
    """The audio span of a one-agent voice message, else ""."""
    m = _SPAN_RE.search(text or "")
    return m.group(1).strip() if m else ""


def _text_of(content: Any) -> str:
    if isinstance(content, list):
        return " ".join(str(b.get("text") or "") for b in content if isinstance(b, dict))
    return str(content or "")


def snapshot(agent, now: Optional[float] = None) -> Dict[str, Any]:
    """A copy of what the agent's running turn is doing.  Safe from any thread; changes nothing."""
    now = time.time() if now is None else now
    st = getattr(agent, "_live_task_state", None) or {}
    started = float(st.get("started_at") or 0.0)
    request = str(st.get("request") or "")
    span = request_span(request)
    msgs = st.get("messages")
    if msgs is None:
        msgs = getattr(agent, "_session_messages", None) or []
    try:
        msgs = list(msgs)
    except Exception:
        msgs = []
    idx = min(int(st.get("turn_idx") or 0), len(msgs))
    latest_text, first_text = "", ""
    for m in msgs[idx:]:
        if isinstance(m, dict) and m.get("role") == "assistant":
            t = _clip(_text_of(m.get("content")), 300)
            if t:
                latest_text = t
                first_text = first_text or t
    history = []
    for m in msgs[:idx]:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            continue
        t = _text_of(m.get("content"))
        if m.get("role") == "user" and request_span(t):
            t = "(a voice message)"
        t = _clip(t, 240)
        if t:
            history.append({"role": m["role"], "text": t})
    running = [{"name": r["name"], "args": r["args"], "for_s": round(now - r["started_at"], 1)}
               for r in list((st.get("running") or {}).values())]
    try:
        act = agent.get_activity_summary() if hasattr(agent, "get_activity_summary") else {}
    except Exception:
        act = {}
    return {
        "known": bool(started),
        "elapsed_s": round(now - started, 1) if started else None,
        "request_text": "" if span else _clip(request, 300),
        "request_span": span,
        "agent_first_text": first_text,
        "latest_text": latest_text,
        "steps": list(st.get("steps") or [])[-5:],
        "running": running,
        "activity": str((act or {}).get("last_activity_desc") or ""),
        "seconds_since_activity": (act or {}).get("seconds_since_activity"),
        "api_calls": (act or {}).get("api_call_count"),
        "history": history[-6:],
    }


def fmt_secs(s: Any) -> str:
    try:
        s = int(round(float(s)))
    except Exception:
        return "?"
    if s < 60:
        return f"{s} s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m} min {s} s" if s else f"{m} min"
    h, m = divmod(m, 60)
    return f"{h} h {m} min"


def format_task_state(snap: Dict[str, Any]) -> str:
    """The live task state as lines of plain facts (the request's audio span is not included here)."""
    if not snap.get("known"):
        return "LIVE TASK STATE: a task is running but no details are recorded yet."
    lines = [f"LIVE TASK STATE (real data, {fmt_secs(snap.get('elapsed_s'))} since the task started):"]
    if snap.get("request_text"):
        lines.append(f"- Request: {snap['request_text']}")
    elif snap.get("request_span"):
        lines.append("- Request: a voice message (its audio is given below as [Task request audio]).")
    if snap.get("agent_first_text"):
        lines.append(f"- What the agent said it would do: {snap['agent_first_text']}")
    steps = snap.get("steps") or []
    if steps:
        lines.append(f"- Last {len(steps)} finished step(s), oldest first:")
        for i, s in enumerate(steps, 1):
            lines.append(f"  {i}. {s['name']}({s['args']}) took {fmt_secs(s['duration_s'])} -> "
                         f"{'ERROR ' if s.get('error') else ''}{s['result'] or '(no output)'}")
    else:
        lines.append("- No step has finished yet.")
    running = snap.get("running") or []
    if running:
        for r in running:
            lines.append(f"- RUNNING NOW: {r['name']}({r['args']}), running for {fmt_secs(r['for_s'])}.")
    else:
        since = snap.get("seconds_since_activity")
        lines.append("- RUNNING NOW: no tool; the agent is deciding its next step"
                     + (f" ({fmt_secs(since)} since its last activity: {snap.get('activity')})"
                        if since is not None and snap.get("activity") else "") + ".")
    if snap.get("latest_text"):
        lines.append(f"- Latest thing the agent wrote: {snap['latest_text']}")
    return "\n".join(lines)
