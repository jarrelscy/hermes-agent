"""Quick replies while busy (one-agent voice, ``voice.realtime.busy_replies``).

When the user speaks while the session's agent is running a task, one direct model call hears the new audio and
answers at once from the LIVE TASK STATE (``agent.live_task_state``), instead of a bare "Got it." while the
message waits for the running tool.  It returns ``{say, action, steer_text}``: ``none`` (answered here: a status
question, the time, chit-chat), ``steer`` (a change to the task: passed into the running turn) or ``stop``.

The failure this guards against: replies like "I'm checking with the sub agent" that never say what the task is
doing.  ``reply_problem`` rejects a vague or fact-free answer to a status question; the caller retries once with
``stricter=True`` and then speaks ``fallback_say`` (built from the task state) instead.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from agent.live_task_state import fmt_secs, format_task_state

MAX_TOKENS = 160
ACTIONS = ("none", "steer", "stop")

SYSTEM_PROMPT = (
    "You are Hermes, a voice assistant. Your main agent is busy running a task for the user right now, and you "
    "answer the user INSTANTLY in its place. The user's latest words are the audio span after \"[Audio from the "
    "user, just now]\" (speech embeddings: the actual recording; answer from what is said in it). You are given the "
    "LIVE TASK STATE: real, current data about what the task is doing. You and the task are the same Hermes, so "
    "speak as \"I\".\n"
    "Reply with ONLY one JSON object, no other text: "
    "{\"say\": \"...\", \"action\": \"none\" | \"steer\" | \"stop\", \"steer_text\": \"...\"}\n"
    "Rules:\n"
    "1. say: one or two short spoken sentences, plain words, no markdown, no lists, no links.\n"
    "2. Status questions (what are you doing, what are you waiting for, where are you up to, how long, is it done, "
    "what happened): answer from the LIVE TASK STATE with concrete facts: the step or tool running now and its "
    "target (the site, command, app or file), how long it has been running, and the latest result or what it is "
    "waiting for. You already have these facts: NEVER say you are checking, looking into it, asking an agent or "
    "sub agent, or that you will find out or get back to them. If the state has little detail, say exactly what "
    "it does show. action: none.\n"
    "3. Anything else you can answer yourself (the time, a general question, small talk, thanks): answer it "
    "directly. action: none.\n"
    "4. action steer ONLY when the user changes, corrects or adds to the running task. say: a short confirmation "
    "of the change (e.g. \"Okay, I'll use JavaScript instead.\"). steer_text: the change, in the user's own words.\n"
    "5. action stop when the user asks to stop, cancel, abort or forget the task. say: e.g. \"Okay, stopping.\"\n"
    "Say tool names as plain words (the terminal, the browser, your PC). Round times (\"about two minutes\")."
)

STRICT_NOTE = (
    "STRICT: your previous answer was rejected because it was vague or gave no facts. Answer again. If the user "
    "asked about the task, state concrete facts from the LIVE TASK STATE: the tool or step running now, its "
    "target, how long, and the latest result. Do not say checking, looking into, asking or let me see."
)

_VAGUE_RE = re.compile(
    r"\b(?:check(?:ing)?(?: in)? (?:with|on)|i'?m checking|let me (?:see|check|find|look)|look(?:ing)? into|"
    r"ask(?:ing)? (?:the |my )?(?:sub ?-?agent|agent|task|worker)|sub ?-?agent|one moment|hold on|"
    r"i'?ll (?:find out|get back|let you know|check)|working on it|bear with me|just a (?:sec|moment|minute))\b", re.I)
_STATUS_RE = re.compile(
    r"\b(?:what (?:are|r) (?:you|u) (?:doing|up to|working on|waiting)|waiting (?:for|on)|how long|"
    r"where (?:are|r) (?:you|u)|status|progress|are you (?:done|finished|still|stuck)|how'?s it going|"
    r"how is it going|what(?:'s| is) (?:happening|going on|taking|the hold ?up)|what step|what happened|"
    r"what are you on|up to)\b", re.I)
_TIME_RE = re.compile(
    r"\b(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty|forty|fifty|sixty|"
    r"a few|several|half an?|a couple of)\s*(?:s|sec|secs|seconds?|min|mins|minutes?|hours?)\b", re.I)
_STOP_WORDS = {"https", "http", "www", "com", "true", "false", "none", "null", "with", "from", "that", "this",
               "your", "the", "and", "for", "into", "tool", "tools", "action", "command", "python", "python3",
               "output", "result", "success", "error", "session", "prompt"}


_HINT_STOP = {"what", "when", "where", "please", "could", "would", "tell", "open", "make", "change", "about", "there",
              "then", "them", "they", "have", "some", "just", "like", "want", "need", "also", "into", "onto"}


def build_messages(snap: Dict[str, Any], span: str, now_text: str, stricter: bool = False) -> List[Dict[str, str]]:
    """System prompt (static: cached) + one user message: history, time, task state, then the new audio last."""
    parts = []
    hist = snap.get("history") or []
    if hist:
        parts.append("[Recent conversation, before the task]\n" + "\n".join(
            f"{'User' if h['role'] == 'user' else 'Hermes'}: {h['text']}" for h in hist))
    parts.append(f"[Time now] {now_text}")
    parts.append(format_task_state(snap))
    if snap.get("request_span"):
        parts.append(f"[Task request audio] {snap['request_span']}")
    if stricter:
        parts.append(STRICT_NOTE)
    parts.append(f"[Audio from the user, just now] {span}")
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "\n\n".join(parts)}]


def parse_reply(text: Any) -> Optional[Dict[str, str]]:
    """``{say, action, steer_text}`` from the model's text (a JSON object, possibly fenced), else None."""
    s = str(text or "")
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    if not isinstance(d, dict):
        return None
    action = str(d.get("action") or "none").strip().lower()
    return {"say": str(d.get("say") or "").strip(), "action": action if action in ACTIONS else "none",
            "steer_text": str(d.get("steer_text") or "").strip()}


def _fact_words(snap: Dict[str, Any]) -> set:
    words = set()
    tools = list(snap.get("running") or []) + list(snap.get("steps") or [])[-3:]
    for t in tools:
        name = str(t.get("name") or "").lower()
        words.add(name)
        words.update(p for p in re.split(r"[_\W]+", name) if len(p) >= 4 and p not in _STOP_WORDS)
        for w in re.findall(r"[a-z][a-z0-9]{3,}", str(t.get("args") or "").lower()):
            if w not in _STOP_WORDS:
                words.add(w)
        for w in re.findall(r"[a-z][a-z0-9]{5,}", str(t.get("result") or "").lower()):
            if w not in _STOP_WORDS:
                words.add(w)
    for w in re.findall(r"[a-z][a-z0-9]{3,}", str(snap.get("request_hint") or "").lower()):
        if w not in _STOP_WORDS and w not in _HINT_STOP:
            words.add(w)
    for w in re.findall(r"[a-z][a-z0-9]{5,}", str(snap.get("latest_text") or "").lower()):
        if w not in _STOP_WORDS:
            words.add(w)
    return words


_NOT_STARTED_RE = re.compile(
    r"\b(?:nothing|no (?:step|tool)s?|not)\b[^.]*\b(?:yet|started)\b|\b(?:deciding|planning|working out|thinking about)\b"
    r"[^.]*\b(?:next|first) step\b", re.I)


def has_fact(say: str, snap: Dict[str, Any]) -> bool:
    """Does ``say`` name something concrete from the task state (a tool, its target, a result, a duration)?"""
    low = (say or "").lower()
    if snap.get("known") and _TIME_RE.search(low):
        return True
    if snap.get("known") and not snap.get("steps") and not snap.get("running") and _NOT_STARTED_RE.search(low):
        return True                         # "nothing has run yet": true, and all there is to say
    toks = set(re.findall(r"[a-z][a-z0-9_]{3,}", low))
    facts = _fact_words(snap)
    return bool(toks & facts) or any(f in low for f in facts if "." in f or "_" in f)


def is_status_question(hint: str) -> bool:
    return bool(_STATUS_RE.search(hint or ""))


def reply_problem(reply: Optional[Dict[str, str]], snap: Dict[str, Any], hint: str = "") -> Optional[str]:
    """Why a quick reply must not be spoken as it is, else None."""
    if not reply:
        return "no JSON reply"
    say = reply.get("say") or ""
    if not say.strip():
        return "empty say"
    if reply.get("action") != "none":
        return None
    fact = has_fact(say, snap)
    if _VAGUE_RE.search(say) and not fact:
        return "vague (checking/asking) with no task facts"
    if is_status_question(hint) and not fact:
        return "status question answered with no task facts"
    return None


def _spoken_call(t: Dict[str, Any]) -> str:
    args = re.sub(r"\b[a-z_]+=", "", str(t.get("args") or "")).strip(" ,")
    args = args if len(args) <= 90 else args[:89].rstrip() + "…"
    return f"{t.get('name')}" + (f" {args}" if args else "")


def fallback_say(snap: Dict[str, Any]) -> str:
    """A factual status line from the task state (used when the model cannot give one)."""
    if not snap.get("known"):
        return "I'm still working on your task."
    running = snap.get("running") or []
    steps = snap.get("steps") or []
    if running:
        r = running[0]
        head = f"I'm still on {_spoken_call(r)}, {fmt_secs(r.get('for_s'))} in"
    else:
        head = f"I'm working out the next step, {fmt_secs(snap.get('elapsed_s'))} into the task"
    if steps:
        s = steps[-1]
        res = str(s.get("result") or "")
        res = res if len(res) <= 80 else res[:79].rstrip() + "…"
        return f"{head}. Last step: {s.get('name')}" + (f", {res}" if res else "") + "."
    if snap.get("latest_text"):
        return f"{head}. {snap['latest_text'][:120]}"
    return head + "."
