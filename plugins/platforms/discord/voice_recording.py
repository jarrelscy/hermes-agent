"""Recording mode for the one-agent voice call: collect labelled speech for the speech adapter.

"start recording session" turns the call into a recorder for the audio-programme script
(``~/.hermes/skills/audio-programme/recording_script.md``; lines ``A1. <text>`` .. ``D5. <prompt>``). Each spoken
turn is then saved as an attempt for the current line and never reaches the agent: a row in
``<dir>/manifest.jsonl`` with the voice gateway's wav of the turn (``audio_path``) and the line's text as its label
(``free:<id>`` for the free-speech block D). Hermes says just the next line id.

Spoken commands, recognised from the audio adapter's rough greedy text (``hint``) as a whole turn only, so a
script line that merely contains such words is saved, not obeyed:
  repeat / again              re-record the line just saved (its attempt is marked superseded)
  skip / next                 move on without saving (on a free-speech line: the line is finished)
  pause, resume / continue    stop and start saving (while paused nothing is saved or sent on)
  go to line B1               jump
  stop recording session / end recording
                              leave recording mode; Hermes says how many lines were saved
Free-speech lines (block D) keep every turn as a numbered ``part`` until "next", as a long answer is split
into several turns by turn detection.

``<dir>/progress.json`` keeps the next line, so blocks can be split across days. The audio stays where the
voice gateway wrote it (logs/turns, files 600); nothing is copied anywhere.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

DEFAULT_SCRIPT = "~/.hermes/skills/audio-programme/recording_script.md"
DEFAULT_DIR = "/data/Jarrel/audio-key/out/recordings"
FREE_BLOCKS = ("D",)
# A client event the voice gateway consumes (never forwarded to the realtime server): how to tag the turns it
# logs from now on in logs/turns/manifest.jsonl ("recording", "test", or "" for the usual tag).
TURN_SOURCE_EVENT = "x-hermes.turn_source"

_LINE_RE = re.compile(r"^\s*([A-Z])(\d{1,3})\.\s+(\S.*?)\s*$")


def parse_script(path) -> List[Tuple[str, str]]:
    """[(line id, text)] in script order."""
    out: List[Tuple[str, str]] = []
    for ln in Path(os.path.expanduser(str(path))).read_text(encoding="utf-8").splitlines():
        m = _LINE_RE.match(ln)
        if m:
            out.append((f"{m.group(1)}{int(m.group(2))}", m.group(3)))
    return out


def _norm(hint: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w' ]+", " ", str(hint or "").lower())).strip()


_PRE = r"^(?:(?:hey|ok|okay|please|hermes|so|right|um|uh|let's|lets|now)\s+)*"
_POST = r"(?:\s+(?:please|now|then|thanks|thank you))*$"
_START_RE = re.compile(_PRE + r"(?:start|begin|enter|open)\s+(?:a\s+|the\s+)?recordings?\s+(?:sessions?|modes?)" + _POST)
# The adapter's rough text misses a sound now and then ("start recording sessions", "stat recording session"):
# a near match of the whole turn counts for the two phrases that switch the mode.
_START_PHRASES = ("start recording session", "start recording mode", "begin recording session")
_STOP_PHRASES = ("stop recording session", "end recording session", "end recording", "stop recording")


def _near(h: str, phrases, cutoff: float = 0.9) -> bool:
    import difflib
    return bool(difflib.get_close_matches(h, phrases, n=1, cutoff=cutoff))
_CMDS = [
    # "and recording" / "stop recordings": how the adapter's rough text often comes out
    ("stop", re.compile(_PRE + r"(?:(?:stop|end|and|finish|exit|leave|quit)\s+(?:the\s+)?recordings?"
                        r"(?:\s+(?:sessions?|modes?))?|(?:stop|end|finish)\s+(?:the\s+)?(?:recording\s+)?sessions?)"
                        + _POST)),
    ("repeat", re.compile(_PRE + r"(?:repeat|again|redo|re do|one more time|(?:do it|try|let me try|try that) again)"
                          r"(?:\s+(?:that|it|this|the line|line|this line|please))*" + _POST)),
    ("skip", re.compile(_PRE + r"(?:skip|next)(?:\s+(?:it|that|this|one|lines?|the line|this line))*" + _POST)),
    ("pause", re.compile(_PRE + r"(?:pause|take a break)(?:\s+(?:the\s+)?(?:recording|session|recording session))?"
                         + _POST)),
    ("resume", re.compile(_PRE + r"(?:resume|continue|carry on|unpause|keep going)"
                          r"(?:\s+(?:the\s+)?(?:recording|session|recording session))?" + _POST)),
]
_GOTO_RE = re.compile(_PRE + r"(?:(?:go|jump|skip|move|back)\s+(?:back\s+)?to\s+(?:(?:line|lines|l|lie|lane)\s+)?|line\s+)(.+?)"
                      + _POST)
_LETTERS = {"a": "A", "ay": "A", "eh": "A", "b": "B", "be": "B", "bee": "B", "beat": "B", "bea": "B", "c": "C",
            "see": "C", "sea": "C", "si": "C", "cee": "C", "d": "D", "dee": "D", "de": "D", "dean": "D"}
_UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                     "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_UNITS.update({"to": 2, "too": 2, "for": 4, "won": 1, "ate": 8})
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50}


def _number(tokens: List[str]) -> Optional[int]:
    if not tokens:
        return None
    if len(tokens) == 1 and tokens[0].isdigit():
        return int(tokens[0])
    if all(t.isdigit() for t in tokens):                    # "2 1" from a spelled-out read
        return int("".join(tokens))
    words = []
    for t in tokens:
        words.extend(re.findall(r"twenty|thirty|forty|fourty|fifty|[a-z]+|\d+", t))
    total, i = 0, 0
    if words and words[0] in _TENS:
        total, i = _TENS[words[0]], 1
    if i < len(words):
        w = words[i]
        if w.isdigit():
            total += int(w)
        elif w in _UNITS:
            total += _UNITS[w]
        else:
            return None
        i += 1
    if i != len(words) or (total == 0 and not words):
        return None
    return total or None


def parse_line_id(text: str) -> Optional[str]:
    """"b1" / "b one" / "bee twenty one" / "c 3" -> "B1", "B21", "C3"; else None."""
    tokens = _norm(text).replace("-", " ").split()
    if not tokens:
        return None
    m = re.fullmatch(r"([a-d])(\d{1,3})", tokens[0])
    if m and len(tokens) == 1:
        return f"{m.group(1).upper()}{int(m.group(2))}"
    letter = _LETTERS.get(tokens[0])
    if letter is None:
        return None
    n = _number(tokens[1:])
    return f"{letter}{n}" if n else None


def is_start_command(hint: str) -> bool:
    h = _norm(hint)
    return bool(_START_RE.match(h)) or _near(h, _START_PHRASES)


def recording_command(hint: str) -> Optional[Tuple[str, Optional[str]]]:
    """(command, line id or None) when the whole turn is a recording command, else None."""
    h = _norm(hint)
    if not h:
        return None
    for name, rx in _CMDS:
        if rx.match(h):
            return name, None
    if _near(h, _STOP_PHRASES):
        return "stop", None
    m = _GOTO_RE.match(h)
    if m:
        lid = parse_line_id(m.group(1))
        if lid:
            return "goto", lid
    return None


def _write_private(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


class VoiceRecorder:
    """The recording-mode state of one voice call. ``handle(turn)`` returns None when the turn is not part of
    recording mode (it goes on as usual), else what to say ("" for nothing)."""

    def __init__(self, script_path: str = DEFAULT_SCRIPT, out_dir: str = DEFAULT_DIR) -> None:
        self.script_path = os.path.expanduser(str(script_path or DEFAULT_SCRIPT))
        self.dir = Path(os.path.expanduser(str(out_dir or DEFAULT_DIR)))
        self.active = False
        self.paused = False
        self.lines: List[Tuple[str, str]] = []
        self.idx = 0
        self.session_id = ""
        self.last: Optional[Dict[str, Any]] = None     # {"idx", "ids"}: the line saved last, for "repeat"
        self.saved_lines: Dict[str, int] = {}          # this session: line id -> live attempts

    # ── files ──
    @property
    def manifest(self) -> Path:
        return self.dir / "manifest.jsonl"

    @property
    def progress_file(self) -> Path:
        return self.dir / "progress.json"

    def _ensure_dir(self) -> None:
        self.dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.dir, 0o700)

    def _append(self, row: Dict[str, Any]) -> None:
        self._ensure_dir()
        fd = os.open(self.manifest, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _supersede(self, ids: List[str]) -> None:
        if not ids or not self.manifest.exists():
            return
        out = []
        for ln in self.manifest.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(ln)
            except ValueError:
                out.append(ln)
                continue
            if row.get("id") in ids:
                row["superseded"] = True
            out.append(json.dumps(row, ensure_ascii=False))
        _write_private(self.manifest, "\n".join(out) + ("\n" if out else ""))

    def _save_progress(self) -> None:
        self._ensure_dir()
        nxt = self.lines[self.idx][0] if self.idx < len(self.lines) else None
        _write_private(self.progress_file, json.dumps(
            {"next": nxt, "updated": time.strftime("%Y-%m-%dT%H:%M:%S"), "session": self.session_id}) + "\n")

    def _load_progress(self) -> Optional[str]:
        try:
            return json.loads(self.progress_file.read_text(encoding="utf-8")).get("next")
        except (OSError, ValueError, AttributeError):
            return None

    # ── state ──
    @property
    def current(self) -> str:
        return self.lines[self.idx][0] if self.idx < len(self.lines) else ""

    def _index(self, lid: str) -> Optional[int]:
        return next((i for i, (x, _) in enumerate(self.lines) if x == lid), None)

    def _count(self) -> str:
        n = sum(1 for v in self.saved_lines.values() if v > 0)
        return f"{n} line{'' if n == 1 else 's'} saved."

    def start(self) -> str:
        self.lines = parse_script(self.script_path)
        if not self.lines:
            return "The recording script has no lines."
        self._ensure_dir()
        nxt = self._load_progress()
        self.idx = self._index(nxt) if nxt else 0
        self.idx = self.idx or 0
        self.active, self.paused, self.last, self.saved_lines = True, False, None, {}
        self.session_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self._save_progress()
        logger.info("recording mode: session %s starts at %s", self.session_id, self.current)
        return f"Recording. Line {self.current}."

    def stop(self, prefix: str = "Stopped recording.") -> str:
        self._save_progress()
        self.active, self.paused, self.last = False, False, None
        msg = f"{prefix} {self._count()}"
        logger.info("recording mode: session %s ends: %s", self.session_id, msg)
        return msg

    def _advance(self) -> str:
        self.idx += 1
        if self.idx >= len(self.lines):
            return self.stop("That was the last line.")
        self._save_progress()
        return self.current

    def _save(self, args: Dict[str, Any], source: str) -> str:
        lid, text = self.lines[self.idx]
        free = lid[0] in FREE_BLOCKS
        hint = str(args.get("hint") or "")
        if self.last is None or self.last["idx"] != self.idx:
            self.last = {"idx": self.idx, "ids": []}
        row: Dict[str, Any] = {
            "id": uuid.uuid4().hex[:12], "line": lid, "text": f"free:{lid}" if free else text,
            "audio_path": args.get("audio_path"), "turn": args.get("turn"), "seconds": args.get("seconds"),
            "hint": hint, "t": time.strftime("%Y-%m-%dT%H:%M:%S"), "superseded": False,
            "session": self.session_id, "source": source}
        if free:
            row["part"] = len(self.last["ids"]) + 1
        else:
            row["suspect_short"] = len(_norm(hint).split()) < 0.6 * len(_norm(text).split())
        if not row["audio_path"]:
            logger.warning("recording mode: no audio path for line %s (voice gateway too old?)", lid)
        self._append(row)
        self.last["ids"].append(row["id"])
        self.saved_lines[lid] = self.saved_lines.get(lid, 0) + 1
        logger.info("recording mode: saved %s (%s s, %s)", lid, args.get("seconds"), source)
        return "" if free else self._advance()

    def handle(self, args: Dict[str, Any], source: str = "user") -> Optional[str]:
        hint = str(args.get("hint") or "")
        if not self.active:
            return self.start() if is_start_command(hint) else None
        cmd = recording_command(hint)
        name, lid = cmd if cmd else (None, None)
        if name == "stop":
            return self.stop()
        if self.paused and name not in ("resume", "goto"):
            logger.info("recording mode: paused, turn dropped")
            return ""
        if name == "resume":
            self.paused = False
            return self.current
        if name == "pause":
            self.paused = True
            return "Paused."
        if name == "goto":
            i = self._index(lid)
            if i is None:
                return f"There is no line {lid}. Still on {self.current}."
            self.idx, self.paused, self.last = i, False, None
            self._save_progress()
            return self.current
        if name == "repeat":
            if self.last is not None:
                self._supersede(self.last["ids"])
                lid0 = self.lines[self.last["idx"]][0]
                self.saved_lines[lid0] = max(0, self.saved_lines.get(lid0, 0) - len(self.last["ids"]))
                self.idx, self.last["ids"] = self.last["idx"], []
                self._save_progress()
            return self.current
        if name == "skip":
            self.last = None
            return self._advance()
        lid, text = self.lines[self.idx]
        if lid[0] not in FREE_BLOCKS and len(_norm(hint).split()) <= 2 and len(_norm(text).split()) >= 4:
            # one or two words for a whole script line: a misheard command ("repeat" came out as "heat"), not a read
            logger.info("recording mode: %r is too short for %s; not saved", hint, lid)
            return f"Not saved. {lid}."
        return self._save(args, source)
