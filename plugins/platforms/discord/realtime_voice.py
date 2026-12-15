"""Discord voice as a client of an OpenAI Realtime (GA protocol) server.

``voice.mode: realtime`` hands the whole spoken conversation to a full-duplex
Realtime server (Fish's ``fish_duplex``: turn detection, an agent model that
hears the audio itself, and streaming speech).  The server owns the timing of
the conversation; Hermes only

  * streams the channel's audio to it, continuously (the server's clock is the
    audio it has received, so silence is sent too),
  * plays what it sends back, and drops what is still queued the moment the
    server says the user has taken the floor (``speech_started``),
  * runs the function calls it makes, and
  * runs long jobs (computer use) as background tasks whose progress and
    results go back into the conversation as notes.

Nothing here talks to Discord directly: the adapter wires a
``StreamingAudioSource`` into the voice client, feeds decoded frames into
``RealtimeVoiceSession.push_user_audio`` and gives the session a task manager.
That keeps the module testable against a mock server without Discord.

Audio on the Discord side is 48 kHz stereo s16le in 20 ms frames.  On the wire
it is mono PCM16 at ``sample_rate`` (48 kHz by default, which fish_duplex
accepts and resamples with FFmpeg the way its model was trained; 24 kHz for a
strict OpenAI server), resampled here when the two differ.

Configuration (``~/.hermes/config.yaml``; read on every voice join)::

    voice:
      mode: realtime                      # unset / anything else: the Whisper + TTS pipeline
      realtime_url: ws://127.0.0.1:8795/v1/realtime
      realtime:                           # all optional; see RealtimeVoiceConfig for the rest
        sample_rate: 48000                # 24000 for a server that only takes 24 kHz
        instructions_file: ~/.hermes/voice_instructions.txt
        progress_interval_s: 30           # silent progress notes per task, at most this often
        progress_speak_interval_s: 90     # spoken progress, at most this often (0 = only results)
        mirror_to_text: true              # task start / result in the linked text channel
        task_toolsets: [hermes-discord]   # default: the Discord platform toolsets (+ computer_use)
"""

from __future__ import annotations

import asyncio
import base64
import collections
import json
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

try:  # discord.py's VoiceClient.play() isinstance-checks for AudioSource
    from discord import AudioSource as _AudioSourceBase
except ImportError:  # pragma: no cover - discord.py absent
    _AudioSourceBase = object
if not isinstance(_AudioSourceBase, type):  # a mocked discord module (tests)
    _AudioSourceBase = object


def _np():
    import numpy as np  # noqa: PLC0415 - optional "voice" extra, imported lazily like voice_mixer
    return np


DISCORD_RATE = 48000
DISCORD_CHANNELS = 2
FRAME_SAMPLES = 960                                   # 20 ms at 48 kHz
FRAME_BYTES = FRAME_SAMPLES * DISCORD_CHANNELS * 2    # 3840
SILENCE_FRAME = b"\x00" * FRAME_BYTES

DEFAULT_URL = "ws://127.0.0.1:8795/v1/realtime"
NOTE_PREFIX = "[Task update]"

DEFAULT_INSTRUCTIONS = (
    "You are Hermes, a voice assistant talking with the user in a Discord voice channel. "
    "Keep your replies short and conversational; this is speech, so no lists, markdown or emoji.\n"
    "You cannot see or operate the computer yourself. For anything that needs the computer or the "
    "internet (using apps or websites, reading or writing files, checking something on screen, "
    "smart-home control, looking things up), call computer_task with a complete, self-contained "
    "instruction. It returns at once and runs in the background, often for minutes: say briefly that "
    "you are on it and keep talking with the user meanwhile. Do not wait for it or call it again for "
    "the same job.\n"
    f"Messages that start with {NOTE_PREFIX} come from the background tasks, not from the user. When "
    "one says a task has finished, tell the user the outcome in a sentence or two. Use task_status, "
    "list_tasks and cancel_task when the user asks about or wants to stop a task."
)

TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "name": "computer_task",
        "description": (
            "Start a background task that Hermes carries out on the computer (apps, browser, files, "
            "smart home, web search; it can see the screen). Returns immediately with a task id; "
            "progress and the result arrive later as [Task update] messages."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "instruction": {
                    "type": "string",
                    "description": "What to do, complete and self-contained (the task does not hear this conversation).",
                },
            },
            "required": ["instruction"],
        },
    },
    {
        "type": "function",
        "name": "task_status",
        "description": "The state, latest progress and result of a background task (the most recent one if no id is given).",
        "parameters": {
            "type": "object",
            "properties": {"task_id": {"type": "string", "description": "The task id, e.g. t1."}},
        },
    },
    {
        "type": "function",
        "name": "cancel_task",
        "description": "Stop a running background task.",
        "parameters": {
            "type": "object",
            "properties": {"task_id": {"type": "string", "description": "The task id, e.g. t1."}},
            "required": ["task_id"],
        },
    },
    {
        "type": "function",
        "name": "list_tasks",
        "description": "All background tasks of this call with their state.",
        "parameters": {"type": "object", "properties": {}},
    },
]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class RealtimeVoiceConfig:
    url: str = DEFAULT_URL
    sample_rate: int = 48000            # wire rate; fish_duplex takes 8000..48000, OpenAI only 24000
    chunk_ms: int = 40                  # audio per input_audio_buffer.append
    jitter_ms: int = 60                 # per-speaker buffer before their audio is used
    instructions: str = DEFAULT_INSTRUCTIONS
    voice: Optional[str] = None
    api_key_env: str = ""               # env var holding a bearer token, if the server wants one
    note_role: str = "user"             # role of injected task notes ("user" or "system")
    progress_interval_s: float = 30.0   # silent progress notes, at most this often per task
    progress_speak_interval_s: float = 90.0  # spoken progress, at most this often per task (0 = never)
    result_max_chars: int = 1500
    mirror_to_text: bool = True         # task start / result lines in the linked text channel
    mirror_transcripts: bool = False    # the agent's spoken sentences too
    max_tasks: int = 3                  # running at once
    task_timeout_s: float = 1800.0
    reconnect_min_s: float = 1.0
    reconnect_max_s: float = 30.0
    output_gain: float = 1.0

    @classmethod
    def from_voice_config(cls, voice_cfg: Optional[dict]) -> "RealtimeVoiceConfig":
        """Build from the ``voice:`` block: ``voice.realtime_url`` plus optional ``voice.realtime: {...}``."""
        voice_cfg = voice_cfg or {}
        sub = voice_cfg.get("realtime") or {}
        if not isinstance(sub, dict):
            sub = {}
        cfg = cls()
        for name in cls.__dataclass_fields__:
            if name in sub and sub[name] is not None:
                default = getattr(cfg, name)
                value = sub[name]
                try:
                    if isinstance(default, bool):
                        value = value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes", "on")
                    elif isinstance(default, int):
                        value = int(value)
                    elif isinstance(default, float):
                        value = float(value)
                except (TypeError, ValueError):
                    logger.warning("voice.realtime.%s: bad value %r, keeping %r", name, value, default)
                    continue
                setattr(cfg, name, value)
        url = voice_cfg.get("realtime_url")
        if url:
            cfg.url = str(url)
        path = sub.get("instructions_file")
        if path:
            try:
                with open(os.path.expanduser(str(path)), encoding="utf-8") as fh:
                    cfg.instructions = fh.read().strip() or cfg.instructions
            except OSError as exc:
                logger.warning("voice.realtime.instructions_file %s: %s", path, exc)
        if DISCORD_RATE % cfg.sample_rate:
            logger.warning("voice.realtime.sample_rate %d does not divide 48000; using 24000", cfg.sample_rate)
            cfg.sample_rate = 24000
        cfg.chunk_ms = max(10, min(200, cfg.chunk_ms))
        return cfg


def realtime_mode_enabled(voice_cfg: Optional[dict]) -> bool:
    return str((voice_cfg or {}).get("mode") or "").strip().lower() == "realtime"


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------

def stereo_to_mono(pcm: bytes):
    """48 kHz stereo s16le bytes -> mono int16 array."""
    np = _np()
    a = np.frombuffer(pcm[: len(pcm) // 4 * 4], dtype="<i2").reshape(-1, 2).astype(np.int32)
    return ((a[:, 0] + a[:, 1]) // 2).astype(np.int16)


def mono_to_stereo(mono) -> bytes:
    np = _np()
    m = np.asarray(mono, dtype=np.int16)
    return np.repeat(m[:, None], 2, axis=1).astype("<i2").tobytes()


class Resampler:
    """Stateful integer-ratio resampler (48 kHz <-> 48 kHz / k) with a windowed-sinc low-pass.

    The filter's history is kept between chunks so the edges of the small
    network chunks leave no clicks.
    """

    def __init__(self, src: int, dst: int, taps_per_phase: int = 24) -> None:
        np = _np()
        self.src, self.dst = src, dst
        self.down = self.up = 1
        if src == dst:
            self.h = None
            return
        if src % dst == 0:
            self.down = src // dst
        elif dst % src == 0:
            self.up = dst // src
        else:
            raise ValueError(f"no integer ratio between {src} and {dst}")
        k = max(self.down, self.up)
        n = taps_per_phase * k | 1
        fc = 0.45 / k                                   # cutoff, as a fraction of the high rate
        t = np.arange(n) - (n - 1) / 2
        h = 2 * fc * np.sinc(2 * fc * t) * np.hamming(n)
        self.h = (h / h.sum() * self.up).astype(np.float32)
        self.hist = np.zeros(n - 1, dtype=np.float32)
        self.consumed = 0

    def process(self, x):
        np = _np()
        x = np.asarray(x, dtype=np.int16)
        if self.h is None or not len(x):
            return x.copy() if self.h is None else np.zeros(0, dtype=np.int16)
        xf = x.astype(np.float32)
        if self.up > 1:
            z = np.zeros(len(xf) * self.up, dtype=np.float32)
            z[:: self.up] = xf
            xf = z
        buf = np.concatenate([self.hist, xf])
        y = np.convolve(buf, self.h, mode="valid")
        self.hist = buf[len(buf) - len(self.hist):]
        if self.down > 1:
            start = (-self.consumed) % self.down
            self.consumed += len(xf)
            y = y[start:: self.down]
        return np.clip(np.round(y), -32768, 32767).astype(np.int16)


class InboundMixer:
    """The channel's audio, as one continuous 48 kHz mono stream.

    ``push`` runs on discord.py's socket-reader thread, ``pull`` on the event
    loop.  Each speaker gets a small jitter buffer: their audio is used once
    ``jitter_ms`` of it has arrived, so network jitter does not chop words into
    pieces; a speaker who runs dry is waited for again.  Speakers are summed.
    """

    def __init__(self, jitter_ms: int = 60, max_ms: int = 1000) -> None:
        self._lock = threading.Lock()
        self._bufs: Dict[int, bytearray] = {}
        self._users: Dict[int, int] = {}
        self._primed: Dict[int, bool] = {}
        self._jitter = DISCORD_RATE * jitter_ms // 1000 * 2       # bytes of mono int16
        self._max = DISCORD_RATE * max_ms // 1000 * 2
        self.frames_in = 0

    def push(self, key: int, user_id: int, pcm_stereo: bytes) -> None:
        mono = stereo_to_mono(pcm_stereo).tobytes()
        with self._lock:
            buf = self._bufs.setdefault(key, bytearray())
            buf.extend(mono)
            if len(buf) > self._max:                  # a stalled consumer must not build up latency
                del buf[: len(buf) - self._max]
            if user_id:
                self._users[key] = user_id
            self.frames_in += 1

    def pull(self, n: int, allow: Optional[Callable[[int], bool]] = None):
        np = _np()
        acc = np.zeros(n, dtype=np.int32)
        want = n * 2
        with self._lock:
            for key, buf in list(self._bufs.items()):
                if not self._primed.get(key):
                    if len(buf) < self._jitter:
                        continue
                    self._primed[key] = True
                take = bytes(buf[:want])
                del buf[:want]
                if len(buf) == 0 and len(take) < want:
                    self._primed[key] = False
                uid = self._users.get(key, 0)
                if allow is not None and not allow(uid):
                    continue
                part = np.frombuffer(take, dtype="<i2")
                acc[: len(part)] += part
        return np.clip(acc, -32768, 32767).astype(np.int16)

    def clear(self) -> None:
        with self._lock:
            self._bufs.clear()
            self._primed.clear()


class StreamingAudioSource(_AudioSourceBase):
    """A continuous ``discord.AudioSource`` fed with the server's audio as it streams in.

    ``read`` runs on discord.py's player thread every 20 ms and always returns
    a full frame (silence when nothing is queued), so the player never stops.
    ``clear`` drops everything queued at once: that is the interruption.
    """

    def __init__(self, gain: float = 1.0) -> None:
        self._lock = threading.Lock()
        self._buf = bytearray()
        self._gain = float(gain)
        self._closed = False
        self.frames_played = 0

    def is_opus(self) -> bool:  # pragma: no cover - trivial
        return False

    def write(self, mono48) -> None:
        np = _np()
        mono48 = np.asarray(mono48, dtype=np.int16)
        if self._gain != 1.0:
            mono48 = np.clip(mono48.astype(np.float32) * self._gain, -32768, 32767).astype(np.int16)
        data = mono_to_stereo(mono48)
        with self._lock:
            if not self._closed:
                self._buf.extend(data)

    def read(self) -> bytes:
        with self._lock:
            if self._closed or not self._buf:
                return SILENCE_FRAME
            frame = bytes(self._buf[:FRAME_BYTES])
            del self._buf[:FRAME_BYTES]
            self.frames_played += 1
        if len(frame) < FRAME_BYTES:
            frame += b"\x00" * (FRAME_BYTES - len(frame))
        return frame

    def clear(self) -> int:
        """Drop the queued audio; returns how many 48 kHz samples were dropped."""
        with self._lock:
            dropped = len(self._buf) // 4
            self._buf.clear()
        return dropped

    @property
    def buffered_ms(self) -> float:
        with self._lock:
            return len(self._buf) / 4 / DISCORD_RATE * 1000

    def cleanup(self) -> None:  # called by discord.py when playback stops
        with self._lock:
            self._buf.clear()


# ---------------------------------------------------------------------------
# Background tasks
# ---------------------------------------------------------------------------

# runner(instruction, task_id, on_progress(kind, text), set_agent(agent)) -> final response text
TaskRunner = Callable[[str, str, Callable[[str, str], None], Callable[[Any], None]], Awaitable[str]]


@dataclass
class VoiceTask:
    id: str
    instruction: str
    status: str = "running"             # running | done | failed | cancelled
    started_at: float = field(default_factory=time.time)
    started_mono: float = field(default_factory=time.monotonic)
    finished_at: Optional[float] = None
    steps: int = 0
    progress: List[str] = field(default_factory=list)
    result: str = ""
    error: str = ""
    agent: Any = None
    future: Optional[asyncio.Future] = None
    last_note_at: float = 0.0
    last_spoken_at: float = 0.0
    noted_steps: int = 0

    def view(self, result_max: int = 1500) -> Dict[str, Any]:
        end = self.finished_at or time.time()
        out: Dict[str, Any] = {"task_id": self.id, "status": self.status, "instruction": self.instruction[:300],
                               "elapsed_s": round(end - self.started_at), "steps": self.steps}
        if self.progress:
            out["latest_progress"] = self.progress[-3:]
        if self.result:
            out["result"] = self.result[:result_max]
        if self.error:
            out["error"] = self.error[:300]
        return out


def describe_progress(kind: str, tool: Optional[str], preview: Optional[str]) -> Optional[str]:
    """A tool-progress callback event as a short line, or None for events that say nothing."""
    if kind == "tool.started" and tool and tool != "_thinking":
        text = f"{tool}"
        if preview:
            text += f": {str(preview).strip()[:120]}"
        return text
    if kind == "_thinking" and tool:            # (event "_thinking", first line of the model's thinking)
        return f"thinking: {str(tool).strip()[:160]}"
    return None


class VoiceTaskManager:
    """Background agent tasks of one guild's voice call.

    Lives as long as the adapter (not the Realtime connection), so a task keeps
    running and still reports back across reconnects and voice rejoins.
    ``on_event(task, kind, text)`` is awaited for kind ``started``, ``progress``
    and ``finished``.
    """

    def __init__(self, runner: Optional[TaskRunner], on_event: Callable[[VoiceTask, str, str], Awaitable[None]],
                 max_tasks: int = 3, timeout_s: float = 1800.0) -> None:
        self.runner, self.on_event = runner, on_event
        self.max_tasks, self.timeout_s = max_tasks, timeout_s
        self.tasks: Dict[str, VoiceTask] = {}
        self._n = 0
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    @property
    def running(self) -> List[VoiceTask]:
        return [t for t in self.tasks.values() if t.status == "running"]

    def start(self, instruction: str) -> VoiceTask:
        if self.runner is None:
            raise RuntimeError("background tasks are not available")
        instruction = (instruction or "").strip()
        if not instruction:
            raise ValueError("instruction is empty")
        if len(self.running) >= self.max_tasks:
            raise RuntimeError(f"{self.max_tasks} tasks are already running; wait for one or cancel one")
        self._loop = asyncio.get_running_loop()
        self._n += 1
        task = VoiceTask(id=f"t{self._n}", instruction=instruction)
        self.tasks[task.id] = task
        task.future = asyncio.ensure_future(self._run(task))
        return task

    def get(self, task_id: Optional[str]) -> Optional[VoiceTask]:
        if not task_id:
            return list(self.tasks.values())[-1] if self.tasks else None
        task_id = str(task_id).strip().lower()
        if task_id.isdigit():
            task_id = f"t{task_id}"
        return self.tasks.get(task_id)

    def cancel(self, task_id: str) -> Optional[VoiceTask]:
        task = self.get(task_id)
        if task is None or task.status != "running":
            return task
        task.status = "cancelled"
        task.finished_at = time.time()
        if task.agent is not None:
            try:
                task.agent.interrupt("Cancelled by the user (voice).")
            except Exception:  # noqa: BLE001
                logger.debug("interrupting voice task %s failed", task.id, exc_info=True)
        if task.future is not None and not task.future.done():
            task.future.cancel()
        return task

    async def cancel_all(self) -> None:
        for task in self.running:
            self.cancel(task.id)

    def _progress_threadsafe(self, task: VoiceTask) -> Callable[[str, str], None]:
        loop = self._loop

        def on_progress(kind: str, text: str) -> None:
            if loop is None or loop.is_closed():
                return
            loop.call_soon_threadsafe(self._progress, task, kind, text)
        return on_progress

    def _progress(self, task: VoiceTask, kind: str, text: str) -> None:
        if task.status != "running" or not text:
            return
        if kind == "tool":
            task.steps += 1
        task.progress.append(text)
        del task.progress[:-20]
        asyncio.ensure_future(self._emit(task, "progress", text))

    async def _emit(self, task: VoiceTask, kind: str, text: str) -> None:
        try:
            await self.on_event(task, kind, text)
        except Exception:  # noqa: BLE001 - a failed report must not end the task
            logger.warning("voice task %s: reporting %s failed", task.id, kind, exc_info=True)

    async def _run(self, task: VoiceTask) -> None:
        await self._emit(task, "started", task.instruction)

        def set_agent(agent: Any) -> None:
            task.agent = agent
            if task.status == "cancelled" and agent is not None:
                try:
                    agent.interrupt("Cancelled by the user (voice).")
                except Exception:  # noqa: BLE001
                    pass
        try:
            result = await asyncio.wait_for(
                self.runner(task.instruction, task.id, self._progress_threadsafe(task), set_agent),
                timeout=self.timeout_s or None,
            )
            if task.status == "running":
                task.status, task.result = "done", (result or "").strip() or "(no result text)"
        except asyncio.CancelledError:
            if task.status == "running":
                task.status = "cancelled"
        except asyncio.TimeoutError:
            task.status, task.error = "failed", f"timed out after {int(self.timeout_s)} s"
            if task.agent is not None:
                try:
                    task.agent.interrupt("Timed out.")
                except Exception:  # noqa: BLE001
                    pass
        except Exception as exc:  # noqa: BLE001
            logger.warning("voice task %s failed", task.id, exc_info=True)
            task.status, task.error = "failed", str(exc) or type(exc).__name__
        task.finished_at = task.finished_at or time.time()
        await self._emit(task, "finished", task.result or task.error)


# ---------------------------------------------------------------------------
# The Realtime session
# ---------------------------------------------------------------------------

class RealtimeVoiceSession:
    """One Discord voice connection as a client of a Realtime server.

    Callbacks (all optional):
      ``notify_text(text)``     async; posts a line to the linked text channel
      ``allow_user(user_id)``   whether a speaker's audio may be sent (called on the event loop)
      ``on_activity()``         the user spoke (resets inactivity timers)
      ``ensure_playback()``     async; re-attaches ``audio_out`` to the voice client if its player died
    """

    def __init__(self, config: RealtimeVoiceConfig, audio_out: StreamingAudioSource, tasks: VoiceTaskManager,
                 *, notify_text: Optional[Callable[[str], Awaitable[Any]]] = None,
                 allow_user: Optional[Callable[[int], bool]] = None,
                 on_activity: Optional[Callable[[], None]] = None,
                 ensure_playback: Optional[Callable[[], Awaitable[Any]]] = None,
                 name: str = "voice") -> None:
        self.cfg, self.audio_out, self.tasks = config, audio_out, tasks
        self.notify_text, self.allow_user = notify_text, allow_user
        self.on_activity, self.ensure_playback = on_activity, ensure_playback
        self.name = name
        self.inbound = InboundMixer(config.jitter_ms)
        self.connected = asyncio.Event()
        self.closed = False
        self._ws = None
        self._http = None
        self._task: Optional[asyncio.Task] = None
        self._send_lock = asyncio.Lock()
        self._resample_in = Resampler(DISCORD_RATE, config.sample_rate)
        self._out_rate = config.sample_rate
        self._resample_out = Resampler(self._out_rate, DISCORD_RATE)
        # conversation state, as the server reports it
        self.on_air: Optional[str] = None             # response id between response.created and response.done
        self.user_speaking = False
        self.user_turn_started_at = 0.0
        self._audio_item: Optional[str] = None        # the assistant audio item being played
        self._audio_item_samples = 0                  # 48 kHz samples of it written so far
        self._dead_responses: set = set()             # responses whose audio is dropped
        self._calls_seen: set = set()
        self._call_tasks: set = set()
        # notes from background tasks
        self._note_backlog: List[str] = []            # notes made while disconnected
        self._speak_pending = False
        self._speak_note_at = 0.0                     # when the note that wants speaking was added
        self._speak_requested_at = 0.0
        self._own_response_requested = False
        self.events_seen: collections.Counter = collections.Counter()
        self.session_info: Dict[str, Any] = {}
        self._allow_cache: Dict[int, tuple] = {}
        self._outage_notified = False

    # ── lifecycle ──
    async def start(self) -> None:
        self._task = asyncio.ensure_future(self._run())

    async def stop(self) -> None:
        self.closed = True
        for t in list(self._call_tasks):
            t.cancel()
        if self._ws is not None and not self._ws.closed:
            try:
                await self._ws.close()
            except Exception:  # noqa: BLE001
                pass
        if self._task is not None:
            self._task.cancel()
            try:
                await asyncio.wait_for(self._task, timeout=3)
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):  # noqa: BLE001
                pass
        if self._http is not None:
            await self._http.close()
            self._http = None
        self.audio_out.clear()

    # ── audio in (discord.py's socket thread) ──
    def push_user_audio(self, ssrc: int, user_id: int, pcm_stereo48: bytes) -> None:
        if not self.closed:
            self.inbound.push(ssrc, user_id, pcm_stereo48)

    def _allowed(self, user_id: int) -> bool:
        if self.allow_user is None:
            return True
        if not user_id:
            return False
        hit = self._allow_cache.get(user_id)
        now = time.monotonic()
        if hit is None or now - hit[1] > 30:
            try:
                ok = bool(self.allow_user(user_id))
            except Exception:  # noqa: BLE001
                ok = False
            hit = self._allow_cache[user_id] = (ok, now)
        return hit[0]

    # ── connection ──
    async def _run(self) -> None:
        import aiohttp

        delay = self.cfg.reconnect_min_s
        self._http = aiohttp.ClientSession()
        while not self.closed:
            headers = {}
            if self.cfg.api_key_env and os.environ.get(self.cfg.api_key_env):
                headers["Authorization"] = f"Bearer {os.environ[self.cfg.api_key_env]}"
            try:
                async with self._http.ws_connect(self.cfg.url, headers=headers, heartbeat=20,
                                                 max_msg_size=2 ** 24, protocols=("realtime",)) as ws:
                    self._ws = ws
                    started = time.monotonic()
                    logger.info("[%s] realtime: connected to %s", self.name, self.cfg.url)
                    await self._configure()
                    self.connected.set()
                    if self._outage_notified:
                        self._outage_notified = False
                        await self._notify("**[Voice]** Realtime voice server is back.")
                    pump = asyncio.ensure_future(self._pump_audio())
                    speaker = asyncio.ensure_future(self._speak_when_idle())
                    try:
                        async for msg in ws:
                            if msg.type == aiohttp.WSMsgType.TEXT:
                                try:
                                    await self._on_event(json.loads(msg.data))
                                except Exception:  # noqa: BLE001 - one bad event must not end the call
                                    logger.warning("[%s] realtime: event failed", self.name, exc_info=True)
                            elif msg.type in (aiohttp.WSMsgType.ERROR, aiohttp.WSMsgType.CLOSE,
                                              aiohttp.WSMsgType.CLOSING, aiohttp.WSMsgType.CLOSED):
                                break
                    finally:
                        pump.cancel()
                        speaker.cancel()
                        self.connected.clear()
                        self._ws = None
                        self._reset_conversation_state()
                    if time.monotonic() - started > 30:
                        delay = self.cfg.reconnect_min_s
                    logger.warning("[%s] realtime: connection closed", self.name)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning("[%s] realtime: cannot connect to %s: %s", self.name, self.cfg.url, exc)
                if not self._outage_notified and not self.closed:
                    self._outage_notified = True
                    await self._notify(f"**[Voice]** Realtime voice server {self.cfg.url} is not reachable "
                                       "({}); retrying.".format(type(exc).__name__))
            if self.closed:
                break
            await asyncio.sleep(delay)
            delay = min(self.cfg.reconnect_max_s, delay * 2)

    def _reset_conversation_state(self) -> None:
        self.audio_out.clear()
        self.inbound.clear()
        self.on_air, self.user_speaking = None, False
        self._audio_item, self._audio_item_samples = None, 0
        self._resample_in = Resampler(DISCORD_RATE, self.cfg.sample_rate)
        self._resample_out = Resampler(self._out_rate, DISCORD_RATE)

    async def send(self, kind: str, **fields: Any) -> bool:
        ws = self._ws
        if ws is None or ws.closed:
            return False
        payload = json.dumps({"type": kind, "event_id": f"evt_{uuid.uuid4().hex[:16]}", **fields})
        async with self._send_lock:
            try:
                await ws.send_str(payload)
                return True
            except (ConnectionError, RuntimeError) as exc:
                logger.debug("[%s] realtime: send %s failed: %s", self.name, kind, exc)
                return False

    async def _configure(self) -> None:
        fmt = {"type": "audio/pcm", "rate": self.cfg.sample_rate}
        output: Dict[str, Any] = {"format": fmt}
        if self.cfg.voice:
            output["voice"] = self.cfg.voice
        session = {
            "type": "realtime",
            "instructions": self.cfg.instructions,
            "output_modalities": ["audio"],
            "audio": {"input": {"format": fmt, "turn_detection": {"type": "semantic_vad"}}, "output": output},
            "tools": TOOLS,
            "tool_choice": "auto",
        }
        await self.send("session.update", session=session)
        # what happened while there was no connection: running tasks, and notes nobody has heard
        running = self.tasks.running
        backlog, self._note_backlog = self._note_backlog, []
        if running and not backlog:
            backlog.append(f"{NOTE_PREFIX} Still running: " + "; ".join(
                f"{t.id} ({t.instruction[:80]})" for t in running))
        for note in backlog:
            await self._add_note(note)

    # ── audio out to the server ──
    async def _pump_audio(self) -> None:
        """Stream the channel's audio in real time, silence included: the server's clock is the audio it gets."""
        step = self.cfg.chunk_ms / 1000
        t0, sent = time.monotonic(), 0
        last_check = t0
        while True:
            await asyncio.sleep(step)
            now = time.monotonic()
            due = int((now - t0) * DISCORD_RATE) - sent
            if due > DISCORD_RATE:                     # the loop stalled for over a second: do not burst it all
                t0, sent, due = now - step, 0, int(step * DISCORD_RATE)
            if due <= 0:
                continue
            pcm48 = self.inbound.pull(due, self._allowed)
            sent += due
            wire = self._resample_in.process(pcm48)
            if len(wire) and not await self.send("input_audio_buffer.append",
                                                 audio=base64.b64encode(wire.astype("<i2").tobytes()).decode("ascii")):
                return
            if self.ensure_playback is not None and now - last_check > 2.0:
                last_check = now
                try:
                    await self.ensure_playback()
                except Exception:  # noqa: BLE001
                    logger.debug("[%s] ensure_playback failed", self.name, exc_info=True)

    # ── events from the server ──
    async def _on_event(self, event: Dict[str, Any]) -> None:
        kind = event.get("type") or ""
        self.events_seen[kind] += 1
        if kind in ("response.output_audio.delta", "response.audio.delta"):
            rid = event.get("response_id")
            if rid in self._dead_responses or self.user_speaking:
                return
            raw = base64.b64decode(event.get("delta") or "")
            np = _np()
            pcm = np.frombuffer(raw[: len(raw) // 2 * 2], dtype="<i2")
            pcm48 = self._resample_out.process(pcm)
            if event.get("item_id") != self._audio_item:
                self._audio_item, self._audio_item_samples = event.get("item_id"), 0
            self._audio_item_samples += len(pcm48)
            self.audio_out.write(pcm48)
        elif kind == "input_audio_buffer.speech_started":
            await self._interrupted()
        elif kind in ("input_audio_buffer.speech_stopped", "input_audio_buffer.committed"):
            self.user_speaking = False
        elif kind == "response.created":
            rid = (event.get("response") or {}).get("id")
            self.on_air = rid
            self.user_speaking = False                   # a new response: the user's turn is over
            # the model has seen a note if this response was asked for after it, or its turn began after it
            if self._speak_pending and (self._own_response_requested
                                        or self.user_turn_started_at >= self._speak_note_at):
                self._speak_pending = False
            self._own_response_requested = False
        elif kind == "response.done":
            response = event.get("response") or {}
            if response.get("id") == self.on_air or self.on_air is None:
                self.on_air = None
            if response.get("status") in ("cancelled", "failed"):
                if len(self._dead_responses) > 200:
                    self._dead_responses.clear()
                self._dead_responses.add(response.get("id"))
                if response.get("status") == "failed":
                    logger.warning("[%s] realtime: response failed: %s", self.name, response.get("status_details"))
            for item in response.get("output") or []:              # calls that came without their own events
                if item.get("type") == "function_call":
                    self._dispatch_call(item)
        elif kind == "response.output_item.done":
            item = event.get("item") or {}
            if item.get("type") == "function_call":
                self._dispatch_call(item)
        elif kind == "response.output_audio_transcript.done" or kind == "response.audio_transcript.done":
            text = (event.get("transcript") or "").strip()
            if text:
                logger.info("[%s] Hermes said: %s", self.name, text[:200])
                if self.cfg.mirror_transcripts and self.notify_text is not None:
                    await self._notify(f"**[Voice] Hermes:** {text}")
        elif kind in ("session.created", "session.updated"):
            self.session_info = event.get("session") or {}
            fmt = ((self.session_info.get("audio") or {}).get("output") or {}).get("format") or {}
            rate = int(fmt.get("rate") or 0) if isinstance(fmt, dict) and fmt.get("type") == "audio/pcm" else 0
            if kind == "session.updated" and rate and rate != self._out_rate and DISCORD_RATE % rate == 0:
                logger.info("[%s] realtime: server sends %d Hz", self.name, rate)
                self._out_rate, self._resample_out = rate, Resampler(rate, DISCORD_RATE)
        elif kind == "error":
            logger.warning("[%s] realtime error: %s", self.name, (event.get("error") or {}).get("message"))

    async def _interrupted(self) -> None:
        """The user took the floor: silence at once, and tell the server how much of the reply was heard."""
        self.user_speaking = True
        self.user_turn_started_at = time.monotonic()
        dropped = self.audio_out.clear()
        if self.on_air is not None:
            self._dead_responses.add(self.on_air)
        if self.on_activity is not None:
            try:
                self.on_activity()
            except Exception:  # noqa: BLE001
                pass
        if dropped and self._audio_item:
            played = max(0, self._audio_item_samples - dropped)
            await self.send("conversation.item.truncate", item_id=self._audio_item, content_index=0,
                            audio_end_ms=int(played * 1000 / DISCORD_RATE))
        self._audio_item, self._audio_item_samples = None, 0

    # ── function calls ──
    def _dispatch_call(self, item: Dict[str, Any]) -> None:
        call_id = item.get("call_id")
        if not call_id or call_id in self._calls_seen:
            return
        self._calls_seen.add(call_id)
        t = asyncio.ensure_future(self._run_call(call_id, item.get("name") or "", item.get("arguments") or "{}"))
        self._call_tasks.add(t)
        t.add_done_callback(self._call_tasks.discard)

    async def _run_call(self, call_id: str, name: str, arguments: str) -> None:
        try:
            args = json.loads(arguments) if arguments.strip() else {}
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
            output = await self.call_tool(name, args)
        except Exception as exc:  # noqa: BLE001
            output = {"error": str(exc) or type(exc).__name__}
        logger.info("[%s] realtime tool %s -> %s", self.name, name, json.dumps(output)[:200])
        await self.send("conversation.item.create", item={"type": "function_call_output", "call_id": call_id,
                                                          "output": json.dumps(output, ensure_ascii=False)})
        # The standard client step. fish_duplex goes on by itself once the outputs are in and ignores this one.
        await self.send("response.create")

    async def call_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name == "computer_task":
            task = self.tasks.start(str(args.get("instruction") or ""))
            return {"task_id": task.id, "status": "started",
                    "note": "Runs in the background; updates will follow. Tell the user it has started."}
        if name == "task_status":
            task = self.tasks.get(args.get("task_id"))
            if task is None:
                return {"error": "no such task", "tasks": [t.id for t in self.tasks.tasks.values()]}
            return task.view(self.cfg.result_max_chars)
        if name == "cancel_task":
            task = self.tasks.cancel(str(args.get("task_id") or ""))
            if task is None:
                return {"error": "no such task"}
            return {"task_id": task.id, "status": task.status}
        if name == "list_tasks":
            return {"tasks": [t.view(200) for t in self.tasks.tasks.values()]}
        return {"error": f"unknown tool {name!r}"}

    # ── notes from background tasks ──
    async def task_event(self, task: VoiceTask, kind: str, text: str) -> None:
        """Called by the task manager (through the adapter) for task started / progress / finished."""
        now = time.monotonic()
        if kind == "started":
            if self.cfg.mirror_to_text:
                await self._notify(f"**[Voice task {task.id}]** started: {task.instruction[:500]}")
            return
        if kind == "progress":
            if now - task.last_note_at < self.cfg.progress_interval_s or task.steps == task.noted_steps:
                return
            every = self.cfg.progress_speak_interval_s
            speak = bool(every) and now - task.last_spoken_at >= every and now - task.started_mono >= every
            task.last_note_at, task.noted_steps = now, task.steps
            if speak:
                task.last_spoken_at = now
            recent = "; ".join(task.progress[-3:])
            await self.add_note(f"{NOTE_PREFIX} Task {task.id} is still working ({task.steps} steps, "
                                f"{int(time.time() - task.started_at)} s). Recent: {recent}", speak=speak)
            return
        if kind == "finished":
            if task.status == "done":
                body = task.result[: self.cfg.result_max_chars]
                note = (f"{NOTE_PREFIX} Task {task.id} finished. Result: {body}\n"
                        "Tell the user the outcome briefly.")
            elif task.status == "cancelled":
                note = f"{NOTE_PREFIX} Task {task.id} was cancelled."
            else:
                note = f"{NOTE_PREFIX} Task {task.id} failed: {task.error[:300]}. Tell the user briefly."
            if self.cfg.mirror_to_text:
                tail = task.result if task.status == "done" else (task.error or task.status)
                await self._notify(f"**[Voice task {task.id}]** {task.status}: {tail[:1800]}")
            await self.add_note(note, speak=task.status != "cancelled")

    async def add_note(self, text: str, speak: bool) -> None:
        if not self.connected.is_set():
            self._note_backlog.append(text)
            del self._note_backlog[:-10]
            if speak:
                self._speak_pending, self._speak_note_at = True, time.monotonic()
            return
        await self._add_note(text)
        if speak:
            self._speak_pending, self._speak_note_at = True, time.monotonic()

    async def _add_note(self, text: str) -> None:
        role = self.cfg.note_role if self.cfg.note_role in ("user", "system") else "user"
        await self.send("conversation.item.create", item={
            "type": "message", "role": role, "content": [{"type": "input_text", "text": text}]})

    def idle(self) -> bool:
        """Nobody is talking: no response on the air, nothing left to play, the user not mid-turn."""
        return (self.on_air is None and not self.user_speaking and self.audio_out.buffered_ms < 60
                and time.monotonic() - self.user_turn_started_at > 1.0)

    async def _speak_when_idle(self) -> None:
        """A note that should be spoken gets a ``response.create`` once nobody is talking."""
        while True:
            await asyncio.sleep(0.25)
            if not self._speak_pending or not self.idle():
                continue
            now = time.monotonic()
            if now - self._speak_requested_at < 4.0:        # the last request was not answered yet
                continue
            self._speak_requested_at = now
            self._own_response_requested = True
            await self.send("response.create")

    async def _notify(self, text: str) -> None:
        if self.notify_text is None:
            return
        try:
            await self.notify_text(text)
        except Exception:  # noqa: BLE001
            logger.debug("[%s] notify_text failed", self.name, exc_info=True)

