"""Localhost test hook: put a request into the running Discord adapter the way the user would.

Off unless ``discord.test_hook.enabled`` is true. Listens on 127.0.0.1 only. Each request needs the
``X-Test-Token`` header with the token written to ``~/.hermes/discord_test_hook.token`` (mode 0600)
when the hook starts.

POST JSON ``{"text": "...", "timeout": 600}`` to:

- ``/text``         a message from the allowed user in the voice-linked text channel, handled like a
                    typed message (same session, queueing and tools).
- ``/voice-task``   the ``do_in_thread`` call the realtime voice model makes; the result goes back to
                    the voice model as a task note, as in a real call.
- ``/voice-audio``  the text spoken with the configured TTS and fed into the voice call as the allowed
                    user's audio, so speech-to-text and the voice model's decision are covered too.

Each returns the reply or the voice tasks it caused, with timings.
"""
from __future__ import annotations

import asyncio
import logging
import os
import secrets
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

TOKEN_FILE = Path(os.path.expanduser("~/.hermes/discord_test_hook.token"))
# One row per test-hook playback in a one-agent call ({start, end, text, turn, audio_path}): these turns are TTS,
# not the user's voice. The voice gateway also tags them source "test" in logs/turns/manifest.jsonl.
TEST_TURNS_LOG = Path(os.path.expanduser("~/.hermes/logs/voice_test_turns.jsonl"))
FRAME_BYTES = 3840                      # 20 ms of 48 kHz stereo s16le, as Discord decodes it
TEST_SSRC = 0x7E57


def allowed_user_id() -> int:
    for part in (os.environ.get("DISCORD_ALLOWED_USERS") or "").split(","):
        part = part.strip()
        if part.isdigit():
            return int(part)
    return 0


def speech_pcm48(text: str) -> bytes:
    """``text`` spoken with the configured TTS, as 48 kHz stereo s16le PCM."""
    import subprocess
    from tools.tts_tool import _generate_piper_tts, _load_tts_config

    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "say.wav")
        _generate_piper_tts(text, wav, _load_tts_config())
        out = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", wav, "-f", "s16le", "-ar", "48000", "-ac", "2", "-"],
                             capture_output=True, check=True, timeout=60)
    return out.stdout


class DiscordTestHook:
    def __init__(self, adapter: Any, port: int) -> None:
        self.adapter, self.port = adapter, port
        self.token = ""
        self._runner = None

    async def start(self) -> None:
        from aiohttp import web

        self.token = secrets.token_urlsafe(24)
        TOKEN_FILE.write_text(self.token)
        os.chmod(TOKEN_FILE, 0o600)
        app = web.Application()
        app.router.add_post("/text", self._wrap(self.text))
        app.router.add_post("/voice-task", self._wrap(self.voice_task))
        app.router.add_post("/voice-audio", self._wrap(self.voice_audio))
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        await web.TCPSite(self._runner, "127.0.0.1", self.port).start()
        logger.info("Discord test hook listening on 127.0.0.1:%s", self.port)

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None

    def _wrap(self, fn):
        from aiohttp import web

        async def handler(request):
            if not secrets.compare_digest(request.headers.get("X-Test-Token", ""), self.token):
                return web.json_response({"error": "bad token"}, status=403)
            body = await request.json()
            text = str(body.get("text") or "").strip()
            if not text:
                return web.json_response({"error": "text is required"}, status=400)
            try:
                return web.json_response(await fn(text, float(body.get("timeout") or 600)))
            except Exception as exc:  # noqa: BLE001 - report to the caller
                logger.warning("test hook %s failed", request.path, exc_info=True)
                return web.json_response({"error": f"{type(exc).__name__}: {exc}"}, status=500)
        return handler

    # ── where requests go ──
    def _guild_id(self) -> int:
        for gid in list(self.adapter._voice_realtime) + list(self.adapter._voice_text_channels):
            return int(gid)
        raise RuntimeError("the bot is not in a voice call, so there is no linked text channel")

    def _source(self, guild_id: int):
        from gateway.session import SessionSource
        from gateway.config import Platform

        data = getattr(self.adapter, "_voice_sources", {}).get(guild_id)
        if data:
            source = SessionSource.from_dict(data)
        else:
            chat_id = str(self.adapter._voice_text_channels[guild_id])
            try:                                         # same chat name as voice requests, so both share one prompt
                chat_name = getattr(self.adapter._client.get_channel(int(chat_id)), "name", None)
            except Exception:  # noqa: BLE001
                chat_name = None
            source = SessionSource(platform=Platform.DISCORD, chat_id=chat_id, chat_name=chat_name,
                                   user_id="", user_name="", chat_type="channel")
        uid = allowed_user_id()
        source.user_id = str(uid)
        try:
            member = self.adapter._client.get_guild(guild_id).get_member(uid)
            source.user_name = member.display_name if member else str(uid)
        except Exception:  # noqa: BLE001
            source.user_name = str(uid)
        return source

    def _reply_since(self, source, since: float) -> Dict[str, Any]:
        runner = getattr(self.adapter, "gateway_runner", None)
        if runner is None:
            return {}
        session_id = runner.session_store.peek_session_id(runner._session_key_for_source(source))
        db = getattr(runner._session_db, "_db", runner._session_db)
        msgs = db.get_messages(session_id) if session_id and db is not None else []
        new = [m for m in msgs if float(m.get("timestamp") or 0) >= since]
        replies = [m.get("content") for m in new if m.get("role") == "assistant" and m.get("content")]
        return {"session_id": session_id, "tool_calls": sum(1 for m in new if m.get("role") == "tool"),
                "reply": replies[-1] if replies else ""}

    # ── the three paths ──
    async def text(self, text: str, timeout: float) -> Dict[str, Any]:
        from gateway.platforms.base import MessageEvent, MessageType

        guild_id = self._guild_id()
        source = self._source(guild_id)
        t0 = time.time()
        await self.adapter.send(source.chat_id, f"🧪 **test (text):** {text}"[:2000])
        event = MessageEvent(text=text, message_type=MessageType.TEXT, source=source,
                             auto_skill=self.adapter._resolve_channel_skills(source.chat_id, None),
                             channel_prompt=self.adapter._resolve_channel_prompt(source.chat_id, None))
        done = asyncio.get_running_loop().create_future()
        self.adapter._voice_turn_waiters.setdefault(self.adapter._text_batch_key(event), []).append(done)
        await self.adapter.handle_message(event)
        await asyncio.wait_for(done, timeout)
        return {"path": "text", "sent_unix": t0, "elapsed_s": round(time.time() - t0, 1), **self._reply_since(source, t0)}

    def _session(self, guild_id: int):
        session = self.adapter._voice_realtime.get(guild_id)
        if session is None:
            raise RuntimeError("no realtime voice session in the call")
        return session

    async def _wait_tasks(self, session, before: set, t0: float, timeout: float, appear_s: float) -> Dict[str, Any]:
        deadline, appear_by = t0 + timeout, t0 + appear_s
        while time.time() < deadline:
            new = [t for tid, t in session.tasks.tasks.items() if tid not in before]
            if not new and time.time() > appear_by:
                break
            if new and all(t.status in ("done", "failed", "cancelled") for t in new):
                break
            await asyncio.sleep(0.5)
        new = [t for tid, t in session.tasks.tasks.items() if tid not in before]
        return {"tasks": [{**t.view(4000),
                           "queued_s": round((t.started_at or t0) - t0, 1),
                           "run_s": round((t.finished_at or time.time()) - (t.started_at or t0), 1)} for t in new],
                "last_turn": session.turns[-1] if session.turns else None}

    async def voice_task(self, text: str, timeout: float) -> Dict[str, Any]:
        session = self._session(self._guild_id())
        session.last_speaker_id = allowed_user_id()        # as if the user had just spoken the request
        before, t0 = set(session.tasks.tasks), time.time()
        out = await session.call_tool("do_in_thread", {"instruction": text})
        res = await self._wait_tasks(session, before, t0, timeout, appear_s=5)
        return {"path": "voice-task", "sent_unix": t0, "call": out, "elapsed_s": round(time.time() - t0, 1), **res}

    async def voice_audio(self, text: str, timeout: float) -> Dict[str, Any]:
        session = self._session(self._guild_id())
        if getattr(getattr(session, "cfg", None), "one_agent", False):
            return await self._voice_audio_one_agent(session, text, timeout)
        pcm = await asyncio.to_thread(speech_pcm48, text)
        uid = allowed_user_id()
        before, t0 = set(session.tasks.tasks), time.time()
        start = time.monotonic()
        for i in range(0, len(pcm), FRAME_BYTES):          # real time, like Discord's decoder
            frame = pcm[i:i + FRAME_BYTES].ljust(FRAME_BYTES, b"\0")
            session.push_user_audio(TEST_SSRC, uid, frame)
            delay = start + (i // FRAME_BYTES + 1) * 0.02 - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
        spoken = time.time()
        res = await self._wait_tasks(session, before, spoken, timeout, appear_s=20)
        return {"path": "voice-audio", "speech_s": round(spoken - t0, 1), "speech_end_unix": spoken,
                "elapsed_after_speech_s": round(time.time() - spoken, 1), **res}


    async def _play(self, session, pcm: bytes) -> None:
        uid, start = allowed_user_id(), time.monotonic()
        for i in range(0, len(pcm), FRAME_BYTES):          # real time, like Discord's decoder
            session.push_user_audio(TEST_SSRC, uid, pcm[i:i + FRAME_BYTES].ljust(FRAME_BYTES, b"\0"))
            delay = start + (i // FRAME_BYTES + 1) * 0.02 - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)

    async def _voice_audio_one_agent(self, session, text: str, timeout: float) -> Dict[str, Any]:
        """voice.realtime.mode one_agent: the turn goes to Hermes' session as audio; wait for Hermes' run to end
        and for what it says to be put on the air."""
        guild_id = self._guild_id()
        source = self._source(guild_id)
        runner = getattr(self.adapter, "gateway_runner", None)
        key = runner._session_key_for_source(source) if runner is not None else None
        pcm = await asyncio.to_thread(speech_pcm48, text)
        n0, t0 = session.user_turns, time.time()
        set_test = getattr(session, "set_test_playback", None)
        if set_test is not None:                         # tag the turn "test": never mistaken for the user's voice
            await set_test(True)
        try:
            await self._play(session, pcm)
            spoken = time.time()
            while session.user_turns == n0 and time.time() < spoken + 20:
                await asyncio.sleep(0.05)
        finally:
            if set_test is not None:
                await set_test(False)
        turn_at = time.time() if session.user_turns > n0 else None
        _log_test_turn(t0, text, getattr(session, "last_turn_args", {}) if turn_at else {})
        local = turn_at is not None and getattr(session, "last_local_turn", 0) == session.user_turns
        seen, start_by = False, time.time() + 20
        while turn_at and not local and time.time() < spoken + timeout:
            if key in (getattr(runner, "_running_agents", None) or {}):
                seen = True
            elif seen or time.time() > start_by:
                break
            await asyncio.sleep(0.2)
        quiet_by = time.time() + 30                      # the reply is queued for speech as the run ends
        while time.time() < quiet_by and (session._say_queue or session.on_air is not None):
            await asyncio.sleep(0.2)
        await asyncio.sleep(0.5)
        return {"path": "voice-audio", "mode": "one_agent", "speech_s": round(spoken - t0, 1),
                "speech_end_unix": spoken, "turn_detected_s": round(turn_at - spoken, 2) if turn_at else None,
                "handled_in_call": local,
                "elapsed_after_speech_s": round(time.time() - spoken, 1),
                "said": [{"after_speech_s": round(t - spoken, 2), "text": s} for t, s in session.said if t >= spoken],
                **self._reply_since(source, spoken)}


def _log_test_turn(start: float, text: str, args: Dict[str, Any]) -> None:
    import json
    try:
        TEST_TURNS_LOG.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(TEST_TURNS_LOG, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(json.dumps({"start": start, "end": time.time(), "text": text, "turn": args.get("turn"),
                                "audio_path": args.get("audio_path")}) + "\n")
    except OSError:
        logger.warning("test hook: cannot write %s", TEST_TURNS_LOG, exc_info=True)


async def maybe_start(adapter: Any) -> Optional[DiscordTestHook]:
    """Start the hook once per adapter when ``discord.test_hook.enabled`` is set."""
    if getattr(adapter, "_test_hook", None) is not None:
        return adapter._test_hook
    try:
        from hermes_cli.config import read_raw_config
        cfg = ((read_raw_config() or {}).get("discord") or {}).get("test_hook") or {}
    except Exception:  # noqa: BLE001
        return None
    if not cfg.get("enabled"):
        return None
    hook = DiscordTestHook(adapter, int(cfg.get("port") or 8767))
    await hook.start()
    adapter._test_hook = hook
    return hook
