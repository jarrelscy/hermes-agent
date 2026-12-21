"""Discord voice as a Realtime client (``voice.mode: realtime``).

Unit tests for the audio plumbing, the background-task manager and the adapter
wiring, and end-to-end tests of ``RealtimeVoiceSession`` against
``realtime_mock_server`` (a stand-in that speaks fish_duplex's events): audio both
ways, interruption, a function call, and a background computer task whose progress
and result go back into the conversation.

The async tests use ``asyncio.run`` (pytest-asyncio is not required).
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from plugins.platforms.discord.realtime_voice import (
    DISCORD_RATE,
    FRAME_BYTES,
    NOTE_PREFIX,
    SILENCE_FRAME,
    InboundStream,
    RealtimeVoiceConfig,
    RealtimeVoiceSession,
    Resampler,
    StreamingAudioSource,
    VoiceTaskManager,
    mono_to_stereo,
    realtime_mode_enabled,
    stereo_to_mono,
)

sys.path.insert(0, str(Path(__file__).parent))
from realtime_mock_server import MockGatewayRelay, MockRealtimeServer  # noqa: E402


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def tone(hz: float, seconds: float, rate: int, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (amp * 32767 * np.sin(2 * np.pi * hz * t)).astype(np.int16)


def peak_hz(pcm: np.ndarray, rate: int) -> float:
    x = pcm.astype(np.float64)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return float(np.fft.rfftfreq(len(x), 1 / rate)[np.argmax(spec)])


def rms(pcm: np.ndarray) -> float:
    return float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2))) if len(pcm) else 0.0


class FakeDiscord:
    """Plays the user's part: Discord delivers 20 ms stereo frames only while someone talks,
    and drains the bot's audio source every 20 ms like discord.py's player."""

    def __init__(self, session: RealtimeVoiceSession, source: StreamingAudioSource) -> None:
        self.session, self.source = session, source
        self.played: list[tuple[float, bytes]] = []
        self._talk: list[np.ndarray] = []
        self._tasks: list[asyncio.Task] = []
        self.pushed: list[tuple[float, float]] = []          # (time pushed, frame rms)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._tasks = [asyncio.ensure_future(self._player())]
        self._thread = threading.Thread(target=self._mic, daemon=True)     # discord.py's socket-reader thread
        self._thread.start()

    async def stop(self) -> None:
        self._stop.set()
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        if self._thread is not None:
            self._thread.join(1)

    def say(self, hz: float, seconds: float) -> None:
        self._talk.append(tone(hz, seconds, DISCORD_RATE, 0.4))

    def _mic(self) -> None:
        t0, n = time.monotonic(), 0
        while not self._stop.is_set():
            n += 1
            time.sleep(max(0.0, t0 + n * 0.02 - time.monotonic()))
            if self._talk:                              # Discord sends packets only while someone talks
                pcm = self._talk[0]
                frame, self._talk[0] = pcm[:960], pcm[960:]
                if not len(self._talk[0]):
                    self._talk.pop(0)
                self.pushed.append((time.monotonic(), rms(frame)))
                self.session.push_user_audio(1234, 42, mono_to_stereo(frame))

    async def _player(self) -> None:
        t0, n = time.monotonic(), 0
        while True:
            n += 1
            await asyncio.sleep(max(0.0, t0 + n * 0.02 - time.monotonic()))
            self.played.append((time.monotonic(), self.source.read()))

    def audible(self, since: float = 0.0) -> np.ndarray:
        frames = [f for t, f in self.played if t >= since and f != SILENCE_FRAME]
        return stereo_to_mono(b"".join(frames)) if frames else np.zeros(0, dtype=np.int16)


async def wait_for(cond, timeout: float = 10.0, step: float = 0.02) -> None:
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(step)


def make_session(server, runner=None, rate: int = 24000, **cfg):
    cfg.setdefault("api_key_env", "")
    config = RealtimeVoiceConfig(url=server.url, sample_rate=rate, **cfg)
    source = StreamingAudioSource()
    notes: list[str] = []
    holder: dict = {}

    async def on_event(task, kind, text):
        await holder["session"].task_event(task, kind, text)

    async def notify(text):
        notes.append(text)

    tasks = VoiceTaskManager(runner, on_event, max_tasks=config.max_tasks, timeout_s=config.task_timeout_s)
    session = RealtimeVoiceSession(config, source, tasks, notify_text=notify, allow_user=lambda uid: uid == 42,
                                   name="test")
    holder["session"] = session
    return session, source, tasks, notes


# ---------------------------------------------------------------------------
# unit: audio plumbing
# ---------------------------------------------------------------------------

class TestAudio:
    def test_stereo_mono_round_trip(self):
        mono = tone(500, 0.1, DISCORD_RATE)
        assert np.array_equal(stereo_to_mono(mono_to_stereo(mono)), mono)

    @pytest.mark.parametrize("rate", [24000, 16000])
    def test_resampler_keeps_the_tone_and_has_no_chunk_edges(self, rate):
        x = tone(1000, 1.0, DISCORD_RATE)
        whole = Resampler(DISCORD_RATE, rate).process(x)
        r = Resampler(DISCORD_RATE, rate)
        chunked = np.concatenate([r.process(x[i:i + 1920]) for i in range(0, len(x), 1920)])
        assert len(chunked) == len(whole) == len(x) * rate // DISCORD_RATE
        assert np.array_equal(chunked, whole)
        assert abs(peak_hz(whole, rate) - 1000) < 5
        back = Resampler(rate, DISCORD_RATE).process(whole)
        assert len(back) == len(x)
        assert abs(peak_hz(back, DISCORD_RATE) - 1000) < 5
        assert 0.8 < rms(back[2000:]) / rms(x[2000:]) < 1.2

    def test_resampler_passthrough(self):
        x = tone(300, 0.05, DISCORD_RATE)
        assert np.array_equal(Resampler(DISCORD_RATE, DISCORD_RATE).process(x), x)

    def test_inbound_stream_forwards_a_single_speaker_at_once(self):
        stream = InboundStream(hold_ms=15)
        woken = []
        stream.wake = lambda: woken.append(1)
        a = tone(300, 0.02, DISCORD_RATE)
        stream.push(1, 42, mono_to_stereo(a))
        assert woken                                       # the sender is woken by the packet itself
        pcm, arrivals, _ = stream.take(time.monotonic())
        assert np.array_equal(pcm, a) and len(arrivals) == 1
        assert stream.take(time.monotonic()) is None

    def test_inbound_stream_mixes_overlapping_speakers(self):
        stream = InboundStream(hold_ms=15)
        a, b = tone(300, 0.02, DISCORD_RATE), tone(500, 0.02, DISCORD_RATE)
        stream.push(1, 42, mono_to_stereo(a))
        stream.push(2, 7, mono_to_stereo(b))
        assert stream.take(time.monotonic()) is not None       # both had a frame: no waiting
        stream.push(1, 42, mono_to_stereo(a))                  # speaker 2 is active but its frame is not in yet
        assert stream.take(time.monotonic()) is None           # held, at most hold_ms
        stream.push(2, 7, mono_to_stereo(b))
        pcm, arrivals, _ = stream.take(time.monotonic())
        assert len(arrivals) == 2
        assert np.array_equal(pcm, (a.astype(np.int32) + b).clip(-32768, 32767).astype(np.int16))
        stream.push(1, 42, mono_to_stereo(a))
        time.sleep(0.02)
        assert stream.take(time.monotonic()) is not None       # the hold ran out: it goes alone
        stream.push(1, 42, mono_to_stereo(a))
        stream.push(2, 7, mono_to_stereo(b))
        pcm, _, heard = stream.take(time.monotonic(), allow=lambda uid: uid == 42)
        assert heard == [42]
        assert np.array_equal(pcm, a)                          # only allowed speakers are heard

    def test_inbound_stream_sums_and_clips(self):
        stream = InboundStream()
        loud = np.full(960, 30000, dtype=np.int16)
        stream.push(1, 1, mono_to_stereo(loud))
        stream.push(2, 2, mono_to_stereo(loud))
        assert stream.take(time.monotonic())[0].max() == 32767

    def test_streaming_source(self):
        src = StreamingAudioSource()
        assert src.read() == SILENCE_FRAME
        src.write(tone(440, 0.05, DISCORD_RATE))             # 2.5 frames
        frames = [src.read() for _ in range(4)]
        assert all(len(f) == FRAME_BYTES for f in frames)
        assert frames[0] != SILENCE_FRAME and frames[3] == SILENCE_FRAME
        src.write(tone(440, 1.0, DISCORD_RATE))
        assert src.buffered_ms == pytest.approx(1000, abs=1)
        assert src.clear() == DISCORD_RATE
        assert src.read() == SILENCE_FRAME


class TestConfig:
    def test_mode_switch(self):
        assert not realtime_mode_enabled({})
        assert not realtime_mode_enabled({"mode": "stt"})
        assert realtime_mode_enabled({"mode": "Realtime"})

    def test_from_voice_config(self, tmp_path):
        f = tmp_path / "instr.txt"
        f.write_text("Be brief.")
        cfg = RealtimeVoiceConfig.from_voice_config({
            "mode": "realtime", "realtime_url": "ws://h:1/v1/realtime",
            "realtime": {"sample_rate": "24000", "mirror_to_text": "false", "progress_interval_s": 5,
                         "instructions_file": str(f), "bogus": 1},
        })
        assert cfg.url == "ws://h:1/v1/realtime"
        assert cfg.sample_rate == 24000 and cfg.mirror_to_text is False and cfg.progress_interval_s == 5.0
        assert cfg.instructions == "Be brief."

    def test_bad_rate_falls_back(self):
        assert RealtimeVoiceConfig.from_voice_config({"realtime": {"sample_rate": 44100}}).sample_rate == 24000


# ---------------------------------------------------------------------------
# unit: background tasks
# ---------------------------------------------------------------------------

class TestTaskManager:
    def test_start_progress_finish(self):
        events = []

        async def runner(instruction, task_id, on_progress, set_agent):
            on_progress("tool", "computer_use screenshot")
            await asyncio.sleep(0.05)
            return f"done: {instruction}"

        async def on_event(task, kind, text):
            events.append((task.id, kind, text))

        async def main():
            mgr = VoiceTaskManager(runner, on_event)
            task = mgr.start("open the calendar")
            await task.future
            return mgr, task

        mgr, task = asyncio.run(main())
        assert task.status == "done" and task.result == "done: open the calendar" and task.steps == 1
        assert [k for _, k, _ in events] == ["started", "progress", "finished"]
        assert mgr.get("1") is task and mgr.get(None) is task

    def test_cancel_interrupts_the_agent(self):
        agent = MagicMock()

        async def runner(instruction, task_id, on_progress, set_agent):
            set_agent(agent)
            await asyncio.sleep(10)
            return "never"

        async def main():
            mgr = VoiceTaskManager(runner, lambda *a: asyncio.sleep(0))
            task = mgr.start("long job")
            await asyncio.sleep(0.05)
            mgr.cancel(task.id)
            await asyncio.gather(task.future, return_exceptions=True)
            return task

        task = asyncio.run(main())
        assert task.status == "cancelled"
        agent.interrupt.assert_called_once()

    def test_limits_timeout_and_failure(self):
        async def slow(instruction, task_id, on_progress, set_agent):
            await asyncio.sleep(10)

        async def broken(instruction, task_id, on_progress, set_agent):
            raise RuntimeError("no provider")

        async def main():
            mgr = VoiceTaskManager(slow, lambda *a: asyncio.sleep(0), max_tasks=1, timeout_s=0.1)
            t = mgr.start("a")
            with pytest.raises(RuntimeError):
                mgr.start("b")
            with pytest.raises(ValueError):
                VoiceTaskManager(slow, lambda *a: asyncio.sleep(0)).start("  ")
            await t.future
            mgr2 = VoiceTaskManager(broken, lambda *a: asyncio.sleep(0))
            t2 = mgr2.start("c")
            await t2.future
            return t, t2

        t, t2 = asyncio.run(main())
        assert t.status == "failed" and "timed out" in t.error
        assert t2.status == "failed" and t2.error == "no provider"


# ---------------------------------------------------------------------------
# unit: adapter wiring
# ---------------------------------------------------------------------------

class TestAdapterWiring:
    def test_receiver_sends_frames_to_the_sink(self):
        from plugins.platforms.discord.adapter import VoiceReceiver

        receiver = VoiceReceiver.__new__(VoiceReceiver)
        receiver._frame_sink = None
        receiver.set_frame_sink(lambda *a: None)
        assert receiver._frame_sink is not None
        receiver.set_frame_sink(None)
        assert receiver._frame_sink is None

    def test_play_in_voice_channel_is_skipped_in_realtime_mode(self):
        from plugins.platforms.discord.adapter import DiscordAdapter

        adapter = DiscordAdapter.__new__(DiscordAdapter)
        vc = MagicMock()
        vc.is_connected.return_value = True
        adapter._voice_clients = {1: vc}
        adapter._voice_realtime = {1: object()}
        assert asyncio.run(adapter.play_in_voice_channel(1, "/nonexistent.mp3")) is True
        vc.play.assert_not_called()

    def test_realtime_config_only_when_mode_is_realtime(self, monkeypatch):
        import hermes_cli.config as hc
        from plugins.platforms.discord.adapter import DiscordAdapter

        adapter = DiscordAdapter.__new__(DiscordAdapter)
        monkeypatch.setattr(hc, "read_raw_config", lambda: {"voice": {"stay_connected": True}})
        assert adapter._realtime_voice_config() is None
        monkeypatch.setattr(hc, "read_raw_config", lambda: {"voice": {"mode": "realtime",
                                                                      "realtime_url": "ws://x/v1/realtime"}})
        cfg = adapter._realtime_voice_config()
        assert cfg is not None and cfg.url == "ws://x/v1/realtime"

    def test_join_in_realtime_mode_starts_the_session_not_the_stt_loop(self, monkeypatch):
        from plugins.platforms.discord import adapter as mod

        adapter = mod.DiscordAdapter.__new__(mod.DiscordAdapter)
        adapter._client = MagicMock()
        adapter._voice_clients, adapter._voice_locks, adapter._voice_timeout_tasks = {}, {}, {}
        adapter._voice_receivers, adapter._voice_listen_tasks, adapter._voice_mixers = {}, {}, {}
        adapter._voice_realtime, adapter._voice_realtime_sources, adapter._voice_realtime_tasks = {}, {}, {}
        adapter._voice_text_channels, adapter._voice_sources = {}, {}
        adapter._allowed_user_ids = set()
        adapter._voice_fx_cfg = {"enabled": True}
        monkeypatch.setattr(mod.DiscordAdapter, "name", "discord", raising=False)
        adapter.gateway_runner = None
        monkeypatch.setattr(mod, "DISCORD_AVAILABLE", True)
        monkeypatch.setattr(adapter, "_reset_voice_timeout", lambda gid: None)
        monkeypatch.setattr(adapter, "_realtime_voice_config",
                            lambda: RealtimeVoiceConfig(url="ws://127.0.0.1:9/v1/realtime"))
        started = {}

        class FakeReceiver:
            def __init__(self, vc, allowed_user_ids=None):
                self.sink = None

            def set_frame_sink(self, sink):
                self.sink = sink

            def start(self):
                started["receiver"] = self

            def stop(self):
                started["stopped"] = True

        monkeypatch.setattr(mod, "VoiceReceiver", FakeReceiver)
        vc = MagicMock()
        vc.is_playing.return_value = False
        channel = MagicMock()
        channel.guild.id = 5

        async def connect():
            return vc
        channel.connect = connect

        async def main():
            ok = await adapter.join_voice_channel(channel)
            session = adapter._voice_realtime[5]
            assert started["receiver"].sink == session.push_user_audio
            await adapter._teardown_voice_state(5, force=True)
            return ok, session

        ok, session = asyncio.run(main())
        assert ok
        assert vc.play.call_args[0][0] is not None                       # the streaming source
        assert 5 not in adapter._voice_listen_tasks                       # no STT loop
        assert 5 not in adapter._voice_mixers
        assert session.closed and 5 not in adapter._voice_realtime
        assert 5 in adapter._voice_realtime_tasks                         # tasks outlive the connection


# ---------------------------------------------------------------------------
# end to end, against the mock Realtime server
# ---------------------------------------------------------------------------

def run(coro):
    return asyncio.run(asyncio.wait_for(coro, 60))


class TestAgainstMockServer:
    @pytest.mark.parametrize("rate", [24000, 48000])
    def test_audio_round_trip(self, rate):
        async def main():
            server = await MockRealtimeServer(replies=[[("say", 1.0, "Hello there.")]], tone_hz=440).start()
            session, source, _, _ = make_session(server, rate=rate)
            discord = FakeDiscord(session, source)
            await session.start()
            await wait_for(session.connected.is_set)
            discord.start()
            t0 = time.monotonic()
            await asyncio.sleep(0.3)
            discord.say(300, 0.6)
            await wait_for(lambda: server.emitted("response.done"), 10)
            await asyncio.sleep(0.3)
            elapsed = time.monotonic() - t0
            mock = server.sessions[0]
            await discord.stop()
            await session.stop()
            await server.stop()
            return mock, discord, elapsed

        mock, discord, elapsed = run(main())
        assert mock.in_rate == rate and mock.out_rate == rate
        heard = np.concatenate(mock.audio_in)
        # the session clock: audio, silence included, streamed continuously in real time
        assert mock.received / rate == pytest.approx(elapsed, abs=0.25)
        loud = heard[np.abs(heard) > 3000]
        assert len(loud) > 0.3 * rate
        speech = heard[np.argmax(np.abs(heard) > 3000):][: int(0.5 * rate)]
        assert abs(peak_hz(speech, rate) - 300) < 10
        played = discord.audible()
        assert len(played) / DISCORD_RATE == pytest.approx(1.0, abs=0.1)
        assert abs(peak_hz(played, DISCORD_RATE) - 440) < 10

    def test_interruption_stops_playback_at_once(self):
        async def main():
            server = await MockRealtimeServer(replies=[[("say", 4.0, "A long story " * 5)],
                                                [("say", 0.3, "Sure.")]]).start()
            session, source, _, _ = make_session(server)
            discord = FakeDiscord(session, source)
            interrupted_at = {}
            original = session._interrupted

            async def spy(event=None):
                await original(event)
                interrupted_at.setdefault("t", time.monotonic())
            session._interrupted = spy
            await session.start()
            await wait_for(session.connected.is_set)
            discord.start()
            discord.say(300, 0.5)
            await wait_for(lambda: len(discord.audible()) > 0.8 * DISCORD_RATE, 10)
            # make sure the client holds some audio in hand, as it would with any network lead
            await wait_for(lambda: source.buffered_ms > 0, 5, 0.001)
            interrupted_at.clear()
            discord.say(300, 0.6)                                     # barge in
            await wait_for(lambda: "t" in interrupted_at, 5)
            assert source.buffered_ms == 0
            await asyncio.sleep(1.5)
            await discord.stop()
            await session.stop()
            await server.stop()
            return server, discord, interrupted_at["t"]

        server, discord, t_int = run(main())
        cancelled = [e for e in server.emitted("response.done") if e["response"]["status"] == "cancelled"]
        assert cancelled and cancelled[0]["response"]["status_details"]["reason"] == "turn_detected"
        # nothing of the cut-off reply is played after the interruption (one frame may be in flight);
        # what is heard next is the reply to the new turn
        next_reply_t = server.emitted("response.created")[1]["_t"]
        gap = [f for t, f in discord.played if t_int + 0.021 < t < next_reply_t and f != SILENCE_FRAME]
        assert not gap
        assert len(discord.audible(since=t_int + 0.021)) / DISCORD_RATE == pytest.approx(0.3, abs=0.05)
        assert len(discord.audible()) / DISCORD_RATE < 2.5
        trunc = server.sent("conversation.item.truncate")
        assert trunc and 500 < trunc[0]["audio_end_ms"] < 2500

    def test_function_call(self):
        async def main():
            server = await MockRealtimeServer(replies=[[("call", "list_tasks", {}), ("say", 0.3, "No tasks running.")]]).start()
            session, source, _, _ = make_session(server)
            discord = FakeDiscord(session, source)
            await session.start()
            await wait_for(session.connected.is_set)
            discord.start()
            discord.say(300, 0.5)
            await wait_for(lambda: server.emitted("response.output_audio_transcript.done"), 10)
            await asyncio.sleep(0.2)
            await discord.stop()
            await session.stop()
            await server.stop()
            return server

        server = run(main())
        call = [e for e in server.emitted("response.output_item.done") if e["item"]["type"] == "function_call"][0]
        outputs = [e for e in server.sent("conversation.item.create") if e["item"]["type"] == "function_call_output"]
        assert outputs[0]["item"]["call_id"] == call["item"]["call_id"]
        assert json.loads(outputs[0]["item"]["output"]) == {"tasks": []}
        assert server.sent("response.create")                       # the standard follow-up
        assert server.replies_started == 1                           # ignored: the turn went on by itself
        assert server.emitted("response.output_audio_transcript.done")[0]["transcript"] == "No tasks running."
        update = server.sent("session.update")[0]["session"]
        assert {t["name"] for t in update["tools"]} == {"do_in_thread", "task_status", "cancel_task", "list_tasks",
                                                        "answer_approval"}

    def test_background_computer_task_reports_back(self):
        agent = MagicMock()

        async def runner(instruction, task_id, on_progress, set_agent):
            set_agent(agent)
            for step in ("computer_use screenshot", "computer_use left_click: Weather", "computer_use screenshot"):
                await asyncio.sleep(0.3)
                on_progress("tool", step)
            await asyncio.sleep(0.3)
            return "It is 24 degrees and sunny in Sydney."

        async def main():
            server = await MockRealtimeServer(replies=[
                [("call", "do_in_thread", {"instruction": "Check the weather in Sydney"}),
                 ("say", 2.0, "On it, checking now.")],                 # still talking when the task ends
                [("say", 0.5, "It's 24 and sunny.")],
            ]).start()
            session, source, tasks, notes = make_session(server, runner=runner, progress_interval_s=0.2,
                                                         progress_speak_interval_s=0)
            discord = FakeDiscord(session, source)
            await session.start()
            await wait_for(session.connected.is_set)
            discord.start()
            discord.say(300, 0.5)
            await wait_for(lambda: server.replies_started >= 2, 15)
            await wait_for(lambda: len(server.emitted("response.output_audio_transcript.done")) >= 2, 10)
            await asyncio.sleep(0.2)
            await discord.stop()
            await session.stop()
            await server.stop()
            return server, tasks, notes

        server, tasks, notes = run(main())
        out = [e for e in server.sent("conversation.item.create") if e["item"]["type"] == "function_call_output"][0]
        assert json.loads(out["item"]["output"])["task_id"] == "t1"
        task = tasks.get("t1")
        assert task.status == "done" and task.steps == 3
        messages = [e["item"] for e in server.sent("conversation.item.create") if e["item"]["type"] == "message"]
        texts = [m["content"][0]["text"] for m in messages]
        assert all(t.startswith(NOTE_PREFIX) for t in texts) and all(m["role"] == "user" for m in messages)
        assert any("still running" in t for t in texts)                  # progress went in
        finished = [t for t in texts if "finished" in t]
        assert finished and "sunny" in finished[0]
        # the result was spoken only once the agent had finished talking: the response.create that
        # asked for it came after the first reply's last response.done
        note_t = next(e["_t"] for e in server.events_in
                      if e["type"] == "conversation.item.create" and "finished" in json.dumps(e))
        speak_t = [e["_t"] for e in server.sent("response.create") if e["_t"] > note_t][0]
        first_reply_done = [e["_t"] for e in server.emitted("response.done")][1]   # the call's response, then "On it"
        assert note_t < first_reply_done < speak_t
        reply2_history = server.history_at_reply[1]
        assert any("sunny" in (m.get("content") or "") for m in reply2_history)
        assert server.emitted("response.output_audio_transcript.done")[-1]["transcript"] == "It's 24 and sunny."
        assert not any("Voice" in n and ("started" in n or "sunny" in n) for n in notes)   # the thread shows them

    def test_reconnects(self):
        async def main():
            server = await MockRealtimeServer().start()
            session, source, tasks, _ = make_session(server, reconnect_min_s=0.1)
            await session.start()
            await wait_for(session.connected.is_set)
            await server.sessions[0].ws.close()
            await wait_for(lambda: len(server.sessions) == 2 and session.connected.is_set(), 10)
            await session.stop()
            await server.stop()
            return server

        server = run(main())
        assert len(server.sent("session.update")) == 2


# ---------------------------------------------------------------------------
# the gateway runner's side: a voice request is a message in the linked text thread
# ---------------------------------------------------------------------------

class TestRunnerTask:
    """A voice request goes into the linked text channel as a normal message from the speaker, and the
    thread's own reply comes back."""

    def _runner(self, sessions, db_messages):
        import gateway.run as gr

        class Store:
            def _generate_session_key(self, source):
                return f"agent:main:discord:channel:{source.chat_id}:{source.user_id}"

            def peek_session_id(self, key):
                return sessions.get(key)

        class DB:
            def get_messages(self, sid):
                return [m for m in db_messages if m["sid"] == sid]

        runner = gr.GatewayRunner.__new__(gr.GatewayRunner)
        runner.config = None
        runner.session_store = Store()
        runner._session_db = DB()
        sent, stopped = [], []

        class Adapter:
            _voice_text_channels = {5: 777}
            _voice_sources = {}
            _client = SimpleNamespace(
                get_channel=lambda cid: SimpleNamespace(name="general"),
                get_guild=lambda gid: SimpleNamespace(get_member=lambda uid: SimpleNamespace(display_name="Jarrel")))

            async def voice_message_to_thread(self, source, text):
                sent.append((source, text))
                fut = asyncio.get_running_loop().create_future()

                async def thread_works():
                    await asyncio.sleep(0.05)
                    db_messages.append({"sid": "20261115_chat", "role": "assistant", "timestamp": time.time(),
                                        "content": f"Done: {text}"})
                    fut.set_result(True)
                asyncio.ensure_future(thread_works())
                return fut

            async def voice_stop_thread(self, source):
                stopped.append(source.chat_id)

        return runner, Adapter(), sent, stopped

    def test_request_is_a_thread_message_and_the_thread_reply_comes_back(self):
        sessions = {"agent:main:discord:channel:777:42": "20261115_chat"}
        old = [{"sid": "20261115_chat", "role": "assistant", "timestamp": time.time() - 60, "content": "old reply"}]
        runner, adapter, sent, stopped = self._runner(sessions, old)
        handles = []

        async def main():
            reply = await runner.run_voice_realtime_task(adapter, 5, "Check the weather", "t1",
                                                         lambda *a: None, handles.append, speaker_id=42)
            handles[0].interrupt()
            await asyncio.sleep(0)
            return reply

        assert asyncio.run(main()) == "Done: Check the weather"
        source, text = sent[0]
        assert text == "Check the weather"
        assert (source.chat_id, source.user_id, source.user_name, source.chat_name) == ("777", "42", "Jarrel", "general")
        assert handles[-1] is None
        assert stopped == ["777"]                                     # cancelling sends /stop to the thread

    def test_tool_work_without_a_text_reply_is_not_reported_as_success(self):
        sessions = {"agent:main:discord:channel:777:42": "20261115_chat"}
        runner, adapter, sent, _ = self._runner(sessions, [])

        async def thread_works_silently(source, text):
            fut = asyncio.get_running_loop().create_future()
            adapter_msgs.append({"sid": "20261115_chat", "role": "assistant", "timestamp": time.time(),
                                 "content": "", "tool_calls": [{"function": {"name": "terminal"}}]})
            fut.set_result(True)
            return fut
        adapter_msgs = []
        runner._session_db = SimpleNamespace(get_messages=lambda sid: [m for m in adapter_msgs if m["sid"] == sid])
        adapter.voice_message_to_thread = thread_works_silently

        async def main():
            return await runner.run_voice_realtime_task(adapter, 5, "x", "t1", lambda *a: None, lambda a: None,
                                                        speaker_id=42)

        out = asyncio.run(main())
        assert "no reply" in out and "not confirmed" in out

    def test_request_the_thread_never_handled_fails(self):
        sessions = {"agent:main:discord:channel:777:42": "20261115_chat"}
        runner, adapter, sent, _ = self._runner(sessions, [])

        async def ignored(source, text):
            fut = asyncio.get_running_loop().create_future()
            fut.set_result(True)                      # e.g. refused as unauthorized: nothing in the session
            return fut
        adapter.voice_message_to_thread = ignored

        async def main():
            return await runner.run_voice_realtime_task(adapter, 5, "x", "t1", lambda *a: None, lambda a: None,
                                                        speaker_id=42)

        with pytest.raises(RuntimeError, match="not run"):
            asyncio.run(main())

    def test_unknown_speaker_is_refused_before_posting(self):
        runner, adapter, sent, _ = self._runner({}, [])

        async def main():
            return await runner.run_voice_realtime_task(adapter, 5, "x", "t1", lambda *a: None, lambda a: None)

        with pytest.raises(RuntimeError, match="who was speaking"):
            asyncio.run(main())
        assert sent == []


class TestThreadWaiters:
    """The adapter wakes a voice request only when the thread has nothing else queued."""

    def _adapter(self, pending):
        from plugins.platforms.discord.adapter import DiscordAdapter
        fake = SimpleNamespace(_voice_turn_waiters={}, _pending_messages=pending,
                               _text_batch_key=lambda event: event.key)
        return DiscordAdapter, fake

    def test_waits_while_its_message_is_queued(self):
        async def main():
            cls, fake = self._adapter({"k": object()})
            fut = asyncio.get_running_loop().create_future()
            fake._voice_turn_waiters["k"] = [fut]
            cls._resolve_voice_turn_waiters(fake, SimpleNamespace(key="k"))      # an earlier turn ended
            assert not fut.done()
            fake._pending_messages.clear()
            cls._resolve_voice_turn_waiters(fake, SimpleNamespace(key="other"))  # another chat
            assert not fut.done()
            cls._resolve_voice_turn_waiters(fake, SimpleNamespace(key="k"))      # its own turn ended
            assert fut.done() and "k" not in fake._voice_turn_waiters

        asyncio.run(main())


class TestSerialTasks:
    def test_second_task_waits_for_the_first(self):
        order, events = [], []

        async def runner(instruction, task_id, on_progress, set_agent):
            order.append(("start", task_id))
            await asyncio.sleep(0.1)
            order.append(("end", task_id))
            return task_id

        async def on_event(task, kind, text):
            events.append((task.id, kind, text))

        async def main():
            mgr = VoiceTaskManager(runner, on_event, serial=True)
            a = mgr.start("first")
            b = mgr.start("second")
            assert (a.status, b.status) == ("running", "queued")
            c = mgr.start("third")
            await asyncio.sleep(0.02)
            mgr.cancel(c.id)
            await asyncio.gather(a.future, b.future, c.future, return_exceptions=True)
            return a, b, c

        a, b, c = asyncio.run(main())
        assert order == [("start", "t1"), ("end", "t1"), ("start", "t2"), ("end", "t2")]
        assert (a.status, b.status, c.status) == ("done", "done", "cancelled")
        assert ("t2", "queued", "t1") in events and ("t3", "finished", "") in events


def test_requests_run_side_by_side_by_default():
    order = []

    async def runner(instruction, task_id, on_progress, set_agent):
        order.append(("start", task_id))
        await asyncio.sleep(0.05)
        order.append(("end", task_id))
        return task_id

    async def main():
        mgr = VoiceTaskManager(runner, lambda *a: asyncio.sleep(0))
        ts = [mgr.start(f"job {i}") for i in range(4)]
        assert all(t.status == "running" for t in ts)
        await asyncio.gather(*(t.future for t in ts))

    asyncio.run(main())
    assert [k for k, _ in order[:4]] == ["start"] * 4


def test_unreachable_server_is_reported_once():
    async def main():
        server = MockRealtimeServer()
        server.port = 9                                   # nothing listens there
        session, _, _, notes = make_session(server, reconnect_min_s=0.05, reconnect_max_s=0.05)
        await session.start()
        await asyncio.sleep(0.5)
        await session.stop()
        return notes

    notes = asyncio.run(main())
    assert len(notes) == 1 and "not reachable" in notes[0]


# ---------------------------------------------------------------------------
# through the gateway relay (:8030): auth, streaming, latency
# ---------------------------------------------------------------------------

SECRET = "sk-test-not-a-real-key-123"


class TestApiKey:
    def test_env_then_file(self, tmp_path, monkeypatch):
        monkeypatch.delenv("VLLM_API_KEY", raising=False)
        assert RealtimeVoiceConfig().api_key() == ""
        bare = tmp_path / "key"
        bare.write_text(SECRET + "\n")
        assert RealtimeVoiceConfig(api_key_file=str(bare)).api_key() == SECRET
        dotenv = tmp_path / ".env"
        dotenv.write_text(f"# comment\nOTHER=x\nexport VLLM_API_KEY='{SECRET}'\nHA_TOKEN=y\n")
        assert RealtimeVoiceConfig(api_key_file=str(dotenv)).api_key() == SECRET
        monkeypatch.setenv("VLLM_API_KEY", "from-env")
        assert RealtimeVoiceConfig(api_key_file=str(dotenv)).api_key() == "from-env"

    def test_default_url_is_the_gateway_relay(self):
        assert RealtimeVoiceConfig().url == "ws://127.0.0.1:8030/v1/realtime"
        assert RealtimeVoiceConfig.from_voice_config({"mode": "realtime"}).url.endswith(":8030/v1/realtime")


def test_relay_rejects_a_missing_key_and_the_key_is_never_logged(tmp_path, caplog):
    import logging

    async def main():
        server = await MockRealtimeServer().start()
        relay = await MockGatewayRelay(server.url, SECRET).start()
        bad, _, _, notes = make_session(relay, reconnect_min_s=5)
        await bad.start()
        await wait_for(lambda: relay.rejected, 5)
        await bad.stop()
        keyfile = tmp_path / ".env"
        keyfile.write_text(f"VLLM_API_KEY={SECRET}\n")
        good, _, _, _ = make_session(relay, api_key_env="VLLM_API_KEY", api_key_file=str(keyfile))
        await good.start()
        await wait_for(good.connected.is_set, 5)
        await wait_for(lambda: server.sent("session.update"), 5)
        await good.stop()
        await relay.stop()
        await server.stop()
        return notes

    with caplog.at_level(logging.DEBUG):
        notes = asyncio.run(asyncio.wait_for(main(), 30))
    assert notes and "not reachable" in notes[0]
    assert SECRET not in caplog.text and all(SECRET not in n for n in notes)


class TestStreamingThroughRelay:
    def test_audio_is_streamed_as_it_arrives(self, tmp_path, monkeypatch):
        """Discord frames reach the relay (where STREAM_AUDIO tees them into the encoder) within a few ms, in
        20-40 ms appends, with silence filling the gaps so the stream keeps pace with real time."""
        monkeypatch.setenv("VLLM_API_KEY", SECRET)

        async def main():
            server = await MockRealtimeServer(replies=[[("say", 0.6, "Sure.")]]).start()
            relay = await MockGatewayRelay(server.url, SECRET).start()
            session, source, _, notes = make_session(relay, rate=24000, api_key_env="VLLM_API_KEY", debug=True)
            discord = FakeDiscord(session, source)
            await session.start()
            await wait_for(session.connected.is_set, 5)
            discord.start()
            t0 = time.monotonic()
            await asyncio.sleep(1.0)                                  # silence first: Discord sends nothing
            discord.say(300, 1.0)
            await wait_for(lambda: session.turns, 10)
            await asyncio.sleep(0.5)
            elapsed = time.monotonic() - t0
            await discord.stop()
            await session.stop()
            await relay.stop()
            await server.stop()
            return session, relay, discord, notes, t0, elapsed

        session, relay, discord, notes, t0, elapsed = asyncio.run(asyncio.wait_for(main(), 60))
        rate = relay.rate
        appends = [(t, n, lvl) for t, n, lvl in relay.appends if t >= t0]
        sizes_ms = [n * 1000 / rate for _, n, _ in appends]
        assert max(sizes_ms) <= 40.0 + 1e-6 and min(sizes_ms) >= 20.0 - 1e-6
        # continuity: the stream keeps pace with real time, silence included
        total = sum(n for _, n, _ in appends) / rate
        assert abs(total - elapsed) < 0.15, (total, elapsed)
        gaps = np.diff([t for t, _, _ in appends])
        assert gaps.max() < 0.1
        # latency: a frame pushed by the socket thread is on the relay within 60 ms (per frame, matched in order)
        speech_pushes = [t for t, level in discord.pushed if level > 1000]
        speech_arrivals = [t for t, _, level in appends if level > 1000]
        assert len(speech_arrivals) >= len(speech_pushes) - 1
        delays = np.array([a - p for p, a in zip(speech_pushes, speech_arrivals)]) * 1000
        assert np.percentile(delays, 95) < 60, delays
        sp = session.send_latency.summary()
        assert sp["n"] >= 40 and sp["p95"] < 60, sp
        # per-turn latency record, logged and posted in debug mode
        turn = session.turns[0]
        for key in ("speech_end_to_stopped_ms", "stopped_to_first_delta_ms", "first_delta_to_played_ms",
                    "speech_end_to_played_ms"):
            assert turn[key] is not None and turn[key] >= 0, (key, turn)
        assert turn["first_delta_to_played_ms"] <= 40
        assert any(n.startswith("**[Voice latency]** turn 1") for n in notes)
        print(f"\npush->relay ms p50 {np.percentile(delays, 50):.1f} p95 {np.percentile(delays, 95):.1f} "
              f"max {delays.max():.1f}; send path {sp}; appends {min(sizes_ms):.0f}-{max(sizes_ms):.0f} ms, "
              f"max gap {gaps.max() * 1000:.0f} ms; stream {total:.2f} s vs wall {elapsed:.2f} s; turn {turn}")

    def test_barge_in_cuts_within_one_frame_and_leaks_nothing(self):
        async def main():
            server = await MockRealtimeServer(replies=[[("say", 4.0, "A long story.")],
                                                       [("say", 0.3, "Sure.")]]).start()
            session, source, _, _ = make_session(server)
            discord = FakeDiscord(session, source)
            cut_at = {}
            original = source.clear

            def spy_clear():
                n = original()
                if n:
                    cut_at.setdefault("t", time.monotonic())
                return n
            source.clear = spy_clear
            await session.start()
            await wait_for(session.connected.is_set)
            discord.start()
            discord.say(300, 0.5)
            await wait_for(lambda: len(discord.audible()) > 1.0 * DISCORD_RATE, 10)
            discord.say(300, 0.6)
            await wait_for(lambda: "t" in cut_at, 5)
            await wait_for(lambda: len(server.emitted("response.created")) >= 2, 5)
            await asyncio.sleep(0.8)
            await discord.stop()
            await session.stop()
            await server.stop()
            return server, discord, session, cut_at["t"]

        server, discord, session, t_cut = asyncio.run(asyncio.wait_for(main(), 60))
        started_rx = [e for e in server.emitted("input_audio_buffer.speech_started")][-1]["_t"]
        # the cut happens on the first of response.done(cancelled) / speech_started, i.e. no later than the latter
        # reaches us (localhost: < 5 ms after the server sent it)
        assert t_cut - started_rx < 0.005
        # every frame the player reads after the cut, until the next reply starts, is silence: at most the frame
        # already handed to the encoder (20 ms) goes out
        next_reply = server.emitted("response.created")[-1]["_t"]
        after = [(t, f) for t, f in discord.played if t_cut < t < next_reply]
        assert after and all(f == SILENCE_FRAME for _, f in after)
        assert session.last_barge_in["playback_cut_ms"] is not None
        assert session.last_barge_in["playback_cut_ms"] < 5


class TestVoiceSteer:
    def test_voice_thread_message_steers_a_busy_session(self):
        from gateway.platforms.base import MessageEvent
        assert MessageEvent(text="x").steer_when_busy is False
        src = open("plugins/platforms/discord/adapter.py").read()
        assert "steer_when_busy=True" in src

    def test_instructions_speak_as_hermes(self):
        from plugins.platforms.discord import realtime_voice as rv
        text = rv.DEFAULT_INSTRUCTIONS
        assert "first person" in text
        assert "You cannot do any work yourself" not in text
        assert "do_in_thread" in text


# ---------------------------------------------------------------------------
# approvals answered by voice
# ---------------------------------------------------------------------------

def _offline_session(answer=None, **cfg):
    """A session that never connects: notes land in the backlog."""
    config = RealtimeVoiceConfig(url="ws://127.0.0.1:9/v1/realtime", api_key_env="", **cfg)
    tasks = VoiceTaskManager(None, lambda *a: asyncio.sleep(0))
    return RealtimeVoiceSession(config, StreamingAudioSource(), tasks, answer_approval=answer, name="t")


class TestVoiceApprovalSession:
    def test_answer_approval_tool_is_offered_and_instructions_forbid_self_approval(self):
        from plugins.platforms.discord import realtime_voice as rv
        names = [t["name"] for t in rv.TOOLS]
        assert "answer_approval" in names
        tool = next(t for t in rv.TOOLS if t["name"] == "answer_approval")
        assert tool["parameters"]["properties"]["choice"]["enum"] == ["once", "session", "deny"]
        text = rv.APPROVAL_INSTRUCTIONS
        assert "answer_approval" in text and "Never" in text

    def test_instructions_sent_to_the_server_include_the_approval_rules(self):
        async def main():
            server = await MockRealtimeServer(replies=[]).start()
            session, _, _, _ = make_session(server, instructions="Custom prompt.")
            await session.start()
            await wait_for(lambda: server.sessions and "answer_approval" in server.sessions[0].instructions)
            mock = server.sessions[0]
            await session.stop()
            await server.stop()
            return mock

        mock = run(main())
        assert mock.instructions.startswith("Custom prompt.")
        assert any(t.get("name") == "answer_approval" for t in mock.tools)

    def test_approval_request_becomes_a_spoken_note(self):
        async def main():
            session = _offline_session()
            await session.approval_requested("a1", "Allow access to Slack?", "MCP server windows_pc asks for consent")
            return session

        session = run(main())
        assert session._speak_pending
        note = session._note_backlog[-1]
        assert note.startswith("[Approval needed] a1")
        assert "Slack" in note and "windows_pc" in note

    def test_answer_refused_until_the_user_has_spoken(self):
        calls = []

        async def answer(aid, choice, speaker):
            calls.append((aid, choice, speaker))
            return {"ok": True}

        async def main():
            session = _offline_session(answer)
            await session.approval_requested("a1", "rm -rf /tmp/x", "dangerous")
            before = await session.call_tool("answer_approval", {"choice": "once"})
            await session._interrupted()            # the user takes the floor and answers
            session.last_speaker_id = 42
            after = await session.call_tool("answer_approval", {"choice": "once"})
            again = await session.call_tool("answer_approval", {"choice": "once"})
            return before, after, again

        before, after, again = run(main())
        assert "error" in before
        assert calls == [("a1", "once", 42)]
        assert after.get("ok") is True
        assert "error" in again                    # nothing pending any more

    def test_unclear_or_permanent_choice_is_refused(self):
        calls = []

        async def answer(aid, choice, speaker):
            calls.append(choice)
            return {"ok": True}

        async def main():
            session = _offline_session(answer)
            await session.approval_requested("a1", "x", "y")
            await session._interrupted()
            out = [await session.call_tool("answer_approval", {"choice": c}) for c in ("always", "maybe", "")]
            return out

        out = run(main())
        assert all("error" in o for o in out)
        assert calls == []

    def test_no_pending_approval_is_an_error(self):
        async def main():
            session = _offline_session(lambda *a: asyncio.sleep(0, {"ok": True}))
            await session._interrupted()
            return await session.call_tool("answer_approval", {"choice": "deny"})

        assert "error" in run(main())

    def test_approval_closed_elsewhere_is_noted_and_forgotten(self):
        async def main():
            session = _offline_session()
            await session.approval_requested("a1", "x", "y")
            await session.approval_closed("a1", "approved with the button")
            return session

        session = run(main())
        assert "a1" not in session.approvals
        assert "approved with the button" in session._note_backlog[-1]


def _voice_adapter(monkeypatch, require_admin=False, admins=()):
    from plugins.platforms.discord import adapter as mod

    adapter = mod.DiscordAdapter.__new__(mod.DiscordAdapter)
    adapter._voice_text_channels = {5: 777}
    adapter._voice_approvals = {}
    adapter._voice_approval_seq = 0
    announced = []

    class FakeSession:
        async def approval_requested(self, aid, what, why):
            announced.append(("req", aid, what, why))

        async def approval_closed(self, aid, outcome):
            announced.append(("closed", aid, outcome))

    adapter._voice_realtime = {5: FakeSession()}
    view = SimpleNamespace(resolved=False, require_admin=require_admin, admin_user_ids=set(admins),
                           session_key="agent:main:discord:thread:777", children=[SimpleNamespace(disabled=False)],
                           _message=None)
    return adapter, view, announced


class TestVoiceApprovalAdapter:
    def test_approval_in_the_voice_thread_is_announced(self, monkeypatch):
        adapter, view, announced = _voice_adapter(monkeypatch)
        run(adapter._voice_announce_approval("777", view.session_key, "Allow Slack?", "consent", view))
        assert announced == [("req", "a1", "Allow Slack?", "consent")]
        assert adapter._voice_approvals["a1"]["view"] is view

    def test_approval_in_another_channel_is_not_announced(self, monkeypatch):
        adapter, view, announced = _voice_adapter(monkeypatch)
        run(adapter._voice_announce_approval("999", view.session_key, "x", "y", view))
        assert announced == [] and adapter._voice_approvals == {}

    def test_voice_answer_resolves_like_the_button(self, monkeypatch):
        import tools.approval as ap
        adapter, view, _ = _voice_adapter(monkeypatch)
        resolved = []
        monkeypatch.setattr(ap, "resolve_gateway_approval",
                            lambda key, choice, **kw: resolved.append((key, choice)) or 1)
        run(adapter._voice_announce_approval("777", view.session_key, "x", "y", view))
        out = run(adapter.voice_answer_approval("a1", "session", 42))
        assert out.get("ok") is True
        assert resolved == [(view.session_key, "session")]
        assert view.resolved and all(c.disabled for c in view.children)
        # a second answer (or a late button click) does nothing
        out2 = run(adapter.voice_answer_approval("a1", "once", 42))
        assert "error" in out2 and len(resolved) == 1

    def test_voice_answer_on_an_already_clicked_prompt_does_nothing(self, monkeypatch):
        import tools.approval as ap
        adapter, view, _ = _voice_adapter(monkeypatch)
        resolved = []
        monkeypatch.setattr(ap, "resolve_gateway_approval",
                            lambda key, choice, **kw: resolved.append((key, choice)) or 1)
        run(adapter._voice_announce_approval("777", view.session_key, "x", "y", view))
        view.resolved = True
        assert "error" in run(adapter.voice_answer_approval("a1", "once", 42))
        assert resolved == []

    def test_admin_gate_applies_to_the_speaker(self, monkeypatch):
        import tools.approval as ap
        adapter, view, _ = _voice_adapter(monkeypatch, require_admin=True, admins={"7"})
        resolved = []
        monkeypatch.setattr(ap, "resolve_gateway_approval",
                            lambda key, choice, **kw: resolved.append((key, choice)) or 1)
        run(adapter._voice_announce_approval("777", view.session_key, "x", "y", view))
        assert "error" in run(adapter.voice_answer_approval("a1", "once", 42))
        assert resolved == [] and not view.resolved
        assert run(adapter.voice_answer_approval("a1", "once", 7)).get("ok") is True

    def test_later_approval_must_wait_for_the_earlier_one(self, monkeypatch):
        import tools.approval as ap
        adapter, view, _ = _voice_adapter(monkeypatch)
        view2 = SimpleNamespace(**{**vars(view), "children": [SimpleNamespace(disabled=False)]})
        resolved = []
        monkeypatch.setattr(ap, "resolve_gateway_approval",
                            lambda key, choice, **kw: resolved.append((key, choice)) or 1)
        run(adapter._voice_announce_approval("777", view.session_key, "x", "y", view))
        run(adapter._voice_announce_approval("777", view.session_key, "x2", "y2", view2))
        assert "error" in run(adapter.voice_answer_approval("a2", "once", 42))
        assert resolved == []

    def test_button_click_closes_the_voice_approval(self, monkeypatch):
        adapter, view, announced = _voice_adapter(monkeypatch)
        run(adapter._voice_announce_approval("777", view.session_key, "x", "y", view))
        run(view._voice_on_resolved("Approved once"))
        assert announced[-1] == ("closed", "a1", "Approved once")
        assert "a1" not in adapter._voice_approvals

    def test_realtime_session_gets_the_answer_callback(self):
        src = open("plugins/platforms/discord/adapter.py").read()
        assert "answer_approval=" in src and "_voice_announce_approval(" in src


class TestSsrcInference:
    """An unmapped SSRC is only attributed to the allowed user when nobody else could be speaking."""

    def _receiver(self, member_ids, allowed):
        from plugins.platforms.discord.adapter import VoiceReceiver

        r = VoiceReceiver.__new__(VoiceReceiver)
        r._vc = SimpleNamespace(user=SimpleNamespace(id=1),
                                channel=SimpleNamespace(members=[SimpleNamespace(id=i) for i in member_ids]))
        r._allowed_user_ids = set(allowed)
        r._ssrc_to_user = {}
        r._lock = threading.Lock()
        return r

    def test_sole_member_who_is_allowed_is_inferred(self):
        r = self._receiver([1, 42], {"42"})
        assert r._infer_user_for_ssrc(99) == 42
        assert r._ssrc_to_user[99] == 42

    def test_no_inference_when_a_stranger_is_in_the_call(self):
        r = self._receiver([1, 42, 666], {"42"})
        assert r._infer_user_for_ssrc(99) == 0
        assert 99 not in r._ssrc_to_user

    def test_no_inference_with_several_members_and_no_allowlist(self):
        r = self._receiver([1, 42, 666], set())
        assert r._infer_user_for_ssrc(99) == 0

    def test_no_inference_when_two_allowed_users_are_present(self):
        r = self._receiver([1, 42, 43], {"42", "43"})
        assert r._infer_user_for_ssrc(99) == 0


class TestVoiceScreenContext:
    """voice.realtime.screen_context: the request arrives with a screenshot of the user's foreground window."""

    def _runner(self, ctx):
        import gateway.run as gr
        runner = gr.GatewayRunner.__new__(gr.GatewayRunner)
        runner.config = None
        runner.session_store = SimpleNamespace(_generate_session_key=lambda s: "k", peek_session_id=lambda k: "sid")
        db = []
        runner._session_db = SimpleNamespace(get_messages=lambda sid: db)
        sent = []

        class Adapter:
            _voice_text_channels = {5: 777}
            _voice_sources = {}
            _client = SimpleNamespace(get_channel=lambda cid: SimpleNamespace(name="general"),
                                      get_guild=lambda gid: SimpleNamespace(get_member=lambda uid: None))

            async def voice_message_to_thread(self, source, text, media=None):
                sent.append((text, media))
                db.append({"role": "assistant", "content": "ok", "timestamp": time.time() + 1})
                fut = asyncio.get_running_loop().create_future(); fut.set_result(True); return fut

        async def fake_ctx():
            return ctx
        runner._voice_screen_context = fake_ctx
        return runner, Adapter(), sent

    def test_screenshot_and_window_line_are_attached(self, tmp_path):
        img = tmp_path / "s.png"; img.write_bytes(b"png")
        runner, adapter, sent = self._runner(("[Screen] Foreground: Notepad", str(img)))
        asyncio.run(runner.run_voice_realtime_task(adapter, 5, "type hi", "t1", lambda *a: None, lambda a: None, speaker_id=42))
        text, media = sent[0]
        assert text.startswith("type hi") and "[Screen] Foreground: Notepad" in text
        assert media == [(str(img), "image/png")]

    def test_no_context_sends_plain_request(self):
        runner, adapter, sent = self._runner(None)
        runner._voice_screen_server = lambda: None
        asyncio.run(runner.run_voice_realtime_task(adapter, 5, "type hi", "t1", lambda *a: None, lambda a: None, speaker_id=42))
        assert sent[0] == ("type hi", None)

    def test_failed_capture_still_says_which_computer(self):
        # Without this line a request that arrived while the screen watcher reconnected went to the Linux desktop.
        runner, adapter, sent = self._runner(None)
        runner._voice_screen_server = lambda: "windows_pc"
        asyncio.run(runner.run_voice_realtime_task(adapter, 5, "open explorer", "t1", lambda *a: None, lambda a: None, speaker_id=42))
        text, media = sent[0]
        assert text.startswith("open explorer") and "windows_pc" in text and "Windows PC" in text and media is None


def test_voice_instructions_ask_for_the_users_own_words():
    """The voice model paraphrased requests and added details from earlier ones ("Lyell McEwin" for "The Alfred")."""
    from plugins.platforms.discord.realtime_voice import DEFAULT_INSTRUCTIONS, TOOLS
    text = DEFAULT_INSTRUCTIONS.lower()
    assert "own words" in text and "exactly" in text and "earlier" in text
    desc = next(t for t in TOOLS if t["name"] == "do_in_thread")["parameters"]["properties"]["instruction"]["description"].lower()
    assert "own words" in desc
