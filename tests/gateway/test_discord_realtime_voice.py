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
        assert {t["name"] for t in update["tools"]} == {"computer_task", "task_status", "cancel_task", "list_tasks"}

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
                [("call", "computer_task", {"instruction": "Check the weather in Sydney"}),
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
        assert any("still working" in t for t in texts)                  # progress went in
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
        assert any("started" in n for n in notes) and any("sunny" in n for n in notes)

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
# the gateway runner's side: a background task runs Hermes' normal agent loop
# ---------------------------------------------------------------------------

class TestRunnerTask:
    """The voice task runs as the speaker's chat in the linked text channel: same session id as task_id (so the
    same webtop), same context prompt, its own transcript."""

    def _runner(self, monkeypatch, sessions):
        import inspect

        import gateway.run as gr
        import hermes_cli.tools_config as tc
        import run_agent

        real_init = run_agent.AIAgent.__init__
        made = {}

        class FakeAgent:
            def __init__(self, **kwargs):
                inspect.signature(real_init).bind(None, **kwargs)     # every kwarg exists on the real AIAgent
                made["kwargs"] = kwargs
                self.cb = kwargs["tool_progress_callback"]

            def run_conversation(self, user_message, task_id=None):
                from gateway.session_context import get_session_env
                made["prompt"], made["task_id"] = user_message, task_id
                made["env_key"] = get_session_env("HERMES_SESSION_KEY")
                self.cb("tool.started", "computer_use", "screenshot", {"action": "screenshot"})
                self.cb("_thinking", "Looking for the weather widget")
                return {"final_response": "Sunny, 24 degrees."}

            def interrupt(self, message=None):
                pass

        monkeypatch.setattr(run_agent, "AIAgent", FakeAgent)
        monkeypatch.setattr(gr, "_load_gateway_config", lambda: {"voice": {"mode": "realtime"}})
        monkeypatch.setattr(tc, "_get_platform_tools", lambda cfg, key: {"hermes-discord", "homeassistant"})
        monkeypatch.setattr(gr, "build_session_context",
                            lambda source, config, entry: SimpleNamespace(source=source, entry=entry,
                                                                          session_key=entry.session_key))
        monkeypatch.setattr(gr, "build_session_context_prompt",
                            lambda ctx, redact_pii=False: f"CONTEXT for {ctx.source.user_name} in #{ctx.source.chat_name}")

        created = []

        class Store:
            def _generate_session_key(self, source):
                return f"agent:main:discord:channel:{source.chat_id}:{source.user_id}"

            def peek_session_id(self, key):
                return sessions.get(key)

            def lookup_by_session_id(self, sid):
                for k, v in sessions.items():
                    if v == sid:
                        return SimpleNamespace(session_id=sid, session_key=k)
                return None

        class AsyncStore:
            async def get_or_create_session(self, source):
                key = Store()._generate_session_key(source)
                sessions[key] = "20261216_new"
                created.append(key)
                return SimpleNamespace(session_id="20261216_new", session_key=key)

        runner = gr.GatewayRunner.__new__(gr.GatewayRunner)
        runner._provider_routing = {}
        runner._session_db = None
        runner._prefill_messages = None
        runner.config = None
        runner.session_store = Store()
        runner._async_session_store = AsyncStore()
        monkeypatch.setattr(gr.GatewayRunner, "async_session_store", property(lambda self: self._async_session_store),
                            raising=False)
        runtime = {}
        monkeypatch.setattr(runner, "_resolve_session_agent_runtime",
                            lambda source, session_key=None, user_config=None:
                            runtime.setdefault("key", session_key) and ("local", {"api_key": "k", "base_url": "http://x"}),
                            raising=False)
        monkeypatch.setattr(runner, "_resolve_turn_agent_config",
                            lambda prompt, model, rt: {"model": model, "runtime": rt}, raising=False)
        monkeypatch.setattr(runner, "_resolve_session_reasoning_config", lambda source=None: None, raising=False)
        monkeypatch.setattr(runner, "_refresh_fallback_model", lambda: None, raising=False)
        monkeypatch.setattr(runner, "_cleanup_agent_resources", lambda agent: None, raising=False)
        monkeypatch.setattr(runner, "_get_system_prompt_for_channel", lambda *a, **k: "CHANNEL PROMPT", raising=False)
        member = SimpleNamespace(display_name="Jarrel")
        client = SimpleNamespace(get_channel=lambda cid: SimpleNamespace(name="general"),
                                 get_guild=lambda gid: SimpleNamespace(get_member=lambda uid: member))
        adapter = SimpleNamespace(_voice_text_channels={5: 777}, _voice_sources={}, _client=client)
        return runner, adapter, made, created, runtime

    def test_reuses_the_speakers_chat_session_and_its_webtop(self, monkeypatch):
        sessions = {"agent:main:discord:channel:777:42": "20261115_chat"}
        runner, adapter, made, created, runtime = self._runner(monkeypatch, sessions)
        progress, agents = [], []

        async def main():
            return [await runner.run_voice_realtime_task(adapter, 5, "Check the weather", t, lambda k, x: progress.append(x),
                                                         agents.append, speaker_id=42) for t in ("t1", "t2")]

        assert asyncio.run(main()) == ["Sunny, 24 degrees."] * 2
        kw = made["kwargs"]
        assert made["task_id"] == "20261115_chat"                 # the chat's webtop / browser / computer-use identity
        assert kw["session_id"].startswith("voice_20261115_chat_t2_")   # its own transcript row
        assert "gateway_session_key" not in kw                    # never listed as that chat's session
        assert not created                                        # no new session, no reset of the chat
        assert runtime["key"] == "agent:main:discord:channel:777:42"   # the chat's /model override applies
        assert made["env_key"] == "agent:main:discord:channel:777:42"
        assert "computer_use" in kw["enabled_toolsets"] and "hermes-discord" in kw["enabled_toolsets"]
        assert kw["platform"] == "discord" and kw["chat_id"] == "777" and kw["user_id"] == "42"
        assert kw["user_name"] == "Jarrel" and kw["chat_name"] == "general"
        eph = kw["ephemeral_system_prompt"]
        assert eph.startswith("CONTEXT for Jarrel in #general") and "CHANNEL PROMPT" in eph and "read aloud" in eph
        assert made["prompt"] == "Check the weather"
        assert progress[:2] == ["computer_use screenshot: screenshot", "thinking: Looking for the weather widget"]
        assert isinstance(agents[0], object) and agents[-1] is None

    def test_creates_the_channel_session_only_when_there_is_none(self, monkeypatch):
        runner, adapter, made, created, _ = self._runner(monkeypatch, {})

        async def main():
            return await runner.run_voice_realtime_task(adapter, 5, "x", "t1", lambda *a: None, lambda a: None,
                                                        speaker_id=42)

        asyncio.run(main())
        assert created == ["agent:main:discord:channel:777:42"] and made["task_id"] == "20261216_new"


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
            mgr = VoiceTaskManager(runner, on_event)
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
