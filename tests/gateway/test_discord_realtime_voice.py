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
    InboundMixer,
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
from realtime_mock_server import MockRealtimeServer  # noqa: E402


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

    def start(self) -> None:
        self._tasks = [asyncio.ensure_future(self._player()), asyncio.ensure_future(self._mic())]

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    def say(self, hz: float, seconds: float) -> None:
        self._talk.append(tone(hz, seconds, DISCORD_RATE, 0.4))

    async def _mic(self) -> None:
        t0, n = time.monotonic(), 0
        while True:
            n += 1
            await asyncio.sleep(max(0.0, t0 + n * 0.02 - time.monotonic()))
            if self._talk:
                pcm = self._talk[0]
                frame, self._talk[0] = pcm[:960], pcm[960:]
                if not len(self._talk[0]):
                    self._talk.pop(0)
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


def make_session(server: MockRealtimeServer, runner=None, rate: int = 24000, **cfg):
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

    def test_inbound_mixer_jitter_buffer_and_mixing(self):
        mix = InboundMixer(jitter_ms=60)
        a = tone(300, 0.02, DISCORD_RATE)
        mix.push(1, 42, mono_to_stereo(a))
        assert rms(mix.pull(960)) == 0                     # 20 ms buffered, under the 60 ms jitter buffer
        mix.push(1, 42, mono_to_stereo(a))
        mix.push(1, 42, mono_to_stereo(a))
        out = mix.pull(960)
        assert np.array_equal(out, a)                      # primed: the oldest frame comes out first
        mix.push(2, 7, mono_to_stereo(a) * 3)              # a second speaker, who is not allowed
        for _ in range(3):
            mix.push(2, 7, mono_to_stereo(a))
        out = mix.pull(960, allow=lambda uid: uid == 42)
        assert np.array_equal(out, a)                      # only speaker 42 is heard

    def test_inbound_mixer_sums_and_clips(self):
        mix = InboundMixer(jitter_ms=20)
        loud = np.full(960, 30000, dtype=np.int16)
        mix.push(1, 1, mono_to_stereo(loud))
        mix.push(2, 2, mono_to_stereo(loud))
        assert mix.pull(960).max() == 32767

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

            async def spy():
                await original()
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
    def test_run_voice_realtime_task(self, monkeypatch):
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
                made["prompt"], made["task_id"] = user_message, task_id
                self.cb("tool.started", "computer_use", "screenshot", {"action": "screenshot"})
                self.cb("_thinking", "Looking for the weather widget")
                return {"final_response": "Sunny, 24 degrees."}

            def interrupt(self, message=None):
                pass

        monkeypatch.setattr(run_agent, "AIAgent", FakeAgent)
        monkeypatch.setattr(gr, "_load_gateway_config", lambda: {"voice": {"mode": "realtime"}})
        monkeypatch.setattr(tc, "_get_platform_tools", lambda cfg, key: {"hermes-discord", "homeassistant"})
        runner = gr.GatewayRunner.__new__(gr.GatewayRunner)
        runner._provider_routing = {}
        runner._session_db = None
        monkeypatch.setattr(runner, "_resolve_session_agent_runtime",
                            lambda source, user_config: ("local", {"api_key": "k", "base_url": "http://x"}), raising=False)
        monkeypatch.setattr(runner, "_resolve_turn_agent_config",
                            lambda prompt, model, rt: {"model": model, "runtime": rt}, raising=False)
        monkeypatch.setattr(runner, "_resolve_session_reasoning_config", lambda source=None: None, raising=False)
        monkeypatch.setattr(runner, "_refresh_fallback_model", lambda: None, raising=False)
        monkeypatch.setattr(runner, "_cleanup_agent_resources", lambda agent: None, raising=False)

        adapter = SimpleNamespace(_voice_text_channels={5: 777}, _voice_sources={})
        progress, agents = [], []

        async def main():
            return await runner.run_voice_realtime_task(adapter, 5, "Check the weather", "t1",
                                                        lambda k, t: progress.append((k, t)), agents.append)

        assert asyncio.run(main()) == "Sunny, 24 degrees."
        kw = made["kwargs"]
        assert "computer_use" in kw["enabled_toolsets"] and "hermes-discord" in kw["enabled_toolsets"]
        assert kw["platform"] == "discord" and kw["chat_id"] == "777"
        assert made["prompt"].endswith("Check the weather") and "read aloud" in made["prompt"]
        assert progress == [("tool", "computer_use screenshot: screenshot"),
                            ("thinking", "thinking: Looking for the weather widget")]
        assert isinstance(agents[0], FakeAgent) and agents[-1] is None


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
