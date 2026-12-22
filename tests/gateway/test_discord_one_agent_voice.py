"""Discord voice ``voice.realtime.mode: one_agent``.

The voice stack keeps turn detection, barge-in and speech; Hermes' own agent is the only model. Each finished
turn reaches the client as a ``user_turn`` call carrying the turn's AUDIOKEY span, which goes into Hermes'
session as the user's message; Hermes' text comes back as ``[SAY <id>] <text>`` items that the stack speaks.
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import pytest

from plugins.platforms.discord import realtime_voice as rv
from plugins.platforms.discord.realtime_voice import (
    RealtimeVoiceConfig,
    RealtimeVoiceSession,
    StreamingAudioSource,
    VoiceTaskManager,
)

sys.path.insert(0, str(Path(__file__).parent))
from realtime_mock_server import MockRealtimeServer  # noqa: E402
from test_discord_realtime_voice import FakeDiscord, run, wait_for  # noqa: E402

SPAN = "<｜place▁holder▁no▁700｜>" + "<｜place▁holder▁no▁710｜>" * 16 + "<｜place▁holder▁no▁730｜>" * 5 + "<｜place▁holder▁no▁701｜>"


def one_agent_session(server, **kw):
    cfg = RealtimeVoiceConfig(url=server.url if server else "ws://127.0.0.1:9/v1/realtime", sample_rate=24000,
                              api_key_env="", mode="one_agent")
    turns, stops = [], []
    stop_result = kw.pop("stop_result", True)

    async def on_user_turn(turn):
        turns.append(turn)

    async def on_stop_request():
        stops.append(time.monotonic())
        return stop_result

    session = RealtimeVoiceSession(cfg, StreamingAudioSource(), VoiceTaskManager(None, lambda *a: asyncio.sleep(0)),
                                   allow_user=lambda uid: uid == 42, on_user_turn=on_user_turn,
                                   on_stop_request=on_stop_request, name="oa", **kw)
    return session, turns, stops


class TestConfig:
    def test_mode_defaults_to_relay_and_reads_one_agent(self):
        assert RealtimeVoiceConfig.from_voice_config({}).mode == "relay"
        cfg = RealtimeVoiceConfig.from_voice_config({"realtime_url": "ws://h:1/v1/realtime",
                                                     "realtime": {"mode": "one_agent"}})
        assert cfg.mode == "one_agent" and cfg.one_agent

    def test_unknown_mode_falls_back_to_relay(self):
        assert RealtimeVoiceConfig.from_voice_config({"realtime": {"mode": "bogus"}}).mode == "relay"

    def test_connect_url_asks_the_gateway_for_the_one_agent_server_only_in_that_mode(self):
        relay = RealtimeVoiceConfig(url="ws://h:1/v1/realtime")
        assert relay.connect_url() == "ws://h:1/v1/realtime"
        oa = RealtimeVoiceConfig(url="ws://h:1/v1/realtime", mode="one_agent")
        assert oa.connect_url() == "ws://h:1/v1/realtime?mode=one_agent"
        oa_q = RealtimeVoiceConfig(url="ws://h:1/v1/realtime?x=1", mode="one_agent")
        assert oa_q.connect_url() == "ws://h:1/v1/realtime?x=1&mode=one_agent"


class TestHints:
    @pytest.mark.parametrize("hint", ["stop", "Stop.", "cancel", "cancel that", "stop it", "okay stop",
                                      "please stop", "never mind", "abort", "stop stop"])
    def test_stop_words(self, hint):
        assert rv.is_stop_request(hint)

    @pytest.mark.parametrize("hint", ["", "stop the music", "open calculator", "don't stop", "cancel my meeting",
                                      "what time is it", "stop playing spotify and open chrome"])
    def test_not_stop_words(self, hint):
        assert not rv.is_stop_request(hint)

    @pytest.mark.parametrize("hint,choice", [("allow", "once"), ("yes", "once"), ("Approve it.", "once"),
                                             ("allow once", "once"), ("allow for this session", "session"),
                                             ("deny", "deny"), ("no", "deny"), ("don't allow it", "deny")])
    def test_approval_words(self, hint, choice):
        assert rv.approval_choice(hint) == choice

    @pytest.mark.parametrize("hint", ["", "maybe", "yes but first open chrome", "allow always", "what is it for"])
    def test_unclear_approval_words(self, hint):
        assert rv.approval_choice(hint) is None


class TestOneAgentSession:
    def test_session_uses_pass_through_instructions_and_only_the_user_turn_tool(self):
        async def main():
            server = await MockRealtimeServer(replies=[]).start()
            session, _, _ = one_agent_session(server)
            await session.start()
            await wait_for(lambda: server.sessions and server.sessions[0].tools)
            mock = server.sessions[0]
            await session.stop()
            await server.stop()
            return mock

        mock = run(main())
        assert rv.ONE_AGENT_MARKER in mock.instructions
        assert [t["name"] for t in mock.tools] == ["user_turn"]

    def test_relay_mode_is_unchanged(self):
        cfg = RealtimeVoiceConfig.from_voice_config({})
        assert not cfg.one_agent
        assert rv.ONE_AGENT_MARKER not in rv.DEFAULT_INSTRUCTIONS
        assert "do_in_thread" in [t["name"] for t in rv.TOOLS]

    def test_finished_turn_goes_to_hermes_as_its_span(self):
        async def main():
            server = await MockRealtimeServer(replies=[[("call", "user_turn", {"span": SPAN, "hint": "open calculator",
                                                                               "seconds": 1.2})]]).start()
            session, turns, stops = one_agent_session(server)
            discord = FakeDiscord(session, session.audio_out)
            await session.start()
            await wait_for(session.connected.is_set)
            discord.start()
            discord.say(300, 0.5)
            await wait_for(lambda: turns, 10)
            await wait_for(lambda: [e for e in server.sent("conversation.item.create")
                                    if e["item"]["type"] == "function_call_output"], 5)
            await discord.stop()
            await session.stop()
            await server.stop()
            return server, turns, stops

        server, turns, stops = run(main())
        assert turns[0]["span"] == SPAN
        assert turns[0]["hint"] == "open calculator"       # for control words only; never sent to the model
        assert turns[0]["speaker_id"] == 42
        assert not stops
        out = [e for e in server.sent("conversation.item.create") if e["item"]["type"] == "function_call_output"]
        assert '"ok": true' in out[0]["item"]["output"]

    def test_say_is_spoken_through_the_server(self):
        async def main():
            server = await MockRealtimeServer(replies=[[("say", 0.4, "It is noon.")]]).start()
            session, _, _ = one_agent_session(server)
            discord = FakeDiscord(session, session.audio_out)
            await session.start()
            await wait_for(session.connected.is_set)
            discord.start()
            session.say("It is noon.", final=True)
            await wait_for(lambda: server.emitted("response.output_audio_transcript.done"), 10)
            await asyncio.sleep(0.3)
            played = len(discord.audible())
            await discord.stop()
            await session.stop()
            await server.stop()
            return server, played

        server, played = run(main())
        items = [e["item"] for e in server.sent("conversation.item.create") if e["item"].get("type") == "message"]
        assert items and items[0]["content"][0]["text"].startswith("[SAY ")
        assert items[0]["content"][0]["text"].endswith("] It is noon.")
        assert server.sent("response.create")
        assert played > 0

    def test_speech_waits_while_the_user_talks(self):
        async def main():
            server = await MockRealtimeServer(replies=[[("call", "user_turn", {"span": SPAN, "hint": ""})],
                                                       [("say", 0.3, "Done.")]]).start()
            session, turns, _ = one_agent_session(server)
            discord = FakeDiscord(session, session.audio_out)
            await session.start()
            await wait_for(session.connected.is_set)
            discord.start()
            discord.say(300, 1.0)
            await wait_for(lambda: session.user_speaking, 5)
            session.say("Done.", final=True)
            await asyncio.sleep(0.3)
            asked_while_talking = [e for e in server.sent("conversation.item.create")
                                   if e["item"].get("type") == "message"]
            await wait_for(lambda: server.emitted("response.output_audio_transcript.done"), 10)
            await discord.stop()
            await session.stop()
            await server.stop()
            return asked_while_talking

        assert run(main()) == []

    def test_barge_in_drops_queued_progress_but_keeps_results(self):
        async def main():
            session, _, _ = one_agent_session(None)
            session.say("Opening Chrome now.")
            session.say("The top repository is X.", final=True)
            await session._interrupted()
            return [i["text"] for i in session._say_queue]

        assert run(main()) == ["The top repository is X."]

    def test_stop_word_interrupts_the_work_instead_of_starting_a_turn(self):
        async def main():
            session, turns, stops = one_agent_session(None)
            out = await session.call_tool("user_turn", {"span": SPAN, "hint": "stop"})
            await asyncio.sleep(0.05)
            return out, turns, stops

        out, turns, stops = run(main())
        assert stops and not turns
        assert out.get("stopped") is True

    def test_stop_word_with_nothing_running_is_an_ordinary_turn(self):
        async def main():
            session, turns, stops = one_agent_session(None, stop_result=False)
            await session.call_tool("user_turn", {"span": SPAN, "hint": "stop"})
            await asyncio.sleep(0.05)
            return turns, stops

        turns, stops = run(main())
        assert stops and turns and turns[0]["span"] == SPAN

    def test_spoken_approval_answer(self):
        calls = []

        async def answer(aid, choice, speaker):
            calls.append((aid, choice))
            return {"ok": True}

        async def main():
            session, turns, _ = one_agent_session(None, answer_approval=answer)
            await session.approval_requested("a1", "Allow access to Slack?", "consent")
            spoken = [i["text"] for i in session._say_queue]
            await session._interrupted()
            out = await session.call_tool("user_turn", {"span": SPAN, "hint": "allow"})
            await asyncio.sleep(0.05)
            return spoken, out, turns

        spoken, out, turns = run(main())
        assert spoken and "Slack" in spoken[0] and "allow" in spoken[0].lower()
        assert calls == [("a1", "once")]
        assert not turns                                  # the answer is not also sent to the agent

    def test_unclear_answer_to_an_approval_goes_to_the_agent_and_answers_nothing(self):
        calls = []

        async def answer(aid, choice, speaker):
            calls.append(choice)
            return {"ok": True}

        async def main():
            session, turns, _ = one_agent_session(None, answer_approval=answer)
            await session.approval_requested("a1", "rm -rf /tmp/x", "dangerous")
            await session._interrupted()
            await session.call_tool("user_turn", {"span": SPAN, "hint": "what is it for"})
            await asyncio.sleep(0.05)
            return turns

        turns = run(main())
        assert calls == [] and turns


class TestSpeakable:
    def test_markdown_is_dropped_and_long_text_is_cut_at_a_sentence(self):
        text = "**Done.** The top repo is `foo/bar`.\n\n- one\n- two\n" + "More words here. " * 100
        out = rv.speakable(text, limit=200)
        assert "**" not in out and "`" not in out and "- one" not in out
        assert len(out) <= 200 and out.endswith(".")
        assert out.startswith("Done. The top repo is foo/bar.")


# ---------------------------------------------------------------------------
# the runner: a turn's span becomes the speaker's message in the linked thread
# ---------------------------------------------------------------------------

from types import SimpleNamespace  # noqa: E402


def _runner(ctx=None, running=()):
    import gateway.run as gr
    runner = gr.GatewayRunner.__new__(gr.GatewayRunner)
    runner.config = None
    runner.session_store = SimpleNamespace(
        _generate_session_key=lambda s: f"agent:main:discord:channel:{s.chat_id}:{s.user_id}",
        peek_session_id=lambda k: "sid")
    runner._running_agents = {k: object() for k in running}
    sent, stopped, said = [], [], []

    class Adapter:
        _voice_text_channels = {5: 777}
        _voice_sources = {}
        _client = SimpleNamespace(get_channel=lambda cid: SimpleNamespace(name="general"),
                                  get_guild=lambda gid: SimpleNamespace(
                                      get_member=lambda uid: SimpleNamespace(display_name="Jarrel")))

        async def voice_message_to_thread(self, source, text, media=None, display_text=None):
            sent.append((source, text, media, display_text))
            fut = asyncio.get_running_loop().create_future()
            return fut

        async def voice_stop_thread(self, source):
            stopped.append(source.chat_id)

        def voice_say(self, guild_id, text, final=False):
            said.append((guild_id, text, final))
            return True

    async def fake_ctx():
        return ctx
    runner._voice_screen_context = fake_ctx
    runner._voice_screen_server = lambda: None
    runner._voice_busy_replies_enabled = lambda: False   # the old ack + steer (quick replies: test_voice_busy_quick_reply)
    return runner, Adapter(), sent, stopped, said


class TestRunnerOneAgent:
    def test_turn_is_posted_as_the_span_with_the_screen_after_it(self, tmp_path):
        img = tmp_path / "s.png"
        img.write_bytes(b"png")
        runner, adapter, sent, _, _ = _runner(("[Screen when you spoke] Foreground window: Notepad", str(img)))
        asyncio.run(runner.run_voice_one_agent_turn(adapter, 5, {"span": SPAN, "hint": "type hi", "seconds": 1.4,
                                                                 "speaker_id": 42}))
        source, text, media, display = sent[0]
        assert (source.chat_id, source.user_id, source.user_name) == ("777", "42", "Jarrel")
        assert SPAN in text and text.index(SPAN) < text.index("[Screen when you spoke]")
        assert "type hi" not in text                       # never a transcript
        assert "spoken" in text.lower()                    # the reply will be heard, not read
        assert media == [(str(img), "image/png")]
        assert SPAN not in (display or "") and "voice" in display.lower()

    def test_unknown_speaker_is_told_not_posted(self):
        runner, adapter, sent, _, said = _runner()
        asyncio.run(runner.run_voice_one_agent_turn(adapter, 5, {"span": SPAN, "speaker_id": 0}))
        assert sent == [] and said and "who was speaking" in said[0][1]

    def test_stop_stops_only_running_work(self):
        runner, adapter, _, stopped, _ = _runner(running=["agent:main:discord:channel:777:42"])
        assert asyncio.run(runner.voice_one_agent_stop(adapter, 5, 42)) is True
        assert stopped == ["777"]
        runner, adapter, _, stopped, _ = _runner()
        assert asyncio.run(runner.voice_one_agent_stop(adapter, 5, 42)) is False
        assert stopped == []


# ---------------------------------------------------------------------------
# the adapter
# ---------------------------------------------------------------------------

def _adapter(mode="one_agent", say_progress=True):
    from plugins.platforms.discord import adapter as mod
    adapter = mod.DiscordAdapter.__new__(mod.DiscordAdapter)
    adapter._voice_text_channels = {5: 777}
    said = []
    cfg = RealtimeVoiceConfig(mode=mode, say_progress=say_progress)
    adapter._voice_realtime = {5: SimpleNamespace(cfg=cfg, say=lambda text, final=False: said.append((text, final)))}
    return adapter, said


class TestAdapterOneAgent:
    def test_the_voice_chat_is_found_only_in_one_agent_mode(self):
        adapter, _ = _adapter()
        assert adapter.voice_one_agent_guild_for_chat("777") == 5
        assert adapter.voice_one_agent_guild_for_chat("778") is None
        relay, _ = _adapter(mode="relay")
        assert relay.voice_one_agent_guild_for_chat("777") is None

    def test_voice_say_queues_words_and_honours_say_progress(self):
        adapter, said = _adapter(say_progress=False)
        assert adapter.voice_say(5, "Opening Chrome.") is False
        assert adapter.voice_say(5, "Done.", final=True) is True
        assert said == [("Done.", True)]
        relay, said = _adapter(mode="relay")
        assert relay.voice_say(5, "Done.", final=True) is False and said == []

    def test_thread_echo_shows_the_display_text_not_the_span(self):
        from plugins.platforms.discord import adapter as mod
        adapter = mod.DiscordAdapter.__new__(mod.DiscordAdapter)
        echoes, events = [], []

        async def send(chat_id, text):
            echoes.append(text)

        async def handle_message(event):
            events.append(event)
        adapter.send = send
        adapter.handle_message = handle_message
        adapter._voice_turn_waiters = {}
        adapter._text_batch_key = lambda e: "k"
        adapter._resolve_channel_skills = lambda *a: None
        adapter._resolve_channel_prompt = lambda *a: None
        source = SimpleNamespace(user_name="Jarrel", chat_id="777", parent_chat_id=None)

        async def main():
            await adapter.voice_message_to_thread(source, "Voice: " + SPAN, display_text="(voice message, 1.4 s)")
            await asyncio.sleep(0.01)
        asyncio.run(main())
        assert events[0].text == "Voice: " + SPAN
        assert echoes and SPAN not in echoes[0] and "(voice message, 1.4 s)" in echoes[0]


def test_turn_during_running_work_is_handed_over_without_waiting_for_a_screenshot():
    """Mid-task speech is steered into the running turn as text only, so no screen capture holds it up."""
    runner, adapter, sent, _, _ = _runner(("[Screen when you spoke] x", None), running=["agent:main:discord:channel:777:42"])
    looked = []

    async def ctx():
        looked.append(1)
        return ("[Screen when you spoke] x", None)
    runner._voice_screen_context = ctx
    asyncio.run(runner.run_voice_one_agent_turn(adapter, 5, {"span": SPAN, "speaker_id": 42}))
    assert not looked and SPAN in sent[0][1] and "[Screen" not in sent[0][1]


def test_server_session_is_recycled_after_many_turns_once_quiet():
    """The realtime server resends every turn's audio on each step; a fresh session keeps that small."""
    async def main():
        server = await MockRealtimeServer(replies=[]).start()
        session, _, _ = one_agent_session(server)
        session.cfg.recycle_after_turns, session.cfg.recycle_idle_s = 2, 0.2
        await session.start()
        await wait_for(lambda: len(server.sessions) == 1)
        for _ in range(2):
            await session.call_tool("user_turn", {"span": SPAN, "hint": "hello"})
        await wait_for(lambda: len(server.sessions) == 2, 10)
        n = session._turns_on_connection
        await session.stop()
        await server.stop()
        return n

    assert run(main()) == 0


def test_voice_message_carries_the_local_time():
    """A spoken "what time is it" took two model calls (one ran `date`); the time is now in the message."""
    import gateway.run as gr
    runner = gr.GatewayRunner.__new__(gr.GatewayRunner)
    text = runner._voice_one_agent_message("<span>")
    assert "[Time]" in text and "<span>" in text


def test_speech_during_work_is_acknowledged_at_once():
    """Mid-task speech waited for the running PC step (up to ~8 s) before anything was heard."""
    key = "agent:main:discord:channel:777:42"
    runner, adapter, sent, _, said = _runner(None, running=(key,))
    asyncio.run(runner.run_voice_one_agent_turn(adapter, 5, {"span": SPAN, "seconds": 1.2, "speaker_id": 42}))
    assert said and said[0][0] == 5 and said[0][2] is True          # spoken right away, as a reply
    assert sent and SPAN in sent[0][1]                              # and still steered into the work


def test_idle_turn_has_no_acknowledgement():
    runner, adapter, sent, _, said = _runner(None)
    asyncio.run(runner.run_voice_one_agent_turn(adapter, 5, {"span": SPAN, "seconds": 1.2, "speaker_id": 42}))
    assert not said and sent


def test_voice_header_asks_for_a_short_answer_to_mid_task_speech():
    import gateway.run as gr
    h = gr.GatewayRunner.VOICE_ONE_AGENT_HEADER.lower()
    assert "while you are working" in h


def test_a_say_taken_by_another_response_is_retried():
    """Recording mode spoke right after answering user_turn; fish_duplex's own (empty) follow-up response was taken
    as the say's response, the real request was ignored, and nothing was heard. A response that ends with no speech
    while a say is unconfirmed puts the say back."""
    async def main():
        session, _, _ = one_agent_session(None)
        item = {"id": "abc", "text": "Recording. Line A1.", "final": True, "at": time.monotonic(), "tries": 0}
        session._say_verify = {"item": item, "heard": False}
        await session._on_event({"type": "response.created", "response": {"id": "r1"}})
        await session._on_event({"type": "response.done", "response": {"id": "r1", "status": "completed", "output": []}})
        return session
    session = run(main())
    assert session._say_queue and session._say_queue[0]["text"] == "Recording. Line A1."
    assert session._say_verify is None


def test_a_say_that_was_heard_is_not_retried():
    async def main():
        session, _, _ = one_agent_session(None)
        item = {"id": "abc", "text": "Done.", "final": True, "at": time.monotonic(), "tries": 0}
        session._say_verify = {"item": item, "heard": False}
        await session._on_event({"type": "response.created", "response": {"id": "r2"}})
        await session._on_event({"type": "response.output_audio_transcript.done", "transcript": "Done."})
        await session._on_event({"type": "response.done", "response": {"id": "r2", "status": "completed", "output": []}})
        return session
    session = run(main())
    assert not session._say_queue


def test_an_unconfirmed_say_is_retried_after_a_few_seconds():
    """A13 was never spoken: the follow-up response did not end as "completed", so the say stayed unconfirmed."""
    session, _, _ = one_agent_session(None)
    item = {"id": "x", "text": "A13", "final": True, "at": time.monotonic(), "tries": 0}
    session._say_verify = {"item": item, "heard": False, "sent": time.monotonic() - 5}
    session._retry_unheard_say()
    assert session._say_queue and session._say_queue[0]["text"] == "A13" and session._say_verify is None
    fresh = {"item": dict(item), "heard": False, "sent": time.monotonic()}
    session._say_queue.clear(); session._say_verify = fresh
    session._retry_unheard_say()
    assert not session._say_queue and session._say_verify is fresh   # too soon: wait
