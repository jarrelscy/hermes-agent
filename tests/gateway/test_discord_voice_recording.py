"""Discord one-agent voice: recording mode.

"start recording session" turns the call into a recorder for the audio-programme script: each spoken turn is
saved as an attempt for the current line (the voice gateway's wav path + the line's text as the label) and never
reaches the agent. Spoken commands (repeat, skip, pause, resume, go to line X, stop recording session) steer it,
and progress persists between sessions.
"""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
from pathlib import Path

import pytest

from plugins.platforms.discord import voice_recording as vr
from plugins.platforms.discord.realtime_voice import (
    RealtimeVoiceConfig,
    RealtimeVoiceSession,
    StreamingAudioSource,
    VoiceTaskManager,
)

sys.path.insert(0, str(Path(__file__).parent))
from test_discord_realtime_voice import run  # noqa: E402

SCRIPT = """# Recording script

## How the session works

Say: start recording session.

## Block A: test lines

A1. Close the Notepad window without saving.
A2. Open Calculator and work out 17 times 23.
A3. What is open on my screen right now?

## Block B: training lines

B1. Open UniFi Protect and show me the front door camera.
B2. Stop. Cancel that.

## Block D: free speech

D1. Tell Hermes what you want it to do this afternoon.
"""


@pytest.fixture
def paths(tmp_path):
    script = tmp_path / "recording_script.md"
    script.write_text(SCRIPT)
    return script, tmp_path / "recordings"


def turn(hint, n=[0]):
    n[0] += 1
    return {"span": "<span>", "hint": hint, "seconds": 2.5, "audio_path": f"/turns/{n[0]:03d}.wav",
            "turn": f"h{n[0]:03d}"}


def rows(out):
    return [json.loads(x) for x in (out / "manifest.jsonl").read_text().splitlines() if x.strip()]


def progress(out):
    return json.loads((out / "progress.json").read_text())


class TestParsing:
    def test_script_lines_are_parsed_with_ids_and_text(self, paths):
        lines = vr.parse_script(paths[0])
        assert [lid for lid, _ in lines] == ["A1", "A2", "A3", "B1", "B2", "D1"]
        assert lines[0][1] == "Close the Notepad window without saving."

    def test_real_script_has_96_lines(self):
        p = Path(os.path.expanduser(vr.DEFAULT_SCRIPT))
        if not p.exists():
            pytest.skip("no script on this machine")
        ids = [lid for lid, _ in vr.parse_script(p)]
        assert len(ids) == 96 and ids[0] == "A1" and ids[-1] == "D5"

    @pytest.mark.parametrize("hint", ["start recording session", "Start recording session.", "okay start recording session",
                                      "start a recording session", "begin recording session", "start recording mode",
                                      "let's start recording session", "start the recording session please",
                                      "start recording sessions", "stat recording session", "start recording sesion"])
    def test_start_words(self, hint):
        assert vr.is_start_command(hint)

    @pytest.mark.parametrize("hint", ["", "start recording", "in obs start recording", "what is a recording session",
                                      "start recording session and open chrome"])
    def test_not_start_words(self, hint):
        assert not vr.is_start_command(hint)

    @pytest.mark.parametrize("hint,cmd", [
        ("repeat", ("repeat", None)), ("Again.", ("repeat", None)), ("repeat that", ("repeat", None)),
        ("skip", ("skip", None)), ("next", ("skip", None)), ("next line", ("skip", None)),
        ("pause", ("pause", None)), ("resume", ("resume", None)), ("continue", ("resume", None)),
        ("stop recording session", ("stop", None)), ("end recording", ("stop", None)),
        ("stop recording", ("stop", None)), ("end recording session", ("stop", None)),
        ("go to line B1", ("goto", "B1")), ("go to line b one", ("goto", "B1")), ("go to b12", ("goto", "B12")),
        ("go to line bee twenty one", ("goto", "B21")), ("jump to line C 3", ("goto", "C3")),
        ("go to line d five", ("goto", "D5")), ("go to line a thirty one", ("goto", "A31")),
        ("go to line see four", ("goto", "C4")),
        # as the adapter's rough text came out live
        ("skip lines", ("skip", None)), ("stop recording sessions", ("stop", None)), ("and recording", ("stop", None)),
        ("stop recordings", ("stop", None)), ("stop recording sesion", ("stop", None)), ("go to l b one", ("goto", "B1")), ("go to line beat twelve", ("goto", "B12")),
    ])
    def test_commands(self, hint, cmd):
        assert vr.recording_command(hint) == cmd

    @pytest.mark.parametrize("hint", ["", "stop", "Stop. Cancel that.", "in obs start recording",
                                      "close the notepad window without saving", "go to the webtop",
                                      "go to the web page", "next to the window", "open the next tab"])
    def test_script_lines_are_not_commands(self, hint):
        assert vr.recording_command(hint) is None


class TestRecorder:
    def test_full_flow(self, paths):
        script, out = paths
        rec = vr.VoiceRecorder(script, out)
        assert rec.handle(turn("open calculator")) is None        # not recording: normal turn
        assert not out.exists()
        assert rec.handle(turn("start recording session")) == "Recording. Line A1."
        assert stat.S_IMODE(out.stat().st_mode) == 0o700
        assert rec.handle(turn("close the notepad window without saving")) == "A2"
        assert rec.handle(turn("repeat")) == "A1"
        assert rec.handle(turn("close the notepad window without saving")) == "A2"
        assert rec.handle(turn("open calculator and work out 17 times 23")) == "A3"
        assert rec.handle(turn("skip")) == "B1"
        assert rec.handle(turn("go to line b one")) == "B1"
        assert rec.handle(turn("open unifi protect and show me the front door camera")) == "B2"
        assert rec.handle(turn("pause")) == "Paused."
        assert rec.handle(turn("hello there")) == ""                              # paused: dropped
        assert rec.handle(turn("resume")) == "B2"
        assert rec.handle(turn("Stop. Cancel that.")) == "D1"                  # a script line, saved
        assert rec.handle(turn("stop recording session")) == \
            "Stopped recording. 4 lines saved."
        assert not rec.active
        assert rec.handle(turn("what time is it")) is None

        r = rows(out)
        assert [x["line"] for x in r] == ["A1", "A1", "A2", "B1", "B2"]
        assert [x["superseded"] for x in r] == [True, False, False, False, False]
        assert r[1]["text"] == "Close the Notepad window without saving."
        assert all(x["audio_path"].startswith("/turns/") and x["turn"] for x in r)
        assert len({x["session"] for x in r}) == 1
        for key in ("line", "text", "audio_path", "seconds", "hint", "t", "superseded", "session", "source"):
            assert key in r[0]
        assert r[0]["source"] == "user"
        assert stat.S_IMODE((out / "manifest.jsonl").stat().st_mode) == 0o600
        assert progress(out)["next"] == "D1"

    def test_progress_persists_between_sessions(self, paths):
        script, out = paths
        rec = vr.VoiceRecorder(script, out)
        rec.handle(turn("start recording session"))
        rec.handle(turn("close the notepad window"))
        rec.handle(turn("stop recording session"))
        rec2 = vr.VoiceRecorder(script, out)
        assert rec2.handle(turn("start recording session")) == "Recording. Line A2."

    def test_free_speech_lines_keep_every_segment_until_next(self, paths):
        script, out = paths
        rec = vr.VoiceRecorder(script, out)
        rec.handle(turn("start recording session"))
        assert rec.handle(turn("go to line d one")) == "D1"
        assert rec.handle(turn("i want it to tidy my downloads")) == ""          # stays on D1
        assert rec.handle(turn("and then check the cameras")) == ""
        assert rec.handle(turn("next")) == "That was the last line. 1 line saved."
        assert not rec.active
        r = rows(out)
        assert [x["text"] for x in r] == ["free:D1", "free:D1"]
        assert [x["part"] for x in r] == [1, 2]

    def test_repeat_on_a_free_line_supersedes_its_segments(self, paths):
        script, out = paths
        rec = vr.VoiceRecorder(script, out)
        rec.handle(turn("start recording session"))
        rec.handle(turn("go to line d one"))
        rec.handle(turn("first try"))
        assert rec.handle(turn("repeat")) == "D1"
        rec.handle(turn("second try"))
        assert [x["superseded"] for x in rows(out)] == [True, False]

    def test_last_line_ends_the_session(self, paths):
        script, out = paths
        rec = vr.VoiceRecorder(script, out)
        rec.handle(turn("start recording session"))
        rec.handle(turn("go to line b two"))
        assert rec.handle(turn("stop cancel that")) == "D1"
        assert rec.handle(turn("next")) == "That was the last line. 1 line saved."
        assert progress(out)["next"] is None
        assert vr.VoiceRecorder(script, out).handle(turn("start recording session")) == \
            "Recording. Line A1."

    def test_unknown_line(self, paths):
        script, out = paths
        rec = vr.VoiceRecorder(script, out)
        rec.handle(turn("start recording session"))
        assert rec.handle(turn("go to line b nine")) == "There is no line B9. Still on A1."

    def test_test_playback_rows_are_marked(self, paths):
        script, out = paths
        rec = vr.VoiceRecorder(script, out)
        rec.handle(turn("start recording session"), source="test")
        rec.handle(turn("close the notepad window"), source="test")
        assert rows(out)[0]["source"] == "test"

    def test_a_word_or_two_for_a_long_line_is_not_saved(self, paths):
        script, out = paths
        rec = vr.VoiceRecorder(script, out)
        rec.handle(turn("start recording session"))
        rec.handle(turn("close the notepad window without saving"))
        assert rec.handle(turn("heat")) == "Not saved. A2."                     # "repeat", misheard
        assert [x["line"] for x in rows(out)] == ["A1"]

    def test_short_read_is_flagged(self, paths):
        script, out = paths
        rec = vr.VoiceRecorder(script, out)
        rec.handle(turn("start recording session"))
        rec.handle(turn("close the notepad"))
        assert rows(out)[0]["suspect_short"] is True


def session_with_recorder(paths):
    script, out = paths
    cfg = RealtimeVoiceConfig(url="ws://127.0.0.1:9/v1/realtime", sample_rate=24000, api_key_env="", mode="one_agent",
                              recording_script=str(script), recording_dir=str(out))
    turns, stops = [], []

    async def on_user_turn(t):
        turns.append(t)

    async def on_stop_request():
        stops.append(1)
        return True

    s = RealtimeVoiceSession(cfg, StreamingAudioSource(), VoiceTaskManager(None, lambda *a: asyncio.sleep(0)),
                             allow_user=lambda uid: uid == 42, on_user_turn=on_user_turn,
                             on_stop_request=on_stop_request, name="oa")
    return s, turns, stops


class TestSession:
    def test_recording_turns_never_reach_hermes(self, paths):
        async def main():
            s, turns, stops = session_with_recorder(paths)
            out1 = await s.call_tool("user_turn", turn("start recording session"))
            said1 = [i["text"] for i in s._say_queue]
            await s.call_tool("user_turn", turn("close the notepad window without saving"))
            await s.call_tool("user_turn", turn("Stop. Cancel that."))                   # not the stop word now
            await s.call_tool("user_turn", turn("stop recording session"))
            await s.call_tool("user_turn", turn("what time is it"))
            await asyncio.sleep(0.05)
            return out1, said1, [i["text"] for i in s._say_queue], turns, stops, s

        out1, said1, said, turns, stops, s = run(main())
        assert out1.get("recording")
        assert said1 == ["Recording. Line A1."]
        assert said[-1] == "Stopped recording. 2 lines saved."
        assert [t["hint"] for t in turns] == ["what time is it"]                       # only after recording
        assert not stops
        assert s.last_local_turn == 4

    def test_turn_source_follows_recording_and_test_playback(self, paths):
        async def main():
            s, _, _ = session_with_recorder(paths)
            sent = []

            async def fake_send(kind, **fields):
                sent.append((kind, fields))
                return True
            s.send = fake_send
            seen = [s.turn_source]
            await s.call_tool("user_turn", turn("start recording session"))
            seen.append(s.turn_source)
            await s.set_test_playback(True)
            seen.append(s.turn_source)
            await s.set_test_playback(False)
            await s.call_tool("user_turn", turn("stop recording session"))
            seen.append(s.turn_source)
            return seen, sent

        seen, sent = run(main())
        assert seen == ["", "recording", "test", ""]
        assert [f["source"] for k, f in sent if k == vr.TURN_SOURCE_EVENT] == ["recording", "test", "recording", ""]

    def test_normal_turns_are_unchanged(self, paths):
        async def main():
            s, turns, stops = session_with_recorder(paths)
            await s.call_tool("user_turn", turn("stop"))
            await s.call_tool("user_turn", turn("open calculator"))
            await asyncio.sleep(0.05)
            return turns, stops

        turns, stops = run(main())
        assert len(stops) == 1 and [t["hint"] for t in turns] == ["open calculator"]
        assert not paths[1].exists()
