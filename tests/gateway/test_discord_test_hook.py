"""Discord test hook: localhost-only entry points that act like the user typing or speaking."""
import asyncio
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "plugins" / "platforms" / "discord"))
th = importlib.import_module("test_hook")


class FakeTask(SimpleNamespace):
    def view(self, n):
        return {"id": self.id, "status": self.status, "result": self.result}


class FakeSession:
    def __init__(self):
        self.tasks = SimpleNamespace(tasks={})
        self.turns = []
        self.audio = []

    async def call_tool(self, name, args):
        t = FakeTask(id="t1", status="done", result="ok:" + args["instruction"], started_at=0, finished_at=0)
        self.tasks.tasks["t1"] = t
        return {"task_id": "t1", "status": "sent"}

    def push_user_audio(self, ssrc, uid, frame):
        self.audio.append((ssrc, uid, len(frame)))


class FakeAdapter:
    def __init__(self):
        self._voice_realtime = {7: FakeSession()}
        self._voice_text_channels = {7: 99}
        self._voice_sources = {}
        self._voice_turn_waiters = {}
        self._client = SimpleNamespace(get_guild=lambda gid: None)
        self.sent, self.events = [], []

    async def send(self, chat_id, text):
        self.sent.append((chat_id, text))

    def _resolve_channel_skills(self, *a):
        return None

    def _resolve_channel_prompt(self, *a):
        return None

    def _text_batch_key(self, event):
        return "k"

    async def handle_message(self, event):
        self.events.append(event)
        for fut in self._voice_turn_waiters.pop("k", []):
            fut.set_result(True)


@pytest.fixture(autouse=True)
def allowed(monkeypatch):
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "269482759641235457")


def test_text_goes_in_as_the_allowed_user_in_the_linked_channel():
    a = FakeAdapter()
    hook = th.DiscordTestHook(a, 0)
    out = asyncio.run(hook.text("open notepad", 5))
    ev = a.events[0]
    assert ev.text == "open notepad"
    assert ev.source.chat_id == "99" and ev.source.user_id == "269482759641235457"
    assert a.sent[0][1].startswith("🧪")
    assert out["path"] == "text"


def test_voice_task_uses_the_voice_models_tool_and_reports_the_task():
    a = FakeAdapter()
    out = asyncio.run(th.DiscordTestHook(a, 0).voice_task("open notepad", 5))
    assert out["call"]["task_id"] == "t1"
    assert out["tasks"][0]["result"] == "ok:open notepad"


def test_voice_audio_feeds_speech_in_real_time_as_the_allowed_user(monkeypatch):
    a = FakeAdapter()
    monkeypatch.setattr(th, "speech_pcm48", lambda text: b"\1" * (th.FRAME_BYTES * 3 + 10))
    out = asyncio.run(th.DiscordTestHook(a, 0).voice_audio("hi", 0.1))
    audio = a._voice_realtime[7].audio
    assert len(audio) == 4 and all(n == th.FRAME_BYTES for _, _, n in audio)
    assert audio[0][1] == 269482759641235457
    assert out["path"] == "voice-audio"


def test_bad_token_is_refused(tmp_path, monkeypatch):
    from aiohttp.test_utils import make_mocked_request

    monkeypatch.setattr(th, "TOKEN_FILE", tmp_path / "tok")
    hook = th.DiscordTestHook(FakeAdapter(), 0)
    hook.token = "right"
    handler = hook._wrap(hook.text)
    req = make_mocked_request("POST", "/text", headers={"X-Test-Token": "wrong"})
    resp = asyncio.run(handler(req))
    assert resp.status == 403
