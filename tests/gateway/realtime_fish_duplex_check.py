"""Hermes' RealtimeVoiceSession against the REAL fish_duplex server code, with fish's own scripted stand-ins for
its three models (realtime/tests/test_duplex.py: Services). No GPU, no network beyond 127.0.0.1.

Not collected by pytest (it needs fish_duplex's dependencies, not Hermes'). Run it with any Python that has
aiohttp, av, numpy and soxr:

    PYTHONDONTWRITEBYTECODE=1 FISH_REALTIME_SRC=/path/to/fish-realtime-src/realtime \
        python tests/gateway/realtime_fish_duplex_check.py

It checks, at 48 and 24 kHz: a function call (computer_task) and its output, progress and result notes reaching
the model's history, the result being spoken once nobody talks, fish's own protocol invariants, and that an
interruption silences playback at once.
"""

import asyncio
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

from aiohttp import web

FISH = os.environ.get("FISH_REALTIME_SRC", "/data/models/jarrelscy/fish-realtime-src/realtime")
sys.path.insert(0, FISH)
sys.path.insert(0, FISH + "/tests")
from fish_duplex import server as duplex  # noqa: E402
from test_duplex import Services, check_protocol  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "realtime_voice", Path(__file__).resolve().parents[2] / "plugins/platforms/discord/realtime_voice.py")
rv = importlib.util.module_from_spec(spec)
sys.modules["realtime_voice"] = rv
spec.loader.exec_module(rv)

SILENCE = rv.SILENCE_FRAME


async def main(rate: int) -> None:
    services = Services(
        {2: [{"type": "turn_start", "start_ms": 640}], 5: [{"type": "eager"}], 6: [{"type": "turn_end"}]},
        [("", [("c1", "computer_task", json.dumps({"instruction": "Check the weather in Sydney"}))]),
         ("On it, checking the weather now.", []),
         ("It is twenty four degrees and sunny in Sydney today, a lovely day for the beach.", []),
         ("Sure, what else?", [])])
    stubs = web.Application()
    stubs.router.add_get("/atd", services.atd)
    stubs.router.add_post("/v1/chat/completions", services.chat)
    stubs.router.add_post("/v1/tts", services.tts)
    r1 = web.AppRunner(stubs)
    await r1.setup()
    site = web.TCPSite(r1, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    r2 = web.AppRunner(duplex.create_app(duplex.parser().parse_args([
        "--atd-url", f"ws://127.0.0.1:{port}/atd", "--thinker-url", f"http://127.0.0.1:{port}/v1", "--tts", "fish",
        "--tts-url", f"http://127.0.0.1:{port}"])))
    await r2.setup()
    front = web.TCPSite(r2, "127.0.0.1", 0)
    await front.start()
    url = f"ws://127.0.0.1:{front._server.sockets[0].getsockname()[1]}/v1/realtime"

    async def runner(instruction, task_id, on_progress, set_agent):
        for step in ("computer_use screenshot", "computer_use left_click: Weather"):
            await asyncio.sleep(0.8)
            on_progress("tool", step)
        await asyncio.sleep(0.8)
        return "It is 24 degrees and sunny in Sydney."

    cfg = rv.RealtimeVoiceConfig(url=url, sample_rate=rate, progress_interval_s=0.5, progress_speak_interval_s=0)
    source = rv.StreamingAudioSource()
    holder = {}

    async def on_event(task, kind, text):
        await holder["s"].task_event(task, kind, text)

    tasks = rv.VoiceTaskManager(runner, on_event)
    session = rv.RealtimeVoiceSession(cfg, source, tasks, allow_user=lambda uid: True, name="fish")
    holder["s"] = session
    received = []
    orig = session._on_event

    async def spy(event):
        event["_t"] = time.monotonic()
        received.append(event)
        await orig(event)
    session._on_event = spy
    played = []

    async def player():
        t0, n = time.monotonic(), 0
        while True:
            n += 1
            await asyncio.sleep(max(0, t0 + n * 0.02 - time.monotonic()))
            played.append((time.monotonic(), source.read()))

    await session.start()
    await session.connected.wait()
    t_connect = time.monotonic()
    p = asyncio.ensure_future(player())
    # wait for the third response (the spoken task result) to start playing, then barge in
    while not any(e["type"] == "response.output_audio_transcript.delta" and "sunny" in e.get("delta", "")
                  for e in received):
        assert time.monotonic() - t_connect < 30, "the task result was never spoken"
        await asyncio.sleep(0.02)
    k_now = int((time.monotonic() - t_connect) / 0.32)
    services.events[k_now + 2] = [{"type": "turn_start", "start_ms": 320 * (k_now + 2)}]
    services.events[k_now + 6] = [{"type": "turn_end"}]
    while not any(e["type"] == "response.output_audio_transcript.done" and "what else" in e.get("transcript", "")
                  for e in received):
        assert time.monotonic() - t_connect < 40, "no reply after the interruption"
        await asyncio.sleep(0.02)
    await asyncio.sleep(0.3)
    p.cancel()
    await session.stop()
    await r2.cleanup()
    await r1.cleanup()

    # ── checks ──
    events = [{k: v for k, v in e.items() if k != "_t"} for e in received]
    check_protocol(events)                                          # fish's own protocol invariants
    reqs = services.requests
    print(f"[{rate} Hz] model requests: {len(reqs)}; tts: {services.spoken}")
    tool_msgs = [m for m in reqs[1]["messages"] if m["role"] == "tool"]
    assert json.loads(tool_msgs[0]["content"])["task_id"] == "t1", tool_msgs
    note_msgs = [m for m in reqs[2]["messages"] if m["role"] == "user" and isinstance(m["content"], str)]
    assert any("still working" in m["content"] for m in note_msgs), note_msgs
    assert any("finished" in m["content"] and "sunny" in m["content"] for m in note_msgs), note_msgs
    print("  notes the model saw:", [m["content"][:70] for m in note_msgs])
    starts = [e for e in received if e["type"] == "input_audio_buffer.speech_started"]
    t_int = starts[-1]["_t"]
    cancelled = [e for e in received if e["type"] == "response.done" and e["response"]["status"] == "cancelled"]
    assert cancelled and cancelled[-1]["response"]["status_details"]["reason"] == "turn_detected"
    created = [e["_t"] for e in received if e["type"] == "response.created"]
    next_reply = [t for t in created if t > t_int][0]
    gap = [f for t, f in played if t_int + 0.021 < t < next_reply and f != SILENCE]
    assert not gap, f"{len(gap)} frames of the cut-off reply played after speech_started"
    audible = sum(f != SILENCE for _, f in played) * 0.02
    print(f"  audible playback {audible:.1f} s; responses {len(created)}; interruption cleared the buffer at once")
    assert tasks.get("t1").status == "done"
    print("  OK")


if __name__ == "__main__":
    for rate in (48000, 24000):
        asyncio.run(asyncio.wait_for(main(rate), 90))
