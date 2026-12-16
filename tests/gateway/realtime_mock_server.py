"""A stand-in OpenAI Realtime (GA) server that behaves like Fish's ``fish_duplex`` on the wire.

What it shares with fish_duplex (realtime/fish_duplex/session.py):

* the session clock is the caller audio received, not wall-clock time; the agent's
  audio goes out paced on that clock, in 0.32 s pieces, 0.1 s ahead of when it is due;
* ``turn_start`` -> stop talking at once (the reply's ``response.done`` is ``cancelled``)
  and ``input_audio_buffer.speech_started``; ``turn_end`` -> ``speech_stopped``,
  ``committed``, ``conversation.item.added`` and a reply;
* a tool call ends the response that carries it; the turn goes on by itself in a new
  response once every ``function_call_output`` is in; the client's ``response.create``
  that follows an output within 5 s is ignored;
* a ``conversation.item.create`` message is added to the history without a reply;
  ``response.create`` starts one only when nothing is in progress.

Turn detection is plain energy: a chunk louder than ``speech_rms`` starts a turn, and
``end_silence_s`` of quiet ends it.  What the agent does is scripted: ``replies`` is a
queue, one entry per reply, each a list of steps ``("say", seconds, transcript)`` or
``("call", name, arguments)``.  An empty queue answers with ``("say", 0.5, "Okay.")``.
The agent's audio is a sine (``tone_hz``) so a client can check what it played.

Run it on its own for manual tests:  python tests/gateway/realtime_mock_server.py --port 8796
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import time
import uuid
from collections import deque

import numpy as np
from aiohttp import WSMsgType, web

PIECE_S, LEAD_S = 0.32, 0.1


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


class MockSession:
    def __init__(self, server: "MockRealtimeServer", ws: web.WebSocketResponse) -> None:
        self.server, self.ws = server, ws
        self.in_rate = self.out_rate = 24000
        self.received = 0                         # caller samples at in_rate: the clock
        self.audio_in: list = []                  # every chunk received (int16 arrays)
        self.history: list = []
        self.tools: list = []
        self.instructions = ""
        self.in_turn = False
        self.quiet_s = 0.0
        self.reply_task: asyncio.Task | None = None
        self.on_air: str | None = None
        self.waiting: dict = {}
        self.tool_output_at = -1e9
        self.queue: deque = deque()               # (due seconds, item id, response id, pcm) of the reply on the air
        self.clock = asyncio.Condition()
        self.events_in: list = []

    @property
    def now(self) -> float:
        return self.received / self.in_rate

    async def send(self, kind: str, **fields) -> None:
        if not self.ws.closed:
            await self.ws.send_str(json.dumps({"type": kind, "event_id": new_id("event"), **fields}))
            self.server.events_out.append({"type": kind, **fields, "_t": time.monotonic()})

    def view(self) -> dict:
        return {"id": "sess_mock", "object": "realtime.session", "type": "realtime", "output_modalities": ["audio"],
                "instructions": self.instructions, "tools": self.tools,
                "audio": {"input": {"format": {"type": "audio/pcm", "rate": self.in_rate}},
                          "output": {"format": {"type": "audio/pcm", "rate": self.out_rate}}}}

    async def run(self) -> None:
        await self.send("session.created", session=self.view())
        playout = asyncio.create_task(self._playout())
        try:
            async for msg in self.ws:
                if msg.type != WSMsgType.TEXT:
                    break
                event = json.loads(msg.data)
                self.events_in.append(event)
                self.server.events_in.append({**event, "_t": time.monotonic()})
                await self._on_client(event)
        finally:
            playout.cancel()
            if self.reply_task:
                self.reply_task.cancel()

    async def _on_client(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "input_audio_buffer.append":
            pcm = np.frombuffer(base64.b64decode(event["audio"]), dtype="<i2")
            self.audio_in.append(pcm)
            self.received += len(pcm)
            await self._detect(pcm)
            async with self.clock:
                self.clock.notify_all()
        elif kind == "session.update":
            s = event.get("session") or {}
            self.instructions = s.get("instructions") or self.instructions
            if "tools" in s:
                self.tools = s["tools"] or []
            audio = s.get("audio") or {}
            fin = (audio.get("input") or {}).get("format") or {}
            fout = (audio.get("output") or {}).get("format") or {}
            if fin.get("rate") and self.received == 0:
                self.in_rate = int(fin["rate"])
            if fout.get("rate"):
                self.out_rate = int(fout["rate"])
            await self.send("session.updated", session=self.view())
        elif kind == "conversation.item.create":
            item = {"id": new_id("item"), **(event.get("item") or {})}
            await self.send("conversation.item.added", item=item, previous_item_id=None)
            await self.send("conversation.item.done", item=item, previous_item_id=None)
            if item.get("type") == "function_call_output":
                self.history.append({"role": "tool", "call_id": item.get("call_id"), "output": item.get("output")})
                self.tool_output_at = time.monotonic()
                fut = self.waiting.pop(item.get("call_id"), None)
                if fut is not None and not fut.done():
                    fut.set_result(item.get("output"))
            elif item.get("type") == "message":
                text = " ".join(c.get("text") or "" for c in item.get("content") or [])
                self.history.append({"role": item.get("role"), "content": text})
        elif kind == "conversation.item.truncate":
            await self.send("conversation.item.truncated", item_id=event.get("item_id"), content_index=0,
                            audio_end_ms=event.get("audio_end_ms") or 0)
        elif kind == "response.create":
            late, self.tool_output_at = time.monotonic() - self.tool_output_at < 5.0, -1e9
            if not late and not self.in_turn and (self.reply_task is None or self.reply_task.done()):
                self._start_reply()
        elif kind == "response.cancel":
            await self._stop("client_cancelled")

    # ── turn taking ──
    async def _detect(self, pcm: np.ndarray) -> None:
        rms = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2))) if len(pcm) else 0.0
        if rms >= self.server.speech_rms:
            self.quiet_s = 0.0
            if not self.in_turn:
                self.in_turn = True
                await self._stop("turn_detected")
                await self.send("input_audio_buffer.speech_started", audio_start_ms=int(self.now * 1000),
                                item_id=new_id("item"))
        elif self.in_turn:
            self.quiet_s += len(pcm) / self.in_rate
            if self.quiet_s >= self.server.end_silence_s:
                self.in_turn = False
                item = {"id": new_id("item"), "type": "message", "role": "user", "status": "completed",
                        "content": [{"type": "input_audio", "transcript": None}]}
                await self.send("input_audio_buffer.speech_stopped", audio_end_ms=int(self.now * 1000), item_id=item["id"])
                await self.send("input_audio_buffer.committed", item_id=item["id"], previous_item_id=None)
                await self.send("conversation.item.added", item=item, previous_item_id=None)
                self.history.append({"role": "user", "content": "<audio>"})
                self._start_reply()

    async def _stop(self, reason: str) -> None:
        task, self.reply_task = self.reply_task, None
        self.queue.clear()
        if task is not None and not task.done():
            task.cancel()
        self.waiting.clear()
        if self.on_air is not None:
            rid, self.on_air = self.on_air, None
            await self.send("response.done", response={"id": rid, "object": "realtime.response", "status": "cancelled",
                                                       "output": [], "status_details": {"type": "cancelled",
                                                                                        "reason": reason}})

    # ── the agent ──
    def _start_reply(self) -> None:
        steps = list(self.server.replies.popleft()) if self.server.replies else [("say", 0.5, "Okay.")]
        self.server.replies_started += 1
        self.server.history_at_reply.append(list(self.history))
        self.reply_task = asyncio.create_task(self._reply(steps))

    async def _reply(self, steps: list) -> None:
        try:
            while steps:
                rid = new_id("resp")
                self.on_air = rid
                await self.send("response.created", response={"id": rid, "object": "realtime.response",
                                                              "status": "in_progress", "output": []})
                output, calls = [], []
                while steps and steps[0][0] == "say":
                    _, seconds, transcript = steps.pop(0)
                    output.append(await self._say(rid, len(output), seconds, transcript))
                while steps and steps[0][0] == "call":
                    _, name, arguments = steps.pop(0)
                    call_id = new_id("call")
                    item = {"id": new_id("item"), "type": "function_call", "call_id": call_id, "name": name,
                            "arguments": json.dumps(arguments), "status": "completed"}
                    place = {"response_id": rid, "output_index": len(output)}
                    await self.send("response.output_item.added", **place, item={**item, "status": "in_progress", "arguments": ""})
                    await self.send("response.function_call_arguments.done", **place, item_id=item["id"], call_id=call_id,
                                    name=name, arguments=item["arguments"])
                    await self.send("response.output_item.done", **place, item=item)
                    output.append(item)
                    calls.append(call_id)
                    self.history.append({"role": "assistant", "call": name, "arguments": arguments})
                await self._drained()
                self.on_air = None
                await self.send("response.done", response={"id": rid, "object": "realtime.response",
                                                           "status": "completed", "output": output})
                if not calls:
                    return
                self.waiting = {c: asyncio.get_running_loop().create_future() for c in calls}
                await asyncio.wait_for(asyncio.gather(*self.waiting.values()), 30)
        except asyncio.CancelledError:
            pass

    async def _say(self, rid: str, index: int, seconds: float, transcript: str) -> dict:
        item_id = new_id("item")
        place = {"response_id": rid, "output_index": index}
        await self.send("response.output_item.added", **place, item={"id": item_id, "type": "message",
                                                                     "role": "assistant", "status": "in_progress",
                                                                     "content": []})
        await self.send("response.content_part.added", **place, item_id=item_id, content_index=0,
                        part={"type": "audio", "transcript": ""})
        n = int(seconds * self.out_rate)
        t = np.arange(n) / self.out_rate
        pcm = (0.3 * 32767 * np.sin(2 * np.pi * self.server.tone_hz * t)).astype(np.int16)
        start, step = self.now, int(PIECE_S * self.out_rate)
        for i in range(0, n, step):
            self.queue.append((start + i / self.out_rate, item_id, rid, pcm[i:i + step]))
        await self._drained()
        await self.send("response.output_audio_transcript.delta", **place, item_id=item_id, content_index=0,
                        delta=transcript)
        await self.send("response.output_audio.done", **place, item_id=item_id, content_index=0)
        await self.send("response.output_audio_transcript.done", **place, item_id=item_id, content_index=0,
                        transcript=transcript)
        item = {"id": item_id, "type": "message", "role": "assistant", "status": "completed",
                "content": [{"type": "output_audio", "transcript": transcript}]}
        await self.send("response.output_item.done", **place, item=item)
        self.history.append({"role": "assistant", "content": transcript})
        return item

    async def _drained(self) -> None:
        while self.queue:
            async with self.clock:
                await self.clock.wait()

    async def _playout(self) -> None:
        """Audio goes out on the session clock, each piece LEAD_S before it is due."""
        while True:
            async with self.clock:
                await self.clock.wait()
            while self.queue and self.queue[0][0] - LEAD_S <= self.now:
                _, item_id, rid, pcm = self.queue.popleft()
                await self.send("response.output_audio.delta", response_id=rid, item_id=item_id, output_index=0,
                                content_index=0, delta=base64.b64encode(pcm.astype("<i2").tobytes()).decode("ascii"))
            async with self.clock:
                self.clock.notify_all()


class MockRealtimeServer:
    def __init__(self, replies=None, speech_rms: float = 1000.0, end_silence_s: float = 0.4,
                 tone_hz: float = 440.0) -> None:
        self.replies: deque = deque(replies or [])
        self.speech_rms, self.end_silence_s, self.tone_hz = speech_rms, end_silence_s, tone_hz
        self.events_in: list = []
        self.events_out: list = []
        self.sessions: list[MockSession] = []
        self.replies_started = 0
        self.history_at_reply: list = []
        self.runner: web.AppRunner | None = None
        self.port = 0

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/v1/realtime"

    async def handler(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(max_msg_size=2 ** 24, protocols=("realtime",))
        await ws.prepare(request)
        session = MockSession(self, ws)
        self.sessions.append(session)
        await session.run()
        return ws

    async def start(self, port: int = 0) -> "MockRealtimeServer":
        app = web.Application()
        app.router.add_get("/v1/realtime", self.handler)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", port)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]
        return self

    async def stop(self) -> None:
        for s in self.sessions:
            await s.ws.close()
        if self.runner is not None:
            await self.runner.cleanup()

    def sent(self, kind: str) -> list:
        return [e for e in self.events_in if e.get("type") == kind]

    def emitted(self, kind: str) -> list:
        return [e for e in self.events_out if e.get("type") == kind]


class MockGatewayRelay:
    """The voice-stack gateway's ``/v1/realtime`` relay (gateway.py ``realtime``) in front of a Realtime server.

    Same auth as the gateway (``Authorization: Bearer``, ``x-api-key`` or the ``openai-insecure-api-key.`` subprotocol;
    401 otherwise), same frame-for-frame pump in both directions.  With ``STREAM_AUDIO=1`` the gateway tees every
    ``input_audio_buffer.append`` into its causal audio encoder as it passes; here the tee records each chunk's arrival
    time, length and loudness (``appends``), which is what that encoder will see.
    """

    def __init__(self, upstream_url: str, api_key: str) -> None:
        self.upstream_url, self.api_key = upstream_url, api_key
        self.appends: list = []                     # (arrival monotonic, samples, rms)
        self.rejected = 0
        self.runner: web.AppRunner | None = None
        self.port = 0
        self.rate = 24000

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/v1/realtime"

    def _authorized(self, request: web.Request) -> bool:
        import hmac
        given = request.headers.get("x-api-key") or ""
        auth = request.headers.get("Authorization", "")
        if auth.lower().startswith("bearer "):
            given = auth[7:].strip()
        for proto in request.headers.get("Sec-WebSocket-Protocol", "").split(","):
            proto = proto.strip()
            if proto.startswith("openai-insecure-api-key."):
                given = proto[len("openai-insecure-api-key."):]
        return bool(self.api_key) and hmac.compare_digest(given.encode(), self.api_key.encode())

    def _tee(self, data: str) -> None:
        if '"input_audio_buffer.append"' not in data and '"session.update"' not in data:
            return
        event = json.loads(data)
        if event.get("type") == "session.update":
            rate = ((((event.get("session") or {}).get("audio") or {}).get("input") or {}).get("format") or {}).get("rate")
            self.rate = int(rate or self.rate)
            return
        pcm = np.frombuffer(base64.b64decode(event["audio"]), dtype="<i2")
        level = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2))) if len(pcm) else 0.0
        self.appends.append((time.monotonic(), len(pcm), level))

    async def handler(self, request: web.Request) -> web.StreamResponse:
        import aiohttp
        if not self._authorized(request):
            self.rejected += 1
            raise web.HTTPUnauthorized(text='{"error": "invalid or missing API key"}', content_type="application/json")
        protos = [p.strip() for p in request.headers.get("Sec-WebSocket-Protocol", "").split(",") if p.strip()]
        ws = web.WebSocketResponse(max_msg_size=2 ** 24, heartbeat=30, protocols=[p for p in protos if p == "realtime"])
        await ws.prepare(request)
        async with aiohttp.ClientSession() as http:
            upstream = await http.ws_connect(self.upstream_url, max_msg_size=2 ** 24, heartbeat=30)

            async def pump(src, dst, tee):
                async for m in src:
                    if m.type == WSMsgType.TEXT:
                        if tee:
                            self._tee(m.data)
                        await dst.send_str(m.data)
                    elif m.type == WSMsgType.BINARY:
                        await dst.send_bytes(m.data)
                    else:
                        break
                await dst.close()

            tasks = [asyncio.create_task(pump(ws, upstream, True)), asyncio.create_task(pump(upstream, ws, False))]
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in tasks:
                t.cancel()
            await upstream.close()
        await ws.close()
        return ws

    async def start(self) -> "MockGatewayRelay":
        app = web.Application()
        app.router.add_get("/v1/realtime", self.handler)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]
        return self

    async def stop(self) -> None:
        if self.runner is not None:
            await self.runner.cleanup()


async def _main(port: int) -> None:
    server = await MockRealtimeServer().start(port)
    print(f"mock realtime server on {server.url}")
    await asyncio.Event().wait()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8796)
    asyncio.run(_main(p.parse_args().port))
