"""No keepalive ping while an elicitation waits for the user.

The SDK runs the elicitation callback inside the session's receive loop, so a ping sent while the
user is deciding cannot get its reply read. The ping timed out after 30 s, the keepalive reconnected,
and the reconnect killed the pending approval and the tool call (seen with DSH app-access prompts
answered from Discord).
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from tools.mcp_tool import ElicitationHandler, MCPServerTask


def _one_keepalive_cycle(task):
    """Run _wait_for_lifecycle_event through one keepalive timeout, then shut down."""
    import tools.mcp_tool as mcp_mod
    real_wait, cycles = asyncio.wait, {"n": 0}

    async def fake_wait(tasks, timeout=None, return_when=None):
        cycles["n"] += 1
        if cycles["n"] == 1:
            return set(), set(tasks)
        task._shutdown_event.set()
        return await real_wait(tasks, timeout=0.5, return_when=return_when or asyncio.FIRST_COMPLETED)

    async def run():
        mcp_mod.asyncio.wait = fake_wait
        try:
            return await task._wait_for_lifecycle_event()
        finally:
            mcp_mod.asyncio.wait = real_wait
    return asyncio.run(run())


def test_keepalive_skips_ping_while_elicitation_pending():
    task = MCPServerTask("pc")
    task.session = SimpleNamespace(send_ping=AsyncMock(), list_tools=AsyncMock())
    task._elicitations_pending = 1
    reason = _one_keepalive_cycle(task)
    assert reason == "shutdown"
    task.session.send_ping.assert_not_called()


def test_keepalive_pings_when_nothing_pending():
    task = MCPServerTask("pc")
    task.session = SimpleNamespace(send_ping=AsyncMock(), list_tools=AsyncMock())
    _one_keepalive_cycle(task)
    task.session.send_ping.assert_called_once()


def test_elicitation_counts_itself_pending_until_answered(monkeypatch):
    owner = MCPServerTask("pc")
    handler = ElicitationHandler("pc", {"timeout": 5}, owner=owner)
    seen = {}

    def consent(*a, **kw):
        seen["pending"] = owner._elicitations_pending
        return "decline"

    import tools.approval
    monkeypatch.setattr(tools.approval, "request_elicitation_consent", consent)
    params = SimpleNamespace(mode="form", message="Allow?", requestedSchema={})
    asyncio.run(handler(None, params))
    assert seen["pending"] == 1
    assert owner._elicitations_pending == 0
