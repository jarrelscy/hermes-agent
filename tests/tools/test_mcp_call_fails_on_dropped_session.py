"""A tool call fails at once when its connection drops, instead of waiting out the tool timeout.

After a keepalive reconnect the old session's pending request never completes; the call used to hang
for the full timeout (600 s for the Windows PC server) before the agent heard anything.
"""
import asyncio
from types import SimpleNamespace

import pytest

from tools.mcp_tool import _await_on_session


def _server(session):
    return SimpleNamespace(session=session, _reconnect_event=asyncio.Event())


def test_result_comes_back_while_session_is_current():
    async def main():
        s = object()
        server = _server(s)

        async def work():
            await asyncio.sleep(0.05)
            return "ok"
        return await _await_on_session(server, s, work(), poll_s=0.01)
    assert asyncio.run(main()) == "ok"


def test_session_replaced_fails_fast():
    async def main():
        s = object()
        server = _server(s)

        async def drop():
            await asyncio.sleep(0.05)
            server.session = object()            # the reconnect swapped in a new session
        asyncio.ensure_future(drop())
        t = asyncio.get_running_loop().time()
        with pytest.raises(ConnectionError, match="dropped"):
            await _await_on_session(server, s, asyncio.sleep(60), poll_s=0.01)
        return asyncio.get_running_loop().time() - t
    assert asyncio.run(main()) < 1


def test_reconnect_requested_fails_fast():
    async def main():
        s = object()
        server = _server(s)
        asyncio.get_running_loop().call_later(0.05, server._reconnect_event.set)
        with pytest.raises(ConnectionError):
            await _await_on_session(server, s, asyncio.sleep(60), poll_s=0.01)
    asyncio.run(main())


def test_dropped_call_is_not_retried_automatically():
    """The program may have partly run, so the session-expiry auto-retry must not re-run it."""
    from tools.mcp_tool import _is_session_expired_error

    async def main():
        s = object()
        server = _server(s)
        server._reconnect_event.set()
        try:
            await _await_on_session(server, s, asyncio.sleep(60), poll_s=0.01)
        except ConnectionError as exc:
            return exc
    assert not _is_session_expired_error(asyncio.run(main()))


def test_closed_transport_requests_reconnect_and_fails_fast():
    """A call on a closed stream (ClosedResourceError) asks for a reconnect at once."""
    import anyio

    async def main():
        s = object()
        server = _server(s)

        async def closed():
            raise anyio.ClosedResourceError()
        with pytest.raises(ConnectionError, match="dropped"):
            await _await_on_session(server, s, closed(), poll_s=0.01)
        return server._reconnect_event.is_set()
    assert asyncio.run(main()) is True
