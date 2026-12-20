"""A tool that answers with an error (isError) is a working server: it must not trip the circuit breaker.

Computer-use programs fail routinely (WINDOW_MINIMIZED, a label that is not on screen); three in a row marked the
Windows PC server "unreachable" for a minute and blocked every call, including in new sessions.
"""
import json
from unittest.mock import MagicMock

from tests.tools.test_mcp_circuit_breaker import _install_stub_server, _cleanup


def test_tool_level_errors_do_not_open_the_breaker(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from tools import mcp_tool
    from tools.mcp_tool import _make_tool_handler

    async def _program_failed(*a, **kw):
        result = MagicMock(); result.isError = True
        block = MagicMock(); block.text = "code run failed (exception): ToolCallError: WINDOW_MINIMIZED"
        result.content = [block]; result.structuredContent = None
        return result

    _install_stub_server(mcp_tool, "srv2", _program_failed)
    mcp_tool._ensure_mcp_loop()
    try:
        handler = _make_tool_handler("srv2", "tool1", 10.0)
        for _ in range(mcp_tool._CIRCUIT_BREAKER_THRESHOLD + 2):
            parsed = json.loads(handler({}))
            assert "WINDOW_MINIMIZED" in parsed["error"]          # the real error, not "unreachable"
        assert mcp_tool._server_error_counts.get("srv2", 0) == 0
    finally:
        _cleanup(mcp_tool, "srv2")
