"""mcp_servers.<name>.tools.notes: text appended to an MCP tool's description.

The notes go in the tool list, which is sent first in every request and stays in the
server's prefix cache, so a model can use them without spending a turn to fetch them.
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import patch

from tests.tools.test_mcp_tool import _make_mcp_tool, _make_mock_server


def _discover(name, config, tools):
    from tools.registry import ToolRegistry
    from tools.mcp_tool import _discover_and_register_server, _servers

    reg = ToolRegistry()
    server = _make_mock_server(name, session=SimpleNamespace(),
                               tools=[_make_mcp_tool(n, d) for n, d in tools])

    async def fake_connect(_name, _config):
        return server

    async def run():
        with patch("tools.mcp_tool._connect_server", side_effect=fake_connect), \
             patch("tools.registry.registry", reg), \
             patch("toolsets.create_custom_toolset"):
            return await _discover_and_register_server(name, config)

    try:
        asyncio.run(run())
    finally:
        _servers.pop(name, None)
    return reg


def test_text_note_is_appended_to_that_tool_only():
    reg = _discover("pc", {"command": "x", "tools": {"notes": {"run": "Use cua.getApp first."}}},
                    [("run", "Run a program."), ("reset", "Reset.")])
    assert reg.get_schema("mcp__pc__run")["description"] == "Run a program.\n\nUse cua.getApp first."
    assert reg.get_schema("mcp__pc__reset")["description"] == "Reset."


def test_file_note_is_read_from_disk(tmp_path):
    f = tmp_path / "cheat.md"
    f.write_text("Cheat sheet line\n")
    reg = _discover("pc2", {"command": "x", "tools": {"notes": {"run": f"file:{f}"}}}, [("run", "Run.")])
    assert reg.get_schema("mcp__pc2__run")["description"] == "Run.\n\nCheat sheet line"


def test_missing_file_leaves_description_alone(tmp_path):
    reg = _discover("pc3", {"command": "x", "tools": {"notes": {"run": f"file:{tmp_path}/nope.md"}}},
                    [("run", "Run.")])
    assert reg.get_schema("mcp__pc3__run")["description"] == "Run."
