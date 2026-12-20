"""mcp_servers.<name>.screen_click: register a precise-click tool next to the server's cua_run_code."""
from tests.tools.test_mcp_tool_notes import _discover


def test_click_tool_is_registered_when_enabled():
    reg = _discover("pcc", {"command": "x", "screen_click": True}, [("cua_run_code", "Run."), ("other", "O.")])
    s = reg.get_schema("mcp__pcc__click")
    assert s and "target" in s["parameters"]["properties"]
    assert reg.get_toolset_for_tool("mcp__pcc__click") == "mcp-pcc"


def test_no_click_tool_by_default_or_without_cua_run_code():
    assert not _discover("pcd", {"command": "x"}, [("cua_run_code", "Run.")]).get_schema("mcp__pcd__click")
    assert not _discover("pce", {"command": "x", "screen_click": True}, [("run", "Run.")]).get_schema("mcp__pce__click")
