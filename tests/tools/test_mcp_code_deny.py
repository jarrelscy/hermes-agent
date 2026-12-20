"""mcp_servers.<name>.tools.deny_code: refuse tool calls whose code argument matches a pattern (before it leaves Hermes)."""
from tools.mcp_tool import _denied_code


CFG = {"tools": {"deny_code": [r"node:fs|fs/promises|require\(['\"]fs", r"child_process", r"(?i)appdata|localstate|tabstate|cookies"]}}


def test_file_system_and_app_data_access_is_refused():
    assert _denied_code(CFG, {"code": "const fs = await import('node:fs/promises'); await fs.readdir('C:\\\\x')"})
    assert _denied_code(CFG, {"code": "await import('node:child_process')"})
    assert _denied_code(CFG, {"code": "inspect('C:\\\\Users\\\\someone\\\\AppData\\\\Local\\\\Packages')"})


def test_normal_programs_pass():
    assert _denied_code(CFG, {"code": "const r = await H.do(FG.win, [['tap', 500, 40]]); inspect(r.shot)"}) is None
    assert _denied_code({}, {"code": "await import('node:fs')"}) is None
    assert _denied_code(CFG, {}) is None
