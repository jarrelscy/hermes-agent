"""The webtop must be driven through the browser_* tools, not terminal CDP scripts.

Benchmarks (Dec 2026) showed the agent hand-writing websocket CDP clients in the
terminal for "in the webtop browser" requests: 10-20 model calls and 30-110 s
for pages the browser tools read in 2-3 calls, and `curl | python` pipes that
stopped voice requests at the command-approval prompt.
"""

import json

import pytest

from tools import browser_tool
from tools import browser_webtop_pool as pool


ENTRY = {"container": "hermes-wt-0123456789ab", "running": True,
         "cdp_port": 9227, "novnc_port": 3215}


def test_webtop_note_points_at_browser_tools(monkeypatch):
    monkeypatch.setattr(pool, "peek_entry", lambda task_id: dict(ENTRY))
    note = pool.describe_task_webtop("t1")
    assert "hermes-wt-0123456789ab" in note
    assert "browser_cdp" in note and "browser_console" in note
    assert "Don't write CDP/websocket scripts in the terminal" in note
    assert "only for diagnostics" in note


def test_webtop_note_empty_without_entry(monkeypatch):
    monkeypatch.setattr(pool, "peek_entry", lambda task_id: None)
    assert pool.describe_task_webtop("t1") == ""


@pytest.mark.parametrize("command", [
    'curl -s "$HERMES_WEBTOP_CDP_URL/json/list"',
    "curl -s http://127.0.0.1:9227/json | head",
    "node cdp.mjs nav https://example.com  # ws://127.0.0.1:9227/devtools/page/AB",
    "docker exec $HERMES_WEBTOP_CONTAINER curl -s 127.0.0.1:9222/json",
    "python3 -c 'print(t[\"webSocketDebuggerUrl\"])'",
    "curl localhost:9227/json/version",
])
def test_cdp_hint_fires_for_raw_cdp_commands(command):
    assert pool.cdp_scripting_hint(command, ENTRY) == pool.CDP_SCRIPTING_HINT


@pytest.mark.parametrize("command", [
    "ls ~/Downloads",
    "curl -s https://example.com/api/json",
    "docker ps --format '{{.Names}}' | grep hermes-wt",
    "curl -s http://127.0.0.1:92270/",
    "",
])
def test_cdp_hint_silent_for_other_commands(command):
    assert pool.cdp_scripting_hint(command, ENTRY) == ""


def test_browser_guidance_forbids_terminal_cdp_scripts():
    from agent.prompt_builder import BROWSER_GUIDANCE
    assert "Unless the user asked for the browser" in BROWSER_GUIDANCE
    assert "do not write your own CDP or websocket scripts" in BROWSER_GUIDANCE
    assert "browser_cdp" in BROWSER_GUIDANCE


def _navigate_with_features(monkeypatch, features):
    session = {"session_name": "s", "features": dict(features), "_first_nav": True}
    monkeypatch.setattr(browser_tool, "_get_session_info", lambda key: session)
    monkeypatch.setattr(browser_tool, "_is_camofox_mode", lambda: False)
    monkeypatch.setattr(browser_tool, "_is_local_backend", lambda: True)
    monkeypatch.setattr(browser_tool, "check_website_access", lambda url: None)
    monkeypatch.setattr(browser_tool, "_maybe_start_recording", lambda key: None)
    monkeypatch.setattr(browser_tool, "_update_session_activity", lambda key: None)

    def fake_run(key, cmd, args=None, timeout=None, **kw):
        if cmd == "open":
            return {"success": True, "data": {"title": "Example", "url": args[0]}}
        return {"success": True, "data": {"snapshot": "- heading \"Example\"", "refs": {}}}

    monkeypatch.setattr(browser_tool, "_run_browser_command", fake_run)
    return json.loads(browser_tool.browser_navigate("https://example.com/", task_id="t-steer"))


@pytest.mark.parametrize("features", [{"cdp_override": True}, {"local": True}])
def test_no_cloud_stealth_warning_for_cdp_or_local_browser(monkeypatch, features):
    out = _navigate_with_features(monkeypatch, features)
    assert out["success"] is True
    assert "stealth_warning" not in out
    assert "stealth_features" not in out


def test_cloud_session_keeps_stealth_warning(monkeypatch):
    out = _navigate_with_features(monkeypatch, {"basic_stealth": True})
    assert "stealth_warning" in out


# ── browser_console eval gate: block secrets, not routine page work ─────────

@pytest.mark.parametrize("expr", [
    "document.querySelector('#cookie-banner button').click()",
    "[...document.querySelectorAll('button')].find(b => b.innerText === 'Accept cookies').click()",
    "[...document.querySelectorAll('button,input[type=submit]')].find(b=>/Search/i.test(b.innerText||b.value||'')).click()",
    "(() => { const i = document.querySelector('input[type=search]'); i.value = 'asyncio.gather'; return i.value; })()",
    "JSON.stringify([...document.querySelectorAll('input:not([type=hidden])')].map(e => ({name: e.name, val: e.value})))",
    "document.title + ' ' + document.querySelector('main').innerText.slice(0, 3000)",
])
def test_eval_gate_allows_routine_page_work(expr):
    assert browser_tool._risky_browser_eval_reason(expr) is None


@pytest.mark.parametrize("expr", [
    "document.cookie",
    'document["cookie"]',
    'document["coo" + "kie"]',
    'document["co\\x6fkie"]',
    "document.querySelector('input[type=password]').value",
    "document.querySelector('[autocomplete=cc-number]').value",
    "fetch('/api/me')",
    'globalThis["fetch"]("/exfil")',
    "localStorage.getItem('token')",
    "navigator.clipboard.readText()",
])
def test_eval_gate_still_blocks_secrets_and_network(expr):
    assert browser_tool._risky_browser_eval_reason(expr) is not None


# ── click/press: settle, then report the page so no extra snapshot call ──────

def _fake_browser(monkeypatch, pages):
    """pages: list of (url, title, snapshot) served for successive settles."""
    state = {"i": -1}
    calls = []

    def fake_run(key, cmd, args=None, timeout=None, **kw):
        calls.append(cmd)
        if cmd in ("click", "press"):
            state["i"] += 1
            return {"success": True, "data": {}}
        url, title, snap = pages[max(state["i"], 0)]
        if cmd == "eval":
            return {"success": True, "data": {"result": json.dumps({"url": url, "title": title})}}
        if cmd == "snapshot":
            return {"success": True, "data": {"snapshot": snap, "refs": {}}}
        return {"success": True, "data": {}}

    monkeypatch.setattr(browser_tool, "_run_browser_command", fake_run)
    monkeypatch.setattr(browser_tool, "_is_camofox_mode", lambda: False)
    monkeypatch.setattr(browser_tool, "_last_session_key", lambda t: "k")
    monkeypatch.setattr(browser_tool, "_blocked_private_page_action", lambda *a: None)
    monkeypatch.setattr(browser_tool, "_post_action_report_enabled", lambda: True)
    browser_tool._LAST_SNAPSHOT.pop(("k", False), None)
    browser_tool._LAST_PAGE_URL.pop("k", None)
    return calls


def test_press_on_same_page_returns_diff(monkeypatch):
    base = '- searchbox "Search" [ref=e1]'
    _fake_browser(monkeypatch, [("https://a.test/", "A", base + '\n- listitem "result one" [ref=e2]')])
    browser_tool._LAST_SNAPSHOT[("k", False)] = base
    browser_tool._LAST_PAGE_URL["k"] = "https://a.test/"
    out = json.loads(browser_tool.browser_press("Enter", task_id="t"))
    assert out["success"] and out["url"] == "https://a.test/"
    assert "+ - listitem \"result one\"" in out["changes"]
    assert "snapshot" not in out


def test_click_that_navigates_returns_new_snapshot(monkeypatch):
    calls = _fake_browser(monkeypatch, [("https://b.test/item", "Item", '- heading "Item page" [ref=e1]')])
    browser_tool._LAST_SNAPSHOT[("k", False)] = '- link "Item" [ref=e9]'
    browser_tool._LAST_PAGE_URL["k"] = "https://b.test/"
    out = json.loads(browser_tool.browser_click("e9", task_id="t"))
    assert out["clicked"] == "@e9" and out["title"] == "Item"
    assert "Item page" in out["snapshot"]
    assert calls[:3] == ["click", "eval", "snapshot"]
    assert browser_tool._LAST_PAGE_URL["k"] == "https://b.test/item"


def test_report_can_be_disabled(monkeypatch):
    calls = _fake_browser(monkeypatch, [("https://a.test/", "A", "x")])
    monkeypatch.setattr(browser_tool, "_post_action_report_enabled", lambda: False)
    out = json.loads(browser_tool.browser_click("e1", task_id="t"))
    assert calls == ["click"] and "url" not in out


def test_report_failure_never_breaks_the_action(monkeypatch):
    _fake_browser(monkeypatch, [("https://a.test/", "A", "x")])
    monkeypatch.setattr(browser_tool, "_settle_page", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    out = json.loads(browser_tool.browser_press("Tab", task_id="t"))
    assert out == {"success": True, "pressed": "Tab"}
