"""cua-driver 0.76 compatibility: delivery_mode, element tokens, refocus."""

from typing import Any, Dict, List, Optional, Tuple

import pytest

from tools.computer_use.cua_backend import CuaDriverBackend


def _ok(data: Any = "ok", sc: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {"data": data, "images": [], "structuredContent": sc, "isError": False}


def _err(code: str) -> Dict[str, Any]:
    return {"data": code, "images": [], "structuredContent": {"code": code}, "isError": True}


class FakeSession:
    """Records calls; replies from a per-tool queue (default: ok)."""

    def __init__(self, params: Optional[Dict[str, set]] = None):
        self.calls: List[Tuple[str, Dict[str, Any]]] = []
        self.replies: Dict[str, List[Dict[str, Any]]] = {}
        self._params = params or {}

    def accepts_arg(self, tool: str, arg: str) -> bool:
        p = self._params.get(tool)
        return True if p is None else arg in p

    def supports_capability(self, capability: str, tool: Optional[str] = None) -> bool:
        return False

    def call_tool(self, name: str, args: Dict[str, Any], timeout: float = 30.0):
        self.calls.append((name, dict(args)))
        q = self.replies.get(name)
        if q:
            return q.pop(0)
        if name == "list_windows":
            return _ok(sc={"windows": [
                {"pid": 7, "window_id": 70, "app_name": "Xfdesktop", "title": "Desktop"},
                {"pid": 111, "window_id": 222, "app_name": "Google-chrome", "title": "x"},
            ]})
        return _ok()


def _backend(container: Optional[str] = None, params=None) -> Tuple[CuaDriverBackend, FakeSession]:
    b = CuaDriverBackend(container=container)
    s = FakeSession(params)
    b._session = s  # type: ignore[assignment]
    b._active_pid = 111
    b._active_window_id = 222
    return b, s


@pytest.fixture(autouse=True)
def _no_delivery_env(monkeypatch):
    monkeypatch.delenv("HERMES_COMPUTER_USE_DELIVERY", raising=False)
    monkeypatch.setattr("tools.computer_use.cua_backend.time.sleep", lambda s: None)


def test_container_input_defaults_to_foreground_with_window_id():
    b, s = _backend(container="hermes-wt-x")
    assert b.type_text("hi").ok
    assert b.key("ctrl+l").ok
    assert b.key("return").ok
    for name, args in s.calls:
        assert args["delivery_mode"] == "foreground", name
        assert args["window_id"] == 222, name


def test_host_keeps_background_default():
    b, s = _backend(container=None)
    b.click(x=1, y=2)
    assert "delivery_mode" not in s.calls[0][1]


def test_auto_policy_escalates_on_background_unavailable(monkeypatch):
    monkeypatch.setenv("HERMES_COMPUTER_USE_DELIVERY", "auto")
    b, s = _backend(container=None)
    s.replies["click"] = [_err("background_unavailable"), _ok("clicked")]
    res = b.click(x=1, y=2)
    assert res.ok
    assert [c[1].get("delivery_mode") for c in s.calls] == [None, "foreground"]


def test_foreground_unavailable_refocuses_then_retries():
    b, s = _backend(container="hermes-wt-x")
    s.replies["press_key"] = [_err("foreground_unavailable"), _ok("pressed")]
    res = b.key("a")
    assert res.ok
    names = [c[0] for c in s.calls]
    assert names == ["press_key", "list_windows", "bring_to_front", "bring_to_front", "press_key"]
    # Another window first (the desktop), then the target.
    assert s.calls[2][1]["window_id"] == 70
    assert s.calls[3][1]["window_id"] == 222


def test_no_delivery_mode_when_tool_lacks_it():
    b, s = _backend(container="hermes-wt-x", params={"press_key": {"pid", "key", "session"}})
    b.key("a")
    name, args = s.calls[0]
    assert "delivery_mode" not in args and "window_id" not in args


def test_element_index_becomes_token_when_driver_dropped_it():
    params = {"click": {"pid", "window_id", "element_token", "button", "session", "delivery_mode"}}
    b, s = _backend(container="hermes-wt-x", params=params)
    b._snapshot_tokens = {5: "s0000002a:5"}
    assert b.click(element=5).ok
    args = s.calls[0][1]
    assert "element_index" not in args
    assert args["element_token"] == "s0000002a:5"


def test_element_index_without_token_fails_cleanly():
    params = {"click": {"pid", "window_id", "element_token", "button", "session"}}
    b, s = _backend(params=params)
    res = b.click(element=9)
    assert not res.ok and "capture" in res.message
    assert s.calls == []


def test_element_index_kept_for_old_drivers():
    b, s = _backend()  # schema unknown -> old behaviour
    b.click(element=5)
    assert s.calls[0][1]["element_index"] == 5
