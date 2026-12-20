"""agent.reasoning_effort_by_platform.<platform> overrides agent.reasoning_effort for that platform's sessions."""
from types import SimpleNamespace
import gateway.run as gr


def _runner(monkeypatch, cfg):
    monkeypatch.setattr(gr, "_load_gateway_runtime_config", lambda: cfg)
    r = gr.GatewayRunner.__new__(gr.GatewayRunner)
    r._session_reasoning_overrides = {}
    r._session_key_for_source = lambda s: "k"
    return r


def test_platform_override(monkeypatch):
    r = _runner(monkeypatch, {"agent": {"reasoning_effort": "low", "reasoning_effort_by_platform": {"discord": "none"}}})
    src = SimpleNamespace(platform=SimpleNamespace(value="discord"))
    out = r._resolve_session_reasoning_config(source=src)
    assert out == {"enabled": False}


def test_other_platforms_keep_global(monkeypatch):
    r = _runner(monkeypatch, {"agent": {"reasoning_effort": "low", "reasoning_effort_by_platform": {"discord": "none"}}})
    src = SimpleNamespace(platform=SimpleNamespace(value="telegram"))
    assert r._resolve_session_reasoning_config(source=src) == {"enabled": True, "effort": "low"}


def test_session_override_still_wins(monkeypatch):
    r = _runner(monkeypatch, {"agent": {"reasoning_effort_by_platform": {"discord": "none"}}})
    r._session_reasoning_overrides = {"k": {"enabled": True, "effort": "high"}}
    src = SimpleNamespace(platform=SimpleNamespace(value="discord"))
    assert r._resolve_session_reasoning_config(source=src) == {"enabled": True, "effort": "high"}
