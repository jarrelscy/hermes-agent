"""Adaptive reasoning: a request starts with the session's setting (thinking off for voice) and switches to
thinking for the rest of the request once it struggles: a tool error or refusal, or more than N steps.

Easy voice tasks keep their ~2 s first action; hard ones get to plan instead of trying one idea after another.
"""
from types import SimpleNamespace

from agent.adaptive_reasoning import apply_adaptive_reasoning, settings_for_platform

OFF = {"enabled": False}
CFG = {"escalate_to": "low", "after_steps": 6, "on_error": True}


def _agent():
    return SimpleNamespace(reasoning_config=OFF, _adaptive_reasoning=CFG, _adaptive_state={})


def _call(i):
    return {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "t", "arguments": "{}"}}]}


def _out(i, text):
    return {"role": "tool", "tool_call_id": f"c{i}", "content": text}


def test_first_steps_keep_the_session_setting():
    a = _agent()
    msgs = [{"role": "user", "content": "open notepad"}]
    apply_adaptive_reasoning(a, 1, msgs)
    assert a.reasoning_config == OFF
    apply_adaptive_reasoning(a, 2, msgs + [_call(1), _out(1, '{"result": "ok"}')])
    assert a.reasoning_config == OFF


def test_an_error_switches_thinking_on_for_the_rest_of_the_request():
    a = _agent()
    msgs = [{"role": "user", "content": "x"}]
    apply_adaptive_reasoning(a, 1, msgs)
    msgs += [_call(1), _out(1, '{"error": "code run failed (exception): ToolCallError: NATIVE_OPERATION"}')]
    apply_adaptive_reasoning(a, 2, msgs)
    assert a.reasoning_config == {"enabled": True, "effort": "low"}
    msgs += [_call(2), _out(2, '{"result": "ok"}')]
    apply_adaptive_reasoning(a, 3, msgs)
    assert a.reasoning_config == {"enabled": True, "effort": "low"}       # sticky within the request


def test_refusals_and_failed_programs_in_results_count_as_errors():
    for text in ('{"result": "Refused: this program reads files"}', '{"result": "code run failed (exception): boom"}'):
        a = _agent()
        apply_adaptive_reasoning(a, 1, [])
        apply_adaptive_reasoning(a, 2, [_call(1), _out(1, text)])
        assert a.reasoning_config["enabled"] is True


def test_many_steps_switch_thinking_on():
    a = _agent()
    apply_adaptive_reasoning(a, 1, [])
    for step in range(2, 7):
        apply_adaptive_reasoning(a, step, [])
        assert a.reasoning_config == OFF
    apply_adaptive_reasoning(a, 7, [])
    assert a.reasoning_config["enabled"] is True


def test_next_request_starts_off_again():
    a = _agent()
    apply_adaptive_reasoning(a, 1, [])
    apply_adaptive_reasoning(a, 2, [_call(1), _out(1, '{"error": "x"}')])
    assert a.reasoning_config["enabled"] is True
    apply_adaptive_reasoning(a, 1, [{"role": "user", "content": "next"}])
    assert a.reasoning_config == OFF


def test_off_when_not_configured():
    a = SimpleNamespace(reasoning_config=OFF, _adaptive_reasoning=None, _adaptive_state={})
    apply_adaptive_reasoning(a, 9, [_call(1), _out(1, '{"error": "x"}')])
    assert a.reasoning_config == OFF


def test_settings_for_platform():
    cfg = {"reasoning_adaptive_by_platform": {"discord": {"escalate_to": "low"}}}
    assert settings_for_platform(cfg, "discord")["escalate_to"] == "low"
    assert settings_for_platform(cfg, "discord")["after_steps"] == 6
    assert settings_for_platform(cfg, "telegram") is None
    assert settings_for_platform({}, "discord") is None
