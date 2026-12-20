"""drop_old_tool_steps: finished requests keep only the request and the final reply.

Voice sessions on Discord never reset, and the model copied the code and workarounds of earlier
requests from their tool calls instead of following its instructions. The request in progress
(everything after the last final reply) is sent untouched.
"""
from agent.context_compressor import drop_old_tool_steps


def _call(i):
    return {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function",
                                                                "function": {"name": "t", "arguments": "{}"}}]}


def _out(i):
    return {"role": "tool", "tool_call_id": f"c{i}", "content": "result"}


def test_finished_requests_lose_their_tool_steps():
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "open notepad"},
        _call(1), _out(1),
        {"role": "assistant", "content": "Done, Notepad is open."},
        {"role": "user", "content": "type hi"},
        _call(2), _out(2),
    ]
    out = drop_old_tool_steps(msgs)
    assert [m["role"] for m in out] == ["system", "user", "assistant", "user", "assistant", "tool"]
    assert out[2]["content"] == "Done, Notepad is open."
    assert out[4]["tool_calls"][0]["id"] == "c2"            # the request in progress is untouched


def test_text_alongside_old_tool_calls_is_kept_without_the_calls():
    msgs = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "Checking.", "tool_calls": _call(1)["tool_calls"]}, _out(1),
        {"role": "assistant", "content": "Done."},
        {"role": "user", "content": "b"},
    ]
    out = drop_old_tool_steps(msgs)
    assert out[1] == {"role": "assistant", "content": "Checking."}
    assert all(m["role"] != "tool" for m in out)


def test_mid_turn_injected_user_message_does_not_cut_the_current_turn():
    msgs = [
        {"role": "user", "content": "a"},
        _call(1), _out(1),
        {"role": "user", "content": "[System: Continue now.]"},
        _call(2), _out(2),
    ]
    assert drop_old_tool_steps(msgs) == msgs                  # no final reply yet: nothing is finished


def test_input_is_not_modified():
    msgs = [{"role": "user", "content": "a"}, _call(1), _out(1), {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "b"}]
    before = [dict(m) for m in msgs]
    drop_old_tool_steps(msgs)
    assert msgs == before
