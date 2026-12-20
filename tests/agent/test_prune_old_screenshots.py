"""Only the most recent screenshots in tool results go to the model."""
from agent.context_compressor import prune_old_tool_images


def _shot(i):
    return {"role": "tool", "tool_call_id": f"c{i}", "content": [
        {"type": "text", "text": f"step {i}"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{i}"}}]}


def _kept(msgs):
    return [m["tool_call_id"] for m in msgs if isinstance(m.get("content"), list)
            and any(p.get("type") == "image_url" for p in m["content"])]


def test_few_images_untouched():
    msgs = [{"role": "user", "content": "go"}] + [_shot(i) for i in range(5)]
    out = prune_old_tool_images(msgs, keep=2, step=4)
    assert _kept(out) == ["c0", "c1", "c2", "c3", "c4"]


def test_cutoff_moves_in_steps():
    msgs = [_shot(i) for i in range(6)]
    out = prune_old_tool_images(msgs, keep=2, step=4)
    assert _kept(out) == ["c4", "c5"]
    assert out[0]["content"][1]["text"].startswith("[screenshot removed")
    assert out[0]["content"][0]["text"] == "step 0"           # text kept
    # one more image: cutoff stays put, so earlier messages are byte-identical
    out7 = prune_old_tool_images([_shot(i) for i in range(7)], keep=2, step=4)
    assert out7[:6] == out
    assert _kept(out7) == ["c4", "c5", "c6"]


def test_does_not_mutate_input():
    msgs = [_shot(i) for i in range(8)]
    prune_old_tool_images(msgs, keep=2, step=4)
    assert _kept(msgs) == [f"c{i}" for i in range(8)]


def test_user_images_are_left_alone():
    user = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:x"}}]}
    out = prune_old_tool_images([user] + [_shot(i) for i in range(10)], keep=2, step=4)
    assert out[0] is user
