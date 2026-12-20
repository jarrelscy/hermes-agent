"""browser_snapshot(diff=True): only what changed since the last snapshot (DSH-style showDiff)."""
import json

import pytest

from tools import browser_tool as bt

PAGE_A = """- dialog "Update selected scopes"
  - button "Close" [ref=e3]
  - combobox "Filter" [expanded=false, ref=e11]
  - row "Gmail"
    - checkbox "Select row" [checked=false, ref=e20]
  - button "Update" [ref=e30]"""

# Same page after a click: refs renumbered, one checkbox ticked, a toast added.
PAGE_B = """- dialog "Update selected scopes"
  - button "Close" [ref=e4]
  - combobox "Filter" [expanded=false, ref=e12]
  - row "Gmail"
    - checkbox "Select row" [checked=true, ref=e21]
  - button "Update" [ref=e31]
  - alert "1 scope selected" [ref=e32]"""


def test_diff_ignores_renumbered_refs_and_shows_changes():
    out = bt._snapshot_diff(PAGE_A, PAGE_B)
    assert 'checkbox "Select row" [checked=true, ref=e21]' in out
    assert 'alert "1 scope selected" [ref=e32]' in out
    assert "checked=false" in out                      # the removed line is shown too
    assert 'button "Close"' not in out                 # unchanged apart from its ref


def test_diff_of_identical_pages_says_so():
    assert "No changes" in bt._snapshot_diff(PAGE_A, PAGE_A.replace("e3", "e9"))


def _fake_runner(pages):
    it = iter(pages)

    def run(task_id, cmd, args, **kw):
        assert cmd == "snapshot"
        return {"success": True, "data": {"snapshot": next(it), "refs": {"e1": {}}}}
    return run


@pytest.fixture
def local(monkeypatch):
    monkeypatch.setattr(bt, "_is_camofox_mode", lambda: False)
    monkeypatch.setattr(bt, "_is_local_backend", lambda: True)
    bt._LAST_SNAPSHOT.clear()


def test_snapshot_diff_flag(local, monkeypatch):
    monkeypatch.setattr(bt, "_run_browser_command", _fake_runner([PAGE_A, PAGE_B]))
    first = json.loads(bt.browser_snapshot(diff=True, task_id="t"))
    assert "Update selected scopes" in first["snapshot"]          # nothing to diff against: full view
    second = json.loads(bt.browser_snapshot(diff=True, task_id="t"))
    assert second.get("diff") is True
    assert "alert" in second["snapshot"] and 'button "Close"' not in second["snapshot"]


def test_snapshot_without_diff_is_unchanged(local, monkeypatch):
    monkeypatch.setattr(bt, "_run_browser_command", _fake_runner([PAGE_A, PAGE_B]))
    bt.browser_snapshot(task_id="t")
    full = json.loads(bt.browser_snapshot(task_id="t"))
    assert 'button "Close"' in full["snapshot"] and "diff" not in full


def test_schema_has_diff():
    schema = next(s for s in bt.BROWSER_TOOL_SCHEMAS if s["name"] == "browser_snapshot")
    assert "diff" in schema["parameters"]["properties"]
