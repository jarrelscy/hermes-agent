"""Last-used column on the LAN webtop dashboard."""
import json

import pytest

wd = pytest.importorskip("tools.webtop_dashboard")


def test_last_interacted_picks_most_recent_source():
    assert wd._last_interacted(100.0, 200.0) == (200.0, "you")
    assert wd._last_interacted(300.0, 200.0) == (300.0, "agent")
    assert wd._last_interacted(None, None) == (0.0, "")
    assert wd._last_interacted("bad", 50.0) == (50.0, "you")


@pytest.mark.parametrize("delta,text", [(5, "just now"), (125, "2m ago"),
                                        (3 * 3600, "3h ago"), (3 * 86400, "3d ago")])
def test_ago(delta, text):
    assert wd._ago(1000.0 + 0, now=1000.0 + delta) == text


def test_ago_never():
    assert wd._ago(0) == "never"


def test_visits_persist_and_throttle(tmp_path, monkeypatch):
    f = tmp_path / "visits.json"
    monkeypatch.setattr(wd, "VISITS_FILE", f)
    monkeypatch.setattr(wd, "_VISITS", {})
    monkeypatch.setattr(wd, "_visits_saved_at", 0.0)
    wd._record_visit("c1", now=1000.0)
    assert json.loads(f.read_text()) == {"c1": 1000.0}
    wd._record_visit("c1", now=1005.0)  # inside the throttle window
    assert json.loads(f.read_text()) == {"c1": 1000.0}
    assert wd._VISITS["c1"] == 1005.0
    monkeypatch.setattr(wd, "_VISITS", {})
    wd._load_visits()
    assert wd._VISITS == {"c1": 1000.0}


def test_rows_render_last_used_and_sort_recent_first(monkeypatch):
    monkeypatch.setattr(wd, "_gateway_idle_ttl", lambda: 0)
    base = dict(container="c", running=True, uptime="1m", cdp_port=1, novnc_port=2,
                lan_port=None, warm="cold", warm_domain="", title="", url="")
    rows = [dict(base, task_id="task-zz-old", last_ts=0.0, last_by=""),
            dict(base, task_id="task-zz-new", last_ts=1.0, last_by="you")]
    rows.sort(key=lambda r: (not r["running"], -r["last_ts"], r["task_id"]))
    page = wd._render(rows, "h")
    assert "Last used" in page
    assert page.index("task-zz-new") < page.index("task-zz-old")
    assert "never" in page
