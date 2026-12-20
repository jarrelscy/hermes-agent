"""The skills index must not flip because the gateway's kanban watcher briefly sets HERMES_KANBAN_BOARD.

The watcher pins the board in os.environ during auto-decompose; if the first prompt of a gateway process was built
in that window, every session in that process listed the kanban skills, and sessions from different processes had
different system prompts, so prefix caches (GPU and LMCache) missed from that point on.
"""
import agent.skill_utils as su


def test_board_env_alone_does_not_activate_kanban(monkeypatch):
    su._ENV_DETECT_CACHE.clear()
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "main")
    monkeypatch.setattr("tools.kanban_tools._profile_has_kanban_toolset", lambda: False)
    try:
        assert su._detect_environment("kanban") is False
    finally:
        su._ENV_DETECT_CACHE.clear()


def test_worker_task_env_activates_kanban(monkeypatch):
    su._ENV_DETECT_CACHE.clear()
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t1")
    try:
        assert su._detect_environment("kanban") is True
    finally:
        su._ENV_DETECT_CACHE.clear()
