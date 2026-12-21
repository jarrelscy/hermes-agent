"""skills.creation_nudge_by_platform.<platform> overrides creation_nudge_interval (0 turns the skill review off).

Voice sessions on Discord ran the background skill review every 60 tool steps; it wrote per-app recipes and
tree-reading advice into the computer-use skill while the user was testing.
"""
from agent.agent_init import _platform_skill_nudge_interval


def test_platform_override_wins():
    cfg = {"creation_nudge_interval": 60, "creation_nudge_by_platform": {"discord": 0}}
    assert _platform_skill_nudge_interval(cfg, "discord") == 0
    assert _platform_skill_nudge_interval(cfg, "telegram") == 60
    assert _platform_skill_nudge_interval(cfg, None) == 60


def test_defaults_and_bad_values():
    assert _platform_skill_nudge_interval({}, "discord") == 10
    assert _platform_skill_nudge_interval({"creation_nudge_by_platform": {"discord": "x"}}, "discord") == 10
    assert _platform_skill_nudge_interval({"creation_nudge_by_platform": "nope"}, "discord") == 10
