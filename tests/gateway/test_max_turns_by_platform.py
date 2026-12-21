"""agent.max_turns_by_platform.<platform> caps tool-calling iterations for that platform.

A voice request on Discord that hit a dead end (a search box ignoring background typing) ran 100+ PC
programs over 10 minutes. With a cap the agent stops and reports what blocked it.
"""
from gateway.run import _platform_max_iterations


def test_platform_cap_applies_only_to_that_platform():
    cfg = {"agent": {"max_turns_by_platform": {"discord": 40}}}
    assert _platform_max_iterations(cfg, "discord", 20000) == 40
    assert _platform_max_iterations(cfg, "telegram", 20000) == 20000
    assert _platform_max_iterations(cfg, None, 90) == 90


def test_cap_never_raises_the_global_budget_and_bad_values_are_ignored():
    assert _platform_max_iterations({"agent": {"max_turns_by_platform": {"discord": 500}}}, "discord", 90) == 90
    assert _platform_max_iterations({"agent": {"max_turns_by_platform": {"discord": "x"}}}, "discord", 90) == 90
    assert _platform_max_iterations({"agent": {"max_turns_by_platform": "nope"}}, "discord", 90) == 90
    assert _platform_max_iterations({}, "discord", 90) == 90
