"""compression.by_platform.<platform>.threshold overrides the global threshold for that platform."""
from agent.agent_init import _platform_compression_threshold


def test_platform_override_wins():
    cfg = {"threshold": 0.5, "by_platform": {"discord": {"threshold": 0.1}}}
    assert _platform_compression_threshold(cfg, "discord") == 0.1


def test_other_platforms_keep_global():
    cfg = {"threshold": 0.5, "by_platform": {"discord": {"threshold": 0.1}}}
    assert _platform_compression_threshold(cfg, "telegram") == 0.5
    assert _platform_compression_threshold(cfg, None) == 0.5


def test_defaults_and_bad_values():
    assert _platform_compression_threshold({}, "discord") == 0.5
    assert _platform_compression_threshold({"by_platform": {"discord": {"threshold": "x"}}}, "discord") == 0.5
    assert _platform_compression_threshold({"by_platform": "nope"}, "discord") == 0.5
