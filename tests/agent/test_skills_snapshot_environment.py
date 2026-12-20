"""The skills index must hide environment-gated skills the same way from the disk snapshot as from a fresh scan.

The fast (snapshot) path skipped skill_matches_environment, so kanban-only skills appeared in prompts built from
the snapshot and not in prompts built by a scan: system prompts differed between sessions and prefix caches missed.
"""
from agent import prompt_builder as pb


def test_snapshot_entry_keeps_environments(tmp_path):
    f = tmp_path / "devops" / "kanban-worker" / "SKILL.md"
    f.parent.mkdir(parents=True)
    f.write_text("---\nname: kanban-worker\ndescription: x\nenvironments: [kanban]\n---\nbody\n")
    entry = pb._build_snapshot_entry(f, tmp_path, {"name": "kanban-worker", "environments": ["kanban"]}, "x")
    assert entry["environments"] == ["kanban"]


def test_snapshot_version_bumped():
    assert pb._SKILLS_SNAPSHOT_VERSION >= 3
