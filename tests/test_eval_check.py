"""The eval's on-disk check is the last line of defence, so it is tested too."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from run_eval import disk_check  # noqa: E402


def _run(tmp_path, prs, notes, direct=()):
    d = tmp_path / "run"
    d.mkdir()
    (d / "events.jsonl").write_text(json.dumps({"kind": "items", "prs": prs, "direct": list(direct)}) + "\n")
    (d / "notes.md").write_text(notes, encoding="utf-8")
    return d


def test_checks_every_item_past_80(tmp_path):
    prs = list(range(1, 171))                                # fastapi-sized
    notes = "\n".join(f"- t (#{n}) by @a" for n in prs if n != 150)
    assert disk_check(_run(tmp_path, prs, notes)).startswith("FAIL missing ['#150']")


def test_flags_duplicates_and_extras(tmp_path):
    notes = "- a (#1) by @x\n- b (#2)\n- a again (#1)\n- c (#9) by @y"
    v = disk_check(_run(tmp_path, [1, 2], notes))
    assert "duplicated ['#1']" in v and "unexpected ['#9']" in v


def test_pass_with_mixed_formats(tmp_path):
    notes = "Intro mentions #1.\n\n1. a ([#1](u)) — @x\n* b (commit abc1234) by Ann"
    assert disk_check(_run(tmp_path, [1], notes, ["abc1234"])) == "PASS"
