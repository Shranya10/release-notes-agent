"""Unit + end-to-end tests. No network: a local git repo stands in for GitHub
and a local HTTP server stands in for the OpenAI-compatible model API."""
from __future__ import annotations

import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from relnotes.agent import RunInput, owned_refs, run, verify_and_repair
from relnotes.gitsource import PR, Commit, extract_prs, is_housekeeping
from relnotes.llm import LLMConfig
from relnotes.runlog import RunLog


# ---------------------------------------------------------------- fixtures
def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "Ann", "GIT_AUTHOR_EMAIL": "a@x", "GIT_COMMITTER_NAME": "Ann",
                        "GIT_COMMITTER_EMAIL": "a@x", "PATH": "/usr/bin:/bin", "HOME": str(cwd)})


@pytest.fixture
def repo(tmp_path):
    """v1.0 -> v1.1 with a squash PR, a merge PR (with a branch commit), a
    revert whose title cites another PR, a direct commit and a version bump."""
    r = tmp_path / "origin"
    r.mkdir()
    _git(r, "init", "-q", "-b", "main")
    _git(r, "commit", "-q", "--allow-empty", "-m", "initial")
    _git(r, "tag", "v1.0")
    _git(r, "commit", "-q", "--allow-empty", "-m", "Add widgets (#10)")
    _git(r, "checkout", "-q", "-b", "feature")
    _git(r, "commit", "-q", "--allow-empty", "-m", "wip on parser")
    _git(r, "checkout", "-q", "main")
    _git(r, "merge", "-q", "--no-ff", "feature", "-m", "Merge pull request #11 from bob/feature\n\nFaster parser")
    _git(r, "commit", "-q", "--allow-empty", "-m", 'Revert "Add widgets (#10)" (#12)')
    _git(r, "commit", "-q", "--allow-empty", "-m", "Fix crash on empty input")
    _git(r, "commit", "-q", "--allow-empty", "-m", "Bump version to 1.1")
    _git(r, "tag", "v1.1")
    return f"file://{r}"


class FakeLLM(BaseHTTPRequestHandler):
    reply = ""
    status = 200
    calls: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeLLM.calls.append(body)
        self.send_response(FakeLLM.status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"choices": [{"message": {"content": FakeLLM.reply}}],
                                     "usage": {"prompt_tokens": 321, "completion_tokens": 45}}).encode())

    def log_message(self, *a):
        pass


@pytest.fixture
def llm():
    srv = HTTPServer(("127.0.0.1", 0), FakeLLM)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    FakeLLM.calls, FakeLLM.status = [], 200
    yield LLMConfig(f"http://127.0.0.1:{srv.server_port}", "test", "fake-model")
    srv.shutdown()


def events(run_dir: Path) -> list[dict]:
    return [json.loads(l) for l in (run_dir / "events.jsonl").read_text().splitlines()]


# ------------------------------------------------------------ the v1 bug
def test_title_citing_another_pr_is_not_deleted(tmp_path):
    """Regression for the Phase 2 bug (pandas #57907, react #28874)."""
    prs = [PR(57907, 'Backport PR #57905 (Revert "Fix Tempita (#57796)")', "bot", "squash"),
           PR(57834, "Backport PR #57796 (Fix Tempita)", "bot", "squash")]
    md = "\n".join(f"- {p.title} (#{p.number}) by @{p.author}" for p in prs)
    log = RunLog(tmp_path, "t")
    out, ok = verify_and_repair(md, prs, [], log)
    assert ok and "(#57907) by" in out and "(#57834) by" in out


def test_owned_ref_is_the_trailing_one():
    assert owned_refs("- Deprecate X (#28872) (#28874) by @josh") == ["#28874"]
    assert owned_refs("- fix y (commit abc1234) by Ann") == ["commit abc1234"]
    assert owned_refs("Prose mentioning (#5) by nobody") == []


def test_hallucinated_and_dropped_items_are_repaired(tmp_path):
    prs = [PR(1, "A", "x", "squash"), PR(2, "B", "x", "squash")]
    md = "- A (#1) by @x\n- Invented (#99) by @y"
    out, ok = verify_and_repair(md, prs, [], RunLog(tmp_path, "t"))
    assert ok and "(#99)" not in out and "(#2) by @x" in out


# ------------------------------------------------------------- retrieval
def test_extract_prs_merge_and_squash():
    cs = [Commit("a" * 40, ["p"], "Ann", "", "Add widgets (#10)", ""),
          Commit("b" * 40, ["p", "q"], "Ann", "", "Merge pull request #11 from bob/feature", "\nFaster parser\n"),
          Commit("c" * 40, ["p"], "Ann", "", "Fixed #35336 -- Trac ticket, not a PR", "")]
    prs, unlinked = extract_prs(cs)
    assert prs[10].title == "Add widgets" and prs[10].via == "squash"
    assert prs[11].title == "Faster parser" and prs[11].author == "bob"
    assert [c.subject[:5] for c in unlinked] == ["Fixed"]


@pytest.mark.parametrize("s,expected", [
    ("🔖 Release version 0.110.1", True), ("[5.0.x] Added release date for 5.0.4.", True),
    ("RLS: 2.2.2", True), ("4.19.2", True), ("Bump version from 18.2 to 18.3", True),
    ("Improved fix for open redirect allow list bypass", False),
    ("[5.0.x] Fixed #35336 -- Addressed crash", False), ("Fix linting issues", False),
])
def test_housekeeping(s, expected):
    assert is_housekeeping(s) is expected


# ------------------------------------------------------------ end to end
def test_end_to_end_template(repo, tmp_path):
    r = run(RunInput(repo, "v1.0", "v1.1"), tmp_path / "runs", use_llm=False, cache_dir=tmp_path / "cache")
    assert r.ok, r.error
    assert set(owned_refs(r.markdown)) >= {"#10", "#11", "#12"}
    assert "Fix crash on empty input (commit" in r.markdown      # direct commit kept
    assert "wip on parser" not in r.markdown                     # PR-branch commit not double counted
    assert "Bump version" not in r.markdown                      # housekeeping skipped
    kinds = [e["kind"] for e in events(r.run_dir)]
    assert kinds[:2] == ["input", "plan"] and kinds[-1] == "summary"
    assert (r.run_dir / "log.md").read_text().startswith("# Run log")


def test_end_to_end_llm_drops_and_invents(repo, tmp_path, llm):
    FakeLLM.reply = "Highlights.\n\n### Features\n\n- Widgets (#10) by @Ann\n- Made up (#999) by @eve\n"
    r = run(RunInput(repo, "v1.0", "v1.1"), tmp_path / "runs", llm=llm, cache_dir=tmp_path / "cache")
    assert r.ok
    refs = owned_refs(r.markdown)
    assert "#999" not in refs and {"#10", "#11", "#12"} <= set(refs)
    ev = events(r.run_dir)
    call = next(e for e in ev if e["kind"] == "llm_call")
    assert (call["tokens_in"], call["tokens_out"]) == (321, 45)
    assert {e["code"] for e in ev if e["kind"] == "warning"} >= {"UNKNOWN_REF_IN_NOTES", "ITEM_MISSING_FROM_NOTES"}
    sent = FakeLLM.calls[0]["messages"][1]["content"]
    assert "wip on parser" not in sent                           # model sees titles only, not branch internals


def test_llm_failure_falls_back_to_template(repo, tmp_path, llm):
    FakeLLM.status = 400
    r = run(RunInput(repo, "v1.0", "v1.1"), tmp_path / "runs", llm=llm, cache_dir=tmp_path / "cache")
    assert r.ok and "LLM_FAILED" in {e.get("code") for e in events(r.run_dir)}


def test_swapped_tags_fail_clearly(repo, tmp_path):
    r = run(RunInput(repo, "v1.1", "v1.0"), tmp_path / "runs", use_llm=False, cache_dir=tmp_path / "cache")
    assert not r.ok and "swap" in r.error


def test_unknown_tag_suggests(repo, tmp_path):
    r = run(RunInput(repo, "v1.0", "v1.2"), tmp_path / "runs", use_llm=False, cache_dir=tmp_path / "cache")
    assert not r.ok and "v1.1" in r.error


def test_secrets_never_reach_the_log(tmp_path):
    log = RunLog(tmp_path, "t")
    log.event("input", input={"note": "token ghp_" + "a" * 36})
    log.close("ok")
    assert "ghp_" not in (log.dir / "events.jsonl").read_text()
