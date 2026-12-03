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
    """reply=None echoes one bullet per item it was sent; max_chars mimics Groq's
    413 'Request too large'; rate_limit_first mimics a 429 with Retry-After."""
    reply: str | None = ""
    status = 200
    max_chars: int | None = None
    rate_limit_first = 0
    calls: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeLLM.calls.append(body)
        user = body["messages"][1]["content"]
        if FakeLLM.rate_limit_first > 0:
            FakeLLM.rate_limit_first -= 1
            return self._send(429, {"error": {"message": "Rate limit reached. Please try again in 50ms."}},
                              {"retry-after": "0.05"})
        if FakeLLM.max_chars and len(user) > FakeLLM.max_chars:
            return self._send(413, {"error": {"message": "Request too large for model on tokens per minute (TPM)"}})
        text = FakeLLM.reply
        if text is None:
            data = json.loads(user.split("\n", 2)[2])
            text = "Highlights.\n\n### Other\n\n" + "\n".join(
                [f"- {p['title']} (#{p['number']}) by @{p['author']}" for p in data["pull_requests"]]
                + [f"- {c['subject']} (commit {c['sha']}) by {c['author']}" for c in data["direct_commits"]])
        self._send(FakeLLM.status, {"choices": [{"message": {"content": text}}],
                                    "usage": {"prompt_tokens": 321, "completion_tokens": 45}})

    def _send(self, code, obj, headers=None):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(json.dumps(obj).encode())

    def log_message(self, *a):
        pass


@pytest.fixture
def llm():
    srv = HTTPServer(("127.0.0.1", 0), FakeLLM)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    FakeLLM.calls, FakeLLM.status, FakeLLM.max_chars, FakeLLM.rate_limit_first = [], 200, None, 0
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
    ("release: bump version to 1.8.3", True), ("Bump for release", True), ("Prep for v2.0 release", True),
    ("Prepare parser for release builds", False), ("Release 2.0 parser rewrite", False),
    ("Bump deps for release testing", False),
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


# ------------------------------------------------- free-tier limits (Windows eval)
def test_rate_limit_waits_as_asked_then_succeeds(repo, tmp_path, llm):
    """httpx/numpy/tokio/svelte: 'gave up after retries (HTTP 429)' in v2."""
    FakeLLM.reply, FakeLLM.rate_limit_first = None, 2
    r = run(RunInput(repo, "v1.0", "v1.1"), tmp_path / "runs", llm=llm, cache_dir=tmp_path / "cache")
    ev = events(r.run_dir)
    codes = [e.get("code") for e in ev if e["kind"] == "warning"]
    assert r.ok and codes.count("LLM_RATE_LIMITED") == 2 and "LLM_FAILED" not in codes
    assert any(e["kind"] == "llm_call" and e["ok"] for e in ev)


def test_request_too_large_is_split_not_dropped(repo, tmp_path, llm, monkeypatch):
    """fastapi: HTTP 413 'Request too large ... Limit 8000, Requested 9751'."""
    FakeLLM.reply = None
    one_item = len(f"Repository: {repo}\nRelease: v1.1 (previous: v1.0)\n") + 120
    FakeLLM.max_chars = one_item + 60            # one or two items fit; all four do not
    r = run(RunInput(repo, "v1.0", "v1.1"), tmp_path / "runs", llm=llm, cache_dir=tmp_path / "cache")
    ev = events(r.run_dir)
    codes = [e.get("code") for e in ev if e["kind"] == "warning"]
    ok_calls = [e for e in ev if e["kind"] == "llm_call" and e["ok"]]
    assert r.ok and "LLM_REQUEST_TOO_LARGE" in codes and "LLM_FAILED" not in codes
    assert len(ok_calls) >= 2                                   # written in pieces by the model
    assert all('"pull_requests": [], "direct_commits": []' not in c["messages"][1]["content"]
               for c in FakeLLM.calls)                          # never an empty request
    assert "ITEM_MISSING_FROM_NOTES" not in codes              # merge kept every bullet


def test_chunks_respect_budget_and_keep_order():
    from relnotes.agent import _chunks
    prs = [PR(i, "t" * 50, "a", "squash") for i in range(1, 11)]
    chunks = _chunks(prs, [], budget=300)
    assert len(chunks) > 1 and [p.number for ps, _ in chunks for p in ps] == list(range(1, 11))


def test_merge_notes_groups_by_heading():
    from relnotes.agent import merge_notes
    md = merge_notes(["Intro one.\n\n### Fixes\n\n- a (#1) by @x", "Intro two.\n\n### Features\n\n- b (#2) by @y\n\n### Fixes\n\n- c (#3) by @z"])
    assert md.startswith("Intro one.") and "Intro two" not in md
    assert md.index("### Features") < md.index("### Fixes")          # canonical section order
    assert md.count("### Fixes") == 1 and "- a (#1)" in md and "- c (#3)" in md


# ------------------------------------- formats a real model may emit (external review)
_TWO = [PR(12, "Fix x", "alice", "squash"), PR(13, "Add y", "bob", "squash")]


@pytest.mark.parametrize("md", [
    "- Fix x (#12)\n- Add y (#13)",                                     # no "by @author"
    "- Fix x (#12) — @alice\n- Add y (#13) — @bob",                     # different separator
    "- Fix x ([#12](https://github.com/o/r/pull/12)) by @alice\n- Add y (#13) by @bob",  # markdown link
    "1. Fix x (#12) by @alice\n2. Add y (#13) by @bob",                 # numbered list
    "* Fix x (#12) by @alice\n+ Add y (#13) by @bob",                   # other bullet markers
    "- Fix x #12 by @alice\n- Add y #13 by @bob",                       # bare references
    "- Fix x (PR #12) by @alice\n- Add y (PR #13) by @bob",             # gpt-oss-120b on pandas, real run
])
def test_recognised_formats_are_not_duplicated(tmp_path, md):
    out, ok = verify_and_repair(md, _TWO, [], RunLog(tmp_path, "t"))
    assert ok
    assert out == md                                   # nothing appended, nothing removed
    assert sorted(owned_refs(out)) == ["#12", "#13"]


def test_repeated_item_is_removed_not_passed(tmp_path):
    md = "- Fix x (#12) by @alice\n- Add y (#13) by @bob\n- Fix x again (#12) by @alice"
    log = RunLog(tmp_path, "t")
    out, ok = verify_and_repair(md, _TWO, [], log)
    assert ok and owned_refs(out) == ["#12", "#13"] and "again" not in out
    log.close("ok")
    codes = [json.loads(l).get("code") for l in (log.dir / "events.jsonl").read_text().splitlines()]
    assert "DUPLICATE_REF_REMOVED" in codes


def test_commit_refs_in_backticks_and_long_shas(tmp_path):
    c = Commit("abc1234" + "0" * 33, ["p"], "Ann", "", "Fix crash", "", True)
    out, ok = verify_and_repair("- Fix crash (commit `abc1234000`) by Ann", [], [c], RunLog(tmp_path, "t"))
    assert ok and owned_refs(out) == ["commit abc1234"]


def test_prose_mentions_do_not_count(tmp_path):
    md = "This release fixes #12 and adds #13.\n\n- Fix x (#12) by @alice\n- Add y (#13) by @bob"
    out, ok = verify_and_repair(md, _TWO, [], RunLog(tmp_path, "t"))
    assert ok and out == md


def test_known_limitation_swapped_summaries_pass(tmp_path):
    """Verify checks WHICH items are named, not whether each summary matches its item.
    Documented as a limitation in the design doc; a word-overlap check is the next step."""
    md = "- Add y (#12) by @alice\n- Fix x (#13) by @bob"
    _, ok = verify_and_repair(md, _TWO, [], RunLog(tmp_path, "t"))
    assert ok


def test_repo_reference_cannot_escape_cache(tmp_path):
    from relnotes.gitsource import RetrievalError, normalize_repo
    for bad in ("https://example.com/../../etc", "https://example.com/a/./b", "a/.."):
        with pytest.raises(RetrievalError):
            normalize_repo(bad)
    assert normalize_repo("https://github.com/pallets/click/")[1] == "github.com/pallets/click"


def test_pr_prefixed_ref_wins_over_ref_in_title(tmp_path):
    """Real Groq output shape: a title that cites another PR, then '(PR #N)'.
    Preferring any bracketed ref would pick #57796 and delete a valid line."""
    prs = [PR(57907, 'Revert "Fix Tempita (#57796)"', "bot", "squash")]
    md = '- Revert the Tempita fix (#57796) (PR #57907) by @bot'
    out, ok = verify_and_repair(md, prs, [], RunLog(tmp_path, "t"))
    assert ok and out == md
