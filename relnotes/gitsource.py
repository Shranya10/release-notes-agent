"""Retrieval tools over git. Each public method is one logged 'tool call'.

Why git and not the GitHub REST API: no token, no rate limit, works for any
host (GitHub, GitLab, Codeberg), and the clone stays on this machine. We fetch
commit objects only (--filter=tree:0): no file contents ever leave the server
or land on disk, because release notes need messages, not code.
"""
from __future__ import annotations

import difflib
import os
import re
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from .runlog import RunLog

SEP = "\x1f"   # field separator inside one commit record
REC = "\x1e"   # record separator between commits


class RetrievalError(RuntimeError):
    pass


@dataclass
class Commit:
    sha: str
    parents: list[str]
    author: str
    date: str
    subject: str
    body: str
    first_parent: bool = False   # on the release line itself (not inside a PR branch)


@dataclass
class PR:
    number: int
    title: str
    author: str
    via: str                    # "merge" | "squash"
    commits: list[str] = field(default_factory=list)

    def brief(self) -> dict:
        return {"number": self.number, "title": self.title, "author": self.author}


def normalize_repo(repo: str) -> tuple[str, str]:
    """'owner/name' or URL -> (clone URL, cache key)."""
    repo = repo.strip()
    if re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        url = f"https://github.com/{repo}"
    elif repo.startswith(("https://", "http://", "file://")):
        url = repo
    else:
        raise RetrievalError(f"not a repository reference: {repo!r} (use owner/name or an https URL)")
    url = url.removesuffix("/").removesuffix(".git")
    parts = [p for p in re.sub(r"^[a-z]+://", "", url).split("/") if p]
    if any(p in (".", "..") for p in parts):
        # the key becomes a folder under the clone cache; '..' would escape it (external review)
        raise RetrievalError(f"not a repository reference: {repo!r} ('..' is not allowed)")
    return url, "/".join(parts)


class GitSource:
    def __init__(self, log: RunLog, cache_dir: Path | None = None):
        self.log = log
        self.cache = Path(cache_dir or os.environ.get("RELNOTES_CACHE", Path.home() / ".cache" / "relnotes"))
        self.cache.mkdir(parents=True, exist_ok=True)
        self.git_dir: Path | None = None

    # ------------------------------------------------------------ helpers
    def _git(self, *args: str, timeout: int = 600) -> str:
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}   # never hang on a credential prompt
        cmd = ["git", *(["--git-dir", str(self.git_dir)] if self.git_dir else []), *args]
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout,
                           encoding="utf-8", errors="replace")
        if p.returncode != 0:
            raise RetrievalError(p.stderr.strip().splitlines()[-1] if p.stderr.strip() else f"git {args[0]} failed")
        return p.stdout

    @contextmanager
    def _repo_lock(self, path: Path):
        """Two runs on the same repo must not fetch into one clone at once."""
        lock = path.with_suffix(".lock")
        lock.parent.mkdir(parents=True, exist_ok=True)
        with open(lock, "a+") as fh:
            if os.name == "nt":                      # Windows: lock byte 0, retrying until free
                import msvcrt
                while True:
                    try:
                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
                        break
                    except OSError:
                        time.sleep(0.2)
                try:
                    yield
                finally:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(fh, fcntl.LOCK_UN)

    def _timed(self, name: str, inp: dict, fn, summarize=lambda x: x):
        t = time.perf_counter()
        try:
            out = fn()
        except (RetrievalError, subprocess.TimeoutExpired) as e:
            self.log.tool(name, inp, None, (time.perf_counter() - t) * 1000, ok=False, error=str(e))
            raise RetrievalError(str(e)) from e
        self.log.tool(name, inp, summarize(out), (time.perf_counter() - t) * 1000)
        return out

    # -------------------------------------------------------------- tools
    def fetch_repo(self, repo: str) -> dict:
        url, key = normalize_repo(repo)
        path = self.cache / (key + ".git")
        if not path.resolve().is_relative_to(self.cache.resolve()):
            raise RetrievalError(f"refusing to write outside the clone cache: {path}")

        def go():
            with self._repo_lock(path):
                if (path / "HEAD").exists():
                    self.git_dir = path
                    self._git("-c", "credential.helper=", "fetch", "--quiet", "--tags", "--force", "origin")
                    action = "fetch"
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    self.git_dir = None
                    try:
                        # credential.helper= : public repos need no login; without this, Git Credential
                        # Manager on Windows answers a missing repo with a sign-in window (eval log, Windows run).
                        self._git("-c", "credential.helper=", "clone", "--quiet", "--bare", "--filter=tree:0",
                                  url, str(path))
                    except RetrievalError as e:
                        msg = str(e).lower()
                        if any(k in msg for k in ("username", "not found", "authentication failed", "terminal prompts disabled")):
                            raise RetrievalError(f"repository {url} not found (or private: only public repos are supported)") from e
                        raise
                    self.git_dir = path
                    action = "clone"
            n_tags = len(self._git("tag", "--list").split())
            return {"url": url, "action": action, "tags": n_tags}

        return self._timed("fetch_repo", {"repo": repo}, go)

    def resolve_tag(self, tag: str) -> str:
        def go():
            try:
                return self._git("rev-parse", "--verify", "--quiet", f"refs/tags/{tag}^{{commit}}").strip()
            except RetrievalError:
                tags = self._git("tag", "--list").split()
                close = difflib.get_close_matches(tag, tags, n=3, cutoff=0.6)
                raise RetrievalError(f"tag {tag!r} not found" + (f"; did you mean {', '.join(close)}?" if close else ""))
        return self._timed("resolve_tag", {"tag": tag}, go, lambda s: s[:12])

    def list_commits(self, a_sha: str, b_sha: str) -> list[Commit]:
        """git log a..b: commits reachable from b and not from a."""
        def go():
            fmt = SEP.join(["%H", "%P", "%an", "%aI", "%s", "%b"]) + REC
            raw = self._git("log", f"--format={fmt}", f"{a_sha}..{b_sha}")
            out = []
            for rec in raw.split(REC):
                rec = rec.strip("\n")
                if not rec:
                    continue
                sha, parents, author, date, subject, body = rec.split(SEP)
                out.append(Commit(sha, parents.split(), author, date, subject, body))
            fp = set(self._git("rev-list", "--first-parent", f"{a_sha}..{b_sha}").split())
            for c in out:
                c.first_parent = c.sha in fp
            return out

        return self._timed("list_commits", {"from": a_sha[:12], "to": b_sha[:12]}, go,
                           lambda cs: {"count": len(cs), "merges": sum(len(c.parents) > 1 for c in cs),
                                       "first_parent": sum(c.first_parent for c in cs),
                                       "sample": [f"{c.sha[:7]} {c.subject[:70]}" for c in cs[:5]]})

    def count_behind(self, a_sha: str, b_sha: str) -> int:
        """Commits in a that b lacks: >0 means the tags diverge or are swapped."""
        return self._timed("count_behind", {"from": a_sha[:12], "to": b_sha[:12]},
                           lambda: int(self._git("rev-list", "--count", f"{b_sha}..{a_sha}").strip()))


# ---------------------------------------------------------------- PR parsing
MERGE_RE = re.compile(r"^Merge pull request #(\d+) from ([^/\s]+)")
SQUASH_RE = re.compile(r"\(#(\d+)\)\s*$")


def extract_prs(commits: list[Commit]) -> tuple[dict[int, PR], list[Commit]]:
    """Map commits to PRs from GitHub's merge / squash message conventions."""
    prs: dict[int, PR] = {}
    unlinked: list[Commit] = []
    for c in commits:
        m = MERGE_RE.match(c.subject)
        if m:
            n = int(m.group(1))
            title = next((l.strip() for l in c.body.splitlines() if l.strip()), f"PR #{n}")
            pr = PR(n, title, m.group(2), "merge", [c.sha])
        else:
            m = SQUASH_RE.search(c.subject)
            if not m:
                unlinked.append(c)
                continue
            n = int(m.group(1))
            pr = PR(n, SQUASH_RE.sub("", c.subject).strip(), c.author, "squash", [c.sha])
        if n in prs:
            prs[n].commits += pr.commits
        else:
            prs[n] = pr
    return prs, unlinked


# Release-housekeeping commits: version bumps, changelog and release-note edits.
# Built from the subjects the v1 eval logs showed (see docs/phase2.md).
HOUSEKEEPING_RE = re.compile(r"""^(\[[^\]]+\]\s*)?[^\w\[]*(
     v?\d+(\.\d+)+\S*\s*$                                   # bare version: '4.19.2', 'v2.32.0'
   | go\d+(\.\d+)+\s*$                                       # 'go1.22.1'
   | (release:\s*)?bump(ed)?\s+(the\s+)?version\b              # 'Bump version to 1.8.3', 'Bumped version for 5.0.4 release.'
   | bump(ed)?\s+(for|to)\s+(release|v?\d[\w.-]*)\s*\.?\s*$    # 'Bump for release' (whole subject)
   | (prepare|prep)\s+(for\s+)?(the\s+)?(next\s+)?(release|v?\d[\w.-]*)(\s+release)?\s*\.?\s*$
   | release\s+(version\s+)?v?\d[\w.-]*\s*\.?\s*$             # 'Release version 0.110.1' (whole subject)
   | rls:?\s+\S+\s*$                                          # 'RLS: 2.2.2'
   | release\s+commit\s+for
   | updated?\s+(changelog|changes|history|release\s+notes|news)
   | added\s+release\s+date
   | release-procedure
 )""", re.I | re.X)
# v2 had '(release|bump|prepare|…)\b.*\b(version|release)\b', which also swallowed
# real changes such as 'Prepare parser for release builds' (external review).
# Phrases that could hide a change are now matched only as the whole subject.


def is_housekeeping(subject: str) -> bool:
    return bool(HOUSEKEEPING_RE.match(subject))


def direct_commits(commits: list[Commit], prs: dict[int, PR]) -> tuple[list[Commit], list[Commit]]:
    """Changes that reached the release line without a PR (Gerrit, Trac, direct pushes).

    Only first-parent, non-merge commits count: commits inside a merged PR's
    branch are already represented by that PR. Returns (kept, housekeeping).
    """
    pr_shas = {sha for p in prs.values() for sha in p.commits}
    kept, house = [], []
    for c in commits:
        if not c.first_parent or len(c.parents) > 1 or c.sha in pr_shas:
            continue
        (house if is_housekeeping(c.subject) else kept).append(c)
    return kept, house

