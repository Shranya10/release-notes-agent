"""Retrieval tools over git. Each public method is one logged 'tool call'.

Why git and not the GitHub REST API: no token, no rate limit, works for any
host (GitHub, GitLab, Codeberg), and the clone stays on this machine. We fetch
commit objects only (--filter=tree:0): no file contents ever leave the server
or land on disk, because release notes need messages, not code.
"""
from __future__ import annotations

import difflib
import fcntl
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
    elif repo.startswith(("https://", "http://")):
        url = repo
    else:
        raise RetrievalError(f"not a repository reference: {repo!r} (use owner/name or an https URL)")
    url = url.removesuffix("/").removesuffix(".git")
    key = re.sub(r"^https?://", "", url)
    return url, key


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
        with open(lock, "w") as fh:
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

        def go():
            with self._repo_lock(path):
                if (path / "HEAD").exists():
                    self.git_dir = path
                    self._git("fetch", "--quiet", "--tags", "--force", "origin")
                    action = "fetch"
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    self.git_dir = None
                    self._git("clone", "--quiet", "--bare", "--filter=tree:0", url, str(path))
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
            return out

        return self._timed("list_commits", {"from": a_sha[:12], "to": b_sha[:12]}, go,
                           lambda cs: {"count": len(cs), "merges": sum(len(c.parents) > 1 for c in cs),
                                       "sample": [f"{c.sha[:7]} {c.subject[:70]}" for c in cs[:5]]})

    def count_behind(self, a_sha: str, b_sha: str) -> int:
        return int(self._git("rev-list", "--count", f"{b_sha}..{a_sha}").strip())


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
