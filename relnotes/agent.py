"""The agent: input -> plan -> retrieval -> reasoning (LLM) -> verified output.

Outcome (checkable): given a GitHub repository and two tags, produce Markdown
release notes that name every pull request merged between the two tags, each
as "(#number)", and name no PR outside that range.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import time

from .gitsource import PR, GitSource, RetrievalError, extract_prs
from .llm import LLMConfig, LLMError, chat
from .runlog import RunLog

SECTIONS = ["Breaking changes", "Features", "Fixes", "Performance", "Documentation", "Maintenance", "Other"]

SYSTEM_PROMPT = """You write release notes for a software project.
You receive a JSON list of merged pull requests (number, title, author).
Rules:
- Use ONLY the pull requests given. Never invent changes, numbers or authors.
- Every pull request must appear exactly once, as a bullet: "- <clear one-line summary> (#<number>) by @<author>".
- Group bullets under these level-3 headings, in this order, omitting empty ones:
  Breaking changes, Features, Fixes, Performance, Documentation, Maintenance, Other.
- Start with a 1-2 sentence plain-language highlight of the release. No other prose.
Output Markdown only."""

PR_REF = re.compile(r"\(#(\d+)\)")


@dataclass
class RunInput:
    repo: str
    from_tag: str
    to_tag: str


@dataclass
class RunResult:
    ok: bool
    markdown: str
    prs: dict[int, PR]
    run_dir: Path
    summary: dict
    error: str | None = None


# ------------------------------------------------------------- fallback writer
def _category(pr: PR) -> str:
    text = pr.title.lower()
    rules = [("Breaking changes", ("breaking", "!:")), ("Fixes", ("fix", "bug", "regression")),
             ("Performance", ("perf", "speed", "faster")), ("Documentation", ("doc", "readme", "typo")),
             ("Maintenance", ("chore", "ci", "deps", "bump", "refactor", "test", "build")),
             ("Features", ("feat", "add", "support", "new", "enhancement"))]
    for name, keys in rules:
        if any(k in text for k in keys):
            return name
    return "Other"


def template_notes(repo: str, a: str, b: str, prs: list[PR]) -> str:
    groups: dict[str, list[PR]] = {s: [] for s in SECTIONS}
    for p in prs:
        groups[_category(p)].append(p)
    out = [f"## {repo} {b}", "", f"Changes since {a}: {len(prs)} pull requests.", ""]
    for s in SECTIONS:
        if groups[s]:
            out += [f"### {s}", ""] + [f"- {p.title} (#{p.number}) by @{p.author}" for p in groups[s]] + [""]
    return "\n".join(out)


# ------------------------------------------------------------------ the agent
def run(inp: RunInput, runs_dir: Path = Path("runs"), llm: LLMConfig | None = None,
        use_llm: bool = True) -> RunResult:
    log = RunLog(runs_dir, f"{inp.repo}_{inp.from_tag}_{inp.to_tag}")
    llm = llm if llm is not None else (LLMConfig.from_env() if use_llm else None)
    log.event("input", input={"repo": inp.repo, "from_tag": inp.from_tag, "to_tag": inp.to_tag},
              llm=(f"{llm.model} @ {llm.base_url}" if llm else "none (template writer)"))
    log.event("plan", steps=[
        f"fetch_repo: clone (commit objects only) or update the cached clone of {inp.repo}",
        f"resolve_tag: turn {inp.from_tag} and {inp.to_tag} into commit SHAs",
        f"list_commits: git log {inp.from_tag}..{inp.to_tag}",
        "extract_prs: map commits to pull requests from merge / squash commit messages",
        "write: LLM groups and summarises the PRs (template writer if no LLM or the LLM fails)",
        "verify: every retrieved PR number appears in the notes, and no other PR number does",
    ])
    src = GitSource(log)
    prs: dict[int, PR] = {}
    commits = []
    try:
        log.event("step", name="1. Fetch repository")
        src.fetch_repo(inp.repo)
        log.event("step", name="2. Resolve tags")
        a = src.resolve_tag(inp.from_tag)
        b = src.resolve_tag(inp.to_tag)
        behind = src.count_behind(a, b)
        if behind:
            log.event("warning", code="TAGS_DIVERGE",
                      message=f"{inp.from_tag} has {behind} commits that {inp.to_tag} does not; "
                              "the tags may be swapped or on different branches.")
        log.event("step", name="3. List commits in range")
        commits = src.list_commits(a, b)
        log.event("step", name="4. Map commits to pull requests")
        t = time.perf_counter()
        prs, unlinked = extract_prs(commits)
        log.tool("extract_prs", {"commits": len(commits)},
                 {"prs": len(prs), "unlinked_commits": len(unlinked),
                  "by_kind": {k: sum(p.via == k for p in prs.values()) for k in ("merge", "squash")}},
                 (time.perf_counter() - t) * 1000)
        if unlinked:
            log.event("warning", code="COMMITS_WITHOUT_PR",
                      message=f"{len(unlinked)} of {len(commits)} commits map to no PR",
                      sample=[f"{c.sha[:7]} {c.subject[:70]}" for c in unlinked[:10]])
        ordered = sorted(prs.values(), key=lambda p: p.number)
        log.event("step", name="Retrieved PR set",
                  detail=f"{len(ordered)} PRs: " + ", ".join(f"#{p.number}" for p in ordered[:80])
                         + (" …" if len(ordered) > 80 else ""))
        # 5. write ------------------------------------------------------------
        log.event("step", name="5. Write release notes")
        md = None
        if ordered and llm:
            payload = json.dumps([p.brief() for p in ordered], ensure_ascii=False)
            user = f"Repository: {inp.repo}\nRelease: {inp.to_tag} (previous: {inp.from_tag})\nPull requests:\n{payload}"
            try:
                res = chat(llm, SYSTEM_PROMPT, user)
                log.llm(llm.model, len(SYSTEM_PROMPT) + len(user), res.tokens_in, res.tokens_out, res.ms, True,
                        output_preview=res.text)
                md = res.text.strip()
            except LLMError as e:
                log.llm(llm.model, len(SYSTEM_PROMPT) + len(user), 0, 0, 0, False, error=str(e))
                log.event("warning", code="LLM_FAILED", message=f"{e}; falling back to template writer")
        if md is None:
            md = template_notes(inp.repo, inp.from_tag, inp.to_tag, ordered) if ordered else \
                f"## {inp.repo} {inp.to_tag}\n\nNo merged pull requests between {inp.from_tag} and {inp.to_tag}.\n"
        # 6. verify -----------------------------------------------------------
        log.event("step", name="6. Verify outcome")
        md = verify_and_repair(md, ordered, log)
        log.event("output", markdown=md)
        (log.dir / "notes.md").write_text(md, encoding="utf-8")
        summary = log.close("ok", prs=len(ordered), commits=len(commits))
        return RunResult(True, md, prs, log.dir, summary)
    except RetrievalError as e:
        log.event("error", type=e.__class__.__name__, message=str(e))
        summary = log.close("error", prs=len(prs))
        return RunResult(False, "", prs, log.dir, summary, error=str(e))
    except Exception as e:  # unexpected: keep the trace in the log, then re-raise
        log.event("error", type=e.__class__.__name__, message=repr(e))
        log.close("crash")
        raise


def verify_and_repair(md: str, prs: list[PR], log: RunLog) -> str:
    """Guarantee the outcome: all retrieved PRs present, no foreign PR numbers."""
    want = {p.number for p in prs}
    seen = {int(n) for n in PR_REF.findall(md)}
    missing = sorted(want - seen)
    extra = sorted(seen - want)
    log.event("verify", expected=len(want), found=len(seen & want), missing=missing, unexpected=extra)
    if extra:
        log.event("warning", code="UNKNOWN_PR_IN_NOTES", message=f"notes cite PRs not in range: {extra}; removing those lines")
        md = "\n".join(l for l in md.splitlines() if not any(f"(#{n})" in l for n in extra))
    if missing:
        log.event("warning", code="PR_MISSING_FROM_NOTES", message=f"writer dropped {len(missing)} PRs; appending them")
        by = {p.number: p for p in prs}
        md = md.rstrip() + "\n\n### Other\n\n" + "\n".join(
            f"- {by[n].title} (#{n}) by @{by[n].author}" for n in missing) + "\n"
    return md
