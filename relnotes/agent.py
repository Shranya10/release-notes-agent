"""The agent: input -> plan -> retrieval -> reasoning (LLM) -> verified output.

Outcome (checkable): given a public Git repository and two tags, produce
Markdown release notes that name every pull request merged between the two
tags as "(#number)" and every other non-housekeeping change on the release
line as "(commit abc1234)", and name nothing outside that range.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

from .gitsource import PR, Commit, GitSource, RetrievalError, direct_commits, extract_prs
from .llm import LLMConfig, LLMError, LLMTooLarge, chat
from .runlog import RunLog

SECTIONS = ["Breaking changes", "Security", "Features", "Fixes", "Performance", "Documentation", "Maintenance", "Other"]

SYSTEM_PROMPT = """You write release notes for a software project.
You receive JSON with "pull_requests" (number, title, author) and "direct_commits"
(sha, subject, author): changes that reached the release without a pull request.
Rules:
- Use ONLY the items given. Never invent changes, numbers, hashes or authors.
- Every item must appear exactly once, as one bullet line that ENDS with its reference:
    pull request:  "- <clear one-line summary> (#<number>) by @<author>"
    direct commit: "- <clear one-line summary> (commit <sha>) by <author>"
- Titles sometimes mention other PR numbers; do not end a bullet with any reference except the item's own.
- Group bullets under these level-3 headings, in this order, omitting empty ones:
  Breaking changes, Security, Features, Fixes, Performance, Documentation, Maintenance, Other.
- Start with a 1-2 sentence plain-language highlight of the release. No other prose.
Output Markdown only."""

# Which item a bullet line is about = the LAST reference on the line.
# v1 matched every "(#N)" anywhere, including inside titles such as
# 'Revert "Fix X (#57796)" (#57907)', and deleted valid lines (docs/phase2.md §1).
# v2 required the exact tail "(#N) by @author", so "- Fix x (#12)", "1. …",
# "([#12](url))" or "— @alice" were not recognised and got appended a second
# time while the run said ok (external review; docs/phase2.md §6). The Groq run
# on pandas wrote "(PR #57692)": that form is recognised too.
BULLET = re.compile(r"^\s*(?:[-*+\u2022]|\d+[.)])\s+")
REF_IN_PARENS = re.compile(r"\(\s*(?:PR|pull\s+request|pull)?\s*\[?`?(#\d+|commit\s+`?[0-9a-f]{7,40})`?\]?(?:\([^)\s]*\))?\s*\)", re.I)
REF_BARE = re.compile(r"(#\d+|\bcommit\s+[0-9a-f]{7,40})\b", re.I)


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


def ref_of_pr(n: int) -> str:
    return f"#{n}"


def ref_of_commit(c: Commit) -> str:
    return f"commit {c.sha[:7]}"


# ------------------------------------------------------------- fallback writer
_CATEGORY_RULES = [
    ("Breaking changes", ("breaking", "!:")),
    ("Security", ("security", "cve-", "vulnerab", "redirect", "unbounded", "sanitiz")),
    ("Fixes", ("fix", "bug", "regression", "crash", "correct")),
    ("Performance", ("perf", "speed", "faster")),
    ("Documentation", ("doc", "readme", "typo")),
    ("Maintenance", ("chore", "ci", "deps", "bump", "refactor", "test", "build", "lint")),
    ("Features", ("feat", "add", "support", "new", "enhancement", "deprecat")),
]


def _category(text: str) -> str:
    text = text.lower()
    for name, keys in _CATEGORY_RULES:
        if any(k in text for k in keys):
            return name
    return "Other"


def _clean_subject(s: str) -> str:
    return re.sub(r"^\[[^\]]+\]\s*", "", s).strip()   # drop '[5.0.x]', '[release-branch.go1.22]'


def bullet_pr(p: PR) -> str:
    return f"- {p.title} (#{p.number}) by @{p.author}"


def bullet_commit(c: Commit) -> str:
    return f"- {_clean_subject(c.subject)} (commit {c.sha[:7]}) by {c.author}"


def template_notes(repo: str, a: str, b: str, prs: list[PR], direct: list[Commit]) -> str:
    groups: dict[str, list[str]] = {s: [] for s in SECTIONS}
    for p in prs:
        groups[_category(p.title)].append(bullet_pr(p))
    for c in direct:
        groups[_category(c.subject)].append(bullet_commit(c))
    out = [f"## {repo} {b}", "", f"Changes since {a}: {len(prs)} pull requests, {len(direct)} direct commits.", ""]
    for s in SECTIONS:
        if groups[s]:
            out += [f"### {s}", ""] + groups[s] + [""]
    return "\n".join(out)


# ------------------------------------------------------------------ the agent
def run(inp: RunInput, runs_dir: Path = Path("runs"), llm: LLMConfig | None = None,
        use_llm: bool = True, cache_dir: Path | None = None) -> RunResult:
    log = RunLog(runs_dir, f"{inp.repo}_{inp.from_tag}_{inp.to_tag}")
    llm = llm if llm is not None else (LLMConfig.from_env() if use_llm else None)
    log.event("input", input={"repo": inp.repo, "from_tag": inp.from_tag, "to_tag": inp.to_tag},
              llm=(f"{llm.model} @ {llm.base_url}" if llm else "none (template writer)"))
    log.event("plan", steps=[
        f"fetch_repo: clone (commit objects only) or update the cached clone of {inp.repo}",
        f"resolve_tag: turn {inp.from_tag} and {inp.to_tag} into commit SHAs; count_behind: check their order",
        f"list_commits: git log {inp.from_tag}..{inp.to_tag}, marking the release line (first-parent)",
        "extract_prs: map commits to pull requests from merge / squash commit messages",
        "direct_commits: keep release-line commits with no PR, minus release housekeeping",
        "write: LLM groups and summarises the items (template writer if no LLM or the LLM fails)",
        "verify: every item's reference ends exactly one bullet, and no other reference does",
    ])
    src = GitSource(log, cache_dir)
    prs: dict[int, PR] = {}
    commits: list[Commit] = []
    try:
        log.event("step", name="1. Fetch repository")
        src.fetch_repo(inp.repo)

        log.event("step", name="2. Resolve tags")
        a = src.resolve_tag(inp.from_tag)
        b = src.resolve_tag(inp.to_tag)
        behind = src.count_behind(a, b)

        log.event("step", name="3. List commits in range")
        commits = src.list_commits(a, b)
        if behind and not commits:
            raise RetrievalError(f"{inp.to_tag} is older than {inp.from_tag} (range is empty, "
                                 f"{behind} commits the other way): did you swap the tags?")
        if behind:
            log.event("warning", code="TAGS_DIVERGE",
                      message=f"{inp.from_tag} has {behind} commits that {inp.to_tag} lacks "
                              "(normal for a maintenance branch; otherwise check the tags).")

        log.event("step", name="4. Map commits to pull requests and direct commits")
        t = time.perf_counter()
        prs, _ = extract_prs(commits)
        direct, house = direct_commits(commits, prs)
        line = [c for c in commits if c.first_parent]
        linked = sum(1 for c in line if any(c.sha in p.commits for p in prs.values()))
        coverage = round(linked / len(line), 2) if line else 1.0
        log.tool("extract_prs", {"commits": len(commits)},
                 {"prs": len(prs), "by_kind": {k: sum(p.via == k for p in prs.values()) for k in ("merge", "squash")},
                  "release_line_commits": len(line), "pr_coverage": coverage,
                  "direct_commits": len(direct), "housekeeping_skipped": len(house)},
                 (time.perf_counter() - t) * 1000)
        if house:
            log.event("step", name="Skipped housekeeping commits",
                      detail="; ".join(f"{c.sha[:7]} {c.subject[:60]}" for c in house[:15])
                             + (f" … (+{len(house) - 15}; full list in events.jsonl)" if len(house) > 15 else ""))
            log.event("housekeeping", skipped=[f"{c.sha[:7]} {c.subject}" for c in house])
        if direct:
            log.event("warning", code="DIRECT_COMMITS",
                      message=f"PR coverage of the release line is {coverage:.0%}; "
                              f"{len(direct)} direct commits will be listed by hash",
                      sample=[f"{c.sha[:7]} {c.subject[:70]}" for c in direct[:10]])
        ordered = sorted(prs.values(), key=lambda p: p.number)
        log.event("step", name="Retrieved item set",
                  detail=f"{len(ordered)} PRs: " + ", ".join(f"#{p.number}" for p in ordered[:80])
                         + (" …" if len(ordered) > 80 else "")
                         + f" | {len(direct)} direct commits: " + ", ".join(c.sha[:7] for c in direct[:40]))
        # The full set, as data: the eval's on-disk check reads this (it used to
        # parse the line above, which stops at 80 PRs; fastapi has 170).
        log.event("items", prs=[p.number for p in ordered], direct=[c.sha[:7] for c in direct])

        log.event("step", name="5. Write release notes")
        md = write_with_llm(llm, inp, ordered, direct, log) if (ordered or direct) and llm else None
        if md is None:
            md = template_notes(inp.repo, inp.from_tag, inp.to_tag, ordered, direct) if (ordered or direct) else \
                f"## {inp.repo} {inp.to_tag}\n\nNo changes between {inp.from_tag} and {inp.to_tag} other than release housekeeping.\n"

        log.event("step", name="6. Verify outcome")
        md, ok = verify_and_repair(md, ordered, direct, log)
        log.event("output", markdown=md)
        (log.dir / "notes.md").write_text(md, encoding="utf-8")
        summary = log.close("ok" if ok else "outcome_violated", prs=len(ordered), direct=len(direct),
                            commits=len(commits), pr_coverage=coverage)
        return RunResult(ok, md, prs, log.dir, summary, None if ok else "verification failed; see log")
    except RetrievalError as e:
        log.event("error", type=e.__class__.__name__, message=str(e))
        summary = log.close("error", prs=len(prs), commits=len(commits))
        return RunResult(False, "", prs, log.dir, summary, error=str(e))
    except Exception as e:  # unexpected: keep the trace in the log, then re-raise
        log.event("error", type=e.__class__.__name__, message=repr(e))
        log.close("crash")
        raise


# ------------------------------------------------------------------ writer
# Groq's free tier allows 8,000 tokens per minute. In the Windows eval, fastapi's
# 170 PRs made a 9,751-token request (HTTP 413) that no amount of waiting fixes,
# so big releases are written in chunks and the chunks merged by heading.
CHUNK_CHARS = int(os.environ.get("LLM_CHUNK_CHARS", "12000"))   # ~3,000 tokens of payload


def _payload(prs: list[PR], direct: list[Commit]) -> str:
    return json.dumps({"pull_requests": [p.brief() for p in prs],
                       "direct_commits": [{"sha": c.sha[:7], "subject": _clean_subject(c.subject),
                                           "author": c.author} for c in direct]}, ensure_ascii=False)


def _chunks(prs: list[PR], direct: list[Commit], budget: int) -> list[tuple[list[PR], list[Commit]]]:
    out, cur_p, cur_c, size = [], [], [], 0
    for item in [*prs, *direct]:
        n = len(json.dumps(item.brief() if isinstance(item, PR) else item.subject, ensure_ascii=False)) + 40
        if size + n > budget and (cur_p or cur_c):
            out.append((cur_p, cur_c))
            cur_p, cur_c, size = [], [], 0
        (cur_p if isinstance(item, PR) else cur_c).append(item)
        size += n
    if cur_p or cur_c:
        out.append((cur_p, cur_c))
    return out


def merge_notes(texts: list[str]) -> str:
    """Merge per-chunk notes: the first chunk's highlight, then bullets grouped by ### heading."""
    if len(texts) == 1:
        return texts[0]
    intro: list[str] = []
    sections: dict[str, list[str]] = {}
    for i, text in enumerate(texts):
        cur = None
        for line in text.splitlines():
            h = re.match(r"^###\s+(.+?)\s*$", line)
            if h:
                cur = h.group(1)
                sections.setdefault(cur, [])
            elif cur is None:
                if i == 0:
                    intro.append(line)
            elif line.strip():
                sections[cur].append(line)
    order = [s for s in SECTIONS if s in sections] + [s for s in sections if s not in SECTIONS]
    out = ["\n".join(intro).strip(), ""]
    for name in order:
        if sections[name]:
            out += [f"### {name}", ""] + sections[name] + [""]
    return "\n".join(out)


def write_with_llm(llm: LLMConfig, inp: RunInput, prs: list[PR], direct: list[Commit], log: RunLog) -> str | None:
    """Model-written notes, or None to fall back to the template writer."""
    def wait_note(delay: float, why: str) -> None:
        log.event("warning", code="LLM_RATE_LIMITED", message=f"{why}: waiting {delay:.1f}s as the provider asked")

    def call(ps: list[PR], cs: list[Commit], depth: int = 0) -> list[str]:
        user = (f"Repository: {inp.repo}\nRelease: {inp.to_tag} (previous: {inp.from_tag})\n"
                f"{_payload(ps, cs)}")
        try:
            res = chat(llm, SYSTEM_PROMPT, user, on_wait=wait_note)
        except LLMTooLarge as e:
            log.llm(llm.model, len(SYSTEM_PROMPT) + len(user), 0, 0, 0, False, error=str(e))
            if len(ps) + len(cs) < 2 or depth >= 6:
                raise
            log.event("warning", code="LLM_REQUEST_TOO_LARGE",
                      message=f"{len(ps) + len(cs)} items too large for one request; splitting in two")
            items = [*ps, *cs]                       # halve the combined list: never send an empty half
            a, b = items[:len(items) // 2], items[len(items) // 2:]
            pick = lambda xs, kind: [x for x in xs if isinstance(x, kind)]   # noqa: E731
            return (call(pick(a, PR), pick(a, Commit), depth + 1)
                    + call(pick(b, PR), pick(b, Commit), depth + 1))
        log.llm(llm.model, len(SYSTEM_PROMPT) + len(user), res.tokens_in, res.tokens_out, res.ms, True,
                output_preview=res.text)
        text = res.text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```\w*\n|\n```$", "", text).strip()
        return [text]

    chunks = _chunks(prs, direct, CHUNK_CHARS)
    if len(chunks) > 1:
        log.event("step", name="Write in chunks", detail=f"{len(prs) + len(direct)} items in {len(chunks)} requests "
                                                         f"(payload budget {CHUNK_CHARS} chars each)")
    try:
        texts = [t for ps, cs in chunks for t in call(ps, cs)]
    except LLMError as e:
        log.event("warning", code="LLM_FAILED", message=f"{e}; falling back to template writer")
        return None
    return merge_notes(texts)


def _norm(ref: str) -> str:
    ref = ref.replace("`", "").lower()
    if ref.startswith("commit"):
        return "commit " + ref.split()[-1][:7]
    return ref


def owned_ref(line: str) -> str | None:
    """The item a list line is about: its last parenthesised reference, else its last bare one."""
    if not BULLET.match(line):
        return None
    found = REF_IN_PARENS.findall(line) or REF_BARE.findall(line)
    return _norm(found[-1]) if found else None


def owned_refs(md: str) -> list[str]:
    return [r for r in map(owned_ref, md.splitlines()) if r]


def _check(md: str, want: set[str]) -> tuple[list[str], list[str], list[str]]:
    refs = owned_refs(md)
    seen = set(refs)
    dupes = sorted({r for r in refs if refs.count(r) > 1})
    return sorted(want - seen), sorted(seen - want), dupes


def verify_and_repair(md: str, prs: list[PR], direct: list[Commit], log: RunLog) -> tuple[str, bool]:
    """Guarantee the outcome (each item on exactly one bullet, nothing else), then
    re-check the text we actually return."""
    want = {ref_of_pr(p.number) for p in prs} | {ref_of_commit(c) for c in direct}
    missing, extra, dupes = _check(md, want)
    log.event("verify", pass_=1, expected=len(want), missing=missing, unexpected=extra, duplicated=dupes)
    if extra or dupes:
        kept, seen, removed_extra, removed_dupe = [], set(), [], []
        for line in md.splitlines():
            ref = owned_ref(line)
            if ref and ref not in want:
                removed_extra.append(ref)
                continue
            if ref and ref in seen:
                removed_dupe.append(ref)
                continue
            if ref:
                seen.add(ref)
            kept.append(line)
        md = "\n".join(kept)
        if removed_extra:
            log.event("warning", code="UNKNOWN_REF_IN_NOTES",
                      message=f"removed {len(removed_extra)} bullets about items outside the range: {sorted(set(removed_extra))}")
        if removed_dupe:
            log.event("warning", code="DUPLICATE_REF_REMOVED",
                      message=f"removed {len(removed_dupe)} repeated bullets: {sorted(set(removed_dupe))}")
    if missing:
        log.event("warning", code="ITEM_MISSING_FROM_NOTES", message=f"writer dropped {len(missing)} items; appending them")
        by = {ref_of_pr(p.number): bullet_pr(p) for p in prs} | {ref_of_commit(c): bullet_commit(c) for c in direct}
        md = md.rstrip() + "\n\n### Other\n\n" + "\n".join(by[r] for r in missing) + "\n"
    # v1 trusted its first pass and logged "missing: []" for notes that were missing a PR.
    missing, extra, dupes = _check(md, want)
    ok = not missing and not extra and not dupes
    log.event("verify", pass_=2, expected=len(want), missing=missing, unexpected=extra, duplicated=dupes, ok=ok)
    return md, ok
