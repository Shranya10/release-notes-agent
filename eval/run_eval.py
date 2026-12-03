"""Run the agent over eval/inputs.json and write one summary table.

    python eval/run_eval.py [--no-llm] [--only id1,id2] [--workers 4] [--out eval/results]
    python eval/run_eval.py --recheck eval/results/<stamp>     # re-check saved runs only

Runs execute in parallel (different repos share nothing; the same repo is
serialised by the per-clone lock in gitsource). The LLM call is the rate-limited
part on free tiers, so --workers also caps concurrent model calls.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from relnotes.__main__ import load_dotenv  # noqa: E402
from relnotes.agent import RunInput, run  # noqa: E402


# Written separately from relnotes.agent on purpose: this check must not share
# the agent's bugs. Same rule as the outcome: every retrieved item is the subject
# (the last reference) of exactly one list line, and no list line is about
# anything else.
_LIST_LINE = re.compile(r"^\s*(?:[-*+\u2022]|\d+[.)])\s+")
_PAREN_REF = re.compile(r"\(\s*(?:PR|pull\s+request|pull)?\s*\[?`?(#\d+|commit\s+`?[0-9a-f]{7,40})`?\]?(?:\([^)\s]*\))?\s*\)", re.I)
_BARE_REF = re.compile(r"(#\d+|\bcommit\s+[0-9a-f]{7,40})\b", re.I)


def _subject(line: str) -> str | None:
    if not _LIST_LINE.match(line):
        return None
    refs = _PAREN_REF.findall(line) or _BARE_REF.findall(line)
    if not refs:
        return None
    r = refs[-1].replace("`", "").lower()
    return "commit " + r.split()[-1][:7] if r.startswith("commit") else r


def expected_items(run_dir: Path) -> tuple[set[str], bool]:
    """(items the run retrieved, complete?). New logs carry an 'items' event with the
    full list; older logs only have a display line cut at 80 PRs / 40 commits."""
    want, complete = set(), True
    for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e["kind"] == "items":
            return {f"#{n}" for n in e["prs"]} | {f"commit {h}" for h in e["direct"]}, True
        if e["kind"] == "step" and e["name"] in ("Retrieved item set", "Retrieved PR set"):
            prs_part, _, commits_part = e["detail"].partition("|")
            want |= {f"#{n}" for n in re.findall(r"#(\d+)", prs_part)}
            want |= {f"commit {h}" for h in re.findall(r"\b([0-9a-f]{7})\b", commits_part)}
            complete = "…" not in e["detail"]
    return want, complete


def disk_check(run_dir: Path) -> str:
    """Independent of the agent's own verify: check notes.md on disk against the
    items the log says were retrieved. This is the check that exposed the v1 bug."""
    notes = run_dir / "notes.md"
    if not notes.exists():
        return "-"
    want, complete = expected_items(run_dir)
    subjects = [r for r in map(_subject, notes.read_text(encoding="utf-8").splitlines()) if r]
    seen = set(subjects)
    problems = []
    if missing := sorted(want - seen):
        problems.append(f"missing {missing[:6]}{'…' if len(missing) > 6 else ''}")
    if dupes := sorted({r for r in subjects if subjects.count(r) > 1}):
        problems.append(f"duplicated {dupes[:6]}{'…' if len(dupes) > 6 else ''} ({len(dupes)})")
    if extra := sorted(seen - want) if complete else []:
        problems.append(f"unexpected {extra[:6]}")
    verdict = "PASS" if not problems else "FAIL " + "; ".join(problems)
    return verdict + ("" if complete else " (old log: only the first 80 PRs checked)")


def recheck(results_dir: Path) -> int:
    """Re-run the on-disk check over saved runs, without running the agent again."""
    runs = sorted((results_dir / "runs").glob("*/"))
    if not runs:
        print(f"no runs under {results_dir}")
        return 1
    for d in runs:
        print(f"{d.name[19:][:48]:48}  {disk_check(d)}")
    return 0


def warnings_of(run_dir: Path) -> list[str]:
    out = []
    for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e["kind"] == "warning":
            out.append(e["code"])
    return out


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="eval/results")
    ap.add_argument("--recheck", metavar="RESULTS_DIR", help="only re-check saved runs, e.g. eval/results/20261203-160047")
    a = ap.parse_args()
    if a.recheck:
        return recheck(Path(a.recheck))
    cases = json.loads(Path("eval/inputs.json").read_text(encoding="utf-8"))
    if a.only:
        keep = set(a.only.split(","))
        cases = [c for c in cases if c["id"] in keep]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(a.out) / stamp
    runs_dir = out_dir / "runs"

    def one(c):
        t = time.perf_counter()
        try:
            r = run(RunInput(c["repo"], c["from"], c["to"]), runs_dir, use_llm=not a.no_llm)
            s = r.summary
            return {"id": c["id"], "status": s["status"], "prs": s.get("prs", 0), "direct": s.get("direct", "-"),
                    "commits": s.get("commits", 0), "coverage": s.get("pr_coverage", "-"),
                    "check": disk_check(r.run_dir),
                    "s": round(s["total_ms"] / 1000, 2), "tokens": s["tokens_in"] + s["tokens_out"],
                    "warnings": warnings_of(r.run_dir), "error": r.error, "log": str(r.run_dir / "log.md")}
        except Exception as e:  # a crash is a result too
            return {"id": c["id"], "status": "crash", "error": repr(e), "s": round(time.perf_counter() - t, 2)}

    print(f"running {len(cases)} cases with {a.workers} workers; first runs clone each repo, so they are slow", flush=True)
    done = 0

    def one_progress(c):
        nonlocal done
        r = one(c)
        done += 1
        print(f"  [{done}/{len(cases)}] {r['id']}: {r['status']} {r.get('check', '')} ({r['s']}s)", flush=True)
        return r

    with ThreadPoolExecutor(a.workers) as pool:
        rows = list(pool.map(one_progress, cases))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"{'id':22} {'status':7} {'prs':>4} {'direct':>6} {'commits':>7} {'cover':>5} {'secs':>5} {'tokens':>6}  "
          f"{'notes check':12} warnings / error")
    for r in rows:
        print(f"{r['id']:22} {r['status']:7} {r.get('prs', ''):>4} {r.get('direct', ''):>6} {r.get('commits', ''):>7} "
              f"{r.get('coverage', ''):>5} {r['s']:>5} {r.get('tokens', ''):>6}  {r.get('check', ''):12} "
              f"{','.join(r.get('warnings', [])) or ''} {r.get('error') or ''}")
    print(f"\nsummary: {out_dir}/summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
