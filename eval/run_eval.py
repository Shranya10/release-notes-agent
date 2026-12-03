"""Run the agent over eval/inputs.json and write one summary table.

    python eval/run_eval.py [--no-llm] [--only id1,id2] [--workers 4] [--out eval/results]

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


def disk_check(run_dir: Path) -> str:
    """Independent of the agent's own verify: diff notes.md on disk against the
    item set the log says was retrieved. This is the check that exposed the v1 bug."""
    notes = run_dir / "notes.md"
    if not notes.exists():
        return "-"
    want: set[str] = set()
    for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e["kind"] == "step" and e["name"] in ("Retrieved item set", "Retrieved PR set"):
            prs_part, _, commits_part = e["detail"].partition("|")
            want |= {f"#{n}" for n in re.findall(r"#(\d+)", prs_part)}
            want |= {f"commit {h}" for h in re.findall(r"\b([0-9a-f]{7})\b", commits_part)}
    text = notes.read_text(encoding="utf-8")
    owned = set(re.findall(r"\((#\d+|commit [0-9a-f]{7})\)(?:\s+by\s|\s*$)", text, re.M))
    missing = sorted(want - owned, key=str)
    return "PASS" if not missing else f"FAIL missing {missing}"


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
    a = ap.parse_args()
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
