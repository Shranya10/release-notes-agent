"""Run the agent over eval/inputs.json and write one summary table.

    python eval/run_eval.py [--no-llm] [--only id1,id2] [--workers 4] [--out eval/results]

Runs execute in parallel (different repos share nothing; the same repo is
serialised by the per-clone lock in gitsource). The LLM call is the rate-limited
part on free tiers, so --workers also caps concurrent model calls.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from relnotes.__main__ import load_dotenv  # noqa: E402
from relnotes.agent import RunInput, run  # noqa: E402


def warnings_of(run_dir: Path) -> list[str]:
    out = []
    for line in (run_dir / "events.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e["kind"] == "warning":
            out.append(e["code"])
    return out


def main() -> int:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="eval/results")
    a = ap.parse_args()
    cases = json.loads(Path("eval/inputs.json").read_text())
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
            return {"id": c["id"], "status": s["status"], "prs": s.get("prs", 0), "commits": s.get("commits", 0),
                    "s": round(s["total_ms"] / 1000, 2), "tokens": s["tokens_in"] + s["tokens_out"],
                    "warnings": warnings_of(r.run_dir), "error": r.error, "log": str(r.run_dir / "log.md")}
        except Exception as e:  # a crash is a result too
            return {"id": c["id"], "status": "crash", "error": repr(e), "s": round(time.perf_counter() - t, 2)}

    with ThreadPoolExecutor(a.workers) as pool:
        rows = list(pool.map(one, cases))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2))
    print(f"{'id':22} {'status':7} {'prs':>5} {'commits':>7} {'secs':>6} {'tokens':>7}  warnings / error")
    for r in rows:
        print(f"{r['id']:22} {r['status']:7} {r.get('prs', ''):>5} {r.get('commits', ''):>7} {r['s']:>6} "
              f"{r.get('tokens', ''):>7}  {','.join(r.get('warnings', [])) or ''} {r.get('error') or ''}")
    print(f"\nsummary: {out_dir}/summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
