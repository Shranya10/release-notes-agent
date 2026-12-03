"""CLI: python -m relnotes owner/repo FROM_TAG TO_TAG [--no-llm] [--runs-dir runs]"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .agent import RunInput, run


def load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):      # Windows consoles: don't crash on emoji in titles
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    load_dotenv()
    ap = argparse.ArgumentParser(prog="relnotes", description="Release notes for every PR merged between two tags.")
    ap.add_argument("repo", help="owner/name, e.g. pallets/click")
    ap.add_argument("from_tag")
    ap.add_argument("to_tag")
    ap.add_argument("--no-llm", action="store_true", help="skip the model; use the template writer")
    ap.add_argument("--runs-dir", default="runs")
    a = ap.parse_args(argv)
    res = run(RunInput(a.repo, a.from_tag, a.to_tag), Path(a.runs_dir), use_llm=not a.no_llm)
    if res.ok:
        print(res.markdown)
    else:
        print(f"error: {res.error}", file=sys.stderr)
    s = res.summary
    print(f"\n[{s['status']}] {s.get('prs', 0)} PRs, {s.get('direct', 0)} direct commits, {s['tool_calls']} tool calls, "
          f"{s['tokens_in']}+{s['tokens_out']} tokens, {s['total_ms']/1000:.1f}s — log: {res.run_dir}/log.md",
          file=sys.stderr)
    return 0 if res.ok else 1


if __name__ == "__main__":
    sys.exit(main())
