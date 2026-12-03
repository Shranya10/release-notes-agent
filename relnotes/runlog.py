"""Run log: one folder per run, a machine log (events.jsonl) and a human log (log.md).

Design rules
- Every event is appended as one JSON line the moment it happens, so a crash
  still leaves a readable log up to the crash.
- Writes go through one lock. Within one run the steps are sequential, but the
  LLM client's rate-limit callback and any future parallel tool calls may write
  from other threads, and interleaved half-lines would make the log unreadable.
- Secrets never reach this module: callers pass inputs without headers/tokens,
  and `_scrub` masks anything that still looks like a credential.
"""
from __future__ import annotations

import json
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SECRET_RE = re.compile(r"(gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{30,})")


def _scrub(obj: Any) -> Any:
    if isinstance(obj, str):
        return _SECRET_RE.sub("***", obj)
    if isinstance(obj, dict):
        return {k: _scrub(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_scrub(v) for v in obj]
    return obj


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-")[:80]


class RunLog:
    def __init__(self, runs_dir: Path, label: str):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")[:-4]
        self.dir = Path(runs_dir) / f"{stamp}_{_slug(label)}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._jsonl = open(self.dir / "events.jsonl", "a", encoding="utf-8")
        self._t0 = time.perf_counter()
        self._seq = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self.tool_calls = 0
        self.http_requests = 0
        self.tool_ms: dict[str, float] = {}

    # ------------------------------------------------------------------ core
    def event(self, kind: str, **data: Any) -> None:
        with self._lock:
            self._seq += 1
            rec = {
                "seq": self._seq,
                "t_ms": round((time.perf_counter() - self._t0) * 1000, 1),
                "kind": kind,
                **_scrub(data),
            }
            self._jsonl.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            self._jsonl.flush()

    def tool(self, name: str, inp: dict, out: Any, ms: float, ok: bool = True,
             http_requests: int = 0, error: str | None = None) -> None:
        with self._lock:
            self.tool_calls += 1
            self.http_requests += http_requests
            self.tool_ms[name] = self.tool_ms.get(name, 0.0) + ms
        self.event("tool_call", tool=name, input=inp, output=out, ms=round(ms, 1),
                   ok=ok, http_requests=http_requests, error=error)

    def llm(self, model: str, prompt_chars: int, tokens_in: int, tokens_out: int,
            ms: float, ok: bool, error: str | None = None, output_preview: str = "") -> None:
        with self._lock:
            self.tokens_in += tokens_in
            self.tokens_out += tokens_out
        self.event("llm_call", model=model, prompt_chars=prompt_chars, tokens_in=tokens_in,
                   tokens_out=tokens_out, ms=round(ms, 1), ok=ok, error=error,
                   output_preview=output_preview[:400])

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000

    def close(self, status: str, **extra: Any) -> dict:
        summary = {
            "status": status,
            "total_ms": round(self.elapsed_ms(), 1),
            "tool_calls": self.tool_calls,
            "http_requests": self.http_requests,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "ms_by_tool": {k: round(v, 1) for k, v in sorted(self.tool_ms.items(), key=lambda kv: -kv[1])},
            **extra,
        }
        self.event("summary", **summary)
        self._jsonl.close()
        (self.dir / "log.md").write_text(render_markdown(self.dir / "events.jsonl"), encoding="utf-8")
        return summary


# ---------------------------------------------------------------- rendering
def _short(v: Any, n: int = 600) -> str:
    s = json.dumps(v, ensure_ascii=False, default=str) if not isinstance(v, str) else v
    return s if len(s) <= n else s[:n] + f" … (+{len(s) - n} chars, full value in events.jsonl)"


def render_markdown(jsonl_path: Path) -> str:
    """Turn events.jsonl into a log a stranger can follow top to bottom."""
    lines: list[str] = []
    for raw in Path(jsonl_path).read_text(encoding="utf-8").splitlines():
        e = json.loads(raw)
        k, t = e["kind"], f'{e["t_ms"]/1000:7.2f}s'
        if k == "input":
            lines += ["# Run log", "", "## Input", "", "```json", json.dumps(e["input"], indent=2), "```", ""]
        elif k == "plan":
            lines += ["## Plan", ""] + [f"{i}. {s}" for i, s in enumerate(e["steps"], 1)] + ["", "## Steps", ""]
        elif k == "step":
            lines += [f"### [{t}] {e['name']}", "", e.get("detail", ""), ""]
        elif k == "tool_call":
            status = "ok" if e["ok"] else f"FAILED: {e.get('error')}"
            lines += [f"- `[{t}]` **{e['tool']}** — {e['ms']:.0f} ms, {e['http_requests']} HTTP — {status}",
                      f"  - in: `{_short(e['input'], 300)}`",
                      f"  - out: `{_short(e['output'])}`"]
        elif k == "llm_call":
            status = "ok" if e["ok"] else f"FAILED: {e.get('error')}"
            lines += [f"- `[{t}]` **LLM {e['model']}** — {e['ms']:.0f} ms, "
                      f"{e['tokens_in']} in / {e['tokens_out']} out tokens, prompt {e['prompt_chars']} chars — {status}"]
        elif k == "warning":
            lines += [f"- `[{t}]` ⚠️ **{e['code']}** — {e['message']}"]
        elif k == "error":
            lines += ["", f"## Error at {t}", "", f"`{e['type']}`: {e['message']}", ""]
        elif k == "output":
            lines += ["", "## Final output", "", e["markdown"], ""]
        elif k == "summary":
            lines += ["## Cost", "", "```json", json.dumps({x: y for x, y in e.items() if x not in ("seq", "kind")}, indent=2), "```", ""]
        else:
            lines += [f"- `[{t}]` {k}: `{_short({x: y for x, y in e.items() if x not in ('seq', 't_ms', 'kind')})}`"]
    return "\n".join(lines) + "\n"
