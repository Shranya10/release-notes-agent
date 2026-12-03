# relnotes: release notes that name every change between two tags

**Outcome (checkable).** Given a public Git repository and two tags, produce
Markdown release notes that name every pull request merged between the tags as
`(#number)` and every other non-housekeeping change on the release line as
`(commit abc1234)`, and name nothing outside that range.

## Run it in three commands

```bash
pip install -r requirements.txt
cp .env.example .env            # then paste one free model key into .env (Gemini or Groq)
python -m relnotes pallets/click 8.1.7 8.1.8
```

Needs Python 3.10+ and `git` on PATH. With no model key the agent still runs,
using its template writer, and says so in the log. The notes go to stdout; the
last line points to the run log.

## What else is here

| Command | What it does |
|---|---|
| `python eval/run_eval.py` | Runs all 25 inputs in `eval/inputs.json` (21 real releases, 4 bad inputs) and prints one table, including an on-disk check of every `notes.md` |
| `python eval/run_eval.py --no-llm --only pandas-backport,react-big-range` | Just the two runs that exposed the Phase 2 bug, no model needed |
| `git checkout phase1 && python eval/run_eval.py --no-llm` | The v1 agent, bug included (Linux/macOS; v1 predates Windows support) |
| `python eval/run_eval.py --recheck eval/results/<stamp>` | Re-check saved notes (missing, duplicated, unexpected items) without re-running |
| `python -m pytest -q` | 44 tests, offline: a local git repo stands in for GitHub, a local HTTP server for the model |

## Each run writes a log a stranger can follow

`runs/<time>_<repo>_<from>_<to>/`
- `log.md`: input, plan, every tool call with its input, output and time,
  the model call with tokens, warnings, the final notes, then total time and tokens.
- `events.jsonl`: the same events, one JSON object per line, written as they
  happen, so a crash still leaves a log.
- `notes.md`: the output.

## Layout

```
relnotes/
  agent.py      plan -> retrieve -> write -> verify; the outcome guard
  gitsource.py  retrieval tools: fetch_repo, resolve_tag, count_behind, list_commits; PR + direct-commit extraction
  llm.py        one OpenAI-compatible POST; Gemini / Groq / OpenAI / OpenRouter / Ollama via env
  runlog.py     thread-safe event log, secret scrubbing, Markdown rendering
eval/           inputs.json, run_eval.py, results-v1/ and results-v2/ summaries
docs/phase2.md  the bug trail and the log evidence behind the feature
docs/video-script.md  a 3:45 shot list for the demo video
tests/
```

## Model configuration (`.env`)

Large releases are sent in chunks of `LLM_CHUNK_CHARS` (default 12000) to stay under free-tier per-minute limits.
Set one key. The first one found wins: `GEMINI_API_KEY` (gemini-2.5-flash),
`GROQ_API_KEY` (openai/gpt-oss-120b), `OPENAI_API_KEY`, `OPENROUTER_API_KEY`.
`LLM_MODEL` overrides the model. For a local model, set
`LLM_BASE_URL=http://localhost:11434/v1` and `LLM_MODEL=llama3.1` (Ollama); then
nothing leaves the machine except the `git fetch`.

Clones are cached in `~/.cache/relnotes` (override with `RELNOTES_CACHE`). Only
commit objects are fetched (`--filter=tree:0`): no file contents.
