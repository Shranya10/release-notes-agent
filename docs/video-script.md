# Demo video script (target 3:45, screen + voice)

Before recording: put a model key in `.env`, run `python eval/run_eval.py --no-llm` once so the clones are
cached, and make the terminal font large. Say the lines in your own words.

| Time | Screen | Say |
|---|---|---|
| 0:00–0:20 | README, outcome sentence | "The agent writes release notes that name every PR between two tags, and nothing else. That's checkable, so the eval checks it." |
| 0:20–1:00 | `python -m relnotes pallets/click 8.1.7 8.1.8` | "It clones commit objects only, lists the range, maps commits to PRs, the model groups them, and code verifies the result." Point at the summary line: PRs, tokens, seconds. |
| 1:00–1:25 | open the run's `log.md` | Scroll: input, plan, each tool call with input/output/ms, the LLM call with tokens, verify, cost. "A stranger can follow this." |
| 1:25–2:25 | `git checkout phase1` then `python eval/run_eval.py --no-llm --only pandas-backport,react-big-range` | "v1 says ok." Open pandas `notes.md`, search 57907: absent. Show the warning line in `log.md`: "removing those lines". Show the title: `Revert "… (#57796)" (#57907)`. "The guard read a PR number inside a title as the line's identity, deleted it, and never re-checked." |
| 2:25–2:50 | `git checkout main` then same command | Table shows `PASS`. Search 57907: present. "Bullets are owned by their trailing reference, and verify re-runs on the final text." |
| 2:50–3:30 | `python -m relnotes golang/go go1.22.0 go1.22.1` (show v1 result first if time: "No merged pull requests") | "The logs showed 4 of 21 real releases came out empty, including two security releases, because those projects don't use GitHub PRs. Now direct commits on the release line are listed and verified, and housekeeping is skipped." Show `pr_coverage` and `DIRECT_COMMITS` in the log. |
| 3:30–3:45 | `python eval/run_eval.py` full table | "25 inputs: 21 pass the on-disk check, 4 bad inputs fail with a clear message." |
