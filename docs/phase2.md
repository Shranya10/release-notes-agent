# Phase 2: what the logs showed and what changed

Eval set: `eval/inputs.json`, 21 real tag ranges across 21 repositories plus 4
bad inputs. v1 is git tag `phase1`; v2 is `main`. Reproduce either with
`python eval/run_eval.py --no-llm` (about 10 s once the clones are cached).

## 1. Bug: the verify guard deleted valid PRs from the notes

**Symptom.** v1 reported `status: ok` for all 21 real ranges. An independent
check that diffs `notes.md` on disk against the retrieved PR set (now built into
`eval/run_eval.py`) failed on two runs:

```
facebook-react_v18.2.0_v18.3.0   FAIL missing ['#28874']
pandas-dev-pandas_v2.2.1_v2.2.2  FAIL missing ['#57907']
```

Both runs had also logged `UNKNOWN_PR_IN_NOTES`, the only two runs to do so.

**Hypotheses and the log lines that decided them** (pandas run):

| # | Hypothesis | Evidence | Verdict |
|---|---|---|---|
| H1 | Retrieval missed #57907 | `step "Retrieved PR set"` lists `#57907`; `extract_prs` → `prs: 34` | killed |
| H2 | The writer dropped it | `verify {"expected": 34, "found": 34, "missing": []}`, so the draft had all 34 | killed |
| H3 | The guard removed it | `warning UNKNOWN_PR_IN_NOTES "notes cite PRs not in range: [57796]; removing those lines"`; and `git log` shows #57796 only inside #57907's title: `Backport PR #57905 on branch 2.2.x (Revert "Fix issue with Tempita recompilation (#57796)") (#57907)` | **confirmed** |

React was the same shape: `Deprecate renderToStaticNodeStream (#28872) (#28874)`,
`unexpected: [28872]`, and #28874's line was deleted.

**Root cause.** Two defects together:
1. `verify_and_repair` treated *any* `(#N)` on a line as the line's identity, so a
   title that cites another PR made its line look foreign.
2. It computed `missing` **before** deleting lines and never re-checked, so the
   log said `missing: []` about notes that were missing a PR. The log was wrong as
   well as the output.

**Fix (chosen).** A bullet is owned only by the reference at its end, right
before ` by ` (`OWNED_REF` in `agent.py`), and the prompt now says so. After any
repair, verification runs again on the exact text being returned. If it still
fails, the run ends `outcome_violated` instead of `ok`. Regression test:
`test_title_citing_another_pr_is_not_deleted`.

**Fixes considered and rejected**

- *Stop deleting foreign lines and only warn.* That would keep a PR number the
  model invented, which breaks the other half of the outcome ("name nothing
  outside the range").
- *Strip `(#N)` from titles before writing.* That changes the project's own words.
  "Revert … (#57796)" is the useful part of that title. The model can also add
  such references back, so the guard still has to cope with them.
- *Only re-verify after repair.* Necessary but not enough alone: the re-appended
  #57907 line still contains `(#57796)`, is flagged again, and the run would
  oscillate or fail. It stops the silent loss but not the misreading, so it is
  kept as the second half of the fix.

**After.** v2 disk check: 21/21 PASS. Both lines are present, e.g.
`- Backport PR #57905 … (#57907) by @Lumberbot (aka Jack)`.

## 2. Feature: release-line coverage and direct commits

**Log evidence.**
- 4 of 21 real releases produced *"No merged pull requests"*: `go-gerrit` (0 PRs / 20
  commits), `django-trac` (0/21), `express-security` (0/6), `curl-closes` (0/1).
  go1.22.1 and express 4.19.2 are **security releases**. An empty page is the
  worst possible output for them.
- `react-big-range`: 6 of 10 commits unlinked. Those were the actual 18.3 changes
  (deprecation warnings), committed straight to the release branch.
- `COMMITS_WITHOUT_PR` fired on 15/21 runs and was mostly noise, because it
  counted commits *inside* merged PR branches. click logged 59 unlinked commits.
  Only 16 were on the release line.

These are the "input type that fails most": projects that do not merge through
GitHub PRs (Gerrit, Trac and mailing-list workflows, maintainers pushing
security fixes directly).

**What was built.**
- `list_commits` marks first-parent commits (the release line). The coverage
  metric `pr_coverage` (release-line commits that are PRs) is logged on every run.
- `direct_commits` keeps release-line, non-merge commits that are not part of a
  PR. They are listed as `(commit abc1234)` and verified like PRs.
- `HOUSEKEEPING_RE` drops version bumps and changelog edits. It was written from
  the unlinked subjects in the v1 logs (`4.19.2`, `RLS: 2.2.2`,
  `🔖 Release version 0.110.1`, `[5.0.x] Added release date…`, 171 ×
  `📝 Update release notes` in fastapi). Every pattern has a test case.
- The warning is now `DIRECT_COMMITS` with the coverage percentage. It fires on 10
  runs instead of 15, and every time it lists real changes.

**After.** Go, Django, Express and React now list their real changes. curl 8.7.1
correctly says there were no changes beyond release housekeeping (it was a
re-roll of 8.7.0). fastapi skips its 171 bot commits.

## 3. Smaller fixes the same logs exposed

- `bad-swapped-tags` returned `ok` with empty notes. Now it fails with *"8.1.7 is
  older than 8.1.8 … did you swap the tags?"*
- `bad-no-repo` failed with git's `could not read Username`. Now it fails with
  *"repository … not found (or private)"*.
- `TAGS_DIVERGE` quoted a commit count whose source was not in the log.
  `count_behind` is now a logged tool call.

## 4. What the logs say to do next (not built)

In v2, `fetch_repo` is 95% of wall time (12.2 s of 12.9 s across 25 runs). That
is one network `git fetch` per run, even when both tags are already in the
cache. Tags rarely move, so skipping the fetch when both tags resolve locally
would cut a warm run to about 50 ms.

## 5. First real-model run (Groq free tier, Windows) and what it changed

Run: `python eval/run_eval.py --workers 1` with `openai/gpt-oss-120b`. 21/21 real
releases passed the on-disk check, but the logs showed three things.

| Finding | Log evidence | Change |
|---|---|---|
| Default model gone | `HTTP 404 … llama-3.3-70b-versatile does not exist or you do not have access` | Default Groq model is now `openai/gpt-oss-120b`. The fallback had kept the outcome. |
| One request over the free tier's per-minute budget | fastapi: `HTTP 413 … TPM: Limit 8000, Requested 9751` | Large releases are written in chunks (`LLM_CHUNK_CHARS`, default 12,000) and merged by heading; a 413 splits the chunk in half. Offline replay: 170 items in 3 requests. |
| Back-to-back runs over that budget | httpx, numpy, tokio, svelte: `gave up after retries (HTTP 429)` after a fixed 3 s + 6 s | Wait as long as the provider asks (Retry-After or "try again in Xs"), up to 150 s, each wait logged as `LLM_RATE_LIMITED`. |
| The model drops items | `ITEM_MISSING_FROM_NOTES` on 4 of 15 successful calls; click: 23 of 40 missing | No change: the verify step appended them. Hypothesis that look-alike Unicode hid them was checked with `ascii()` on notes.md and killed: each item appears once, in plain ASCII. |
| Windows sign-in prompt for a missing repo | bad-no-repo: `fatal: Authentication failed` | Clone and fetch run with `-c credential.helper=`; the message maps to "repository not found". |

Cost: 15 successful calls used 45,892 tokens (about 3,060 per release); a
model-written run took 4–27 s against about 2 s without the model.

## 6. Second verify bug (found by an external review, confirmed by reproduction)

**Symptom.** A reviewer fed `verify_and_repair` other bullet formats a model
might produce. Reproduced on the previous code (commit c7ba554) with two PRs:

| Model output | Old result |
|---|---|
| `- Fix x (#12)` (no "by") | `ok=True`, #12 on 2 lines |
| `- Fix x (#12) — @alice` | `ok=True`, #12 on 2 lines |
| `- Fix x ([#12](url)) by @alice` | `ok=True`, #12 on 2 lines |
| `1. Fix x (#12) by @alice` | `ok=True`, #12 on 2 lines |
| the same PR listed twice | `ok=True`, #12 on 2 lines |

**Root cause.** The §1 fix defined a bullet's item as the reference immediately
before ` by `, and only for `- ` / `* ` lines. Anything else looked "missing",
was appended a second time, and pass 2 counted duplicates without failing.
The independent eval check had the same blind spot (same tail pattern) and
read the retrieved set from a display line cut at 80 PRs (fastapi has 170).

**Did it happen in the real-model runs? Yes, on pandas.** `--recheck` on the
saved Windows/Groq eval (`eval/results/20261203-160047`, gpt-oss-120b):
20 of 21 PASS, and pandas **FAIL duplicated (33)**. `ascii()` on #57692 shows
the two lines:

```
'- Fix CI issue with calamine typing (PR #57692) by @Marco Edward Gorelli  '
'- Backport PR #57689 on branch 2.2.x (CI: fix ci (calamine typing)) (#57692) by @Marco Edward Gorelli'
```

The model wrote `(PR #57692)`; v2's verify did not recognise it, called 33
items missing, appended them again and logged `ok`. So the run's
`ITEM_MISSING_FROM_NOTES` there meant "unrecognised", not "dropped". On click
it really was dropped: `ascii()` showed each item once.

**Fix.** A list line (`-`, `*`, `+`, `•`, `1.`, `1)`) is about its last
reference in parentheses, `(#N)`, `(PR #N)`, `([#N](url))`, `(commit abc1234)`,
else its last bare `#N`. (The first version of this fix missed `(PR #N)`: on
`Revert … (#57796) (PR #57907)` it would pick #57796. Found by reading the real
output above; a test now pins it.) Repair removes bullets about foreign items and repeated
bullets (logged `DUPLICATE_REF_REMOVED`), appends missing ones, and pass 2
fails on missing, foreign **or duplicated** items. The run logs an `items`
event with the full lists; the eval check reads it, is written separately from
the agent, and fails on missing, duplicated or unexpected items. 13 new tests:
one per format above, duplicates, prose mentions, and the checker on a 170-PR release.

**Rejected.** *Asking the model harder for the exact format:* helps, but the
guard must not depend on the model obeying. *Parsing the model's output as
structured JSON:* robust to format, but loses Markdown the model writes and
fails whole on one bad character; kept free text plus a tolerant parser.

**Known limitation.** Verify checks which items are named, not whether each
summary describes its item: swapped summaries pass (pinned by
`test_known_limitation_swapped_summaries_pass`). Next step: word overlap
between each bullet and its PR title.

**Same review, smaller fixes.** Housekeeping patterns that could hide a real
change ("Prepare parser for release builds") now match only whole subjects;
on all 21 releases the skipped set is unchanged (194 subjects), and every
skipped commit is now logged in full. A repo reference containing `..` is
refused, and the clone path must stay inside the cache.
