# Review: the checklist for every change

Every reviewer, human or agent, applies this checklist to every PR that changes `skills/`, `AGENTS.md`, `fleet/` or a
workflow, the author first. Read the diff, not the author's summary. A failed item gets its action as a review comment; the PR
merges only when every item passes. The rules cited live in `method/decisions.md`; this file only names what to check.

`kb.py lint --base origin/main` (CI: check 5 of `fleet/scope_lint.py`) catches the mechanical part of "History" in added
lines. It cannot read meaning, so every item below still applies to every line.

## Principles (decisions.md "Principles" and "What follows from them")

| Check | Action |
|---|---|
| 1: a measured result or a reference engine's structure presented as settled beyond the device, shapes, design and SDK it was measured on; a leader used as a cap | Rewrite with the conditions and the number (decisions.md "From 1", section 1 "Any task"); delete it when the conditions are unknown. |
| 2: work split into kernels with no stated necessity; judged per kernel, by launch count or busy %; per-op kernels as the target | Reject the rationale; rewrite from the data flow, fused by default, judged by bucket (decisions.md "From 2", sections 2 and 3). |
| 3: a more expensive tool before a cheaper one can answer (a full-model, gate or DevLab run for a kernel question, trial and error before a profile or symbolic check, integration before unit tests, a correctness re-run on a same-type machine) | Rewrite to the ladder (decisions.md "From 3", sections 3 and 7). |
| Any rule that contradicts a principle | Reject; the principle wins (decisions.md "Principles"). |

## History

| Check | Action |
|---|---|
| A date, run id, job URL, PR number or session name that no step needs; a story of how something was found | Rewrite as the current rule or the conditioned fact; evidence goes to `bench/decisions.jsonl`, the technique log, the card's evidence or the PR body. |
| An old state kept beside the current one (`previously`, `used to`, `superseded`, `(was X)`, `as of`) | Delete the old state; keep what is true now. |
| A result kept only as history: it lost once, and no condition in it changes a decision today | Delete it. |
| `never` / `always` about a technique, or `did not help` / `no gain`, without device, shapes, design, SDK and the number | Rewrite with them, or delete. Process rules (gates, scope, publishing) are not verdicts. |

## Single source

| Check | Action |
|---|---|
| A rule restated that has a single source (a principle, a decisions.md row, a methodology rule) | Replace the copy with a reference to the source. |
| A fact copied into a second KB node | Keep it in the one node topic `kb-authoring` names. |
| A new `lint_allow.json` entry (`fresh` paths or lines, `duplicates`) | Approve only when its reason shows the text is evidence where evidence belongs (a result log, a fixture) or a copy the owner sanctioned; otherwise reject the entry and rewrite the text. |
