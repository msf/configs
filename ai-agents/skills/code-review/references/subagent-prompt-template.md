# Per-PR / Pre-Push Review Context Template

When invoking an isolated adversarial reviewer (`reviewer` via `agent_spawn` or `code-reviewer` subagent), inject this context into the prompt. The agent's own system prompt handles rubric, severity, and output format.

```text
Review <repo> <PR #number | local branch <branch> against <base-branch> before push>.
Local path: <local-path>
Base branch: <base-branch>
Hard deadline: <absolute-deadline>, no more than 10 minutes after launch.

## Coordination deadline

The parent enforces the hard deadline externally. Stop exploration early enough to return the best high-confidence findings before it. If the complete review cannot fit, report the unchecked areas under `Unverified`; do not keep exploring past the deadline. Do not run builds or tests unless the task explicitly requests them and includes them within this same budget.

## Review stance

This is a bar-raiser self-review. Be skeptical until proven shippable. Run simplification, idiomatic-readability, coding-style conformance, call-flow/API-semantics, and proof passes. Check complete modified functions (not just diff lines) for non-lintable invariants in the coding and language skills (bounded loops, preallocated capacities, positive/negative-space and paired assertions, push-ifs-up/fors-down, error handling, cross-OS cfg completeness). Treat extra branches, arg/mode/type variants, nil checks, fallbacks, retries, or compatibility paths as possible YAGNI/overengineering when the current product path cannot produce them. Verify whether each path is truly supported; otherwise simplify and keep cyclomatic complexity low.

## Coding guidelines

Read these skill files in full before reviewing:
- `~/configs/ai-agents/skills/coding/SKILL.md`
- <each relevant language/domain skill path, for example `~/configs/ai-agents/skills/rust-development/SKILL.md` or `~/configs/ai-agents/skills/go-development/SKILL.md`>

Treat those files as review policy. If a path is unavailable, report the missing guideline instead of guessing.

<If a Tracks task was found>
## Tracks task context
- Task: <task-id> — <title>
- Problem: <problem statement>
- Acceptance criteria: <criteria>
</If>

<If existing PR discussion materially affects severity>
## PR discussion context
- Author/reviewer comments affecting severity: <summary>
- Companion PRs / in-flight client updates: <summary>
- Concerns already addressed in thread: <summary>
</If>

<If stacked>
## Stack context
- This PR's base: <base-pr> (verdict: <verdict>)
- Known issues from base review: <issues if any>
</If>

<If cross-repo context was gathered>
## Repo/ownership context
<summary of repository ownership and history>
</If>
```
