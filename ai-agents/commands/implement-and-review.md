---
description: Worker implements, code-review skill reviews, worker applies accepted fixes
---
Implement and review: $@

1. Delegate implementation to the `worker` agent with the task scope and worktree context.
2. Read `~/.agents/skills/code-review/SKILL.md` and review the resulting diff against `coding` and applicable language skills. Follow its delegation deadline and fresh-context isolation rules.
3. Validate the findings, delegate accepted fixes to `worker` within the original scope, then verify the final diff and full CI-parity build/lint/test gate.
