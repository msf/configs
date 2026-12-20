# Pi import ledger

Update this after promoting an import. Revisions identify the inspected checkout; dirty upstream work is not implied to be part of that revision.

## 2026-08-13: OpenCode separation

Upstream revisions:

- `~/configs`: `622d8f7bf57bfd3aa59dd452ee377bcecd6269c9` (dirty checkout)
- `~/configs-private`: `97ca2d546bab3bb7d0a06c388663029ff10ca12e` (dirty checkout)
- Pi: `0.84.1`

Imported from `~/.config/opencode/skills/` into public Pi ownership:

- `code-review`, `coding`, `go-development`, `k8s-debug`, `log-investigator`
- `pr-triage`, `reflect`, `send-pr`, `skill-creator`
- `web-tool-eval`, `web-tool-routing`, `weekly-review`

Imported from `~/.config/opencode/skills-private/` into private Pi ownership:

- `dbsh`, `dune-explore`, `grafana-metrics`, `trino-bench`, `trino-heapdump`

Material adaptations:

- Removed OpenCode compatibility metadata and live path dependencies.
- Replaced the OpenCode code-review agent with Pi `code-reviewer` (`claude-opus-5:xhigh`).
- Replaced Claude/OpenCode skill evaluation with an isolated Pi runner.
- Made reflection explicit rather than an unsupported autonomous skill trigger.
- Reworked `dbsh`, `trino-bench`, and `trino-heapdump` around verified read-only/safety boundaries.
- Moved Linear, Slack, and Grafana credentials to Pi-owned runtime stores; added Pi MCP OAuth login.

Direct untracked Pi resources moved into ownership:

- Skills: `simplified-technical-english`, `tech-writing`
- Agents: `analyst-sol-max`, `doc-reviewer-terra`, `doc-style-reviewer-sol`, `ste-distiller-sol`
- Extension: customized `subagent`
- Prompt templates: `implement`, `implement-and-review`, `scout-and-plan`

## Sietch review

Inspected `~/dune/ai-first-engineering` at `25b7ff8102393a3464ce624d76dc1e9bded4ce82`.

- Rejected Sietch replacements for `code-review`, `dune-explore`, `k8s-debug`, and `log-investigator`: local versions had stronger evidence, scope, and safety workflows.
- Rejected Sietch `skill-creator`: same main instructions but missing the local implementation bundle.
- Deferred `systematic-debugging`: useful candidate, but not needed to complete harness separation.
- Rejected wholesale `git-workflow`, `github-cli`, and `babysit-pr` imports because they duplicate local policy/workflows or contain conflicting assumptions.

## 2026-08-14: public writing skills

Published in `~/configs` commit `42df2bc10d206ba6be39562fcb4fc16fee8c7dd9`:

- `simplified-technical-english`: promoted the direct local skill to public ownership unchanged (`sha256:dd5f15afe969d7324f2f31e59bb0bf90c343253c892b15bb5c0f421f4f5a2a4f`).
- `tech-writing`: moved the direct local skill from private to public ownership (`sha256:3377a5131551ed509453c049f8adcc2712c2bb85c3af3be02b844be83b6fcb71` before adaptation). Removed employer-specific identifiers and the machine-local corpus path; retained the personal style methodology and aggregate measurements.
- Validated both with `agentskills validate`; verified manifest projection with `apply.sh --verify` and the Pi ownership audit.

## 2026-08-13: config-tool reconciliation

- Made `~/configs/ai-agents/tools/manifest.txt` authoritative for every migrated Pi skill, agent, prompt, extension, instruction file, lessons file, and custom `pi-*` wrapper.
- Updated this skill and Pi's `AGENTS.md` to require `track.sh` for new resources and `apply.sh --verify` before completion.
- Extended `audit.py` to reject owned-but-unmanifested resources and manifest target drift.
- Restored two Sietch-clobbered OpenCode command projections from the manifest; backups are under `~/.agents-backup/20260813-141948/`.
- Verified `apply.sh --verify`, `checkpoint.sh --dry-run` (zero drift), audit unit tests, official skill validation, and clean Pi startup.

## 2026-08-25: top-level ownership layout

- Moved public/private skills, Pi agents, prompt templates, extensions, wrappers, and lessons out of the `$HOME` mirror into canonical top-level source directories.
- Made `ai-agents/AGENTS.md` the single instruction source; `CLAUDE.md` is an alias and every harness projects the same file.
- Kept Pi and OpenCode agents under explicit format-specific subdirectories; skills are shared.
- Updated `track.sh`, the manifest, ownership audit, dependency tooling, and docs so new resources cannot recreate the deep mirror layout.
- Backed up the pre-migration sources under `~/.agents-backup/20260825-020027/layout-migration/`.

## 2026-08-29: Pi extension usage accounting

- Reconciled the owned `subagent` extension against the Pi `0.84.4` packaged example (`sha256:4facaa61c9c781748dd000eb5d2ec0a75289986d1a6e11ce13971ca5653dc252`).
- Retained local context-isolation, model-dispatch, and project-agent confirmation behavior.
- Added complete child usage propagation, including nested tool and compaction usage, to the parent tool result.
- Updated `context-meter` to count assistant, tool, compaction, and branch-summary usage using Pi's session-accounting semantics, with a fallback for subagent usage recorded by older sessions only in tool details.
- Validated both extensions through Pi's loader, synthetic usage smoke tests, manifest verification, and the Pi ownership audit.

## 2026-09-06: local wiki memory

- Adapted the existing owned wiki skill, not a new upstream import. Previous SHA256: `a611c76264007553c788befc15d056c617a991c1fbad5a5e1e9d0d18fa75a731`; new SHA256: `847ffaf441f2f6f12de7046c80d6d8ceeda5af16c8de016b2a8f7b47e5612cbc`. Config checkout at final inspection: `c1753975289d0faf8bad035df7e87cba235a3c82`, with this adaptation uncommitted.
- Replaced the compulsory long server-wiki bootstrap with explicit/local root selection, a short entry point, selective retrieval, source-backed narrow capture, and personal/work boundaries. Personal wiki content remains outside config repositories.
- Added a shared Local Memory trigger; pointed pi-lean skill/prompt imports at owned sources rather than another harness's projections. Preserved existing manifest links; no model-serving or synchronization changes.
- Validated the skill schema, both Pi resource loaders, native cloud/local retrieval, manifest projection and Pi ownership audit. The private pilot at `~/play/wiki-memory-eval/pilot-01/REPORT.md` preserves all policy variants and curation failures. Explicit `/skill:wiki` invocation worked for local retrieval; unattended local-model curation is not validated.

## 2026-09-06: shared wiki projection reconciliation

- Kept the wiki skill from `a515800` unchanged. Registered `.claude/skills/wiki` through `track.sh` against the same canonical source as Pi; Pi does not depend on the Claude projection. Added regression coverage for both public skill paths.
- Scoped standalone Pi's bundled Node runtime to `pi` and `pi-lean` launches instead of changing the shell's general Node version. Verified Pi 0.85.1 with Node 22.23.1 on the second machine; the laptop remains on Node 24.13.0.
- Verified both Pi profile loaders on both machines and a native read-only Claude `/wiki` invocation on the second machine. Laptop manifest verification and Pi audit pass. Full second-machine audit remains blocked by missing private resources and provider availability; see the private deployment report before claiming complete reconciliation.
- Personal wiki contents, credentials, and machine-generated catalogs remain outside this public configuration change.

## 2026-09-15: retire duplicate resources and instructions

Owned-source cleanup from `~/configs` at `caff3b2` (dirty checkout), using Pi 0.85.1; no upstream import.

- Renamed the canonical rules to `ai-agents/instructions.md` and repointed existing global projections through the apply helpers. Removed the duplicate `~/configs/AGENTS.md` and subtree `CLAUDE.md` alias. Native Pi context probes load the rules exactly once in both profiles from the configs root, ai-agents root, and skills directory.
- Retired four legacy workspace wrappers, the standalone Slack MCP CLI, the generic Pi `reviewer`, and four redundant command templates. Workspace routing now delegates Notion and Slack to their dedicated skills; implementation review follows `code-review`. Reflection uses native `/skill:reflect` and `/skill:weekly-review` commands.
- Verified 32 skills without discovery diagnostics, 10 agents, three native prompts and review argument expansion, five instruction projections, 18 retired paths absent, five custom extensions preserved, and five audit tests passing. The full Pi ownership/schema/model audit passes.
- `apply.sh --verify` still reports two pre-existing OpenCode/Sietch command mismatches and two missing Pi-lean source files. Settings/models recovery and relocation belong to the user's parallel work; Sietch ownership repair is separate. Backups: `~/.agents-backup/20260915-142616-pi-tidy/`. No credentials, caches, or package installations were removed.

## 2026-09-15: selected Sietch material and slim Pi-lean prompts

- Preserved Andre's unchanged OpenCode reviewer as the **unloaded candidate** `agents/candidates/andre-code-reviewer.md`, not a Pi import. Source revision/hash and format limitations are recorded in `agents/candidates/README.md`. Restored the original tracked OpenCode `code-reviewer.md` from its byte-verified backup and removed that in-tree backup. No reviewer conversion, invocation, or quality evaluation was performed.
- Adapted full-diff inspection, repository-template preservation, and confirmed issue linkage from the inspected deployed `create-pr` into `send-pr`. The deployed source (`sha256:6f93e158f0432292b9fa1c903f71e8327a44bfe3b4e716ae327fb475b2d3eba8`) differs from the older repository checkout, which was also read; its heavy description format and Graphite workflow were not imported. Added the concrete existing-code reuse check from `simplify` (`sha256:581d889f230135e9693096db2aff0429372a31287ffa43b7f4714fd29cf7fc4b`) to normal `code-review`. Removed only the selected `create-pr`, `handoff`, and `simplify` command links; upstream files remain untouched.
- After the user restored Pi-lean's settings/models, replaced its broad command-directory import with three explicit prompt file paths and removed its shared prompt-directory projection. Native Pi resolution now enables exactly `implement`, `implement-and-review`, and `scout-and-plan` in both profiles, with no Sietch templates. Other Pi-lean settings, skills, models, and extensions were unchanged.
- Both changed skills pass official validation; the Pi ownership/schema/model audit and five audit tests pass. Candidate bytes/isolation, original reviewer restoration, and selected removals were checked without model calls. Full manifest verification still reports only the two existing `dune-analyze` / `add-table-specs` OpenCode link conflicts; broader Sietch ownership separation remains deferred. Backups: `~/.agents-backup/20260915-163636-sietch-selection/`.

## 2026-09-15: private datashare table-add skill

- Added `datashare-add-table` as one private, independently owned `SKILL.md`, registered with `track.sh --private`. Source provenance and operational details stay in the private file. No wrappers, agent imports, or dependency on the old command at runtime.
- Verified against current repository tooling, validated the skill schema, and confirmed native Pi discovers it exactly once. The Pi audit passes with 33 skills; five audit tests pass. The two existing OpenCode manifest conflicts remain unchanged.
- No table configuration, queries, deployments, or flow triggers were executed. The skill defaults to configuration and tests, with explicit approval required for operational changes.

## 2026-09-15: retire the final conflicting OpenCode commands

- Removed `dune-analyze` and `add-table-specs`: live links, in-tree `.pre-dune-sietch` links, owned private command files, manifest entries, and obsolete ignore rules. Upstream cached files and the independent `datashare-add-table` Pi skill remain untouched. The original private sources remain in Git at `5b8208f` and in `~/.agents-backup/20260915-165833-retire-opencode-commands/`.
- Full manifest verification now passes on the laptop, as does the Pi audit (33 skills, 10 agents). Verified all six retired paths absent and the retained skill present; unrelated resources were not changed.

## 2026-09-21: cross-harness past-session retrieval

- Created `skills/past-sessions` from scratch and registered only its Pi projection through `track.sh`. Canonical source: `~/configs/ai-agents/skills/past-sessions`; Pi entrypoint: `~/.pi/agent/skills/past-sessions/SKILL.md`. No upstream import or transcript fixtures. Bundle SHA256: `259ed0646895c86394bf18a692b6dc9fa92729874f6793433917b63056ffbca5` (ordered relative filenames plus NUL, file bytes plus NUL: `SKILL.md`, `scripts/sessions.py`, `scripts/test_sessions.py`).
- Added metadata-first Pi/Codex/Claude JSONL discovery, message-date filtering, bounded excerpts, opt-in tools/summaries, and evidence/replay guidance. No transcript cache, uploads, session mutations, or automatic note updates.
- Passed nine synthetic tests, Ruff, official skill validation, exact-once native Pi discovery, manifest verification, and ownership audit (34 skills). Live read-only checks exercised all three formats; a selected cross-harness search completed in about one second. Oversized records are skipped with warnings; redaction and raw-JSON candidate matching have documented limitations.
- 2026-09-22: promoted to a shared `skill` manifest entry (`82aaf4b`), so Claude Code and Codex load it too; the Pi-only projection above is superseded. Re-verified live search and `show` against all three harnesses.

## 2026-09-30: native Pi MCP cutover

- Migrated owned resources using installed Pi 0.99.1, not an upstream extension import. Before-state tag `before-pi-native-mcp` identifies public `2799842` and private `cf47797`; migration commits are public `a75bbde` and private `948236e`.
- Retired the 499-line bridge and its SDK dependency/lockfile. Registered native `mcp.json` and the Linear mutation approval extension through `track.sh` in an isolated HOME, then applied the manifest to main and lean. Preserved ordinary tools; native MCP activates codemode automatically.
- Kept exact default-hidden tool policies, disabled dev by default, froze Slack outside discovery under `skills-frozen/slack-mcp`, removed `trino-bench` and its prompt references, and removed the orphan `google-drive` manifest entry whose source was already absent.
- Archived bridge source/config, retired projections, and its incompatible OAuth store under `~/.agents-backup/20260930-182219-native-mcp/`; credential backup and replacement store retain mode `0600`. Native OAuth state is separate per profile, not tracked or copied into either repository.
- Passed four offline native MCP tests (pagination, structured/large codemode results, hidden tools/resources, nested mutation approval, and restricted subagent loadouts), configuration-tool suites, official validation of five skills/references, isolated full projection/audit, live manifest verification, and full ownership/schema/model audit (32 skills, 10 agents).
- Fresh SDK sessions using each live profile load 32 skills without Slack/Trino, activate codemode, expose exactly eight Grafana tools, and successfully execute a native read-only datasource call. No model requests or service-data mutations were made. Grafana advertises 21 tools; only the eight allowed names are callable.
- Remaining gap: Linear needs a fresh native OAuth grant in each profile; the main browser flow expired without approval. Restart existing Pi sessions, then use `/mcp login linear` in each. Slack remains disabled; its retained client ID/callback does not authorize unfreezing it.

## 2026-10-02: remove redundant Linear write approval

- Retired the local `mcp-write-approval.ts` extension introduced in `a75bbde`, its main/lean projections, and both manifest entries at the user's request. Native MCP and OAuth configuration remain unchanged.
- Updated the owned `linear-issues` and `linear-update` skills: an explicit requested write or approval of a draft authorizes posting without a second per-tool dialog. Preserve Triage defaults, target rereads, explicit authorization, and content approval for weekly updates.
- Passed four offline native MCP tests, including a synthetic nested write in print mode, rejection of an unexposed destructive tool, unchanged configuration allowlists, and restricted read-only subagent loadouts. Both skills pass official validation; full manifest verification and the Pi ownership audit pass.
- No real service mutation, credential access, config commits, or pushes were used to test this change. Existing sessions must run `/reload` or restart to unload the already registered handler.

## 2026-10-03: Pi 1.0 configuration and MCP verification

- Verified installed Pi 1.0.0, manifest projections, tracked main/lean settings and shared private MCP configuration, and the ownership/schema/model audit (32 skills, 10 agents). Audit warnings remain for independently managed `dune`, `find-skills`, and the pinned Claude Code provider package.
- Passed four offline MCP integration tests, seven audit unit tests, all three configuration-tool suites, and official validation of `grafana-metrics`, `linear-issues`, and `linear-update`. Both native resource loaders discover 32 unique skills, the same three prompts, and no skill/prompt/extension diagnostics. Active MCP skill identifiers match configured allowlists; no active bridge or frozen-workflow dependencies were found.
- Main `pi mcp list` exits 0; native read-only Grafana datasource and Linear current-user calls succeed. Pi-lean connects Grafana but exits 1 because Linear needs profile-specific sign-in: `PI_CODING_AGENT_DIR="$HOME/.pi/agent-lean" pi mcp login linear`. Eight Grafana and 18 Linear tools are callable in the current main session; resource tools remain unavailable, dev remains disabled, and Slack remains frozen. No live service writes were tested.
- Corrected the stale Linear approval sentence in `~/configs-private/README.md`. Settings and approval-removal changes remain saved locally but uncommitted; no commits, pushes, or remote reconciliation were authorized. Public Git state is six ahead/three behind cached `origin/master`; private HEAD matches cached `origin/main`. Remote refs were not refreshed.

## 2026-10-09: generic JVM memory investigation and private-resource cleanup

- Promoted `trino-heapdump` to public `skills/jvm-heapdump` through `track.sh`, with shared Pi/Claude projections. Source: private revision `2828e7389f2fda2eed2da0e4fa0f8b269961ac5e`; source SKILL.md SHA256 `d166730ebc37ab453c7be553e11c52b123fed22edd4fd6405c16859517894e46`. Retained the histogram comparator unchanged; added four regression tests. Public bundle SHA256 `0f6cc21a6a195ad38005ab15373814927a70ed7653aba5c8a7f014751775c18c` (sorted relative filenames plus NUL, file bytes plus NUL).
- Removed application/company-specific assumptions; covered local JVMs and containers, runtime-specific command checks, heap versus native-memory diagnosis, sensitive-artifact handling, and retained-object/GC-root analysis. Removed retired private work resources, archived OpenCode configuration, and their manifest/projection entries; preserved personal agents, reviews, and generalizable lessons. Git history and external machine-state stores were not purged.
- Passed official skill validation, four helper tests, manifest verification, ownership/schema/model audit, whitespace checks, and exact-once native discovery in both Pi profiles with no diagnostics. The changed MCP configuration test now uses a temporary generic fixture and passes without the retired private configuration. No live heap capture: `jcmd` is not installed on this machine.
- Full MCP suite: three tests pass; the read-only subagent callable-tool allowlist test fails on installed Pi 1.1.0. Reproduced the same failure using the unchanged committed test; no suppression or unrelated harness fix. Existing sessions need `/reload` or a restart. No commits or pushes.

## 2026-12-06: Loom skill suite (third-party)

Source: <https://github.com/loom-fun/loom-skills> cloned to `~/play/_ext/loom-skills`, revision
`13f419875401e32b2f3d8bf6be11627b49c005b7` (clean), `git ls-tree -r HEAD skills | sha256sum` = `22e78efdb9f8f6b2…`. MIT.

- Imported unchanged as 11 public shared skills: `loom`, `loom-setup`, `loom-benchmark`, `loom-demo-ui`,
  `loom-fleet`, `loom-kb`, `loom-migrate`, `loom-optimize`, `loom-port-image`, `loom-port-llm`, `loom-roofline`
  (950 files, ~16 MB). The suite is one unit: scripts reach siblings through `$(dirname "$0")/../../loom-*` and
  `${LOOM_SKILL_DIR}/../loom-*`, which resolve from both `~/.claude/skills` and the canonical source.
- No adaptation, so upstream syncs stay mechanical. Not imported: the repo's `fleet/`, `docs/`, `tests/`,
  `.github/devlab/` (card publishing's `make_info.py` looks for `fleet/` fit tables; publishing is not a goal).
- Reviewed: every `SKILL.md` frontmatter (official validator: all valid), the setup path in full
  (`loom-setup/scripts/{install_loom,ensure_sdk,memcheck,serve,stop}.sh`: PyPI or ROCm/hrx-system wheels with
  recorded sha256, loopback listen), and a tree-wide grep for sudo, pipe-to-shell, credential and token use.
  Not read line by line: the porting, kernel and benchmark tooling (~900 files).
- Risks to keep in mind: `loom-benchmark/scripts/vllm_server.sh` runs `sudo -n apt-get install -y`, which
  hopper's sudoers allows without a password; `loom-fleet`/`loom-migrate` card scripts publish to Hugging Face
  with `HF_TOKEN`. `memcheck.sh` assumes unified memory (Strix Halo, cap 60 % of RAM): on hopper (30 GB RAM,
  32 GB R9700 VRAM) it refuses the R9700 cards' 33.8 GB budget unless `LOOM_MEMORY_CAP_GIB` is raised.
- Checks: no name collisions; projections live in `~/.agents/skills` and `~/.claude/skills`; audit OK.
  `apply.sh --verify` still fails only on the pre-existing `~/.claude/settings.json` drift (a regular file
  since 2026-12-04), unrelated to this import.
