---
name: coding
description: Load before writing, modifying, or reviewing code in any language, including bug fixes reached through debugging or investigation. Covers change sequencing, simplicity, control flow and size limits (NASA Power of 10), assertions, bounds, naming, types, error handling, boundaries, static analysis, and tests. Use alongside applicable language skills.
---

## Design goals & Simplicity

Design goals, in order: **Safety, Performance, Developer Experience.** Style serves these goals; readability is table stakes, not the finish line.

The burden of proof is on complexity, not simplicity.

- Simplicity is the hardest revision, not the first attempt. Spend design energy upfront — an hour of design saves weeks in production.
- Start with the simplest correct version. Correctness is non-negotiable; add complexity only when a concrete signal demands it.
- Fix structural showstoppers when you find them while the steel is hot. Do not knowingly ship quadratic blowups, unbounded copies, or latent tail-latency hazards as follow-up debt.
- YAGNI: build what's needed now, not what might be needed later. "We might need X" is debt. "We're hitting X" is justification.
- Data structures are central. Get those right and the code writes itself. Write stupid code that uses the right data structures.
- Collapse abstractions once optional behavior becomes mandatory. Remove stale flags and split interfaces when they no longer model a real choice.
- Every layer must earn its keep. Needless layering adds indirection without value — e.g. 1-2 line functions that just delegate to another function with a hardcoded argument. Expose the parameter and delete the wrappers.

## Performance (design-time sketches)

The 1000x performance wins happen at design time, before you can profile.

- Sketch back-of-the-envelope budgets upfront across the four resources (**network, disk, memory, CPU**) and two axes (**bandwidth, latency**).
- Optimize for the slowest resource first (network, disk, memory, CPU), weighted by access frequency.
- Separate control plane from data plane. Batch accesses to amortize overhead and give the CPU predictable, contiguous chunks of work.
- After design, never micro-optimize without measuring first. Even then, fix only what dominates, and report p99.9 latency alongside throughput/allocations.

## Change sequencing

Commits are the small, incremental review units; PRs group them into a logically complete outcome. Plan that sequence before implementation, not at submission time. PRs have no line-count limit: do not create a stack merely to satisfy a size target.

- Target at most 500 changed lines per commit, counting additions plus deletions against its parent. Each commit has one clear purpose, includes tests for the behavior it changes, and leaves the code buildable and its tests passing. Split by responsibility, not arbitrary file or line boundaries; put prerequisites before dependents.
- Dependency or lock graph updates, generated stubs, large test fixtures or matrices, and deletion-heavy changes may exceed the commit target. Ordinary test code still counts. Keep non-exempt changes at or below 500 lines and isolate mechanical bulk when practical. If a hand-written change cannot be split safely, explain why and get the user's agreement to a larger commit rather than separating behavior from its tests.
- Separate infrastructure, migrations, and proto or API definitions from application implementation when each can stand on its own. Do not force layer boundaries that leave a commit broken. Use the ordered commits to explain how the complete change fits together.
- Group related commits into one coherent PR with a clear purpose and verification story; keep unrelated outcomes separate. Split into multiple PRs only for a meaningful review, dependency, or rollout boundary, not size. Each PR must be safe to merge in sequence and state any dependency on an earlier PR.

## Commit messages

- Use a specific, imperative subject stating the change; follow the repository's subject convention.
- Add a concise body explaining why the change is needed and how it addresses the problem. Include non-obvious constraints, trade-offs, or important settings only when they help understand this commit. A trivial change may need only the subject.
- Apply the same clarity and rationale as a PR description, but keep the message shorter and scoped to its own diff. Never include a "Suggested review order" or "Review order" section, a file-by-file tour, or the entire PR description.

## Power of 10 (adapted)

Holzmann's [Power of 10](https://en.wikipedia.org/wiki/The_Power_of_10:_Rules_for_Developing_Safety-Critical_Code) rules target C flight software. We keep the spirit: code a reviewer and a tool can both verify. The language skills (`go-development`, `rust-development`) map the lintable parts to tools; loop progress, resource bounds, and boundary ownership still require review.

1. **Simple control flow.** Early return, one level of `else` at most, no clever flag-juggling. Nesting depth ≤ 3. No `goto`-equivalents (`os.Exit`/`process::exit` outside `main`, panics as control flow). Recursion only over data with a bounded depth, and the bound is checked explicitly. **Push `if`s up and `for`s down:** centralize branching and state mutation in the parent function, and keep leaf helpers pure and non-branchy. Split compound boolean conditions into explicit `if`/`else` branches so positive and negative cases are both visible. Pace external events (batch and bound work per tick/period) instead of reacting unboundedly to every external trigger.
2. **Every loop has a bound, and a reader can name it.** Two kinds of loop. Loops over finite data (a slice, a map, a finite token stream, a finite reader until EOF) are bounded by the data: every iteration consumes input, and that is the bound. They need nothing extra; do not add a counter to a lexer to satisfy this rule. EOF alone does not bound an external stream; apply size limits and cancellation or deadlines. Loops that wait on the world (retry, poll, accept, worker) are not bounded by data and must exit on an attempts cap, a deadline, or cancellation. That exit is stated in the loop header, the first lines, or a one-line comment above the loop, so a reviewer finds it without reading the body. Retry loops carry a named max-attempts constant; "retry forever" is legal only if cancellation still ends the loop.
3. **Bound allocation.** Preallocate when the size is known; on bounded or hot structures, reserve the configured capacity at initialization so churn does not lazily allocate. Every queue, channel, buffer, cache, and request body has an explicit capacity or size limit. Never let external input decide how much memory you allocate without a cap. Guard against **buffer bleeds** (partially utilized buffers or unzeroed padding leaking data or breaking determinism).
4. **Functions fit on one sheet of paper.** Target ≤ 60 lines of formatted body; the lint ceiling is 80. Above that, split by responsibility, not by line count. Favor an **inverse-hourglass shape** (few parameters, simple return type, meaty logic inside) and minimize return-type dimensionality (`void` > `bool` > `T` > `Option<T>` > `Result<T, E>`), because extra return branches propagate virally up the call chain.
5. **Assert invariants; encode in types first.** Validate untrusted inputs once at the owning boundary and return an error; do not repeat validation or add nil checks for states callers cannot produce. Prefer encoding invariants in types (parse, don't validate) so runtime assertions disappear; assertion count is not a quality target. For invariants that remain at runtime:
   - **Assertions vs operating errors:** assertions catch *programmer errors* (crash/abort, downgrading catastrophic correctness bugs into liveness bugs); operating errors are *expected* and must be handled via error returns. Never blur the two.
   - **Positive and negative space:** assert both the states you expect and the states you forbid; bugs live on the valid/invalid boundary.
   - **Pair assertions** across independent code paths or boundaries (e.g., before writing/serializing and immediately after reading/deserializing; producer and consumer).
   - **Split compound assertions** (`assert(a); assert(b);` over `assert(a && b);`) for sharper failure diagnostics; use a single-line `if` for implications (`if a { assert(b); }`).
   - **Compile-time assertions:** assert constant relationships, type sizes, and structural invariants before execution.
   - **State invariants positively:** prefer `if index < count { // holds } else { // violated }` over negated forms like `if index >= count`.
   - Assertions must be side-effect free and carry a message naming the invariant.
6. **Smallest scope.** Declare at first use, minimal visibility (`unexported`, `pub(crate)`), no package/global mutable state, no `init`-time side effects. Do not duplicate or alias variables unnecessarily. Compute and check values close to where they are used to prevent **POCPOU** (place-of-check to place-of-use), and verify preconditions cannot be invalidated across suspension points (e.g., `.await` or lock release).
7. **Check every return value.** Unchecked errors and unused results are lint failures, not style. Discarding one requires a comment saying why (see Error Handling).
8. **Pedantic compiler and enforced analyzers.** Require zero findings under the adopted CI gate and no new violations of the agreed stricter rules. Report existing debt separately; each suppression names the rule and the reason. See Static analysis.

Rules 8 (preprocessor) and 9 (pointers) from the original map to language specifics: `unsafe` hygiene in Rust, reflection/`unsafe`/`interface{}` hygiene in Go.

## Naming, Types & Off-by-One

- Self-documenting: get the nouns and verbs right for types, fields, variables, and functions. Prefer nouns over adjectives or participles (`pipeline` over `preparing`) so identifiers compose cleanly (`pipeline_max`) and work directly in prose.
- Types encode meaning (use `Duration`, not `string`; use enums, not magic strings). Use explicitly-sized integers (`u32`, `u64`) for wire formats, persisted data, and domain math; reserve architecture-dependent `usize`/`int` for indexing.
- Use plain domain language that states user intent instead of mechanism shorthand. Do not overload the same domain name with multiple context-dependent meanings.
- Field names and type names must agree. If a field holds a `PaymentMode`, don't call it `PricingMode`.
- Put units and qualifiers last in descending significance (`latency_ms_max`, `latency_ms_min` rather than `max_latency_ms`) so related variables group and align.
- Choose equal-length paired names when possible (`source`/`target` instead of `src`/`dest`) so derived names (`source_offset`/`target_offset`) align visually.
- Do not abbreviate identifiers (outside primitive loop/math indices). Use long-form flags in scripts (`--force`, not `-f`); single-letter flags are for interactive use.
- Prefix single-caller helpers and callbacks with the caller's name (`read_sector` -> `read_sector_callback`), and place callbacks last in parameter lists to mirror execution order.
- Order files top-down (important entrypoints and primary types near the top; in structs: fields, then nested types, then methods; sort alphabetically when order is arbitrary). Keep lines within 100 columns where the language formatter agrees so two files fit side by side.
- **Off-by-one discipline:** treat 0-based `index`, 1-based `count`, and `size` (`count * unit`) as distinct concepts with explicit conversions. State integer division and rounding intent explicitly (`div_ceil`, `div_floor`, exact division).
- **Explicit options:** pass non-trivial library options explicitly at the call site rather than relying on defaults whose change would silently alter correctness or performance.

## Constants

- Domain constants (pricing rates, conversion factors, protocol limits, sentinel IDs) require a source comment explaining where the number comes from.
- If a constant is derived from another system's config, derive it programmatically rather than duplicating the value. Independent hardcoding of the same constraint in two places will drift.
- Bounds (rule 2 and 3 above) are named constants next to the thing they bound, with the reason for the number.

## Comments

- Implementation comments explain *why* (non-obvious rationale, constraints, invariants), never what the code already says.
- Non-trailing comments are complete sentences (capital letter, full stop or colon). End-of-line comments may be short phrases.
- API documentation states caller-visible contracts: behavior, ownership and cleanup, mutation and aliasing, concurrency and cancellation, significant errors, panics, and safety obligations where relevant. Add executable examples for non-obvious usage.
- Non-trivial tests (integration, property, chaos, simulation) start with a brief header comment explaining the goal and methodology ("say how").
- Delete tautologies, not contracts.

## Error Handling

Recover where the layer can meaningfully do so. Otherwise choose deliberately:

1. **Propagate**: return unchanged when no useful context is available; otherwise add non-redundant context. Preserve error identity when callers may inspect it; translate implementation errors at boundaries. Do not log and return the same failure by default.
2. **Log and continue**: the operation is best-effort and the caller explicitly tolerates failure. Log the error with enough context to diagnose, and document why continuing is safe.
3. **Impossible**: the error condition cannot occur given the program's invariants. This is an assertion (rule 5): panic/abort with a message naming the violated invariant, and comment why it holds.

**Never silently discard.** `_ = SomeFunc()` with no comment is a bug. If the error truly doesn't matter, write why.

Invalid input at a boundary is category 1 with a typed/sentinel invalid-argument error, never a panic.

## Boundaries

- Clearly understand what concerns each module/package/layer should care about. Then check whether code stays within those boundaries or leaks concerns across them.
- Separate concerns unless coupling is justified: transport, business logic, storage, telemetry, and configuration are independent.
- Keep guarantees at the boundary. If an interface promises a strong type or invariant, enforce it there instead of normalizing ad hoc in business logic.
- Stay within the project's established language, tooling, and package conventions.
- Distinguish product semantics from mechanism before encoding logic: anchor to the intended system boundary, preserve intentional duplication until the upstream source actually exists, and fail or flag unsupported multiplicity instead of silently picking a row.
- Before deleting or relocating shared code, grep for all implementors of the affected interface and verify each one handles the removed responsibility — not just the case that motivated the change.

## Static analysis

1. **Inspect the effective gate.** Read the repo instructions, pinned compiler/analyzer versions, rule settings, thresholds, exclusions, and the Makefile/CI invocation. Use the language skill's baseline to identify gaps, not as an unexplained replacement config. A gap script is a shortlist: listed rules may be disabled, weakened, or excluded, and defaults vary by version. Distinguish repo policy, proposed rules, and executed checks.
2. **Check changed behavior, not only changed lines.** Run the repo's checks with their prerequisites, then the agreed stricter checks against the actual PR base. A diff-line ratchet can hide function-length or complexity findings reported on an unchanged signature. Inspect complete modified functions and compare structural findings with the base; do not claim a clean diff proves no new structural debt. Keep length, nesting, argument count, and cognitive/cyclomatic complexity as separate signals. Split by responsibility, not to game a limit or hide state in a catch-all struct.
3. **Propose rules from evidence.** For a gap that matters to the change, name the rule, representative code, concrete risk or readability cost, measured findings, and false positives. Treat baseline thresholds as proposed starting values until the repo adopts them; correctness defects are not optional because a linter misses them. Preserve repo-specific contracts for errors, logging, initialization, and enums. Suppress only the specific rule with a reason; reject blanket suppressions and remove stale ones. Keep config/Makefile/CI hardening separate from feature work, and do not modify those controls without authorization.
4. **Make adoption verifiable.** Keep established checks enforced; ratchet newly adopted rules while reporting existing debt separately. Provide a PR gate and a full-backlog target (such as `lint` and `lint-all`) using compatible pinned tools and explicit base/history setup. Disable finding caps and line deduplication when measuring debt, and distinguish production, tests, and generated/vendor code. Prove the gate catches a planted violation, including a structural finding outside changed lines. An informational backlog must still expose tool, config, and type-check failures. Never relax an adopted threshold or disable a rule merely to get green.

A repo we own without an enforced linter needs a separate adoption proposal. Lint passing is evidence of the checks that ran, not proof of correctness, readable design, bounded resource use, or a complete quality score.

## Dependencies & Tooling

- Every dependency carries supply-chain, safety, build-time, and maintenance cost. Justify new dependencies, disable unused default features, and prune unused dependencies.
- Keep a small, standardized toolbox per language rather than bespoke one-off scripts. Prefer a typed language over complex shell scripts when portability and maintainability matter.

## Tests

- Keep behavior close to tests; avoid speculative abstractions.
- Test the **positive space, negative space, and valid↔invalid boundary transitions**. Precondition checks (rule 5) get a test per rejected input class, not per arbitrary value.
- **Explicitly test non-fatal error-handling paths** (timeouts, partial writes, corruption, retries, rejections) — most catastrophic failures in distributed systems come from untested error handling.
- When adding a conditional code path to an existing function (feature flag, new request type, optional dependency), add at least one test exercising that path through the function's entry point. Helper-only tests don't prove the integration works.
- Bounded queues, caches, and buffers get a capacity-under-churn test proving they stay within their reserved limit.
- Prefer deterministic, seed-printing, sleep-free tests so every failure replays cleanly.
- Mock only unstable/expensive dependencies or failure-path seams. Check surrounding test files for the repo's mocking conventions before introducing new patterns.
