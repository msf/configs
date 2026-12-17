---
name: rust-development
description: Rust-specific software-factory lifecycle, coding practices, crate layout, error handling, Tier-1/Tier-2 linting and testing standards (clippy, disallowed-* denylists, rustfmt, cargo-deny, cargo-machete, nextest, Miri, sanitizers), and Makefile/CI contracts. Builds on the language-agnostic `coding` skill. Use when writing, reviewing, or discussing Rust code.
---

Load the `coding` skill first for language-agnostic principles (Safety > Performance > DX, simplicity, Power of 10, assertions, naming, errors, boundaries, tests). Everything below is Rust-specific.

## Mandatory software-factory lifecycle

Every Rust change follows this 5-stage gate. Do not skip stages or push unverified code.

1. **Stage 0 — Preflight & discovery (kill "Rust Russian roulette").**
   - Read repo instructions, `CONTRIBUTING.md`, `rust-toolchain.toml`, and `Cargo.toml` (features, targets, `[lints]`/`[workspace.lints]`).
   - Discover the crate's **actual CI gate** in strict order: (a) CI pipeline definition, (b) `Makefile`/`justfile` and check scripts, (c) `Cargo.toml` feature sets and target platforms.
   - Run `~/configs/ai-agents/skills/rust-development/scripts/config-gap.sh .` (read-only) to see which baseline lints, thresholds, and factory files are missing.
2. **Stage 1 — Build & style by construction.**
   - Plan commits before editing (≤500 changed lines per commit, each commit independently buildable and tested).
   - Apply `coding` + Rust rules below as you write: reserve bounded capacity at init, no blocking or stale preconditions across `.await`, explicit `cfg!(miri)` loop scaling if CI runs Miri.
3. **Stage 2 — Mandatory local verification gate (blocking before push).**
   - Run **after the final edit, format, or rebase**, on the **target OS**: on macOS, if the crate targets Linux or has `#[cfg(target_os = "linux")]` modules/tests, execute this gate on Linux via `linux-vm` (`dev` for userspace/io_uring; `vmlab` for kernel/KVM/block-device tests — confirm privileged tests actually ran and were not skipped).
   - Run **`union(exact CI commands, Tier-1 Mandatory Floor)`**:
     1. `cargo fmt --all -- --check`
     2. `cargo clippy --locked --workspace --all-targets -- -D warnings` across the crate's feature matrix: default features, `--all-features`, and `--no-default-features` / `--lib --bins` when the crate ships or gates features.
     3. Baseline lint check on changed crates when the repo lacks our baseline `[lints]` (see Linter & CI/CD adoption policy).
     4. `RUSTDOCFLAGS="-D warnings -D rustdoc::broken_intra_doc_links" cargo doc --locked --workspace --no-deps` (and `--all-features` when applicable).
     5. `cargo nextest run --locked` (or the repo's test runner) across relevant features **plus** `cargo test --locked --doc` (nextest skips doctests).
     6. `cargo deny check` (when `deny.toml` exists) and `cargo machete --with-metadata` (when installed).
     7. Any applicable Tier-2 checks (`cargo +nightly miri test` when touching `unsafe`, sanitizers on FFI/syscalls, size/symbol checks).
   - **Zero silently skipped gates:** if a required check cannot run locally (missing hardware, remote-only dep), stop and report the exact unverified gate explicitly before pushing; never claim checks passed.
4. **Stage 3 — Mandatory style audit & adversarial review (blocking before push).**
   - Audit complete modified functions (not just diff lines) against `coding` and this skill, especially rules the repo's `Cargo.toml` does not enforce yet.
   - Run `code-review` via a fresh-context, read-only adversarial reviewer (passing `coding/SKILL.md` and `rust-development/SKILL.md`) **by default before every code push/PR**, unless the user explicitly waives it.
   - Apply accepted fixes and **re-run Stage 2** on the exact final `HEAD`.
5. **Stage 4 — Commit & push (`send-pr` or repo PR skill).**
   - Push only after Stages 2 and 3 are green on the exact commit being pushed.

## Scope detection (always first)

Decide whether the crate is `binary`, `library`, or `workspace` before proposing changes.

- Binary: `src/main.rs`, or `src/bin/*.rs`; owns config, signal handling, and the only `process::exit`.
- Library: `src/lib.rs` with a public API; no `main`, no global state, errors are types not strings.
- Workspace: root `Cargo.toml` with `[workspace]`; lints live in `[workspace.lints]` and every member has `[lints] workspace = true`.

Then decide whether each crate is a `service` or a `library`:

- Service indicators: a `main.rs` composition root that serves requests or runs workers; `api/`, `service`, `store` and `model` modules; `migrations/`; `compose.yaml`. Apply the Layer contract and Service shape below.
- Library indicators: no runtime entrypoint; reusable domain types and pure logic. Apply the Library shape below.

Classify API audience separately from crate shape: reusable library versus application-internal code. Favor flexible reusable APIs without imposing generality on application code.

## Builds on persistent Linux workers

Use the worker's per-job scratch for `CARGO_TARGET_DIR` and test data. On a Mac with the `linux-vm` skill, use its build wrapper rather than invoking Cargo directly in the persistent guest. Keep build, test and artifact export in one job so they can reuse the same target tree. Copy out only the requested results before teardown. Do not run `cargo clean` against another job's target or remove a shared Cargo home to reclaim build space.

## Power of 10 in Rust

How the `coding` skill's adapted rules land in Rust. Each lintable rule is in the baseline below; the text here covers what clippy cannot see.

- **Control flow:** `?` then the happy path at nesting 0. `let ... else` and early `return` over nested `match`. `match` on enums is exhaustive with no `_ =>` that hides a new variant. Push `if`s up and `for`s down: keep branching and state mutation in parent functions, leaf helpers pure. `process::exit` only in `main`. `panic!`/`unwrap` is not control flow; invalid input returns `Err`.
- **Bounded loops:** `for x in iter` and `loop {}` that consumes a reader or token stream and breaks on end of input are bounded by their data; leave them alone. `loop {}` that waits (retry, poll, worker, accept) must exit on an attempts counter, `tokio::select!` on a cancellation token or shutdown signal, or a deadline, and the exit is visible in the first lines or a comment above the loop. Retries use a named `MAX_ATTEMPTS` and backoff with a ceiling. `thread::sleep`/`tokio::time::sleep` in a waiting loop without cancellation is a bug. `clippy::infinite_loop` only catches loops with no `break`/`return` at all; the rest is a review item.
- **Bounded allocation:** `Vec::with_capacity(n)` and `VecDeque::with_capacity(n)` at initialization when `n` is known (do not leave bounded queues/deques lazy so churn allocates). Channels are `bounded`/`mpsc::channel(cap)`, never `unbounded`. `take(limit)` on every reader fed by external input; `Body::limit`, max page sizes. Caches have a max size. No `Box::leak`/`mem::forget` outside a documented leaf. Zero or truncate unused tail bytes in reused buffers to prevent buffer bleeds.
- **Function size:** body ≤ 60 lines is the norm, 80 is the lint ceiling (tests exempt). Long `match` arms mean the arm body wants a function.
- **Assertions and input validation:** encode invariants in types first (`NonZeroU32`, validated newtypes, `TryFrom`) and validate untrusted inputs once at public constructors returning `Result<Self, Error>`. Keep runtime assertions for programmer-error invariants: `const { assert!(...); }` for compile-time constant/size invariants, split compound `assert!` calls, pair assertions across serialize/write and read/deserialize boundaries, and use `expect("<invariant>")` rather than `.unwrap()`. `.unwrap()` is banned in production code. Indexing is `.get()` or preceded by an `assert!` on the bound.
- **Smallest scope:** `pub(crate)` by default, `pub` only for the crate's API. No `static mut`; `OnceLock`/`LazyLock` only for config and metrics. Declare at first use, shadow only to refine the same value. Re-verify preconditions after any `.await` or lock drop that can invalidate them.
- **Check every return:** `#[must_use]` results are never dropped; `let _ = fallible()` needs a comment. `Result` in `Drop` is logged, not swallowed. Mark functions `#[must_use]` when ignoring the output makes the operation ineffective or loses critical information; mark custom lazy or result-like types when the obligation belongs to the type. Avoid redundant annotations on functions returning already-must-use types.
- **`unsafe` (rule 8/9 analog):** `unsafe_code = "forbid"` everywhere except the one leaf crate that needs it, where it becomes `deny` with `#[expect(unsafe_code, reason = "...")]` per block, one unsafe op per block, and a `// SAFETY:` comment. Document why safe alternatives cannot meet the requirement; performance claims need a reproducible benchmark against the safe implementation. Keep this necessity argument separate from the `SAFETY` proof of invariants. Expose a safe abstraction and test its boundary under Miri (or sanitizers for FFI/syscalls).
- **Integer casts & arithmetic (rule 9 analog):** use explicitly-sized types (`u32`/`u64`) for wire formats, persisted data, and domain math; reserve `usize` for indexing. Prefer `From`/`TryFrom` over `as`; use `checked_`/`saturating_` arithmetic and explicit `div_ceil` on untrusted or boundary math. Remember Rust enables overflow checks in debug/test builds and wraps silently in release unless `[profile.release]` sets `overflow-checks = true` (enable it when performance permits).

## Code writing rules

- Errors: one `enum Error` per crate or module boundary with `thiserror`; `anyhow` only in binaries and tests. Variants carry the context the caller needs, not a `String`.
- No `Box<dyn Error>` in library public APIs.
- Traits for seams that have two real implementations or a test double; otherwise concrete types.
- Prefer borrowing underlying data (`&str`, `&[T]`, `impl AsRef<Path>`), not its wrapper. Prefer unique ownership; use `Rc`/`Arc` for real sharing or when borrowing materially complicates the design. Keep slices, vectors, and pragmatic clones when they simplify application code; hot-path clones need a comment or profile.
- For reusable traversal APIs, consider `IntoIterator` inputs and iterator outputs to avoid intermediate collections. Account for lazy execution and failure timing; do not mechanically replace every `Vec`. Verify performance claims on representative workloads: allocations, allocated bytes, throughput/latency (including p99.9), and retained or peak memory.
- `async`: no blocking calls in async fns (`std::fs`, `std::thread::sleep`, `Mutex` held across `.await`). Spawned tasks have an owner, are tracked (`JoinSet`), and are cancelled and joined before shutdown cleanup. Cancellation alone does not prove completion.
- Constructors with more than 5 parameters take a config struct or a builder. `too_many_arguments` enforces the 5.
- Keep business rules in `service`, not in axum/tonic handlers.
- Keep storage details in `store` (sqlx, object-store, redis adapters). It is the only module that runs queries.
- Keep transport (`api/`) focused on routing, extraction, request-shape validation, and protocol error mapping.
- Use `model` for domain entities and value types shared by the layers.
- In `main.rs`, parse config, wire dependencies explicitly, and own graceful shutdown.

## Layer contract

```text
api -> service -> store  (one direction; model is used by all three)
```

- `api` never calls `store`. `service` never sees transport types (`StatusCode`, extractors, `Json`, tonic `Status`).
- `store` returns `model` types or its own error; it decides no business rule.
- Each layer has its own error enum and the layer above maps it: `StoreError -> ServiceError -> response`. Protocol error codes (HTTP status, OAuth `error`, gRPC code) exist only in `api`.
- **Middleware is transport.** Tower layers handle auth, limits, timeouts, tracing and request decoration. Business logic that needs external calls belongs in `service`; if a layer needs computed data, the service resolves it.
- `store` is a concrete type or free functions unless there is a second implementation or a test double (see the traits rule). No `Repository` trait for its own sake.
- A service operation that only forwards to `store` is fine: it names the operation and maps store errors to domain errors. A second pass-through layer is not.
- Request and response structs that exist only for the wire (`TokenRequest`, `{"grants": [...]}` envelopes) live in `api`, not `model`.

## Service shape (when applicable)

```text
src/
  main.rs            # CLI/config, wiring, signals, graceful shutdown
  lib.rs             # module map; exports routers and the service constructor for tests/main
  model.rs           # or model/: domain entities and value types
  service.rs         # or service/<domain>.rs: business operations
  store.rs           # or store/<backend>.rs: postgres/s3/redis adapters
  api/
    mod.rs           # shared transport helpers (body limits, health)
    <surface>.rs     # one file per listener or audience (public, internal, grpc)
migrations/
tests/               # behavior tests at the router or service boundary
compose.yaml
Makefile
```

In a workspace, domain logic used by more than one binary goes in its own library crate (`crates/<domain>`) with the Library shape.

## Library shape (when applicable)

```text
src/
  lib.rs             # module map and re-exports only; no logic
  model/             # entities and value types, one file per concept
  <operation>.rs     # pure logic over the model (policy, planning, encoding)
```

No I/O, no storage, no transport in a library that holds domain logic; the services that use it own those.

## Static analysis & linting standard

### Tier 1 — Mandatory default (every crate we build or own)

- **Toolchain pin:** `rust-toolchain.toml` pins the exact Rust channel plus `components = ["rustfmt", "clippy"]` so local and CI lints never drift.
- **Formatting (`rustfmt`):** use official `rustfmt` with stable options from [references/rustfmt-baseline.toml](references/rustfmt-baseline.toml) (`style_edition = "2024"`, `newline_style = "Unix"`, `use_field_init_shorthand = true`, `use_try_shorthand = true`; defaults already enforce 4 spaces and 100 columns). Do not require nightly-only `rustfmt` options (`imports_granularity`, `group_imports`, `wrap_comments`) by default — they break plain `cargo fmt` on pinned stable toolchains.
- **Compiler + Clippy (`Cargo.toml` `[lints]`/`[workspace.lints]` + `clippy.toml`):**
  - Apply [references/cargo-lints.toml](references/cargo-lints.toml) and [references/clippy-baseline.toml](references/clippy-baseline.toml).
  - Non-negotiable: `unsafe_code = "forbid"` (except one documented leaf crate at `deny`); `unwrap_used`, `panic`, `indexing_slicing`, `missing_asserts_for_indexing`, `infinite_loop`, `exit`, `too_many_lines` (80), `cognitive_complexity` (15), `excessive_nesting` (3), `too_many_arguments` (5), `unwrap_in_result`, `let_underscore_must_use`, `unused_result_ok`, `mem_forget`, `cast_possible_truncation`, `undocumented_unsafe_blocks`, `multiple_unsafe_ops_per_block` at `deny`.
  - **Denylists (Oxide pattern):** use `disallowed-methods`, `disallowed-types`, and `disallowed-macros` in `clippy.toml` (automatically enforced by `clippy::all = "deny"`) with a `reason` naming the safe replacement API (e.g., `Box::leak`, blocking `std::thread::sleep` in async crates, `SystemTime::now` in deterministic crates). Clippy is type- and trait-resolved; prefer it over external syntactic scanners like Semgrep for Rust API denylists.
  - **Stale-proof exceptions:** `allow_attributes = "deny"` and `allow_attributes_without_reason = "deny"` force `#[expect(clippy::rule, reason = "...")]`, which fails compilation when the exception becomes stale. Tests get `unwrap`/`expect`/`panic`/indexing via `allow-*-in-tests = true`, not `#[allow]`.
  - **Invocation discipline:** always pass `--locked` and `-D warnings`, and check the crate's feature matrix (default features, `--all-features`, and `--no-default-features` / `--lib --bins` when release or test features alter code paths).
- **Rustdoc:** `RUSTDOCFLAGS="-D warnings -D rustdoc::broken_intra_doc_links" cargo doc --locked --workspace --no-deps` (default and `--all-features`).
- **Supply chain & dependency hygiene:**
  - `cargo-deny` (`deny.toml`) as the single gate for RustSec advisories, licenses, banned/duplicate crates, and sources (supersedes `cargo-audit` alone; keep `cargo-audit` only where a repo uses it without `deny.toml`).
  - `cargo-machete` (`cargo machete --with-metadata`) to catch unused dependencies without nightly compilation.
  - Add a `cargo tree --locked` isolation check in `make lint` whenever a binary must not pull dev/heavy/forbidden transitive crates.

### Tier 2 — Conditional mandatory (triggered by crate traits)

- **Any `unsafe` code:** `cargo +nightly miri test` (Miri is Rust's strict Valgrind + UBSan + leak + data-race checker for pure-Rust `unsafe`; scale randomized loops with `cfg!(miri)` so CI stays bounded).
- **FFI, C deps, syscalls, or `io_uring` that Miri cannot execute:** run Linux nightly LLVM sanitizers (`RUSTFLAGS="-Z sanitizer=address"` for ASan+LSan, `sanitizer=leak`, or `sanitizer=thread` for TSan) on Linux (`linux-vm`).
- **Public/shared library crates:** `cargo-semver-checks` to catch unintentional breaking API changes.
- **>2 optional feature flags:** `cargo hack check --feature-powerset --no-dev-deps` instead of brittle hand-maintained feature matrices.

### Explicitly not mandated by default

- `dylint` (custom toolchain maintenance; Clippy covers our P10 baseline), `cargo-udeps` (nightly + slow; `cargo-machete` wins), `cargo-tarpaulin` (superseded by `cargo-llvm-cov`), blanket `clippy::nursery` (churns across rustc upgrades), `semgrep` for Rust API denylists (Clippy `disallowed-*` is type-resolved).

## Linter & CI/CD adoption policy (check before writing code)

First action in any Rust repo: run the gap report (read-only):

```zsh
~/configs/ai-agents/skills/rust-development/scripts/config-gap.sh .
```

Exit `2` means no `[lints]` table; exit `1` lists missing/weaker lints, threshold gaps, missing factory files (`rust-toolchain.toml`, `clippy.toml`, `rustfmt.toml`, `deny.toml`, `.config/nextest.toml`, `Makefile`), and under-used `Makefile` targets. Never bundle lint/CI-hardening changes with feature work; put them in their own commit or PR.

**Owned crate, config present (or weak CI/CD discipline).** Run the crate's own CI/Makefile gate plus our Stage 2 floor on your change; hold new code to the P10 and `coding` rules even when the crate does not enable them yet. Check whether an **incremental CI/CD hygiene improvement** is easy and high-leverage — for example, adding missing `test`/`check` targets to an under-used `Makefile`, adding `rustfmt.toml`/`.config/nextest.toml`/`deny.toml`, or ratcheting missing baseline lints starting at `warn` — and propose that as a separate, small hygiene PR.

**Owned crate, no config.** Adopt the baseline (`references/cargo-lints.toml`, `clippy-baseline.toml`, `rustfmt-baseline.toml`, `nextest-baseline.toml`, `Makefile.template`). Ratchet: start P10 restriction lints at `warn`, fail CI on warnings in changed files (`cargo clippy --message-format=json` filtered against `git diff --name-only origin/main`), and promote each lint to `deny` once its count hits zero. `lint-all` reports the remaining backlog. Never raise thresholds merely to get green.

**Not owned (upstream, fork, contribution, vendored).** Do not add or edit `[lints]`, `clippy.toml`, `Makefile`, or CI. Follow the project's own checks; if they lack strict lints, run the baseline flags against your diff only:

```zsh
cargo clippy --all-targets -- $(~/configs/ai-agents/skills/rust-development/scripts/config-gap.sh --clippy-flags)
```

Fix findings inside your diff, leave untouched code alone, and do not add `#[expect]` attributes for lints the project does not enable. If the project's style contradicts a P10 rule, match the project; this skill governs code we own.

**Generated code** (`build.rs` output, `prost`/`tonic`, `bindgen`) is excluded by `#![allow(clippy::all)]` via generator configuration, not hand edits.

## Testing & verification standard

### Tier 1 — Mandatory default

- **Test runner:** `cargo-nextest` (`cargo nextest run --locked --profile ci`) configured with [references/nextest-baseline.toml](references/nextest-baseline.toml): process-per-test isolation, hard per-test `slow-timeout` termination (catches deadlocks fast), `retries = 0` (a flake is a bug to reproduce, never to retry away), and `fail-fast = false`.
- **Mandatory doctest companion:** always run `cargo test --locked --doc` alongside `nextest`, because `nextest` skips doctests.
- **Fail-closed external/privileged deps:** when tests depend on Postgres, BPF, KVM, or root, gate CI on an explicit `*_REQUIRED=1` env var so missing prerequisites fail loudly instead of silently skipping.
- **Coverage by construction:**
  - Unit tests in the same file under `#[cfg(test)]`; integration/behavior tests in `tests/` at the public or router/service boundary.
  - Positive space, negative space, and boundary transitions: every constructor or public fn with precondition checks gets one test per rejected input class; explicitly test non-fatal error-handling paths.
  - Bounded queues, caches, and buffers get a capacity-under-churn test proving no lazy growth past the reserved limit.
  - Async task cancellation and completion before cleanup; iterator APIs need partial-consumption and failure-timing tests.
  - Deterministic, seed-printing, sleep-free tests; add a brief goal/methodology comment at the top of non-trivial integration/chaos tests.
  - Don't unit-test metrics emission; test the logic that decides a label or value.
  - Check important `#[must_use]` APIs with a consumer fixture so discarding the result fails under `unused_must_use` without the library's lint baseline.

### Tier 2 — Conditional mandatory (by domain)

- **`unsafe` / FFI / syscalls:** Miri (`cargo +nightly miri test`, catches UB + heap leaks including `Rc`/`Arc` cycles; scale with `cfg!(miri)`) and Linux nightly ASan/LSan/TSan where Miri cannot execute OS/C calls.
- **Zero-alloc or leak-critical paths:** `dhat-rs` in tests to assert exact `curr_bytes == 0` (zero leaks) or `total_blocks <= N` (zero hot-path churn allocation).
- **Parsers, codecs, wire formats, indexes, state machines:** property tests (`proptest` or repo equivalent) and `cargo-fuzz` targets with checked-in regression corpus cases run under normal tests.
- **Custom concurrency / distributed protocols:** `loom` for custom atomics/lock-free primitives; model checking (`stateright`) and seeded deterministic simulation / fault injection (crash, partial-write, timeout, corruption) for distributed or storage state machines.
- **Performance / hot paths:** `criterion` (or `divan`) via `make bench`, separated from `make test`, reporting **p99.9** latency alongside throughput and allocations.
- **On-demand quality audits (not per-commit gates):** `cargo-llvm-cov --nextest` (verify error-path coverage) and `cargo-mutants` (verify tests actually catch injected bugs in critical state machines).

## Canonical `Makefile` DX contract

Every Rust crate/workspace we build or own provides a `Makefile` derived from [references/Makefile.template](references/Makefile.template) so humans, agents, and CI invoke the exact same targets:

- `setup`: verify pinned toolchain (`rustup show`), `rustfmt`/`clippy`, and required subcommands (`cargo-nextest`, `cargo-deny`, `cargo-machete`).
- `fmt` / `fmt-fix`: `cargo fmt --all -- --check` / `cargo fmt --all`.
- `lint`: `fmt` + feature-matrix `cargo clippy --locked ... -D warnings` + strict `cargo doc` + `cargo deny check` (when `deny.toml` exists) + `cargo machete` + any crate-specific `cargo tree` isolation checks.
- `test`: `cargo nextest run --locked --workspace --all-features --profile ci` + `cargo test --locked --workspace --doc --all-features`.
- `miri`: `cargo +nightly miri test --locked --workspace --lib` (for crates with `unsafe`).
- **`check` (aliased `ci`):** `lint` + `test` — the **single canonical local and CI PR gate**.
- `bench`: `cargo bench --locked --workspace`, separated from `test`.
- `setup-containers` / `teardown-containers`: compose-backed external dependencies when the crate has them.
