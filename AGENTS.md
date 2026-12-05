# Development guidelines

This is the operational manual for contributors.

## Linting and formatting

The project maintains strict code quality and consistency through automated enforcement. Our CI pipeline will reject any contributions that do not meet these formatting and linting requirements. We use standard Rust tooling with custom configurations:

- **Formatting:** [rustfmt](https://github.com/rust-lang/rustfmt/blob/main/Configurations.md) (configured via `rustfmt.toml`).
- **Linting:** [clippy](https://github.com/rust-lang/rust-clippy) (configured via `clippy.toml`).

The workspace builds on its minimum supported Rust, pinned in [rust-toolchain.toml](rust-toolchain.toml). A nightly toolchain, pinned by date in `.github/nightly-version`, is used for formatting and coverage only. That file is the only place the date is written; the commands below read it through `$NIGHTLY`, so set it once per shell, from the repository root, and install the toolchain:

```sh
export NIGHTLY="$(cat .github/nightly-version)"
rustup toolchain install "$NIGHTLY" --profile minimal -c rustfmt,llvm-tools
```

The pin is bumped only by the weekly bump pull request from `.github/workflows/nightly-bump.yml`. Its checks start once it is closed and reopened, or pushed to. A bump whose gates fail opens as a draft and is fixed forward on its branch, `ci/nightly-bump`; while it holds a commit a person wrote or amended, the weekly run stops instead of replacing it.

Before considering implementation complete, run every gate exactly as CI does (`.github/workflows/ci.yml`), with `RUSTFLAGS="-D warnings"` exported as CI sets it for every job:

- **Format:** `cargo +"$NIGHTLY" fmt --all --check` (drop `--check` to format)
- **Lint:** `cargo clippy --workspace --all-targets --all-features -- -D warnings`, and again with `--no-default-features` in place of `--all-features`, since some code is compiled only without the default features. Lints are configured once, in `[workspace.lints]` in the root `Cargo.toml`, and every crate inherits them with `[lints] workspace = true`, never loosening them.
- **Test (MSRV):** `cargo test --workspace --all-features`, and again with `--no-default-features`
- **Coverage:** see [Coverage](#coverage) below
- **Docs:** `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features --document-private-items`
- **Licences and advisories:** `cargo deny check`
- **Unused dependencies:** `cargo machete`
- **CI files:** `actionlint`, `shellcheck .github/scripts/*.sh` and `zizmor .`

## Quality and testing

Processing errors are unacceptable given the sensitive nature of our data. We treat robust, well-tested code as a non-negotiable requirement: **100% line coverage, 100% region coverage, and at least 95% branch coverage** of production code, enforced in CI.

- **Philosophy:** Prioritise exhaustive edge-case handling over ‘happy path’ validation; logic must hold even under hostility.
- **Verification:** Run the coverage gate below before merging.

### Coverage

Coverage runs on the pinned nightly (`$NIGHTLY`, see above), merging an `--all-features` run with a `--no-default-features` run of each package, so code compiled only without a feature is measured too:

```sh
IGNORE='(^|/)tests/'
cargo +"$NIGHTLY" llvm-cov clean --workspace
cargo +"$NIGHTLY" llvm-cov --branch --no-report --workspace --all-features
cargo +"$NIGHTLY" llvm-cov --branch --no-report --package <each package> --no-default-features
cargo +"$NIGHTLY" llvm-cov report --branch --ignore-filename-regex "$IGNORE" --json --summary-only \
  | .github/scripts/coverage-gate.sh
```

How the gate decides is documented in [coverage-gate.sh](.github/scripts/coverage-gate.sh). To find what is uncovered, use `cargo +"$NIGHTLY" llvm-cov report --branch --text --show-instantiations --ignore-filename-regex "$IGNORE"`.

Region totals score each function by its **best single instantiation in a single test binary**; they do not merge instantiations the way line totals do. Write code so that 100% is reachable:

- **Thin generics.** Generic functions stay short and branch-free; logic lives in non-generic helpers that every instantiation shares.
- **No unreachable paths.** A lookup that cannot fail uses combinators (`.get(i).copied()`, `filter_map`, `get_mut(i).into_iter().for_each(..)`), never `?`, `let … else`, an `if let` without `else`, or `None => {}`, each of which leaves a region that can never run.
- **No exclusions.** Nothing is marked `coverage(off)`. Code that cannot run is restructured until it can, or removed.
- **Test code counts.** Inline unit-test modules are measured with the code they test, so test helpers must be fully covered too, and deterministically: a proptest strategy must reach every arm of the reference model it feeds on every run, not by luck.
- **Doctests do not count.** Code covered only by a doctest also needs a unit or integration test.
- **Procedural macros:** unit tests call the expansion directly, and compiling the tests that use the macro covers the entry point. Keep each entry point a one-line call into the expansion.

### Test placement

- **Unit tests** live in the same file as the code they test, in a `mod tests { … }` at the end of the file, marked `#[cfg(test)]`.
- **Test groups.** Inside `mod tests`, tests are grouped by the item they exercise, in the order the items appear in the module. Each group opens with a marker comment naming the item, padded with `-` to column 80, such as `// --- validate_name ---…`. A group's own helpers (strategies, expected-value functions) sit at the top of the group; helpers shared by several groups sit before the first marker.
- **Shared fixtures.** Fixtures used by several modules' unit tests live in `src/testing.rs`, declared `#[cfg(test)] mod testing;`; like all test code they must be fully covered by the tests that use them.
- **Integration tests** are one binary per file in `tests/`. Shared helpers live in `tests/support/common.rs`, pulled in with `mod support { pub mod common; }`; items not every binary uses carry `#[allow(dead_code)]`. Every run path of a generic function is covered in `tests/probe.rs`. Helpers return `Result` instead of unwrapping or indexing.

### Property-based testing

We use `proptest` extensively. Prefer property-based tests (PBT) over example-based tests whenever the input space is large, edge cases are critical, or state invariants must hold. When writing or modifying code, adhere to the following strategies:

- **Roundtrip (isomorphism):** For any serialisation or transformation: `decode(encode(data))==data`.
- **Invariants (sanity):** Regardless of input, certain rules must never be broken (e.g. ‘Total balance never negative’ or ‘Output always sanitized’).
- **Commutativity and idempotency:**
    - **Commutative:** Result of `Merge(A,B)` must equal `Merge(B,A)`.
    - **Idempotent:** `Process(data)` must equal `Process(Process(data))`.
- **No-panic fuzzing:** Pure "negative testing" to ensure untrusted or malformed input returns Err, never a crash.
- **Algorithmic parity:** Compare a high-performance/complex implementation against a ‘naive’ but obviously correct reference. Results must match exactly.
- **Boundary enforcement:** Generate inputs specifically at the edges of constraints (i.e. `MAX_INT`, empty strings, max-depth recursion) to verify graceful handling.

### Writing property tests

Property tests use [`test-strategy`](https://github.com/frozenlib/test-strategy) on top of `proptest`, not the `proptest!` macro, so test bodies stay visible to rustfmt and the IDE:

- **Tests:** `#[proptest]` on a plain `fn`, with strategies on the parameters (`#[strategy(..)]`, `#[filter(..)]`). Configure with `#[proptest(cases = 512)]`; async tests use `#[proptest(async = "tokio")]` instead of building a runtime by hand (it creates a multi-thread runtime per case).
- **Structured inputs:** `#[derive(Arbitrary)]` on a documented struct, where one field can depend on another (`#[strategy(f(#other))]`), instead of `prop_flat_map` and tuple plumbing. Every field must be read somewhere, or `dead_code` fires.
- **Imports:** `use proptest::prelude::*;` plus `use test_strategy::{Arbitrary, proptest};` (the explicit import shadows the prelude's `proptest!`).
- **Gotchas:** a predicate taking a slice must use the expression form, `#[filter(pred(&#param))]`; format strings inside attributes use positional `{}`. `#[filter]` rejections are *local* (up to 65 536 per test) rather than *global* like `prop_assume!` (1 024), so a generator that degrades into mostly rejected inputs retries quietly instead of failing fast – keep filters for rare rejections and shape the strategy instead.
- **Documentation:** document test code like any other code. The documentation lints do not check `#[cfg(test)]` code, so reviewers must.

### Generator standards

Invest time in structured custom generators rather than relying on chaotic, fully random bytes. Your generators should produce syntactically valid but extreme data – such as maximum depth configurations or bizarre Unicode paths – to ensure `proptest` penetrates deep business logic rather than failing at the validation layer.

### Regression workflow

When a property-based test discovers a failure:

- Allow `proptest` to shrink the failing input to its minimal reproducible case.
- Before fixing the bug, hardcode that exact minimal input as a permanent, example-based regression test.
- Fix the logic to satisfy both the new regression test and the PBT suite.

### Intent-based examples

While PBT verifies logic, example-based tests define intent and boundaries. Use them for:

- **Documentation:** Every public API must have at least one "happy path" example test demonstrating standard usage.
- **Bootstrapping:** Use example tests during TDD to define the initial implementation before the input space is well-understood enough to build a generator.
- **IO and integration:** Use example tests for operations involving the file system, network, or external crates where structured generators are prohibitively complex or slow.
- **The "Golden Case":** Maintain a set of representative real-world data samples to ensure the most common use cases never regress in performance or accuracy.

## Documentation

We take the documentation seriously. All APIs – both public and private – must be fully documented. A developer should never have to guess the intent, context, or edge cases of a function or module.

## Async closures

Functions passed to `node::from_fn` are closures or `async fn`s returning futures (`Fn(..) -> Fut` with `Fut: Future + Send + 'static`). Both `|s, ctx| async move { .. }` and a capture-free `async |s, ctx| { .. }` work. A *capturing* `async` closure does not implement `Fn`, so a closure that needs captured values clones them into an `async move` block: `move |s, ctx| { let x = x.clone(); async move { .. } }`. Because `from_fn` runs before `add_node`, a closure that reads through its state parameter, or through `ctx.context()` with a non-unit context, must type that parameter (`s: Arc<State>`, `ctx: NodeContext<C>`).

## Commit convention

Use [conventional commits](https://www.conventionalcommits.org/) with a capital letter after the colon. No scope.

Format: `type: Message`. CI checks every commit subject in a pull request against `^(ci|docs|feat|fix|perf|refactor|test): [A-Z]`.

Types:
- `ci:` – Changes to CI configuration files and scripts
- `docs:` – Documentation only changes
- `feat:` – A new feature
- `fix:` – A bug fix
- `perf:` – A code change that improves performance
- `refactor:` – A code change that neither fixes a bug nor adds a feature
- `test:` Adding missing tests or correcting existing tests

Choose the type from what the change does. New behaviour is `feat:`, even when it completes something an earlier change documented as missing; `fix:` is only for correcting behaviour that is wrong.
