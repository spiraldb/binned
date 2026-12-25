# Guidelines for coding agents

## Lint suppressions

- Fix the cause of a lint if you can. Suppress it only when the code is right as it stands.
- Never use `#[allow(...)]`. Use `#[expect(..., reason = "...")]`, which fails the build once the
  suppression is no longer needed. Clippy denies `allow` and a missing `reason`.
- Put the `expect` on the smallest item that needs it: a statement, expression or function. Never
  suppress a lint for a whole file, module or crate with `#![allow(...)]` or `#![expect(...)]`.
  Clippy accepts those when they have a reason, and an `#[expect]` on a whole `mod`, so check for
  them yourself.
- Benchmark code (`benches` and `examples/compare`) is exempt from the last rule: a file-wide
  `#![allow(..., reason = "...")]` is fine there.
- If a lint fires only on some targets, use `#[cfg]` so the code it flags is not compiled there,
  or `#[cfg_attr(<target>, expect(...))]`. A plain `expect` fails where the lint does not fire.
  Most of `src/simd` is target-specific, so also run Clippy for the other targets:
  `cargo clippy --lib --target aarch64-unknown-linux-gnu` and
  `cargo clippy --lib --target wasm32-unknown-unknown`. Add each target with `rustup target add`
  first. AArch64 test code is only linted by the ARM job in CI.
