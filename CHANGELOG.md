# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0-unstable.4](https://github.com/spiraldb/binned/compare/v0.1.0-unstable.3...v0.1.0-unstable.4) - 2026-12-18

### Other

- Rewrite the README around usage and the format guide ([#46](https://github.com/spiraldb/binned/pull/46))
- Define format v1 ([#41](https://github.com/spiraldb/binned/pull/41))
- highlight repeatable gains and regressions in Actions comments ([#40](https://github.com/spiraldb/binned/pull/40))
- isolate Binned and pair SIMD runs on Intel and Graviton ([#38](https://github.com/spiraldb/binned/pull/38))
- *(pack)* batch bin lookups before packing remainders ([#34](https://github.com/spiraldb/binned/pull/34))

## [0.1.0-unstable.3](https://github.com/spiraldb/binned/compare/v0.1.0-unstable.2...v0.1.0-unstable.3) - 2026-12-16

### Other

- Expose bin counts and residual bits for numeric samples ([#37](https://github.com/spiraldb/binned/pull/37))
- Speed up learned bin sampling and NEON Pow2 encoding ([#28](https://github.com/spiraldb/binned/pull/28))
- Share four-lane decoding and NEON singleton expansion ([#33](https://github.com/spiraldb/binned/pull/33))
- Skip singleton remainder work in NEON integer decoding ([#32](https://github.com/spiraldb/binned/pull/32))
- *(x86)* extract four-lane remainders with BMI2 ([#30](https://github.com/spiraldb/binned/pull/30))
- Keep Pow2 SIMD eligibility and fallback in one place ([#22](https://github.com/spiraldb/binned/pull/22))
- Separate column preparation, packing and typed decoding ([#21](https://github.com/spiraldb/binned/pull/21))
- Measure paired microbenchmark changes on one pinned CPU ([#26](https://github.com/spiraldb/binned/pull/26))
- Split the codec comparison into inputs, adapters, timing and reports ([#24](https://github.com/spiraldb/binned/pull/24))
- Share sampling and table construction across learned encoders ([#20](https://github.com/spiraldb/binned/pull/20))
- Share four-lane scratch buffers and wire layout across encoders ([#19](https://github.com/spiraldb/binned/pull/19))
- Speed up four-way integer decoding on x86-64 ([#14](https://github.com/spiraldb/binned/pull/14))
- Compare codec size, encode and decode throughput with bench/all ([#17](https://github.com/spiraldb/binned/pull/17))
- Speed up narrow Pow2 encoding on NEON and SVE ([#13](https://github.com/spiraldb/binned/pull/13))
- Speed up learn_bins_dp with O(M^2) 1D shortest-path DP ([#15](https://github.com/spiraldb/binned/pull/15))
- Vectorize narrow Pow2 encoding on AVX2 and AVX-512 ([#11](https://github.com/spiraldb/binned/pull/11))
- Post x86_v3, x86_v4 and NEON CodSpeed comparisons on pull requests ([#16](https://github.com/spiraldb/binned/pull/16))

## [0.1.0-unstable.2](https://github.com/spiraldb/binned/compare/v0.1.0-unstable.1...v0.1.0-unstable.2) - 2026-12-11

### Other

- Add binned + pivco Divan benches and codec comparison example ([#10](https://github.com/spiraldb/binned/pull/10))
