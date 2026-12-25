# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0-unstable.5](https://github.com/spiraldb/binned/compare/v0.1.0-unstable.4...v0.1.0-unstable.5) - 2026-12-25

### Other

- Deny allow attributes and document the lint rules ([#74](https://github.com/spiraldb/binned/pull/74))
- Cut the slowest tests down under Miri ([#75](https://github.com/spiraldb/binned/pull/75))
- Benchmark BinnedParts::validate ([#73](https://github.com/spiraldb/binned/pull/73))

## [0.1.0-unstable.4](https://github.com/spiraldb/binned/compare/v0.1.0-unstable.3...v0.1.0-unstable.4) - 2026-12-25

### Other

- Panic instead of wrapping lane offsets past u32::MAX ([#71](https://github.com/spiraldb/binned/pull/71))
- Reject columns whose lane sizes overflow on 32-bit targets ([#70](https://github.com/spiraldb/binned/pull/70))
- Fix slower bin lookups on Arm in small blocks ([#77](https://github.com/spiraldb/binned/pull/77))
- Benchmark builds without x86 target flags ([#79](https://github.com/spiraldb/binned/pull/79))
- Benchmark encoding with 2,048-value blocks ([#78](https://github.com/spiraldb/binned/pull/78))
- Fix slower bin lookups on x86-64 without AVX2 ([#76](https://github.com/spiraldb/binned/pull/76))
- Share helpers in the integration tests ([#68](https://github.com/spiraldb/binned/pull/68))
- Share helpers between the x86 decode kernels ([#65](https://github.com/spiraldb/binned/pull/65))
- Tidy the bin learner and packing code ([#64](https://github.com/spiraldb/binned/pull/64))
- Share measurement code in the compare example ([#69](https://github.com/spiraldb/binned/pull/69))
- Remove dead code from the ARM kernels ([#67](https://github.com/spiraldb/binned/pull/67))
- Simplify SIMD dispatch ([#66](https://github.com/spiraldb/binned/pull/66))
- Simplify format validation and document its errors ([#63](https://github.com/spiraldb/binned/pull/63))
- Clean up the scripts and correct the docs ([#62](https://github.com/spiraldb/binned/pull/62))
- Use register lookups for small x86 dictionaries and AVX-512 float decoding ([#43](https://github.com/spiraldb/binned/pull/43))
- Unpack u16 and i16 blocks with AVX2 ([#54](https://github.com/spiraldb/binned/pull/54))
- *(pack)* look up the bin once for constant blocks with no remainder bits ([#36](https://github.com/spiraldb/binned/pull/36))
- Decode 32- and 16-bit blocks, with AVX-512 VBMI2 kernels ([#53](https://github.com/spiraldb/binned/pull/53))
- Share bit cursors for repeated bins and specialize NEON decoding ([#42](https://github.com/spiraldb/binned/pull/42))
- Restore the bin learner changes from #35 and #31 ([#60](https://github.com/spiraldb/binned/pull/60))
- Unpack Pow2 u64 and i64 blocks with AVX2 ([#58](https://github.com/spiraldb/binned/pull/58))
- Flip i64 bounds once per block on BMI2 ([#59](https://github.com/spiraldb/binned/pull/59))
- Benchmark decode of dictionaries and single-ID blocks ([#61](https://github.com/spiraldb/binned/pull/61))
- Benchmark decode over a grid of table shapes ([#57](https://github.com/spiraldb/binned/pull/57))
- Benchmark PRs that add API against the base's own cases ([#55](https://github.com/spiraldb/binned/pull/55))
- Unpack u64 and i64 blocks with AVX-512 VBMI2 ([#50](https://github.com/spiraldb/binned/pull/50))
- Add a playground and a why-binning intro to the format guide ([#47](https://github.com/spiraldb/binned/pull/47))
- Describe raw_bits as a host child array ([#48](https://github.com/spiraldb/binned/pull/48))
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
