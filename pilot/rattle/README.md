# Rattle pilot

A scalar packer and reader for one block of format v1, written in [Rattle](https://github.com/anthropics/rattle) and proved. It isn't part of the `binned` crate, and nothing uses it.

## What is proved

For any bin table with widths of at most 64, and any values that lie in their bins:

- `unpack` returns what `specs/Lib.antt` says that a block holds. It never overflows or reads out of bounds, given the conditions in the `# Safety` section of `unpack_block_4way_u64`.
- `round_trip`: `pack` and then `unpack` gives back every value.

This says nothing about the crate's Rust code. It doesn't cover the SIMD kernels, columns of several blocks, choosing bins, or the signed and float mappings. The spec was compared with the vectors in `tests/fixtures/v1`, and that comparison isn't a proof.

## Layout

| File | Holds |
|---|---|
| `src/lib.rt` | The code and its contracts |
| `specs/` | The format, as the contracts refer to it |
| `proofs/Round.antt`, `Code.antt`, `Whole.antt`, `Steps.antt` | The mathematics |
| `proofs/Invariants.antt`, `Lib.antt` | Loop invariants, and the goals that the tactic leaves |

## Running it

`MODULE.bazel` expects a clone of Rattle at `../../../anthropics/rattle` with its compiler in `rattle/build/rattle`. We used commit 3237c1496 and the compiler of bootstrap stage 2. Then, from this folder:

```sh
bazel run //:binned.dev   # a quick trial
bazel build //:binned     # the verdict
```
