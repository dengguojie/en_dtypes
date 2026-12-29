# Changelog

## [Unreleased]

## [0.1.1] - 2026-12-29

* Extend manylinux wheel coverage to CPython 3.7-3.14 on x86_64 and AArch64,
  with 58 installed-wheel behavior jobs across supported NumPy versions.
* Build CPython 3.7/3.8 wheels against NumPy 1.21.6 and test CPython 3.8 with
  NumPy 1.21.6 and 1.22.4 as well as newer supported versions.
* Fix explicit all-Boolean mixed-logical signatures and casting resolution on
  legacy NumPy while preserving ordinary operations and reductions.
* Preserve dtype reference ownership during NumPy scalar conversions.
* Preserve zero-copy complex32 real/imag views for non-contiguous,
  negative-stride, byte-swapped, external-buffer, and subclassed arrays.
* Verify sdist tests from the archive and check the exact release manifest.
* Include the public C++ headers in every wheel package.

## [0.1.0] - 2026-12-28

* Add `complex32`, a 4-byte complex dtype with two IEEE `float16` components.
* Add complex casts, ufuncs, sorting, byte swapping, wide-accumulator dot
  products, and component-aware real/imag and wide-precision accumulation
  helpers.
* Add independent, self-describing `hifloat4`, `hifloat4_scale`, and
  `float8_e6m2fnu` dtypes.
* Add `hifloat4_quantize` and `hifloat4_dequantize` with the official NPU
  float32 numerical contract, arbitrary grouping axes, partial groups, and
  float32 output.
* Add lossless zero-copy `hifloat4`/`float4_e1m2` views and private raw
  element/scale codecs for later TTK integration.
* Fix conversion, comparison, truthiness, sorting, NaN metadata, long-double,
  high-storage-bit, `nextafter`, integer-cast, mixed-logical, accumulation,
  and NumPy 2 scalar-promotion edge cases across custom dtypes.
* Add independent numerical references, exhaustive encoding/raw-layout tests,
  UBSan coverage, and 670 local regression tests.
* Extend the GitHub Actions release workflow with sdist verification,
  x86_64/AArch64 wheel builds, NumPy/Python behavior matrices, 40 wheel
  behavior jobs, and license/notice checks.
* Document remaining strided/broadcast performance tradeoffs, non-finite
  behavior, E6M2 scalar-sequence conversion guidance, and deferred
  [TTK](https://gitcode.com/cann/ops-test-kit) integration.

## [0.0.4] - 2025-12-10
* fix bug of coverting fp4 to float32.
* fix min/max value of hifloat8

## [0.0.3] - 2024-11-13
* Add `hifloat8` dtype used in Ascend devices.

## [0.0.2] - 2024-07-28
* First available release.
* Support MX floating point types: `float4_e2m1`,  `float4_e1m2`, `float6_e2m3`, `float6_e3m2`, `float8_e8m0`.

[Unreleased]: https://github.com/dengguojie/en_dtypes/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/dengguojie/en_dtypes/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/dengguojie/en_dtypes/compare/v0.0.4...v0.1.0
[0.0.4]: https://github.com/dengguojie/en_dtypes/compare/v0.0.3...v0.0.4
[0.0.3]: https://github.com/dengguojie/en_dtypes/compare/v0.0.2...v0.0.3
[0.0.2]: https://github.com/dengguojie/en_dtypes/releases/tag/v0.0.2

