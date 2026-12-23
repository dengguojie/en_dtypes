# Changelog

## [Unreleased]

* Add `complex32`, a 4-byte complex dtype with two IEEE `float16` components.
* Add complex casts, ufuncs, sorting, byte swapping, wide-accumulator dot
  products, and component-aware real/imag and wide-precision accumulation
  helpers.

## [0.0.4] - 2025-12-10
* fix bug of coverting fp4 to float32.
* fix min/max value of hifloat8

## [0.0.3] - 2024-11-13
* Add `hifloat8` dtype used in Ascend devices.

## [0.0.2] - 2024-07-28
* First available release.
* Support MX floating point types: `float4_e2m1`,  `float4_e1m2`, `float6_e2m3`, `float6_e3m2`, `float8_e8m0`.

[Unreleased]: https://github.com/dengguojie/en_dtypes/compare/v0.0.4...HEAD
[0.0.4]: https://github.com/dengguojie/en_dtypes/compare/v0.0.3...v0.0.4
[0.0.3]: https://github.com/dengguojie/en_dtypes/compare/v0.0.2...v0.0.3
[0.0.2]: https://github.com/dengguojie/en_dtypes/releases/tag/v0.0.2

