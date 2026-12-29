# en_dtypes

`en_dtypes` is a stand-alone package of Experimental NumPy dtype Extensions used in machine learning libraries. It contains code derived from ml_dtypes and includes:

- [Microscaling (MX)-compliant data formats](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf):
  * `float4_e2m1`
  * `float4_e1m2`
  * `float6_e2m3`
  * `float6_e3m2`
  * `float8_e8m0`
- [Ascend HiFloat4](https://arxiv.org/html/2602.11287v2):
  * `hifloat4`
  * `hifloat4_scale`
  * `float8_e6m2fnu`
- [Ascend HiFloat8](https://arxiv.org/html/2409.16626v2):
  * `hifloat8`
- 32-bit complex floating point with float16 components:
  * `complex32`

See below for specifications of these number formats.

## Installation

The `en_dtypes` package is tested with Python versions 3.7-3.14, and can be installed with the following command:
```
pip3 install en-dtypes
```
To build from source, clone the repository and run:
```
git submodule init
git submodule update
pip3 install .
```

## Example Usage

```python
>>> from en_dtypes import float4_e2m1, hifloat8
>>> import numpy as np
>>> np.zeros(4, dtype=float4_e2m1)
array([0, 0, 0, 0], dtype=float4_e2m1)
>>> np.zeros(4, dtype=hifloat8)
array([0, 0, 0, 0], dtype=hifloat8)
>>> from en_dtypes import complex32
>>> np.array([1 + 2j, 3 + 4j], dtype=complex32)
array([(1+2j), (3+4j)], dtype=complex32)
```

## Microscaling (MX)-compliant data formats

### `float4_e2m1`

Exponent: 2, Mantissa: 1, bias: 1.

Extended range: no inf, no NaN.

Microscaling format, 4 bits (encoding: `0bSEEM`) using byte storage (higher 4 bits are unused). NaN representation is undefined.

Possible absolute values: [`0`, `0.5`, `1`, `1.5`, `2`, `3`, `4`, `6`]

### `float4_e1m2`

Exponent: 1, Mantissa: 2, bias: 1.

Extended range: no inf, no NaN.

Microscaling format, 4 bits (encoding: `0bSEMM`) using byte storage (higher 4 bits are unused). NaN representation is undefined.

Possible absolute values: [`0`, `0.25`, `0.5`, `0.75`, `1`, `1.25`, `1.5`, `1.75`]

### `float6_e2m3`

Exponent: 2, Mantissa: 3, bias: 1.

Extended range: no inf, no NaN.

Microscaling format, 6 bits (encoding: `0bSEEMMM`) using byte storage (higher 2 bits are unused). NaN representation is undefined.

Possible values range: [`-7.5`; `7.5`]

### `float6_e3m2`

Exponent: 3, Mantissa: 2, bias: 3.

Extended range: no inf, no NaN.

Microscaling format, 4 bits (encoding: `0bSEEEMM`) using byte storage (higher 2 bits are unused). NaN representation is undefined.

Possible values range: [`-28`; `28`]

### `float8_e8m0`

scale format E8M0, which has the following properties:
  * Unsigned format
  * 8 exponent bits
  * Exponent range from -127 to 127
  * No zero and infinity
  * Single NaN value (0xFF).

Real-value casts follow the common PyTorch CPU/CUDA and current Ascend behavior:
the source sign is ignored, finite values use exponent and guard/round/sticky-bit
rounding, zero and nonzero underflow map to the minimum scale, and NaN/Inf map to
`0xFF`. Binary64 casts use round-to-odd intermediate narrowing to avoid double
rounding.

## Ascend data formats

### `hifloat4`, `hifloat4_scale`, and `float8_e6m2fnu`

HiFloat4 uses separate element and scale tensors. `hifloat4` is an independent
S1P2/E1M2-compatible element dtype, `hifloat4_scale` is an independent opaque
32-bit metadata dtype, and `float8_e6m2fnu` is the numeric E6M2 base-scale
dtype. None is an alias of another dtype. A complete logical unit contains 64
elements and their scale metadata.

The only feature-specific conversion between HiFloat4 elements and ordinary
E1M2 elements is a same-itemsize NumPy `view`. Both directions share memory and
preserve shape, strides, and every byte, including unused high nibbles:

```python
import numpy as np
from en_dtypes import float4_e1m2, hifloat4

h = np.zeros(3, dtype=hifloat4)
f = h.view(float4_e1m2)
assert np.dtype(hifloat4) != np.dtype(float4_e1m2)
assert np.shares_memory(h, f)
assert f.view(hifloat4).dtype == h.dtype
```

Typed host arrays use one byte per `hifloat4` element and four bytes per
`hifloat4_scale` value; they are not physically packed at 4.5 bits/value. The
private raw codec instead packs even/odd element indices into low/high nibbles
and encodes scale words as little-endian `[E6M2, E1_8, E1_16 low, E1_16 high]`
bytes. That packed representation is separate from the public typed arrays.

#### Standalone E6M2 conversion

`float8_e6m2fnu` is unsigned, with six exponent bits, two mantissa bits, and
exponent bias 48. Codes `0x00..0xFE` are finite and `0xFF` is NaN; there is no
sign, zero, infinity, or subnormal encoding. Its minimum is `2**-48` and its
maximum is `49152`.

Direct conversion of NaN, either infinity, either signed zero, a negative value,
or a positive value below `2**-48` produces NaN. Other inputs use nearest-even
rounding: the lower midpoint `1.125 * 2**-48` rounds to `0x00` (and the value
immediately above it to `0x01`), while the upper midpoint `53248` rounds to
`0xFE` and values above it produce NaN. Arithmetic results follow the same
rules, so an exact zero, negative result, or unrepresentable underflow/overflow
can produce NaN. This differs from HiFloat4 quantization, which deliberately
clamps its positive base scale to the E6M2 minimum/maximum before rounding.

For integer conversions, array casts truncate finite in-range values toward
zero and produce zero for NaN or out-of-range values. Scalar `int()` truncates
finite values and raises `ValueError` for NaN.

Constructing a native integer array directly from a sequence of E6M2 custom
scalars, such as `np.array([scalar], dtype=np.int8)`, bypasses the checked
ndarray cast. Finite overflow can therefore wrap in a target-dependent way and
NaN can raise instead of producing zero. Do not rely on that constructor for
checked conversion. Materialize the E6M2 values first and then cast, including
for 0-d or one-element inputs:

```python
values = [scalar]
result = np.asarray(values, dtype=float8_e6m2fnu).astype(destination)
```

Use the two-tensor API for quantization and dequantization:

```python
from en_dtypes import hifloat4_dequantize, hifloat4_quantize

x = np.linspace(-1, 1, 130, dtype=np.float32).reshape(2, 65)
scale, element = hifloat4_quantize(x, axis=-1)
assert scale.shape == (2, 2)  # ceil(65 / 64) groups on the original axis
assert element.shape == x.shape
assert scale.dtype == np.dtype("hifloat4_scale")
assert element.dtype == np.dtype("hifloat4")

y = hifloat4_dequantize(scale, element, axis=-1)
assert y.shape == x.shape
assert y.dtype == np.dtype(np.float32)
```

Quantization accepts real numeric arrays or array-like inputs and converts them
once to float32; complex, boolean, and non-numeric inputs are rejected. It
zero-pads a partial final 64-element group internally, then trims returned
elements to the input shape. Dequantization accepts only exact
`hifloat4_scale` and `hifloat4` dtypes in that positional order, validates the
matching scale shape, and returns float32. An intentional E1M2 conversion must
use `.view(hifloat4)` first; raw integer carriers are not accepted.

After conversion to float32, +Inf/-Inf and only the raw canonical quiet NaNs
`0x7FC00000` and `0xFFC00000` are supported. Affected groups dequantize to
positive canonical quiet NaN (`0x7FC00000`). Every other post-float32 NaN
encoding raises `ValueError` before quantization without mutating the input,
because official noncanonical NaN payloads cannot fit the raw E6M2-scale/S1P2-
element model. Public dequantization of an E6M2 NaN scale likewise emits
`0x7FC00000` for every covered element, including an element code of zero.

The numerical implementation follows the official NPU float32 algorithm at
commit `6d937b6fcf34f63b8fc563bd72e3aea0f44a46b4`; see [NOTICE](NOTICE) for
provenance and licensing. TTK/GE/ACL integration, including ACL identifiers
42/43, is deferred until a new wheel and a separate design. This package does
not claim HiFloat4 hardware execution support.

### `hifloat8`

HiFloat8 is a 8-bit floating point format used in Ascend devices. It has the following properties:
  * Sign field with 1 bit
  * Dot field with 2 to 4 bits
  * Exponent field with 0 to 4 bits implicated by dot field
  * Mantissa field with 1 to 3 bits implicated by dot field
  * Exponent bias only exist in sub-normal format as 23
  * Zero is `0b0'0000'000` without negative zero
  * Infinity is `0bS'11'0111'1`
  * NaN is `0b1'0000'000`

## Complex data formats

### `complex32`

`complex32` is a 4-byte complex number composed of two IEEE `float16`
values. The real component is stored first, followed by the imaginary
component. Basic arithmetic is evaluated in `complex<float>` and quantized
back to `complex32`; dot products use a `complex<double>` accumulator.

The dtype supports casts to and from the built-in numeric types, complex
ufuncs, comparisons, sorting, `argmax`/`argmin`, byte swapping, `arange`,
`linspace`, and complex arguments to `arange`. Integer powers use integer
exponentiation, including NumPy-compatible zero and negative-integer special
cases. Integer casts follow the CUDA/PyTorch `ComplexHalf` conversion model,
including 64-bit NaN results and the `int64`-mediated `uint8` narrowing path.

NumPy does not provide legacy hooks for every complex operation. Use
`en_dtypes.real(x)` and `en_dtypes.imag(x)` to obtain writable component views,
including for byte-swapped and strided arrays. Use these instead of relying on
`x.real` and `x.imag` for `complex32` arrays.

For accumulation and high-level operations such as norms, variances, and
NaN-aware functions, use a wider dtype explicitly when needed:

```python
x64 = x.astype(np.complex64)
np.sum(x64)
np.linalg.norm(x64)
np.var(x64)
np.nansum(x64)
```

`matmul` currently promotes to `complex64` as well.

`complex32` is not a built-in NumPy dtype. Some NumPy type-identification,
buffer, promotion, and high-level APIs may still require an explicit cast to
`complex64` or `complex128`. `bcomplex32` and DLPack registration are not
included.

## C++ headers

Wheels include C++ headers under `en_dtypes/include`. These headers are not
standalone: C++ integrations must also provide the Eigen headers at compile
time. Add your Eigen installation's include directory to the compiler include
path; the source tree uses `third_party/eigen`.

## License

The `en_dtypes` source code is licensed under the Apache 2.0 license (see [LICENSE](LICENSE)). Pre-compiled wheels are built with the [EIGEN](https://eigen.tuxfamily.org/) project, which is released under the MPL 2.0 license (see [LICENSE.eigen](LICENSE.eigen)). The `complex32` implementation and the existing floating-point dtype infrastructure are derived in part from [ml_dtypes](https://github.com/jax-ml/ml_dtypes), which is released under the Apache 2.0 license. The E8M0 FP32 conversion behavior is adapted from [PyTorch](https://github.com/pytorch/pytorch), under its BSD 3-Clause license (see [LICENSE.pytorch](LICENSE.pytorch)). See [NOTICE](NOTICE) for the upstream commits, copyright notices, and modification summaries.

