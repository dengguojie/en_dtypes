# HiFloat4 self-describing dtypes design

Date: 2026-12-25
Updated: 2026-12-27
Branch: `feature/hifloat4`
Implementation baseline: `20f4235`
Status: Approved by user on 2026-12-27; accepted multi-angle review findings addressed and local source/sdist validation complete; external dual-architecture dry run pending

## Intent

Add native HiFloat4 support to `en_dtypes` so NumPy arrays retain their logical dtype identity without requiring every caller to carry a separate string label.

The core requirement is not merely to decode HiFloat4 bits. A caller must be able to inspect an array and distinguish HiFloat4 elements from ordinary E1M2 elements, and HiFloat4 scaling metadata from arbitrary 32-bit storage.

This phase modifies only `en_dtypes`. TTK integration will follow after a new wheel is released.

## Evidence and current state

- The HiFloat4 white paper (arXiv:2602.11287v2) defines a logical unit as 64 4-bit S1P2 elements plus 32 bits of scaling metadata, averaging 4.5 bits/value.
- S1P2 is explicitly equivalent to E1M2. Its encoding can be shared with `float4_e1m2`, but this does not require sharing NumPy dtype identity.
- Scaling metadata contains E6M2 in bits `[7:0]`, eight E1_8 bits in `[15:8]`, and sixteen E1_16 bits in `[31:16]`.
- E6M2 is an unsigned, normal-only encoding with exponent bias 48, no zero, infinity, or subnormals, and `0xFF` as NaN. It is not available in `ml_dtypes` 0.7.0.
- GE and TTK use separate logical identities for `float4_e1m2`, `hifloat4`, and `hifloat4_scale`.
- Current TTK maps host `hifloat4` arrays to `en_dtypes.float4_e1m2`, losing the logical name at the NumPy layer. This phase removes that limitation from `en_dtypes`; changing TTK is deliberately deferred.
- `stash@{0}` contains a useful WIP implementation: an E6M2 scalar dtype, a structured scale dtype, and Python quantize/dequantize functions. It has known E6M2, axis, dtype-promotion, and type-identity issues and is based on an older main branch.
- The implementation branch now starts from `20f4235`, which includes the completed complex32 work and the reviewed published-dtype fixes: correct comparisons/sorting/truthiness, NaN handling, float64/long-double conversion paths, current E8M0 hardware semantics, and optimized HiF8/E8M0 comparisons.
- The current baseline has 176 passing tracked tests and a successful full x86/ARM release dry-run. HiF4 work must build on this final infrastructure rather than replaying fixes from the old stash.

## Goals

1. Export independent, self-describing `hifloat4`, `hifloat4_scale`, and `float8_e6m2fnu` dtypes.
2. Preserve `hifloat4` and `hifloat4_scale` through normal NumPy dtype inspection and string-based dtype lookup.
3. Support lossless, zero-copy, two-way `view` conversion between `hifloat4` and `float4_e1m2`.
4. Provide HiFloat4 quantization and dequantization using the white paper and the official NPU NumPy implementation as references.
5. Provide internally tested raw packing and scale-word conversion suitable for a later TTK adapter.
6. Fix the known WIP issues rather than carrying them into the public API.
7. Retain all existing `en_dtypes` behavior, including the completed `complex32` work, and pass the existing dual-architecture CI.

## Non-goals

- Modifying TTK, GE, ACL, torch_npu, metadef, or operator repositories.
- Publishing a wheel or performing the later TTK migration in this phase.
- Adding a single NumPy scalar that stores an entire 36-byte HiFloat4 unit.
- Making typed NumPy element arrays physically nibble-packed. As with existing `float4_e1m2`, typed elements use byte-sized host storage; packed storage belongs to the raw codec.
- Adding HiFloat4-specific GPU/NPU kernels or claiming hardware execution support.
- Changing HiFloat8, which is a separate per-element format without HiFloat4 scaling metadata.
- Implementing HiGPTQ, training support, or operator-specific transB scale reordering.
- Exposing a broad set of public scale-field arithmetic operations. Scaling metadata is not an ordinary floating-point number.
- Reopening completed published-dtype work, including E8M0 integer casts, negative-to-unsigned conversion contracts, complex32 arange warning behavior, or generic sorting performance.
- Changing the already reviewed E8M0/HiF8 scalar conversion and comparison semantics while implementing HiF4.

## Anti-goals

The work fails even if tests pass when:

- `hifloat4` is only an alias of `float4_e1m2` and `.dtype.name` loses the logical identity.
- `hifloat4_scale` remains a structured dtype whose public name is `void32`.
- Element conversion between `hifloat4` and `float4_e1m2` uses `astype`, an intermediate copy, or an intermediate `uint8` array.
- Generic casts silently replace the HiFloat4 quantization algorithm and change its rounding behavior.
- Typed host storage is presented as though it achieved the physical 4.5-bit/value device layout.
- The implementation claims TTK/GE end-to-end integration before that separate phase occurs.

## Constraints and hard requirements

- `stash@{0}` must remain untouched. Port relevant work selectively onto current main; do not apply, pop, or drop the stash.
- Do not rewrite or revert the existing HiFloat4 stash as part of this work.
- Preserve current Python, NumPy, compiler, and platform support unless an implementation limitation is demonstrated and explicitly approved.
- Avoid new runtime dependencies.
- Public `hifloat4` and `float4_e1m2` arrays must have the same item size and bit-compatible host representation.
- The HiFloat4 numerical reference is the official NPU float32 path, not the GPU variant with different intermediate precision.
- Raw element packing follows active TTK behavior: even-indexed element in the low nibble, odd-indexed element in the high nibble.
- Raw scale metadata uses the white-paper/TTK bit fields, with subgroup zero represented by the least-significant corresponding micro-exponent bit.
- Existing local excluded files, including `TODO.md`, and all untracked device/matrix probe scripts are not release content.
- Implementation occurs on `feature/hifloat4`. Temporary probes use their own branches; neither probes nor the feature are developed directly on `main`.
- Any newly discovered published-dtype defect is handled as a separate, evidenced issue rather than silently folded into the HiF4 feature.

## Approaches considered

### Delivery scope A: en_dtypes plus TTK integration

This would deliver the complete caller-facing migration immediately. It was not selected because TTK must consume a released new wheel and will be handled separately.

### Delivery scope B: complete en_dtypes core

Implement the dtypes, view relationship, quantization, dequantization, raw codec, tests, documentation, and CI in `en_dtypes`; defer TTK. This is the selected scope.

### Delivery scope C: dtype registration only

This would quickly expose logical names but leave quantization and raw interoperability unfinished. It was not selected because it does not provide a usable HiFloat4 core.

### Representation alternatives rejected

- **Alias:** `hifloat4 = float4_e1m2` cannot preserve `.dtype.name`.
- **Structured public scale dtype:** a structured scale can expose fields but has the public name `void32` and therefore violates the self-description requirement.
- **One 36-byte block scalar:** it would not match the established two-tensor GE/TTK model or the requested element/scale dtypes.

## Public type model

| Public object | Meaning | Logical size | Typed host representation |
| --- | --- | --- | --- |
| `float4_e1m2` | Ordinary E1M2 scalar | 4 bits | Existing byte-sized host scalar |
| `hifloat4` | HiFloat4 element scalar | 4 bits | Independent dtype with the same byte-sized bit representation |
| `float8_e6m2fnu` | Numeric E6M2 base scale | 8 bits | One-byte custom floating scalar |
| `hifloat4_scale` | Complete HiFloat4 scaling metadata | 32 bits | Independent opaque four-byte custom scalar |

Required identity behavior:

```python
np.dtype(en_dtypes.hifloat4).name == "hifloat4"
np.dtype(en_dtypes.hifloat4_scale).name == "hifloat4_scale"
np.dtype(en_dtypes.float8_e6m2fnu).name == "float8_e6m2fnu"

np.dtype("hifloat4") == np.dtype(en_dtypes.hifloat4)
np.dtype("hifloat4_scale") == np.dtype(en_dtypes.hifloat4_scale)
np.dtype("float8_e6m2fnu") == np.dtype(en_dtypes.float8_e6m2fnu)
```

`hifloat4` describes an element tensor, not an entire HiFloat4 block. A complete logical HiFloat4 value set is represented by separate element and scale arrays.

### Element view contract

The only feature-specific conversion between `hifloat4` and `float4_e1m2` is NumPy `view`:

```python
f = h.view(en_dtypes.float4_e1m2)
h_again = f.view(en_dtypes.hifloat4)
```

Both directions must:

- share memory, verified with `np.shares_memory`;
- preserve shape, strides, byte order, and all 16 possible low-nibble bit patterns;
- preserve the unused high nibble exactly rather than canonicalizing it;
- avoid `astype` and all temporary arrays in implementation helpers and documentation examples;
- work for 0-d, contiguous, Fortran-order, sliced, and strided arrays wherever NumPy permits a same-itemsize view.

Ordinary NumPy `astype` remains an explicitly copying NumPy operation outside this feature contract; it must not be used to implement the HiFloat4/E1M2 conversion.

### E6M2 behavior

`float8_e6m2fnu` is a real numeric custom dtype with registered casts and appropriate floating-point helpers. Its independent encoding oracle is:

```text
code != 0xFF: (1 + mantissa / 4) * 2 ** (exponent_field - 48)
code == 0xFF: NaN
```

Its minimum finite value is `2**-48`; its maximum finite value is `49152`. The WIP issues involving high-code comparisons, `epsneg`/`negep`, double rounding, unsigned operations, and NaN flags must be resolved and tested rather than assumed correct.

Standalone E6M2 conversion and HiFloat4 scale selection are related but not interchangeable. HiFloat4 quantization clamps the positive base scale before E6M2 rounding; a bare custom cast must not silently introduce that algorithm-specific behavior.

As a design call, standalone E6M2 conversion retains the WIP's non-saturating domain semantics and makes them explicit:

- NaN, either infinity, zero, and negative inputs convert to NaN.
- Positive finite inputs below `2**-48` convert to NaN; standalone casts do not saturate to the minimum.
- Inputs in the finite representable domain use nearest-even E6M2 rounding.
- The upper boundary follows that rounding rule rather than a simple `x > 49152` check. In particular, the WIP explicitly requires `1.625 * 2**15 == 53248`, the midpoint between the maximum finite code and the NaN code, to round to `0xFE`. Inputs whose rounded result would be `0xFF` or whose exponent exceeds the finite range convert to NaN in non-saturating mode.
- Arithmetic ufuncs use the same conversion rules for their results, so an exact zero, negative result, or unrepresentable overflow can produce NaN. These operations are numeric conveniences and are not the HiFloat4 block quantization algorithm.

Tests must pin the exact lower boundary and the upper rounding boundary, including both sides of the `53248` midpoint. The verified comparison-order, `epsneg`/`negep`, and float64 double-rounding defects must be fixed. For unary negation, bool conversion, and signaling-NaN metadata, the design follows the analogous `ml_dtypes` 0.7.0 E8M0 behavior: unary negation returns NaN, finite nonzero values are truthy, and `has_signaling_NaN` is false; the white paper itself does not define these C++/NumPy operator conventions.

The implementation baseline already contains corrected shared comparison, truthiness, NaN sorting, and double/long-double conversion paths. Reuse those final paths where applicable; do not port superseded base-class changes from the stash.

### Scale behavior

`hifloat4_scale` is an opaque metadata dtype, not a floating-point arithmetic dtype. It must support NumPy array ownership, copying, dtype inspection, serialization mechanisms supported by existing custom dtypes, and raw bit access needed by the codec.

Internally, the implementation may use `uint32` words or a private structured view for decoding and construction. That mechanism must not replace the public dtype identity. No general arithmetic ufunc set is required for scale metadata.

Dequantization must implement the white-paper NaN rule: an E6M2 NaN scale makes every value in the covered 64-element group NaN, including positions whose element code is zero.

## Public functional API

Retain the WIP function names and positional order to minimize unnecessary API churn:

```python
scale, element = hifloat4_quantize(x, axis=-1)
y = hifloat4_dequantize(scale, element, axis=-1)
```

Top-level additions in this phase are limited to:

- `hifloat4`
- `hifloat4_scale`
- `float8_e6m2fnu`
- `hifloat4_quantize`
- `hifloat4_dequantize`

Raw packing helpers remain internal and directly tested. They can be promoted to public API during the later TTK integration if that adapter needs them.

### Input dtypes and validation

As design calls proposed for approval:

- `hifloat4_quantize` accepts real numeric NumPy arrays or array-like inputs and converts the input once to `float32` before applying the reference algorithm. Complex and non-numeric inputs are rejected.
- This coercion defines the behavior for non-float32 real inputs; it does not claim that quantizing a float64 input is identical to evaluating the reference directly in float64.
- `hifloat4_dequantize` requires the element dtype to be exactly `hifloat4` and the scale dtype to be exactly `hifloat4_scale`.
- Ordinary `float4_e1m2`, `uint8`, `uint32`, and opaque `float32` carriers are not silently accepted by the public dequantizer. A caller intentionally converting E1M2 elements must first use the zero-copy `.view(hifloat4)` operation.
- Raw carriers belong only to the internal codec and later integration adapters, not to the typed public dequantization contract.

### Shape and axis contract

These are design calls proposed for approval:

- `element` has exactly the same logical shape as the input `x`, regardless of `axis`.
- The grouping axis remains in its original position; it is not silently moved to the last dimension in returned arrays.
- `scale` has the same rank and non-group dimensions as `x`, while its grouping-axis length is `ceil(x.shape[axis] / 64)`.
- Quantization internally zero-pads a partial final group to 64 values. The returned element array is trimmed back to the input shape.
- Dequantization accepts the matching scale/element shape contract and returns the original element shape.
- `hifloat4_dequantize` returns `float32` and must not accidentally promote through `2 ** integer_exponent` or other intermediate operations.

### Numerical contract

The normative reference is fixed to:

```text
Reference snapshot: official HiFloat4 NPU numerical simulation
Source commit:     6d937b6
Entry:             hifx4_npu/HiF4_NVFP4_v14f16.py::To_HiFX
Golden generation NumPy version: 1.26.4
Public format specification: https://arxiv.org/html/2602.11287v2
```

Tests must check in reproducible golden fixtures or a test-only reference derivation; they must not import `/mnt/workspace/github` or require the external repository at test time. Parity covers all three products:

- raw scale words and element codes, exposed through a test-only instrumented derivation that leaves the reference arithmetic unchanged;
- public dequantized output, compared after converting the reference result to float32;
- raw bits and float32 results, not approximate tolerances.

For axes other than the reference's native two-dimensional axis-zero layout, tests move data into the reference layout and compare after reversing the transform. For a partial final group, the reference input is explicitly zero-padded to a complete 64-element group and the result is trimmed according to this design's public shape contract.

- Use the NPU reference's float32/BF16 operation order for bit-exact characterization.
- Use three-level peak reduction over groups of 4, 8, and 64 as specified by the reference.
- Use BF16-rounded `1/7`, BF16 scale-factor multiplication, E6M2 base-scale quantization, and BF16 reciprocal behavior.
- E6M2 rounding in the selected reference is nearest-even after explicit base-scale clamping.
- E1_8 and E1_16 use the reference threshold comparisons.
- S1P2 element quantization uses the reference's magnitude half-away rounding and saturation to 1.75.
- The E6M2 reciprocal lookup and BF16 division paths have already been exhaustively checked over all 255 finite E6M2 codes and produce identical BF16 bits; either may be used internally if that equivalence remains tested.
- Finite-input numerical parity is a release requirement. Non-finite quantization inputs are not assigned new semantics by this design; characterize the selected reference and document any unsupported behavior instead of inventing a different quantization rule. All raw scale bit patterns, including E6M2 NaN, remain valid dequantization inputs.

## Internal raw codec

The internal codec connects typed arrays to the CANN/TTK-compatible raw representation without changing the WIP's logical bit assignments. On the supported little-endian hosts, the WIP structured scale bytes already have the order `[E6M2, E1_8, E1_16 low byte, E1_16 high byte]`. The codec makes that byte order explicit and portable; the public dtype-identity change is separate from raw encoding.

- Pack two 4-bit element codes into each byte, first element in the low nibble. The WIP exposes only unpacked typed elements, so this adds a raw adapter rather than replacing an existing element encoding.
- Element packing operates on the logical last axis and produces `ceil(last_axis_length / 2)` bytes per row. It is independent of 64-element scale grouping.
- An odd final element is paired with a zero high nibble; packing does not pad every partial 64-element group to 32 bytes.
- Scale-word packing produces one little-endian 32-bit word per logical scale value. The raw scale byte representation is explicitly little-endian on every host.
- The codec does not assemble or interleave 36-byte units and does not invent a persistent full-block padding layout. Combining packed elements and scale words into an operator-specific buffer remains integration work.
- Construct and decode scale words with E6M2 `[7:0]`, E1_8 `[15:8]`, and E1_16 `[31:16]`.
- Cover known raw words and one-hot micro-exponent cases independently of numerical dequantization tests.
- Keep operator-specific transB/NN scale reordering outside this repository phase.

## Implementation components

### 1. Registration and view proof

Before porting the full WIP, establish the two riskiest architectural properties with focused tests and minimal implementation:

- Independent `hifloat4` and `float4_e1m2` registrations support symmetric zero-copy views.
- An independent four-byte custom `hifloat4_scale` registration preserves its logical name across the supported NumPy versions.

A failure of either property changes the architecture and must stop later porting until resolved.

### 2. E6M2 scalar support

Selectively port the WIP C++/NumPy registration and Python `finfo` support, fix known issues, and add exhaustive tests. Reuse existing `en_dtypes` infrastructure where correct; do not assume `float8_e8m0` has the same conversion semantics.

### 3. HiFloat4 element scalar support

Add an independent scalar/dtype registration while sharing E1M2 storage, conversion, and numerical implementation where practical. Keep the Python dtype identities distinct and enforce the view contract throughout.

### 4. HiFloat4 scale scalar support

Implement a four-byte opaque custom dtype outside abstractions that assume every custom scalar is an ordinary float. Internal structured or `uint32` decoding is a builder choice as long as public identity and raw behavior remain fixed.

### 5. Quantization and dequantization

Port the reference algorithm selectively from the WIP, correct its shape and float32 behavior, and validate it against the official NPU script. Generic dtype casts must not replace algorithm-specific scale selection or element rounding.

### 6. Raw codec and interoperability tests

Add internal element and scale packing helpers and raw golden tests based on the white paper and active TTK layout, without modifying TTK itself.

### 7. Documentation and release preparation

Document the two-tensor model, dtype identities, view-only element conversion, host-versus-packed storage distinction, shape contract, numerical reference, and deferred TTK status. Update existing project documentation and derivative-work notices where required. README classifies both HiF4 and HiF8 as Ascend formats and links only their versioned white papers (`https://arxiv.org/html/2602.11287v2` and `https://arxiv.org/html/2409.16626v2`); it does not add GitHub simulation-project links or local workspace paths.

## Test and acceptance matrix

### Dtype identity

- Public names, string lookup, scalar type association, item sizes, and dtype equality/distinctness.
- Arrays created from each public type retain the expected dtype name.
- Existing dtype names and behavior do not regress.

### Zero-copy element views

- Both directions for all 16 element codes and arbitrary high nibbles.
- Memory sharing, unchanged data pointer where applicable, shape, and strides.
- 0-d, C/F-order, positive/negative strides, sliced and non-contiguous arrays.
- Round trip `hifloat4 -> float4_e1m2 -> hifloat4` is bit-identical.

### E6M2

- Exhaust all 256 codes against an independent decoder.
- Cast and comparison boundaries, min/max, NaN, finite ordering, and round-trip cases.
- `finfo`, including epsilon and negative-epsilon values.
- Conversion cases that detect float64/float32 double rounding.
- Exhaust all 255 finite reciprocal encodings for BF16 bit parity.

### Scale and raw layout

- Representative E6M2 codes and every E1_8/E1_16 one-hot position.
- Explicit raw scale words and byte order.
- E6M2 NaN makes all 64 decoded values NaN.
- Known packed element bytes, both nibble positions, and odd-tail padding.

### Quantization and dequantization

- Fixed-seed parity with the official NPU NumPy reference.
- Zero blocks, peak boundaries, E6M2 clamp boundaries, BF16/E6M2/S1P2 midpoint cases, and saturation.
- Axis zero, last axis, negative axes, multidimensional arrays, and partial groups.
- Element/scale shape contract and float32 dequantization output.
- Invalid scale/element dtype and shape combinations fail clearly.

### Regression and delivery

- All 176 pre-existing tracked tests still pass, in addition to the new HiF4/E6M2 tests.
- Existing complex32 and published-dtype behavior remains unchanged and passes.
- Fresh wheels pass on supported NumPy/Python combinations.
- GitHub x86 and ARM release dry-run passes on the final feature SHA without publishing.
- No changes are made in TTK or GE repositories, and no temporary probe is committed to `main`.

## Builder choices

Unless they change the public contract above, the builder may decide:

- How C++ storage classes and templates share E1M2 implementation without sharing NumPy identity.
- Whether scale internals use `uint32`, a private structured view, or both.
- Internal helper names and module organization.
- The order of small commits, provided registration/view risks are settled before broad WIP porting.
- Exact additional test parametrization beyond the required matrix.

## Deferred integration

After a new `en_dtypes` wheel is released, a separate design/task will update TTK mappings and tests:

```text
hifloat4       -> en_dtypes.hifloat4       -> ACL 42 / DT_HIFLOAT4
hifloat4_scale -> en_dtypes.hifloat4_scale -> ACL 43 / DT_HIFLOAT4_SCALE
```

That later phase will also handle Torch carrier limitations, ACL overrides, operator-specific scale reorder, and real CANN end-to-end cases. None of those changes is included here.

## Delivered implementation and local validation evidence

Tasks 1-4 are implemented through commit `7afe218`. The public additions are
exactly `hifloat4`, `hifloat4_scale`, `float8_e6m2fnu`,
`hifloat4_quantize`, and `hifloat4_dequantize`; their behavior follows the
identity, view, two-tensor, raw-layout, strict-dtype, shape, and float32
contracts above.

After the accepted review fixes through round 5, local source validation under
both NumPy 1.26.4 and NumPy 2.4.6 completed with 616 passed, one skipped
torch-dependent test, and only the two pre-existing complex32 warnings. The
complete 88-test E6M2 module, 224-test published-dtype module, and 194-test
HiFloat4 module (506 tests total) also passed in a UBSan-instrumented NumPy
1.26.4 build with no sanitizer diagnostics; a normal optimized build was
restored afterward and the full source suite passed again.

The checked-in numerical reference retains its round-4 float64 zero offset and
BF16 scaling multiplier, preserving pinned NumPy 1.26 scalar arithmetic under
NumPy 2 NEP 50 without changing product quantization. The final 259-member
sdist has SHA-256
`f75679e7585512f8307b6e4c86a8ef5f7f50bc519c6725d6f16d4d371a551760`.
It contains the HiFloat4 Python module and C++ headers, every tracked test and
the instrumented reference, and all license/notice files, with no probe, TODO,
or shared-library members. All 31 required source/test/reference/build/README/
license/notice members were byte-identical to the worktree. Fresh isolated
NumPy 1.26.4 and NumPy 2.4.6 installations of that exact archive each passed
616 tests extracted from the archive, with the same single torch-dependent skip
and two warnings. Their imported extensions were verified to come from the
fresh environments rather than the source or editable builds.

The review fixes cover arbitrary-high-bit Float4/Float6/HiFloat4 comparisons,
opaque-scale `arange` rejection, checked E6M2 integer conversion, explicit
acceptance of the package's eight real custom floating dtypes, standalone E6M2
user documentation, exact NaN-scale output bits and error text, overlap-safe
non-swapping scale copies, and sdist test/reference verification. The shared
Float4/Float6 comparison correction is separately recorded as a pre-existing
root bug exposed by HiFloat4's arbitrary-high-nibble view contract, not as a new
numerical-algorithm or unrelated conversion-policy change. Round 2 additionally
makes `nextafter` return the exact target representation for numerically equal
inputs with different unused high bits and step from the canonical significant
representation. Direct C++ and NumPy E6M2 integer casts now share one exact
bit-based checked helper, with direct-C++ compile-time assertions, and the
integer regression matrix covers every destination character `bBhHiIlLqQ`.

Round 3 fixes mixed logical operations for E6M2 and E8M0 with explicit loops for
both operand orders and built-in boolean, integer, real-floating, and complex
types. These loops evaluate the original operands' truth values before any
custom-dtype conversion, return boolean outputs, and leave same-dtype logical
operations and arithmetic/comparison registrations unchanged. The E8M0
correction is a separately evidenced pre-existing published-dtype root bug; its
scalar and array numerical cast semantics are unchanged. Native integer
construction directly from E6M2 custom-scalar sequences remains a documented
exception because NumPy's scalar conversion has no destination-aware,
dtype-local hook for the checked ndarray policy. README recommends materializing
E6M2 and then casting, and exhaustive regressions cover that portable path for
all 256 codes and every destination character without pinning unstable direct
constructor wraps.

Round 4 retains every exact mixed logical loop and the original same-T loop
registrations and order. A scoped legacy type-resolver chain for the three
logical ufuncs activates only for E6M2/E8M0 paired with the same custom dtype or
one of the exact registered built-in numeric types, and only for an ordinary
call or output-only Boolean type tuple. It invokes the saved original resolver
with the original input descriptors and Boolean output pinned exactly. Thus
value-based scalar resolution cannot select a narrower real/complex loop, and
explicit `dtype=bool` cannot stop at an incompatible user loop. Other dtypes,
unsupported operands, and explicitly specified input signatures delegate to the
saved resolver unchanged. Registration introspection confirmed
37 unique signatures per operation and target dtype, including exactly one T,T
loop; no same-T replacement was needed. Widest-first registration alone was
tested and did not fix the legacy scalar behavior, so it was not adopted.

Round 5 addresses the reduction-specific incompatibility in that design.
Reduction dispatch supplies `(NULL,T,NULL)` without an output, or
`(bool,T,NULL)` with a Boolean output. The mixed `(bool,T,bool)` loop is the
only such loop whose first and third DTypes match, so NumPy accepts it as
reduction-compatible and prefers its exact second input to the native
all-Boolean loop. Its ordinary descriptor resolver then preserves
`(bool,T,bool)`, while `accumulate` and `reduceat` require uniform descriptors.
Focused instrumentation confirmed that this simple ArrayMethod path did not
invoke the round-4 type-resolver wrapper at all.

The final public-API-compatible design registers no custom bool/T loop in
either operand order. All non-Boolean built-in mixed loops and the original
same-T loop remain unchanged. Ordinary custom/bool calls use the scoped
resolver to select native `(bool,bool,bool)`, preserving original truth because
the custom dtype already has a correct Boolean cast and the other operand is
already Boolean. Runtime inspection on both NumPy versions confirms
all-Boolean resolution in both custom/bool orders, exact custom descriptors
for non-Boolean mixed calls in both orders, and all-Boolean reduction. With no
custom bool/T loop present, NumPy's native accumulation path is compatible and
supplies native identities; no reduction-layout special case is needed. Empty
accumulation stays empty, empty reduction has AND=true and OR/XOR=false, and
reduceat retains native segment and output semantics.

For output-only Boolean resolution with an E6M2/E8M0 operand and an
`NPY_OBJECT` peer, the resolver likewise selects `(bool,bool,bool)`, so Python
object truth is used without numeric object coercion. A null type tuple still
uses the native object loop, while strings, void, and opaque-scale operands do
not enter this path. Tuple/descriptor ownership remains scoped to each call.

An earlier exploratory candidate using a temporary `NPY_VOID` registration,
direct `_loops` replacement, capsule loop rewriting, and a NumPy feature-target
macro was explicitly discarded and is superseded by this simpler design. No
placeholder registration, private loop-structure mutation, capsule rewrite, or
feature-target change remains; `en_dtypes/src/numpy.h` has no diff.

Both-version RED runs recorded 90 failures on NumPy 1.26.4 (84 accumulation
and six object tests) and 84 on NumPy 2.4.6 (accumulation only). The completed
141-test focused selection then passed on both versions, including runtime
signature assertions, as did the existing 38-test mixed-logical selection,
both 616-test full source suites, and 506 focused tests under UBSan with no
diagnostics followed by normal-build restoration.

Round 6 investigated the remaining ordinary custom/bool performance tradeoff
without changing the round-5 native implementation. The preferred
built-in-small-integer-peer prototype tried to resolve ordinary calls through
the existing `(T, signed char, bool)` or `(signed char, T, bool)` loops. It was
rejected on both correctness and performance grounds. On NumPy 1.26.4, where
legacy Python-Boolean scalar resolution enters the wrapper, the required
bool-to-signed-char conversion violates `casting='no'` and `casting='equiv'`;
the new focused selection produced 12 failures (both targets, all three
operations, both casting rules). Ordinary ndarray and NumPy-Boolean scalar
calls on both NumPy versions remain on native all-Boolean resolution, so the
prototype does not repair their measured layouts. NumPy 2.4.6 completed the
same 54-test selection without a failure because this resolver path is not
entered there; that is not evidence of a portable optimization.

A separate temporary specialization of the existing E6M2/E8M0-to-Boolean cast
was also rejected. It accelerated a two-million-element contiguous E8M0
`astype(bool)` probe from 445.6 to 33.2 µs but did not address the legacy
noncontiguous iterator/native-Boolean execution cost: representative NumPy
1.26.4 strided and broadcast calls remained about 4.66 and 5.27 ns/output,
respectively. Neither prototype was moved into the checkout. No
custom bool/T loop, private NumPy loop/capsule mechanism, placeholder
registration, or feature-target macro was used or restored.

The retained implementation instead gained 54 checked-in casting, signature,
layout, output/`where`, reduction-initial, index, and Boolean-byteorder
regressions. Boolean has no distinct non-native-endian descriptor; the tests
verify that `>`, `<`, and `S` byteorder requests all retain the native `|`
Boolean descriptor and its semantics. Both NumPy 1.26.4 and 2.4.6 completed
670 tests with one established torch-dependent skip and the two pre-existing
complex32 warnings. The NumPy 1.26.4 UBSan build completed 560 focused tests
with no diagnostics; its normal optimized build was restored and the complete
670-test suite passed again.

Fresh isolated three-way timing used read-only archive builds of `300a92f`,
`5a9d90a`, and the small-integer prototype on both NumPy versions. There were
234 close-in-time, independently ordered three-binary groups per version
(1,404 fresh workers total), each with Boolean validation, one additional
warmup, one calibration, and seven measured repeats. Default-call medians are
shown below. Small/empty rows are microseconds per call; large rows are
nanoseconds per output. `S` is the rejected small-integer prototype, and the
last column is its median paired ratio to current. Absolute columns are
medians within each 12-case group, not extrema.

| NumPy | Form | `300a92f` | `5a9d90a` | S | current/baseline | S/current |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1.26.4 | scalar (µs) | 2.248 | 2.812 | 2.840 | 1.267x | 1.005x |
| 1.26.4 | 0-d (µs) | 0.696 | 1.223 | 1.215 | 1.754x | 0.994x |
| 1.26.4 | empty (µs) | 0.488 | 1.057 | 1.056 | 2.165x | 0.996x |
| 1.26.4 | contiguous (ns) | 0.704 | 0.337 | 0.339 | 0.576x | 0.996x |
| 1.26.4 | strided (ns) | 0.723 | 3.893 | 3.897 | 5.508x | 1.000x |
| 1.26.4 | broadcast (ns) | 1.307 | 3.200 | 3.199 | 2.447x | 1.000x |
| 2.4.6 | scalar (µs) | 1.566 | 2.132 | 2.124 | 1.368x | 0.998x |
| 2.4.6 | 0-d (µs) | 0.657 | 1.146 | 1.145 | 1.740x | 1.003x |
| 2.4.6 | empty (µs) | 0.475 | 1.012 | 1.007 | 2.133x | 0.999x |
| 2.4.6 | contiguous (ns) | 0.704 | 0.339 | 0.337 | 0.573x | 0.998x |
| 2.4.6 | strided (ns) | 0.705 | 3.955 | 3.952 | 6.366x | 1.001x |
| 2.4.6 | broadcast (ns) | 1.267 | 3.199 | 3.200 | 3.071x | 1.001x |

Thus the contiguous improvement remains real, the small-call and severe
strided/broadcast tradeoff remains, and the prototype provides no repeatable
speedup rather than a gain that should be excused as noise. Explicit
`dtype=bool`, all-Boolean signature, reusable-`out`, `where`, and native
bool/bool controls show the same candidate/current near-unity pattern. Fresh
31-cycle import groups found no meaningful import change: candidate-minus-
current internal deltas were +0.072/-0.015 ms on NumPy 1.26.4 and
-0.058/+0.056 ms on NumPy 2.4.6 for total/post-NumPy imports, respectively.
A fresh 288-case current reduction campaign again found direct custom
accumulate close to explicit materialization (contiguous M/C medians
0.9991-0.9995; reverse medians near 1.0 apart from one host outlier), with all
24 empty identities correct. This is current/native evidence, not an old/new
claim against the broken `300a92f` accumulation path. Tracemalloc measured the
same output-net allocation on baseline/current/prototype and only about 9.3
KiB additional peak for current contiguous/strided calls, consistent with a
small conversion buffer rather than a full-output temporary; it does not
establish allocation volume as the root cause. Full raw timing, allocation,
build, and final archive evidence is recorded in the round-6 performance-fix
report. No Q/D optimization or throughput guarantee is added.

The round-2 performance review measured `(64,1024)` quantization/dequantization
at 0.238299/0.0555576 seconds on the local AArch64 host. Its all-group
vectorization prototype showed 112.1x/37.9x speedups, but also 4.69x/6.79x peak
memory growth and a 22% single-group dequantization regression. The prototype
was not adopted: future optimization requires bounded group/column blocks, a
small-group fallback, exact finite/nonfinite/raw/axis/empty parity, and fresh
memory/timing measurements. These are host NumPy measurements, not NPU/device
results, and the specification has no throughput requirement. The round-3
review's temporary adaptive16K candidate measured 98.6-100.7x quantization and
45.8-46.0x dequantization speedups on large full groups on that host, with
1.90x/2.60x current peak allocations at 65,536 values and a single-unit
fallback. It was not adopted in this correctness wave. Any future optimization
must be independently scoped, preserve exact operation order and full parity,
and be validated on both architectures and supported NumPy versions; no
throughput or device-performance guarantee exists.

The final non-finite contract accepts +Inf/-Inf and post-float32 raw canonical
quiet NaNs `0x7FC00000`/`0xFFC00000`; affected groups and public NaN-scale
dequantization emit `0x7FC00000`. Every other post-float32 NaN encoding is
rejected with `ValueError` before quantization without input mutation because
official noncanonical payloads cannot fit the raw E6M2-scale/S1P2-element
model.

The multi-angle review findings are addressed locally, but the external
final-SHA dual-architecture release dry run remains pending; no external CI
success or final merge clearance is claimed. No TTK/GE/ACL integration, ACL
42/43 mapping, HiFloat4 hardware execution, or physically 4.5-bit typed host
storage is claimed.
