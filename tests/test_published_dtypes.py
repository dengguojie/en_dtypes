# Copyright 2026 The en_dtypes Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import pytest

import en_dtypes as en


DTYPES_WITH_BITS = [
    (en.float4_e2m1, 4),
    (en.float4_e1m2, 4),
    (en.float6_e2m3, 6),
    (en.float6_e3m2, 6),
    (en.float8_e8m0, 8),
    (en.hifloat8, 8),
]


@pytest.mark.parametrize("dtype,bits", DTYPES_WITH_BITS)
def test_comparisons_match_float64(dtype, bits):
  codes = np.arange(1 << bits, dtype=np.uint8)
  values = codes.view(dtype)
  floats = values.astype(np.float64)
  for op in (np.less, np.less_equal, np.greater,
             np.greater_equal, np.equal, np.not_equal):
    np.testing.assert_array_equal(
        op(values[:, None], values[None, :]),
        op(floats[:, None], floats[None, :]),
        err_msg=f"{dtype.__name__}: {op.__name__}",
    )


@pytest.mark.parametrize("dtype,bits", [
    (en.float8_e8m0, 8),
    (en.hifloat8, 8),
])
def test_finite_sort_matches_float64(dtype, bits):
  codes = np.arange(1 << bits, dtype=np.uint8)
  values = codes.view(dtype)
  floats = values.astype(np.float64)
  finite = np.isfinite(floats)
  shuffled = np.random.default_rng(0).permutation(values[finite])
  np.testing.assert_array_equal(
      np.sort(shuffled).astype(np.float64), np.sort(floats[finite]))


def _as_code(value, dtype):
  return int(np.asarray(value, dtype=dtype).reshape(1).view(np.uint8)[0])


def _check_wide_cast(dtype, value, expected_code, source_dtype):
  source = source_dtype(value)
  scalar = dtype(source)
  array = np.array([source], dtype=source_dtype).astype(dtype)
  zero_dim = np.array(source, dtype=source_dtype).astype(dtype)
  assert _as_code(scalar, dtype) == expected_code
  assert _as_code(array, dtype) == expected_code
  assert _as_code(zero_dim, dtype) == expected_code


def _check_float64_cast(dtype, value, expected_code):
  _check_wide_cast(dtype, value, expected_code, np.float64)


MIDPOINT_CASES = [
    (en.float4_e2m1, 1.25, 0x02, 0x02, 0x03),
    (en.float4_e1m2, 1.125, 0x04, 0x04, 0x05),
    (en.float6_e2m3, 1.0625, 0x08, 0x08, 0x09),
    (en.float6_e3m2, 1.125, 0x0C, 0x0C, 0x0D),
    (en.hifloat8, 1.0625, 0x08, 0x09, 0x09),
]


@pytest.mark.parametrize("dtype,midpoint,below_code,midpoint_code,above_code",
                         MIDPOINT_CASES)
def test_float64_cast_preserves_midpoint_side(
    dtype, midpoint, below_code, midpoint_code, above_code):
  below = np.nextafter(np.float64(midpoint), np.float64(0.0))
  above = np.nextafter(np.float64(midpoint), np.float64(np.inf))
  _check_float64_cast(dtype, below, below_code)
  _check_float64_cast(dtype, midpoint, midpoint_code)
  _check_float64_cast(dtype, above, above_code)


@pytest.mark.parametrize("dtype,midpoint,below_code,midpoint_code,above_code", [
    (en.float4_e2m1, 0.25, 0x00, 0x00, 0x01),
    (en.float4_e1m2, 0.125, 0x00, 0x00, 0x01),
    (en.float6_e2m3, 0.0625, 0x00, 0x00, 0x01),
    (en.float6_e3m2, 0.03125, 0x00, 0x00, 0x01),
    (en.hifloat8, 2.0**-23, 0x00, 0x01, 0x01),
])
def test_float64_cast_preserves_subnormal_midpoint_side(
    dtype, midpoint, below_code, midpoint_code, above_code):
  below = np.nextafter(np.float64(midpoint), np.float64(0.0))
  above = np.nextafter(np.float64(midpoint), np.float64(np.inf))
  _check_float64_cast(dtype, below, below_code)
  _check_float64_cast(dtype, midpoint, midpoint_code)
  _check_float64_cast(dtype, above, above_code)


@pytest.mark.parametrize(
    "dtype,midpoint,below_code,midpoint_code,above_code",
    MIDPOINT_CASES + [(en.float8_e8m0, 1.5, 0x7F, 0x80, 0x80)])
def test_longdouble_scalar_array_and_zero_dim_casts_match(
    dtype, midpoint, below_code, midpoint_code, above_code):
  midpoint = np.longdouble(midpoint)
  inputs = (
      (np.nextafter(midpoint, np.longdouble(0.0)), below_code),
      (midpoint, midpoint_code),
      (np.nextafter(midpoint, np.longdouble(np.inf)), above_code),
  )
  for source, expected_code in inputs:
    with np.errstate(all="ignore"):
      _check_wide_cast(dtype, source, expected_code, np.longdouble)


def test_e8m0_float32_cast_matches_ai_hardware():
  minimum = 2.0**-127
  maximum = 2.0**127
  values = np.array([
      0.0, -0.0, 1.0, 1.25, 1.5, 1.75, 2.5, 3.0, 3.5,
      -1.0, -1.5, np.nan, np.inf, -np.inf,
      minimum, minimum * 0.75, minimum * 1.49, minimum * 1.5,
      maximum, maximum * 1.49, maximum * 1.5,
  ], dtype=np.float32)
  # Common H800 CUDA, PyTorch CPU and new-CANN Ascend950 results.
  expected = np.array([
      0x00, 0x00, 0x7F, 0x7F, 0x80, 0x80, 0x80, 0x81, 0x81,
      0x7F, 0x80, 0xFF, 0xFF, 0xFF,
      0x00, 0x00, 0x01, 0x01, 0xFE, 0xFE, 0xFF,
  ], dtype=np.uint8)
  actual = values.astype(en.float8_e8m0).view(np.uint8)
  np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("value,expected_code", [
    (np.nextafter(np.float64(2.0), np.float64(0.0)), 0x80),
    (2.0, 0x80),
    (np.nextafter(np.float64(1.5), np.float64(0.0)), 0x7F),
    (1.5, 0x80),
    (np.nextafter(np.float64(1.5), np.float64(2.0)), 0x80),
    (np.nextafter(np.float64(3.0), np.float64(0.0)), 0x80),
    (3.0, 0x81),
    (np.nextafter(np.float64(3.0), np.float64(4.0)), 0x81),
    (np.nextafter(np.float64(2.0**-127), np.float64(0.0)), 0x00),
    (2.0**-127, 0x00),
    (np.nextafter(np.float64(2.0**-127), np.float64(np.inf)), 0x01),
    (np.nextafter(np.float64(1.5 * 2.0**127), np.float64(0.0)), 0xFE),
    (1.5 * 2.0**127, 0xFF),
    (np.nextafter(np.float64(1.5 * 2.0**127), np.float64(np.inf)), 0xFF),
    (np.nextafter(np.float64(2.0**128), np.float64(0.0)), 0xFF),
    (2.0**128, 0xFF),
    (-1.5, 0x80),
    (0.0, 0x00),
])
def test_float64_e8m0_cast_rounds_without_double_rounding(value, expected_code):
  with np.errstate(over="ignore"):
    _check_float64_cast(en.float8_e8m0, value, expected_code)


@pytest.mark.parametrize("dtype,bits", DTYPES_WITH_BITS)
def test_logical_ufuncs_match_float64(dtype, bits):
  codes = np.arange(1 << bits, dtype=np.uint8)
  values = codes.view(dtype)
  floats = values.astype(np.float64)
  np.testing.assert_array_equal(np.logical_not(values), np.logical_not(floats))
  for op in (np.logical_and, np.logical_or, np.logical_xor):
    np.testing.assert_array_equal(
        op(values[:, None], values[None, :]),
        op(floats[:, None], floats[None, :]),
        err_msg=f"{dtype.__name__}: {op.__name__}",
    )


E8M0_MIXED_LOGICAL_CHARS = "?bBhHiIlLqQefdgFDG"
E8M0_LOGICAL_OPERATIONS = (np.logical_and, np.logical_or, np.logical_xor)


def _e8m0_logical_operand(raw_value, source_char, form):
  if form == "scalar":
    return np.asarray(raw_value, dtype=source_char)[()]
  if form == "zero_dim":
    return np.asarray(raw_value, dtype=source_char)
  return np.asarray([raw_value], dtype=source_char)


def _check_e8m0_mixed_logical(custom, other, op, order, message, **kwargs):
  custom_truth = np.ones(np.asarray(custom).shape, dtype=bool)
  other_truth = np.asarray(other).astype(bool)
  expected = op(custom_truth, other_truth)
  left, right = ((custom, other) if order == "custom-left" else
                 (other, custom))
  actual = op(left, right, **kwargs)
  detail = f"{message}: {op.__name__} {order}"
  assert np.asarray(actual).dtype == np.dtype(bool), detail
  assert np.asarray(actual).shape == np.asarray(expected).shape, detail
  np.testing.assert_array_equal(actual, expected, err_msg=detail)
  return actual


@pytest.mark.parametrize("form", ["scalar", "zero_dim", "shaped"])
@pytest.mark.parametrize("explicit_dtype", [False, True])
def test_e8m0_mixed_logical_operations_use_original_truth_values(
    form, explicit_dtype):
  values = np.arange(256, dtype=np.uint8).view(en.float8_e8m0)
  operands = [
      ("python_bool", None, False, True),
      ("python_int", None, 0, 1),
      ("python_float", None, 0.0, 1.0),
      ("python_complex", None, 0j, 1j),
  ]
  operands += [
      (np.dtype(source_char).name, source_char, 0, 1j if
       np.dtype(source_char).kind == "c" else 1)
      for source_char in E8M0_MIXED_LOGICAL_CHARS
  ]
  kwargs = {"dtype": np.bool_} if explicit_dtype else {}
  for label, source_char, false_value, true_value in operands:
    if source_char is None and form != "scalar":
      continue
    for raw_value in (false_value, true_value):
      if source_char is None:
        other = raw_value
      else:
        other = _e8m0_logical_operand(raw_value, source_char, form)
      message = f"{form} {label}={raw_value} explicit_dtype={explicit_dtype}"
      for op in E8M0_LOGICAL_OPERATIONS:
        for order in ("custom-left", "custom-right"):
          _check_e8m0_mixed_logical(
              values, other, op, order, message, **kwargs)


def _e8m0_native_special_values(source_char):
  source_dtype = np.dtype(source_char)
  source_type = source_dtype.type
  if source_dtype.kind == "f":
    minimum = np.nextafter(source_type(0), source_type(1), dtype=source_dtype)
    return [
        source_type(2.0**-48), minimum, source_type(-0.0),
        source_type(np.nan), source_type(np.inf), source_type(-np.inf),
    ]
  if source_dtype.kind != "c":
    return []

  real_dtype = np.empty((), dtype=source_dtype).real.dtype
  real_type = real_dtype.type
  minimum = np.nextafter(real_type(0), real_type(1), dtype=real_dtype)

  def make_complex(real=0.0, imaginary=0.0):
    value = np.zeros((), dtype=source_dtype)
    value.real = real
    value.imag = imaginary
    return value[()]

  return [
      make_complex(2.0**-160), make_complex(imaginary=2.0**-160),
      make_complex(minimum), make_complex(imaginary=minimum),
      make_complex(-0.0, -0.0), make_complex(np.nan),
      make_complex(imaginary=np.nan), make_complex(np.inf),
      make_complex(imaginary=np.inf),
  ]


@pytest.mark.parametrize("form", ["scalar", "zero_dim", "shaped"])
@pytest.mark.parametrize("explicit_dtype", [False, True])
def test_e8m0_native_special_values_never_demote_before_truth(
    form, explicit_dtype):
  value = np.array([0x7F], dtype=np.uint8).view(en.float8_e8m0)
  kwargs = {"dtype": np.bool_} if explicit_dtype else {}
  with np.errstate(all="ignore"):
    for source_char in "efdgFDG":
      for raw_value in _e8m0_native_special_values(source_char):
        other = _e8m0_logical_operand(raw_value, source_char, form)
        message = (f"{form} {source_char}={raw_value} "
                   f"explicit_dtype={explicit_dtype}")
        for op in E8M0_LOGICAL_OPERATIONS:
          for order in ("custom-left", "custom-right"):
            _check_e8m0_mixed_logical(
                value, other, op, order, message, **kwargs)


@pytest.mark.parametrize("explicit_dtype", [False, True])
def test_e8m0_python_special_scalars_never_demote_before_truth(explicit_dtype):
  value = np.array([0x7F], dtype=np.uint8).view(en.float8_e8m0)
  operands = [
      2.0**-48, np.nextafter(0.0, 1.0), -0.0, np.nan, np.inf, -np.inf,
      complex(2.0**-160, 0), complex(0, 2.0**-160),
      complex(np.nan, 0), complex(0, np.nan),
      complex(np.inf, 0), complex(0, np.inf),
  ]
  kwargs = {"dtype": np.bool_} if explicit_dtype else {}
  for other in operands:
    message = f"python={other} explicit_dtype={explicit_dtype}"
    for op in E8M0_LOGICAL_OPERATIONS:
      for order in ("custom-left", "custom-right"):
        _check_e8m0_mixed_logical(
            value, other, op, order, message, **kwargs)


@pytest.mark.parametrize("other_form", ["scalar", "zero_dim", "shaped"])
def test_e8m0_custom_scalars_cover_every_builtin_dtype_character(other_form):
  values = np.arange(256, dtype=np.uint8).view(en.float8_e8m0)
  for code in (0x00, 0xFF):
    custom = values[code]
    for source_char in E8M0_MIXED_LOGICAL_CHARS:
      raw_value = 1j if np.dtype(source_char).kind == "c" else 1
      other = _e8m0_logical_operand(raw_value, source_char, other_form)
      message = f"custom-scalar={code:#x} {other_form} {source_char}"
      for op in E8M0_LOGICAL_OPERATIONS:
        for order in ("custom-left", "custom-right"):
          for kwargs in ({}, {"dtype": np.bool_}):
            _check_e8m0_mixed_logical(
                custom, other, op, order, message, **kwargs)


def test_e8m0_mixed_logical_strided_out_and_boolean_signature():
  custom = np.array([0x7F, 0xFF] * 4, dtype=np.uint8).view(en.float8_e8m0)[::2]
  other = np.array([
      0j, 99j, complex(0, 2.0**-160), 99j,
      complex(2.0**-160, 0), 99j, -0.0, 99j,
  ], dtype=np.complex128)[::2]
  for op in E8M0_LOGICAL_OPERATIONS:
    for order in ("custom-left", "custom-right"):
      for kwargs in (
          {}, {"dtype": np.bool_},
          {"signature": (np.bool_, np.bool_, np.bool_)},
      ):
        out_storage = np.array([False, True] * 4, dtype=bool)
        out = out_storage[::2]
        untouched = np.ones(8, dtype=bool)
        untouched[::2] = False
        actual = _check_e8m0_mixed_logical(
            custom, other, op, order, "nonuniform strides", out=out, **kwargs)
        assert actual is out
        np.testing.assert_array_equal(out_storage[untouched], True)


def test_e8m0_same_dtype_logical_operations_cover_every_code_pair():
  values = np.arange(256, dtype=np.uint8).view(en.float8_e8m0)
  expected = {
      np.logical_and: np.ones((256, 256), dtype=bool),
      np.logical_or: np.ones((256, 256), dtype=bool),
      np.logical_xor: np.zeros((256, 256), dtype=bool),
  }
  for op, expected_truth in expected.items():
    for kwargs in ({}, {"dtype": np.bool_}):
      actual = op(values[:, None], values[None, :], **kwargs)
      assert actual.dtype == np.dtype(bool)
      np.testing.assert_array_equal(actual, expected_truth, err_msg=op.__name__)
  for left, right in (
      (values[0], values[-1]),
      (values[:1].reshape(()), values[-1:].reshape(())),
      (values[:1], values[-1:]),
  ):
    for op, expected_truth in (
        (np.logical_and, True), (np.logical_or, True),
        (np.logical_xor, False),
    ):
      for kwargs in ({}, {"dtype": np.bool_}):
        actual = op(left, right, **kwargs)
        assert np.asarray(actual).dtype == np.dtype(bool)
        np.testing.assert_array_equal(actual, expected_truth)


@pytest.mark.parametrize("dtype,bits", DTYPES_WITH_BITS)
def test_truthiness_apis_match_float64(dtype, bits):
  codes = np.arange(1 << bits, dtype=np.uint8)
  values = codes.view(dtype)
  floats = values.astype(np.float64)
  expected = [bool(value) for value in floats]
  assert [bool(value) for value in values] == expected
  assert [bool(np.asarray(value, dtype=dtype)) for value in values] == expected
  np.testing.assert_array_equal(values.astype(np.bool_), floats.astype(np.bool_))
  assert np.count_nonzero(values) == np.count_nonzero(floats)
  np.testing.assert_array_equal(np.flatnonzero(values), np.flatnonzero(floats))


def test_e8m0_scalar_equality_matches_raw_encoding_semantics():
  values = np.arange(256, dtype=np.uint8).view(en.float8_e8m0)
  for i, left in enumerate(values):
    for j, right in enumerate(values):
      expected = i == j and i != 0xFF
      assert (left == right) == expected
      assert (left != right) == (not expected)


def test_e8m0_unary_negative_returns_nan_for_every_encoding():
  values = np.arange(256, dtype=np.uint8).view(en.float8_e8m0)
  negative = np.negative(values)
  np.testing.assert_array_equal(
      negative.view(np.uint8), np.full(256, 0xFF, dtype=np.uint8))


def test_e8m0_sort_moves_initial_nan_to_end():
  values = np.array([0xFF, 0x7F, 0x80, 0x00],
                    dtype=np.uint8).view(en.float8_e8m0)
  np.testing.assert_array_equal(
      np.sort(values).view(np.uint8),
      np.array([0x00, 0x7F, 0x80, 0xFF], dtype=np.uint8))


@pytest.mark.parametrize("dtype,bits", DTYPES_WITH_BITS)
def test_sort_matches_float64_including_nan(dtype, bits):
  codes = np.arange(1 << bits, dtype=np.uint8)
  values = codes.view(dtype)
  floats = values.astype(np.float64)
  shuffled = np.random.default_rng(1).permutation(values)
  np.testing.assert_array_equal(
      np.sort(shuffled).astype(np.float64), np.sort(floats))
