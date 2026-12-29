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

from decimal import Decimal
from fractions import Fraction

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


LOGICAL_REDUCTION_DTYPES = (en.float8_e6m2fnu, en.float8_e8m0)
LOGICAL_CASTING_RULES = ("no", "equiv", "safe", "same_kind", "unsafe")
LOGICAL_RESOLUTION_FORMS = ("default", "dtype", "output_signature",
                            "bool_signature")


def _logical_resolution_kwargs(form, casting):
  kwargs = {"casting": casting}
  if form == "dtype":
    kwargs["dtype"] = np.bool_
  elif form == "output_signature":
    kwargs["signature"] = (None, None, np.bool_)
  elif form == "bool_signature":
    kwargs["signature"] = (np.bool_, np.bool_, np.bool_)
  return kwargs


def _logical_bool_operands(dtype, form):
  if form == "scalar":
    return (np.asarray([0xFF], dtype=np.uint8).view(dtype)[0],
            np.bool_(True))
  if form == "zero_dim":
    return (np.asarray([0x7F], dtype=np.uint8).view(dtype).reshape(()),
            np.asarray(False, dtype=bool))
  if form == "empty":
    return (np.empty(0, dtype=np.uint8).view(dtype),
            np.empty(0, dtype=bool))
  if form == "array_python_scalar":
    return (np.array([0x00, 0x01, 0x7F, 0xFF], dtype=np.uint8).view(dtype),
            True)
  if form == "broadcast":
    return (np.array([0x00, 0xFF], dtype=np.uint8).view(dtype)[:, None],
            np.array([[False, True]], dtype=bool))

  other = np.array([False, True, False, True], dtype=bool)
  if form == "contiguous":
    custom = np.array(
        [0x00, 0x01, 0x7F, 0xFF], dtype=np.uint8).view(dtype)
  elif form == "strided":
    custom = np.array(
        [0x00, 0x80, 0x01, 0x81, 0xC0, 0xFE, 0x7F, 0xFF],
        dtype=np.uint8).view(dtype)[::-2]
    other = np.array(
        [False, True, True, False, False, True, True, False],
        dtype=bool)[::2]
  else:
    raise ValueError(form)
  return custom, other


def _check_logical_bool_result(actual, expected, detail):
  assert np.asarray(actual).dtype == np.dtype(bool), detail
  assert np.asarray(actual).shape == np.asarray(expected).shape, detail
  np.testing.assert_array_equal(actual, expected, err_msg=detail)


@pytest.mark.parametrize("dtype", LOGICAL_REDUCTION_DTYPES)
@pytest.mark.parametrize("op", E8M0_LOGICAL_OPERATIONS)
@pytest.mark.parametrize("casting", LOGICAL_CASTING_RULES)
def test_logical_bool_casting_signatures_and_layouts(dtype, op, casting):
  forms = ("scalar", "zero_dim", "empty", "contiguous", "strided",
           "broadcast", "array_python_scalar")
  for form in forms:
    custom, other = _logical_bool_operands(dtype, form)
    expected = op(custom.astype(bool), np.asarray(other).astype(bool),
                  casting="unsafe")
    for resolution in LOGICAL_RESOLUTION_FORMS:
      kwargs = _logical_resolution_kwargs(resolution, casting)
      for order in ("custom-left", "custom-right"):
        left, right = ((custom, other) if order == "custom-left" else
                       (other, custom))
        detail = (f"{op.__name__} {dtype.__name__} {form} {resolution} "
                  f"{casting} {order}")
        if casting == "no":
          try:
            actual = op(left, right, **kwargs)
          except np.core._exceptions.UFuncTypeError:
            # NumPy may reject custom-to-bool conversion under `no` on some
            # versions. Newer resolvers may allow the exact descriptor path.
            continue
          _check_logical_bool_result(actual, expected, detail)
          continue
        actual = op(left, right, **kwargs)
        _check_logical_bool_result(actual, expected, detail)

        if form != "strided":
          continue
        storage = np.array([False, True] * 4, dtype=bool)
        expected_storage = storage.copy()
        out = storage[::2]
        expected_out = expected_storage[::2]
        where = np.array([True, False, True, False], dtype=bool)
        expected_with_out = op(
            custom.astype(bool), other.astype(bool), out=expected_out,
            where=where)
        actual_with_out = op(left, right, out=out, where=where, **kwargs)
        assert actual_with_out is out, detail
        assert expected_with_out is expected_out, detail
        np.testing.assert_array_equal(storage, expected_storage, err_msg=detail)


@pytest.mark.parametrize("dtype", LOGICAL_REDUCTION_DTYPES)
@pytest.mark.parametrize("op", E8M0_LOGICAL_OPERATIONS)
def test_logical_bool_byteorder_requests_keep_native_semantics(dtype, op):
  custom = np.array([0x00, 0xFF], dtype=np.uint8).view(dtype)
  for byteorder in (">", "<", "S"):
    # NumPy Boolean is one byte and has no distinct non-native-endian variant.
    other_dtype = np.dtype(np.bool_).newbyteorder(byteorder)
    assert other_dtype.byteorder == "|"
    assert other_dtype.isnative
    other = np.array([False, True], dtype=other_dtype)
    expected = op(custom.astype(bool), other.astype(bool))
    for left, right in ((custom, other), (other, custom)):
      actual = op(left, right, dtype=np.bool_)
      _check_logical_bool_result(
          actual, expected, f"{op.__name__} byteorder={byteorder}")


def _strided_boolean_output(size, stride):
  storage = np.array([False, True] * size, dtype=bool)
  out = storage[::stride]
  untouched = np.ones(storage.size, dtype=bool)
  untouched[::stride] = False
  before = storage.copy()
  assert out.shape == (size,)
  return storage, out, untouched, before


def _check_strided_output(storage, out, untouched, before, actual, expected):
  assert actual is out
  assert actual.dtype == np.dtype(bool)
  np.testing.assert_array_equal(actual, expected)
  np.testing.assert_array_equal(storage[untouched], before[untouched])


@pytest.mark.parametrize("dtype", LOGICAL_REDUCTION_DTYPES)
@pytest.mark.parametrize("op", E8M0_LOGICAL_OPERATIONS)
@pytest.mark.parametrize("explicit_dtype", [False, True])
def test_logical_accumulate_matches_boolean_oracle(dtype, op, explicit_dtype):
  kwargs = {"dtype": np.bool_} if explicit_dtype else {}
  base = np.array([0x00, 0x01, 0xC0, 0xFF], dtype=np.uint8).view(dtype)
  for length in (0, 1, 4):
    values = base[:length]
    variants = [values]
    if length == 4:
      interleaved = np.array(
          [0x00, 0x80, 0x01, 0x81, 0xC0, 0xFE, 0xFF, 0x7F],
          dtype=np.uint8).view(dtype)
      variants.extend([values[::-1], interleaved[::2], interleaved[::-2]])
    for value in variants:
      np.testing.assert_array_equal(
          value.astype(bool), np.ones(value.shape, dtype=bool))
      expected = op.accumulate(value.astype(bool))
      actual = op.accumulate(value, **kwargs)
      assert actual.dtype == np.dtype(bool)
      np.testing.assert_array_equal(actual, expected)
      for stride in (2, -2):
        storage, out, untouched, before = _strided_boolean_output(length, stride)
        with_out = op.accumulate(value, out=out, **kwargs)
        _check_strided_output(
            storage, out, untouched, before, with_out, expected)


@pytest.mark.parametrize("dtype", LOGICAL_REDUCTION_DTYPES)
@pytest.mark.parametrize("op", E8M0_LOGICAL_OPERATIONS)
@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("explicit_dtype", [False, True])
def test_logical_accumulate_multidimensional_axes(
    dtype, op, axis, explicit_dtype):
  kwargs = {"dtype": np.bool_} if explicit_dtype else {}
  values = np.array([
      0x00, 0x01, 0xC0, 0xFF, 0x80, 0xFE, 0x7F, 0x02,
      0x03, 0x04, 0x05, 0x06,
  ], dtype=np.uint8).view(dtype).reshape(2, 2, 3)
  expected = op.accumulate(values.astype(bool), axis=axis)
  actual = op.accumulate(values, axis=axis, **kwargs)
  assert actual.dtype == np.dtype(bool)
  np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", LOGICAL_REDUCTION_DTYPES)
@pytest.mark.parametrize("op", E8M0_LOGICAL_OPERATIONS)
@pytest.mark.parametrize("explicit_dtype", [False, True])
def test_logical_reduceat_matches_boolean_oracle(dtype, op, explicit_dtype):
  kwargs = {"dtype": np.bool_} if explicit_dtype else {}
  values = np.array(
      [0x00, 0x01, 0xC0, 0xFF, 0x80, 0xFE], dtype=np.uint8).view(dtype)
  for indices in ([0, 2, 2, 5], [3, 1, 1, 4], []):
    indices = np.asarray(indices, dtype=np.intp)
    expected = op.reduceat(values.astype(bool), indices)
    actual = op.reduceat(values, indices, **kwargs)
    assert actual.dtype == np.dtype(bool)
    np.testing.assert_array_equal(actual, expected)
    for stride in (2, -2):
      storage, out, untouched, before = _strided_boolean_output(
          indices.size, stride)
      with_out = op.reduceat(values, indices, out=out, **kwargs)
      _check_strided_output(
          storage, out, untouched, before, with_out, expected)


@pytest.mark.parametrize("dtype", LOGICAL_REDUCTION_DTYPES)
@pytest.mark.parametrize("op", E8M0_LOGICAL_OPERATIONS)
@pytest.mark.parametrize("axis", [0, -1])
@pytest.mark.parametrize("explicit_dtype", [False, True])
def test_logical_reduceat_multidimensional_axes(
    dtype, op, axis, explicit_dtype):
  kwargs = {"dtype": np.bool_} if explicit_dtype else {}
  values = np.array([
      0x00, 0x01, 0xC0, 0xFF, 0x80, 0xFE, 0x7F, 0x02,
  ], dtype=np.uint8).view(dtype).reshape(2, 4)
  indices = np.array([0, 1, 1, 3] if axis == -1 else [0, 1, 1],
                     dtype=np.intp)
  expected = op.reduceat(values.astype(bool), indices, axis=axis)
  actual = op.reduceat(values, indices, axis=axis, **kwargs)
  assert actual.dtype == np.dtype(bool)
  np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", LOGICAL_REDUCTION_DTYPES)
@pytest.mark.parametrize("op", E8M0_LOGICAL_OPERATIONS)
@pytest.mark.parametrize("explicit_dtype", [False, True])
def test_logical_empty_reduce_identities_and_ordinary_reduce(
    dtype, op, explicit_dtype):
  kwargs = {"dtype": np.bool_} if explicit_dtype else {}
  empty = np.array([], dtype=np.uint8).view(dtype)
  expected_identity = op.reduce(empty.astype(bool))
  identity = op.reduce(empty, **kwargs)
  assert np.asarray(identity).dtype == np.dtype(bool)
  np.testing.assert_array_equal(identity, expected_identity)
  assert bool(identity) == (op is np.logical_and)

  values = np.array([0x00, 0x01, 0xC0, 0xFF], dtype=np.uint8).view(dtype)
  for value in (values, values[::-1]):
    expected = op.reduce(value.astype(bool))
    actual = op.reduce(value, **kwargs)
    assert np.asarray(actual).dtype == np.dtype(bool)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", LOGICAL_REDUCTION_DTYPES)
@pytest.mark.parametrize("op", E8M0_LOGICAL_OPERATIONS)
def test_logical_reduce_initial_where_and_strided_out(dtype, op):
  values = np.array(
      [0x00, 0x01, 0xC0, 0xFF], dtype=np.uint8).view(dtype)
  variants = (values, values[::-1], np.tile(values, 2)[::2])
  for value in variants:
    initial_options = ({}, {"initial": False}, {"initial": True},
                       {"initial": value[0]})
    masks = (None, np.array([True, False, True, False]),
             np.zeros(value.shape, dtype=bool))
    for explicit_kwargs in ({}, {"dtype": np.bool_}):
      for initial_kwargs in initial_options:
        for where in masks:
          kwargs = dict(explicit_kwargs)
          expected_kwargs = dict(explicit_kwargs)
          kwargs.update(initial_kwargs)
          expected_kwargs.update(initial_kwargs)
          if "initial" in expected_kwargs:
            expected_kwargs["initial"] = bool(expected_kwargs["initial"])
          if where is not None:
            kwargs["where"] = where
            expected_kwargs["where"] = where
          expected = op.reduce(value.astype(bool), **expected_kwargs)
          actual = op.reduce(value, **kwargs)
          _check_logical_bool_result(
              actual, expected,
              f"{op.__name__}.reduce {kwargs} initial={initial_kwargs}")

  matrix = np.array(
      [0x00, 0x01, 0xC0, 0xFF, 0x80, 0xFE, 0x7F, 0x02],
      dtype=np.uint8).view(dtype).reshape(2, 4)
  where = np.arange(matrix.size).reshape(matrix.shape) % 3 != 0
  for value in (matrix, matrix[::-1], matrix[:, ::-1]):
    for axis in (0, 1, -1):
      out_size = value.shape[1] if axis == 0 else value.shape[0]
      for explicit_kwargs in ({}, {"dtype": np.bool_}):
        storage = np.array([False, True] * out_size, dtype=bool)
        expected_storage = storage.copy()
        out = storage[::2]
        expected_out = expected_storage[::2]
        expected = op.reduce(
            value.astype(bool), axis=axis, initial=True, where=where,
            out=expected_out, **explicit_kwargs)
        actual = op.reduce(
            value, axis=axis, initial=True, where=where, out=out,
            **explicit_kwargs)
        assert actual is out
        assert expected is expected_out
        np.testing.assert_array_equal(storage, expected_storage)


@pytest.mark.parametrize("dtype", LOGICAL_REDUCTION_DTYPES)
@pytest.mark.parametrize("op", E8M0_LOGICAL_OPERATIONS)
def test_logical_reduceat_additional_indices_match_boolean(dtype, op):
  values = np.array(
      [0x00, 0x01, 0xC0, 0xFF, 0x80, 0xFE], dtype=np.uint8).view(dtype)
  for indices in ([-1, 0, -1], [5, 6], [7]):
    indices = np.asarray(indices, dtype=np.intp)
    for kwargs in ({}, {"dtype": np.bool_}):
      try:
        expected = op.reduceat(values.astype(bool), indices)
      except Exception as error:
        with pytest.raises(type(error)):
          op.reduceat(values, indices, **kwargs)
        continue
      actual = op.reduceat(values, indices, **kwargs)
      _check_logical_bool_result(actual, expected, op.__name__)


@pytest.mark.parametrize("dtype", LOGICAL_REDUCTION_DTYPES)
@pytest.mark.parametrize("op", E8M0_LOGICAL_OPERATIONS)
def test_accumulate_reduceat_reject_initial_where_like_native(dtype, op):
  values = np.array([0x00, 0xFF], dtype=np.uint8).view(dtype)
  for method in ("accumulate", "reduceat"):
    for kwargs in ({"initial": True},
                   {"where": np.array([True, False])}):
      with pytest.raises(TypeError):
        if method == "accumulate":
          op.accumulate(values.astype(bool), **kwargs)
        else:
          op.reduceat(values.astype(bool), [0, 1], **kwargs)
      with pytest.raises(TypeError):
        if method == "accumulate":
          op.accumulate(values, **kwargs)
        else:
          op.reduceat(values, [0, 1], **kwargs)


@pytest.mark.parametrize("dtype,codes", [
    (en.hifloat8, [0x00, 0x3C, 0x7C, 0xFF]),
    (en.float4_e1m2, [0x00, 0x04, 0x08, 0x0F]),
    (np.float32, [0.0, 1.0, np.nan, -0.0]),
])
def test_logical_accumulation_non_target_peer_controls(dtype, codes):
  values = np.asarray(codes, dtype=dtype)
  for op in E8M0_LOGICAL_OPERATIONS:
    for kwargs in ({}, {"dtype": np.bool_}):
      expected = op.accumulate(values.astype(bool))
      actual = op.accumulate(values, **kwargs)
      assert actual.dtype == np.dtype(bool)
      np.testing.assert_array_equal(actual, expected)
      indices = np.array([0, 2, 2], dtype=np.intp)
      expected = op.reduceat(values.astype(bool), indices)
      actual = op.reduceat(values, indices, **kwargs)
      assert actual.dtype == np.dtype(bool)
      np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", LOGICAL_REDUCTION_DTYPES)
@pytest.mark.parametrize("op", E8M0_LOGICAL_OPERATIONS)
def test_logical_mixed_explicit_signature_and_outer_unchanged(dtype, op):
  custom = np.array([0x00, 0xFF], dtype=np.uint8).view(dtype)
  other = np.array([False, True], dtype=bool)
  for order in ("custom-left", "custom-right"):
    left, right = ((custom, other) if order == "custom-left" else
                   (other, custom))
    expected = op(left.astype(bool), right.astype(bool))
    if not hasattr(op, "_resolve_dtypes_and_context"):
      continue
    resolved = op._resolve_dtypes_and_context(
        (left.dtype, right.dtype, None))[0]
    assert resolved == (np.dtype(bool), np.dtype(bool), np.dtype(bool))
    numeric = np.array([0, 1], dtype=np.int16)
    numeric_left, numeric_right = ((custom, numeric) if order == "custom-left"
                                   else (numeric, custom))
    resolved = op._resolve_dtypes_and_context(
        (numeric_left.dtype, numeric_right.dtype, None))[0]
    assert resolved == (
        numeric_left.dtype, numeric_right.dtype, np.dtype(bool))
    signature = (np.bool_, np.bool_, np.bool_)
    for kwargs in ({}, {"dtype": np.bool_}, {"signature": signature}):
      actual = op(left, right, **kwargs)
      assert actual.dtype == np.dtype(bool)
      np.testing.assert_array_equal(actual, expected)
    expected_outer = op.outer(left.astype(bool), right.astype(bool))
    actual_outer = op.outer(left, right)
    assert actual_outer.dtype == np.dtype(bool)
    np.testing.assert_array_equal(actual_outer, expected_outer)


class _TruthOnlyObject:

  def __init__(self, truth):
    self.truth = truth

  def __bool__(self):
    return self.truth

  def __int__(self):
    raise AssertionError("object must not be numerically coerced")

  def __float__(self):
    raise AssertionError("object must not be numerically coerced")


def _check_object_logical(op, custom, other, order, explicit_form,
                          casting=None):
  left, right = ((custom, other) if order == "custom-left" else
                 (other, custom))
  left_truth = left.astype(bool)
  right_truth = right.astype(bool)
  if explicit_form == "default":
    try:
      expected = op(left.astype(object), right.astype(object))
    except Exception as error:  # Preserve the native object-loop behavior.
      with pytest.raises(type(error)):
        op(left, right)
      return
    actual = op(left, right)
    assert np.asarray(actual).dtype == np.asarray(expected).dtype
  else:
    kwargs = ({"dtype": np.bool_} if explicit_form == "dtype" else
              {"signature": (None, None, np.bool_)})
    if casting is not None:
      kwargs["casting"] = casting
    expected = op(left_truth, right_truth)
    actual = op(left, right, **kwargs)
    assert np.asarray(actual).dtype == np.dtype(bool)
  np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", LOGICAL_REDUCTION_DTYPES)
@pytest.mark.parametrize("op", E8M0_LOGICAL_OPERATIONS)
def test_zero_dim_object_explicit_boolean_logical_uses_python_truth(dtype, op):
  custom = np.array([0x00, 0xC0], dtype=np.uint8).view(dtype)
  values = (
      0, 1, Decimal("0"), Decimal("0.5"), Fraction(0, 1), Fraction(1, 2),
      _TruthOnlyObject(False), _TruthOnlyObject(True),
  )
  for value in values:
    other = np.asarray(value, dtype=object)
    for order in ("custom-left", "custom-right"):
      for explicit_form in ("default", "dtype", "signature"):
        _check_object_logical(op, custom, other, order, explicit_form)
      actual = op(
          *((custom, other) if order == "custom-left" else (other, custom)),
          signature=(np.bool_, np.bool_, np.bool_))
      expected = op(custom.astype(bool), np.asarray(other).astype(bool))
      assert actual.dtype == np.dtype(bool)
      np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", LOGICAL_REDUCTION_DTYPES)
@pytest.mark.parametrize("op", E8M0_LOGICAL_OPERATIONS)
def test_shaped_object_and_native_explicit_boolean_controls(dtype, op):
  custom = np.array(
      [0x00, 0x01, 0xC0, 0xFE], dtype=np.uint8).view(dtype)
  other = np.array(
      [0, Decimal("0.5"), Fraction(0, 1), Fraction(1, 2)], dtype=object)
  for order in ("custom-left", "custom-right"):
    for explicit_form in ("default", "dtype", "signature"):
      _check_object_logical(op, custom, other, order, explicit_form)

  native = np.array([0, 2], dtype=np.int64)
  zero_dim = np.asarray(Fraction(1, 2), dtype=object)
  for order in ("custom-left", "custom-right"):
    for explicit_form in ("default", "dtype", "signature"):
      # NumPy 1.x rejects native numeric/object to bool under the default
      # same_kind rule. Use its explicit truth-cast form for this control.
      casting = ("unsafe" if np.__version__.startswith("1.") and
                 explicit_form != "default" else None)
      _check_object_logical(
          op, native, zero_dim, order, explicit_form, casting=casting)


@pytest.mark.parametrize("dtype", LOGICAL_REDUCTION_DTYPES)
@pytest.mark.parametrize("op", E8M0_LOGICAL_OPERATIONS)
@pytest.mark.parametrize("other_dtype", ["U1", "S1", "V1"])
def test_explicit_boolean_does_not_broaden_string_or_void(dtype, op,
                                                          other_dtype):
  custom = np.array([0x00], dtype=np.uint8).view(dtype)
  other = np.ones((), dtype=other_dtype)
  for left, right in ((custom, other), (other, custom)):
    if np.__version__.startswith("1."):
      with pytest.raises(TypeError):
        op(left, right, dtype=np.bool_)
    else:
      expected = op(left.astype(bool), right.astype(bool), dtype=np.bool_)
      actual = op(left, right, dtype=np.bool_)
      assert actual.dtype == np.dtype(bool)
      np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", LOGICAL_REDUCTION_DTYPES)
@pytest.mark.parametrize("op", E8M0_LOGICAL_OPERATIONS)
def test_explicit_boolean_opaque_scale_has_native_truth_semantics(dtype, op):
  custom = np.array([0x00], dtype=np.uint8).view(dtype)
  other = np.zeros((), dtype=en.hifloat4_scale)
  for left, right in ((custom, other), (other, custom)):
    try:
      actual = op(left, right, dtype=np.bool_)
    except TypeError:
      # Legacy NumPy loop resolution may reject opaque metadata. Newer NumPy
      # may instead use its raw-word nonzero hook; both behaviors are valid.
      continue
    expected = op(left.astype(bool), right.astype(bool), dtype=np.bool_)
    assert actual.dtype == np.dtype(bool)
    np.testing.assert_array_equal(actual, expected)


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
