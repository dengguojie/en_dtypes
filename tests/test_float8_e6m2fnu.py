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


E6M2 = en.float8_e6m2fnu
CODES = np.arange(256, dtype=np.uint8)
MINIMUM = 2.0**-48
MAXIMUM = 49152.0
EXPECTED_FLOAT64 = np.array([
    np.nan if code == 0xFF else
    (1.0 + (code & 3) / 4.0) * 2.0 ** ((code >> 2) - 48)
    for code in range(256)
], dtype=np.float64)


def _as_code(value):
  return int(np.asarray(value, dtype=E6M2).reshape(-1).view(np.uint8)[0])


def _check_wide_cast(value, expected_code, source_dtype):
  source = source_dtype(value)
  scalar = E6M2(source)
  array = np.array([source], dtype=source_dtype).astype(E6M2)
  zero_dim = np.array(source, dtype=source_dtype).astype(E6M2)
  assert _as_code(scalar) == expected_code
  assert _as_code(array) == expected_code
  assert _as_code(zero_dim) == expected_code


def test_e6m2_dtype_registration():
  dtype = np.dtype(E6M2)
  assert dtype.name == "float8_e6m2fnu"
  assert np.dtype("float8_e6m2fnu") == dtype
  assert dtype.type is E6M2
  assert dtype.itemsize == 1
  assert dtype.kind == "V"
  assert dtype.char == "8"
  assert E6M2 is not en.float8_e8m0
  assert dtype != np.dtype(en.float8_e8m0)
  assert np.zeros(2, dtype=E6M2).dtype.name == "float8_e6m2fnu"


def test_e6m2_exhaustive_decode():
  values = CODES.view(E6M2)
  for wide_dtype in (np.float64, np.longdouble):
    actual = values.astype(wide_dtype)
    expected = EXPECTED_FLOAT64.astype(wide_dtype)
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(actual[finite], expected[finite])
  assert float(values[0]) == MINIMUM
  assert float(values[0xC0]) == 1.0
  assert float(values[0xFE]) == MAXIMUM
  assert np.isnan(float(values[0xFF]))


@pytest.mark.parametrize("source_dtype", [np.float64, np.longdouble])
def test_e6m2_exhaustive_exact_encoding_scalar_array_and_zero_dim(source_dtype):
  for code in range(0xFF):
    value = source_dtype(EXPECTED_FLOAT64[code])
    with np.errstate(all="ignore"):
      _check_wide_cast(value, code, source_dtype)


@pytest.mark.parametrize("source_dtype", [np.float32, np.float64, np.longdouble])
def test_e6m2_exhaustive_exact_encoding_array(source_dtype):
  source = EXPECTED_FLOAT64[:0xFF].astype(source_dtype)
  with np.errstate(all="ignore"):
    actual = source.astype(E6M2).view(np.uint8)
  np.testing.assert_array_equal(actual, CODES[:0xFF])


@pytest.mark.parametrize("source_dtype", [np.float64, np.longdouble])
@pytest.mark.parametrize("value,expected_code", [
    (1.0, 0xC0),
    (MINIMUM, 0x00),
    (MAXIMUM, 0xFE),
    (np.nan, 0xFF),
    (np.inf, 0xFF),
    (-np.inf, 0xFF),
    (0.0, 0xFF),
    (-0.0, 0xFF),
    (-1.0, 0xFF),
    (-MINIMUM, 0xFF),
    (MINIMUM / 2.0, 0xFF),
])
def test_e6m2_encoding_anchors_and_rejected_inputs(
    value, expected_code, source_dtype):
  with np.errstate(all="ignore"):
    _check_wide_cast(value, expected_code, source_dtype)


@pytest.mark.parametrize("source_dtype", [np.float64, np.longdouble])
def test_e6m2_positive_input_immediately_below_minimum_is_nan(source_dtype):
  minimum = source_dtype(MINIMUM)
  below = np.nextafter(minimum, source_dtype(0.0))
  assert below < minimum
  with np.errstate(all="ignore"):
    _check_wide_cast(below, 0xFF, source_dtype)


@pytest.mark.parametrize("source_dtype", [np.float64, np.longdouble])
@pytest.mark.parametrize("midpoint,tie_code,above_code", [
    (1.125 * MINIMUM, 0x00, 0x01),
    (53248.0, 0xFE, 0xFF),
])
def test_e6m2_nearest_even_midpoint_and_nextafter_sides(
    midpoint, tie_code, above_code, source_dtype):
  midpoint = source_dtype(midpoint)
  below = np.nextafter(midpoint, source_dtype(0.0))
  above = np.nextafter(midpoint, source_dtype(np.inf))
  with np.errstate(all="ignore"):
    _check_wide_cast(below, tie_code, source_dtype)
    _check_wide_cast(midpoint, tie_code, source_dtype)
    _check_wide_cast(above, above_code, source_dtype)


@pytest.mark.parametrize("source_dtype", [np.float64, np.longdouble])
def test_e6m2_every_finite_midpoint_rounds_to_even(source_dtype):
  lower_codes = CODES[:-2]
  upper_codes = CODES[1:-1]
  midpoints = ((EXPECTED_FLOAT64[:-2] + EXPECTED_FLOAT64[1:-1]) /
               2.0).astype(source_dtype)
  below = np.nextafter(midpoints, source_dtype(0.0))
  above = np.nextafter(midpoints, source_dtype(np.inf))
  tie_codes = np.where(lower_codes % 2 == 0, lower_codes, upper_codes)
  with np.errstate(all="ignore"):
    np.testing.assert_array_equal(
        below.astype(E6M2).view(np.uint8), lower_codes)
    np.testing.assert_array_equal(
        midpoints.astype(E6M2).view(np.uint8), tie_codes)
    np.testing.assert_array_equal(
        above.astype(E6M2).view(np.uint8), upper_codes)


def test_e6m2_full_comparison_matrix_matches_float64():
  values = CODES.view(E6M2)
  floats = values.astype(np.float64)
  for op in (np.less, np.less_equal, np.greater,
             np.greater_equal, np.equal, np.not_equal):
    np.testing.assert_array_equal(
        op(values[:, None], values[None, :]),
        op(floats[:, None], floats[None, :]),
        err_msg=op.__name__)


def test_e6m2_sort_is_numeric_with_nan_last():
  values = CODES.view(E6M2)
  shuffled = np.random.default_rng(4).permutation(values)
  sorted_values = np.sort(shuffled)
  np.testing.assert_array_equal(sorted_values.view(np.uint8), CODES)
  np.testing.assert_allclose(
      sorted_values.astype(np.float64),
      np.sort(shuffled.astype(np.float64)),
      rtol=0.0, atol=0.0, equal_nan=True)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_e6m2_arg_extrema_match_shuffled_float64_with_nan(seed):
  values = np.random.default_rng(seed).permutation(CODES.view(E6M2))
  floats = values.astype(np.float64)
  assert np.argmin(values) == np.argmin(floats)
  assert np.argmax(values) == np.argmax(floats)


def test_e6m2_arg_extrema_match_shuffled_finite_float64():
  finite = CODES[:0xFF].view(E6M2)
  values = np.random.default_rng(5).permutation(finite)
  floats = values.astype(np.float64)
  assert np.argmin(values) == np.argmin(floats)
  assert np.argmax(values) == np.argmax(floats)


def test_e6m2_all_encodings_are_truthy():
  values = CODES.view(E6M2)
  assert all(bool(value) for value in values)
  assert all(bool(np.asarray(value, dtype=E6M2)) for value in values)
  np.testing.assert_array_equal(values.astype(np.bool_), np.ones(256, dtype=bool))
  np.testing.assert_array_equal(np.logical_not(values), np.zeros(256, dtype=bool))
  assert np.count_nonzero(values) == 256
  np.testing.assert_array_equal(np.flatnonzero(values), np.arange(256))


MIXED_LOGICAL_CHARS = "?bBhHiIlLqQefdgFDG"
LOGICAL_OPERATIONS = (np.logical_and, np.logical_or, np.logical_xor)


def _logical_operand(raw_value, source_char, form):
  if form == "scalar":
    return np.asarray(raw_value, dtype=source_char)[()]
  if form == "zero_dim":
    return np.asarray(raw_value, dtype=source_char)
  return np.asarray([raw_value], dtype=source_char)


def _check_mixed_logical(custom, other, op, order, message, **kwargs):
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
def test_e6m2_mixed_logical_operations_use_original_truth_values(
    form, explicit_dtype):
  values = CODES.view(E6M2)
  operands = [
      ("python_bool", None, False, True),
      ("python_int", None, 0, 1),
      ("python_float", None, 0.0, 1.0),
      ("python_complex", None, 0j, 1j),
  ]
  operands += [
      (np.dtype(source_char).name, source_char, 0, 1j if
       np.dtype(source_char).kind == "c" else 1)
      for source_char in MIXED_LOGICAL_CHARS
  ]
  kwargs = {"dtype": np.bool_} if explicit_dtype else {}
  for label, source_char, false_value, true_value in operands:
    if source_char is None and form != "scalar":
      continue
    for raw_value in (false_value, true_value):
      if source_char is None:
        other = raw_value
      else:
        other = _logical_operand(raw_value, source_char, form)
      message = f"{form} {label}={raw_value} explicit_dtype={explicit_dtype}"
      for op in LOGICAL_OPERATIONS:
        for order in ("custom-left", "custom-right"):
          _check_mixed_logical(
              values, other, op, order, message, **kwargs)


def _native_special_values(source_char):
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
def test_e6m2_native_special_values_never_demote_before_truth(
    form, explicit_dtype):
  value = CODES[:1].view(E6M2)
  kwargs = {"dtype": np.bool_} if explicit_dtype else {}
  with np.errstate(all="ignore"):
    for source_char in "efdgFDG":
      for raw_value in _native_special_values(source_char):
        other = _logical_operand(raw_value, source_char, form)
        message = (f"{form} {source_char}={raw_value} "
                   f"explicit_dtype={explicit_dtype}")
        for op in LOGICAL_OPERATIONS:
          for order in ("custom-left", "custom-right"):
            _check_mixed_logical(
                value, other, op, order, message, **kwargs)


@pytest.mark.parametrize("explicit_dtype", [False, True])
def test_e6m2_python_special_scalars_never_demote_before_truth(explicit_dtype):
  value = CODES[:1].view(E6M2)
  operands = [
      2.0**-48, np.nextafter(0.0, 1.0), -0.0, np.nan, np.inf, -np.inf,
      complex(2.0**-160, 0), complex(0, 2.0**-160),
      complex(np.nan, 0), complex(0, np.nan),
      complex(np.inf, 0), complex(0, np.inf),
  ]
  kwargs = {"dtype": np.bool_} if explicit_dtype else {}
  for other in operands:
    message = f"python={other} explicit_dtype={explicit_dtype}"
    for op in LOGICAL_OPERATIONS:
      for order in ("custom-left", "custom-right"):
        _check_mixed_logical(value, other, op, order, message, **kwargs)


@pytest.mark.parametrize("other_form", ["scalar", "zero_dim", "shaped"])
def test_e6m2_custom_scalars_cover_every_builtin_dtype_character(other_form):
  values = CODES.view(E6M2)
  for code in (0x00, 0xFF):
    custom = values[code]
    for source_char in MIXED_LOGICAL_CHARS:
      raw_value = 1j if np.dtype(source_char).kind == "c" else 1
      other = _logical_operand(raw_value, source_char, other_form)
      message = f"custom-scalar={code:#x} {other_form} {source_char}"
      for op in LOGICAL_OPERATIONS:
        for order in ("custom-left", "custom-right"):
          for kwargs in ({}, {"dtype": np.bool_}):
            _check_mixed_logical(
                custom, other, op, order, message, **kwargs)


def test_e6m2_mixed_logical_strided_out_and_boolean_signature():
  custom = np.array([0xC0, 0xFF] * 4, dtype=np.uint8).view(E6M2)[::2]
  other = np.array([
      0j, 99j, complex(0, 2.0**-160), 99j,
      complex(2.0**-160, 0), 99j, -0.0, 99j,
  ], dtype=np.complex128)[::2]
  for op in LOGICAL_OPERATIONS:
    for order in ("custom-left", "custom-right"):
      for kwargs in (
          {}, {"dtype": np.bool_},
          {"signature": (np.bool_, np.bool_, np.bool_)},
      ):
        out_storage = np.array([False, True] * 4, dtype=bool)
        out = out_storage[::2]
        untouched = np.ones(8, dtype=bool)
        untouched[::2] = False
        actual = _check_mixed_logical(
            custom, other, op, order, "nonuniform strides", out=out, **kwargs)
        assert actual is out
        np.testing.assert_array_equal(out_storage[untouched], True)


def test_e6m2_same_dtype_logical_operations_cover_every_code_pair():
  values = CODES.view(E6M2)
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


def _expected_integer_values(destination_dtype):
  limits = np.iinfo(destination_dtype)
  expected = []
  for value in EXPECTED_FLOAT64:
    truncated = np.trunc(value)
    if (not np.isfinite(value) or truncated < limits.min or
        truncated > limits.max):
      expected.append(0)
    else:
      expected.append(int(truncated))
  return np.asarray(expected, dtype=destination_dtype)


@pytest.mark.parametrize("destination_char", list("bBhHiIlLqQ"))
def test_e6m2_every_code_integer_array_cast_is_checked(destination_char):
  destination_dtype = np.dtype(destination_char)
  actual = CODES.view(E6M2).astype(destination_dtype)
  np.testing.assert_array_equal(
      actual, _expected_integer_values(destination_dtype))


@pytest.mark.parametrize("destination_char", list("bBhHiIlLqQ"))
def test_e6m2_custom_scalar_sequence_safe_integer_cast(destination_char):
  destination_dtype = np.dtype(destination_char)
  scalars = [
      E6M2(np.array(code, dtype=np.uint8).view(E6M2)) for code in range(256)
  ]
  actual = np.asarray(scalars, dtype=E6M2).astype(destination_dtype)
  zero_dim = np.asarray([
      np.asarray(scalar, dtype=destination_dtype).item() for scalar in scalars
  ], dtype=destination_dtype)
  expected = _expected_integer_values(destination_dtype)
  np.testing.assert_array_equal(actual, expected)
  np.testing.assert_array_equal(zero_dim, expected)


def test_e6m2_scalar_int_truncates_every_finite_code_and_rejects_nan():
  for code, value in enumerate(EXPECTED_FLOAT64[:-1]):
    raw = np.array(code, dtype=np.uint8).view(E6M2)
    assert int(E6M2(raw)) == int(value), code
  nan = E6M2(np.array(0xFF, dtype=np.uint8).view(E6M2))
  with pytest.raises(ValueError):
    int(nan)


def test_e6m2_unary_sign_and_nan_classification():
  values = CODES.view(E6M2)
  np.testing.assert_array_equal(np.positive(values).view(np.uint8), CODES)
  np.testing.assert_array_equal(np.absolute(values).view(np.uint8), CODES)
  np.testing.assert_array_equal(
      np.negative(values).view(np.uint8), np.full(256, 0xFF, dtype=np.uint8))
  np.testing.assert_array_equal(np.isnan(values), CODES == 0xFF)
  np.testing.assert_array_equal(np.isfinite(values), CODES != 0xFF)
  np.testing.assert_array_equal(np.isinf(values), np.zeros(256, dtype=bool))
  np.testing.assert_array_equal(np.signbit(values), np.zeros(256, dtype=bool))


def test_e6m2_sign_and_heaviside_treat_code_zero_as_nonzero():
  values = CODES.view(E6M2)
  finite = values[:0xFF]
  ones = np.full(0xFF, 1.0, dtype=E6M2)
  np.testing.assert_array_equal(
      np.sign(finite).view(np.uint8), np.full(0xFF, 0xC0, dtype=np.uint8))
  np.testing.assert_array_equal(
      np.heaviside(finite, ones).view(np.uint8),
      np.full(0xFF, 0xC0, dtype=np.uint8))
  assert _as_code(np.sign(values[0xFF])) == 0xFF
  assert _as_code(np.heaviside(values[0xFF], E6M2(1.0))) == 0xFF


def test_e6m2_zero_and_overflow_arithmetic_results_are_nan():
  values = CODES.view(E6M2)
  with np.errstate(all="ignore"):
    subtraction = np.subtract(values[:0xFF], values[:0xFF])
    overflow = np.add(values[0xFE], values[0xFE])
  np.testing.assert_array_equal(
      subtraction.view(np.uint8), np.full(0xFF, 0xFF, dtype=np.uint8))
  assert _as_code(overflow) == 0xFF


def test_e6m2_finfo_exact_values():
  info = en.finfo(E6M2)
  assert en.finfo("float8_e6m2fnu") is info
  assert info.dtype == np.dtype(E6M2)
  for name, expected in {
      "bits": 8,
      "machep": -2,
      "negep": -3,
      "minexp": -48,
      "maxexp": 16,
      "nexp": 6,
      "nmant": 2,
  }.items():
    assert getattr(info, name) == expected, name
  for name, expected in {
      "tiny": MINIMUM,
      "min": MINIMUM,
      "smallest_normal": MINIMUM,
      "smallest_subnormal": MINIMUM,
      "max": MAXIMUM,
      "eps": 0.25,
      "epsneg": 0.125,
  }.items():
    value = getattr(info, name)
    assert type(value) is E6M2, name
    assert float(value) == expected, name
