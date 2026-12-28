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

"""Instrumented axis-zero HiFloat4 numerical reference.

This is an independent implementation of the arithmetic in commit 6d937b6 of
hifx4_npu/HiF4_NVFP4_v14f16.py::To_HiFX.  It intentionally retains the scalar
NumPy 1.26 operation order, including its BF16 intermediate representation.
No external repository is imported by the tests.
"""

import numpy as np


_GROUP_SIZE = 64
# Keep the NumPy 1.26 float64 scalar promotion under NumPy 2 NEP 50.
_LOG_ZERO_OFFSET = np.float64(2.0 ** -1000)
_E6M2_MIN = 2.0 ** -48
_E6M2_MAX = 49152.0


def _to_bf16(value):
  value = np.float32(value)
  exponent = np.floor(np.log2(np.abs(value) + _LOG_ZERO_OFFSET))
  if exponent < -126:
    exponent = -126
  rounded = np.round(value * np.float64(2.0 ** (-exponent + 7)))
  return rounded * 2.0 ** (exponent - 7)


def _round_e6m2(value):
  if value > _E6M2_MAX:
    value = _E6M2_MAX
  if value < _E6M2_MIN:
    value = _E6M2_MIN
  exponent = np.floor(np.log2(value))
  rounded = np.round(value * 2.0 ** (-exponent + 2))
  return rounded * 2.0 ** (exponent - 2)


def _e6m2_code(value):
  if np.isnan(value):
    return 0xFF
  exponent = int(np.floor(np.log2(value)))
  mantissa = int(np.round(value * 2.0 ** (-exponent + 2) - 4))
  return 4 * (exponent + 48) + mantissa


def _e6m2_value(code):
  return (1.0 + (code & 3) / 4.0) * 2.0 ** ((code >> 2) - 48)


def _e6m2_reciprocal_lookup(code):
  mantissa = code & 3
  numerator = (0, 77, 43, 18)[mantissa]
  exponent = 48 - (code >> 2)
  if mantissa:
    exponent -= 1
  return 2.0 ** exponent * (1.0 + numerator * 2.0 ** -7)


def _e6m2_reciprocal_division(code):
  return _to_bf16(1.0 / _e6m2_value(code))


def reference_hifx4_axis0(x):
  """Returns raw scale words, element codes, and float32 values.

  Args:
    x: A two-dimensional float32 array.  Its axis-zero length is a multiple of
      64.  Callers explicitly zero-pad and trim partial groups.

  Returns:
    A `(scale_words, element_codes, values)` tuple with respective dtypes
    uint32, uint8, and float32.  Scale words have shape `(x.shape[0] // 64,
    x.shape[1])`; the other two arrays have the same shape as `x`.
  """
  if not isinstance(x, np.ndarray) or x.dtype != np.dtype(np.float32):
    raise TypeError("x must be a float32 numpy array")
  if x.ndim != 2:
    raise ValueError("x must be two-dimensional")
  if x.shape[0] % _GROUP_SIZE:
    raise ValueError("the axis-zero length must be a multiple of 64")

  values = np.array(x, copy=True)
  row_count, column_count = values.shape
  group_count = row_count // _GROUP_SIZE
  scale_words = np.zeros((group_count, column_count), dtype=np.uint32)
  element_codes = np.zeros(values.shape, dtype=np.uint8)
  result = np.zeros(values.shape, dtype=np.float32)

  with np.errstate(all="ignore"):
    for group_index in range(group_count):
      group_start = group_index * _GROUP_SIZE
      for column_index in range(column_count):
        original = values[group_start:group_start + _GROUP_SIZE,
                          column_index]
        signs = np.ones(_GROUP_SIZE)
        signs[original < 0] = -1
        magnitudes = np.abs(original)

        peak16 = np.zeros(16, dtype=np.float32)
        for peak_index in range(16):
          start = peak_index * 4
          peak16[peak_index] = np.max(magnitudes[start:start + 4])
        peak8 = np.zeros(8, dtype=np.float32)
        for peak_index in range(8):
          start = peak_index * 2
          peak8[peak_index] = np.max(peak16[start:start + 2])
        peak = np.max(peak8)

        reciprocal_seven = _to_bf16(1.0 / 7.0)
        scale_factor = _to_bf16(peak * reciprocal_seven)
        base_scale = _round_e6m2(scale_factor)
        base_code = _e6m2_code(base_scale)
        reciprocal = _to_bf16(1.0 / base_scale)

        exponent8 = (peak8 * reciprocal) >= 4
        exponent8_expanded = np.zeros(16, dtype=np.float32)
        for peak_index in range(8):
          exponent8_expanded[2 * peak_index:2 * peak_index + 2] = (
              exponent8[peak_index])
        exponent16 = (peak16 * reciprocal *
                      2.0 ** (-exponent8_expanded)) >= 2

        offsets16 = exponent16 + exponent8_expanded
        offsets64 = np.zeros(_GROUP_SIZE, dtype=np.float32)
        for peak_index in range(16):
          offsets64[4 * peak_index:4 * peak_index + 4] = offsets16[peak_index]

        in_group = magnitudes * reciprocal * 2.0 ** (-offsets64 + 2)
        in_group = np.floor(in_group + 0.5) * 2.0 ** -2
        in_group[in_group >= 2] = 1.75

        word = np.uint32(base_code)
        for bit_index in range(8):
          word |= np.uint32(int(exponent8[bit_index]) << (8 + bit_index))
        for bit_index in range(16):
          word |= np.uint32(int(exponent16[bit_index]) << (16 + bit_index))
        scale_words[group_index, column_index] = word

        magnitude_codes = (in_group * np.float32(4)).astype(np.uint8)
        sign_codes = np.where(original < 0, np.uint8(8),
                              np.uint8(0)).astype(np.uint8)
        element_codes[group_start:group_start + _GROUP_SIZE,
                      column_index] = magnitude_codes | sign_codes

        group_result = base_scale * 2.0 ** offsets64 * in_group
        result[group_start:group_start + _GROUP_SIZE,
               column_index] = group_result * signs

  return scale_words, element_codes, result
