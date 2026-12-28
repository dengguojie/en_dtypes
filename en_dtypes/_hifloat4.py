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

"""Private HiFloat4 codecs and public quantization functions."""

import operator
from typing import Tuple

import numpy as np

from en_dtypes._en_dtypes_ext import float4_e2m1
from en_dtypes._en_dtypes_ext import float4_e1m2
from en_dtypes._en_dtypes_ext import hifloat4
from en_dtypes._en_dtypes_ext import hifloat4_scale
from en_dtypes._en_dtypes_ext import float6_e2m3
from en_dtypes._en_dtypes_ext import float6_e3m2
from en_dtypes._en_dtypes_ext import float8_e8m0
from en_dtypes._en_dtypes_ext import float8_e6m2fnu
from en_dtypes._en_dtypes_ext import hifloat8


_HIFLOAT4_DTYPE = np.dtype(hifloat4)
_HIFLOAT4_SCALE_DTYPE = np.dtype(hifloat4_scale)
_REAL_CUSTOM_FLOAT_DTYPES = frozenset(
    np.dtype(dtype) for dtype in (
        float4_e2m1,
        float4_e1m2,
        hifloat4,
        float6_e2m3,
        float6_e3m2,
        float8_e8m0,
        float8_e6m2fnu,
        hifloat8,
    ))


def _pack_hifloat4_elements(element: np.ndarray) -> np.ndarray:
  if not isinstance(element, np.ndarray) or element.dtype != _HIFLOAT4_DTYPE:
    raise TypeError("element must be a hifloat4 numpy array")
  if element.ndim == 0:
    raise ValueError("element must have at least one dimension")

  raw = element.view(np.uint8)
  last_axis_size = element.shape[-1]
  packed_shape = element.shape[:-1] + ((last_axis_size + 1) // 2,)
  packed = np.zeros(packed_shape, dtype=np.uint8)
  packed[...] = raw[..., 0::2] & np.uint8(0x0F)
  high = raw[..., 1::2]
  packed[..., :high.shape[-1]] |= ((high & np.uint8(0x0F)) <<
                                   np.uint8(4))
  return packed


def _unpack_hifloat4_elements(packed: np.ndarray,
                              last_axis_size: int) -> np.ndarray:
  if not isinstance(packed, np.ndarray) or packed.dtype != np.dtype(np.uint8):
    raise TypeError("packed must be a uint8 numpy array")
  if packed.ndim == 0:
    raise ValueError("packed must have at least one dimension")
  try:
    last_axis_size = operator.index(last_axis_size)
  except TypeError:
    raise TypeError("last_axis_size must be an integer") from None
  if (last_axis_size < 0 or
      packed.shape[-1] != (last_axis_size + 1) // 2):
    raise ValueError("last_axis_size does not match the packed last axis")

  unpacked = np.empty(
      packed.shape[:-1] + (2 * packed.shape[-1],), dtype=np.uint8)
  unpacked[..., 0::2] = packed & np.uint8(0x0F)
  unpacked[..., 1::2] = (packed >> np.uint8(4)) & np.uint8(0x0F)
  return unpacked[..., :last_axis_size].view(hifloat4)


def _hifloat4_scale_to_le_bytes(scale: np.ndarray) -> np.ndarray:
  if (not isinstance(scale, np.ndarray) or
      scale.dtype != _HIFLOAT4_SCALE_DTYPE):
    raise TypeError("scale must be a hifloat4_scale numpy array")

  words = scale.view(np.uint32)
  packed = np.empty(scale.shape + (4,), dtype=np.uint8)
  for byte_index in range(4):
    packed[..., byte_index] = (
        (words >> np.uint32(8 * byte_index)) & np.uint32(0xFF)).astype(
            np.uint8)
  return packed


def _hifloat4_scale_from_le_bytes(
    packed: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
  if not isinstance(packed, np.ndarray) or packed.dtype != np.dtype(np.uint8):
    raise TypeError("packed must be a uint8 numpy array")
  if packed.ndim == 0 or packed.shape[-1] != 4:
    raise ValueError("packed must have a last axis of length four")
  try:
    shape = tuple(operator.index(dimension) for dimension in shape)
  except TypeError:
    raise TypeError("shape must contain only integers") from None
  if shape != packed.shape[:-1]:
    raise ValueError("shape does not match the packed array")

  words = packed[..., 0].astype(np.uint32)
  for byte_index in range(1, 4):
    words |= (packed[..., byte_index].astype(np.uint32) <<
              np.uint32(8 * byte_index))
  return words.view(hifloat4_scale)


def _normalize_axis(axis, ndim):
  try:
    axis = operator.index(axis)
  except TypeError:
    raise TypeError("axis must be an integer") from None
  original_axis = axis
  if axis < 0:
    axis += ndim
  if axis < 0 or axis >= ndim:
    raise ValueError(
        "axis {} is out of bounds for an array of dimension {}".format(
            original_axis, ndim))
  return axis


def _column_count(shape):
  count = 1
  for dimension in shape:
    count *= dimension
  return count


def _reject_unsupported_nan_encodings(values):
  """Allows only the signed canonical quiet NaNs with canonical output."""
  words = values.view(np.uint32)
  is_nan = ((words & np.uint32(0x7F800000)) == np.uint32(0x7F800000))
  is_nan &= (words & np.uint32(0x007FFFFF)) != np.uint32(0)
  is_supported = (words & np.uint32(0x7FFFFFFF)) == np.uint32(0x7FC00000)
  unsupported = is_nan & ~is_supported
  if np.any(unsupported):
    word = int(words[unsupported][0])
    raise ValueError(
        "unsupported NaN encoding 0x{:08X}; only signed canonical quiet "
        "NaNs 0x7FC00000 and 0xFFC00000 are exactly representable".format(
            word))


def _to_bf16(value):
  """Rounds one scalar with the reference BF16 operation order."""
  value = np.float32(value)
  if np.isnan(value) or np.isinf(value):
    return np.float32(np.nan)
  magnitude = np.abs(value)
  if magnitude == 0:
    exponent = -126
  else:
    _, exponent = np.frexp(magnitude)
    exponent = max(exponent - 1, -126)
  rounded = np.rint(np.ldexp(value, 7 - exponent))
  return np.ldexp(rounded, exponent - 7)


def _round_e6m2(value):
  """Clamps and rounds a base scale without using a generic dtype cast."""
  value = np.float32(value)
  if np.isnan(value):
    return value, 0xFF
  if value > np.float32(49152.0):
    value = np.float32(49152.0)
  if value < np.float32(2.0 ** -48):
    value = np.float32(2.0 ** -48)
  _, exponent = np.frexp(value)
  exponent -= 1
  rounded = np.rint(np.ldexp(value, 2 - exponent))
  rounded_value = np.ldexp(rounded, exponent - 2)
  code = 4 * (exponent + 48) + int(rounded) - 4
  return rounded_value, code


def _e6m2_value(code):
  if code == 0xFF:
    return np.float32(np.nan)
  significand = np.float32(1.0 + (code & 3) * 0.25)
  return np.ldexp(significand, (code >> 2) - 48)


def _e6m2_reciprocal(code):
  """Returns the exact BF16 reciprocal of a finite E6M2 code."""
  if code == 0xFF:
    return np.float32(np.nan)
  mantissa = code & 3
  numerator = (0, 77, 43, 18)[mantissa]
  exponent = 48 - (code >> 2)
  if mantissa:
    exponent -= 1
  significand = np.float32(1.0 + numerator * 2.0 ** -7)
  return np.ldexp(significand, exponent)


def _pow2_float32(exponent):
  return np.power(
      np.float32(2.0), np.asarray(exponent, dtype=np.float32),
      dtype=np.float32)


def _quantize_axis0(values):
  group_count, column_count = values.shape[0] // 64, values.shape[1]
  scale_words = np.zeros((group_count, column_count), dtype=np.uint32)
  element_codes = np.zeros(values.shape, dtype=np.uint8)
  reciprocal_seven = _to_bf16(np.float32(1.0 / 7.0))

  with np.errstate(all="ignore"):
    for group_index in range(group_count):
      group_start = group_index * 64
      for column_index in range(column_count):
        original = values[group_start:group_start + 64, column_index]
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

        scale_factor = _to_bf16(peak * reciprocal_seven)
        base_scale, base_code = _round_e6m2(scale_factor)
        reciprocal = _e6m2_reciprocal(base_code)

        exponent8 = (peak8 * reciprocal) >= 4
        exponent8_expanded = np.zeros(16, dtype=np.float32)
        for peak_index in range(8):
          exponent8_expanded[2 * peak_index:2 * peak_index + 2] = (
              exponent8[peak_index])
        exponent16 = (peak16 * reciprocal *
                      _pow2_float32(-exponent8_expanded)) >= 2

        offsets16 = exponent16 + exponent8_expanded
        offsets64 = np.zeros(64, dtype=np.float32)
        for peak_index in range(16):
          offsets64[4 * peak_index:4 * peak_index + 4] = offsets16[peak_index]

        in_group = magnitudes * reciprocal * _pow2_float32(-offsets64 + 2)
        in_group = np.floor(in_group + np.float32(0.5)) * np.float32(0.25)
        in_group[in_group >= 2] = np.float32(1.75)

        word = np.uint32(base_code)
        for bit_index in range(8):
          word |= np.uint32(int(exponent8[bit_index]) << (8 + bit_index))
        for bit_index in range(16):
          word |= np.uint32(int(exponent16[bit_index]) << (16 + bit_index))
        scale_words[group_index, column_index] = word

        magnitude_codes = (in_group * np.float32(4)).astype(np.uint8)
        sign_codes = np.where(original < 0, np.uint8(8),
                              np.uint8(0)).astype(np.uint8)
        element_codes[group_start:group_start + 64,
                      column_index] = magnitude_codes | sign_codes

  return scale_words, element_codes


def hifloat4_quantize(x, axis=-1):
  """Quantizes real numeric input into HiFloat4 scale and element arrays."""
  source = np.asarray(x)
  if (source.dtype.kind not in "fiu" and
      source.dtype not in _REAL_CUSTOM_FLOAT_DTYPES):
    raise TypeError("x must contain real numeric values")
  values = np.asarray(source, dtype=np.float32)
  axis = _normalize_axis(axis, values.ndim)
  _reject_unsupported_nan_encodings(values)

  moved = np.moveaxis(values, axis, 0)
  row_count = moved.shape[0]
  other_shape = moved.shape[1:]
  column_count = _column_count(other_shape)
  matrix = moved.reshape(row_count, column_count)
  padded_rows = ((row_count + 63) // 64) * 64
  padded = np.zeros((padded_rows, column_count), dtype=np.float32)
  padded[:row_count] = matrix
  words, codes = _quantize_axis0(padded)

  scale_shape = (padded_rows // 64,) + other_shape
  padded_shape = (padded_rows,) + other_shape
  scale = words.reshape(scale_shape).view(hifloat4_scale)
  element = codes.reshape(padded_shape)[:row_count].view(hifloat4)
  return np.moveaxis(scale, 0, axis), np.moveaxis(element, 0, axis)


def _dequantize_axis0(scale_words, element_codes):
  group_count, column_count = scale_words.shape
  result = np.zeros(element_codes.shape, dtype=np.float32)
  with np.errstate(all="ignore"):
    for group_index in range(group_count):
      group_start = group_index * 64
      for column_index in range(column_count):
        word = int(scale_words[group_index, column_index])
        base_code = word & 0xFF
        if base_code == 0xFF:
          result[group_start:group_start + 64, column_index] = np.float32(
              np.nan)
          continue

        exponent8 = np.array(
            [(word >> (8 + bit_index)) & 1 for bit_index in range(8)],
            dtype=np.float32)
        exponent8_expanded = np.zeros(16, dtype=np.float32)
        for peak_index in range(8):
          exponent8_expanded[2 * peak_index:2 * peak_index + 2] = (
              exponent8[peak_index])
        exponent16 = np.array(
            [(word >> (16 + bit_index)) & 1 for bit_index in range(16)],
            dtype=np.float32)
        offsets16 = exponent16 + exponent8_expanded
        offsets64 = np.zeros(64, dtype=np.float32)
        for peak_index in range(16):
          offsets64[4 * peak_index:4 * peak_index + 4] = offsets16[peak_index]

        raw_codes = (element_codes[group_start:group_start + 64,
                                   column_index] & np.uint8(0x0F))
        magnitudes = (raw_codes & np.uint8(7)).astype(np.float32)
        magnitudes *= np.float32(0.25)
        signs = np.where((raw_codes & np.uint8(8)) != 0, np.float32(-1),
                         np.float32(1)).astype(np.float32)
        group_result = _e6m2_value(base_code) * _pow2_float32(offsets64)
        group_result = group_result * magnitudes
        result[group_start:group_start + 64,
               column_index] = group_result * signs
  return result


def hifloat4_dequantize(scale, element, axis=-1):
  """Decodes exact HiFloat4 typed arrays into a new float32 array."""
  if (not isinstance(scale, np.ndarray) or
      scale.dtype != _HIFLOAT4_SCALE_DTYPE):
    raise TypeError("scale must be a hifloat4_scale numpy array")
  if not isinstance(element, np.ndarray) or element.dtype != _HIFLOAT4_DTYPE:
    raise TypeError("element must be a hifloat4 numpy array")
  axis = _normalize_axis(axis, element.ndim)
  expected_scale_shape = element.shape[:axis] + (
      (element.shape[axis] + 63) // 64,
  ) + element.shape[axis + 1:]
  if scale.shape != expected_scale_shape:
    raise ValueError("scale shape does not match the element grouping axis")

  moved_element = np.moveaxis(element, axis, 0)
  moved_scale = np.moveaxis(scale, axis, 0)
  row_count = moved_element.shape[0]
  other_shape = moved_element.shape[1:]
  column_count = _column_count(other_shape)
  padded_rows = ((row_count + 63) // 64) * 64
  scale_matrix = moved_scale.view(np.uint32).reshape(padded_rows // 64,
                                                     column_count)
  element_matrix = moved_element.view(np.uint8).reshape(row_count,
                                                        column_count)
  padded_codes = np.zeros((padded_rows, column_count), dtype=np.uint8)
  padded_codes[:row_count] = element_matrix
  result = _dequantize_axis0(scale_matrix, padded_codes)
  output = result[:row_count].reshape((row_count,) + other_shape)
  return np.moveaxis(output, 0, axis)
