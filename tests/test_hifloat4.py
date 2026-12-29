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

import operator
import pickle
import warnings

import numpy as np
import pytest

import en_dtypes as en
from en_dtypes import hifloat4_dequantize
from en_dtypes import hifloat4_quantize
from en_dtypes._hifloat4 import _e6m2_reciprocal
from en_dtypes._hifloat4 import _hifloat4_scale_from_le_bytes
from en_dtypes._hifloat4 import _hifloat4_scale_to_le_bytes
from en_dtypes._hifloat4 import _pack_hifloat4_elements
from en_dtypes._hifloat4 import _to_bf16
from en_dtypes._hifloat4 import _unpack_hifloat4_elements
from tests.hifloat4_reference import _e6m2_reciprocal_division
from tests.hifloat4_reference import _e6m2_reciprocal_lookup
from tests.hifloat4_reference import reference_hifx4_axis0


HIFLOAT4 = en.hifloat4
HIFLOAT4_SCALE = en.hifloat4_scale
SCALE_WORDS = np.array([0x00000000, 0x123456FF, 0xFFFFFFFF],
                       dtype=np.uint32)


def test_hifloat4_dtype_registration():
  dtype = np.dtype(HIFLOAT4)
  assert dtype.name == "hifloat4"
  assert dtype.type is HIFLOAT4
  assert np.dtype("hifloat4") == dtype
  assert dtype != np.dtype(en.float4_e1m2)
  assert HIFLOAT4 is not en.float4_e1m2
  assert dtype.itemsize == 1
  assert dtype.kind == "V"
  assert dtype.char == "4"
  assert np.zeros(2, dtype=HIFLOAT4).dtype.name == "hifloat4"


def test_hifloat4_scale_dtype_registration():
  dtype = np.dtype(HIFLOAT4_SCALE)
  assert dtype.name == "hifloat4_scale"
  assert dtype.type is HIFLOAT4_SCALE
  assert np.dtype("hifloat4_scale") == dtype
  assert np.dtype("hifloat4_scale").type is HIFLOAT4_SCALE
  assert dtype.itemsize == 4
  assert dtype.kind == "V"
  assert dtype.char == "5"
  assert np.zeros(2, dtype=HIFLOAT4_SCALE).dtype.name == "hifloat4_scale"


def _assert_symmetric_views(source, first_dtype, second_dtype):
  first = source.view(first_dtype)
  second = first.view(second_dtype)
  first_again = second.view(first_dtype)
  for view in (first, second, first_again):
    assert view.shape == source.shape
    assert view.strides == source.strides
    assert (view.__array_interface__["data"][0] ==
            source.__array_interface__["data"][0])
    assert np.shares_memory(view, source)
    assert np.shares_memory(source, view)
  assert np.shares_memory(first, second)
  assert np.shares_memory(second, first)
  assert first.dtype == np.dtype(first_dtype)
  assert second.dtype == np.dtype(second_dtype)
  assert first_again.dtype == np.dtype(first_dtype)
  np.testing.assert_array_equal(first_again.view(np.uint8), source)


def test_hifloat4_views_preserve_all_bytes_and_layout():
  raw = np.arange(256, dtype=np.uint8)
  sources = [
      raw,
      raw[17:18].reshape(()),
      raw.reshape(16, 16),
      raw.reshape(16, 16, order="F"),
      raw[3:253:5],
      raw[::2],
      raw[::-1],
      raw.reshape(16, 16)[:, ::2],
      raw.reshape(32, 8)[1::3, ::-2],
  ]
  for source in sources:
    _assert_symmetric_views(source, HIFLOAT4, en.float4_e1m2)
    _assert_symmetric_views(source, en.float4_e1m2, HIFLOAT4)
    np.testing.assert_array_equal(raw, np.arange(256, dtype=np.uint8))


def _hifloat4_code(value):
  return int(np.asarray(value, dtype=HIFLOAT4).view(np.uint8)) & 0x0F


@pytest.mark.parametrize("dtype,bits", [
    (HIFLOAT4, 4),
    (en.float4_e2m1, 4),
    (en.float4_e1m2, 4),
    (en.float6_e2m3, 6),
    (en.float6_e3m2, 6),
])
def test_arbitrary_high_storage_bits_full_comparison_matrix(dtype, bits):
  del bits  # Every physical byte is covered, including unused high bits.
  values = np.arange(256, dtype=np.uint8).view(dtype)
  floats = values.astype(np.float64)
  for op in (np.equal, np.not_equal, np.less, np.less_equal, np.greater,
             np.greater_equal):
    np.testing.assert_array_equal(
        op(values[:, None], values[None, :]),
        op(floats[:, None], floats[None, :]),
        err_msg=f"{dtype.__name__}: {op.__name__}")


@pytest.mark.parametrize("dtype,bits", [
    (HIFLOAT4, 4),
    (en.float4_e2m1, 4),
    (en.float4_e1m2, 4),
    (en.float6_e2m3, 6),
    (en.float6_e3m2, 6),
])
def test_arbitrary_high_storage_bits_scalar_comparisons(dtype, bits):
  low = 0x01
  high = low | (1 << bits)
  left = dtype(np.array(low, dtype=np.uint8).view(dtype))
  right = dtype(np.array(high, dtype=np.uint8).view(dtype))
  assert int(np.asarray(left, dtype=dtype).view(np.uint8)) == low
  assert int(np.asarray(right, dtype=dtype).view(np.uint8)) == high
  assert float(left) == float(right)
  for op in (operator.eq, operator.ne, operator.lt, operator.le, operator.gt,
             operator.ge):
    expected = op(float(left), float(right))
    assert op(left, right) == expected
    assert op(right, left) == expected


@pytest.mark.parametrize("dtype,bits", [
    (HIFLOAT4, 4),
    (en.float4_e2m1, 4),
    (en.float4_e1m2, 4),
    (en.float6_e2m3, 6),
    (en.float6_e3m2, 6),
])
def test_arbitrary_high_storage_bits_nextafter_equal_returns_target(dtype, bits):
  high_bit = 1 << bits
  sign = 1 << (bits - 1)
  for low in (0x01, sign | 0x01):
    high = low | high_bit
    for from_code, to_code in ((low, high), (high, low)):
      from_raw = np.array([from_code], dtype=np.uint8)
      to_raw = np.array([to_code], dtype=np.uint8)
      from_value = from_raw.view(dtype)
      to_value = to_raw.view(dtype)
      assert float(from_value[0]) == float(to_value[0])

      actual = np.nextafter(from_value, to_value)

      np.testing.assert_array_equal(actual.view(np.uint8), [to_code])
      np.testing.assert_array_equal(from_raw, [from_code])
      np.testing.assert_array_equal(to_raw, [to_code])


@pytest.mark.parametrize("dtype,bits,mantissa_bits", [
    (HIFLOAT4, 4, 2),
    (en.float4_e2m1, 4, 1),
    (en.float4_e1m2, 4, 2),
    (en.float6_e2m3, 6, 3),
    (en.float6_e3m2, 6, 2),
])
def test_arbitrary_high_storage_bits_nextafter_steps_canonically(
    dtype, bits, mantissa_bits):
  high_bit = 1 << bits
  sign = 1 << (bits - 1)
  boundary = (1 << mantissa_bits) - 1
  for from_abs, to_abs, expected_abs in (
      (boundary, boundary + 1, boundary + 1),
      (boundary + 1, boundary, boundary),
  ):
    for sign_bit in (0, sign):
      from_code = sign_bit | from_abs | high_bit
      to_code = sign_bit | to_abs
      from_raw = np.array([from_code], dtype=np.uint8)
      to_raw = np.array([to_code], dtype=np.uint8)

      actual = np.nextafter(from_raw.view(dtype), to_raw.view(dtype))

      np.testing.assert_array_equal(
          actual.view(np.uint8), [sign_bit | expected_abs])
      np.testing.assert_array_equal(from_raw, [from_code])
      np.testing.assert_array_equal(to_raw, [to_code])


def test_hifloat4_numeric_behavior_matches_float4():
  codes = np.arange(16, dtype=np.uint8)
  hifloat = codes.view(HIFLOAT4)
  float4 = codes.view(en.float4_e1m2)
  assert hifloat.dtype != float4.dtype

  for wide_dtype in (np.float32, np.float64):
    np.testing.assert_array_equal(hifloat.astype(wide_dtype),
                                  float4.astype(wide_dtype))
  np.testing.assert_array_equal(hifloat.astype(np.bool_),
                                float4.astype(np.bool_))
  assert [bool(value) for value in hifloat] == [bool(value) for value in float4]

  hifloat_matrix = hifloat[:, None]
  float4_matrix = float4[None, :]
  for op in (np.equal, np.not_equal, np.less, np.less_equal, np.greater,
             np.greater_equal):
    np.testing.assert_array_equal(
        op(hifloat_matrix, hifloat[None, :]),
        op(float4[:, None], float4_matrix),
        err_msg=op.__name__)

  for op in (np.negative, np.absolute, np.positive):
    actual = op(hifloat)
    expected = op(float4)
    assert actual.dtype == np.dtype(HIFLOAT4)
    assert expected.dtype == np.dtype(en.float4_e1m2)
    np.testing.assert_array_equal(actual.view(np.uint8) & 0x0F,
                                  expected.view(np.uint8) & 0x0F)

  float64 = float4.astype(np.float64)
  for code, value in enumerate(float64):
    scalar = HIFLOAT4(value)
    assert type(scalar) is HIFLOAT4
    assert scalar.dtype == np.dtype(HIFLOAT4)
    assert _hifloat4_code(scalar) == code

    array = np.array([value], dtype=np.float64).astype(HIFLOAT4)
    assert array.dtype == np.dtype(HIFLOAT4)
    np.testing.assert_array_equal(array.view(np.uint8) & 0x0F, [code])
    np.testing.assert_array_equal(
        array.astype(np.float64).astype(HIFLOAT4).view(np.uint8) & 0x0F,
        [code])

    zero_dim = np.asarray(value, dtype=np.float64).astype(HIFLOAT4)
    assert zero_dim.shape == ()
    assert zero_dim.dtype == np.dtype(HIFLOAT4)
    assert _hifloat4_code(zero_dim) == code
    roundtrip = zero_dim.astype(np.float64).astype(HIFLOAT4)
    assert roundtrip.dtype == np.dtype(HIFLOAT4)
    assert _hifloat4_code(roundtrip) == code


def _assert_scale_words(value, expected):
  array = np.asarray(value)
  assert array.dtype == np.dtype(HIFLOAT4_SCALE)
  expected = np.asarray(expected, dtype=np.uint32).reshape(array.shape)
  np.testing.assert_array_equal(array.view(np.uint32), expected)


def test_hifloat4_scale_construction_and_raw_setitem():
  for word in SCALE_WORDS:
    for integer in (int(word), np.uint32(word)):
      scalar = HIFLOAT4_SCALE(integer)
      assert type(scalar) is HIFLOAT4_SCALE
      assert scalar.dtype == np.dtype(HIFLOAT4_SCALE)
      _assert_scale_words(scalar, word)
      _assert_scale_words(HIFLOAT4_SCALE(scalar), word)

  values = np.zeros(3, dtype=HIFLOAT4_SCALE)
  _assert_scale_words(values, np.zeros(3, dtype=np.uint32))
  for index, word in enumerate(SCALE_WORDS):
    values[index] = int(word)
  _assert_scale_words(values, SCALE_WORDS)
  assert not bool(values[0])
  assert bool(values[1])
  assert bool(values[2])
  assert np.count_nonzero(values) == 2
  np.testing.assert_array_equal(np.flatnonzero(values), [1, 2])


@pytest.mark.parametrize("args", [(3,), (1, 4), (5, 11, 2)])
def test_hifloat4_scale_arange_is_rejected(args):
  with pytest.raises((TypeError, ValueError)):
    np.arange(*args, dtype=HIFLOAT4_SCALE)


def test_hifloat4_scale_copy_index_and_pickle_preserve_words():
  values = SCALE_WORDS.view(HIFLOAT4_SCALE)
  assert values.dtype.type is HIFLOAT4_SCALE
  _assert_scale_words(values, SCALE_WORDS)
  _assert_scale_words(np.copy(values), SCALE_WORDS)
  _assert_scale_words(np.copy(values[::-1]), SCALE_WORDS[::-1])
  _assert_scale_words(values.byteswap(), SCALE_WORDS.byteswap())
  _assert_scale_words(values.byteswap().byteswap(), SCALE_WORDS)

  strided = np.zeros(6, dtype=HIFLOAT4_SCALE)[::2]
  strided[...] = values
  _assert_scale_words(strided, SCALE_WORDS)

  zero_dim = values[1:2].reshape(())
  scalar = zero_dim[()]
  assert type(scalar) is HIFLOAT4_SCALE
  _assert_scale_words(zero_dim, SCALE_WORDS[1])
  _assert_scale_words(scalar, SCALE_WORDS[1])
  _assert_scale_words(np.copy(scalar), SCALE_WORDS[1])

  for value, expected in ((values, SCALE_WORDS),
                          (zero_dim, SCALE_WORDS[1]),
                          (scalar, SCALE_WORDS[1])):
    restored = pickle.loads(pickle.dumps(value))
    if np.ndim(value) == 0 and isinstance(value, HIFLOAT4_SCALE):
      assert type(restored) is HIFLOAT4_SCALE
    _assert_scale_words(restored, expected)

  for value, word in zip(values, SCALE_WORDS):
    restored = pickle.loads(pickle.dumps(value))
    assert type(restored) is HIFLOAT4_SCALE
    _assert_scale_words(restored, word)


@pytest.mark.parametrize("word", [-1, 2**32, 2**64])
def test_hifloat4_scale_rejects_out_of_range_words(word):
  with pytest.raises((OverflowError, ValueError)):
    HIFLOAT4_SCALE(word)
  values = np.zeros(1, dtype=HIFLOAT4_SCALE)
  with pytest.raises((OverflowError, ValueError)):
    values[0] = word
  _assert_scale_words(values, [0])


@pytest.mark.parametrize("value", [1.0, "1", None, object()])
def test_hifloat4_scale_rejects_noninteger_values(value):
  with pytest.raises(TypeError):
    HIFLOAT4_SCALE(value)
  values = np.zeros(1, dtype=HIFLOAT4_SCALE)
  with pytest.raises(TypeError):
    values[0] = value
  _assert_scale_words(values, [0])


def test_hifloat4_scale_has_no_numeric_casts_or_arithmetic():
  values = SCALE_WORDS.view(HIFLOAT4_SCALE)
  with pytest.raises(TypeError):
    values.astype(np.float32)
  with pytest.raises(TypeError):
    values.astype(np.uint32)
  with pytest.raises(TypeError):
    np.add(values, values)


def test_hifloat4_finfo_reuses_e1m2_values():
  info = en.finfo(HIFLOAT4)
  reference = en.finfo(en.float4_e1m2)
  assert info.dtype == np.dtype(HIFLOAT4)
  assert en.finfo("hifloat4") is info
  for name in ("bits", "machep", "negep", "nexp", "nmant", "iexp",
               "maxexp", "minexp", "precision"):
    assert getattr(info, name) == getattr(reference, name), name
  for name in ("eps", "epsneg", "max", "min", "resolution", "tiny",
               "smallest_normal", "smallest_subnormal"):
    value = getattr(info, name)
    expected = getattr(reference, name)
    assert type(value) is HIFLOAT4, name
    assert float(value) == float(expected), name
    assert _hifloat4_code(value) == int(
        np.asarray(expected).view(np.uint8)) & 0x0F, name


def _assert_element_layout(source, expected_packed):
  original = source.copy()
  element = source.view(HIFLOAT4)
  packed = _pack_hifloat4_elements(element)
  assert packed.dtype == np.dtype(np.uint8)
  assert packed.shape == element.shape[:-1] + ((element.shape[-1] + 1) // 2,)
  np.testing.assert_array_equal(packed, expected_packed)

  unpacked = _unpack_hifloat4_elements(packed, element.shape[-1])
  assert unpacked.dtype == np.dtype(HIFLOAT4)
  assert unpacked.shape == element.shape
  np.testing.assert_array_equal(unpacked.view(np.uint8), original & 0x0F)
  np.testing.assert_array_equal(_pack_hifloat4_elements(unpacked), packed)
  np.testing.assert_array_equal(source, original)


def test_hifloat4_raw_element_golden_and_odd_tail():
  raw = np.array([0xA1, 0xB2, 0xC3], dtype=np.uint8)
  packed = _pack_hifloat4_elements(raw.view(HIFLOAT4))
  np.testing.assert_array_equal(packed, [0x21, 0x03])

  unpacked = _unpack_hifloat4_elements(packed, 3)
  assert unpacked.dtype == np.dtype(HIFLOAT4)
  np.testing.assert_array_equal(unpacked.view(np.uint8), [1, 2, 3])
  np.testing.assert_array_equal(raw, [0xA1, 0xB2, 0xC3])
  np.testing.assert_array_equal(packed, [0x21, 0x03])

  arbitrary_tail = np.array([0x21, 0xF3], dtype=np.uint8)
  unpacked = _unpack_hifloat4_elements(arbitrary_tail, 3)
  np.testing.assert_array_equal(unpacked.view(np.uint8), [1, 2, 3])
  np.testing.assert_array_equal(arbitrary_tail, [0x21, 0xF3])


def test_hifloat4_raw_element_all_codes_in_both_nibbles():
  codes = np.arange(16, dtype=np.uint8)
  raw = np.empty(32, dtype=np.uint8)
  raw[0::2] = codes | 0xA0
  raw[1::2] = codes | 0x50
  _assert_element_layout(raw, codes * 17)


@pytest.mark.parametrize("order", ["C", "F"])
def test_hifloat4_raw_element_logical_order_and_negative_strides(order):
  logical = np.array([[0xA1, 0xB2, 0xC3], [0xD4, 0xE5, 0xF6]],
                     dtype=np.uint8)
  source = np.array(logical, copy=True, order=order)
  _assert_element_layout(source, [[0x21, 0x03], [0x54, 0x06]])
  _assert_element_layout(source[::-1, ::-1],
                         [[0x56, 0x04], [0x23, 0x01]])


@pytest.mark.parametrize("shape", [(0,), (2, 0), (0, 3), (2, 0, 5)])
def test_hifloat4_raw_element_empty_axes(shape):
  source = np.zeros(shape, dtype=np.uint8)
  packed = _pack_hifloat4_elements(source.view(HIFLOAT4))
  assert packed.shape == shape[:-1] + ((shape[-1] + 1) // 2,)
  assert packed.dtype == np.dtype(np.uint8)
  unpacked = _unpack_hifloat4_elements(packed, shape[-1])
  assert unpacked.shape == shape
  assert unpacked.dtype == np.dtype(HIFLOAT4)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, en.float4_e1m2])
def test_pack_hifloat4_elements_rejects_wrong_dtype(dtype):
  with pytest.raises(TypeError):
    _pack_hifloat4_elements(np.zeros(3, dtype=dtype))


def test_pack_hifloat4_elements_rejects_zero_dimensional_input():
  with pytest.raises(ValueError):
    _pack_hifloat4_elements(np.zeros((), dtype=HIFLOAT4))


@pytest.mark.parametrize("dtype", [np.uint16, np.float32, HIFLOAT4])
def test_unpack_hifloat4_elements_rejects_wrong_dtype(dtype):
  with pytest.raises(TypeError):
    _unpack_hifloat4_elements(np.zeros(2, dtype=dtype), 3)


@pytest.mark.parametrize("last_axis_size", [-1, 0, 1, 2, 5])
def test_unpack_hifloat4_elements_rejects_inconsistent_length(last_axis_size):
  with pytest.raises(ValueError):
    _unpack_hifloat4_elements(np.zeros(2, dtype=np.uint8), last_axis_size)


@pytest.mark.parametrize("last_axis_size", [1.0, "3", None])
def test_unpack_hifloat4_elements_rejects_noninteger_length(last_axis_size):
  with pytest.raises(TypeError):
    _unpack_hifloat4_elements(np.zeros(2, dtype=np.uint8), last_axis_size)


def test_unpack_hifloat4_elements_rejects_zero_dimensional_input():
  with pytest.raises(ValueError):
    _unpack_hifloat4_elements(np.array(0, dtype=np.uint8), 0)


def _scale_from_word(word):
  return np.array(word, dtype=np.uint32).view(HIFLOAT4_SCALE)


def test_hifloat4_scale_little_endian_golden_zero_dimensional():
  scale = _scale_from_word(0x123456FF)
  packed = _hifloat4_scale_to_le_bytes(scale)
  assert packed.dtype == np.dtype(np.uint8)
  assert packed.shape == (4,)
  np.testing.assert_array_equal(packed, [0xFF, 0x56, 0x34, 0x12])

  restored = _hifloat4_scale_from_le_bytes(packed, ())
  assert restored.dtype == np.dtype(HIFLOAT4_SCALE)
  assert restored.shape == ()
  np.testing.assert_array_equal(restored.view(np.uint32),
                                np.array(0x123456FF, dtype=np.uint32))
  np.testing.assert_array_equal(scale.view(np.uint32),
                                np.array(0x123456FF, dtype=np.uint32))
  np.testing.assert_array_equal(packed, [0xFF, 0x56, 0x34, 0x12])


@pytest.mark.parametrize("bit", range(32))
def test_hifloat4_scale_little_endian_every_one_hot_bit(bit):
  word = 1 << bit
  packed = _hifloat4_scale_to_le_bytes(_scale_from_word(word))
  expected = np.zeros(4, dtype=np.uint8)
  expected[bit // 8] = 1 << (bit % 8)
  np.testing.assert_array_equal(packed, expected)
  restored = _hifloat4_scale_from_le_bytes(packed, ())
  np.testing.assert_array_equal(restored.view(np.uint32),
                                np.array(word, dtype=np.uint32))


@pytest.mark.parametrize(("word", "expected"), [
    (0x00000000, [0x00, 0x00, 0x00, 0x00]),
    (0x00000001, [0x01, 0x00, 0x00, 0x00]),
    (0x00000040, [0x40, 0x00, 0x00, 0x00]),
    (0x0000007F, [0x7F, 0x00, 0x00, 0x00]),
    (0x00000080, [0x80, 0x00, 0x00, 0x00]),
    (0x000000FE, [0xFE, 0x00, 0x00, 0x00]),
    (0x000000FF, [0xFF, 0x00, 0x00, 0x00]),
    (0xFFFFFFFF, [0xFF, 0xFF, 0xFF, 0xFF]),
])
def test_hifloat4_scale_opaque_words_round_trip(word, expected):
  scale = _scale_from_word(word)
  packed = _hifloat4_scale_to_le_bytes(scale)
  np.testing.assert_array_equal(packed, expected)
  restored = _hifloat4_scale_from_le_bytes(packed, ())
  np.testing.assert_array_equal(restored.view(np.uint32),
                                np.array(word, dtype=np.uint32))


@pytest.mark.parametrize("order", ["C", "F"])
def test_hifloat4_scale_multidimensional_strided_exact_round_trip(order):
  rng = np.random.RandomState(20261227)
  words = rng.randint(0, 2**32, size=(3, 5), dtype=np.uint32)
  scale = np.array(words, copy=True, order=order).view(HIFLOAT4_SCALE)
  shifts = np.array([0, 8, 16, 24], dtype=np.uint32)
  for value in (scale, scale[::-1, ::-1], scale[:, ::2]):
    original = value.view(np.uint32).copy()
    packed = _hifloat4_scale_to_le_bytes(value)
    assert packed.shape == value.shape + (4,)
    expected = ((original[..., None] >> shifts) & np.uint32(0xFF)).astype(
        np.uint8)
    np.testing.assert_array_equal(packed, expected)

    restored = _hifloat4_scale_from_le_bytes(packed, value.shape)
    assert restored.dtype == np.dtype(HIFLOAT4_SCALE)
    np.testing.assert_array_equal(restored.view(np.uint32), original)
    from_strided = _hifloat4_scale_from_le_bytes(packed[::-1], value.shape)
    np.testing.assert_array_equal(from_strided.view(np.uint32), original[::-1])
    np.testing.assert_array_equal(value.view(np.uint32), original)
    np.testing.assert_array_equal(packed, expected)


@pytest.mark.parametrize("shape", [(0,), (2, 0), (0, 3)])
def test_hifloat4_scale_empty_shapes_round_trip(shape):
  scale = np.zeros(shape, dtype=np.uint32).view(HIFLOAT4_SCALE)
  packed = _hifloat4_scale_to_le_bytes(scale)
  assert packed.shape == shape + (4,)
  restored = _hifloat4_scale_from_le_bytes(packed, shape)
  assert restored.shape == shape
  assert restored.dtype == np.dtype(HIFLOAT4_SCALE)


@pytest.mark.parametrize("dtype", [np.uint32, np.uint8, HIFLOAT4])
def test_hifloat4_scale_to_le_bytes_rejects_wrong_dtype(dtype):
  with pytest.raises(TypeError):
    _hifloat4_scale_to_le_bytes(np.zeros(2, dtype=dtype))


@pytest.mark.parametrize("dtype", [np.uint16, np.uint32, HIFLOAT4_SCALE])
def test_hifloat4_scale_from_le_bytes_rejects_wrong_dtype(dtype):
  with pytest.raises(TypeError):
    _hifloat4_scale_from_le_bytes(np.zeros((2, 4), dtype=dtype), (2,))


@pytest.mark.parametrize("last_axis_size", [0, 3, 5])
def test_hifloat4_scale_from_le_bytes_rejects_wrong_raw_length(last_axis_size):
  packed = np.zeros((2, last_axis_size), dtype=np.uint8)
  with pytest.raises(ValueError):
    _hifloat4_scale_from_le_bytes(packed, (2,))


def test_hifloat4_scale_from_le_bytes_rejects_zero_dimensional_input():
  with pytest.raises(ValueError):
    _hifloat4_scale_from_le_bytes(np.array(0, dtype=np.uint8), ())


@pytest.mark.parametrize("shape", [(3, 2), (2, 4), (2, 3, 1), (2, -3)])
def test_hifloat4_scale_from_le_bytes_rejects_inconsistent_shape(shape):
  packed = np.zeros((2, 3, 4), dtype=np.uint8)
  with pytest.raises(ValueError):
    _hifloat4_scale_from_le_bytes(packed, shape)


@pytest.mark.parametrize("shape", [(2.0, 3), (2, "3"), None])
def test_hifloat4_scale_from_le_bytes_rejects_noninteger_shape(shape):
  packed = np.zeros((2, 3, 4), dtype=np.uint8)
  with pytest.raises(TypeError):
    _hifloat4_scale_from_le_bytes(packed, shape)


def test_hifloat4_raw_codecs_are_not_public_exports():
  names = (
      "_pack_hifloat4_elements",
      "_unpack_hifloat4_elements",
      "_hifloat4_scale_to_le_bytes",
      "_hifloat4_scale_from_le_bytes",
  )
  for name in names:
    assert name not in en.__all__
    assert not hasattr(en, name)


def _reference_for_axis(x, axis):
  values = np.asarray(x, dtype=np.float32)
  axis = axis % values.ndim
  moved = np.moveaxis(values, axis, 0)
  row_count = moved.shape[0]
  other_shape = moved.shape[1:]
  column_count = int(np.prod(other_shape, dtype=np.intp))
  matrix = moved.reshape(row_count, column_count)
  padded_rows = ((row_count + 63) // 64) * 64
  padded = np.zeros((padded_rows, column_count), dtype=np.float32)
  padded[:row_count] = matrix

  words, codes, output = reference_hifx4_axis0(padded)
  scale_shape = (padded_rows // 64,) + other_shape
  padded_shape = (padded_rows,) + other_shape
  words = np.moveaxis(words.reshape(scale_shape), 0, axis)
  codes = np.moveaxis(codes.reshape(padded_shape)[:row_count], 0, axis)
  output = np.moveaxis(output.reshape(padded_shape)[:row_count], 0, axis)
  return words, codes, output


def _assert_quantize_parity(x, axis, canonical_nan=False):
  values = np.asarray(x, dtype=np.float32)
  original = values.copy()
  expected_words, expected_codes, expected_output = _reference_for_axis(
      values, axis)
  if canonical_nan:
    # The raw scale stores only E6M2 NaN (0xFF), never an input NaN payload or
    # sign. NumPy/platform arithmetic may produce different NaN words, while
    # the public raw model requires positive canonical NaN output.
    expected_output = np.where(np.isnan(expected_output), np.float32(np.nan),
                               expected_output)

  scale, element = hifloat4_quantize(x, axis=axis)
  normalized_axis = axis % values.ndim
  expected_scale_shape = values.shape[:normalized_axis] + (
      (values.shape[normalized_axis] + 63) // 64,
  ) + values.shape[normalized_axis + 1:]
  assert scale.dtype == np.dtype(en.hifloat4_scale)
  assert scale.shape == expected_scale_shape
  assert element.dtype == np.dtype(en.hifloat4)
  assert element.shape == values.shape
  np.testing.assert_array_equal(scale.view(np.uint32), expected_words)
  np.testing.assert_array_equal(element.view(np.uint8) & np.uint8(0x0F),
                                expected_codes)

  output = hifloat4_dequantize(scale, element, axis=axis)
  assert output.dtype == np.dtype(np.float32)
  assert output.shape == values.shape
  np.testing.assert_array_equal(output.view(np.uint32),
                                expected_output.view(np.uint32))
  np.testing.assert_array_equal(values, original)
  return scale, element, output


@pytest.mark.parametrize(("shape", "axis"), [
    ((130, 3), 0),
    ((3, 70), -1),
    ((4, 8, 64), -1),
    ((2, 3, 65, 4), 2),
])
def test_quantize_dequantize_fixed_seed_reference_parity(shape, axis):
  rng = np.random.RandomState(20261227)
  values = rng.standard_normal(shape).astype(np.float32)
  scale, element, _ = _assert_quantize_parity(values, axis)
  if shape == (2, 3, 65, 4):
    assert element.shape == (2, 3, 65, 4)
    assert scale.shape == (2, 3, 2, 4)


def test_quantize_zero_block_raw_golden():
  values = np.zeros((64, 2), dtype=np.float32)
  scale, element, output = _assert_quantize_parity(values, 0)
  np.testing.assert_array_equal(scale.view(np.uint32), np.zeros((1, 2),
                                                                  np.uint32))
  np.testing.assert_array_equal(element.view(np.uint8),
                                np.zeros((64, 2), np.uint8))
  np.testing.assert_array_equal(output.view(np.uint32),
                                np.zeros((64, 2), np.uint32))


def test_quantize_s1p2_half_away_saturation_and_sign_golden():
  values = np.zeros(64, dtype=np.float32)
  magnitudes = np.array(
      [0.125, 0.375, 0.625, 0.875, 1.125, 1.375, 1.625, 1.875],
      dtype=np.float32)
  values[:8] = magnitudes
  values[8:16] = -magnitudes
  values[63] = 7.0

  scale, element, output = _assert_quantize_parity(values, 0)
  assert int(scale.view(np.uint32)[0]) & 0xFF == 0xC0
  expected_magnitude_codes = np.array([1, 2, 3, 4, 5, 6, 7, 7],
                                      dtype=np.uint8)
  expected_codes = np.concatenate(
      (expected_magnitude_codes, expected_magnitude_codes | np.uint8(8)))
  np.testing.assert_array_equal(element.view(np.uint8)[:16], expected_codes)
  expected_output = np.concatenate((expected_magnitude_codes.astype(np.float32),
                                    -expected_magnitude_codes.astype(np.float32)))
  np.testing.assert_array_equal(output[:16] * np.float32(4), expected_output)


def test_quantize_peak_thresholds_raw_golden():
  values = np.zeros(64, dtype=np.float32)
  values[63] = 7.0
  values[0] = 4.0
  values[8] = 2.0
  values[16] = np.nextafter(np.float32(4), np.float32(0), dtype=np.float32)
  values[24] = np.nextafter(np.float32(2), np.float32(0), dtype=np.float32)
  values[32] = np.nextafter(np.float32(4), np.float32(np.inf), dtype=np.float32)

  scale, _, _ = _assert_quantize_parity(values, 0)
  word = int(scale.view(np.uint32)[0])
  assert word & 0xFF == 0xC0
  assert (word >> 8) & 0xFF == 0x91
  assert (word >> 16) & 0xFFFF == 0x8115


@pytest.mark.parametrize(("value", "expected"), [
    (0.998046875, 1.0),
    (1.12890625, 1.125),
])
def test_bf16_midpoints_round_nearest_even(value, expected):
  actual = np.float32(_to_bf16(np.float32(value)))
  np.testing.assert_array_equal(actual.view(np.uint32),
                                np.float32(expected).view(np.uint32))


def test_quantize_e6m2_clamps_and_rounding_midpoints_golden():
  reciprocal_seven = np.float32(73.0 / 512.0)
  targets = [
      2.0 ** -48,
      1.125 * 2.0 ** -48,
      1.1328125 * 2.0 ** -48,
      1.125,
      1.1328125,
      1.375,
      49152.0,
      50000.0,
  ]
  maxima = [np.float32(2.0 ** -48)]
  maxima.extend(np.float32(target / reciprocal_seven) for target in targets)
  values = np.zeros((64, len(maxima)), dtype=np.float32)
  values[63] = maxima

  scale, _, _ = _assert_quantize_parity(values, 0)
  expected_codes = np.array([0, 0, 0, 1, 192, 193, 194, 254, 254],
                            dtype=np.uint32)
  np.testing.assert_array_equal(scale.view(np.uint32) & np.uint32(0xFF),
                                expected_codes.reshape(1, -1))


@pytest.mark.parametrize("dtype", [
    np.float16,
    np.float32,
    np.float64,
    np.int8,
    np.int64,
    np.uint8,
    np.uint64,
    "list",
])
def test_quantize_source_dtypes_have_one_float32_coercion(dtype):
  integers = (np.arange(130, dtype=np.int16).reshape(65, 2) % 8)
  baseline = integers.astype(np.float32)
  expected_scale, expected_element = hifloat4_quantize(baseline, axis=0)
  expected_output = hifloat4_dequantize(expected_scale, expected_element, axis=0)
  values = baseline.tolist() if dtype == "list" else baseline.astype(dtype)

  scale, element = hifloat4_quantize(values, axis=0)
  np.testing.assert_array_equal(scale.view(np.uint32),
                                expected_scale.view(np.uint32))
  np.testing.assert_array_equal(element.view(np.uint8),
                                expected_element.view(np.uint8))
  output = hifloat4_dequantize(scale, element, axis=0)
  np.testing.assert_array_equal(output.view(np.uint32),
                                expected_output.view(np.uint32))
  _assert_quantize_parity(values, 0)


@pytest.mark.parametrize("dtype", [
    en.float4_e2m1,
    en.float4_e1m2,
    en.hifloat4,
    en.float6_e2m3,
    en.float6_e3m2,
    en.float8_e8m0,
    en.float8_e6m2fnu,
    en.hifloat8,
])
def test_quantize_accepts_package_real_custom_floats_exactly(dtype):
  source = np.linspace(0.25, 1.75, 128).astype(np.float32).reshape(64, 2)
  values = source.astype(dtype)
  baseline = values.astype(np.float32)
  expected_scale, expected_element = hifloat4_quantize(baseline, axis=0)
  expected_output = hifloat4_dequantize(
      expected_scale, expected_element, axis=0)
  original = values.view(np.uint8).copy()
  values.setflags(write=False)

  scale, element = hifloat4_quantize(values, axis=0)
  output = hifloat4_dequantize(scale, element, axis=0)
  np.testing.assert_array_equal(scale.view(np.uint32),
                                expected_scale.view(np.uint32))
  np.testing.assert_array_equal(element.view(np.uint8),
                                expected_element.view(np.uint8))
  np.testing.assert_array_equal(output.view(np.uint32),
                                expected_output.view(np.uint32))
  np.testing.assert_array_equal(values.view(np.uint8), original)
  assert not values.flags.writeable


def test_quantize_non_contiguous_read_only_input_does_not_mutate():
  storage = (np.arange(3 * 140, dtype=np.float32).reshape(3, 140) % 19)
  values = storage[:, ::2]
  values.setflags(write=False)
  original = values.copy()
  assert not values.flags.writeable
  _assert_quantize_parity(values, 1)
  assert not values.flags.writeable
  np.testing.assert_array_equal(values, original)


def test_dequantize_non_contiguous_read_only_inputs_do_not_mutate():
  rng = np.random.RandomState(20261227)
  values = rng.standard_normal((2, 70)).astype(np.float32)
  scale, element = hifloat4_quantize(values, axis=1)
  expected = hifloat4_dequantize(scale, element, axis=1)

  scale_storage = np.zeros((2, 4), dtype=np.uint32)
  scale_words = scale_storage[:, ::2]
  scale_words[...] = scale.view(np.uint32)
  strided_scale = scale_words.view(en.hifloat4_scale)
  element_storage = np.zeros((2, 140), dtype=np.uint8)
  element_codes = element_storage[:, ::2]
  element_codes[...] = element.view(np.uint8)
  strided_element = element_codes.view(en.hifloat4)
  strided_scale.setflags(write=False)
  strided_element.setflags(write=False)
  original_words = scale_words.copy()
  original_codes = element_codes.copy()

  actual = hifloat4_dequantize(strided_scale, strided_element, axis=1)
  np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
  np.testing.assert_array_equal(scale_words, original_words)
  np.testing.assert_array_equal(element_codes, original_codes)
  assert not strided_scale.flags.writeable
  assert not strided_element.flags.writeable


@pytest.mark.parametrize(("shape", "axis", "scale_shape"), [
    ((0, 3), 0, (0, 3)),
    ((3, 0), -1, (3, 0)),
    ((2, 0, 4), 1, (2, 0, 4)),
    ((0, 65), 1, (0, 2)),
])
def test_quantize_dequantize_empty_axes(shape, axis, scale_shape):
  values = np.zeros(shape, dtype=np.float32)
  scale, element = hifloat4_quantize(values, axis=axis)
  assert scale.shape == scale_shape
  assert element.shape == shape
  assert scale.dtype == np.dtype(en.hifloat4_scale)
  assert element.dtype == np.dtype(en.hifloat4)
  output = hifloat4_dequantize(scale, element, axis=axis)
  assert output.shape == shape
  assert output.dtype == np.dtype(np.float32)
  assert output.size == 0


@pytest.mark.parametrize("values", [
    np.array([True, False], dtype=np.bool_),
    np.array([1 + 2j], dtype=np.complex64),
    np.array([1 + 2j], dtype=en.complex32),
    SCALE_WORDS.view(en.hifloat4_scale),
    np.zeros(2, dtype=np.dtype("V1")),
    np.array([1], dtype=object),
    np.array(["1"], dtype=np.str_),
])
def test_quantize_rejects_non_real_and_arbitrary_void_inputs(values):
  original = values.tobytes()
  with pytest.raises(TypeError):
    hifloat4_quantize(values)
  assert values.tobytes() == original


@pytest.mark.parametrize("axis", [2, -3])
def test_quantize_rejects_out_of_range_axis(axis):
  with pytest.raises(ValueError):
    hifloat4_quantize(np.zeros((2, 3), dtype=np.float32), axis=axis)


def test_quantize_rejects_scalar_and_noninteger_axis():
  with pytest.raises(ValueError):
    hifloat4_quantize(np.array(1, dtype=np.float32))
  with pytest.raises(TypeError):
    hifloat4_quantize(np.zeros(64, dtype=np.float32), axis=1.5)


@pytest.mark.parametrize("dtype", [np.uint32, np.float32, en.hifloat4])
def test_dequantize_rejects_wrong_scale_dtype(dtype):
  scale = np.zeros((2, 1), dtype=dtype)
  element = np.zeros((2, 64), dtype=en.hifloat4)
  with pytest.raises(TypeError):
    hifloat4_dequantize(scale, element)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, en.float4_e1m2])
def test_dequantize_rejects_wrong_element_dtype(dtype):
  scale = np.zeros((2, 1), dtype=en.hifloat4_scale)
  element = np.zeros((2, 64), dtype=dtype)
  with pytest.raises(TypeError):
    hifloat4_dequantize(scale, element)


@pytest.mark.parametrize("scale_shape", [(2, 1), (2, 3), (1, 2), (2, 2, 1), ()])
def test_dequantize_rejects_mismatched_scale_shape(scale_shape):
  scale = np.zeros(scale_shape, dtype=en.hifloat4_scale)
  element = np.zeros((2, 65), dtype=en.hifloat4)
  with pytest.raises(ValueError):
    hifloat4_dequantize(scale, element)


@pytest.mark.parametrize("axis", [2, -3])
def test_dequantize_rejects_out_of_range_axis(axis):
  scale = np.zeros((2, 1), dtype=en.hifloat4_scale)
  element = np.zeros((2, 64), dtype=en.hifloat4)
  with pytest.raises(ValueError):
    hifloat4_dequantize(scale, element, axis=axis)


def test_dequantize_rejects_scalar_and_noninteger_axis():
  with pytest.raises(ValueError):
    hifloat4_dequantize(np.zeros((), dtype=en.hifloat4_scale),
                        np.zeros((), dtype=en.hifloat4))
  with pytest.raises(TypeError):
    hifloat4_dequantize(np.zeros(1, dtype=en.hifloat4_scale),
                        np.zeros(64, dtype=en.hifloat4), axis=1.5)


def test_dequantize_nan_scale_propagates_to_all_64_positions():
  words = np.array([[0x000000FF, 0xA55A00FF]], dtype=np.uint32)
  scale = words.view(en.hifloat4_scale)
  codes = np.arange(128, dtype=np.uint8).reshape(64, 2) % 16
  codes[0, 0] = 0
  element = codes.view(en.hifloat4)
  output = hifloat4_dequantize(scale, element, axis=0)
  assert output.shape == (64, 2)
  assert output.dtype == np.dtype(np.float32)
  assert np.isnan(output).all()
  np.testing.assert_array_equal(
      output.view(np.uint32), np.full((64, 2), 0x7FC00000, dtype=np.uint32))
  assert np.count_nonzero(codes == 0) > 0


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_quantize_nonfinite_matches_reference(value):
  values = np.zeros((64, 2), dtype=np.float32)
  values[0, 0] = value
  with warnings.catch_warnings():
    warnings.simplefilter("error")
    _assert_quantize_parity(values, 0, canonical_nan=True)


@pytest.mark.parametrize("word", [0x7FC00000, 0xFFC00000,
                                  0x7F800000, 0xFF800000])
def test_quantize_supported_nonfinite_raw_bits_match_official(word):
  raw = np.zeros((64, 1), dtype=np.uint32)
  raw[0, 0] = word
  values = raw.view(np.float32)
  original = raw.copy()
  with warnings.catch_warnings():
    warnings.simplefilter("error")
    _, _, output = _assert_quantize_parity(values, 0, canonical_nan=True)
  np.testing.assert_array_equal(
      output.view(np.uint32), np.full((64, 1), 0x7FC00000, dtype=np.uint32))
  np.testing.assert_array_equal(raw, original)


@pytest.mark.parametrize(("word", "official_word"), [
    (0x7FC00001, 0x7FC00001),
    (0x7FA00000, 0x7FE00000),
])
def test_quantize_rejects_unrepresentable_nan_payload_without_mutation(
    word, official_word):
  raw = np.zeros((64, 1), dtype=np.uint32)
  raw[0, 0] = word
  values = raw.view(np.float32)
  values.setflags(write=False)
  original = raw.copy()
  with warnings.catch_warnings():
    warnings.simplefilter("error")
    _, _, reference_output = reference_hifx4_axis0(values)
  output_words = reference_output.view(np.uint32)
  # Payload preservation, sign, and propagation vary across NumPy versions and
  # architectures. Allow the official payload or either canonical NaN sign,
  # while requiring NaN output throughout. The public API still rejects the
  # input because no single raw E6M2-scale/S1P2-element behavior is portable.
  assert np.isnan(reference_output).all()
  assert np.all((output_words == official_word) |
                (output_words == 0x7FC00000) |
                (output_words == 0xFFC00000))
  with pytest.raises(ValueError, match="0x{:08X}".format(word)) as exc_info:
    hifloat4_quantize(values, axis=0)
  message = str(exc_info.value)
  assert "0x7FC00000" in message
  assert "0xFFC00000" in message
  np.testing.assert_array_equal(raw, original)
  assert not values.flags.writeable


def test_e6m2_reciprocal_lookup_and_bf16_division_all_finite_codes():
  compared = 0
  for code in range(255):
    division = np.float32(_e6m2_reciprocal_division(code))
    reference_lookup = np.float32(_e6m2_reciprocal_lookup(code))
    product_lookup = np.float32(_e6m2_reciprocal(code))
    expected_bits = int(division.view(np.uint32)) >> 16
    assert int(reference_lookup.view(np.uint32)) >> 16 == expected_bits, code
    assert int(product_lookup.view(np.uint32)) >> 16 == expected_bits, code
    compared += 1
  assert compared == 255


def test_public_surface_has_exactly_five_hifloat4_additions():
  baseline = {
      "__version__",
      "finfo",
      "float4_e2m1",
      "float4_e1m2",
      "float6_e2m3",
      "float6_e3m2",
      "float8_e8m0",
      "hifloat8",
      "complex32",
      "real",
      "imag",
  }
  additions = {
      "hifloat4",
      "hifloat4_scale",
      "float8_e6m2fnu",
      "hifloat4_quantize",
      "hifloat4_dequantize",
  }
  assert set(en.__all__) == baseline | additions
  assert len(en.__all__) == len(baseline | additions)
