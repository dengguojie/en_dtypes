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

import pickle

import numpy as np
import pytest

import en_dtypes as en
from en_dtypes._hifloat4 import _hifloat4_scale_from_le_bytes
from en_dtypes._hifloat4 import _hifloat4_scale_to_le_bytes
from en_dtypes._hifloat4 import _pack_hifloat4_elements
from en_dtypes._hifloat4 import _unpack_hifloat4_elements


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
