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
"""Tests for the float16-component complex32 dtype."""

import importlib
import math
import operator
import pickle
import subprocess
import sys
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

import en_dtypes as ed
from en_dtypes import _complex as cplx


C = ed.complex32
ComplexWarning = getattr(np, "ComplexWarning", None)
if ComplexWarning is None:
  ComplexWarning = np.exceptions.ComplexWarning


def _values(x):
  return np.asarray(x).astype(np.complex64)


def _assert_same_complex(actual, expected):
  actual = _values(actual)
  expected = _values(expected)
  np.testing.assert_array_equal(actual.real, expected.real)
  np.testing.assert_array_equal(actual.imag, expected.imag)


def _swapped(x):
  return x.byteswap().view(x.dtype.newbyteorder())


def test_public_api_is_minimal():
  for name in ("angle", "real_if_close", "sum", "norm", "var", "std",
               "nan_to_num", "nansum", "nanmean", "nanvar"):
    assert name not in ed.__all__
    assert not hasattr(ed, name)


def test_dtype_and_scalar_contract():
  dtype = np.dtype(C)
  assert dtype.itemsize == 4
  assert dtype.kind == "c"
  assert dtype.char == "J"
  assert np.dtype("complex32") == dtype

  z = C(1.25, -2.5)
  assert type(z) is C
  assert complex(z) == 1.25 - 2.5j
  assert type(z.real) is np.float16
  assert type(z.imag) is np.float16
  assert z.real == 1.25
  assert z.imag == -2.5
  assert repr(z) == repr(complex(z))
  assert str(z) == str(complex(z))
  assert format(z, ".2f") == format(complex(z), ".2f")
  assert hash(z) == hash(complex(z))
  assert pickle.loads(pickle.dumps(z)) == z


def test_array_index_iteration_and_pickle_keep_scalar_type():
  x = np.array([1 + 2j, 3 + 4j], dtype=C)
  assert type(x[0]) is C
  assert type(next(iter(x))) is C
  assert type(np.array(x[0], dtype=C)[()]) is C
  assert type(x[0].real) is np.float16
  assert type(x[0].imag) is np.float16
  assert x[0].item() == complex(x[0])
  _assert_same_complex(pickle.loads(pickle.dumps(x)), x)


def test_constructor_string_paths_are_consistent():
  expected = C(1.25, -2.5)
  assert C("1.25-2.5j") == expected
  assert np.array("1.25-2.5j", dtype=C)[()] == expected
  _assert_same_complex(np.array(["1.25-2.5j"], dtype=C), [expected])
  with pytest.raises(ValueError):
    C("not a number")
  with pytest.raises((TypeError, ValueError)):
    np.array("not a number", dtype=C)


def test_constructor_large_python_int():
  assert math.isinf(C(2**100).real)
  with pytest.raises(OverflowError):
    C(2**1024)


@pytest.mark.parametrize("value", [
    np.datetime64("2020-01-02"),
    np.datetime64("NaT"),
    np.timedelta64(5, "D"),
    np.timedelta64("NaT"),
])
def test_temporal_scalars_are_rejected_consistently(value):
  with pytest.raises(TypeError):
    C(value)
  with pytest.raises(TypeError):
    C(value, 0)
  with pytest.raises(TypeError):
    C(0, value)
  with pytest.raises(TypeError):
    C(np.asarray(value))
  with pytest.raises(TypeError):
    np.array(value, dtype=C)


@pytest.mark.parametrize("statement", [
    "ed.complex32(x)",
    "ed.complex32(x, 0)",
])
def test_self_referential_object_zero_dim_constructor_raises_recursion_error(
    statement):
  script = (
      "import numpy as np\n"
      "import en_dtypes as ed\n"
      "x = np.empty((), dtype=object)\n"
      "x[()] = x\n" + statement + "\n")
  completed = subprocess.run(
      [sys.executable, "-c", script], capture_output=True, text=True,
      timeout=20)
  assert completed.returncode != 0
  assert "RecursionError" in completed.stderr, completed.stderr


@pytest.mark.parametrize("value", [
    "1.25",
    b"1.25",
    1 + 2j,
    np.complex64(1 + 2j),
    C(1, 2),
])
def test_two_arg_object_zero_dim_preserves_type_rejection(value):
  nested = np.empty((), dtype=object)
  nested[()] = np.asarray(value, dtype=object)
  for arg in (value, np.asarray(value, dtype=object), nested):
    with pytest.raises(TypeError):
      C(arg, 0)
    with pytest.raises(TypeError):
      C(0, arg)


@pytest.mark.parametrize("protocol", ["float", "index"])
def test_two_arg_imag_is_read_after_real_protocol(protocol):
  if protocol == "index" and sys.version_info < (3, 8):
    pytest.skip("Python 3.7 does not accept __index__ for real conversion")
  imag = np.array(2.0)
  if protocol == "float":

    class Real:

      def __float__(self):
        imag[()] = 3.0
        return 1.25

    expected = C(1.25, 3.0)
  else:

    class Real:

      def __index__(self):
        imag[()] = 3.0
        return 1

    expected = C(1, 3.0)
  assert C(Real(), imag) == expected


def test_two_arg_imag_type_change_is_rejected():
  imag = np.array(2.0)

  class Real:

    def __float__(self):
      imag[()] = 1 + 2j
      return 1.25

  with pytest.raises(TypeError):
    C(Real(), imag)


def test_wide_conversions_do_not_double_round():
  eps = float(np.finfo(np.float16).eps)
  midpoint = 1 + eps / 2
  below, above = midpoint - 2**-40, midpoint + 2**-40
  assert C(above) == C(1 + eps)
  assert C(below, above) == C(1, 1 + eps)
  x = np.array([complex(below, above)], dtype=np.complex128)
  assert x.astype(C)[0] == C(1, 1 + eps)


def test_custom_scalar_conversions_preserve_dtype_refcounts():
  assert C(ed.float8_e8m0(0.5)) == C(0.5)
  C(ed.float8_e8m0(1))
  double_dtype = np.dtype(np.float64)
  before = sys.getrefcount(double_dtype)
  for _ in range(8):
    C(ed.float8_e8m0(1))
  assert sys.getrefcount(double_dtype) == before

  opaque = ed.hifloat4_scale(1)
  with pytest.raises((TypeError, ValueError)):
    C(opaque)
  scale_dtype = np.dtype(ed.hifloat4_scale)
  before = sys.getrefcount(scale_dtype)
  for _ in range(8):
    with pytest.raises((TypeError, ValueError)):
      C(opaque)
  assert sys.getrefcount(scale_dtype) == before


def test_real_imag_native_strided_and_byteswapped():
  source = np.array([[1 + 2j, 3 + 4j], [5 + 6j, 7 + 8j]], dtype=C)
  for x in (source, source.T, source[::-1, ::-1], _swapped(source)):
    expected_dtype = np.dtype(np.float16).newbyteorder(x.dtype.byteorder)
    assert ed.real(x).dtype == expected_dtype
    assert ed.imag(x).dtype == expected_dtype
    np.testing.assert_array_equal(
        ed.real(x).astype(np.float32), x.astype(np.complex64).real)
    np.testing.assert_array_equal(
        ed.imag(x).astype(np.float32), x.astype(np.complex64).imag)
    assert np.shares_memory(ed.real(x), x)
    assert np.shares_memory(ed.imag(x), x)


def test_real_imag_are_writable_views():
  x = np.array([1 + 2j, 3 + 4j], dtype=C)
  ed.real(x)[...] = [5, 7]
  ed.imag(x)[...] = [6, 8]
  _assert_same_complex(x, [5 + 6j, 7 + 8j])


def test_real_imag_external_noncontiguous_buffer():
  raw = bytearray(20)
  x = np.ndarray((2,), dtype=C, buffer=raw, offset=4, strides=(8,))
  x[:] = [1 + 2j, 3 + 4j]
  assert np.shares_memory(ed.real(x), x)
  assert np.shares_memory(ed.imag(x), x)
  np.testing.assert_array_equal(ed.real(x), [1, 3])
  np.testing.assert_array_equal(ed.imag(x), [2, 4])
  ed.imag(x)[...] = [6, 8]
  _assert_same_complex(x, [1 + 6j, 3 + 8j])


def test_real_imag_owning_noncontiguous_storage():
  x = np.ndarray((2,), dtype=C, strides=(0,))
  x[...] = 1 + 2j
  assert ed.real(x).strides == (0,)
  assert ed.imag(x).strides == (0,)
  np.testing.assert_array_equal(ed.real(x), [1, 1])
  np.testing.assert_array_equal(ed.imag(x), [2, 2])


def test_real_imag_preserve_subclass_and_writeability():
  class SubArray(np.ndarray):

    def getfield(self, dtype, offset=0):
      raise AssertionError("component extraction must not dispatch to getfield")

  x = np.array([1 + 2j, 3 + 4j], dtype=C).view(SubArray)
  assert type(ed.real(x)) is SubArray
  assert type(ed.imag(x[::-1])) is SubArray

  root = np.array([1 + 2j, 3 + 4j], dtype=C)
  x = root[:]
  root.flags.writeable = False
  assert x.flags.writeable
  assert ed.real(x).flags.writeable
  assert ed.imag(x).flags.writeable
  ed.real(x)[...] = [5, 7]
  _assert_same_complex(x, [5 + 2j, 7 + 4j])

  x.flags.writeable = False
  assert not ed.real(x).flags.writeable
  assert not ed.imag(x).flags.writeable
  with pytest.raises(ValueError):
    ed.imag(x)[...] = 0


def test_real_imag_masked_array_matches_native_state_semantics():
  x = np.ma.array(
      np.array([1 + 2j, 3 + 4j], dtype=C), mask=[False, True],
      fill_value=7 + 8j)
  x.harden_mask()
  real = ed.real(x)
  native = np.ma.array(
      np.array([1 + 2j, 3 + 4j], dtype=np.complex64),
      mask=[False, True], fill_value=7 + 8j)
  assert real.fill_value == native.real.fill_value

  real[1] = 9
  assert real[1] == 9
  assert x.data[1] == C(9 + 4j)
  assert x.mask[1]

  for value in (np.ma.array(np.array(1 + 2j, dtype=C)),
                np.ma.array(np.array([1 + 2j], dtype=C)),
                np.ma.array(np.array([], dtype=C))):
    assert ed.real(value).mask is np.ma.nomask
    assert ed.imag(value).mask is np.ma.nomask


def test_real_imag_masked_array_copies_mask_but_not_data():
  x = np.ma.array(np.array([1 + 2j, 3 + 4j], dtype=C), mask=[False, True])
  real = ed.real(x)
  imag = ed.imag(x)
  for component in (real, imag):
    assert isinstance(component, np.ma.MaskedArray)
    assert np.shares_memory(component, x)
    assert not np.shares_memory(component.mask, x.mask)
  np.testing.assert_array_equal(np.asarray(real), [1, 3])
  np.testing.assert_array_equal(np.asarray(imag), [2, 4])

  real.mask[0] = True
  assert not x.mask[0]
  assert not imag.mask[0]
  x.mask[1] = False
  assert real.mask[1]
  assert imag.mask[1]


@pytest.mark.parametrize("dtype", [
    np.bool_, np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32,
    np.int64, np.uint64, np.float16, np.float32, np.float64, np.complex64,
    np.complex128,
])
def test_builtin_cast_roundtrip(dtype):
  source = np.array([1 + 2j, -3 + 0.5j], dtype=C)
  with np.errstate(all="ignore"):
    if np.issubdtype(dtype, np.complexfloating):
      converted = source.astype(dtype)
      expected = source.astype(np.complex64).astype(dtype)
      _assert_same_complex(converted, expected)
    elif dtype == np.bool_:
      converted = source.astype(dtype)
      np.testing.assert_array_equal(converted, source != 0)
    else:
      with pytest.warns(ComplexWarning):
        converted = source.astype(dtype)
      if dtype == np.uint8:
        # CUDA/PyTorch routes float to uint8 through int64 before narrowing.
        expected = np.array([1, 253], dtype=dtype)
      elif np.issubdtype(dtype, np.unsignedinteger):
        # Wider unsigned CUDA conversions clamp negative values to zero.
        expected = np.array([1, 0], dtype=dtype)
      else:
        expected = source.astype(np.complex64).real.astype(dtype)
      np.testing.assert_array_equal(converted, expected)


@pytest.mark.parametrize("target", [
    np.int8, np.uint8, np.int16, np.uint16,
    np.int32, np.uint32, np.int64, np.uint64,
])
def test_integer_cast_matches_cuda(target):
  values = [
      -3.0 + 0.5j,
      complex(np.nan, 1.0),
      complex(np.inf, -2.0),
      complex(-np.inf, 2.0),
      127.9 + 3.5j,
      128.0 - 4.5j,
      -128.9 + 7.25j,
      300.0 - 9.75j,
      complex(1.0, np.nan),
      complex(2.0, np.inf),
      32768.0 + 11.0j,
      40000.0 + 12.0j,
      65504.0 + 13.0j,
      -40000.0 + 14.0j,
  ]
  x = np.array(values, dtype=C)
  with np.errstate(all="ignore"), pytest.warns(ComplexWarning):
    actual = x.astype(target)
  # All 112 expected values were measured with H800 CUDA/PyTorch ComplexHalf.
  int64 = np.iinfo(np.int64)
  uint64 = np.iinfo(np.uint64)
  expected_values = {
      np.int8: [-3, 0, -1, 0, 127, -128, -128, 44,
                1, 2, 0, 64, -32, -64],
      np.uint8: [253, 0, 255, 0, 127, 128, 128, 44,
                 1, 2, 0, 64, 224, 192],
      np.int16: [-3, 0, -1, 0, 127, 128, -128, 300,
                 1, 2, -32768, -25536, -32, 25536],
      np.uint16: [0, 0, 65535, 0, 127, 128, 0, 300,
                  1, 2, 32768, 40000, 65504, 0],
      np.int32: [-3, 0, 2**31 - 1, -(2**31), 127, 128, -128, 300,
                 1, 2, 32768, 40000, 65504, -40000],
      np.uint32: [0, 0, 2**32 - 1, 0, 127, 128, 0, 300,
                  1, 2, 32768, 40000, 65504, 0],
      np.int64: [-3, int64.min, int64.max, int64.min, 127, 128, -128, 300,
                 1, 2, 32768, 40000, 65504, -40000],
      np.uint64: [0, 2**63, uint64.max, 0, 127, 128, 0, 300,
                  1, 2, 32768, 40000, 65504, 0],
  }
  expected = np.array(expected_values[target], dtype=target)
  np.testing.assert_array_equal(actual, expected)


def test_scalar_complex_to_real_warns_and_bool_uses_both_components():
  z = C(1.5, 2.5)
  with pytest.warns(ComplexWarning):
    assert float(z) == 1.5
  with pytest.warns(ComplexWarning):
    assert int(z) == 1
  assert bool(C(0, 2))
  assert not bool(C(0, 0))


def test_safe_cast_rules():
  for dtype in (np.bool_, np.int8, np.uint8, np.float16):
    assert np.can_cast(dtype, C, casting="safe")
  for dtype in (np.complex64, np.complex128, np.clongdouble):
    assert np.can_cast(C, dtype, casting="safe")
  assert not np.can_cast(np.float32, C, casting="safe")
  assert not np.can_cast(C, np.float32, casting="safe")


@pytest.mark.parametrize("op", [
    np.negative, np.positive,
    np.conjugate, np.rint, np.sign, np.reciprocal, np.square, np.sqrt,
    np.exp, np.exp2, np.expm1, np.log, np.log2, np.log10, np.log1p,
    np.sin, np.cos, np.tan, np.arcsin, np.arccos, np.arctan,
    np.sinh, np.cosh, np.tanh, np.arcsinh, np.arccosh, np.arctanh,
])
def test_unary_math_matches_complex64(op):
  x = np.array([0.5 + 0.25j, 1.0 - 0.5j, -0.75 + 0.125j], dtype=C)
  with np.errstate(all="ignore"):
    actual = op(x)
    expected = op(x.astype(np.complex64)).astype(C)
  assert actual.dtype == x.dtype
  _assert_same_complex(actual, expected)


@pytest.mark.parametrize("op", [np.add, np.subtract, np.multiply, np.divide])
def test_binary_math_matches_complex64(op):
  x = np.array([0.5 + 0.25j, 1.0 - 0.5j, -0.75 + 0.125j], dtype=C)
  y = np.array([1.0 + 0.5j, 0.25 + 0.125j, 2.0 - 0.25j], dtype=C)
  with np.errstate(all="ignore"):
    actual = op(x, y)
    expected = op(x.astype(np.complex64), y.astype(np.complex64)).astype(C)
  assert actual.dtype == x.dtype
  _assert_same_complex(actual, expected)


def test_absolute_returns_float16():
  x = np.array([3 + 4j, 0 - 2j], dtype=C)
  result = np.absolute(x)
  assert result.dtype == np.dtype(np.float16)
  np.testing.assert_allclose(result, np.absolute(x.astype(np.complex64)),
                             rtol=1e-3)


@pytest.mark.parametrize("power", [np.power, np.float_power])
def test_power_special_values(power):
  zero = C(0)
  one = C(1)
  two = C(2)
  for base in [C(0), C(complex(np.inf, 0)), C(complex(np.nan, 0))]:
    assert power(base, zero) == one
  for base in [C(1 + 2j), C(complex(np.inf, 0)),
               C(complex(-np.inf, 0)), C(complex(np.nan, 0))]:
    _assert_same_complex(power(base, one), base)
  assert power(C(-1), two) == C(1)
  assert power(C(-2), C(3)) == C(-8)

  cases = [(0, -1), (np.inf, -1), (-np.inf, -1),
           (complex(0, np.inf), -1)]
  for base, exponent in cases:
    with np.errstate(all="ignore"):
      expected = power(np.complex64(base), np.complex64(exponent))
      actual = power(C(base), C(exponent))
    _assert_same_complex(actual, expected)


def test_power_infinite_base():
  for base in [np.inf, -np.inf, complex(0, np.inf),
               complex(np.inf, np.inf), complex(1, np.inf)]:
    for exponent in [2, 3, 4, 17, -1, -17]:
      with np.errstate(all="ignore"):
        actual = np.power(C(base), C(exponent))
        expected = np.power(np.complex64(base), np.complex64(exponent)).astype(C)
      _assert_same_complex(actual, expected)


def test_power_zero_base_matches_complex64():
  for base in [0 + 0j, complex(-0.0, 0.0), complex(0.0, -0.0),
               complex(-0.0, -0.0)]:
    for exponent in [1, 2, 0.5, complex(1, 2), -0.5, -100, -np.inf]:
      with np.errstate(all="ignore"):
        actual = np.power(C(base), C(exponent))
        expected = np.power(np.complex64(base),
                            np.complex64(exponent)).astype(C)
      _assert_same_complex(actual, expected)
      if np.real(exponent) > 0:
        assert not np.signbit(actual.real)
        assert not np.signbit(actual.imag)


def test_log1p_preserves_small_real_input():
  tiny = np.float16(2.0**-24)
  result = np.log1p(C(tiny))
  expected = np.log1p(np.complex128(tiny)).astype(C)
  assert result != 0
  assert result == expected


def test_comparisons_and_logical_operations():
  x = np.array([1 + 2j, 0 + 3j, 1 - 1j, 0 + 0j], dtype=C)
  y = x.astype(np.complex64)
  for op in [np.equal, np.not_equal, np.less, np.less_equal,
             np.greater, np.greater_equal]:
    np.testing.assert_array_equal(op(x, C(1)), op(y, np.complex64(1)))
  assert bool(C(0, 1))
  np.testing.assert_array_equal(np.logical_not(x), np.logical_not(y))


@pytest.mark.parametrize("scalar_op,array_op", [
    (operator.eq, np.equal),
    (operator.ne, np.not_equal),
    (operator.lt, np.less),
    (operator.gt, np.greater),
    (operator.le, np.less_equal),
    (operator.ge, np.greater_equal),
])
def test_comparison_special_values_preserve_lexicographic_order(
    scalar_op, array_op):
  values = [0 + 0j, complex(-0.0, 0.0), complex(0.0, -0.0),
            1 - 1j, 1 + 0j, 1 + 2j, 2 - 1j,
            complex(np.nan, 0), complex(0, np.nan),
            complex(np.nan, np.nan)]

  def expected(a, b):
    if scalar_op is operator.eq:
      return a == b
    if scalar_op is operator.ne:
      return a != b
    if any(math.isnan(component)
           for component in (a.real, a.imag, b.real, b.imag)):
      return False
    return scalar_op((a.real, a.imag), (b.real, b.imag))

  for a in values:
    for b in values:
      assert scalar_op(C(a), C(b)) == expected(a, b)
  x = np.array(values, dtype=C)
  y = np.array(values[::-1], dtype=C)
  with np.errstate(all="ignore"):
    np.testing.assert_array_equal(
        array_op(x[:, None], y[None, :]),
        [[expected(a, b) for b in values[::-1]] for a in values])


@pytest.mark.parametrize("kind", ["quicksort", "heapsort", "stable"])
def test_sort_argsort_searchsorted_and_argextrema(kind):
  x = np.array([1 + 2j, 0 + 3j, 1 - 1j, -2 + 5j,
                complex(np.nan, 1), complex(2, np.nan)], dtype=C)
  expected = x.astype(np.complex64)
  _assert_same_complex(np.sort(x, kind=kind), np.sort(expected, kind=kind))
  np.testing.assert_array_equal(np.argsort(x, kind=kind),
                                np.argsort(expected, kind=kind))
  ordered = np.sort(expected)
  for side in ["left", "right"]:
    assert np.array_equal(
        np.searchsorted(np.sort(x, kind=kind), x, side=side),
        np.searchsorted(ordered, expected, side=side))
  assert np.argmax(x) == np.argmax(expected)
  assert np.argmin(x) == np.argmin(expected)


def test_byteswapped_cast_compare_sort_and_argextrema():
  x = _swapped(np.array([1 + 2j, 0 + 3j, 1 - 1j, -2 + 5j], dtype=C))
  expected = x.astype(np.complex64)
  _assert_same_complex(x, expected)
  np.testing.assert_array_equal(np.sort(x), np.sort(expected))
  assert np.argmax(x) == np.argmax(expected)
  assert np.argmin(x) == np.argmin(expected)

  for value in [0 + 0j, complex(-0.0, 0.0), complex(0.0, -0.0),
                complex(-0.0, -0.0)]:
    swapped_zero = _swapped(np.array([value], dtype=C))
    assert np.count_nonzero(swapped_zero) == 0
    assert np.nonzero(swapped_zero)[0].size == 0


def test_arange_complex_arguments_and_linspace():
  result = np.arange(C(1 + 2j), C(4 + 8j), dtype=C)
  expected = np.arange(1 + 2j, 4 + 8j, dtype=np.complex64).astype(C)
  _assert_same_complex(result, expected)
  stepped = np.arange(C(1 + 2j), C(4 + 8j), C(1 + 2j), dtype=C)
  _assert_same_complex(stepped, [1 + 2j, 2 + 4j, 3 + 6j])
  result = np.linspace(C(1 + 2j), C(3 + 6j), 5)
  expected = np.linspace(1 + 2j, 3 + 6j, 5, dtype=np.complex64).astype(C)
  _assert_same_complex(result, expected)


def test_dot_uses_wide_accumulator():
  y = np.concatenate([
      np.array([32768], dtype=C),
      np.full(100000, np.float16(0.0001), dtype=C),
      np.array([-32768], dtype=C),
  ])
  x = np.ones(y.size, dtype=C)
  result = np.dot(x, y)
  expected = np.dot(x.astype(np.complex128), y.astype(np.complex128)).astype(C)
  assert result == expected


def test_vdot_conjugates_strided_and_byteswapped_inputs():
  x = np.array([[1 + 2j, 99 + 0j, 3 - 4j],
                [5 + 6j, 99 + 0j, -7 + 8j]], dtype=C)[:, ::2]
  y = np.array([[2 - 3j, 0 + 0j], [4 + 5j, 0 + 0j]], dtype=C)
  for value in [x, _swapped(x)]:
    result = np.vdot(value, y)
    expected = np.vdot(value.astype(np.complex64),
                       y.astype(np.complex64)).astype(C)
    _assert_same_complex(result, expected)


def test_vdot_preserves_array_function_dispatch_and_reload():
  class NoConvert:

    def __array__(self, *args, **kwargs):
      raise RuntimeError("must not convert")

    def __array_function__(self, func, types, args, kwargs):
      return "dispatch-ok"

  value = NoConvert()
  assert np.vdot(value, value) == "dispatch-ok"
  importlib.reload(cplx)
  assert np.vdot(value, value) == "dispatch-ok"

  x = np.array([1 + 2j], dtype=C)
  y = np.array([3 + 4j], dtype=C)
  result = np.vdot(x, y)
  expected = np.vdot(x.astype(np.complex64),
                     y.astype(np.complex64)).astype(C)
  _assert_same_complex(result, expected)


def test_sum_with_wide_dtype():
  x = np.ones(10000, dtype=C)
  assert np.sum(x, dtype=np.complex64) == 10000


def test_matmul_dtype_and_fft_roundtrip():
  a = np.array([[1 + 2j, 3 - 1j], [0 + 1j, 2 + 0j]], dtype=C)
  result = a @ a
  expected = np.matmul(a.astype(np.complex64), a.astype(np.complex64)).astype(C)
  assert result.dtype == np.dtype(np.complex64)
  _assert_same_complex(result, expected)

  x = np.array([1 + 2j, 0 + 3j, 1 - 1j, -2 + 5j], dtype=C)
  restored = np.fft.ifft(np.fft.fft(x)).astype(C)
  np.testing.assert_allclose(_values(restored), _values(x), rtol=1e-2,
                             atol=1e-2)


def test_angle_helper():
  x = np.array([1 + 0j, 0 + 1j, -1 + 0j], dtype=C)
  np.testing.assert_allclose(cplx.angle(x), np.angle(x.astype(np.complex64)),
                             rtol=1e-3)
  np.testing.assert_allclose(cplx.angle(x, deg=True),
                             np.angle(x.astype(np.complex64), deg=True),
                             rtol=1e-3)


def test_real_if_close_empty_and_strict_threshold():
  real_result = cplx.real_if_close(np.array([1 + 0j, 2 - 0j], dtype=C))
  assert real_result.dtype == np.dtype(np.float16)
  np.testing.assert_array_equal(real_result, [1, 2])

  empty_result = cplx.real_if_close(np.array([], dtype=C))
  assert empty_result.dtype == np.dtype(np.float16)
  assert empty_result.size == 0

  threshold = 100 * np.finfo(np.float16).eps
  at_threshold = np.array([complex(1, threshold)], dtype=C)
  assert cplx.real_if_close(at_threshold).dtype == np.dtype(C)
  below_threshold = np.nextafter(np.float16(threshold), np.float16(0))
  close_result = cplx.real_if_close(
      np.array([complex(1, below_threshold)], dtype=C))
  assert close_result.dtype == np.dtype(np.float16)
  np.testing.assert_array_equal(close_result, [1])


def test_norm_var_std_and_sum_helpers():
  x = np.array([3 + 4j, 0 + 0j, -1 + 2j], dtype=C)
  expected = x.astype(np.complex64)
  assert cplx.norm(x) == np.linalg.norm(expected)
  assert cplx.sum(np.ones(10000, dtype=C)) == 10000
  for actual, expected_result in [(cplx.var(x), np.var(expected)),
                                  (cplx.std(x), np.std(expected))]:
    assert not np.issubdtype(actual.dtype, np.complexfloating)
    np.testing.assert_allclose(actual, expected_result, rtol=1e-3)


@pytest.mark.parametrize("copy", [True, False])
def test_nan_to_num_copy_dtype_and_float16_defaults(copy):
  finfo = np.finfo(np.float16)
  x = np.array([complex(np.nan, 1), complex(2, np.nan),
                complex(np.inf, -np.inf), complex(-np.inf, np.inf),
                3 + 4j], dtype=C)
  original = x.copy()
  result = cplx.nan_to_num(x, copy=copy)
  expected = np.array([0 + 1j, 2 + 0j,
                       complex(finfo.max, finfo.min),
                       complex(finfo.min, finfo.max), 3 + 4j], dtype=C)
  assert result.dtype == np.dtype(C)
  if copy:
    assert result is not x
    _assert_same_complex(x, original)
  else:
    assert result is x
  _assert_same_complex(result, expected)


def test_nan_to_num_custom_replacements():
  x = np.array([complex(np.nan, np.inf), complex(-np.inf, np.nan),
                complex(np.inf, -np.inf)], dtype=C)
  result = cplx.nan_to_num(x, nan=-7, posinf=8, neginf=-9)
  expected = np.array([-7 + 8j, -9 - 7j, 8 - 9j], dtype=C)
  assert result.dtype == np.dtype(C)
  _assert_same_complex(result, expected)


def test_nan_to_num_byteswapped_in_place():
  finfo = np.finfo(np.float16)
  x = _swapped(np.array([complex(np.nan, np.inf), complex(-np.inf, 2)],
                        dtype=C))
  result = cplx.nan_to_num(x, copy=False)
  expected = np.array([complex(0, finfo.max), complex(finfo.min, 2)], dtype=C)
  assert result is x
  assert result.dtype == x.dtype
  _assert_same_complex(result, expected)


def test_nan_helpers_process_both_components():
  x = np.array([1 + 0j, complex(np.nan, 1), 3 + 1j,
                complex(np.inf, -np.inf)], dtype=C)
  expected = x.astype(np.complex64)
  with np.errstate(all="ignore"):
    np.testing.assert_array_equal(cplx.nansum(x), np.nansum(expected))
    np.testing.assert_array_equal(cplx.nanmean(x), np.nanmean(expected))
    np.testing.assert_array_equal(cplx.nanvar(x), np.nanvar(expected))
    np.testing.assert_array_equal(cplx.nansum(np.full(4, np.nan, dtype=C)),
                                  np.nansum(np.full(4, np.nan,
                                                    dtype=np.complex64)))


def test_constructor_rejects_object_with_broken_class_protocol():
  class Broken:

    def __getattribute__(self, name):
      if name == "__class__":
        raise RuntimeError("broken class protocol")
      return object.__getattribute__(self, name)

  with pytest.raises(TypeError):
    C(Broken())
  with pytest.raises(TypeError):
    np.array([Broken()], dtype=C)


def test_byteswapped_setitem_tolist_and_zero_dim_constructor():
  x = _swapped(np.array([1 + 2j, 3 + 4j], dtype=C))
  x[0] = 5 + 6j
  _assert_same_complex(x, [5 + 6j, 3 + 4j])
  assert x.tolist()[0] == 5 + 6j

  a0 = _swapped(np.array(1 + 2j, dtype=C))
  assert C(a0) == C(1 + 2j)


def test_arg_extrema_nan_at_first_position():
  x = np.array([complex(np.nan, 1), 2 + 3j], dtype=C)
  assert np.argmin(x) == 0
  assert np.argmax(x) == 0
  y = np.array([complex(np.nan, 1), complex(2, np.nan), 3 + 4j], dtype=C)
  assert np.argmin(y) == 0
  assert np.argmax(y) == 0


def test_float_power_promotes_to_complex128():
  result = np.float_power(C(2), C(3))
  assert result.dtype == np.dtype(np.complex128)
  assert result == 8 + 0j


def test_constructor_numeric_protocols_and_zero_dim_string():
  assert C(Decimal("1.25")) == C(1.25)
  assert C(Fraction(5, 4)) == C(1.25)

  class Value:

    def __complex__(self):
      return 1.5 + 2.5j

    def __float__(self):
      return 1.5

  assert C(Value()) == C(1.5 + 2.5j)
  assert C(np.array("1.25-2.5j")) == C(1.25 - 2.5j)


def test_constructor_array_bytes_and_two_arg_byteorder():
  result = C(np.array([1, 2]))
  assert result.shape == (2,)
  _assert_same_complex(result, [1 + 0j, 2 + 0j])
  result = C(np.array([1]))
  assert result.shape == (1,)
  assert isinstance(result, np.ndarray)
  _assert_same_complex(result, [1 + 0j])
  assert type(C(np.array(1))) is C
  assert type(C(_swapped(np.array(1 + 2j, dtype=C)))) is C
  assert C(b"1.25-2.5j") == C(1.25 - 2.5j)

  with pytest.raises(ValueError):
    C(b"1\x00+2j")
  with pytest.raises(ValueError):
    C(b"1.25-2.5j\x00junk")

  real = _swapped(np.array(1.5, dtype=np.float16))
  imag = _swapped(np.array(-2.5, dtype=np.float16))
  assert C(real, imag) == C(1.5, -2.5)


def test_two_arg_longdouble_zero_dim_matches_scalar_rounding():
  if np.finfo(np.longdouble).nmant <= 52:
    pytest.skip("long double has no extra precision beyond float64")
  one = np.longdouble(1)
  two = np.longdouble(2)
  value = one + two**-11 + two**-60
  for arg in (np.asarray(value), np.asarray(value, dtype=object)):
    assert C(arg, 0) == C(value, 0)
    assert C(0, arg) == C(0, value)


def test_clongdouble_scalar_conversion_does_not_double_round():
  if np.finfo(np.longdouble).nmant <= 52:
    pytest.skip("long double has no extra precision beyond float64")
  one = np.longdouble(1)
  two = np.longdouble(2)
  real = one + two**-11 - two**-60
  imag = one + two**-11 + two**-60
  z = np.clongdouble(real) + np.clongdouble(1j) * np.clongdouble(imag)
  expected = C(1, 1 + float(np.finfo(np.float16).eps))
  assert C(z) == expected
  assert C(z) == np.array([z], dtype=C)[()]


def test_sum_helper_preserves_other_dtype():
  assert cplx.sum(np.array([1, 2], dtype=np.float64)).dtype == np.float64
  assert cplx.sum(np.array([1, 2], dtype=np.complex128)).dtype == np.complex128


def test_unsigned_negative_cast_matches_cuda():
  for dtype in [np.uint8, np.uint16, np.uint32, np.uint64]:
    x = np.full(32, -1 + 0j, dtype=C)
    with np.errstate(all="ignore"), pytest.warns(ComplexWarning):
      result = x.astype(dtype)
    expected_value = 255 if dtype == np.uint8 else 0
    expected = np.full(32, expected_value, dtype=dtype)
    np.testing.assert_array_equal(result, expected)


def test_special_arithmetic_matches_complex64():
  values = [complex(np.inf, np.inf), complex(np.inf, 0),
            complex(-np.inf, 0), complex(0, np.inf), complex(np.nan, 0),
            complex(0, np.nan), 0 + 0j]
  for base in values:
    for other in [1 + 0j, 0 + 1j, 2 + 0j, 0 + 0j]:
      with np.errstate(all="ignore"):
        _assert_same_complex(C(base) * C(other),
                             np.complex64(base) * np.complex64(other))
        _assert_same_complex(np.reciprocal(C(base)),
                             np.reciprocal(np.complex64(base)))
        _assert_same_complex(np.square(C(base)),
                             np.square(np.complex64(base)))


def test_inverse_functions_match_complex64_nonfinite_semantics():
  values = [complex(np.nan, 0), complex(0, np.nan),
            complex(np.nan, np.nan), complex(np.inf, np.nan),
            complex(-np.inf, np.nan), complex(np.nan, np.inf),
            complex(np.nan, -np.inf), complex(np.inf, np.inf),
            complex(-np.inf, np.inf)]
  for op in [np.arcsin, np.arccos, np.arctan,
             np.arcsinh, np.arccosh, np.arctanh]:
    for value in values:
      with np.errstate(all="ignore"):
        actual = op(C(value))
        expected = op(np.complex64(value)).astype(C)
      _assert_same_complex(actual, expected)


def test_unaligned_array_operations():
  raw = np.zeros(9, dtype=np.uint8)
  x = raw[1:].view(C)
  x[:] = [1 + 2j, 3 + 4j]
  assert not x.flags.aligned
  _assert_same_complex(x + x, [2 + 4j, 6 + 8j])
  _assert_same_complex(x.astype(np.complex64), [1 + 2j, 3 + 4j])
  np.testing.assert_array_equal(np.argmax(x), np.argmax(x.astype(np.complex64)))

  out = np.zeros(9, dtype=np.uint8)[1:].view(C)
  np.add(x, x, out=out)
  assert not out.flags.aligned
  _assert_same_complex(out, [2 + 4j, 6 + 8j])


def test_finfo_uses_component_precision():
  fi = ed.finfo(C)
  assert fi == np.finfo(np.float16)
  assert fi.dtype == np.dtype(np.float16)
  assert ed.finfo("complex32") == fi
