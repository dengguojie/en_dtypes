/* Copyright 2026 The en_dtypes Authors.
   Copyright 2022 The ml_dtypes Authors
   Copyright 2026 The ml_dtypes Authors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

/*
 * Derived from ml_dtypes/_src/custom_complex.h at ml_dtypes commit
 * c6e85107e74d18d451714c308adbbff60a19a805 and
 * ml_dtypes/_src/complex.cc at commit
 * 2bccc31997385b060825890aeb462a92a10841ba.
 *
 * Modifications:
 * - Adapted the scalar and NumPy dtype implementation to en_dtypes and its
 *   legacy NumPy 1.x/2.x registration interfaces.
 * - Restricted the implementation to complex32 with float16 components and
 *   adapted its casts, arithmetic, ufuncs, comparisons, sorting, byte swapping,
 *   dot accumulation, and real/imag support.
 *
 * See NOTICE for the upstream project, licensing, and revision details.
 */

#ifndef EN_DTYPES_EN_COMPLEX_H_
#define EN_DTYPES_EN_COMPLEX_H_

// Must be included first
// clang-format off
#include "src/numpy.h"  // NOLINT
// clang-format on

#include <algorithm>  // NOLINT
#include <cmath>      // NOLINT
#include <complex>    // NOLINT
#include <cstdint>    // NOLINT
#include <cstdlib>    // NOLINT
#include <cstring>    // NOLINT
#include <limits>     // NOLINT
#include <locale>     // NOLINT
#include <memory>     // NOLINT
#include <type_traits>  // NOLINT
#include <vector>     // NOLINT
// Place `<locale>` before <Python.h> to avoid a build failure in macOS.
#include <Python.h>

#include "Eigen/Core"
#include "include/complex_types.h"  // NOLINT
#include "src/common.h"             // NOLINT
#include "src/ufuncs.h"             // NOLINT

#if NPY_ABI_VERSION < 0x02000000
#define PyArray_DescrProto PyArray_Descr
#endif

namespace en_dtypes {

template <typename T>
struct EnComplexType {
  static int Dtype() { return npy_type; }

  // Registered NumPy type ID. Populated during registration, under the GIL.
  static int npy_type;
  static PyObject* type_ptr;

  static PyNumberMethods number_methods;
  static PyMethodDef methods[];
  static PyGetSetDef getset[];
  static PyArray_ArrFuncs arr_funcs;
  static PyArray_DescrProto npy_descr_proto;
  static PyArray_Descr* npy_descr;
};

template <typename T>
int EnComplexType<T>::npy_type = NPY_NOTYPE;
template <typename T>
PyObject* EnComplexType<T>::type_ptr = nullptr;
template <typename T>
PyArray_DescrProto EnComplexType<T>::npy_descr_proto;
template <typename T>
PyArray_Descr* EnComplexType<T>::npy_descr = nullptr;

namespace en_complex_detail {

inline int g_numpy_version = 0;

inline bool NumPyVersionAtLeast(int major, int minor) {
  return g_numpy_version >= major * 10000 + minor * 100;
}

inline bool InitializeNumPyVersion(PyObject* numpy) {
  Safe_PyObjectPtr version =
      make_safe(PyObject_GetAttrString(numpy, "__version__"));
  if (!version || !PyUnicode_Check(version.get())) {
    if (!PyErr_Occurred()) {
      PyErr_SetString(PyExc_TypeError, "numpy.__version__ must be a string");
    }
    return false;
  }
  const char* text = PyUnicode_AsUTF8(version.get());
  if (!text) {
    return false;
  }
  char* end;
  const long major = std::strtol(text, &end, 10);
  if (end == text || *end != '.') {
    PyErr_Format(PyExc_ValueError, "Invalid NumPy version: %s", text);
    return false;
  }
  const char* minor_text = end + 1;
  const long minor = std::strtol(minor_text, &end, 10);
  if (end == minor_text) {
    PyErr_Format(PyExc_ValueError, "Invalid NumPy version: %s", text);
    return false;
  }
  g_numpy_version = static_cast<int>(major * 10000 + minor * 100);
  return true;
}

template <typename T>
struct PyEnComplex {
  PyObject_HEAD;
  T value;
};

template <typename T>
bool PyEnComplex_Check(PyObject* object) {
  // Avoid invoking arbitrary Python __class__ attribute access. Besides being
  // faster, PyObject_TypeCheck cannot turn a Python exception into a false
  // positive that would make us read an incompatible object layout.
  return PyObject_TypeCheck(
      object, reinterpret_cast<PyTypeObject*>(TypeDescriptor<T>::type_ptr));
}

template <typename T>
T PyEnComplex_Value(PyObject* object) {
  return reinterpret_cast<PyEnComplex<T>*>(object)->value;
}

template <typename T>
Safe_PyObjectPtr PyEnComplex_FromT(T value) {
  PyTypeObject* type =
      reinterpret_cast<PyTypeObject*>(TypeDescriptor<T>::type_ptr);
  Safe_PyObjectPtr result = make_safe(type->tp_alloc(type, 0));
  PyEnComplex<T>* object = reinterpret_cast<PyEnComplex<T>*>(result.get());
  if (object) {
    object->value = value;
  }
  return result;
}

template <typename T>
std::complex<float> ToComplexFloat(const T& value) {
  return {static_cast<float>(value.real()),
          static_cast<float>(value.imag())};
}

inline int GiveComplexWarning() {
  PyGILState_STATE state = PyGILState_Ensure();
  Safe_PyObjectPtr numpy = make_safe(PyImport_ImportModule("numpy"));
  Safe_PyObjectPtr category;
  if (numpy) {
    category = make_safe(PyObject_GetAttrString(numpy.get(), "ComplexWarning"));
  }
  if (!category) {
    PyErr_Clear();
    Safe_PyObjectPtr exceptions =
        make_safe(PyImport_ImportModule("numpy.exceptions"));
    if (exceptions) {
      category = make_safe(
          PyObject_GetAttrString(exceptions.get(), "ComplexWarning"));
    }
  }
  int status = -1;
  if (category) {
    status = PyErr_WarnEx(
        category.get(),
        "Casting complex values to real discards the imaginary part", 1);
  }
  PyGILState_Release(state);
  return status;
}

// Converts through float with round-to-odd where necessary. Eigen::half's
// converting constructor narrows through float, so this avoids a second
// rounding decision at a half-precision midpoint.
template <typename From>
float NarrowToFloat(From value) {
  constexpr int kFloatDigits = std::numeric_limits<float>::digits;
  if constexpr (std::is_integral_v<From>) {
    if constexpr (std::numeric_limits<From>::digits <= kFloatDigits) {
      return static_cast<float>(value);
    } else {
      static_assert(std::numeric_limits<From>::digits <= 64,
                    "Integers wider than 64 bits are not supported");
      bool negative = false;
      uint64_t magnitude = static_cast<uint64_t>(value);
      if constexpr (std::is_signed_v<From>) {
        if (value < 0) {
          negative = true;
          magnitude = uint64_t{0} - magnitude;
        }
      }
      if ((magnitude >> kFloatDigits) == 0) {
        return static_cast<float>(value);
      }
      int bit_width = 0;
      for (uint64_t bits = magnitude; bits != 0; bits >>= 1) {
        ++bit_width;
      }
      const int shift = bit_width - kFloatDigits;
      const uint64_t sticky =
          (magnitude & ((uint64_t{1} << shift) - 1)) != 0;
      magnitude = ((magnitude >> shift) | sticky) << shift;
      const float narrowed = static_cast<float>(magnitude);
      return negative ? -narrowed : narrowed;
    }
  } else if constexpr (std::is_floating_point_v<From>) {
    if constexpr (std::numeric_limits<From>::digits <= kFloatDigits) {
      return static_cast<float>(value);
    } else {
      static_assert(std::numeric_limits<float>::is_iec559 &&
                        std::numeric_limits<float>::radix == 2,
                    "Round-to-odd requires binary IEEE float");
      static_assert(std::numeric_limits<From>::digits >= kFloatDigits + 2,
                    "Source does not have enough precision for round-to-odd");
      const bool negative = std::signbit(value);
      const From absolute = std::fabs(value);
      float narrowed = static_cast<float>(absolute);
      const From narrowed_as_wide = static_cast<From>(narrowed);
      uint32_t bits = Eigen::numext::bit_cast<uint32_t>(narrowed);
      const bool keep = absolute == narrowed_as_wide ||
                        std::isnan(narrowed) || (bits & 1);
      const bool rounded_down = absolute > narrowed_as_wide;
      bits += keep ? 0 : rounded_down ? 1 : -1;
      narrowed = Eigen::numext::bit_cast<float>(bits);
      return negative ? -narrowed : narrowed;
    }
  } else {
    // Half and other already-narrow component types are exact in float.
    return static_cast<float>(value);
  }
}

template <typename Real, typename From>
Real ToComponent(const From& value) {
  return static_cast<Real>(NarrowToFloat(value));
}

// Reads a NumPy scalar using the requested built-in dtype's setitem function.
template <typename C>
bool ReadNumpyScalar(PyObject* arg, int numpy_type, C* output) {
  PyArray_Descr* descr = PyArray_DescrFromType(numpy_type);
  if (!descr) {
    return false;
  }
#if NPY_ABI_VERSION < 0x02000000
  PyArray_ArrFuncs* funcs = descr->f;
#else
  PyArray_ArrFuncs* funcs = PyDataType_GetArrFuncs(descr);
#endif
  const int status = funcs->setitem(arg, output, nullptr);
  Py_DECREF(descr);
  return status >= 0;
}

template <typename T>
bool IsComplexOrStringArg(PyObject* arg) {
  if (PyComplex_Check(arg) || PyUnicode_Check(arg) || PyBytes_Check(arg) ||
      PyEnComplex_Check<T>(arg) || PyArray_IsScalar(arg, ComplexFloating) ||
      PyArray_IsScalar(arg, Flexible)) {
    return true;
  }
  if (PyArray_IsZeroDim(arg)) {
    PyArrayObject* array = reinterpret_cast<PyArrayObject*>(arg);
    const int type_num = PyArray_TYPE(array);
    return PyDataType_ISCOMPLEX(PyArray_DESCR(array)) ||
           PyDataType_ISFLEXIBLE(PyArray_DESCR(array)) ||
           type_num == TypeDescriptor<T>::Dtype();
  }
  return false;
}

template <typename T>
void ByteSwapComponents(void* value);

// Converts a real object to a component. Complex and string arguments are
// rejected without setting an error so the one-argument constructor can handle
// them separately.
template <typename T>
bool CastToReal(PyObject* arg, typename T::value_type* output) {
  using Real = typename T::value_type;
  if (IsComplexOrStringArg<T>(arg)) {
    return false;
  }
  if (PyFloat_Check(arg)) {
    const double value = PyFloat_AsDouble(arg);
    if (PyErr_Occurred()) {
      return false;
    }
    *output = ToComponent<Real>(value);
    return true;
  }
  if (PyLong_Check(arg)) {
    int overflow = 0;
    const long long value =  // NOLINT(runtime/int)
        PyLong_AsLongLongAndOverflow(arg, &overflow);
    if (PyErr_Occurred()) {
      return false;
    }
    if (overflow == 0) {
      *output = ToComponent<Real>(value);
      return true;
    }
    // Match float(arg) for integers outside the int64 range, including its
    // OverflowError for values too large for a double.
    const double wide_value = PyLong_AsDouble(arg);
    if (wide_value == -1.0 && PyErr_Occurred()) {
      return false;
    }
    *output = ToComponent<Real>(wide_value);
    return true;
  }
  if (PyArray_IsScalar(arg, Generic)) {
    if (PyArray_IsScalar(arg, UnsignedInteger)) {
      unsigned long long value;  // NOLINT(runtime/int)
      if (!ReadNumpyScalar(arg, NPY_ULONGLONG, &value)) {
        return false;
      }
      *output = ToComponent<Real>(value);
    } else if (PyArray_IsScalar(arg, Integer)) {
      long long value;  // NOLINT(runtime/int)
      if (!ReadNumpyScalar(arg, NPY_LONGLONG, &value)) {
        return false;
      }
      *output = ToComponent<Real>(value);
    } else if (PyArray_IsScalar(arg, LongDouble)) {
      long double value;
      if (!ReadNumpyScalar(arg, NPY_LONGDOUBLE, &value)) {
        return false;
      }
      *output = ToComponent<Real>(value);
    } else {
      double value;
      if (!ReadNumpyScalar(arg, NPY_DOUBLE, &value)) {
        return false;
      }
      *output = ToComponent<Real>(value);
    }
    return true;
  }
  if (PyArray_IsZeroDim(arg)) {
    Safe_PyObjectPtr converted;
    PyArrayObject* array = reinterpret_cast<PyArrayObject*>(arg);
    if (PyArray_TYPE(array) != TypeDescriptor<Real>::Dtype()) {
      converted = make_safe(PyArray_Cast(array, TypeDescriptor<Real>::Dtype()));
      if (!converted) {
        return false;
      }
      array = reinterpret_cast<PyArrayObject*>(converted.get());
    }
    std::memcpy(output, PyArray_DATA(array), sizeof(Real));
    if (!PyDataType_ISNOTSWAPPED(PyArray_DESCR(array))) {
      char* bytes = reinterpret_cast<char*>(output);
      std::swap(bytes[0], bytes[1]);
    }
    return true;
  }
  const double value = PyFloat_AsDouble(arg);
  if (PyErr_Occurred()) {
    return false;
  }
  *output = ToComponent<Real>(value);
  return true;
}

template <typename T>
bool CastToEnComplex(PyObject* arg, T* output) {
  using Real = typename T::value_type;
  if (PyEnComplex_Check<T>(arg)) {
    *output = PyEnComplex_Value<T>(arg);
    return true;
  }
  if (PyComplex_Check(arg)) {
    const Py_complex value = PyComplex_AsCComplex(arg);
    if (PyErr_Occurred()) {
      return false;
    }
    *output = T(ToComponent<Real>(value.real),
                ToComponent<Real>(value.imag));
    return true;
  }
  if (PyUnicode_Check(arg)) {
    Safe_PyObjectPtr parsed = make_safe(
        PyObject_CallFunctionObjArgs(reinterpret_cast<PyObject*>(&PyComplex_Type),
                                     arg, nullptr));
    if (!parsed) {
      return false;
    }
    return CastToEnComplex<T>(parsed.get(), output);
  }
  if (PyBytes_Check(arg)) {
    const char* text = PyBytes_AsString(arg);
    if (!text) {
      return false;
    }
    if (std::strlen(text) != static_cast<size_t>(PyBytes_Size(arg))) {
      PyErr_SetString(PyExc_ValueError, "embedded null byte");
      return false;
    }
    Safe_PyObjectPtr decoded = make_safe(PyUnicode_DecodeFSDefault(text));
    if (!decoded) {
      return false;
    }
    Safe_PyObjectPtr parsed = make_safe(
        PyObject_CallFunctionObjArgs(reinterpret_cast<PyObject*>(&PyComplex_Type),
                                     decoded.get(), nullptr));
    if (!parsed) {
      return false;
    }
    return CastToEnComplex<T>(parsed.get(), output);
  }
  if (PyArray_IsZeroDim(arg)) {
    PyArrayObject* array = reinterpret_cast<PyArrayObject*>(arg);
    if (PyArray_TYPE(array) == TypeDescriptor<T>::Dtype()) {
      std::memcpy(output, PyArray_DATA(array), sizeof(T));
      if (!PyDataType_ISNOTSWAPPED(PyArray_DESCR(array))) {
        ByteSwapComponents<T>(output);
      }
      return true;
    }
    // Extract the scalar first so flexible/string arrays and objects with
    // standard numeric protocols follow the same path as direct construction.
    Safe_PyObjectPtr scalar =
        make_safe(PyArray_ToScalar(PyArray_DATA(array), array));
    if (!scalar) {
      return false;
    }
    return CastToEnComplex<T>(scalar.get(), output);
  }
  if (PyArray_IsScalar(arg, CLongDouble)) {
    std::complex<long double> value;
    if (!ReadNumpyScalar(arg, NPY_CLONGDOUBLE, &value)) {
      return false;
    }
    *output = T(ToComponent<Real>(value.real()),
                ToComponent<Real>(value.imag()));
    return true;
  }
  if (PyObject_HasAttrString(arg, "__complex__")) {
    const Py_complex value = PyComplex_AsCComplex(arg);
    if (PyErr_Occurred()) {
      return false;
    }
    *output = T(ToComponent<Real>(value.real),
                ToComponent<Real>(value.imag));
    return true;
  }
  Real real;
  if (CastToReal<T>(arg, &real)) {
    *output = T(real, Real(0));
    return true;
  }
  if (PyErr_Occurred()) {
    return false;
  }
  if (PyArray_IsScalar(arg, Generic)) {
    if (PyArray_IsScalar(arg, CLongDouble)) {
      std::complex<long double> value;
      if (!ReadNumpyScalar(arg, NPY_CLONGDOUBLE, &value)) {
        return false;
      }
      *output = T(ToComponent<Real>(value.real()),
                  ToComponent<Real>(value.imag()));
    } else {
      std::complex<double> value;
      if (!ReadNumpyScalar(arg, NPY_CDOUBLE, &value)) {
        return false;
      }
      *output = T(ToComponent<Real>(value.real()),
                  ToComponent<Real>(value.imag()));
    }
    return true;
  }
  const Py_complex value = PyComplex_AsCComplex(arg);
  if (PyErr_Occurred()) {
    return false;
  }
  *output = T(ToComponent<Real>(value.real),
              ToComponent<Real>(value.imag));
  return true;
}

template <typename T>
bool SafeCastToEnComplex(PyObject* arg, T* output) {
  if (PyEnComplex_Check<T>(arg)) {
    *output = PyEnComplex_Value<T>(arg);
    return true;
  }
  return false;
}

template <typename T>
PyObject* PyEnComplex_Complex(PyObject* self, PyObject*) {
  const std::complex<float> value =
      ToComplexFloat(PyEnComplex_Value<T>(self));
  return PyComplex_FromDoubles(value.real(), value.imag());
}

template <typename T>
PyObject* PyEnComplex_Float(PyObject* self) {
  if (GiveComplexWarning() < 0) {
    return nullptr;
  }
  const T value = PyEnComplex_Value<T>(self);
  return PyFloat_FromDouble(static_cast<float>(value.real()));
}

template <typename T>
PyObject* PyEnComplex_Int(PyObject* self) {
  if (GiveComplexWarning() < 0) {
    return nullptr;
  }
  const T value = PyEnComplex_Value<T>(self);
  return PyLong_FromDouble(static_cast<float>(value.real()));
}

template <typename T>
PyObject* PyEnComplex_FromReal(typename T::value_type value) {
  PyArray_Descr* descr = PyArray_DescrFromType(NPY_FLOAT16);
  if (!descr) {
    return nullptr;
  }
  PyObject* result = PyArray_Scalar(&value, descr, nullptr);
  Py_DECREF(descr);
  return result;
}

template <typename T>
PyObject* PyEnComplex_Real(PyObject* self, PyObject*) {
  return PyEnComplex_FromReal<T>(PyEnComplex_Value<T>(self).real());
}

template <typename T>
PyObject* PyEnComplex_Imag(PyObject* self, PyObject*) {
  return PyEnComplex_FromReal<T>(PyEnComplex_Value<T>(self).imag());
}

template <typename T>
PyObject* PyEnComplex_Repr(PyObject* self) {
  Safe_PyObjectPtr value = make_safe(PyEnComplex_Complex<T>(self, nullptr));
  return value ? PyObject_Repr(value.get()) : nullptr;
}

template <typename T>
PyObject* PyEnComplex_Str(PyObject* self) {
  Safe_PyObjectPtr value = make_safe(PyEnComplex_Complex<T>(self, nullptr));
  return value ? PyObject_Str(value.get()) : nullptr;
}

template <typename T>
PyObject* PyEnComplex_Format(PyObject* self, PyObject* format_spec) {
  if (!PyUnicode_Check(format_spec)) {
    PyErr_Format(PyExc_TypeError,
                 "__format__() argument 1 must be str, not %s",
                 Py_TYPE(format_spec)->tp_name);
    return nullptr;
  }
  Safe_PyObjectPtr value = make_safe(PyEnComplex_Complex<T>(self, nullptr));
  return value ? PyObject_Format(value.get(), format_spec) : nullptr;
}

template <typename T>
Py_hash_t PyEnComplex_Hash(PyObject* self) {
  Safe_PyObjectPtr value = make_safe(PyEnComplex_Complex<T>(self, nullptr));
  return value ? PyObject_Hash(value.get()) : -1;
}

template <typename T>
struct Eq {
  npy_bool operator()(T a, T b) {
    return ToComplexFloat(a) == ToComplexFloat(b);
  }
};
template <typename T>
struct Ne {
  npy_bool operator()(T a, T b) { return !Eq<T>()(a, b); }
};
template <typename T>
struct Lt {
  npy_bool operator()(T a, T b) {
    const auto x = ToComplexFloat(a);
    const auto y = ToComplexFloat(b);
    return (x.real() < y.real() && !std::isnan(x.imag()) &&
            !std::isnan(y.imag())) ||
           (x.real() == y.real() && x.imag() < y.imag());
  }
};
template <typename T>
struct Gt {
  npy_bool operator()(T a, T b) {
    const auto x = ToComplexFloat(a);
    const auto y = ToComplexFloat(b);
    return (x.real() > y.real() && !std::isnan(x.imag()) &&
            !std::isnan(y.imag())) ||
           (x.real() == y.real() && x.imag() > y.imag());
  }
};
template <typename T>
struct Le {
  npy_bool operator()(T a, T b) {
    const auto x = ToComplexFloat(a);
    const auto y = ToComplexFloat(b);
    return (x.real() < y.real() && !std::isnan(x.imag()) &&
            !std::isnan(y.imag())) ||
           (x.real() == y.real() && x.imag() <= y.imag());
  }
};
template <typename T>
struct Ge {
  npy_bool operator()(T a, T b) {
    const auto x = ToComplexFloat(a);
    const auto y = ToComplexFloat(b);
    return (x.real() > y.real() && !std::isnan(x.imag()) &&
            !std::isnan(y.imag())) ||
           (x.real() == y.real() && x.imag() >= y.imag());
  }
};

template <typename T>
bool IsNonzero(const T& value) {
  using Real = typename T::value_type;
  return value.real() != Real(0) || value.imag() != Real(0);
}

template <typename T>
struct LogicalAnd {
  npy_bool operator()(T a, T b) { return IsNonzero(a) && IsNonzero(b); }
};
template <typename T>
struct LogicalOr {
  npy_bool operator()(T a, T b) { return IsNonzero(a) || IsNonzero(b); }
};
template <typename T>
struct LogicalXor {
  npy_bool operator()(T a, T b) { return IsNonzero(a) ^ IsNonzero(b); }
};
template <typename T>
struct LogicalNot {
  npy_bool operator()(T a) { return !IsNonzero(a); }
};
template <typename T>
struct IsFinite {
  npy_bool operator()(T a) {
    const auto value = ToComplexFloat(a);
    return std::isfinite(value.real()) && std::isfinite(value.imag());
  }
};
template <typename T>
struct IsInf {
  npy_bool operator()(T a) {
    const auto value = ToComplexFloat(a);
    return std::isinf(value.real()) || std::isinf(value.imag());
  }
};
template <typename T>
struct IsNan {
  npy_bool operator()(T a) {
    const auto value = ToComplexFloat(a);
    return std::isnan(value.real()) || std::isnan(value.imag());
  }
};

template <typename T>
PyObject* PyEnComplex_RichCompare(PyObject* a, PyObject* b, int op) {
  T x, y;
  if (!SafeCastToEnComplex<T>(a, &x) || !SafeCastToEnComplex<T>(b, &y)) {
    if ((op == Py_EQ || op == Py_NE) &&
        (PyUnicode_Check(b) || PyBytes_Check(b) ||
         (!PyNumber_Check(b) && !PyArray_Check(b) && !PySequence_Check(b)))) {
      Py_RETURN_NOTIMPLEMENTED;
    }
    return PyGenericArrType_Type.tp_richcompare(a, b, op);
  }
  bool result;
  switch (op) {
    case Py_LT:
      result = Lt<T>()(x, y);
      break;
    case Py_LE:
      result = Le<T>()(x, y);
      break;
    case Py_EQ:
      result = Eq<T>()(x, y);
      break;
    case Py_NE:
      result = Ne<T>()(x, y);
      break;
    case Py_GT:
      result = Gt<T>()(x, y);
      break;
    case Py_GE:
      result = Ge<T>()(x, y);
      break;
    default:
      PyErr_SetString(PyExc_ValueError, "Invalid comparison operation");
      return nullptr;
  }
  PyArrayScalar_RETURN_BOOL_FROM_LONG(result);
}

template <typename T>
PyObject* PyEnComplex_Negative(PyObject* self) {
  return PyEnComplex_FromT<T>(-PyEnComplex_Value<T>(self)).release();
}

template <typename T>
PyObject* PyEnComplex_Positive(PyObject* self) {
  return PyEnComplex_FromT<T>(PyEnComplex_Value<T>(self)).release();
}

template <typename T>
struct Abs {
  typename T::value_type operator()(T a) {
    using Real = typename T::value_type;
    return Real(std::abs(ToComplexFloat(a)));
  }
};

template <typename T>
PyObject* PyEnComplex_Absolute(PyObject* self) {
  return PyEnComplex_FromReal<T>(Abs<T>()(PyEnComplex_Value<T>(self)));
}

template <typename T>
int PyEnComplex_Bool(PyObject* self) {
  return IsNonzero(PyEnComplex_Value<T>(self));
}

template <typename T>
PyObject* PyEnComplex_Add(PyObject* a, PyObject* b) {
  T x, y;
  if (SafeCastToEnComplex<T>(a, &x) && SafeCastToEnComplex<T>(b, &y)) {
    return PyEnComplex_FromT<T>(x + y).release();
  }
  return PyArray_Type.tp_as_number->nb_add(a, b);
}

template <typename T>
PyObject* PyEnComplex_Subtract(PyObject* a, PyObject* b) {
  T x, y;
  if (SafeCastToEnComplex<T>(a, &x) && SafeCastToEnComplex<T>(b, &y)) {
    return PyEnComplex_FromT<T>(x - y).release();
  }
  return PyArray_Type.tp_as_number->nb_subtract(a, b);
}

template <typename T>
PyObject* PyEnComplex_Multiply(PyObject* a, PyObject* b) {
  T x, y;
  if (SafeCastToEnComplex<T>(a, &x) && SafeCastToEnComplex<T>(b, &y)) {
    return PyEnComplex_FromT<T>(x * y).release();
  }
  return PyArray_Type.tp_as_number->nb_multiply(a, b);
}

template <typename T>
PyObject* PyEnComplex_TrueDivide(PyObject* a, PyObject* b) {
  T x, y;
  if (SafeCastToEnComplex<T>(a, &x) && SafeCastToEnComplex<T>(b, &y)) {
    return PyEnComplex_FromT<T>(x / y).release();
  }
  return PyArray_Type.tp_as_number->nb_true_divide(a, b);
}

template <typename T>
PyObject* PyEnComplex_New(PyTypeObject* type, PyObject* args, PyObject* kwds) {
  if (kwds && PyDict_Size(kwds)) {
    PyErr_SetString(PyExc_TypeError, "constructor takes no keyword arguments");
    return nullptr;
  }
  const Py_ssize_t size = PyTuple_Size(args);
  T value;
  if (size == 2) {
    PyObject* real_arg = PyTuple_GetItem(args, 0);
    PyObject* imag_arg = PyTuple_GetItem(args, 1);
    if (IsComplexOrStringArg<T>(real_arg)) {
      PyErr_Format(PyExc_TypeError,
                   "%s() argument 'real' must be a real number, not %s",
                   TypeDescriptor<T>::kTypeName, Py_TYPE(real_arg)->tp_name);
      return nullptr;
    }
    if (IsComplexOrStringArg<T>(imag_arg)) {
      PyErr_Format(PyExc_TypeError,
                   "%s() argument 'imag' must be a real number, not %s",
                   TypeDescriptor<T>::kTypeName, Py_TYPE(imag_arg)->tp_name);
      return nullptr;
    }
    using Real = typename T::value_type;
    Real real, imag;
    if (CastToReal<T>(real_arg, &real) && CastToReal<T>(imag_arg, &imag)) {
      return PyEnComplex_FromT<T>(T(real, imag)).release();
    }
    if (PyErr_Occurred()) {
      return nullptr;
    }
    // Preserve support for objects implementing the real-number protocol.
    Safe_PyObjectPtr complex_value =
        make_safe(PyComplex_Type.tp_new(&PyComplex_Type, args, kwds));
    if (!complex_value) {
      return nullptr;
    }
    if (CastToEnComplex<T>(complex_value.get(), &value)) {
      return PyEnComplex_FromT<T>(value).release();
    }
    return nullptr;
  }
  if (size != 1) {
    PyErr_Format(PyExc_TypeError,
                 "expected number as argument to %s constructor",
                 TypeDescriptor<T>::kTypeName);
    return nullptr;
  }

  PyObject* arg = PyTuple_GetItem(args, 0);
  if (PyEnComplex_Check<T>(arg)) {
    Py_INCREF(arg);
    return arg;
  }
  if (PyArray_Check(arg)) {
    if (PyArray_IsZeroDim(arg)) {
      if (CastToEnComplex<T>(arg, &value)) {
        return PyEnComplex_FromT<T>(value).release();
      }
      return nullptr;
    }
    PyArrayObject* array = reinterpret_cast<PyArrayObject*>(arg);
    if (PyArray_TYPE(array) == TypeDescriptor<T>::Dtype()) {
      Py_INCREF(arg);
      return arg;
    }
    return PyArray_Cast(array, TypeDescriptor<T>::Dtype());
  }
  if (CastToEnComplex<T>(arg, &value)) {
    return PyEnComplex_FromT<T>(value).release();
  }
  if (PyErr_Occurred()) {
    return nullptr;
  }
  if (PyUnicode_Check(arg) || PyBytes_Check(arg)) {
    Safe_PyObjectPtr complex_value =
        make_safe(PyComplex_Type.tp_new(&PyComplex_Type, args, kwds));
    if (!complex_value) {
      return nullptr;
    }
    if (CastToEnComplex<T>(complex_value.get(), &value)) {
      return PyEnComplex_FromT<T>(value).release();
    }
    return nullptr;
  }
  PyErr_Format(PyExc_TypeError, "expected number, got %s",
               Py_TYPE(arg)->tp_name);
  return nullptr;
}

// Complex ufunc functors. All arithmetic is evaluated as complex64 and
// quantized only when constructing the result.
template <typename T>
struct Power {
  T operator()(T a, T b) {
    using Real = typename T::value_type;
    if (b.real() == Real(0) && b.imag() == Real(0)) {
      return T(Real(1), Real(0));
    }
    const auto x = ToComplexFloat(a);
    const auto exponent = ToComplexFloat(b);
    if (x.real() == 0.0f && x.imag() == 0.0f) {
      if (exponent.real() > 0.0f &&
          (exponent.imag() == 0.0f || NumPyVersionAtLeast(1, 25))) {
        return T(Real(0), Real(0));
      }
      const float nan = std::numeric_limits<float>::quiet_NaN();
      return T(nan, nan);
    }
    if (b.real() == Real(1) && b.imag() == Real(0)) {
      return a;
    }
    if (exponent.imag() == 0.0f && std::isfinite(exponent.real()) &&
        std::rint(exponent.real()) == exponent.real() &&
        std::abs(exponent.real()) < 100.0f) {
      if (exponent.real() < 0.0f &&
          ((!x.real() && !x.imag()) || !std::isfinite(x.real()) ||
           !std::isfinite(x.imag()))) {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        return T(nan, nan);
      }
      // Match NumPy's integer-power algorithm, including its unrolled cases
      // and multiplication by the initial accumulator for non-finite values.
      const int integer_exponent = static_cast<int>(exponent.real());
      if (integer_exponent == 2) {
        return T(en_complex_internal::ComplexMul(x, x));
      }
      if (integer_exponent == 3) {
        return T(en_complex_internal::ComplexMul(
            x, en_complex_internal::ComplexMul(x, x)));
      }
      unsigned int remaining = static_cast<unsigned int>(
          integer_exponent < 0 ? -integer_exponent : integer_exponent);
      std::complex<float> result(1.0f, 0.0f);
      std::complex<float> factor = x;
      while (remaining != 0) {
        if ((remaining & 1U) != 0) {
          result = en_complex_internal::ComplexMul(result, factor);
        }
        remaining >>= 1U;
        if (remaining != 0) {
          factor = en_complex_internal::ComplexMul(factor, factor);
        }
      }
      if (integer_exponent < 0) {
        result = en_complex_internal::ComplexDiv(
            std::complex<float>(1.0f, 0.0f), result);
      }
      return T(result);
    }
    return T(std::pow(x, exponent));
  }
};

template <typename T>
struct Conjugate {
  T operator()(T a) { return T(std::conj(ToComplexFloat(a))); }
};
template <typename T>
struct Rint {
  T operator()(T a) {
    const auto value = ToComplexFloat(a);
    return T(std::rint(value.real()), std::rint(value.imag()));
  }
};
template <typename T>
struct Sign {
  T operator()(T a) {
    const auto value = ToComplexFloat(a);
    using Real = typename T::value_type;
    if (PyArray_GetNDArrayCVersion() < 0x02000000) {
      // NumPy 1.x uses the sign of the first non-zero component. The runtime
      // check is required because a wheel built with NumPy 2 headers may run
      // with either NumPy 1.x or 2.x.
      if (std::isnan(value.real()) || std::isnan(value.imag())) {
        return T(Real(std::numeric_limits<float>::quiet_NaN()), Real(0));
      }
      const float component =
          value.real() != 0.0f ? value.real() : value.imag();
      if (component > 0.0f) {
        return T(Real(1), Real(0));
      }
      if (component < 0.0f) {
        return T(Real(-1), Real(0));
      }
      return T(Real(0), Real(0));
    }

    const float magnitude = std::hypot(value.real(), value.imag());
    const float nan = std::numeric_limits<float>::quiet_NaN();
    if (std::isnan(magnitude)) {
      return T(nan, nan);
    }
    if (std::isinf(magnitude)) {
      if (std::isinf(value.real())) {
        if (std::isinf(value.imag())) {
          return T(nan, nan);
        }
        return T(value.real() > 0.0f ? 1.0f : -1.0f, 0.0f);
      }
      return T(0.0f, value.imag() > 0.0f ? 1.0f : -1.0f);
    }
    if (magnitude == 0.0f) {
      return T(0.0f, 0.0f);
    }
    return T(value.real() / magnitude, value.imag() / magnitude);
  }
};
template <typename T>
struct Reciprocal {
  T operator()(T a) {
    const auto value = ToComplexFloat(a);
    if (value.real() == 0.0f && value.imag() == 0.0f) {
      const float nan = std::numeric_limits<float>::quiet_NaN();
      return T(nan, nan);
    }
    return T(en_complex_internal::ComplexDiv(
        std::complex<float>(1.0f, 0.0f), value));
  }
};
template <typename T>
struct Square {
  T operator()(T a) {
    const auto value = ToComplexFloat(a);
    return T(en_complex_internal::ComplexMul(value, value));
  }
};
template <typename T>
struct Sqrt {
  T operator()(T a) { return T(std::sqrt(ToComplexFloat(a))); }
};
template <typename T>
struct Exp {
  T operator()(T a) { return T(std::exp(ToComplexFloat(a))); }
};
template <typename T>
struct Exp2 {
  T operator()(T a) {
    constexpr float kLog2 = 0.6931471805599453f;
    return T(std::exp(ToComplexFloat(a) * kLog2));
  }
};
template <typename T>
struct Expm1 {
  T operator()(T a) {
    const auto value = ToComplexFloat(a);
    const float sin_half = std::sin(value.imag() / 2.0f);
    const float real = std::expm1(value.real()) * std::cos(value.imag()) -
                       2.0f * sin_half * sin_half;
    const float imag = std::exp(value.real()) * std::sin(value.imag());
    return T(real, imag);
  }
};
template <typename T>
struct Log {
  T operator()(T a) { return T(std::log(ToComplexFloat(a))); }
};
template <typename T>
struct Log2 {
  T operator()(T a) {
    constexpr float kLog2E = 1.4426950408889634f;
    return T(std::log(ToComplexFloat(a)) * kLog2E);
  }
};
template <typename T>
struct Log10 {
  T operator()(T a) { return T(std::log10(ToComplexFloat(a))); }
};
template <typename T>
struct Log1p {
  T operator()(T a) {
    const auto value = ToComplexFloat(a);
    if (value.imag() == 0.0f && value.real() >= -1.0f) {
      // Avoid log(abs(1+x)), which loses the entire real result for small x.
      return T(std::log1p(value.real()), value.imag());
    }
    const auto shifted = value + 1.0f;
    return T(std::log(std::abs(shifted)),
             std::atan2(value.imag(), shifted.real()));
  }
};
template <typename T>
struct Sin {
  T operator()(T a) { return T(std::sin(ToComplexFloat(a))); }
};
template <typename T>
struct Cos {
  T operator()(T a) { return T(std::cos(ToComplexFloat(a))); }
};
template <typename T>
struct Tan {
  T operator()(T a) { return T(std::tan(ToComplexFloat(a))); }
};
template <typename T>
struct Arcsin {
  T operator()(T a) {
    const auto value = ToComplexFloat(a);
    if (std::isinf(value.real()) && std::isnan(value.imag())) {
      const float nan = std::numeric_limits<float>::quiet_NaN();
      const float inf = std::numeric_limits<float>::infinity();
      return T(nan, NumPyVersionAtLeast(2, 3) ? inf : value.real());
    }
    return T(std::asin(value));
  }
};
template <typename T>
struct Arccos {
  T operator()(T a) {
    const auto value = ToComplexFloat(a);
    if (std::isnan(value.real()) || std::isnan(value.imag())) {
      const float nan = std::numeric_limits<float>::quiet_NaN();
      const float inf = std::numeric_limits<float>::infinity();
      if (std::isinf(value.real())) {
        return T(value.imag() + value.imag(), -inf);
      }
      if (std::isinf(value.imag())) {
        return T(value.real() + value.real(), -value.imag());
      }
      if (value.real() == 0.0f) {
        return T(std::acos(0.0f), value.imag() + value.imag());
      }
      return T(nan, nan);
    }
    return T(std::acos(value));
  }
};
template <typename T>
struct Arctan {
  T operator()(T a) { return T(std::atan(ToComplexFloat(a))); }
};
template <typename T>
struct Sinh {
  T operator()(T a) { return T(std::sinh(ToComplexFloat(a))); }
};
template <typename T>
struct Cosh {
  T operator()(T a) { return T(std::cosh(ToComplexFloat(a))); }
};
template <typename T>
struct Tanh {
  T operator()(T a) { return T(std::tanh(ToComplexFloat(a))); }
};
template <typename T>
struct Arcsinh {
  T operator()(T a) {
    const auto value = ToComplexFloat(a);
    if (std::isnan(value.real()) || std::isnan(value.imag())) {
      const float nan = std::numeric_limits<float>::quiet_NaN();
      if (std::isinf(value.real())) {
        return T(value.real(), value.imag() + value.imag());
      }
      if (std::isinf(value.imag())) {
        const float inf = std::numeric_limits<float>::infinity();
        return T(NumPyVersionAtLeast(2, 3) ? inf : value.imag(),
                 value.real() + value.real());
      }
      if (value.imag() == 0.0f) {
        return T(value.real() + value.real(), value.imag());
      }
      return T(nan, nan);
    }
    return T(std::asinh(value));
  }
};
template <typename T>
struct Arccosh {
  T operator()(T a) {
    const auto value = ToComplexFloat(a);
    if (std::isnan(value.real()) || std::isnan(value.imag())) {
      const float nan = std::numeric_limits<float>::quiet_NaN();
      if (std::isinf(value.real()) || std::isinf(value.imag())) {
        return T(std::numeric_limits<float>::infinity(), nan);
      }
      if (NumPyVersionAtLeast(2, 3) && value.real() == 0.0f) {
        return T(nan, std::acos(0.0f));
      }
      return T(nan, nan);
    }
    return T(std::acosh(value));
  }
};
template <typename T>
struct Arctanh {
  T operator()(T a) { return T(std::atanh(ToComplexFloat(a))); }
};

template <typename T>
PyArray_DescrProto GetEnComplexDescrProto() {
  return {
      PyObject_HEAD_INIT(nullptr)
      /*typeobj=*/nullptr,
      /*kind=*/TypeDescriptor<T>::kNpyDescrKind,
      /*type=*/TypeDescriptor<T>::kNpyDescrType,
      /*byteorder=*/TypeDescriptor<T>::kNpyDescrByteorder,
      /*flags=*/NPY_NEEDS_PYAPI | NPY_USE_SETITEM,
      /*type_num=*/0,
      /*elsize=*/sizeof(T),
      /*alignment=*/alignof(T),
      /*subarray=*/nullptr,
      /*fields=*/nullptr,
      /*names=*/nullptr,
      /*f=*/&EnComplexType<T>::arr_funcs,
      /*metadata=*/nullptr,
      /*c_metadata=*/nullptr,
      /*hash=*/-1,
  };
}

template <typename T>
PyObject* NPyEnComplex_GetItem(void* data, void* arr) {
  T value;
  std::memcpy(&value, data, sizeof(T));
  if (arr && !PyDataType_ISNOTSWAPPED(
                  PyArray_DESCR(reinterpret_cast<PyArrayObject*>(arr)))) {
    ByteSwapComponents<T>(&value);
  }
  return PyEnComplex_FromT<T>(value).release();
}

template <typename T>
int NPyEnComplex_SetItem(PyObject* item, void* data, void* arr) {
  T value;
  if (!CastToEnComplex<T>(item, &value)) {
    if (PyErr_Occurred()) {
      return -1;
    }
    PyErr_Format(PyExc_TypeError, "expected number, got %s",
                 Py_TYPE(item)->tp_name);
    return -1;
  }
  if (arr && !PyDataType_ISNOTSWAPPED(
                  PyArray_DESCR(reinterpret_cast<PyArrayObject*>(arr)))) {
    ByteSwapComponents<T>(&value);
  }
  std::memcpy(data, &value, sizeof(T));
  return 0;
}

inline int CompareFloatComponents(float a, float b) {
  if (a < b) {
    return -1;
  }
  if (b < a) {
    return 1;
  }
  if (!std::isnan(a) && std::isnan(b)) {
    return -1;
  }
  if (std::isnan(a) && !std::isnan(b)) {
    return 1;
  }
  return 0;
}

template <typename T>
int CompareValues(const T& x, const T& y) {
  const float xr = static_cast<float>(x.real());
  const float xi = static_cast<float>(x.imag());
  const float yr = static_cast<float>(y.real());
  const float yi = static_cast<float>(y.imag());
  // Match complex64: ordinary values, imaginary NaNs, real NaNs, two NaNs.
  const int x_nan = 2 * std::isnan(xr) + std::isnan(xi);
  const int y_nan = 2 * std::isnan(yr) + std::isnan(yi);
  if (x_nan != y_nan) {
    return x_nan < y_nan ? -1 : 1;
  }
  const int real_result = CompareFloatComponents(xr, yr);
  return real_result != 0 ? real_result : CompareFloatComponents(xi, yi);
}

template <typename T>
int NPyEnComplex_Compare(const void* a, const void* b, void* arr) {
  T x, y;
  std::memcpy(&x, a, sizeof(T));
  std::memcpy(&y, b, sizeof(T));
  return CompareValues(x, y);
}

template <typename T>
void ByteSwapComponents(void* value) {
  using Real = typename T::value_type;
  static_assert(sizeof(Real) == 2, "Expected 16-bit complex components");
  static_assert(sizeof(T) == 2 * sizeof(Real),
                "Complex components must be adjacent");
  char* bytes = reinterpret_cast<char*>(value);
  std::swap(bytes[0], bytes[1]);
  std::swap(bytes[2], bytes[3]);
}

template <typename T>
void NPyEnComplex_CopySwap(void* dst, void* src, int swap, void* arr) {
  if (src) {
    std::memcpy(dst, src, sizeof(T));
  }
  if (swap) {
    ByteSwapComponents<T>(dst);
  }
}

template <typename T>
void NPyEnComplex_CopySwapN(void* dstv, npy_intp dstride, void* srcv,
                            npy_intp sstride, npy_intp n, int swap,
                            void* arr) {
  char* dst = reinterpret_cast<char*>(dstv);
  char* src = reinterpret_cast<char*>(srcv);
  if (!src) {
    if (swap) {
      for (npy_intp i = 0; i < n; ++i) {
        ByteSwapComponents<T>(dst + i * dstride);
      }
    }
    return;
  }
  if (swap) {
    for (npy_intp i = 0; i < n; ++i) {
      char* output = dst + i * dstride;
      std::memcpy(output, src + i * sstride, sizeof(T));
      ByteSwapComponents<T>(output);
    }
  } else if (dstride == sizeof(T) && sstride == sizeof(T)) {
    std::memcpy(dst, src, n * sizeof(T));
  } else {
    for (npy_intp i = 0; i < n; ++i) {
      std::memcpy(dst + i * dstride, src + i * sstride, sizeof(T));
    }
  }
}

template <typename T>
npy_bool NPyEnComplex_NonZero(void* data, void* arr) {
  T value;
  std::memcpy(&value, data, sizeof(T));
  if (arr && !PyDataType_ISNOTSWAPPED(
                  PyArray_DESCR(reinterpret_cast<PyArrayObject*>(arr)))) {
    ByteSwapComponents<T>(&value);
  }
  return IsNonzero(value);
}

template <typename T>
int NPyEnComplex_Fill(void* buffer_raw, npy_intp length, void* ignored) {
  if (length <= 2) {
    return 0;
  }
  char* buffer = reinterpret_cast<char*>(buffer_raw);
  T first, second;
  std::memcpy(&first, buffer, sizeof(first));
  std::memcpy(&second, buffer + sizeof(T), sizeof(second));
  const std::complex<float> start = ToComplexFloat(first);
  const std::complex<float> delta = ToComplexFloat(second) - start;
  for (npy_intp i = 2; i < length; ++i) {
    const T value = T(start + static_cast<float>(i) * delta);
    std::memcpy(buffer + i * sizeof(T), &value, sizeof(value));
  }
  return 0;
}

template <typename T>
void NPyEnComplex_DotFunc(void* ip1, npy_intp is1, void* ip2, npy_intp is2,
                          void* op, npy_intp n, void* arr) {
  char* p1 = reinterpret_cast<char*>(ip1);
  char* p2 = reinterpret_cast<char*>(ip2);
  std::complex<double> accumulator(0.0, 0.0);
  for (npy_intp i = 0; i < n; ++i) {
    T x, y;
    std::memcpy(&x, p1, sizeof(T));
    std::memcpy(&y, p2, sizeof(T));
    const auto xf = ToComplexFloat(x);
    const auto yf = ToComplexFloat(y);
    const std::complex<double> xd(xf.real(), xf.imag());
    const std::complex<double> yd(yf.real(), yf.imag());
    accumulator += xd * yd;
    p1 += is1;
    p2 += is2;
  }
  using Real = typename T::value_type;
  T result(ToComponent<Real>(accumulator.real()),
           ToComponent<Real>(accumulator.imag()));
  std::memcpy(op, &result, sizeof(T));
}

template <typename T, bool is_max>
int NPyEnComplex_ArgExtreme(void* data, npy_intp n, npy_intp* index) {
  if (n <= 0) {
    *index = 0;
    return 0;
  }
  const char* values = reinterpret_cast<const char*>(data);
  T best;
  std::memcpy(&best, values, sizeof(T));
  *index = 0;
  if (std::isnan(static_cast<float>(best.real())) ||
      std::isnan(static_cast<float>(best.imag()))) {
    return 0;
  }
  for (npy_intp i = 1; i < n; ++i) {
    T value;
    std::memcpy(&value, values + i * sizeof(T), sizeof(T));
    // NumPy propagates NaN to both extrema and stops at the first one.
    if (std::isnan(static_cast<float>(value.real())) ||
        std::isnan(static_cast<float>(value.imag()))) {
      *index = i;
      break;
    }
    const int comparison = CompareValues(value, best);
    if ((is_max && comparison > 0) || (!is_max && comparison < 0)) {
      best = value;
      *index = i;
    }
  }
  return 0;
}

template <typename T>
int NPyEnComplex_ArgMax(void* data, npy_intp n, npy_intp* max_ind,
                        void* arr) {
  return NPyEnComplex_ArgExtreme<T, true>(data, n, max_ind);
}

template <typename T>
int NPyEnComplex_ArgMin(void* data, npy_intp n, npy_intp* min_ind,
                        void* arr) {
  return NPyEnComplex_ArgExtreme<T, false>(data, n, min_ind);
}

template <typename To>
To ConvertRealToInteger(float value) {
  static_assert(std::is_integral_v<To>);
  if (std::isnan(value)) {
    // Match CUDA's float-to-integer conversion: NaN becomes zero for
    // narrower results and 1<<63 for 64-bit integer results.
    if constexpr (std::is_signed_v<To> && sizeof(To) == 8) {
      return std::numeric_limits<To>::min();
    }
    if constexpr (std::is_unsigned_v<To> && sizeof(To) == 8) {
      return To(1) << 63;
    }
    return To(0);
  }
  if (std::isinf(value)) {
    if constexpr (std::is_signed_v<To>) {
      if (value > 0.0f) {
        return sizeof(To) <= 2 ? To(-1) : std::numeric_limits<To>::max();
      }
      return sizeof(To) <= 2 ? To(0) : std::numeric_limits<To>::min();
    } else {
      return value > 0.0f ? std::numeric_limits<To>::max() : To(0);
    }
  }
  if constexpr (std::is_unsigned_v<To>) {
    if (value < 0.0f && sizeof(To) > 1) {
      // Wider unsigned CUDA conversions clamp negative values to zero. The
      // uint8 path instead goes through int64 before narrowing to one byte.
      return To(0);
    }
  }

  // Match NumPy's truncating, two's-complement conversion without casting an
  // out-of-range float directly to an integer (which is undefined in C++).
  constexpr int digits =
      std::numeric_limits<To>::digits + (std::is_signed_v<To> ? 1 : 0);
  const long double modulus = std::ldexp(1.0L, digits);
  long double reduced = std::fmod(std::trunc(static_cast<long double>(value)),
                                  modulus);
  if (reduced < 0.0L) {
    reduced += modulus;
  }
  const uint64_t bits = static_cast<uint64_t>(reduced);
  if constexpr (std::is_signed_v<To>) {
    const uint64_t max = static_cast<uint64_t>(std::numeric_limits<To>::max());
    if (bits > max) {
      return static_cast<To>(std::numeric_limits<To>::min() +
                             static_cast<To>(bits - max - 1));
    }
  }
  return static_cast<To>(bits);
}

// Legacy cast loop. The custom type is always either From or To; keeping all
// conversions here gives ComplexWarning a single insertion point.
template <typename From, typename To, typename CustomT>
void NPyEnComplexCast(void* from_void, void* to_void, npy_intp n,
                      void* fromarr, void* toarr) {
  using FromStorage = typename TypeDescriptor<From>::T;
  using ToStorage = typename TypeDescriptor<To>::T;
  if constexpr (std::is_same_v<From, CustomT> &&
                !std::is_same_v<To, CustomT> && !is_complex_v<To> &&
                !std::is_same_v<To, bool>) {
    if (GiveComplexWarning() < 0) {
      return;
    }
  }
  const char* from_bytes = reinterpret_cast<const char*>(from_void);
  char* to_bytes = reinterpret_cast<char*>(to_void);
  for (npy_intp i = 0; i < n; ++i) {
    FromStorage input;
    ToStorage output;
    std::memcpy(&input, from_bytes + i * sizeof(input), sizeof(input));
    if constexpr (std::is_same_v<To, CustomT>) {
      using Real = typename CustomT::value_type;
      if constexpr (is_complex_v<From>) {
        output = CustomT(ToComponent<Real>(input.real()),
                         ToComponent<Real>(input.imag()));
      } else {
        output = CustomT(ToComponent<Real>(input), Real(0));
      }
    } else {
      static_assert(std::is_same_v<From, CustomT>,
                    "Custom complex must be a cast endpoint");
      if constexpr (std::is_same_v<To, bool>) {
        output = static_cast<ToStorage>(IsNonzero(input));
      } else if constexpr (is_complex_v<To>) {
        using Real = typename To::value_type;
        output = To(static_cast<Real>(static_cast<float>(input.real())),
                    static_cast<Real>(static_cast<float>(input.imag())));
      } else {
        // NumPy complex-to-real conversion discards the imaginary component.
        if constexpr (std::is_integral_v<To>) {
          output = ConvertRealToInteger<ToStorage>(
              static_cast<float>(input.real()));
        } else {
          output = static_cast<ToStorage>(
              static_cast<To>(static_cast<float>(input.real())));
        }
      }
    }
    std::memcpy(to_bytes + i * sizeof(output), &output, sizeof(output));
  }
}

template <typename T, typename OtherT>
bool RegisterEnComplexCast(int numpy_type) {
  PyArray_Descr* descr = PyArray_DescrFromType(numpy_type);
  if (!descr) {
    return false;
  }
  if (PyArray_RegisterCastFunc(
          descr, TypeDescriptor<T>::Dtype(),
          NPyEnComplexCast<OtherT, T, T>) < 0) {
    Py_DECREF(descr);
    return false;
  }
  if (PyArray_RegisterCastFunc(EnComplexType<T>::npy_descr, numpy_type,
                               NPyEnComplexCast<T, OtherT, T>) < 0) {
    Py_DECREF(descr);
    return false;
  }
  Py_DECREF(descr);
  return true;
}

template <typename T>
bool RegisterSafeCastToComplex(int numpy_type) {
  Safe_PyObjectPtr descr = make_safe(
      reinterpret_cast<PyObject*>(PyArray_DescrFromType(numpy_type)));
  return descr &&
         PyArray_RegisterCanCast(
             reinterpret_cast<PyArray_Descr*>(descr.get()),
             TypeDescriptor<T>::Dtype(), NPY_NOSCALAR) >= 0;
}

}  // namespace en_complex_detail

template <typename T>
PyNumberMethods EnComplexType<T>::number_methods = {
    en_complex_detail::PyEnComplex_Add<T>,        // nb_add
    en_complex_detail::PyEnComplex_Subtract<T>,   // nb_subtract
    en_complex_detail::PyEnComplex_Multiply<T>,   // nb_multiply
    nullptr,                                      // nb_remainder
    nullptr,                                      // nb_divmod
    nullptr,                                      // nb_power
    en_complex_detail::PyEnComplex_Negative<T>,   // nb_negative
    en_complex_detail::PyEnComplex_Positive<T>,   // nb_positive
    en_complex_detail::PyEnComplex_Absolute<T>,   // nb_absolute
    en_complex_detail::PyEnComplex_Bool<T>,       // nb_nonzero
    nullptr,                                      // nb_invert
    nullptr,                                      // nb_lshift
    nullptr,                                      // nb_rshift
    nullptr,                                      // nb_and
    nullptr,                                      // nb_xor
    nullptr,                                      // nb_or
    en_complex_detail::PyEnComplex_Int<T>,        // nb_int
    nullptr,                                      // reserved
    en_complex_detail::PyEnComplex_Float<T>,      // nb_float
    nullptr,                                      // nb_inplace_add
    nullptr,                                      // nb_inplace_subtract
    nullptr,                                      // nb_inplace_multiply
    nullptr,                                      // nb_inplace_remainder
    nullptr,                                      // nb_inplace_power
    nullptr,                                      // nb_inplace_lshift
    nullptr,                                      // nb_inplace_rshift
    nullptr,                                      // nb_inplace_and
    nullptr,                                      // nb_inplace_xor
    nullptr,                                      // nb_inplace_or
    nullptr,                                      // nb_floor_divide
    en_complex_detail::PyEnComplex_TrueDivide<T>,  // nb_true_divide
    nullptr,                                      // nb_inplace_floor_divide
    nullptr,                                      // nb_inplace_true_divide
    nullptr,                                      // nb_index
};

template <typename T>
PyMethodDef EnComplexType<T>::methods[] = {
    {"__complex__",
     reinterpret_cast<PyCFunction>(en_complex_detail::PyEnComplex_Complex<T>),
     METH_NOARGS, "Convert to Python complex."},
    {"__format__",
     reinterpret_cast<PyCFunction>(en_complex_detail::PyEnComplex_Format<T>),
     METH_O, "Format a custom complex value."},
    {nullptr, nullptr, 0, nullptr},
};

template <typename T>
PyGetSetDef EnComplexType<T>::getset[] = {
    {"real", reinterpret_cast<getter>(en_complex_detail::PyEnComplex_Real<T>),
     nullptr, nullptr, nullptr},
    {"imag", reinterpret_cast<getter>(en_complex_detail::PyEnComplex_Imag<T>),
     nullptr, nullptr, nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr},
};

template <typename T>
PyArray_ArrFuncs EnComplexType<T>::arr_funcs;

template <typename T>
bool RegisterComplexCasts() {
  using en_complex_detail::RegisterEnComplexCast;
  using en_complex_detail::RegisterSafeCastToComplex;
  if (!RegisterEnComplexCast<T, Eigen::half>(NPY_HALF) ||
      !RegisterEnComplexCast<T, float>(NPY_FLOAT) ||
      !RegisterEnComplexCast<T, double>(NPY_DOUBLE) ||
      !RegisterEnComplexCast<T, long double>(NPY_LONGDOUBLE) ||
      !RegisterEnComplexCast<T, bool>(NPY_BOOL) ||
      !RegisterEnComplexCast<T, unsigned char>(NPY_UBYTE) ||
      !RegisterEnComplexCast<T, unsigned short>(NPY_USHORT) ||
      !RegisterEnComplexCast<T, unsigned int>(NPY_UINT) ||
      !RegisterEnComplexCast<T, unsigned long>(NPY_ULONG) ||
      !RegisterEnComplexCast<T, unsigned long long>(NPY_ULONGLONG) ||
      !RegisterEnComplexCast<T, signed char>(NPY_BYTE) ||
      !RegisterEnComplexCast<T, short>(NPY_SHORT) ||
      !RegisterEnComplexCast<T, int>(NPY_INT) ||
      !RegisterEnComplexCast<T, long>(NPY_LONG) ||
      !RegisterEnComplexCast<T, long long>(NPY_LONGLONG) ||
      !RegisterEnComplexCast<T, std::complex<float>>(NPY_CFLOAT) ||
      !RegisterEnComplexCast<T, std::complex<double>>(NPY_CDOUBLE) ||
      !RegisterEnComplexCast<T, std::complex<long double>>(NPY_CLONGDOUBLE)) {
    return false;
  }

  if (PyArray_RegisterCanCast(EnComplexType<T>::npy_descr, NPY_CFLOAT,
                              NPY_NOSCALAR) < 0 ||
      PyArray_RegisterCanCast(EnComplexType<T>::npy_descr, NPY_CDOUBLE,
                              NPY_NOSCALAR) < 0 ||
      PyArray_RegisterCanCast(EnComplexType<T>::npy_descr, NPY_CLONGDOUBLE,
                              NPY_NOSCALAR) < 0) {
    return false;
  }
  if (!RegisterSafeCastToComplex<T>(NPY_BOOL) ||
      !RegisterSafeCastToComplex<T>(NPY_UBYTE) ||
      !RegisterSafeCastToComplex<T>(NPY_BYTE)) {
    return false;
  }
  if constexpr (std::is_same_v<typename T::value_type, Eigen::half>) {
    if (!RegisterSafeCastToComplex<T>(NPY_HALF)) {
      return false;
    }
  }
  return true;
}

template <typename T>
bool RegisterComplexUFuncs(PyObject* numpy) {
  namespace detail = en_complex_detail;
  if (!detail::InitializeNumPyVersion(numpy)) {
    return false;
  }
  return
      RegisterUFunc<BinaryUFunc<T, T, ufuncs::Add<T>>, T>(numpy, "add") &&
      RegisterUFunc<BinaryUFunc<T, T, ufuncs::Subtract<T>>, T>(numpy,
                                                               "subtract") &&
      RegisterUFunc<BinaryUFunc<T, T, ufuncs::Multiply<T>>, T>(numpy,
                                                               "multiply") &&
      RegisterUFunc<BinaryUFunc<T, T, ufuncs::TrueDivide<T>>, T>(numpy,
                                                                 "divide") &&
      RegisterUFunc<BinaryUFunc<T, T, ufuncs::TrueDivide<T>>, T>(
          numpy, "true_divide") &&
      RegisterUFunc<UnaryUFunc<T, T, ufuncs::Negative<T>>, T>(numpy,
                                                              "negative") &&
      RegisterUFunc<UnaryUFunc<T, T, ufuncs::Positive<T>>, T>(numpy,
                                                              "positive") &&
      RegisterUFunc<BinaryUFunc<T, T, detail::Power<T>>, T>(numpy, "power") &&
      RegisterUFunc<UnaryUFunc<T, typename T::value_type, detail::Abs<T>>, T>(
          numpy, "absolute") &&
      RegisterUFunc<UnaryUFunc<T, T, detail::Conjugate<T>>, T>(numpy,
                                                               "conjugate") &&
      RegisterUFunc<UnaryUFunc<T, T, detail::Rint<T>>, T>(numpy, "rint") &&
      RegisterUFunc<UnaryUFunc<T, T, detail::Sign<T>>, T>(numpy, "sign") &&
      RegisterUFunc<UnaryUFunc<T, T, detail::Reciprocal<T>>, T>(numpy,
                                                                "reciprocal") &&
      RegisterUFunc<UnaryUFunc<T, T, detail::Square<T>>, T>(numpy, "square") &&
      RegisterUFunc<UnaryUFunc<T, T, detail::Sqrt<T>>, T>(numpy, "sqrt") &&
      RegisterUFunc<UnaryUFunc<T, T, detail::Exp<T>>, T>(numpy, "exp") &&
      RegisterUFunc<UnaryUFunc<T, T, detail::Exp2<T>>, T>(numpy, "exp2") &&
      RegisterUFunc<UnaryUFunc<T, T, detail::Expm1<T>>, T>(numpy, "expm1") &&
      RegisterUFunc<UnaryUFunc<T, T, detail::Log<T>>, T>(numpy, "log") &&
      RegisterUFunc<UnaryUFunc<T, T, detail::Log2<T>>, T>(numpy, "log2") &&
      RegisterUFunc<UnaryUFunc<T, T, detail::Log10<T>>, T>(numpy, "log10") &&
      RegisterUFunc<UnaryUFunc<T, T, detail::Log1p<T>>, T>(numpy, "log1p") &&
      RegisterUFunc<UnaryUFunc<T, T, detail::Sin<T>>, T>(numpy, "sin") &&
      RegisterUFunc<UnaryUFunc<T, T, detail::Cos<T>>, T>(numpy, "cos") &&
      RegisterUFunc<UnaryUFunc<T, T, detail::Tan<T>>, T>(numpy, "tan") &&
      RegisterUFunc<UnaryUFunc<T, T, detail::Arcsin<T>>, T>(numpy, "arcsin") &&
      RegisterUFunc<UnaryUFunc<T, T, detail::Arccos<T>>, T>(numpy, "arccos") &&
      RegisterUFunc<UnaryUFunc<T, T, detail::Arctan<T>>, T>(numpy, "arctan") &&
      RegisterUFunc<UnaryUFunc<T, T, detail::Sinh<T>>, T>(numpy, "sinh") &&
      RegisterUFunc<UnaryUFunc<T, T, detail::Cosh<T>>, T>(numpy, "cosh") &&
      RegisterUFunc<UnaryUFunc<T, T, detail::Tanh<T>>, T>(numpy, "tanh") &&
      RegisterUFunc<UnaryUFunc<T, T, detail::Arcsinh<T>>, T>(numpy,
                                                             "arcsinh") &&
      RegisterUFunc<UnaryUFunc<T, T, detail::Arccosh<T>>, T>(numpy,
                                                             "arccosh") &&
      RegisterUFunc<UnaryUFunc<T, T, detail::Arctanh<T>>, T>(numpy,
                                                             "arctanh") &&
      RegisterUFunc<BinaryUFunc<T, bool, detail::Eq<T>>, T>(numpy, "equal") &&
      RegisterUFunc<BinaryUFunc<T, bool, detail::Ne<T>>, T>(numpy,
                                                            "not_equal") &&
      RegisterUFunc<BinaryUFunc<T, bool, detail::Lt<T>>, T>(numpy, "less") &&
      RegisterUFunc<BinaryUFunc<T, bool, detail::Gt<T>>, T>(numpy, "greater") &&
      RegisterUFunc<BinaryUFunc<T, bool, detail::Le<T>>, T>(numpy,
                                                            "less_equal") &&
      RegisterUFunc<BinaryUFunc<T, bool, detail::Ge<T>>, T>(
          numpy, "greater_equal") &&
      RegisterUFunc<BinaryUFunc<T, bool, detail::LogicalAnd<T>>, T>(
          numpy, "logical_and") &&
      RegisterUFunc<BinaryUFunc<T, bool, detail::LogicalOr<T>>, T>(
          numpy, "logical_or") &&
      RegisterUFunc<BinaryUFunc<T, bool, detail::LogicalXor<T>>, T>(
          numpy, "logical_xor") &&
      RegisterUFunc<UnaryUFunc<T, bool, detail::LogicalNot<T>>, T>(
          numpy, "logical_not") &&
      RegisterUFunc<UnaryUFunc<T, bool, detail::IsFinite<T>>, T>(numpy,
                                                                 "isfinite") &&
      RegisterUFunc<UnaryUFunc<T, bool, detail::IsInf<T>>, T>(numpy, "isinf") &&
      RegisterUFunc<UnaryUFunc<T, bool, detail::IsNan<T>>, T>(numpy, "isnan");
}

template <typename T>
bool RegisterComplexDtype(PyObject* numpy) {
  namespace detail = en_complex_detail;
  Safe_PyObjectPtr name =
      make_safe(PyUnicode_FromString(TypeDescriptor<T>::kTypeName));
  Safe_PyObjectPtr qualname =
      make_safe(PyUnicode_FromString(TypeDescriptor<T>::kTypeName));
  PyHeapTypeObject* heap_type = reinterpret_cast<PyHeapTypeObject*>(
      PyType_Type.tp_alloc(&PyType_Type, 0));
  if (!heap_type) {
    return false;
  }
  // Do not invoke GC before PyType_Ready; the heap type is only partially
  // initialized until then.
  heap_type->ht_name = name.release();
  heap_type->ht_qualname = qualname.release();
  PyTypeObject* type = &heap_type->ht_type;
  type->tp_name = TypeDescriptor<T>::kTypeName;
  type->tp_basicsize = sizeof(detail::PyEnComplex<T>);
  type->tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_HEAPTYPE;
  type->tp_base = &PyGenericArrType_Type;
  type->tp_new = detail::PyEnComplex_New<T>;
  type->tp_repr = detail::PyEnComplex_Repr<T>;
  type->tp_hash = detail::PyEnComplex_Hash<T>;
  type->tp_str = detail::PyEnComplex_Str<T>;
  type->tp_doc = const_cast<char*>(TypeDescriptor<T>::kTpDoc);
  type->tp_richcompare = detail::PyEnComplex_RichCompare<T>;
  type->tp_as_number = &EnComplexType<T>::number_methods;
  type->tp_methods = EnComplexType<T>::methods;
  type->tp_getset = EnComplexType<T>::getset;
  if (PyType_Ready(type) < 0) {
    return false;
  }
  TypeDescriptor<T>::type_ptr = reinterpret_cast<PyObject*>(type);

  Safe_PyObjectPtr module = make_safe(PyUnicode_FromString("en_dtypes"));
  if (!module ||
      PyObject_SetAttrString(TypeDescriptor<T>::type_ptr, "__module__",
                             module.get()) < 0) {
    return false;
  }

  PyArray_ArrFuncs& arr_funcs = EnComplexType<T>::arr_funcs;
  PyArray_InitArrFuncs(&arr_funcs);
  arr_funcs.getitem = detail::NPyEnComplex_GetItem<T>;
  arr_funcs.setitem = detail::NPyEnComplex_SetItem<T>;
  arr_funcs.compare = detail::NPyEnComplex_Compare<T>;
  arr_funcs.copyswapn = detail::NPyEnComplex_CopySwapN<T>;
  arr_funcs.copyswap = detail::NPyEnComplex_CopySwap<T>;
  arr_funcs.nonzero = detail::NPyEnComplex_NonZero<T>;
  arr_funcs.fill = detail::NPyEnComplex_Fill<T>;
  arr_funcs.dotfunc = detail::NPyEnComplex_DotFunc<T>;
  arr_funcs.argmax = detail::NPyEnComplex_ArgMax<T>;
  arr_funcs.argmin = detail::NPyEnComplex_ArgMin<T>;

  // NumPy 1.x retains the prototype, while NumPy 2.x allocates and owns the
  // registered descriptor. Keep the static prototype alive for both.
  PyArray_DescrProto& descr_proto = EnComplexType<T>::npy_descr_proto;
  descr_proto = detail::GetEnComplexDescrProto<T>();
#if PY_MINOR_VERSION < 9
  Py_TYPE(&descr_proto) = &PyArrayDescr_Type;
#else
  Py_SET_TYPE(&descr_proto, &PyArrayDescr_Type);
#endif
  descr_proto.typeobj = type;
  TypeDescriptor<T>::npy_type = PyArray_RegisterDataType(&descr_proto);
  if (TypeDescriptor<T>::npy_type < 0) {
    return false;
  }

  // Intentionally leaked, matching the process-lifetime legacy descriptor.
  EnComplexType<T>::npy_descr =
      PyArray_DescrFromType(TypeDescriptor<T>::npy_type);
  if (!EnComplexType<T>::npy_descr) {
    return false;
  }

  Safe_PyObjectPtr type_dict =
      make_safe(PyObject_GetAttrString(numpy, "sctypeDict"));
  if (!type_dict ||
      PyDict_SetItemString(type_dict.get(), TypeDescriptor<T>::kTypeName,
                           TypeDescriptor<T>::type_ptr) < 0) {
    return false;
  }
  if (PyObject_SetAttrString(
          TypeDescriptor<T>::type_ptr, "dtype",
          reinterpret_cast<PyObject*>(EnComplexType<T>::npy_descr)) < 0) {
    return false;
  }

  return RegisterComplexCasts<T>() && RegisterComplexUFuncs<T>(numpy);
}

}  // namespace en_dtypes

#if NPY_ABI_VERSION < 0x02000000
#undef PyArray_DescrProto
#endif

#endif  // EN_DTYPES_EN_COMPLEX_H_
