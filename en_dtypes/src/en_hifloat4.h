/* Copyright 2026 The en_dtypes Authors.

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

#ifndef EN_DTYPES_EN_HIFLOAT4_H_
#define EN_DTYPES_EN_HIFLOAT4_H_

// Must be included first
// clang-format off
#include "src/numpy.h"  // NOLINT
// clang-format on

#include <algorithm>  // NOLINT
#include <cstdint>    // NOLINT
#include <cstring>    // NOLINT
#include <limits>   // NOLINT
#include <locale>   // NOLINT
#include <memory>   // NOLINT
#include <type_traits>  // NOLINT
// Place `<locale>` before <Python.h> to avoid a build failure in macOS.
#include <Python.h>

#include "src/common.h"  // NOLINT

#if NPY_ABI_VERSION < 0x02000000
#define PyArray_DescrProto PyArray_Descr
#endif

namespace en_dtypes {

// Complete HiFloat4 scaling metadata. The word is deliberately opaque: its
// fields are decoded only by the private HiFloat4 codec.
struct hifloat4_scale {
  constexpr hifloat4_scale() : word(0) {}
  explicit constexpr hifloat4_scale(uint32_t raw_word) : word(raw_word) {}

  uint32_t word;
};

static_assert(sizeof(hifloat4_scale) == 4, "Scale storage must be four bytes");
static_assert(std::is_standard_layout_v<hifloat4_scale>,
              "Scale storage must be standard-layout");
static_assert(std::is_trivially_copyable_v<hifloat4_scale>,
              "Scale storage must be trivially copyable");

template <typename T>
struct EnHiFloat4ScaleType {
  static int Dtype() { return npy_type; }

  static int npy_type;
  static PyObject* type_ptr;
  static PyNumberMethods number_methods;
  static PyMethodDef methods[];
  static PyArray_ArrFuncs arr_funcs;
  static PyArray_DescrProto npy_descr_proto;
  static PyArray_Descr* npy_descr;
};

template <typename T>
int EnHiFloat4ScaleType<T>::npy_type = NPY_NOTYPE;
template <typename T>
PyObject* EnHiFloat4ScaleType<T>::type_ptr = nullptr;
template <typename T>
PyArray_DescrProto EnHiFloat4ScaleType<T>::npy_descr_proto;
template <typename T>
PyArray_Descr* EnHiFloat4ScaleType<T>::npy_descr = nullptr;

namespace en_hifloat4_detail {

template <typename T>
struct PyEnHiFloat4Scale {
  PyObject_HEAD;
  T value;
};

template <typename T>
bool PyEnHiFloat4Scale_Check(PyObject* object) {
  return PyObject_TypeCheck(
      object, reinterpret_cast<PyTypeObject*>(TypeDescriptor<T>::type_ptr));
}

template <typename T>
T PyEnHiFloat4Scale_Value(PyObject* object) {
  return reinterpret_cast<PyEnHiFloat4Scale<T>*>(object)->value;
}

template <typename T>
Safe_PyObjectPtr PyEnHiFloat4Scale_FromT(T value) {
  PyTypeObject* type =
      reinterpret_cast<PyTypeObject*>(TypeDescriptor<T>::type_ptr);
  Safe_PyObjectPtr result = make_safe(type->tp_alloc(type, 0));
  auto* object = reinterpret_cast<PyEnHiFloat4Scale<T>*>(result.get());
  if (object) {
    object->value = value;
  }
  return result;
}

inline void ByteSwapWord(void* value) {
  char* bytes = reinterpret_cast<char*>(value);
  std::swap(bytes[0], bytes[3]);
  std::swap(bytes[1], bytes[2]);
}

template <typename T>
bool CastToHiFloat4Scale(PyObject* arg, T* output) {
  static_assert(sizeof(T) == sizeof(uint32_t), "Expected a raw 32-bit word");
  if (PyEnHiFloat4Scale_Check<T>(arg)) {
    *output = PyEnHiFloat4Scale_Value<T>(arg);
    return true;
  }
  if (PyArray_IsZeroDim(arg)) {
    PyArrayObject* array = reinterpret_cast<PyArrayObject*>(arg);
    if (PyArray_TYPE(array) == TypeDescriptor<T>::Dtype()) {
      std::memcpy(output, PyArray_DATA(array), sizeof(T));
      if (!PyDataType_ISNOTSWAPPED(PyArray_DESCR(array))) {
        ByteSwapWord(output);
      }
      return true;
    }
    Safe_PyObjectPtr scalar =
        make_safe(PyArray_ToScalar(PyArray_DATA(array), array));
    return scalar && CastToHiFloat4Scale<T>(scalar.get(), output);
  }

  Safe_PyObjectPtr index = make_safe(PyNumber_Index(arg));
  if (!index) {
    return false;
  }
  const unsigned long long word =  // NOLINT(runtime/int)
      PyLong_AsUnsignedLongLong(index.get());
  if (PyErr_Occurred()) {
    return false;
  }
  if (word > std::numeric_limits<uint32_t>::max()) {
    PyErr_SetString(PyExc_OverflowError,
                    "hifloat4_scale word must fit in uint32");
    return false;
  }
  *output = T(static_cast<uint32_t>(word));
  return true;
}

template <typename T>
PyObject* PyEnHiFloat4Scale_New(PyTypeObject* type, PyObject* args,
                                PyObject* kwds) {
  if (kwds && PyDict_Size(kwds)) {
    PyErr_SetString(PyExc_TypeError, "constructor takes no keyword arguments");
    return nullptr;
  }
  if (PyTuple_Size(args) != 1) {
    PyErr_Format(PyExc_TypeError,
                 "expected an integer word as argument to %s constructor",
                 TypeDescriptor<T>::kTypeName);
    return nullptr;
  }
  PyObject* arg = PyTuple_GetItem(args, 0);
  if (PyEnHiFloat4Scale_Check<T>(arg)) {
    Py_INCREF(arg);
    return arg;
  }
  T value;
  if (CastToHiFloat4Scale<T>(arg, &value)) {
    return PyEnHiFloat4Scale_FromT<T>(value).release();
  }
  return nullptr;
}

template <typename T>
int PyEnHiFloat4Scale_Bool(PyObject* self) {
  return PyEnHiFloat4Scale_Value<T>(self).word != 0;
}

template <typename T>
PyObject* PyEnHiFloat4Scale_Reduce(PyObject* self, PyObject*) {
  const uint32_t word = PyEnHiFloat4Scale_Value<T>(self).word;
  Safe_PyObjectPtr arg = make_safe(PyLong_FromUnsignedLong(word));
  if (!arg) {
    return nullptr;
  }
  Safe_PyObjectPtr args = make_safe(PyTuple_Pack(1, arg.get()));
  if (!args) {
    return nullptr;
  }
  return PyTuple_Pack(2, reinterpret_cast<PyObject*>(Py_TYPE(self)), args.get());
}

template <typename T>
PyArray_DescrProto GetEnHiFloat4ScaleDescrProto() {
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
      /*f=*/&EnHiFloat4ScaleType<T>::arr_funcs,
      /*metadata=*/nullptr,
      /*c_metadata=*/nullptr,
      /*hash=*/-1,
  };
}

template <typename T>
PyObject* NPyEnHiFloat4Scale_GetItem(void* data, void* arr) {
  T value;
  std::memcpy(&value, data, sizeof(T));
  if (arr && !PyDataType_ISNOTSWAPPED(
                  PyArray_DESCR(reinterpret_cast<PyArrayObject*>(arr)))) {
    ByteSwapWord(&value);
  }
  return PyEnHiFloat4Scale_FromT<T>(value).release();
}

template <typename T>
int NPyEnHiFloat4Scale_SetItem(PyObject* item, void* data, void* arr) {
  T value;
  if (!CastToHiFloat4Scale<T>(item, &value)) {
    if (!PyErr_Occurred()) {
      PyErr_Format(PyExc_TypeError, "expected scale scalar or integer, got %s",
                   Py_TYPE(item)->tp_name);
    }
    return -1;
  }
  if (arr && !PyDataType_ISNOTSWAPPED(
                  PyArray_DESCR(reinterpret_cast<PyArrayObject*>(arr)))) {
    ByteSwapWord(&value);
  }
  std::memcpy(data, &value, sizeof(T));
  return 0;
}

template <typename T>
void NPyEnHiFloat4Scale_CopySwap(void* dst, void* src, int swap, void* arr) {
  if (src) {
    std::memcpy(dst, src, sizeof(T));
  }
  if (swap) {
    ByteSwapWord(dst);
  }
}

template <typename T>
void NPyEnHiFloat4Scale_CopySwapN(void* dstv, npy_intp dstride, void* srcv,
                                  npy_intp sstride, npy_intp n, int swap,
                                  void* arr) {
  char* dst = reinterpret_cast<char*>(dstv);
  char* src = reinterpret_cast<char*>(srcv);
  if (!src) {
    if (swap) {
      for (npy_intp i = 0; i < n; ++i) {
        ByteSwapWord(dst + i * dstride);
      }
    }
    return;
  }
  if (swap) {
    for (npy_intp i = 0; i < n; ++i) {
      char* output = dst + i * dstride;
      std::memcpy(output, src + i * sstride, sizeof(T));
      ByteSwapWord(output);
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
npy_bool NPyEnHiFloat4Scale_NonZero(void* data, void* arr) {
  T value;
  std::memcpy(&value, data, sizeof(T));
  return value.word != 0;
}

template <typename T>
int NPyEnHiFloat4Scale_Fill(void* buffer, npy_intp length, void* ignored) {
  if (length > 0) {
    std::memset(buffer, 0, length * sizeof(T));
  }
  return 0;
}

}  // namespace en_hifloat4_detail

template <typename T>
PyNumberMethods EnHiFloat4ScaleType<T>::number_methods = {};

template <typename T>
PyMethodDef EnHiFloat4ScaleType<T>::methods[] = {
    {"__reduce__",
     reinterpret_cast<PyCFunction>(
         en_hifloat4_detail::PyEnHiFloat4Scale_Reduce<T>),
     METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

template <typename T>
PyArray_ArrFuncs EnHiFloat4ScaleType<T>::arr_funcs;

template <typename T>
bool RegisterHiFloat4ScaleDtype(PyObject* numpy) {
  namespace detail = en_hifloat4_detail;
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
  type->tp_basicsize = sizeof(detail::PyEnHiFloat4Scale<T>);
  type->tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_HEAPTYPE;
  type->tp_base = &PyGenericArrType_Type;
  type->tp_new = detail::PyEnHiFloat4Scale_New<T>;
  type->tp_doc = const_cast<char*>(TypeDescriptor<T>::kTpDoc);
  EnHiFloat4ScaleType<T>::number_methods.nb_bool =
      detail::PyEnHiFloat4Scale_Bool<T>;
  type->tp_as_number = &EnHiFloat4ScaleType<T>::number_methods;
  type->tp_methods = EnHiFloat4ScaleType<T>::methods;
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

  PyArray_ArrFuncs& arr_funcs = EnHiFloat4ScaleType<T>::arr_funcs;
  PyArray_InitArrFuncs(&arr_funcs);
  arr_funcs.getitem = detail::NPyEnHiFloat4Scale_GetItem<T>;
  arr_funcs.setitem = detail::NPyEnHiFloat4Scale_SetItem<T>;
  arr_funcs.copyswap = detail::NPyEnHiFloat4Scale_CopySwap<T>;
  arr_funcs.copyswapn = detail::NPyEnHiFloat4Scale_CopySwapN<T>;
  arr_funcs.nonzero = detail::NPyEnHiFloat4Scale_NonZero<T>;
  arr_funcs.fill = detail::NPyEnHiFloat4Scale_Fill<T>;

  // NumPy 1.x retains the prototype, while NumPy 2.x allocates and owns the
  // registered descriptor. Keep the static prototype alive for both.
  PyArray_DescrProto& descr_proto = EnHiFloat4ScaleType<T>::npy_descr_proto;
  descr_proto = detail::GetEnHiFloat4ScaleDescrProto<T>();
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
  EnHiFloat4ScaleType<T>::npy_descr =
      PyArray_DescrFromType(TypeDescriptor<T>::npy_type);
  if (!EnHiFloat4ScaleType<T>::npy_descr) {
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
          reinterpret_cast<PyObject*>(EnHiFloat4ScaleType<T>::npy_descr)) < 0) {
    return false;
  }
  return true;
}

}  // namespace en_dtypes

#if NPY_ABI_VERSION < 0x02000000
#undef PyArray_DescrProto
#endif

#endif  // EN_DTYPES_EN_HIFLOAT4_H_
