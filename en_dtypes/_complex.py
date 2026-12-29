# Copyright 2026 The en_dtypes Authors.
# Copyright 2022 The ml_dtypes Authors.
# Derived in part from the ml_dtypes project (see NOTICE).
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
"""Helpers for complex32 functionality not covered by legacy NumPy hooks."""

import functools

import numpy as np

from en_dtypes._en_dtypes_ext import complex32


def _complex32_component_view(x, index):
  component_dtype = np.dtype(np.float16)
  if x.dtype.byteorder in ("<", ">"):
    component_dtype = component_dtype.newbyteorder(x.dtype.byteorder)
  # Older NumPy cannot reinterpret non-contiguous custom dtypes directly.
  # Address the underlying storage explicitly to preserve arbitrary views.
  base = x
  offset = index * component_dtype.itemsize if x.size else 0
  while isinstance(base.base, np.ndarray):
    parent = base.base
    offset += (base.__array_interface__["data"][0] -
               parent.__array_interface__["data"][0])
    base = parent
  result = np.ndarray(x.shape, dtype=component_dtype, buffer=base,
                      offset=offset, strides=x.strides)
  result.flags.writeable = x.flags.writeable
  return result


def real(x):
  """Return the real component of a complex array."""
  if isinstance(x, np.ndarray) and x.dtype.type is complex32:
    return _complex32_component_view(x, 0)
  return x.real


def imag(x):
  """Return the imaginary component of a complex array."""
  if isinstance(x, np.ndarray) and x.dtype.type is complex32:
    return _complex32_component_view(x, 1)
  return x.imag


def _as_complex64(x):
  x = np.asarray(x)
  return x.astype(np.complex64) if x.dtype.type is complex32 else x


def angle(x, deg=False):
  """Return the angle of a complex value, with float16 component inputs."""
  result = np.arctan2(imag(x), real(x))
  if deg:
    result = result * (180.0 / np.pi)
  return result


def real_if_close(x, tol=100):
  """Return the real component when a complex32 array is nearly real."""
  x = np.asarray(x)
  if x.dtype.type is not complex32:
    return np.real_if_close(x, tol=tol)
  if np.all(np.abs(imag(x)) < tol * np.finfo(np.float16).eps):
    return real(x)
  return x


def sum(x, *args, **kwargs):  # pylint: disable=redefined-builtin
  """Sum values, defaulting to complex64 accumulation for complex32."""
  if np.asarray(x).dtype.type is complex32:
    kwargs.setdefault("dtype", np.complex64)
  return np.sum(_as_complex64(x), *args, **kwargs)


def norm(x, *args, **kwargs):
  """Compute a norm without discarding the imaginary component."""
  return np.linalg.norm(_as_complex64(x), *args, **kwargs)


def var(x, *args, **kwargs):
  """Compute complex variance using complex64 and return a real dtype."""
  return np.var(_as_complex64(x), *args, **kwargs)


def std(x, *args, **kwargs):
  """Compute complex standard deviation and return a real dtype."""
  return np.std(_as_complex64(x), *args, **kwargs)


def nan_to_num(x, copy=True, nan=0.0, posinf=None, neginf=None):
  """Replace NaN and infinities in both complex components."""
  x = np.asarray(x)
  if x.dtype.type is not complex32:
    return np.nan_to_num(x, copy=copy, nan=nan, posinf=posinf,
                         neginf=neginf)
  if copy:
    x = x.copy()
  for component in (real(x), imag(x)):
    np.nan_to_num(component, copy=False, nan=nan, posinf=posinf,
                  neginf=neginf)
  return x


def nansum(x, *args, **kwargs):
  """Sum values while ignoring entries with a NaN in either component."""
  return np.nansum(_as_complex64(x), *args, **kwargs)


def nanmean(x, *args, **kwargs):
  """Compute the mean while ignoring entries with a NaN component."""
  return np.nanmean(_as_complex64(x), *args, **kwargs)


def nanvar(x, *args, **kwargs):
  """Compute variance while ignoring entries with a NaN component."""
  return np.nanvar(_as_complex64(x), *args, **kwargs)


def _is_plain_vdot_input(value):
  if type(value) is np.ndarray or isinstance(
      value, (np.generic, int, float, complex)):
    return True
  if isinstance(value, (list, tuple)):
    return all(_is_plain_vdot_input(item) for item in value)
  return False


def _contains_complex32(value):
  if isinstance(value, complex32):
    return True
  if type(value) is np.ndarray:
    return value.dtype.type is complex32
  if isinstance(value, (list, tuple)):
    return any(_contains_complex32(item) for item in value)
  return False


_numpy_vdot = getattr(np.vdot, "_en_dtypes_original_vdot", np.vdot)


@functools.wraps(_numpy_vdot)
def _vdot(a, b):
  """Conjugate complex32 inputs before NumPy's legacy dtype dot hook."""
  if (_is_plain_vdot_input(a) and _is_plain_vdot_input(b) and
      (_contains_complex32(a) or _contains_complex32(b))):
    a = np.asarray(np.conjugate(a)).ravel()
    b = np.asarray(b).ravel()
    return np.dot(a, b)
  return _numpy_vdot(a, b)


# NumPy applies dotfunc without conjugation to non-native complex dtypes.
_vdot._en_dtypes_original_vdot = _numpy_vdot
np.vdot = _vdot
