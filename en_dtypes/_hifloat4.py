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

"""Private raw HiFloat4 element and scale codecs."""

import operator
from typing import Tuple

import numpy as np

from en_dtypes._en_dtypes_ext import hifloat4
from en_dtypes._en_dtypes_ext import hifloat4_scale


_HIFLOAT4_DTYPE = np.dtype(hifloat4)
_HIFLOAT4_SCALE_DTYPE = np.dtype(hifloat4_scale)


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
