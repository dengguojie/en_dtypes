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
"""Optional cross-checks against PyTorch's complex32 implementation."""

import numpy as np
import pytest

import en_dtypes as ed


torch = pytest.importorskip("torch")
C = ed.complex32


def _torch32(x):
  return torch.from_numpy(np.asarray(x).astype(np.complex64)).to(torch.complex32)


def _numpy32(x):
  return x.to(torch.complex64).numpy().astype(C)


def test_component_dtype_and_basic_arithmetic_match_torch():
  x = np.array([0.5 + 0.25j, 1.0 - 0.5j], dtype=C)
  y = np.array([1.0 + 0.5j, 0.25 + 0.125j], dtype=C)
  tx, ty = _torch32(x), _torch32(y)

  assert tx.real.dtype == torch.float16
  assert tx.imag.dtype == torch.float16
  np.testing.assert_array_equal(ed.real(x), tx.real.numpy())
  np.testing.assert_array_equal(ed.imag(x), tx.imag.numpy())

  for en_result, torch_result in [
      (x + y, tx + ty),
      (x - y, tx - ty),
      (x * y, tx * ty),
      (-x, -tx),
      (np.conjugate(x), tx.conj()),
  ]:
    assert en_result.dtype == np.dtype(C)
    np.testing.assert_array_equal(en_result, _numpy32(torch_result))


def test_absolute_matches_torch_and_returns_float16():
  x = np.array([3 + 4j, 0 - 2j], dtype=C)
  expected = torch.abs(_torch32(x))
  assert expected.dtype == torch.float16
  assert np.absolute(x).dtype == np.dtype(np.float16)
  np.testing.assert_allclose(np.absolute(x), expected.numpy(), rtol=1e-3)
