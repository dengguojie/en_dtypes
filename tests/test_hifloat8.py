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

import en_dtypes as en


def test_hifloat8_finfo_exponents_match_normal_range():
  info = en.finfo(en.hifloat8)
  assert float(info.tiny) == 2.0**-15
  assert float(info.smallest_subnormal) == 2.0**-22
  assert float(info.max) == 2.0**15
  assert info.minexp == -15
  assert info.maxexp == 16
