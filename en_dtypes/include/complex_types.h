/* Copyright 2026 The en_dtypes Authors.
   Copyright 2026 The TensorFlow Authors. All Rights Reserved.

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
 * Derived from ml_dtypes/include/complex_types.h at ml_dtypes commit
 * 2bccc31997385b060825890aeb462a92a10841ba.
 *
 * Modifications:
 * - Adapted the upstream complex32 type to the en_dtypes namespace and
 *   standalone float16-component storage.
 * - Removed bcomplex32 and ml_dtypes-only traits, and added en_dtypes layout
 *   checks and NumPy-compatible component-wise multiplication/division.
 *
 * See NOTICE for the upstream project, licensing, and revision details.
 */

#ifndef EN_DTYPES_COMPLEX_TYPES_H_
#define EN_DTYPES_COMPLEX_TYPES_H_

#include <cmath>
#include <complex>
#include <type_traits>

#include "Eigen/Core"

namespace en_dtypes {
namespace en_complex_internal {

inline std::complex<float> ComplexMul(const std::complex<float>& a,
                                      const std::complex<float>& b) {
  // Match NumPy's cmul: direct component arithmetic, including Inf/NaN
  // propagation, rather than std::complex's scaled implementation.
  return {a.real() * b.real() - a.imag() * b.imag(),
          a.real() * b.imag() + a.imag() * b.real()};
}

inline std::complex<float> ComplexDiv(const std::complex<float>& a,
                                      const std::complex<float>& b) {
  // Match NumPy's cdiv ratio algorithm.
  const float abs_br = std::abs(b.real());
  const float abs_bi = std::abs(b.imag());
  if (abs_br >= abs_bi) {
    if (abs_br == 0.0f && abs_bi == 0.0f) {
      return {a.real() / abs_br, a.imag() / abs_bi};
    }
    const float ratio = b.imag() / b.real();
    const float scale = 1.0f / (b.real() + b.imag() * ratio);
    return {(a.real() + a.imag() * ratio) * scale,
            (a.imag() - a.real() * ratio) * scale};
  }
  const float ratio = b.real() / b.imag();
  const float scale = 1.0f / (b.imag() + b.real() * ratio);
  return {(a.real() * ratio + a.imag()) * scale,
          (a.imag() * ratio - a.real()) * scale};
}

}  // namespace en_complex_internal

struct complex32 {
  using value_type = Eigen::half;

  complex32() : complex32(Eigen::half{0}, Eigen::half{0}) {}

  complex32(const Eigen::half& r, const Eigen::half& c)
      : real_(r), imag_(c) {}

  complex32(const std::complex<Eigen::half>& other)
      : complex32(other.real(), other.imag()) {}

  complex32(const Eigen::half& r) : complex32(r, Eigen::half{0}) {}

  template <typename T>
  explicit complex32(const T& r) : complex32(Eigen::half{r}, Eigen::half{0}) {}

  template <typename T>
  explicit complex32(const T& r, const T& c)
      : complex32(Eigen::half{r}, Eigen::half{c}) {}

  template <typename T>
  explicit complex32(const std::complex<T>& z)
      : complex32(Eigen::half{z.real()}, Eigen::half{z.imag()}) {}

  Eigen::half real() const { return real_; }
  Eigen::half imag() const { return imag_; }
  void real(const Eigen::half& r) { real_ = r; }
  void imag(const Eigen::half& c) { imag_ = c; }

  operator std::complex<float>() const {
    return std::complex<float>{real(), imag()};
  }

  operator bool() const { return real() != 0 || imag() != 0; }

  complex32 operator+(const complex32& other) const {
    return complex32(std::complex<float>(*this) + std::complex<float>(other));
  }

  complex32 operator-(const complex32& other) const {
    return complex32(std::complex<float>(*this) - std::complex<float>(other));
  }

  complex32 operator*(const complex32& other) const {
    return complex32(en_complex_internal::ComplexMul(*this, other));
  }

  complex32 operator/(const complex32& other) const {
    return complex32(en_complex_internal::ComplexDiv(*this, other));
  }

  complex32 operator-() const { return complex32(-std::complex<float>(*this)); }

  friend bool operator==(const complex32& a, const complex32& b) {
    return a.real() == b.real() && a.imag() == b.imag();
  }
  friend bool operator!=(const complex32& a, const complex32& b) {
    return !(a == b);
  }

  // Lexicographic comparison operators (real first, then imaginary).
  friend bool operator<(const complex32& a, const complex32& b) {
    return (a.real() < b.real() && !std::isnan(a.imag()) &&
            !std::isnan(b.imag())) ||
           (a.real() == b.real() && a.imag() < b.imag());
  }
  friend bool operator>(const complex32& a, const complex32& b) {
    return (a.real() > b.real() && !std::isnan(a.imag()) &&
            !std::isnan(b.imag())) ||
           (a.real() == b.real() && a.imag() > b.imag());
  }
  friend bool operator<=(const complex32& a, const complex32& b) {
    return (a.real() < b.real() && !std::isnan(a.imag()) &&
            !std::isnan(b.imag())) ||
           (a.real() == b.real() && a.imag() <= b.imag());
  }
  friend bool operator>=(const complex32& a, const complex32& b) {
    return (a.real() > b.real() && !std::isnan(a.imag()) &&
            !std::isnan(b.imag())) ||
           (a.real() == b.real() && a.imag() >= b.imag());
  }

 private:
  Eigen::half real_;
  Eigen::half imag_;
};

static_assert(sizeof(complex32) == 4, "complex32 must be four bytes");
static_assert(std::is_standard_layout<complex32>::value,
              "complex32 must be standard layout");
static_assert(std::is_trivially_copyable<complex32>::value,
              "complex32 must be trivially copyable");

}  // namespace en_dtypes

#endif  // EN_DTYPES_COMPLEX_TYPES_H_
