//@HEADER
// ************************************************************************
//
//                        Kokkos v. 4.0
//       Copyright (2022) National Technology & Engineering
//               Solutions of Sandia, LLC (NTESS).
//
// Under the terms of Contract DE-NA0003525 with NTESS,
// the U.S. Government retains certain rights in this software.
//
// Part of Kokkos, under the Apache License v2.0 with LLVM Exceptions.
// See https://kokkos.org/LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// ************************************************************************
//@HEADER

#ifndef LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_CONJUGATE_IF_NEEDED_HPP_
#define LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_CONJUGATE_IF_NEEDED_HPP_

#include <complex>
#include <type_traits>

namespace stdblas {
inline namespace __p1673_version_0 {
namespace linalg {
namespace impl {

template<class T> struct is_complex : std::false_type{};

template<> struct is_complex<std::complex<float>> : std::true_type{};
template<> struct is_complex<std::complex<double>> : std::true_type{};
template<> struct is_complex<std::complex<long double>> : std::true_type{};

template<class T> inline constexpr bool is_complex_v = is_complex<T>::value;

// True if unqualified conj(t) is found, by overload resolution (typically
// ADL), for t of type T; conj(t) is then assumed to return the conjugate of t.
template<class T>
struct has_conj : std::bool_constant<requires { conj(std::declval<T>()); }> {};

inline constexpr auto conj_if_needed = []<class T>(const T& t)
{
  // If conj(t) can't be found, T is taken to be a noncomplex number type,
  // its own conjugate; so is an arithmetic T (std::conj of a real number
  // would return a complex number).
  if constexpr (std::is_arithmetic_v<T> || ! has_conj<const T&>::value) {
    return t;
  } else {
    return conj(t);
  }
};

} // end namespace impl
} // end namespace linalg
} // end inline namespace __p1673_version_0
} // end namespace stdblas

#endif //LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_CONJUGATE_IF_NEEDED_HPP_
