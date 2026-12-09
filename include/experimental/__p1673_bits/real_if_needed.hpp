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

#ifndef LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_REAL_IF_NEEDED_HPP_
#define LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_REAL_IF_NEEDED_HPP_

#include <complex>
#include <type_traits>

namespace stdblas {
inline namespace __p1673_version_0 {
namespace linalg {
namespace impl{

// True if unqualified real(t) is found, by overload resolution (typically
// ADL), for t of type T; real(t) is then assumed to return the real part of t.
template<class T>
struct has_real : std::bool_constant<requires { real(std::declval<T>()); }> {};

inline constexpr auto real_if_needed = []<class T>(const T& t)
{
  // If real(t) can't be found, T is taken to be a noncomplex number type,
  // its own real part. For arithmetic T, std::real's overloads for integers
  // would return double; T is preserved instead.
  if constexpr (std::is_arithmetic_v<T> || ! has_real<const T&>::value) {
    return t;
  } else {
    return real(t);
  }
};

} // end namespace impl
} // end namespace linalg
} // end inline namespace __p1673_version_0
} // end namespace stdblas

#endif //LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_REAL_IF_NEEDED_HPP_
