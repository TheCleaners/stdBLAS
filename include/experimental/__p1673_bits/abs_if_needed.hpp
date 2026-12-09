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

#ifndef LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_ABS_IF_NEEDED_HPP_
#define LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_ABS_IF_NEEDED_HPP_

#include <cmath>
#include <complex>
#include <type_traits>
#include <utility>

namespace stdblas {
inline namespace __p1673_version_0 {
namespace linalg {
namespace impl {
namespace abs_lookup {
// [linalg.helpers.abs]: abs(E) is looked up with this declaration in
// context, so only argument-dependent lookup can find a user's abs.
template<class U> U abs(U) = delete;

template<class T>
concept has_abs = requires(const T& t) { abs(t); };

// The unsigned integer types of [basic.fundamental]: not bool or the
// character types.
template<class T>
inline constexpr bool is_unsigned_integer_v =
  std::is_integral_v<T> && std::is_unsigned_v<T> &&
  ! std::is_same_v<std::remove_cv_t<T>, bool> &&
  ! std::is_same_v<std::remove_cv_t<T>, char> &&
  ! std::is_same_v<std::remove_cv_t<T>, wchar_t> &&
  ! std::is_same_v<std::remove_cv_t<T>, char8_t> &&
  ! std::is_same_v<std::remove_cv_t<T>, char16_t> &&
  ! std::is_same_v<std::remove_cv_t<T>, char32_t>;

// abs-if-needed(E), with T the type of E, is expression-equivalent to
// E if T is an unsigned integer; otherwise std::abs(E) if T is
// arithmetic; otherwise abs(E) if that is valid (else there is no
// such expression, so this is constrained).
struct abs_if_needed_fn {
  template<class E>
    requires (std::is_arithmetic_v<std::remove_reference_t<E>> ||
              requires (E&& e) { abs(std::forward<E>(e)); })
  constexpr decltype(auto) operator()(E&& e) const {
    using T = std::remove_reference_t<E>;
    if constexpr (is_unsigned_integer_v<T>) {
      return std::forward<E>(e);
    }
    else if constexpr (std::is_arithmetic_v<T>) {
      return std::abs(std::forward<E>(e));
    }
    else {
      return abs(std::forward<E>(e));
    }
  }
};
} // namespace abs_lookup

inline constexpr abs_lookup::abs_if_needed_fn abs_if_needed{};
} // end namespace impl
} // end namespace linalg
} // end inline namespace __p1673_version_0
} // end namespace stdblas

#endif //LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_ABS_IF_NEEDED_HPP_
